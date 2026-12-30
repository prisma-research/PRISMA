"""
Three-stage retrieval module using BGE-M3.
Stage 1: Dense retrieval (FAISS)
Stage 2: Sparse reranking (precomputed lexical weights)
Stage 3: Cross-encoder reranking (BGE-reranker-v2-m3)
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import faiss
import jsonlines
import numpy as np
from loguru import logger
from scipy import sparse as sp

from src.preprocess.corpus.passages import document_text, fingerprint
from src.utils import load_config
from src.utils.constants import DATA_DIR


class ThreeStageRetriever:
    """
    Three-stage hybrid retriever:
    1. Dense retrieval using FAISS + BGE-M3 dense vectors
    2. Sparse reranking using precomputed BGE-M3 lexical weights
    3. Cross-encoder reranking using BGE-reranker-v2-m3
    """

    def __init__(
        self,
        index_path: str,
        metadata_path: str,
        config_path: str,
        sparse_path: Optional[str] = None,
        encoder_model: Optional[str] = None,
        reranker_model: Optional[str] = None,
        device: str = "cuda",
    ):
        """
        Initialize the three-stage retriever.

        Args:
            index_path: Path to FAISS index file
            metadata_path: Path to passage metadata JSONL
            config_path: Path to index configuration JSON
            sparse_path: Path to sparse weights NPZ file (optional)
            encoder_model: Name of encoder model (defaults to value from config)
            reranker_model: Name of reranker model (defaults to BAAI/bge-reranker-v2-m3)
            device: Device for encoder (cuda/cpu)
        """
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.config_path = config_path
        self.sparse_path = sparse_path
        self.device = device
        self.dataset_name = Path(metadata_path).parent.name

        # Load index configuration
        with open(config_path, "r") as f:
            self.index_config = json.load(f)

        # Initialize encoder (BGE-M3 with sparse support)
        encoder_name = encoder_model or self.index_config.get(
            "encoder_model", "BAAI/bge-m3"
        )

        # Initialize reranker (lazy loading)
        self.reranker = None
        self.reranker_model_name = reranker_model or "BAAI/bge-reranker-v2-m3"

        # Load FAISS index
        logger.info(f"Loading FAISS index from {index_path}...")
        self.index = faiss.read_index(index_path)
        logger.info(f"✓ Index loaded: {self.index.ntotal} vectors")

        # Load passage metadata
        self.passages = []
        with jsonlines.open(metadata_path, "r") as reader:
            for passage in reader:
                self.passages.append(passage)
        logger.info(f"✓ Loaded {len(self.passages)} passages")

        rows = len(self.passages)
        if rows != self.index.ntotal or self.index_config.get("num_passages", rows) != rows:
            raise ValueError("FAISS index and metadata row counts disagree")
        expected = self.index_config.get("metadata_sha256")
        if expected and fingerprint(metadata_path) != expected:
            raise ValueError("Passage metadata or document order changed since indexing")

        self.sparse_matrix = None
        if not sparse_path and self.index_config.get("sparse_file"):
            sparse_path = Path(index_path).parent / self.index_config["sparse_file"]
        if (
            os.getenv("RETRIEVER_SKIP_SPARSE") != "1"
            and sparse_path
            and Path(sparse_path).is_file()
        ):
            manifest = Path(f"{sparse_path}.json")
            if manifest.is_file():
                info = json.loads(manifest.read_text(encoding="utf-8"))
                if info["metadata_sha256"] != (expected or fingerprint(metadata_path)):
                    raise ValueError("Sparse index uses different passage metadata")
                if info["rows"] != rows:
                    raise ValueError("Sparse manifest row count disagrees with metadata")
            elif expected:
                raise ValueError("Missing sparse index manifest. Rebuild the sparse index.")
            else:
                logger.warning("Old index lacks metadata fingerprints. Checking row counts only.")
            self.sparse_matrix = sp.load_npz(sparse_path)
            if self.sparse_matrix.shape[0] != rows:
                raise ValueError("Sparse matrix and metadata row counts disagree")

        self._init_encoder(encoder_name)

    def _init_encoder(self, encoder_name: str):
        """Initialize BGE-M3 encoder with sparse support."""
        try:
            from FlagEmbedding import BGEM3FlagModel
            logger.info(f"Loading BGEM3FlagModel: {encoder_name}")
            devices = self._resolve_flag_devices()
            self.encoder = BGEM3FlagModel(
                encoder_name,
                use_fp16=True,
                devices=devices,
            )
            self.encoder_type = "bgem3"
            logger.info("✓ BGEM3FlagModel loaded (dense + sparse support)")
        except ImportError:
            logger.warning("FlagEmbedding not installed, falling back to SentenceTransformer")
            from sentence_transformers import SentenceTransformer
            import os
            cache_folder = os.environ.get("HF_HOME")
            if cache_folder:
                cache_folder = os.path.join(cache_folder, "hub")
            self.encoder = SentenceTransformer(
                encoder_name, device=self.device, cache_folder=cache_folder
            )
            self.encoder_type = "sentence_transformer"
            logger.info(f"✓ SentenceTransformer loaded: {encoder_name}")

    @staticmethod
    def _parse_device_list(value: str) -> Optional[Union[str, List[str]]]:
        parts = [part.strip() for part in value.split(",") if part.strip()]
        if not parts:
            return None
        out = []
        for part in parts:
            if part.isdigit():
                out.append(f"cuda:{part}")
            else:
                out.append(part)
        return out[0] if len(out) == 1 else out

    def _resolve_flag_devices(self) -> Optional[Union[str, List[str]]]:
        device = (self.device or "").strip()
        if not device:
            return None
        if "," in device:
            return self._parse_device_list(device)
        if device == "cuda":
            return "cuda:0"
        return device

    def _encode_query(self, query: str) -> Tuple[np.ndarray, Optional[Dict[int, float]]]:
        """
        Encode query to get dense and sparse representations.

        Args:
            query: Query string

        Returns:
            Tuple of (dense_vector, sparse_weights)
        """
        if self.encoder_type == "bgem3":
            embeddings = self.encoder.encode(
                [query],
                batch_size=1,
                max_length=512,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
            dense_vec = embeddings['dense_vecs'][0]
            sparse_weights = embeddings['lexical_weights'][0] if 'lexical_weights' in embeddings else None

            # Normalize dense vector
            dense_vec = dense_vec / (np.linalg.norm(dense_vec) + 1e-8)
            return dense_vec, sparse_weights
        else:
            dense_vec = self.encoder.encode(
                query,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return dense_vec, None

    def _load_reranker(self):
        """Lazy load reranker model."""
        if self.reranker is None:
            try:
                from FlagEmbedding import FlagReranker
                logger.info(f"Loading reranker: {self.reranker_model_name}")
                devices = self._resolve_flag_devices()
                self.reranker = FlagReranker(
                    self.reranker_model_name,
                    use_fp16=True,
                    devices=devices,
                )
                logger.info("✓ Reranker loaded")
            except Exception as exc:
                raise RuntimeError("Requested cross-encoder could not be loaded") from exc

    def _stage1_dense_retrieval(
        self,
        query_dense: np.ndarray,
        top_k: int,
        nprobe: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """
        Stage 1: Dense retrieval using FAISS.

        Args:
            query_dense: Dense query vector
            top_k: Number of candidates to retrieve
            nprobe: Number of clusters to search (for IVF index)

        Returns:
            List of (doc_id, dense_score) tuples
        """
        query_vec = query_dense.reshape(1, -1)

        # Set nprobe for IVF index
        if hasattr(self.index, "nprobe") and nprobe is not None:
            self.index.nprobe = nprobe

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.passages):
                results.append((int(idx), float(score)))

        return results

    def _compute_dynamic_sparse(
        self,
        doc_ids: List[int],
        query_token_ids: List[int],
    ) -> np.ndarray:
        """
        Dynamically compute sparse vectors for candidate documents.

        Args:
            doc_ids: List of document IDs
            query_token_ids: List of query token IDs to extract

        Returns:
            Array of shape (num_docs, num_query_tokens) with sparse weights
        """
        if self.encoder_type != "bgem3":
            return np.zeros((len(doc_ids), len(query_token_ids)))

        texts = [document_text(self.passages[i]) for i in doc_ids]

        # Encode documents to get sparse representations
        embeddings = self.encoder.encode(
            texts,
            batch_size=32,
            max_length=512,
            return_dense=False,
            return_sparse=True,
            return_colbert_vecs=False,
        )

        # Extract sparse weights for query tokens only
        doc_sparse_vecs = np.zeros((len(doc_ids), len(query_token_ids)))
        lexical_weights = embeddings.get('lexical_weights', [])

        for doc_idx, weights in enumerate(lexical_weights):
            if weights:
                for token_idx, token_id in enumerate(query_token_ids):
                    # BGE-M3 returns token IDs as strings
                    token_key = str(token_id) if isinstance(token_id, int) else token_id
                    if token_key in weights:
                        doc_sparse_vecs[doc_idx, token_idx] = weights[token_key]

        return doc_sparse_vecs

    def _stage2_sparse_reranking(
        self,
        query_sparse: Dict[int, float],
        candidates: List[Tuple[int, float]],
        top_k: int,
        hybrid_alpha: float = 0.65,
        dynamic_sparse: bool = True,
    ) -> List[Tuple[int, float, float, float]]:
        """
        Stage 2: Sparse reranking using precomputed or dynamic lexical weights.

        Args:
            query_sparse: Query sparse weights {token_id: weight}
            candidates: List of (doc_id, dense_score) from Stage 1
            top_k: Number of candidates to keep after reranking
            hybrid_alpha: Weight for dense score (1-alpha for sparse)
            dynamic_sparse: Whether to compute sparse dynamically if not precomputed

        Returns:
            List of (doc_id, hybrid_score, dense_score, sparse_score) tuples
        """
        if query_sparse is None:
            # No sparse available, return with zero sparse scores
            return [(doc_id, dense_score, dense_score, 0.0)
                    for doc_id, dense_score in candidates[:top_k]]

        # Convert query sparse to vector for efficient computation
        # Note: BGE-M3 returns token IDs as strings, but sparse matrix uses integer indices
        query_token_ids = [int(tid) for tid in query_sparse.keys()]
        query_weights = np.array(list(query_sparse.values()))

        # Compute sparse scores for all candidates
        doc_ids = [doc_id for doc_id, _ in candidates]
        dense_scores = np.array([score for _, score in candidates])

        # Get sparse vectors for candidate documents
        if self.sparse_matrix is not None:
            # Use precomputed sparse matrix (fast)
            doc_sparse_vecs = self.sparse_matrix[doc_ids, :][:, query_token_ids].toarray()
        elif dynamic_sparse and self.encoder_type == "bgem3":
            # Compute sparse dynamically (slower but no pre-indexing needed)
            logger.debug(f"Computing dynamic sparse for {len(doc_ids)} documents...")
            doc_sparse_vecs = self._compute_dynamic_sparse(doc_ids, query_token_ids)
        else:
            # No sparse available
            return [(doc_id, dense_score, dense_score, 0.0)
                    for doc_id, dense_score in candidates[:top_k]]

        # Compute sparse similarity: dot product of query weights and doc weights
        sparse_scores = doc_sparse_vecs @ query_weights

        # Normalize scores to [0, 1] range for fair combination
        if dense_scores.max() > dense_scores.min():
            dense_norm = (dense_scores - dense_scores.min()) / (dense_scores.max() - dense_scores.min())
        else:
            dense_norm = np.ones_like(dense_scores)

        if sparse_scores.max() > sparse_scores.min():
            sparse_norm = (sparse_scores - sparse_scores.min()) / (sparse_scores.max() - sparse_scores.min())
        else:
            sparse_norm = np.zeros_like(sparse_scores)

        # Compute hybrid scores
        hybrid_scores = hybrid_alpha * dense_norm + (1 - hybrid_alpha) * sparse_norm

        # Sort by hybrid score and return top_k
        results = list(zip(doc_ids, hybrid_scores, dense_scores, sparse_scores))
        results.sort(key=lambda x: x[1], reverse=True)

        # Ensure JSON-serializable scalars (avoid numpy scalar types leaking to callers)
        out = []
        for doc_id, h, d, s in results[:top_k]:
            out.append((int(doc_id), float(h), float(d), float(s)))
        return out

    def _stage3_reranking(
        self,
        query: str,
        candidates: List[Tuple[int, float, float, float]],
        top_k: int,
    ) -> List[Dict]:
        """
        Stage 3: Cross-encoder reranking.

        Args:
            query: Query string
            candidates: List of (doc_id, hybrid_score, dense_score, sparse_score) from Stage 2
            top_k: Number of documents to return

        Returns:
            List of document dictionaries with scores
        """
        if not candidates:
            return []

        if self.reranker is None:
            self._load_reranker()

        # Prepare documents
        documents = []
        for doc_id, hybrid_score, dense_score, sparse_score in candidates:
            passage = self.passages[doc_id].copy()
            passage["doc_id"] = doc_id
            passage["dense_score"] = float(dense_score)
            passage["sparse_score"] = float(sparse_score)
            passage["hybrid_score"] = float(hybrid_score)
            documents.append(passage)

        if self.reranker is None or self.reranker == "disabled":
            raise RuntimeError("Requested cross-encoder is unavailable")

        # Prepare pairs for reranking
        pairs = []
        for doc in documents:
            text = doc.get('contents', doc.get('paragraph_text', doc.get('text', '')))
            title = doc.get('title', '')
            full_text = f"{title}: {text}" if title else text
            pairs.append([query, full_text])

        # A failed cross-encoder must not silently change the retrieval arm.
        scores = np.atleast_1d(self.reranker.compute_score(pairs, normalize=True))
        if scores.shape != (len(pairs),) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite reranker score per candidate")
        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)
        return sorted(documents, key=lambda doc: doc["rerank_score"], reverse=True)[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        nprobe: Optional[int] = None,
        stage1_k: Optional[int] = None,
        stage2_k: Optional[int] = None,
        hybrid_alpha: float = 0.65,
        use_sparse: bool = True,
        use_reranker: bool = True,
        dynamic_sparse: bool = True,
    ) -> List[Dict]:
        """
        Three-stage retrieval with optional sparse and reranker stages.

        Args:
            query: Query string
            top_k: Number of final documents to return
            nprobe: Number of clusters to search (for IVF index)
            stage1_k: Number of candidates from Stage 1 (default: 10x top_k)
            stage2_k: Number of candidates from Stage 2 (default: 3x top_k)
            hybrid_alpha: Weight for dense score in hybrid scoring (default: 0.65)
            use_sparse: Whether to use sparse reranking (Stage 2)
            use_reranker: Whether to use cross-encoder reranking (Stage 3)
            dynamic_sparse: Whether to compute sparse dynamically if not precomputed

        Returns:
            List of document dictionaries with scores
        """
        # Set default cascade sizes
        if stage1_k is None:
            stage1_k = top_k * 10 if use_sparse or use_reranker else top_k
        if stage2_k is None:
            stage2_k = top_k * 3 if use_reranker else top_k

        # Encode query
        query_dense, query_sparse = self._encode_query(query)

        # Stage 1: Dense retrieval
        stage1_results = self._stage1_dense_retrieval(query_dense, stage1_k, nprobe)

        # Stage 2: Sparse reranking (optional)
        # Can use precomputed matrix OR dynamic computation
        can_use_sparse = (
            use_sparse and
            query_sparse is not None and
            (self.sparse_matrix is not None or (dynamic_sparse and self.encoder_type == "bgem3"))
        )

        if can_use_sparse:
            stage2_results = self._stage2_sparse_reranking(
                query_sparse, stage1_results, stage2_k, hybrid_alpha, dynamic_sparse
            )
        else:
            # Skip sparse, convert to expected format
            stage2_results = [(doc_id, score, score, 0.0)
                             for doc_id, score in stage1_results[:stage2_k]]

        # Stage 3: Cross-encoder reranking (optional)
        if use_reranker:
            results = self._stage3_reranking(query, stage2_results, top_k)
        else:
            # Skip reranking, convert to document format
            results = []
            for doc_id, hybrid_score, dense_score, sparse_score in stage2_results[:top_k]:
                passage = self.passages[doc_id].copy()
                passage["doc_id"] = doc_id
                passage["dense_score"] = float(dense_score)
                passage["sparse_score"] = float(sparse_score)
                passage["hybrid_score"] = float(hybrid_score)
                results.append(passage)

        return results


# Backward compatibility alias
HybridRetriever = ThreeStageRetriever


def load_retriever(
    config_name: str = "retriever/config", device: Optional[str] = None
) -> ThreeStageRetriever:
    """
    Convenience function to load a retriever from the data directory.

    Returns:
        Initialized ThreeStageRetriever
    """
    config = load_config(config_name)
    if not config or "dataset_name" not in config:
        raise ValueError(f"Invalid retriever configuration: {config_name}")
    base_dir = Path(DATA_DIR) / config.get("dataset_name", "vector")
    index_path = str(base_dir / config.get("index_file", "faiss_index.bin"))
    metadata_path = str(base_dir / config.get("metadata_file", "passages_metadata.jsonl"))
    config_path = str(base_dir / config.get("config_file", "index_config.json"))
    sparse_path = str(base_dir / config.get("sparse_file", "sparse_weights.npz"))

    # Check if sparse file exists
    if not Path(sparse_path).exists():
        sparse_path = None

    retriever = ThreeStageRetriever(
        index_path=index_path,
        metadata_path=metadata_path,
        config_path=config_path,
        sparse_path=sparse_path,
        encoder_model=config.get("encoder_model"),
        reranker_model=config.get("retrieval_params", {}).get("reranker_model"),
        device=device or os.getenv("RETRIEVER_DEVICES") or config.get("device", "cuda"),
    )
    retriever.dataset_name = config["dataset_name"]
    # The default server scales both cascade sizes with the request's top_k.
    retriever.request_defaults = (
        {} if config_name == "retriever/config" else config.get("retrieval_params", {})
    )
    return retriever
