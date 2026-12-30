"""
Vector ingestion execution functions for passage indexing.
Supports BGE-M3 with both dense and sparse (learned lexical) representations.
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import jsonlines
from loguru import logger
import numpy as np
from scipy import sparse as sp
import torch
from tqdm import tqdm

from src.preprocess.corpus.passages import document_text, fingerprint, save_sparse
from src.utils import load_config
from src.utils.constants import DATA_DIR


def load_encoder(model_name: str, device: str, use_fp16: bool = True):
    """
    Load encoder model. Uses BGEM3FlagModel if available, falls back to SentenceTransformer.

    Args:
        model_name: Model name (e.g., BAAI/bge-m3)
        device: Device for encoding
        use_fp16: Use FP16 for faster encoding

    Returns:
        Tuple of (encoder, encoder_type) where encoder_type is 'bgem3' or 'sentence_transformer'
    """
    # Try to load BGEM3FlagModel first (supports sparse)
    try:
        from FlagEmbedding import BGEM3FlagModel
        logger.info(f"Loading BGEM3FlagModel: {model_name}")
        encoder = BGEM3FlagModel(
            model_name,
            use_fp16=use_fp16,
            devices=[device],
        )
        logger.info("✓ BGEM3FlagModel loaded (supports dense + sparse)")
        return encoder, "bgem3"
    except ImportError:
        logger.warning("FlagEmbedding not installed, falling back to SentenceTransformer")
        logger.warning("Sparse representations will NOT be available")
    except Exception as e:
        logger.warning(f"Failed to load BGEM3FlagModel: {e}")
        logger.warning("Falling back to SentenceTransformer (no sparse support)")

    # Fallback to SentenceTransformer
    from sentence_transformers import SentenceTransformer
    import os as os_module
    cache_folder = os_module.environ.get("HF_HOME")
    if cache_folder:
        cache_folder = os_module.path.join(cache_folder, "hub")

    encoder = SentenceTransformer(model_name, device=device, cache_folder=cache_folder)
    if use_fp16 and device.startswith("cuda"):
        encoder = encoder.half()
    logger.info(f"✓ SentenceTransformer loaded: {model_name}")
    return encoder, "sentence_transformer"


def encode_batch_bgem3(
    encoder,
    texts: List[str],
    batch_size: int = 64,
    max_length: int = 512,
    return_sparse: bool = True,
) -> Tuple[np.ndarray, Optional[List[Dict[int, float]]]]:
    """
    Encode texts using BGEM3FlagModel.

    Args:
        encoder: BGEM3FlagModel instance
        texts: List of texts to encode
        batch_size: Batch size for encoding
        max_length: Maximum sequence length
        return_sparse: Whether to return sparse representations

    Returns:
        Tuple of (dense_embeddings, sparse_weights)
        sparse_weights is a list of dicts {token_id: weight} or None
    """
    embeddings = encoder.encode(
        texts,
        batch_size=batch_size,
        max_length=max_length,
        return_dense=True,
        return_sparse=return_sparse,
        return_colbert_vecs=False,
    )

    dense_vecs = embeddings['dense_vecs']

    if return_sparse and 'lexical_weights' in embeddings:
        sparse_weights = embeddings['lexical_weights']
    else:
        sparse_weights = None

    return dense_vecs, sparse_weights


def sparse_weights_to_csr(
    sparse_weights_list: List[Dict[int, float]],
    vocab_size: int = 250002,  # BGE-M3 vocab size
) -> sp.csr_matrix:
    """
    Convert list of sparse weight dicts to CSR sparse matrix.

    Args:
        sparse_weights_list: List of {token_id: weight} dicts
        vocab_size: Size of vocabulary

    Returns:
        CSR sparse matrix of shape (num_docs, vocab_size)
    """
    rows = []
    cols = []
    data = []

    for doc_idx, weights in enumerate(sparse_weights_list):
        if weights:
            for token_id, weight in weights.items():
                rows.append(doc_idx)
                cols.append(int(token_id))
                data.append(weight)

    return sp.csr_matrix(
        (data, (rows, cols)),
        shape=(len(sparse_weights_list), vocab_size),
        dtype=np.float32,
    )


def detect_device(preferred_device: Optional[str] = None) -> str:
    """
    Detect CUDA device for encoding.

    Args:
        preferred_device: User-preferred device (cuda or cuda:N)

    Returns:
        Device string (defaults to cuda)
    """
    if preferred_device:
        return preferred_device
    return "cuda"


def load_passages(
    file_path: str,
    id_column: str = "id",
    text_column: str = "text",
    title_column: str = "title",
    limit: Optional[int] = None,
    skip: int = 0,
    show_progress: bool = True,
) -> List[Dict[str, str]]:
    """
    Read TSV or JSONL passages in source order.

    Args:
        file_path: Path to TSV file
        id_column: Column name for passage ID
        text_column: Column name for passage text
        title_column: Column name for passage title
        limit: Maximum number of passages to load
        skip: Number of passages to skip
        show_progress: Show progress bar

    Returns:
        List of passage dictionaries
    """
    logger.info(f"Loading passages from {file_path}")

    passages = []
    with open(file_path, "r", encoding="utf-8-sig") as f:
        suffix = Path(file_path).suffix.lower()
        if suffix == ".jsonl":
            reader = (json.loads(line) for line in f)
        elif suffix == ".tsv":
            reader = csv.DictReader(f, delimiter="\t")
        else:
            raise ValueError("Expected a .tsv or .jsonl corpus")
        if skip < 0 or (limit is not None and limit < 1):
            raise ValueError("Expected skip >= 0 and a positive limit")
        from itertools import islice

        rows = islice(reader, skip, None if limit is None else skip + limit)
        for i, row in enumerate(tqdm(rows, disable=not show_progress), skip + 1):
            if not isinstance(row, dict) or not {id_column, title_column, text_column} <= row.keys():
                raise ValueError(f"{file_path}:{i}: expected ID, title and text columns")
            passage = {
                "id": row[id_column],
                "title": row[title_column],
                "text": row[text_column],
            }
            if (
                type(passage["id"]) not in (int, str)
                or not str(passage["id"]).strip()
                or not isinstance(passage["title"], str)
                or not isinstance(passage["text"], str)
                or not passage["text"].strip()
            ):
                raise ValueError(f"{file_path}:{i}: invalid passage fields")
            passages.append(passage)
    if not passages:
        raise ValueError(f"No passages found in {file_path}")

    logger.info(f"Loaded {len(passages)} passages")
    return passages


load_passages_from_tsv = load_passages


def create_faiss_index(
    dimension: int,
    index_type: str = "flat",
    metric_type: str = "ip",
    index_params: Optional[Dict] = None,
):
    """
    Create FAISS index based on configuration.

    Args:
        dimension: Embedding dimension
        index_type: Type of index (flat, ivf, hnsw)
        metric_type: Distance metric (l2, ip, cosine)
        index_params: Additional index parameters

    Returns:
        FAISS index
    """
    index_params = index_params or {}

    # Create base index based on metric
    if metric_type == "l2":
        if index_type == "flat":
            index = faiss.IndexFlatL2(dimension)
        elif index_type == "ivf":
            nlist = index_params.get("nlist", 1024)
            quantizer = faiss.IndexFlatL2(dimension)
            index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
        elif index_type == "hnsw":
            M = index_params.get("M", 32)
            index = faiss.IndexHNSWFlat(dimension, M)
            index.hnsw.efConstruction = index_params.get("efConstruction", 200)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")

    elif metric_type in ["ip", "cosine"]:
        # For cosine similarity, we normalize embeddings and use inner product
        if index_type == "flat":
            index = faiss.IndexFlatIP(dimension)
        elif index_type == "ivf":
            nlist = index_params.get("nlist", 1024)
            quantizer = faiss.IndexFlatIP(dimension)
            index = faiss.IndexIVFFlat(
                quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT
            )
        elif index_type == "hnsw":
            M = index_params.get("M", 32)
            index = faiss.IndexHNSWFlat(dimension, M, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = index_params.get("efConstruction", 200)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
    else:
        raise ValueError(f"Unsupported metric type: {metric_type}")

    logger.info(
        f"Created FAISS index: type={index_type}, metric={metric_type}, dimension={dimension}"
    )
    return index


def move_index_to_gpu(index: faiss.Index, gpu_id: int = 0) -> faiss.Index:
    """
    Move FAISS index to GPU.

    Args:
        index: CPU FAISS index
        gpu_id: GPU device ID

    Returns:
        GPU FAISS index
    """
    logger.info(f"Moving index to GPU {gpu_id}...")
    res = faiss.StandardGpuResources()
    gpu_index = faiss.index_cpu_to_gpu(res, gpu_id, index)
    logger.info(f"✓ Index moved to GPU {gpu_id}")
    return gpu_index


def ingest_passages(config_name: str = "pipeline/ingestion") -> bool:
    """
    Ingest passages into FAISS vector index.

    Args:
        config_name: Ingestion preset under cfg/

    Returns:
        True if successful, False otherwise
    """
    config = load_config(config_name)
    try:
        if not config or "data" not in config or "output" not in config:
            raise ValueError(f"Invalid ingestion configuration: {config_name}")
        # Extract configuration
        encoder_config = config.get("encoder", {})
        data_config = config.get("data", {})
        index_config = config.get("index", {})
        output_config = config.get("output", {})
        logging_config = config.get("logging", {})

        # Encoder parameters
        model_name = encoder_config.get("model_name", "BAAI/bge-m3")
        batch_size = encoder_config.get("batch_size", 512)
        device = detect_device(encoder_config.get("device"))
        normalize_embeddings = encoder_config.get("normalize_embeddings", True)
        max_length = encoder_config.get("max_length", 512)
        use_fp16 = encoder_config.get("use_fp16", True)

        # Data parameters
        input_file = data_config.get("input_file", "psgs_w100.tsv")
        id_column = data_config.get("id_column", "id")
        text_column = data_config.get("text_column", "text")
        title_column = data_config.get("title_column", "title")
        limit = data_config.get("limit")
        skip = data_config.get("skip", 0)
        chunk_size = data_config.get("chunk_size")  # Split into chunks if specified

        # Index parameters
        index_type = index_config.get("index_type", "flat")
        metric_type = index_config.get("metric_type", "ip")
        use_gpu = index_config.get("use_gpu", True)
        gpu_id = index_config.get("gpu_id", 0)
        index_params = {}
        if index_type == "ivf":
            index_params = index_config.get("ivf", {})
        elif index_type == "hnsw":
            index_params = index_config.get("hnsw", {})

        # Output parameters
        output_dir_name = output_config.get("output_dir", "vector")
        index_file = output_config.get("index_file", "faiss_index.bin")
        metadata_file = output_config.get("metadata_file", "passages_metadata.jsonl")
        config_file = output_config.get("config_file", "index_config.json")
        save_interval = output_config.get("save_interval", 50000)
        checkpoint_interval = output_config.get("checkpoint_interval", 100000)
        resume = output_config.get("resume", True)

        # Logging parameters
        show_progress = logging_config.get("show_progress", True)

        # Construct paths (directly under data/)
        input_path = os.path.join(DATA_DIR, input_file)
        output_dir = os.path.join(DATA_DIR, output_dir_name)
        os.makedirs(output_dir, exist_ok=True)

        # Check if chunking is enabled
        if chunk_size:
            # Calculate chunk parameters
            import math

            total_passages = limit if limit else 21015324  # Default for psgs_w100.tsv
            num_chunks = math.ceil(total_passages / chunk_size)

            # Determine which chunk to process
            chunk_id = skip // chunk_size if skip else 0
            chunk_skip = chunk_id * chunk_size
            chunk_limit = min(chunk_size, total_passages - chunk_skip)

            # Update paths for chunked output
            index_file = index_file.replace(".bin", f"_chunk{chunk_id}.bin")
            metadata_file = metadata_file.replace(".jsonl", f"_chunk{chunk_id}.jsonl")
            config_file = config_file.replace(".json", f"_chunk{chunk_id}.json")

            # Override skip and limit
            skip = chunk_skip
            limit = chunk_limit

            logger.info("=" * 60)
            logger.info(f"CHUNKED INGESTION MODE: Chunk {chunk_id}/{num_chunks-1}")
            logger.info(
                f"Processing passages {chunk_skip} to {chunk_skip + chunk_limit}"
            )
            logger.info("=" * 60)

        index_path = os.path.join(output_dir, index_file)
        metadata_path = os.path.join(output_dir, metadata_file)
        config_path = os.path.join(output_dir, config_file)

        # Check if input file exists
        if not os.path.exists(input_path):
            logger.error(f"Input file not found: {input_path}")
            return False

        logger.info("=" * 60)
        logger.info("Starting vector ingestion")
        logger.info(f"Input: {input_path}")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"Encoder model: {model_name}")
        logger.info(f"Encoder device: {device}")
        logger.info(f"Index type: {index_type}, Metric: {metric_type}")
        logger.info(f"Requested FAISS GPU indexing: {use_gpu}")
        if chunk_size:
            logger.info(f"Chunk size: {chunk_size}, Chunk ID: {chunk_id}")
        logger.info("=" * 60)

        # Load encoder model (with sparse support if available)
        logger.info("Loading encoder model...")
        encoder, encoder_type = load_encoder(model_name, device, use_fp16)

        # Get embedding dimension
        if encoder_type == "bgem3":
            # BGEM3FlagModel uses 1024 dimensions
            embedding_dim = 1024
            logger.info(f"  Embedding dimension: {embedding_dim}")
            logger.info("  Sparse representations: ENABLED")
        else:
            encoder.max_seq_length = max_length
            embedding_dim = encoder.get_sentence_embedding_dimension()
            logger.info(f"  Embedding dimension: {embedding_dim}")
            logger.info("  Sparse representations: DISABLED (SentenceTransformer)")

        # Sparse output path
        sparse_file = output_config.get("sparse_file", "sparse_weights.npz")
        sparse_path = os.path.join(output_dir, sparse_file)

        if chunk_size:
            sparse_file = sparse_file.replace(".npz", f"_chunk{chunk_id}.npz")
            sparse_path = os.path.join(output_dir, sparse_file)

        passages = load_passages(
            input_path,
            id_column=id_column,
            text_column=text_column,
            title_column=title_column,
            limit=limit,
            skip=skip,
            show_progress=show_progress,
        )
        checkpoint_dir = os.path.join(
            output_dir, f"checkpoints_chunk{chunk_id}" if chunk_size else "checkpoints"
        )
        checkpoint_meta_path = os.path.join(checkpoint_dir, "progress.json")
        os.makedirs(checkpoint_dir, exist_ok=True)

        signature = {
            "corpus_sha256": fingerprint(input_path),
            "encoder": encoder_config,
            "encoder_type": encoder_type,
            "data": data_config,
            "index": index_config,
            "checkpoint_interval": checkpoint_interval,
            "total_count": len(passages),
        }
        start_idx = 0
        if resume and os.path.exists(checkpoint_meta_path):
            with open(checkpoint_meta_path, "r") as f:
                checkpoint_meta = json.load(f)
            if checkpoint_meta.get("signature") != signature:
                raise ValueError("Incompatible checkpoints. Use a fresh output directory.")
            start_idx = checkpoint_meta["encoded_count"]
            if not 0 <= start_idx <= len(passages) or (
                start_idx != len(passages) and start_idx % checkpoint_interval
            ):
                raise ValueError("Invalid encoded row count in checkpoint")
            logger.info(f"Resuming at passage {start_idx}")

        # Prepare texts for encoding (combine title and text)
        logger.info(f"\n{'='*60}")
        logger.info(
            f"Encoding {len(passages) - start_idx} passages (from {start_idx} to {len(passages)})..."
        )
        logger.info(
            f"Batch size: {batch_size}, FP16: {use_fp16}, Checkpoint interval: {checkpoint_interval}"
        )
        logger.info(f"{'='*60}\n")

        # Enable FP16 if requested (only for SentenceTransformer)
        if encoder_type == "sentence_transformer" and use_fp16 and device.startswith("cuda"):
            encoder = encoder.half()
            logger.info("Using FP16 for faster encoding")

        # Encode in chunks with checkpointing
        for chunk_idx in tqdm(
            range(start_idx, len(passages), checkpoint_interval),
            desc="Encoding chunks",
            initial=start_idx // checkpoint_interval,
            total=(len(passages) + checkpoint_interval - 1) // checkpoint_interval,
            disable=not show_progress,
        ):
            chunk_end = min(chunk_idx + checkpoint_interval, len(passages))
            chunk_passages = passages[chunk_idx:chunk_end]

            texts = [document_text(passage) for passage in chunk_passages]

            # Encode chunk based on encoder type
            if encoder_type == "bgem3":
                # Use BGEM3FlagModel for dense + sparse
                chunk_embeddings, chunk_sparse = encode_batch_bgem3(
                    encoder,
                    texts,
                    batch_size=batch_size,
                    max_length=max_length,
                    return_sparse=True,
                )
                # Normalize dense embeddings if needed
                if normalize_embeddings:
                    norms = np.linalg.norm(chunk_embeddings, axis=1, keepdims=True)
                    chunk_embeddings = chunk_embeddings / (norms + 1e-8)

                if chunk_sparse is None or len(chunk_sparse) != len(texts):
                    raise ValueError("Expected one sparse vector per passage")
                sp.save_npz(
                    Path(checkpoint_dir) / f"sparse_{chunk_idx}.npz",
                    sparse_weights_to_csr(chunk_sparse),
                )
            else:
                # Use SentenceTransformer for dense only
                chunk_embeddings = encoder.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=normalize_embeddings,
                    convert_to_numpy=True,
                )


            # Save checkpoint
            chunk_file = os.path.join(checkpoint_dir, f"embeddings_{chunk_idx}.npy")
            np.save(chunk_file, chunk_embeddings)

            # Update progress metadata
            with open(checkpoint_meta_path, "w") as f:
                json.dump(
                    {
                        "encoded_count": chunk_end,
                        "signature": signature,
                        "last_checkpoint": chunk_file,
                    },
                    f,
                    indent=2,
                )

            logger.info(
                f"  Checkpoint saved: {chunk_idx}-{chunk_end} ({chunk_end}/{len(passages)})"
            )

        # Validate every checkpoint, including the prefix loaded on resume.
        dimension = None
        for offset in range(0, len(passages), checkpoint_interval):
            path = Path(checkpoint_dir) / f"embeddings_{offset}.npy"
            dense = np.load(path, mmap_mode="r")
            size = min(checkpoint_interval, len(passages) - offset)
            if dimension is None:
                dimension = dense.shape[1]
            if dense.shape != (size, dimension):
                raise ValueError(f"Invalid dense checkpoint: {path}")
            del dense

        # Force garbage collection to free memory before indexing
        import gc

        gc.collect()

        total_embeddings = len(passages)
        logger.info(f"✓ Will index {total_embeddings} passages")
        logger.info(f"  Embedding dimension: {dimension}")

        # Create FAISS index
        logger.info("\nCreating FAISS index...")
        index = create_faiss_index(
            dimension=dimension,
            index_type=index_type,
            metric_type=metric_type,
            index_params=index_params,
        )

        # Train index if needed (for IVF)
        if index_type == "ivf":
            # Train on subset to save memory (standard practice for IVF)
            nlist = index_params.get("nlist", 4096)
            train_size = min(
                total_embeddings, max(nlist * 256, 1000000)
            )  # 256 samples per cluster or 1M max
            logger.info(
                f"Training IVF index on {train_size:,} samples (nlist={nlist})..."
            )

            # Sample uniformly from embeddings by loading checkpoints
            if train_size < total_embeddings:
                # Calculate which checkpoints to sample from
                sample_indices = np.random.default_rng(index_params.get("seed", 42)).choice(
                    total_embeddings, train_size, replace=False
                )
                sample_indices.sort()  # Sort for efficient loading

                train_embeddings_list = []
                current_checkpoint_idx = -1  # Initialize to invalid value
                current_checkpoint = None

                for idx in sample_indices:
                    checkpoint_idx = (idx // checkpoint_interval) * checkpoint_interval

                    # Load new checkpoint if needed
                    if checkpoint_idx != current_checkpoint_idx:
                        if current_checkpoint is not None:
                            del current_checkpoint  # Free previous
                        checkpoint_file = os.path.join(
                            checkpoint_dir, f"embeddings_{checkpoint_idx}.npy"
                        )
                        current_checkpoint = np.load(checkpoint_file)
                        current_checkpoint_idx = checkpoint_idx

                    # Get embedding from current checkpoint
                    local_idx = idx - checkpoint_idx
                    train_embeddings_list.append(current_checkpoint[local_idx])

                train_embeddings = np.vstack(train_embeddings_list)
                del current_checkpoint, train_embeddings_list
            else:
                # Use all embeddings for training (concatenate from checkpoints)
                logger.info("Loading all embeddings for training...")
                train_embeddings_list = []
                for chunk_idx in range(0, total_embeddings, checkpoint_interval):
                    checkpoint_file = os.path.join(
                        checkpoint_dir, f"embeddings_{chunk_idx}.npy"
                    )
                    if os.path.exists(checkpoint_file):
                        chunk_emb = np.load(checkpoint_file)
                        train_embeddings_list.append(chunk_emb)
                train_embeddings = np.vstack(train_embeddings_list)
                del train_embeddings_list

            index.train(train_embeddings)
            del train_embeddings  # Free memory immediately
            index.nprobe = index_params.get("nprobe", 128)
            logger.info(f"✓ Index trained with nprobe={index.nprobe}")

            # Force garbage collection
            import gc

            gc.collect()

        # Add embeddings to index - load from checkpoints to save memory
        logger.info("Adding embeddings to index from checkpoints...")

        # GPU is only beneficial for flat indices; IVF/HNSW insertion is I/O-bound
        if use_gpu and (index_type != "flat" or not hasattr(faiss, "StandardGpuResources")):
            logger.info(
                f"Using CPU insertion for {index_type} with this FAISS build"
            )
            use_gpu = False

        # Determine batch size for adding to index
        # For IVF with very large datasets, use smaller batches to avoid OOM
        # Default to checkpoint_interval (100k) to process one checkpoint at a time
        add_batch_size = index_config.get(
            "add_batch_size", checkpoint_interval
        )  # Default 100k

        # Get list of checkpoint files
        checkpoint_files = []
        for chunk_idx in range(0, total_embeddings, checkpoint_interval):
            checkpoint_file = os.path.join(
                checkpoint_dir, f"embeddings_{chunk_idx}.npy"
            )
            if os.path.exists(checkpoint_file):
                checkpoint_files.append((chunk_idx, checkpoint_file))

        logger.info(
            f"Loading embeddings from {len(checkpoint_files)} checkpoint files in batches of {add_batch_size:,}"
        )

        if use_gpu:
            # GPU mode with memory management
            gpu_chunk_size = index_config.get("gpu_chunk_size", 2000000)
            logger.info(f"Using GPU with chunk size {gpu_chunk_size:,}")

            try:
                current_batch = []
                vectors_added = 0

                for checkpoint_idx, checkpoint_file in tqdm(
                    checkpoint_files,
                    desc="Processing checkpoints (GPU)",
                    disable=not show_progress,
                ):
                    # Load checkpoint
                    chunk_embeddings = np.load(checkpoint_file)
                    current_batch.append(chunk_embeddings)

                    # Check if we should add to index
                    batch_size_current = sum(len(arr) for arr in current_batch)

                    if (
                        batch_size_current >= add_batch_size
                        or checkpoint_file == checkpoint_files[-1][1]
                    ):
                        # Concatenate current batch
                        batch_embeddings = np.vstack(current_batch)

                        # Move index to GPU and add
                        gpu_index = move_index_to_gpu(index, gpu_id=gpu_id)

                        # Add in sub-batches to GPU
                        for i in range(0, len(batch_embeddings), save_interval):
                            end_idx = min(i + save_interval, len(batch_embeddings))
                            gpu_index.add(batch_embeddings[i:end_idx])

                        # Move back to CPU
                        index = faiss.index_gpu_to_cpu(gpu_index)
                        del gpu_index

                        vectors_added += len(batch_embeddings)
                        logger.info(
                            f"Added {vectors_added:,}/{total_embeddings} vectors"
                        )

                        # Clear batch and free memory
                        del batch_embeddings, current_batch
                        current_batch = []

                        import gc

                        gc.collect()
                        torch.cuda.empty_cache()

                logger.info(f"✓ Added {index.ntotal} vectors to index (GPU)")

            except (RuntimeError, MemoryError) as e:
                logger.warning(f"GPU processing failed: {e}")
                logger.warning("Falling back to CPU-only mode...")

                # Clean up
                try:
                    del gpu_index, current_batch
                except:
                    pass
                import gc

                gc.collect()
                torch.cuda.empty_cache()

                # Fall through to CPU mode
                use_gpu = False

        if not use_gpu:
            # CPU-only mode - load and add in batches
            current_batch = []
            vectors_added = 0

            # Check if we can resume from a partial index
            partial_index_path = os.path.join(checkpoint_dir, "partial_index.bin")
            partial_meta_path = os.path.join(checkpoint_dir, "partial_index_meta.json")
            start_checkpoint_idx = 0

            if resume and start_idx == total_embeddings and os.path.exists(partial_index_path) and os.path.exists(partial_meta_path):
                logger.info("Found partial index, resuming...")
                index = faiss.read_index(partial_index_path)
                with open(partial_meta_path, "r") as f:
                    partial_meta = json.load(f)
                if partial_meta.get("signature") != signature:
                    raise ValueError("Partial FAISS index is for another corpus or preset")
                start_checkpoint_idx = partial_meta["last_checkpoint_idx"] + 1
                if index.ntotal != min(total_embeddings, start_checkpoint_idx * checkpoint_interval):
                    raise ValueError("Invalid partial FAISS index row count")
                vectors_added = index.ntotal
                logger.info(f"Resuming from checkpoint {start_checkpoint_idx}, index has {vectors_added:,} vectors")

            # Skip already processed checkpoints
            remaining_checkpoints = [(idx, file) for idx, file in checkpoint_files if idx >= start_checkpoint_idx * checkpoint_interval]

            for checkpoint_idx, checkpoint_file in tqdm(
                remaining_checkpoints,
                desc="Processing checkpoints (CPU)",
                disable=not show_progress,
                initial=start_checkpoint_idx,
                total=len(checkpoint_files)
            ):
                # Load checkpoint
                chunk_embeddings = np.load(checkpoint_file)
                current_batch.append(chunk_embeddings)

                # Check if we should add to index
                batch_size_current = sum(len(arr) for arr in current_batch)

                if (
                    batch_size_current >= add_batch_size
                    or checkpoint_file == remaining_checkpoints[-1][1]
                ):
                    # Concatenate current batch
                    batch_embeddings = np.vstack(current_batch)

                    # Add to index in sub-batches
                    for i in range(0, len(batch_embeddings), save_interval):
                        end_idx = min(i + save_interval, len(batch_embeddings))
                        index.add(batch_embeddings[i:end_idx])

                    vectors_added += len(batch_embeddings)

                    if (
                        vectors_added % (add_batch_size * 2) == 0
                        or checkpoint_file == remaining_checkpoints[-1][1]
                    ):
                        logger.info(
                            f"Added {vectors_added:,}/{total_embeddings} vectors"
                        )

                    # Save partial index every 1M vectors
                    if vectors_added % 1000000 == 0 or checkpoint_file == remaining_checkpoints[-1][1]:
                        logger.info(f"Saving partial index at {vectors_added:,} vectors...")
                        faiss.write_index(index, partial_index_path)
                        with open(partial_meta_path, "w") as f:
                            json.dump({
                                "signature": signature,
                                "vectors_added": vectors_added,
                                "last_checkpoint_idx": checkpoint_idx // checkpoint_interval,
                                "last_checkpoint_file": checkpoint_file
                            }, f, indent=2)

                    # Clear batch and free memory
                    del batch_embeddings, current_batch
                    current_batch = []

                    import gc

                    gc.collect()

            logger.info(f"✓ Added {index.ntotal} vectors to index (CPU)")

        if index.ntotal != len(passages):
            raise ValueError("FAISS index is missing passages")

        # Save index
        logger.info(f"\nSaving FAISS index to {index_path}...")
        faiss.write_index(index, index_path)
        logger.info("✓ Index saved")

        # Save metadata
        logger.info(f"Saving metadata to {metadata_path}...")
        with jsonlines.open(metadata_path, "w") as writer:
            for passage in tqdm(
                passages, desc="Saving metadata", disable=not show_progress
            ):
                writer.write(passage)
        logger.info("✓ Metadata saved")

        metadata_hash = fingerprint(metadata_path)
        sparse_saved = encoder_type == "bgem3"
        if sparse_saved:
            # Use all checkpoint chunks in dense row order, including resumed chunks.
            matrices = []
            for offset in range(0, len(passages), checkpoint_interval):
                path = Path(checkpoint_dir) / f"sparse_{offset}.npz"
                matrix = sp.load_npz(path)
                if matrix.shape[0] != min(checkpoint_interval, len(passages) - offset):
                    raise ValueError(f"Invalid sparse checkpoint: {path}")
                matrices.append(matrix)
            save_sparse(sparse_path, sp.vstack(matrices, format="csr"), metadata_hash)
            del matrices

        # Save configuration
        index_info = {
            "encoder_model": model_name,
            "encoder_type": encoder_type,
            "embedding_dimension": dimension,
            "index_type": index_type,
            "metric_type": metric_type,
            "normalize_embeddings": normalize_embeddings,
            "num_passages": len(passages),
            "index_params": index_params,
            "metadata_sha256": metadata_hash,
            "gpu_used_for_indexing": use_gpu,
            "gpu_id": gpu_id,
            "saved_on": "cpu",  # Always save on CPU for portability
            "sparse_enabled": sparse_saved,
            "sparse_file": sparse_file if sparse_saved else None,
        }

        logger.info(f"Saving index configuration to {config_path}...")
        with open(config_path, "w") as f:
            json.dump(index_info, f, indent=2)
        logger.info("✓ Configuration saved")

        # Clean up checkpoints after successful completion
        if os.path.exists(checkpoint_dir):
            import shutil

            shutil.rmtree(checkpoint_dir)
            logger.info(f"✓ Cleaned up checkpoints from {checkpoint_dir}")

        # Final summary
        logger.info(f"\n{'='*60}")
        logger.info("✓ Vector Ingestion Complete!")
        logger.info(f"{'='*60}")
        logger.info(f"Total passages: {len(passages)}")
        logger.info(f"Index size: {index.ntotal} vectors")
        logger.info(f"Embedding dimension: {dimension}")
        logger.info(f"Encoder type: {encoder_type}")
        logger.info(f"Sparse enabled: {sparse_saved}")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"  - Index: {index_file}")
        logger.info(f"  - Metadata: {metadata_file}")
        logger.info(f"  - Config: {config_file}")
        if sparse_saved:
            logger.info(f"  - Sparse: {sparse_file}")
        logger.info(f"{'='*60}")

        return True

    except Exception as e:
        logger.error(f"Failed to ingest passages: {e}")
        logger.exception(e)
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build passage indexes from TSV or JSONL")
    parser.add_argument("--config", default="pipeline/ingestion", help="Preset under cfg/")
    raise SystemExit(0 if ingest_passages(parser.parse_args().config) else 1)
