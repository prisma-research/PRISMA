"""Semantic cache for the training trace collector.

Entries can be reused within and across questions or persisted to disk.

Usage:
    from src.prism.memory_cache import MemoryCache

    # Option 1: Initialize fresh cache
    memory = MemoryCache(encoder_url="http://localhost:8010", similarity_threshold=0.85)

    # Option 2: Load existing cache from disk (for cross-run persistence)
    memory = MemoryCache.from_file(
        path="data/cache/memory.pkl",
        encoder_url="http://localhost:8010",
        similarity_threshold=0.85,
    )

    # Lookup similar question
    hit = memory.lookup("What is the capital of France?")
    if hit:
        print(f"Found match: {hit['answer']} (similarity: {hit['similarity']:.3f})")

    # Store new answer
    memory.store("What is the capital of France?", "Paris", step_idx=0)

    # Save cache to disk for future runs
    memory.save("data/cache/memory.pkl")
"""

from __future__ import annotations

import os
import pickle
import numpy as np
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from FlagEmbedding import BGEM3FlagModel
    from sentence_transformers import SentenceTransformer
    from src.prism.encoder_client import EncoderClient


class MemoryCache:
    """
    Cache subquestion answers by semantic similarity.

    This cache stores subquestion-answer pairs within a single question session
    and uses BGE-M3 embeddings to find semantically similar historical questions.
    When a match is found above the similarity threshold, the cached answer
    is returned, skipping the full R-I-S-I pipeline.

    Attributes:
        encoder: BGE-M3, SentenceTransformer, or EncoderClient for embedding questions
        threshold: Cosine similarity threshold for cache hits (default: 0.80)
        cache: List of cached question-answer pairs with metadata
        embeddings: Numpy array of cached question embeddings for fast lookup
    """

    def __init__(
        self,
        encoder: "BGEM3FlagModel | SentenceTransformer | EncoderClient | None" = None,
        encoder_url: Optional[str] = None,
        similarity_threshold: float = 0.80,
    ):
        """
        Initialize MemoryCache.

        Args:
            encoder: Local encoder (BGE-M3 or SentenceTransformer). Optional if encoder_url is provided.
            encoder_url: URL of the retriever server with /encode endpoint. Recommended for server mode.
            similarity_threshold: Minimum cosine similarity for cache hit (0.0-1.0)

        Note:
            Either encoder or encoder_url must be provided. encoder_url takes precedence.
        """
        if encoder_url:
            # Use remote encoder via HTTP
            from src.prism.encoder_client import EncoderClient
            self.encoder = EncoderClient(encoder_url)
            self._encoder_type = "remote"
        elif encoder is not None:
            # Use local encoder
            self.encoder = encoder
            self._encoder_type = self._detect_encoder_type()
        else:
            raise ValueError("Either encoder or encoder_url must be provided")

        self.threshold = similarity_threshold
        self.cache: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None

    def _detect_encoder_type(self) -> str:
        """Detect encoder type for proper encoding."""
        encoder_class = type(self.encoder).__name__
        if "BGEM3" in encoder_class or hasattr(self.encoder, "encode_queries"):
            return "bgem3"
        return "sentence_transformer"

    def encode(self, question: str) -> np.ndarray:
        """
        Encode a question into a dense vector.

        Args:
            question: The question text to encode

        Returns:
            Normalized dense embedding vector (1D numpy array)
        """
        if self._encoder_type in ("bgem3", "remote"):
            # BGEM3FlagModel and EncoderClient both return dict with 'dense_vecs'
            result = self.encoder.encode(
                [question],
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            vec = result["dense_vecs"][0]
        else:
            # SentenceTransformer
            vec = self.encoder.encode(question, normalize_embeddings=True)

        # Ensure normalized for cosine similarity via dot product
        vec = np.asarray(vec, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def lookup(self, question: str) -> Optional[Dict]:
        """
        Look up a semantically similar question in the cache.

        Args:
            question: The question to look up

        Returns:
            Dict with match info if found above threshold, None otherwise:
            - matched_question: The cached question text
            - answer: The cached answer
            - similarity: Cosine similarity score
            - original_step: The step index where this was originally answered
        """
        if not self.cache or self.embeddings is None:
            return None

        query_emb = self.encode(question)

        # Compute cosine similarity via dot product (vectors are normalized)
        similarities = np.dot(self.embeddings, query_emb)
        max_idx = int(np.argmax(similarities))
        max_sim = float(similarities[max_idx])

        if max_sim >= self.threshold:
            hit = self.cache[max_idx]
            return {
                "matched_question": hit["question"],
                "answer": hit["answer"],
                "similarity": max_sim,
                "original_step": hit["step_idx"],
            }
        return None

    def store(self, question: str, answer: str, step_idx: int) -> None:
        """
        Store a question-answer pair in the cache.

        Args:
            question: The subquestion text
            answer: The answer to cache
            step_idx: The step index in the current question's plan
        """
        emb = self.encode(question)
        self.cache.append({
            "question": question,
            "answer": answer,
            "step_idx": step_idx,
        })

        # Update embeddings matrix
        if self.embeddings is None:
            self.embeddings = emb.reshape(1, -1)
        else:
            self.embeddings = np.vstack([self.embeddings, emb])

    def clear(self) -> None:
        """Clear all cached entries (call when starting a new question)."""
        self.cache = []
        self.embeddings = None

    def __len__(self) -> int:
        """Return number of cached entries."""
        return len(self.cache)

    def get_stats(self) -> Dict:
        """
        Get cache statistics.

        Returns:
            Dict with cache statistics
        """
        return {
            "size": len(self.cache),
            "threshold": self.threshold,
            "encoder_type": self._encoder_type,
        }

    def save(self, path: str) -> None:
        """
        Save cache to disk for persistence across runs.

        Args:
            path: File path to save the cache (e.g., "data/cache/memory.pkl")
        """
        # Ensure directory exists
        os.makedirs(os.path.dirname(path), exist_ok=True)

        data = {
            "cache": self.cache,
            "embeddings": self.embeddings,
            "threshold": self.threshold,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str) -> None:
        """
        Load cache from disk.

        Args:
            path: File path to load the cache from
        """
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.cache = data["cache"]
        self.embeddings = data["embeddings"]
        # Note: threshold is kept from __init__, not loaded from file

    @classmethod
    def from_file(
        cls,
        path: str,
        encoder: "BGEM3FlagModel | SentenceTransformer | EncoderClient | None" = None,
        encoder_url: Optional[str] = None,
        similarity_threshold: float = 0.85,
    ) -> "MemoryCache":
        """
        Create MemoryCache instance, loading existing cache from file if available.

        Args:
            path: File path to load cache from (if exists)
            encoder: Local encoder (optional if encoder_url is provided)
            encoder_url: URL of encoder service (recommended)
            similarity_threshold: Similarity threshold for cache hits

        Returns:
            MemoryCache instance (with loaded data if file exists)
        """
        instance = cls(
            encoder=encoder,
            encoder_url=encoder_url,
            similarity_threshold=similarity_threshold,
        )
        if os.path.exists(path):
            instance.load(path)
        return instance
