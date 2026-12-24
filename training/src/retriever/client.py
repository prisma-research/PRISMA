"""
Retriever Client - HTTP client for remote retriever server.
"""

import time
from typing import Dict, List, Optional


class RetrieverClient:
    """Client for retriever server."""

    def __init__(
        self,
        base_url: str = "http://localhost:8010",
        timeout: int = 60,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        import requests
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.session = requests.Session()

        # Check server health
        try:
            resp = self.session.get(f"{base_url}/health", timeout=10)
            resp.raise_for_status()
            self.health = info = resp.json()
            print(f"Connected to retriever server: {info['index_size']} vectors, {info['passages_count']} passages")
        except Exception as e:
            raise RuntimeError(f"Retriever server not available at {base_url}: {e}")

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        nprobe: Optional[int] = 128,
        stage1_k: Optional[int] = None,
        stage2_k: Optional[int] = None,
        hybrid_alpha: Optional[float] = None,
        use_sparse: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
        dynamic_sparse: Optional[bool] = None,
    ) -> List[Dict]:
        """Retrieve documents for a single query with retry logic."""
        payload = {"query": query, "top_k": top_k}
        if nprobe is not None:
            payload["nprobe"] = nprobe
        if stage1_k is not None:
            payload["stage1_k"] = stage1_k
        if stage2_k is not None:
            payload["stage2_k"] = stage2_k
        if hybrid_alpha is not None:
            payload["hybrid_alpha"] = hybrid_alpha
        if use_sparse is not None:
            payload["use_sparse"] = use_sparse
        if use_reranker is not None:
            payload["use_reranker"] = use_reranker
        if dynamic_sparse is not None:
            payload["dynamic_sparse"] = dynamic_sparse

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.post(
                    f"{self.base_url}/retrieve",
                    json=payload,
                    timeout=self.timeout
                )
                resp.raise_for_status()
                result = resp.json()
                docs = []
                for d in result["documents"]:
                    docs.append(
                        {
                            "title": d.get("title", ""),
                            "text": d.get("text", ""),
                            "score": d.get("score", 0.0),
                            "doc_id": d.get("doc_id"),
                            "dense_score": d.get("dense_score"),
                            "sparse_score": d.get("sparse_score"),
                            "hybrid_score": d.get("hybrid_score"),
                            "rerank_score": d.get("rerank_score"),
                        }
                    )
                return docs
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2 ** attempt)
                    time.sleep(delay)
        raise last_error

    def retrieve_batch(
        self,
        queries: List[str],
        top_k: int = 10,
        nprobe: Optional[int] = 128,
        stage1_k: Optional[int] = None,
        stage2_k: Optional[int] = None,
        hybrid_alpha: Optional[float] = None,
        use_sparse: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
        dynamic_sparse: Optional[bool] = None,
    ) -> List[List[Dict]]:
        """Retrieve documents for multiple queries with retry logic."""
        payload = {"queries": queries, "top_k": top_k}
        if nprobe is not None:
            payload["nprobe"] = nprobe
        if stage1_k is not None:
            payload["stage1_k"] = stage1_k
        if stage2_k is not None:
            payload["stage2_k"] = stage2_k
        if hybrid_alpha is not None:
            payload["hybrid_alpha"] = hybrid_alpha
        if use_sparse is not None:
            payload["use_sparse"] = use_sparse
        if use_reranker is not None:
            payload["use_reranker"] = use_reranker
        if dynamic_sparse is not None:
            payload["dynamic_sparse"] = dynamic_sparse

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.post(
                    f"{self.base_url}/retrieve_batch",
                    json=payload,
                    timeout=self.timeout * 2  # Longer timeout for batch
                )
                resp.raise_for_status()
                result = resp.json()
                out = []
                for r in result["results"]:
                    docs = []
                    for d in r["documents"]:
                        docs.append(
                            {
                                "title": d.get("title", ""),
                                "text": d.get("text", ""),
                                "score": d.get("score", 0.0),
                                "doc_id": d.get("doc_id"),
                                "dense_score": d.get("dense_score"),
                                "sparse_score": d.get("sparse_score"),
                                "hybrid_score": d.get("hybrid_score"),
                                "rerank_score": d.get("rerank_score"),
                            }
                        )
                    out.append(docs)
                return out
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2 ** attempt)
                    time.sleep(delay)
        raise last_error


def load_retriever_or_client(use_server: bool = False, server_url: str = "http://localhost:8010"):
    """Load retriever locally or connect to server."""
    if use_server:
        return RetrieverClient(server_url)
    else:
        from src.retriever.retriever import load_retriever
        return load_retriever()
