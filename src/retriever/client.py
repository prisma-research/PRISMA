"""
Retriever Client - HTTP client for three-stage retriever server.
"""

import time
from typing import Dict, List


class RetrieverClient:
    """Client for three-stage retriever server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:32704",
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
        except Exception as e:
            raise RuntimeError(f"Retriever server not available at {base_url}: {e}") from e

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        nprobe: int = 128,
        stage1_k: int = 100,
        stage2_k: int = 30,
        hybrid_alpha: float = 0.65,
        use_sparse: bool = True,
        use_reranker: bool = True,
        include_metadata: bool = False,
        **kwargs,
    ) -> List[Dict]:
        """Retrieve documents with three-stage cascade via server."""
        payload = {
            "query": query,
            "top_k": top_k,
            "nprobe": nprobe,
            "stage1_k": stage1_k,
            "stage2_k": stage2_k,
            "hybrid_alpha": hybrid_alpha,
            "use_sparse": use_sparse,
            "use_reranker": use_reranker,
        }
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.post(
                    f"{self.base_url}/retrieve",
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                result = resp.json()
                if include_metadata:
                    keys = (
                        "title",
                        "text",
                        "score",
                        "doc_id",
                        "dense_score",
                        "sparse_score",
                        "hybrid_score",
                        "rerank_score",
                    )
                    return [
                        {key: d[key] for key in keys if key in d}
                        for d in result["documents"]
                    ]
                return [
                    {"title": d["title"], "text": d["text"], "score": d["score"]}
                    for d in result["documents"]
                ]
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2**attempt)
                    time.sleep(delay)
        raise last_error
