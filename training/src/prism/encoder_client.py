"""
EncoderClient: HTTP client for remote encoder service.

Calls the /encode endpoint of retriever server to get dense embeddings.
Compatible with BGEM3FlagModel's encode interface.

Usage:
    from src.prism.encoder_client import EncoderClient

    client = EncoderClient("http://localhost:8010")
    result = client.encode(["What is the capital of France?"])
    # result = {"dense_vecs": np.ndarray}
"""

from __future__ import annotations

import numpy as np
import requests
from typing import Dict, List, Union


class EncoderClient:
    """HTTP client for remote BGE-M3 encoder service."""

    def __init__(self, url: str = "http://localhost:8010", timeout: int = 30):
        """
        Initialize EncoderClient.

        Args:
            url: Base URL of the retriever server (default: http://localhost:8010)
            timeout: Request timeout in seconds (default: 30)
        """
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()

    def encode(
        self,
        texts: Union[str, List[str]],
        return_dense: bool = True,
        return_sparse: bool = False,
        return_colbert_vecs: bool = False,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        """
        Encode texts to dense vectors via HTTP.

        Compatible with BGEM3FlagModel's encode interface.

        Args:
            texts: Single text or list of texts to encode
            return_dense: Return dense vectors (always True for this client)
            return_sparse: Ignored (sparse not supported via HTTP)
            return_colbert_vecs: Ignored (ColBERT not supported via HTTP)
            **kwargs: Additional arguments (ignored)

        Returns:
            Dict with "dense_vecs" key containing numpy array of shape (n, dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        try:
            resp = self._session.post(
                f"{self.url}/encode",
                json={"texts": texts},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()

            dense_vecs = np.array(data["dense_vecs"], dtype=np.float32)
            return {"dense_vecs": dense_vecs}

        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Failed to connect to encoder at {self.url}: {e}")

    def health_check(self) -> bool:
        """Check if the encoder server is healthy."""
        try:
            resp = self._session.get(f"{self.url}/health", timeout=5)
            return resp.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def __repr__(self) -> str:
        return f"EncoderClient(url='{self.url}')"
