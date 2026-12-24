"""
Retriever module for document search.

This module provides:
- HybridRetriever: Core retriever using FAISS and BGE-M3
- load_retriever: Convenience function to load retriever from config
- RetrieverClient: HTTP client for remote retriever server
"""

from src.retriever.retriever import HybridRetriever, load_retriever
from src.retriever.client import RetrieverClient, load_retriever_or_client

__all__ = [
    "HybridRetriever",
    "load_retriever",
    "RetrieverClient",
    "load_retriever_or_client",
]
