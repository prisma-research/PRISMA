#!/usr/bin/env python3
"""
Retriever Server - FastAPI service for document retrieval.

This server loads the retriever once and serves multiple clients,
avoiding the need to reload 21M passages for each evaluation.

Usage:
    python src/retriever/server.py --port 8010
    python src/retriever/server.py --port 8010 --device cpu
"""

import argparse
import os
import sys
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Add project root to path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

app = FastAPI(title="Retriever Server", version="1.0.0")

# Global retriever instance
retriever = None


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 10
    nprobe: int = 128
    stage1_k: Optional[int] = None
    stage2_k: Optional[int] = None
    hybrid_alpha: float = 0.65
    use_sparse: bool = True
    use_reranker: bool = True
    dynamic_sparse: bool = True


class RetrieveBatchRequest(BaseModel):
    queries: List[str]
    top_k: int = 10
    nprobe: int = 128
    stage1_k: Optional[int] = None
    stage2_k: Optional[int] = None
    hybrid_alpha: float = 0.65
    use_sparse: bool = True
    use_reranker: bool = True
    dynamic_sparse: bool = True


class Document(BaseModel):
    title: str = ""
    text: str = ""
    score: float = 0.0
    doc_id: Optional[int] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    hybrid_score: Optional[float] = None
    rerank_score: Optional[float] = None


class RetrieveResponse(BaseModel):
    documents: List[Document]
    query: str


class RetrieveBatchResponse(BaseModel):
    results: List[RetrieveResponse]


class EncodeRequest(BaseModel):
    """Encode request for answer reuse."""
    texts: List[str]


class EncodeResponse(BaseModel):
    """Encode response with dense vectors."""
    dense_vecs: List[List[float]]


@app.get("/health")
async def health():
    """Health check endpoint."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not loaded")
    return {
        "status": "healthy",
        "index_size": retriever.index.ntotal,
        "dataset_name": retriever.dataset_name,
        "device": retriever.device,
        "passages_count": len(retriever.passages),
    }


def _search(request, query: str):
    """Use preset values for options omitted by the client."""
    params = request.model_dump(exclude={"query", "queries"})
    for key, value in retriever.request_defaults.items():
        if key in params and key not in request.model_fields_set and value is not None:
            params[key] = value
    return retriever.retrieve(query=query, **params)


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(request: RetrieveRequest):
    """Retrieve documents for a single query."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not loaded")

    docs = _search(request, request.query)

    return RetrieveResponse(
        query=request.query,
        documents=[
            Document(
                title=doc.get("title", ""),
                text=doc.get("text", doc.get("contents", doc.get("paragraph_text", ""))),
                score=doc.get("hybrid_score", doc.get("score", 0.0)),
                doc_id=doc.get("doc_id"),
                dense_score=doc.get("dense_score"),
                sparse_score=doc.get("sparse_score"),
                hybrid_score=doc.get("hybrid_score"),
                rerank_score=doc.get("rerank_score"),
            )
            for doc in docs
        ]
    )


@app.post("/retrieve_batch", response_model=RetrieveBatchResponse)
async def retrieve_batch(request: RetrieveBatchRequest):
    """Retrieve documents for multiple queries."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not loaded")

    results = []
    for query in request.queries:
        docs = _search(request, query)
        results.append(RetrieveResponse(
            query=query,
            documents=[
                Document(
                    title=doc.get("title", ""),
                    text=doc.get("text", doc.get("contents", doc.get("paragraph_text", ""))),
                    score=doc.get("hybrid_score", doc.get("score", 0.0)),
                    doc_id=doc.get("doc_id"),
                    dense_score=doc.get("dense_score"),
                    sparse_score=doc.get("sparse_score"),
                    hybrid_score=doc.get("hybrid_score"),
                    rerank_score=doc.get("rerank_score"),
                )
                for doc in docs
            ]
        ))

    return RetrieveBatchResponse(results=results)


@app.post("/encode", response_model=EncodeResponse)
async def encode(request: EncodeRequest):
    """Encode texts to dense vectors (for answer reuse)."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not loaded")

    if not hasattr(retriever, 'encoder') or retriever.encoder is None:
        raise HTTPException(status_code=503, detail="Encoder not available")

    if not request.texts:
        return EncodeResponse(dense_vecs=[])

    try:
        # Use retriever's encoder
        if hasattr(retriever.encoder, 'encode'):
            result = retriever.encoder.encode(
                request.texts,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            dense_vecs = result["dense_vecs"].tolist()
        else:
            # SentenceTransformer fallback
            vecs = retriever.encoder.encode(request.texts, normalize_embeddings=True)
            dense_vecs = vecs.tolist()

        return EncodeResponse(dense_vecs=dense_vecs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Encoding failed: {str(e)}")


def load_retriever_instance(
    device: Optional[str] = None,
    preload_reranker: bool = False,
    config: str = "retriever/config",
):
    """Load the configured corpus and encoder before accepting requests."""
    global retriever
    from src.retriever.retriever import load_retriever

    retriever = load_retriever(config, device=device)
    print(f"Corpus: {retriever.dataset_name}, device: {retriever.device}")
    print(f"Retriever loaded: {retriever.index.ntotal} vectors, {len(retriever.passages)} passages")

    # Pre-load reranker to fail early if OOM would occur
    if preload_reranker:
        print("Pre-loading reranker model...")
        retriever._load_reranker()
        if retriever.reranker is not None:
            print("✓ Reranker pre-loaded successfully")
        else:
            raise RuntimeError("Reranker preload failed")


def main():
    parser = argparse.ArgumentParser(description="Retriever Server")
    parser.add_argument("--port", type=int, default=8010, help="Server port")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument("--device", help="Override encoder device (cpu or cuda:N)")
    parser.add_argument("--config", default="retriever/config", help="Preset under cfg/")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    parser.add_argument("--preload-reranker", action="store_true",
                        help="Pre-load reranker model at startup (uses more memory but detects OOM early)")
    parser.add_argument("--no-reranker", action="store_true",
                        help="Disable reranker completely (saves ~3GB memory)")
    parser.add_argument("--no-sparse", action="store_true",
                        help="Disable sparse matrix loading (saves ~13GB memory, stage 2 will use dynamic sparse)")
    args = parser.parse_args()

    # Set env var to control sparse loading before importing retriever
    if args.no_sparse:
        import os
        os.environ["RETRIEVER_SKIP_SPARSE"] = "1"

    # Load retriever before starting server
    load_retriever_instance(args.device, args.preload_reranker, args.config)

    # Disable reranker if requested (saves ~3GB memory)
    if args.no_reranker:
        print("⚠ Reranker disabled via --no-reranker flag")
        retriever.reranker = "disabled"  # Marker to skip loading

    # Start server
    import uvicorn

    print(f"\nStarting retriever server on {args.host}:{args.port}")
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="info"
    )


if __name__ == "__main__":
    main()
