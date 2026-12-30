"""Local PRISMA retrieval with a FAISS index, BGE-M3 and bge-reranker-v2-m3."""

import argparse
import json
import mmap
import os
from pathlib import Path

import numpy as np

SETTINGS = {
    "top_k": 10,
    "stage1_k": 100,
    "stage2_k": 30,
    "hybrid_alpha": 0.65,
    "nprobe": 128,
    "use_sparse": True,
    "use_reranker": True,
}


class Passages:
    """Read UTF-8 JSONL by zero-based FAISS row, optionally using byte offsets."""

    def __init__(self, path: Path, count: int, offsets: Path | None = None):
        with path.open("rb") as stream:
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        if offsets is None:
            sizes = np.fromiter(map(len, iter(self.data.readline, b"")), dtype=np.int64)
            boundaries = np.r_[0, sizes.cumsum()]
        else:
            starts = np.load(offsets, allow_pickle=False)
            if starts.dtype.kind not in "iu" or starts.shape != (count,):
                raise ValueError("Provide one integer start offset per passage")
            boundaries = np.r_[starts.astype(np.int64), len(self.data)]
        if (
            boundaries.shape != (count + 1,)
            or boundaries[0] != 0
            or np.any(np.diff(boundaries) <= 0)
        ):
            raise ValueError("Passage count or offsets do not match the index")
        self.boundaries = boundaries
        self[0]
        self[count - 1]

    def __getitem__(self, i: int) -> tuple[str, str]:
        start, end = self.boundaries[i : i + 2]
        row = json.loads(self.data[start:end])
        if not isinstance(row["title"], str) or not isinstance(row["text"], str):
            raise ValueError(f"Expected string title and text in passage {i}")
        return row["title"], row["text"]


def load_index(path: Path, threads: int):
    import faiss

    faiss.omp_set_num_threads(threads)
    index = faiss.read_index(str(path))
    if (
        index.d != 1024
        or index.metric_type != faiss.METRIC_INNER_PRODUCT
        or index.ntotal < SETTINGS["stage1_k"]
    ):
        raise ValueError("Expected a 1024-D inner-product index with >=100 passages")
    if hasattr(index, "nprobe"):
        index.nprobe = SETTINGS["nprobe"]
    elif not isinstance(index, faiss.IndexFlat):
        raise ValueError("Use a FAISS IVF or FlatIP index")
    return index


def scaled(x: np.ndarray, constant: float) -> np.ndarray:
    low, high = x.min(), x.max()
    return (x - low) / (high - low) if high > low else np.full_like(x, constant)


def hybrid(dense: np.ndarray, query: dict, docs: list[dict]):
    """Fuse dense scores with BGE-M3 lexical dot products on this candidate set."""
    tokens = [str(t) for t in query]
    matrix = np.array([[d.get(t, 0.0) for t in tokens] for d in docs], dtype=np.float64)
    sparse = matrix @ np.asarray(list(query.values()))
    alpha = SETTINGS["hybrid_alpha"]
    fused = alpha * scaled(dense, 1.0) + (1 - alpha) * scaled(sparse, 0.0)
    if not np.isfinite(fused).all():
        raise ValueError("Non-finite hybrid scores")
    return sparse, fused, np.argsort(-fused, kind="stable")[: SETTINGS["stage2_k"]]


def load_models(encoder_path: Path, reranker_path: Path, device: str):
    """Initialize both models from local weights and disable hub downloads."""
    # FlagEmbedding can initialize both heads from scratch if either is missing.
    for head in ("sparse_linear.pt", "colbert_linear.pt"):
        if not (encoder_path / head).is_file():
            raise ValueError(f"Missing BGE-M3 projection weights: {head}")
    if not reranker_path.is_dir():
        raise ValueError("Expected a local reranker directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from FlagEmbedding import BGEM3FlagModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    use_fp16 = torch.device(device).type == "cuda"
    encoder = BGEM3FlagModel(str(encoder_path), use_fp16=use_fp16, devices=[device])
    tok = AutoTokenizer.from_pretrained(reranker_path, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            reranker_path,
            local_files_only=True,
            dtype=torch.float16 if use_fp16 else torch.float32,
        )
        .to(device)
        .eval()
    )

    @torch.inference_mode()
    def rerank(query, pairs):
        # XLM-R pair format. Preserve the query, then truncate the passage.
        q = tok(query, add_special_tokens=False, truncation=True, max_length=384)
        docs = tok(pairs, add_special_tokens=False, truncation=True, max_length=512)
        prefix = [tok.cls_token_id] + q["input_ids"] + [tok.sep_token_id] * 2
        rows = [
            prefix + passage[: 511 - len(prefix)] + [tok.sep_token_id]
            for passage in docs["input_ids"]
        ]
        batch = tok.pad({"input_ids": rows}, padding=True, return_tensors="pt")
        logits = model(**batch.to(device)).logits.view(-1).float().cpu().numpy()
        if len(logits) != len(pairs) or not np.isfinite(logits).all():
            raise ValueError("Invalid cross-encoder scores")
        return 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))

    return encoder, rerank


class Retriever:
    def __init__(self, index, passages, encoder, rerank):
        self.index = index
        self.passages = passages
        self.encoder = encoder
        self.rerank = rerank

    def encode(self, texts: list[str]) -> np.ndarray:
        out = self.encoder.encode(
            texts, return_dense=True, return_sparse=False, return_colbert_vecs=False
        )
        x = np.asarray(out["dense_vecs"], dtype=np.float32)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if x.shape != (len(texts), 1024) or not np.allclose(norm, 1, atol=0.002):
            raise ValueError("Expected normalized BGE-M3 vectors")
        return x / norm

    def search(self, query: str) -> dict:
        enc = self.encoder.encode(
            [query],
            batch_size=1,
            max_length=512,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        vec = enc["dense_vecs"][0]
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        if not np.isclose(np.linalg.norm(vec), 1, atol=0.003):
            raise ValueError("Invalid query embedding")
        size = SETTINGS["stage1_k"]
        scores, indices = self.index.search(
            np.ascontiguousarray(vec.reshape(1, -1), dtype=np.float32), size
        )
        ids = indices[0].tolist()
        dense = scores[0].astype(np.float64)
        if (
            len(set(ids)) != size
            or min(ids) < 0
            or max(ids) >= self.index.ntotal
            or not np.isfinite(dense).all()
        ):
            raise ValueError("Expected 100 valid, distinct FAISS hits")

        docs = [self.passages[i] for i in ids]
        weights = self.encoder.encode(
            [f"{t}. {b}" if t else b for t, b in docs],
            batch_size=32,
            max_length=512,
            return_dense=False,
            return_sparse=True,
            return_colbert_vecs=False,
        )["lexical_weights"]
        if len(weights) != size or not any(weights):
            raise ValueError("Missing passage lexical weights")
        sparse, mixed, keep = hybrid(dense, enc["lexical_weights"][0], weights)
        pairs = [
            f"{docs[i][0]}: {docs[i][1]}" if docs[i][0] else docs[i][1] for i in keep
        ]
        pred = self.rerank(query, pairs)
        order = np.argsort(-pred, kind="stable")[: SETTINGS["top_k"]]
        documents = []
        for j in order:
            i = keep[j]
            documents.append(
                dict(
                    title=docs[i][0],
                    text=docs[i][1],
                    doc_id=ids[i],
                    score=float(pred[j]),
                    rerank_score=float(pred[j]),
                    dense_score=float(dense[i]),
                    sparse_score=float(sparse[i]),
                    hybrid_score=float(mixed[i]),
                )
            )
        return {
            "documents": documents,
            "query": query,
            "dense_top100": ids,
            "hybrid_top30": [ids[i] for i in keep],
        }


def create_app(engine: Retriever):
    from fastapi import FastAPI, HTTPException

    app = FastAPI()

    @app.get("/health")
    async def health():
        return dict(
            status="healthy",
            mode="3stage",
            index_size=engine.index.ntotal,
            passages_count=engine.index.ntotal,
            has_sparse=True,
            has_reranker=True,
            encoder_type="bgem3",
            sparse_mode="dynamic",
            parameters=SETTINGS,
            index_type=type(engine.index).__name__,
        )

    @app.post("/retrieve")
    async def retrieve(body: dict):
        query = body.get("query")
        if not isinstance(query, str) or not query.strip():
            raise HTTPException(422, "Expected a nonempty query")
        if body.keys() - SETTINGS.keys() - {"query"}:
            raise HTTPException(422, "Unexpected request field")
        for name, value in SETTINGS.items():
            if body.get(name, value) != value:
                raise HTTPException(422, f"Expected {name}={value}")
        return engine.search(query)

    @app.post("/encode")
    async def encode(body: dict):
        texts = body.get("texts")
        if (
            set(body) != {"texts"}
            or not isinstance(texts, list)
            or not texts
            or not all(isinstance(t, str) and t.strip() for t in texts)
        ):
            raise HTTPException(422, "Expected a nonempty list of nonempty strings")
        return {"dense_vecs": engine.encode(texts).tolist()}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "passages", "encoder", "reranker"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--offsets", type=Path, help="Optional NPY byte start offsets")
    parser.add_argument("--threads", type=int, default=10, help="FAISS CPU threads")
    parser.add_argument(
        "--device", default="cuda:0", help="BGE device, e.g. cpu or cuda:0"
    )
    parser.add_argument("--port", type=int, default=32704)
    args = parser.parse_args()
    import uvicorn

    index = load_index(args.index, args.threads)
    passages = Passages(args.passages, index.ntotal, args.offsets)
    encoder, rerank = load_models(
        args.encoder.resolve(), args.reranker.resolve(), args.device
    )
    engine = Retriever(index, passages, encoder, rerank)
    uvicorn.run(
        create_app(engine), host="127.0.0.1", port=args.port, timeout_keep_alive=180
    )


if __name__ == "__main__":
    main()
