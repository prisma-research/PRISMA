# Local retrieval service

Run the following commands from the release root. The service uses a CPU FAISS
index and a single device for BGE-M3 and bge-reranker-v2-m3. It reads weights
from disk with Hugging Face offline mode enabled. The repository contains no
model weights, index or Wikipedia passages.

## Setup

Use a separate Python 3.10+ environment with a PyTorch build for your device.
Install the service dependencies with `python -m pip install -r retrieval/requirements.txt`.

Download the 21M-passage DPR Wikipedia corpus
([`psgs_w100.tsv.gz`](https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz),
~4.4 GB compressed / ~13 GB uncompressed, `21,015,324` passages from
[facebookresearch/DPR](https://github.com/facebookresearch/DPR)) into `training/data/`:

```bash
mkdir -p training/data
curl -L https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz -o training/data/psgs_w100.tsv.gz
gzip -d training/data/psgs_w100.tsv.gz
```

Then run the [corpus preparation commands](../training/README.md#prepare-training-inputs)
to produce `faiss_index.bin` and `passages_metadata.jsonl` in `training/data/vector/`.
Supply four paths on your machine.

* `INDEX` points to a trusted FAISS inner-product index of normalized BGE-M3
  vectors (1024 dimensions). The reference run used a 4,096-list IVF index
  with 21,015,324 passages and 128 probes. A small FlatIP index also works
  for interface checks. It needs at least 100 rows and performs exact search.
* `PASSAGES` points to a UTF-8 JSONL file with string fields `title` and
  `text`. FAISS ID 0 maps to the first line, ID 1 to the next line, and so on.
  Keep the original indexing order. An optional `--offsets FILE` takes a
  one-dimensional NumPy integer array in NPY format containing the starting
  byte position of each line. Otherwise startup scans the file once.
* `ENCODER` is the local [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) directory,
  including its tokenizer, model weights, `sparse_linear.pt` and `colbert_linear.pt`.
* `RERANKER` is the local [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
  directory with tokenizer and sequence classifier weights.

Allow enough memory for the index plus model and metadata overhead. The
reference index alone occupies roughly 86 GB. The service memory-maps passage
text and computes lexical weights on demand.

```bash
CUDA_VISIBLE_DEVICES=3 python retrieval/server.py --index "$INDEX" --passages "$PASSAGES" \
  --encoder "$ENCODER" --reranker "$RERANKER" --device cuda:0 --port 32704
```

This example assigns GPU 3 to retrieval. Adjust the visible device for your machine.
For small local checks use `--device cpu` (FP32). CUDA uses FP16. Index,
corpus, precision and model revisions can affect the results.

## Interface

The service binds to localhost. The pipeline uses `GET /health` and
`POST /retrieve`. A query returns 100 FAISS row IDs in `dense_top100`,
30 IDs in `hybrid_top30` and 10 reranked entries in `documents`. Each entry
contains `title`, `text`, `doc_id`, `score` and the intermediate scores.
The hybrid stage combines min-max scaled dense and lexical scores with
weights 0.65 and 0.35. Requests with conflicting retrieval parameters are
rejected. `POST /encode` accepts a JSON object with a nonempty `texts` list
and returns normalized embeddings in `dense_vecs`.

```bash
curl -fsS http://127.0.0.1:32704/health
curl -fsS http://127.0.0.1:32704/retrieve -H 'Content-Type: application/json' \
  -d '{"query":"How do ice crystals form?"}'
```

## Offline smoke test

```bash
python -B -m unittest -v retrieval.test_server
```

These checks use synthetic passages, deterministic model substitutes, a tiny
FAISS index and in-process HTTP requests. They exercise ranking, metadata
alignment and API validation. No GPU, model weights or running server are
needed. The FAISS and HTTP checks are skipped if their dependencies are missing.
