# PRISMA

[![arXiv](https://img.shields.io/badge/arXiv-2601.05465-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2601.05465v3)
[![Hugging Face weights](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Ameame1002/PRISMA)

PRISMA breaks a multi-hop question into searches, checks the evidence at each step and reviews the final answer when needed.

![PRISMA pipeline overview](assets/overview.png)

[Setup](PRISMA_pipeline.md#setup) · [Retrieval](retrieval/README.md) · [Training](training/README.md) · [License](LICENSE)

## Quick start

Use Python 3.10+ from the repository root. [Start the three agents and retriever](PRISMA_pipeline.md#setup), then run the client.

```bash
python -m pip install -r requirements.txt
python run.py --question "What is the capital of the country that Lyon belongs to?"
```

## Batch inference

Use one question per line in `questions.jsonl`.

```json
{"question":"Which country is Lyon in?"}
```

Put accepted answers in a separate `references.jsonl` file for scoring.

```json
{"question":"Which country is Lyon in?","answers":["France","French Republic"]}
```

```bash
python run.py --input questions.jsonl --output predictions.jsonl
python score.py --gold references.jsonl --predictions predictions.jsonl
```

Memory is off by default. Add `--enable-memory` to reuse answers across questions in one batch (default cross-question threshold `0.675`; pass `--memory-threshold 0.85` for stricter matching). Pass `--no-final-review` to return the last hop answer directly without selective final-answer review. See [PRISMA pipeline](PRISMA_pipeline.md#final-answer-review) for details.

## Released checkpoints

The [Hugging Face model hub](https://huggingface.co/Ameame1002/PRISMA) hosts the finalized BF16 checkpoints (`PRISMA-Planner-Qwen3-4B`, `PRISMA-Solver-Qwen3-4B`, and `PRISMA-Inspector-Qwen3-4B`) together with their training logs. All presets under [`training/cfg/`](training/cfg/training.json) reproduce the exact training configurations of these checkpoints (see [Training](training/README.md)).

## Knowledge corpus

Retrieval uses the standard 21M-passage DPR Wikipedia dump (`21,015,324` passages from the December 2018 English Wikipedia snapshot), available directly from [Meta DPR (`psgs_w100.tsv.gz`, ~4.4 GB compressed)](https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz) ([facebookresearch/DPR](https://github.com/facebookresearch/DPR)), indexed with [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) and reranked with [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3). See [Retrieval](retrieval/README.md#setup) and [Training](training/README.md#prepare-training-inputs) for download and indexing commands.

## Offline tests

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q tests
```

## Citation

```bibtex
@article{liu2026prisma,
  title = {{PRISMA}: A Schema-Coordinated Multi-Agent Framework for Open-Domain Multi-Hop Question Answering},
  author = {Yu Liu and Wenxiao Zhang and Cong Cao and Fangfang Yuan and Hao Peng and Yanbing Liu and Jin B. Hong and Zhiyuan Ma and Bowen Zhou},
  year = {2026},
  journal = {arXiv:2601.05465}
}
```

## License and attribution

- **Code:** [MIT License](LICENSE).
- **Model checkpoints:** Built with Qwen; fine-tuned from [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and released on [Hugging Face](https://huggingface.co/Ameame1002/PRISMA) under [Apache License 2.0](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE).
- **Evaluation datasets:** Third-party benchmarks under `evaluation/` retain their upstream licenses and attributions (see [evaluation/README.md](evaluation/README.md)).
- **Paper figure:** `assets/overview.png` adapts Figure 1 of the paper (`© 2026 IEEE`) and retains the paper's copyright terms rather than the repository's MIT License.
