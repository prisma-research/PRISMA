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

Memory is off by default. Add `--enable-memory` to reuse answers across questions in one batch. See [Memory settings and timing](PRISMA_pipeline.md#memory) for a paired comparison.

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
