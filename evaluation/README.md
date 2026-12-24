# Evaluation datasets

These 2,875 questions across 10 datasets support comparisons on a fixed development set. Use a separate held-out set to assess generalization.

Each folder contains two files in matching order.

- `questions.jsonl` contains only the question text for inference.
- `references.jsonl` contains the ID, question text and accepted answers for scoring.

Start the [inference services](../PRISMA_pipeline.md#setup), then run from the repository root.

```bash
d=evaluation/musique
python run.py --input "$d/questions.jsonl" --output predictions.jsonl
python score.py --gold "$d/references.jsonl" --predictions predictions.jsonl
```
