# Solver judge prompts

The judge evaluates trace consistency. The [offline scorer](../../../../score.py) measures final answer correctness.

| Prompt | Plan and reasoning | Receipts and reasoning | Reasoning and answer |
|---|---|---|---|
| [v1](v1_judge_prompt.py) | Yes | Yes | Yes |
| [v2](v2_judge_prompt.py) | — | Yes | Yes |
| [v3](v3_judge_prompt.py) | Yes | — | Yes |
| [v4](v4_judge_prompt.py) | — | — | Yes |

Each template takes `query`, numbered `docs` and `model_output`. The judge returns XML under `<evaluation>` and can also check whether the cited passages support the claims.
