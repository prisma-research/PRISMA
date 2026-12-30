# Evaluation datasets

These 2,875 questions across 10 open-domain QA benchmarks provide a standardized evaluation suite covering three in-distribution multi-hop benchmarks (HotpotQA, 2WikiMultiHopQA, and MuSiQue, sampled from public dev splits where test labels are withheld) and seven out-of-distribution benchmarks (Natural Questions public dev split, Bamboogle, and five domain-specific multi-hop sets). Keep all evaluation files strictly separate from model training.

Each folder contains two files in matching order.

- `questions.jsonl` contains only the question text for inference.
- `references.jsonl` contains the ID, question text and accepted answers for scoring.

Start the [inference services](../PRISMA_pipeline.md#setup), then run from the repository root.

```bash
d=evaluation/musique
python run.py --input "$d/questions.jsonl" --output predictions.jsonl
python score.py --gold "$d/references.jsonl" --predictions predictions.jsonl
```

## Datasets and licenses

Third-party benchmarks retain their original licenses and attribution terms:

| Folder | Benchmark | Questions | Upstream license |
| --- | --- | ---: | --- |
| `hotpotqa/` | HotpotQA (Yang et al., EMNLP 2018) | 500 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `2wiki/` | 2WikiMultiHopQA (Ho et al., COLING 2020) | 500 | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| `musique/` | MuSiQue-Ans (Trivedi et al., TACL 2022) | 500 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `nq/` | Natural Questions (Kwiatkowski et al., TACL 2019) | 500 | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| `bamboogle/` | Bamboogle (Press et al., Findings of EMNLP 2023) | 125 | [MIT](https://opensource.org/licenses/MIT) |
| `chemistry/`, `food/`, `game/`, `geography/`, `music/` | PRISMA domain-specific multi-hop sets | 750 (150 each) | [MIT](../LICENSE) |

Questions derived from Wikipedia retain applicable [Wikimedia licensing terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content).
