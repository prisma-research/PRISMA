# Training PRISMA

Run the commands in this guide from `training/`.

## Released checkpoint training summary

All presets in [`cfg/training.json`](cfg/training.json) match the finalized checkpoints published on [Hugging Face](https://huggingface.co/Ameame1002/PRISMA) and their accompanying CSV training logs:

| Agent | Procedure | Prompts | GPUs | Batch (dev × accum) | Peak LR / Schedule | Steps | Reward |
| --- | --- | --- | ---: | ---: | --- | ---: | --- |
| **Planner** | GRPO (ms-swift) | 8,563 (2 ep) | 2 | 4 × 64 (global 512) | `1e-6` / cosine (10% warmup) | 266 | 6 role-specific rewards |
| **Solver** | GRPO (ms-swift) | 20,000 (1 ep) | 4 | 4 × 32 (global 512) | `3e-6` / cosine (10% warmup) | 312 | 3 role-specific rewards |
| **Inspector** | SFT → GRPO (TRL 1.6) | 4,937 SFT → 2,642 GRPO | 1 | SFT 1 × 16; GRPO 8 × 4 (global 32) | SFT `1e-5`; GRPO `3e-6` / linear (Adafactor) | 617 SFT + 200 GRPO | Graded asymmetric `stage_match_reward` (`-1.0` to `1.2`) |

> **Release note:** All presets below correspond directly to the released Hugging Face checkpoints and CSV training logs, including the SFT warm-start + `stage_match_reward` GRPO recipe for the Inspector (1 GPU, 200 steps) and 2-GPU gradient-accumulated training for the Planner (peak LR `1e-6`, global batch 512).

## Inspector

Train a supervised checkpoint, then pass it to the 200-step GRPO launcher.
Use Python 3.12 with PyYAML to inspect the settings offline.

```bash
bash scripts/inspector/sft.sh --dry-run
bash scripts/inspector/grpo.sh --dry-run
```

### Install and prepare data

Use a separate Python 3.12 environment with [TRL 1.6](requirements-inspector.txt).
Keep the base model, input data and outputs on local storage.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inspector.txt
```

Prepare two JSONL files from the same training decisions. Reserve held-out
questions for scoring.

- SFT expects 4,937 conversations. Each `messages` list contains system,
  user and assistant turns. The assistant supplies `<error_stage>` and
  `<explanation>`. Use `OK` for the explanation when the stage is `none`.
- GRPO expects a unique string `id`, system and user turns in `messages`,
  `phase` and `gold_error_stage`. It selects all 1,742 error cases and
  the first 900 `none` cases by ascending string ID.

| Phase | Valid stages |
|---|---|
| `ref1` or `plan_retrieval` | `none`, `subquestion`, `retrieval` |
| `ref2` or `execution` | `none`, `reasoning`, `extraction` |

### Validate and train

The first two commands check the inputs offline. The remaining two start
single-GPU jobs. Use new output directories for each run. When starting
from an existing SFT model, supply its directory to the GRPO launcher.

```bash
bash scripts/inspector/sft.sh --dry-run --model models/Qwen3-4B-Instruct --dataset data/inspector_sft.jsonl --output-dir checkpoints/Inspector-SFT
bash scripts/inspector/grpo.sh --check-data --dataset data/inspector_grpo.jsonl
CUDA_VISIBLE_DEVICES=0 bash scripts/inspector/sft.sh --model models/Qwen3-4B-Instruct --dataset data/inspector_sft.jsonl --output-dir checkpoints/Inspector-SFT
CUDA_VISIBLE_DEVICES=0 bash scripts/inspector/grpo.sh --model checkpoints/Inspector-SFT/checkpoint-617 --dataset data/inspector_grpo.jsonl --output-dir checkpoints/Inspector-GRPO-200
```

## Planner and Solver

Use a separate ms-swift environment for the [reference training presets](cfg/training.json).
Use `--dry-run` to preview the GRPO and SFT settings.

The optional inference presets resolve model paths from `training/`.
For the public Planner and Solver, link or copy the model directories
from the [checkpoint download](../PRISMA_pipeline.md#download-weights)
into `training/checkpoints/`. Keep the names `PRISMA-Planner-Qwen3-4B`
and `PRISMA-Solver-Qwen3-4B`. For local models, set the path in the
selected YAML preset.

### Prepare training inputs

Use a CUDA environment compatible with the PyTorch and vLLM builds in
[requirements.txt](requirements.txt). Install FlashAttention after PyTorch.

```bash
conda env create -f environment.yml
conda activate prisma-training
python -m pip install flash-attn==2.8.3 --no-build-isolation
bash scripts/preprocess/download.sh
bash scripts/preprocess/process.sh
```

The preprocessing scripts form candidate pools from the training splits
of HotpotQA, 2WikiMultiHopQA and MuSiQue. The Solver pool can contain up to
25,000 candidates. Development records for evaluation are written separately.
Planner preprocessing uses annotated decompositions when available and
estimates subquestion counts for unmatched examples. To supply annotations,
run `python -m src.preprocess.dataset.planner_dataset_generator --annotated-data-path PATH`
after preparing the Solver pool. The reward code accepts numeric citation lists and document tags.

For corpus preparation, download the 21M-passage DPR Wikipedia split
([`psgs_w100.tsv.gz`](https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz)
from [facebookresearch/DPR](https://github.com/facebookresearch/DPR)), unpack it
to `data/psgs_w100.tsv`, and run `python -m src.preprocess.corpus.ingest`:

```bash
mkdir -p data
curl -L https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz -o data/psgs_w100.tsv.gz
gzip -d data/psgs_w100.tsv.gz
python -m src.preprocess.corpus.ingest
```

To rebuild the sparse index separately, run `bash scripts/preprocess/run_sparse_build_multigpu.sh`.

For MultiHopRAG, prepare `data/corpus/multihoprag/corpus.jsonl` with
`id`, `title` and `text`. Run `python -m src.preprocess.corpus.ingest --config pipeline/ingestion_multihoprag`
followed by `python -m src.retriever.run_eval --config retriever/eval_multihoprag`
with the labeled evaluation file specified in the preset.

For saved plans, run `python -m src.retriever.run_eval --config retriever/eval_pregenerated --dataset questions.jsonl --planner-outputs planner.jsonl`.
Supply one `question` and a list of `subquestions` per plan. Both files must cover the same questions.

Use the following commands to prepare the inputs for the expert models.
Supply the held-out questions as JSONL with one `question` field per record.
Repeat `--held-out` for additional files. Omitting this flag skips the overlap check.

```bash
python -m src.train.paper_data Planner data/data_train/planner_grpo/planner_grpo_train.jsonl --held-out data/held_out.jsonl
python -m src.train.paper_data Solver data/data_train/grpo/grpo_25000.jsonl --held-out data/held_out.jsonl
```

The selector excludes exact matches after Unicode, case and whitespace
normalization. It samples surplus rows without replacement using seed 42
and preserves input order. It stops on invalid records, insufficient eligible
rows or an existing destination. Save the printed SHA-256 digests with the run.

### Train the experts

Start the [Planner judge](scripts/server/SERVER_SCRIPTS_GUIDE.md) on
a separate device. The following example uses GPU 4 for the judge, GPUs 0–1
for Planner GRPO, and GPUs 0–3 for Solver GRPO in sequence.

```bash
JUDGE_GPU=4 bash scripts/server/judge.sh
CUDA_VISIBLE_DEVICES=0,1 bash scripts/planner/grpo.sh
bash scripts/server/judge.sh --stop
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/solver/grpo.sh
```

For optional Solver variants, generate the alternate message format with
`bash scripts/data_processing/convert_all_versions.sh --versions v1`. Inspect `bash scripts/solver/grpo_lora.sh --dry-run`
or `bash scripts/solver/grpo_with_judge.sh --dry-run`. The latter uses a
[separate judge](scripts/server/SERVER_SCRIPTS_GUIDE.md#optional-judges) to check trace consistency.

### Collecting and formatting Inspector data

Freeze the trained experts and collect trajectories with the
[trajectory collector](scripts/exp/collect_reflector_data.sh) for an explicit
input file. Keep held-out evaluation questions strictly separate from training.

For scored traces, supply one unique `question` and a list of `answers`
per JSONL row. The collector also accepts `answer` or `ground_truth` and
optional `answer_aliases`. It validates references before inference and
uses the [offline scorer](../score.py) for EM and F1. Trace scores range
from 0 to 1. For questions without labels, use [run.py](../run.py).

For Inspector annotation, pass measured trace outcomes with `--outcomes`.
The judge checks each `exact_match` against the final answer and references.
The optional `--heuristic` mode records `estimated_match` from the predicted
error stage. Keep these estimates separate from evaluation scores.

### Optional Inspector SFT with ms-swift

[Start the training services](scripts/server/SERVER_SCRIPTS_GUIDE.md) and use labeled
training questions. The collector discovers model names on ports 8001–8003
and sends retrieval requests to the training service on port 8010.

```bash
bash scripts/exp/collect_reflector_data.sh --data-path data/data_train/trajectory_questions.jsonl
bash scripts/inspector/run_full_pipeline.sh "$RUN_DIR"
bash scripts/inspector/sft_swift.sh --dry-run
```

Set `RUN_DIR` to the timestamped directory printed by the first command.
The second command selects decisions marked good from trajectories with
measured EM of 1. It writes `data/data_train/inspector/em1_inspector_sft_train.jsonl`.
Remove `--dry-run` to train. After SFT, pass the resulting checkpoint to
`bash scripts/inspector/grpo.sh --model PATH --dataset DATA` (or use
[auto_grpo_after_sft.sh](scripts/inspector/auto_grpo_after_sft.sh)).

## Offline tests

Run the full suite in the ms-swift environment with the preprocessing dependencies.

```bash
python -m pytest -q tests
```
