# PRISMA pipeline

## Setup

Run commands from the repository root. Use separate environments for the client, vLLM and retrieval.

### Download weights

```bash
python -m pip install -r requirements.txt huggingface_hub==0.36.2
hf download Ameame1002/PRISMA --local-dir weights
python scripts/check_weights.py weights --all-files
```

The verifier checks the three model directories against the [release manifest](scripts/checkpoints.json).

### Start the services

Install a Qwen3-compatible version of vLLM. Run each server in a separate terminal. The example assigns GPUs 0–2 to the agents and GPU 3 to [retrieval](retrieval/README.md#setup).

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve weights/PRISMA-Planner-Qwen3-4B --served-model-name planner --host 127.0.0.1 --port 32701 --dtype bfloat16 --max-model-len 8192 --seed 42
CUDA_VISIBLE_DEVICES=1 vllm serve weights/PRISMA-Solver-Qwen3-4B --served-model-name solver --host 127.0.0.1 --port 32702 --dtype bfloat16 --max-model-len 8192 --seed 42
CUDA_VISIBLE_DEVICES=2 vllm serve weights/PRISMA-Inspector-Qwen3-4B --served-model-name inspector --host 127.0.0.1 --port 32703 --dtype bfloat16 --max-model-len 8192 --seed 42
```

Follow the [retrieval setup](retrieval/README.md#setup) to download the 21M-passage [DPR Wikipedia corpus (`psgs_w100.tsv.gz`)](https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz), build the BGE-M3 index, and start the fourth service on port 32704. Check that the model names are `planner`, `solver` and `inspector`, and that retrieval reports `healthy` in `3stage` mode.

```bash
for port in 32701 32702 32703; do
  curl -fsS "http://127.0.0.1:$port/v1/models"
done
curl -fsS http://127.0.0.1:32704/health
```

Run the [client](README.md#quick-start) once all four services are ready.

<details>
<summary>Inspector compatibility with older loaders</summary>

Check that the loader reads `rope_parameters.rope_theta` as 5,000,000. If it only reads the top-level `rope_theta`, set that field to `5000000` in a separate serving copy.

If Transformers 4.x rejects the list-valued `extra_special_tokens`, create a compatible tokenizer copy in the client environment.

```bash
python -m pip install transformers==4.57.6 tokenizers==0.22.2
python scripts/check_weights.py weights --transformers4-tokenizer weights/inspector-tokenizer-v4
```

Add `--tokenizer weights/inspector-tokenizer-v4` to the Inspector command. The verifier checks the vocabulary and chat template against the downloaded files.

</details>

## Final-answer review

By default (`--final-review`), `run.py` runs an optional selective final-answer review (`src/pipeline/prisma_synthesis.py`) after the last hop to consolidate already-retrieved evidence across hops. The review triggers at most once per question only when deterministic chain-risk flags are raised (such as an empty plan, a hop refusal, a repeated bridge answer, a rewritten last subquestion, exhausted expansion, or an answer span absent from the final hop's documents), and skips direct yes/no verdicts. It reads only passages already retrieved during the run, preserves the original hop answer (including abstention) whenever the review response is empty or abstains, and never modifies Memory entries.

Pass `--no-final-review` to bypass this stage and return the last selected hop answer directly (strict hop-by-hop execution as in Algorithm 1):

```bash
python run.py --input questions.jsonl --output predictions.jsonl --no-final-review
```

## Memory

Use the same services, seed and ordered [input files](README.md#batch-inference) for both runs. Choose new output paths.

```bash
python run.py --input questions.jsonl --output off.jsonl --no-memory --seed 42 --measure
python run.py --input questions.jsonl --output on.jsonl --enable-memory --seed 42 --measure
python score.py --gold references.jsonl --predictions off.jsonl
python score.py --gold references.jsonl --predictions on.jsonl
```

`CrossQuestionMemory` in `run.py` defaults to `--memory-threshold 0.675`, matching the cross-question-only caching setup in Fig. 4 of the paper. The underlying `Memoize` class defaults to `0.85` (Table V), which can be selected explicitly with `--enable-memory --memory-threshold 0.85`.

Each run starts with an empty cache. Only completed questions contribute hop answers. Final review leaves cached answers unchanged.

Warm up the services before timing. The summary on standard error reports mean latency, model calls, retrievals and cache hits per lookup. It includes final review and cache operations and excludes startup, file I/O and scoring. Compute the reduction in mean latency as `100 * (1 - mean_on / mean_off)`.

## Trace collection

The [trace collector](src/pipeline/collect_reflector_data_v35.py) records individual inspection steps and returns the last selected hop answer before final review. Use [run.py](run.py) for end-to-end evaluation.

```bash
python src/pipeline/collect_reflector_data_v35.py \
    --data-path questions.jsonl \
    --retrieval-mode 3stage --stage1-k 100 --stage2-k 30 --top-k 10 \
    --max-retrieval-expansion 4 --max-accumulated-docs 20 \
    --solver-max-docs 20 --posthoc-max-expansion 4 \
    --ref-max-chars 0 --context-inspector-max-docs 20 \
    --reasoning-inspector-max-docs 20 --use-retriever-server
```

The collector also permits reuse within a question when `--enable-memory` is set. Its first repair can follow a reasoning error with available passages. The main runner requires a missing-evidence diagnosis. Keep traces local and held-out questions separate from training.

## Reproducibility notes

- **Released checkpoints:** The public Hugging Face checkpoints correspond to the finalized release training runs—including SFT warm-start plus 200-step single-GPU `stage_match_reward` GRPO for the Inspector (improving output-format adherence and error-stage precision) and 2-GPU gradient-accumulated GRPO (`grad_accum=64`, global batch 512, peak LR `1e-6`) for the Planner. All presets under [`training/cfg/`](training/cfg/training.json) and the published CSV logs match these weights directly.
- **Evaluation splits and operating modes:** `evaluation/musique/` provides the 500-question main evaluation split. Separate analyses in the paper use dedicated subsets and serving setups (such as a 100-question subset for sensitivity sweeps and a 1,000-question split for cross-question memory and latency measurements), so metrics should be compared within the same split and configuration (`--final-review` vs. `--no-final-review`, and `--memory-threshold 0.675` vs. `0.85`).
- **Per-hop inspection vs. full module ablation:** In trajectory-level repair statistics, pre-repair accuracy records the last hop's initial answer *within* Inspector-guided runs—where earlier hops have already benefited from context and reasoning inspection—and is therefore distinct from removing the Inspector across all hops (`w/o Inspector`).
