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

Follow the [retrieval setup](retrieval/README.md#setup) to start the fourth service on port 32704. Check that the model names are `planner`, `solver` and `inspector`, and that retrieval reports `healthy` in `3stage` mode.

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

## Memory

Use the same services, seed and ordered [input files](README.md#batch-inference) for both runs. Choose new output paths.

```bash
python run.py --input questions.jsonl --output off.jsonl --no-memory --seed 42 --measure
python run.py --input questions.jsonl --output on.jsonl --enable-memory --seed 42 --measure
python score.py --gold references.jsonl --predictions off.jsonl
python score.py --gold references.jsonl --predictions on.jsonl
```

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
