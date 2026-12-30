# Training services

Run these commands from `training/` in the training environment on Linux.
The launchers use Bash, `setsid`, `curl` and `/proc`. Each service writes a log
and a process ID under `logs/`. A stop command checks both the service name
and the project directory before signalling its process group. If a port
already serves a different application, the launcher exits without taking
it over.

## Planner reward judge

```bash
bash scripts/server/judge.sh
bash scripts/server/judge.sh --stop
```

Run the stop command after Planner training. The default placement uses
devices 0–1 for Planner training and a separate device 4 for the
Qwen3-30B-A3B-Instruct-2507 reward judge at `http://127.0.0.1:8000/v1`.
Choose a different judge device with `--cuda-devices` or `JUDGE_GPU`.
In their absence, the launcher respects `CUDA_VISIBLE_DEVICES` before
using the [configuration](../../cfg/planner/judge.yaml). The judge uses a
single GPU. Cache the model first or supply a local model path with
`--model`.

## Optional judges

These helpers share port 8000. Run one judge at a time.

| Use | Start | Stop |
|---|---|---|
| Solver auxiliary rewards | `bash scripts/solver/start_judge.sh` | `bash scripts/solver/stop_judge.sh` |
| Inspector SFT quality checks | `bash scripts/inspector/start_judge_server.sh` | `bash scripts/inspector/stop_judge_server.sh` |

The Inspector SFT helper runs a local Qwen3-30B model for annotation
quality checks. Stage II GRPO trains on pre-annotated trajectory audits produced offline.

## Optional pipeline services

The training utilities use ports 8001, 8002, 8003 and 8010 for the Planner,
Solver, Inspector and Retriever. Set `WEIGHTS_DIR` to the directory holding
the three public model folders (default `../weights`), or provide specific
`PLANNER_MODEL`, `SOLVER_MODEL` and `INSPECTOR_MODEL` paths. Prepare the
retrieval assets described in [the retrieval configuration](../../cfg/retriever/config.yaml)
first. The launcher assigns separate GPUs when four devices are visible,
and shares devices for smaller setups.

```bash
bash scripts/server/start_all_servers.sh
bash scripts/server/check_servers.sh
bash scripts/server/stop_all_servers.sh
```

Use `start_all_servers.sh --force-restart` to restart this project's
pipeline services. Judge services have separate stop commands.
`start_vllm_servers.sh` launches only the three language models.
The optional `all.sh` comparison uses port 8003 for a base Planner in
place of the Inspector. Stop the pipeline before switching modes.
