# RunPod Backend

RunPod serves explicit `provider=runpod` jobs and `provider=auto` fallback when a job exceeds Colab gates or Colab capacity is unavailable.

## Setup

Set `RUNPOD_API_KEY` and `RUNPOD_IMAGE` (for example `ghcr.io/honkware/blockquant:latest`) in `.env`, and supply the SSH private key matching your RunPod account:

- Bare metal: set `RUNPOD_SSH_KEY_PATH` (default `~/.ssh/id_rsa`).
- Docker Compose: uncomment `# - ~/.ssh:/home/blockquant/.ssh:ro` in `docker-compose.yml` and set `RUNPOD_SSH_KEY_PATH=/home/blockquant/.ssh/id_rsa` if using a non-default name.

Leave `RUNPOD_API_KEY` empty for Colab-only deployments.

## Execution flow

`RunPodBackend` (`backend/src/blockquant/providers/runpod/backend.py`) uses REST v1/GraphQL (`httpx`) and pooled Paramiko SSH/SFTP:

- `RemoteJobRunner` (`backend/src/blockquant/orchestrator.py`) provisions a pod sized by the planner and waits for SSH.
- It stages `blockquant.runner` under `BQ_WORK_ROOT=/quant`, uploads a `0600` config JSON (unlinked on read), and runs `python -X faulthandler -m blockquant.runner.cli` (or `blockquant.runner.catbench`) with cgroup OOM exit tracking.
- JSONL events from `BQ_EVENTS_PATH` are tailed over SSH to SQLite and SSE.
- `finally` always calls `DELETE /v1/pods/{id}`. Quant pods arm a RunPod-only self-terminate backstop (`BQ_PROVIDER=runpod`); CatBench pods never receive `RUNPOD_API_KEY`.

## GPU ranking and image

`backend/gpu_table.json` holds fallback pricing, relative speed factors, excluded GPU families, and the KL-split threshold. Live `COMMUNITY`/`SECURE` stock from `list_gpu_types()` is ranked in `backend/src/blockquant/planner/`: `price / speed` under the per-GPU cap for quantization, and cheapest-first (`plan_catbench_pods`, `$2.60/hr` cap) for CatBench.

`docker/Dockerfile.runpod` builds the pre-baked GPU image with pinned PyTorch, CUDA, SHA-256 verified ExLlamaV3 wheel, `flash-linear-attention`, `hf_transfer`, `datasets`, and calibration data (`docker/fetch_cal_data.py`), kept in lockstep with `backend/src/blockquant/runtime_pins.py` (`backend/tests/test_runtime_pins.py`).

## Orphan recovery

- `backend/scripts/cleanup_pods.py`: lists active pods and terminates all except an optional kept pod ID.
- `backend/scripts/rescue_upload.py`: uploads finished artifacts from a surviving pod using `HF_TOKEN` from the environment (never written to disk).
