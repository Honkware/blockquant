# RunPod Backend

RunPod is supported both as an explicit compute provider (`provider=runpod`) and as a visible fallback when `provider=auto` cannot place a job on Google Colab (for example multi-GPU requests, models above Colab VRAM/disk/RAM caps, or an empty/exhausted Colab pool).

## Setup

1. Set `RUNPOD_API_KEY` and `RUNPOD_IMAGE` (for example `ghcr.io/honkware/blockquant:latest`) in `.env`.
2. Provide an SSH private key matching the public key registered in your RunPod account:
   - Bare metal: set `RUNPOD_SSH_KEY_PATH` (defaults to `~/.ssh/id_rsa`).
   - Docker Compose: uncomment `# - ~/.ssh:/home/blockquant/.ssh:ro` under `services.api.volumes` in `docker-compose.yml` and set `RUNPOD_SSH_KEY_PATH=/home/blockquant/.ssh/id_rsa` if your key has a non-default name.

If you run Colab-only, leave `RUNPOD_API_KEY` empty and skip the SSH mount.

## Execution flow

`RunPodBackend` (`backend/src/blockquant/providers/runpod/backend.py`) implements `ComputeBackend` using per-instance `httpx` REST v1/GraphQL calls and pooled Paramiko SSH/SFTP connections:

1. `RemoteJobRunner` (`backend/src/blockquant/orchestrator.py`) provisions a pod matching the planner's GPU ranking and disk/RAM sizing, waiting for SSH readiness.
2. It stages the `blockquant.runner` bundle under `BQ_WORK_ROOT=/quant`, uploads the `0600` job config JSON (which the runner unlinks immediately on read), and launches `python -X faulthandler -m blockquant.runner.cli` (or `blockquant.runner.catbench` for CatBench) wrapped with cgroup OOM exit tracking.
3. Structured JSONL events written to `BQ_EVENTS_PATH` are tailed over SSH and broadcast to SQLite and SSE clients.
4. `RemoteJobRunner` always terminates the pod in `finally` via REST v1 `DELETE /v1/pods/{id}`. Quantization pods also arm a RunPod-only self-terminate backstop (`BQ_PROVIDER=runpod`); CatBench pods never receive `RUNPOD_API_KEY` anywhere in config, env, or argv.

## GPU selection and pricing

`backend/gpu_table.json` stores static fallback pricing, relative conversion speed factors, excluded GPU families, and the KL-split saving threshold. Live RunPod stock and per-cloud pricing (`COMMUNITY` and `SECURE`) are queried through `RunPodBackend.list_gpu_types()` and ranked in `backend/src/blockquant/planner.py`:
- Quantization jobs rank cards by price per unit of conversion speed (`price / speed`) under the per-GPU price cap.
- CatBench jobs rank single-GPU cards cheapest-first (`plan_catbench_pods`) under the `$2.60/hr` cap.

## Orphan pod watchdog and rescue

If the control plane host loses power mid-run, two standalone scripts help recover:

- `backend/scripts/pod_watchdog.py`: lists pods via RunPod REST v1, checks whether their owning host/process is gone, and terminates stranded pods.
- `backend/scripts/rescue_upload.py`: uploads already-converted local artifacts from a surviving pod to Hugging Face using `HF_TOKEN` from the environment (without writing tokens to disk).

## Pre-baked RunPod image

`docker/Dockerfile.runpod` builds the GPU runtime image with pinned PyTorch, CUDA, ExLlamaV3 wheel + SHA-256, `flash-linear-attention`, `hf_transfer`, `datasets`, and pinned calibration files (`docker/fetch_cal_data.py`). Runtime pins are kept in lockstep with `backend/src/blockquant/runtime_pins.py` and verified by `backend/tests/test_runtime_pins.py`.
