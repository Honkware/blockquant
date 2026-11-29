# Contributing

## Development setup

Requirements: Python 3.12+ (with `uv` recommended) and Node.js 20+.

```bash
# Node thin bot dependencies and checks
npm ci
npm run check

# Python control plane dependencies and tests
cd backend
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-test.txt
.venv/bin/pytest tests -v --tb=short
```

All tests in `tests/` and `backend/tests/` run offline with no GPU, no live Discord connection, and no external API keys.

## Architecture boundaries

- `src/` is a thin Discord adapter over the FastAPI control plane (`src/services/controlPlane.js`). Do not spawn Python subprocesses or persist job JSON files from Node.
- `backend/src/api/` owns HTTP routes, bearer auth (`BLOCKQUANT_API_TOKEN` and `BLOCKQUANT_ADMIN_TOKEN`), SQLite WAL state, SSE streaming, and background job execution (`JobExecutor`).
- `backend/src/blockquant/runner/` is a portable execution package staged onto Colab and RunPod runtimes by `RemoteJobRunner` and invokable locally via `python -m blockquant`. Paths come strictly from `BQ_WORK_ROOT`, `BQ_CONFIG_PATH`, `BQ_RESULT_PATH`, and `BQ_EVENTS_PATH`.
- `backend/src/blockquant/selfcal/` is vendored and SHA-256 locked by `VENDOR_MANIFEST.json`. Do not edit files in `selfcal/` without updating the manifest and running `tests/test_selfcal_vendor.py`.

## Implementing a ComputeBackend

Compute providers implement `ComputeBackend` in `backend/src/blockquant/providers/base.py`:

- `capabilities()` returning `BackendCapabilities` (max GPU count, SSH/spot-resume/disk flags, supported GPU tiers, billing unit)
- `quota_status()` returning `QuotaStatus` (availability, unit, balance, rate per hour, provider details)
- `provision(spec)` and `wait_ready(handle, timeout_s)`
- `is_alive(handle)` and `heartbeat(handle)`
- `exec(handle, cmd, timeout_s, env)` and `spawn_detached(handle, cmd, log_path, pid_path, env)`
- `upload_bytes(handle, data, remote_path, mode)` and `download_bytes(handle, remote_path)`
- `tail_log(handle, log_path, offset_bytes)` returning `LogChunk(text, next_offset)`
- `terminate(handle)`
- optional `bootstrap(handle)` hook for preparing Python and ExLlamaV3 on fresh runtimes

`RemoteJobRunner` (`backend/src/blockquant/orchestrator.py`) drives any `ComputeBackend` identically: provisioning, bootstrapping, staging the runner bundle, uploading a `0600` config file, spawning the runner, tailing JSONL progress events, renewing leases, signaling `PreemptedRun` on runtime loss, and terminating the instance inside `finally`.

See `backend/src/blockquant/providers/colab/backend.py` and `backend/src/blockquant/providers/runpod/backend.py` for the two built-in implementations.

## Adding new architectures

`backend/arch_support.json` lists the ExLlamaV3 architectures and default vision-tower bitrates checked at preflight. Keep `backend/src/blockquant/runtime_pins.py` and `docker/Dockerfile.runpod` in lockstep when bumping `EXLLAMAV3_REF` or wheel pins (enforced by `backend/tests/test_runtime_pins.py`).

## Debugging remote runs

- Inspect job state and run history via `bq jobs get <job_id>` or `GET /api/v1/jobs/<job_id>`.
- Replay structured runner events via `bq jobs events <job_id>` or `GET /api/v1/jobs/<job_id>/events` (supports `Last-Event-ID`).
- For RunPod pods left running after a hard crash, use `backend/scripts/pod_watchdog.py` and `backend/scripts/rescue_upload.py`.
