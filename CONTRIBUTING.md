# Contributing

## Setup and tests

Requires Python 3.12+ (`uv` recommended) and Node.js 20+. All suites run offline without a GPU, Discord, or API keys.

```sh
npm ci && npm run check
cd backend && uv venv .venv
uv pip install --python .venv/bin/python -r requirements-test.txt
.venv/bin/pytest tests -v --tb=short
```

## Layout

- `src/`: thin Discord adapter over `src/services/controlPlane.js`. Do not spawn Python or persist job JSON from Node.
- `backend/src/api/`: FastAPI routes, bearer auth (`BLOCKQUANT_API_TOKEN`, `BLOCKQUANT_ADMIN_TOKEN`), SQLite WAL, SSE, and `JobExecutor`.
- `backend/src/blockquant/runner/`: portable execution bundle staged remotely by `RemoteJobRunner` or invoked locally via `python -m blockquant`. Paths come only from `BQ_WORK_ROOT`, `BQ_CONFIG_PATH`, `BQ_RESULT_PATH`, and `BQ_EVENTS_PATH`.
- `backend/src/blockquant/selfcal/`: vendored and SHA-256 locked by `VENDOR_MANIFEST.json`. Update the manifest and run `tests/test_selfcal_vendor.py` after any change.

## ComputeBackend

Providers implement `ComputeBackend` (`backend/src/blockquant/providers/base.py`):

```text
capabilities() -> BackendCapabilities        quota_status() -> QuotaStatus
provision(spec) / wait_ready(handle, t)      is_alive(handle) / heartbeat(handle)
exec(handle, cmd, timeout_s, env)            spawn_detached(handle, cmd, log, pid, env)
upload_bytes(handle, data, path, mode)       download_bytes(handle, path)
tail_log(handle, log, offset) -> LogChunk    terminate(handle)
bootstrap(handle)  # optional
```

`RemoteJobRunner` (`backend/src/blockquant/orchestrator.py`) drives every backend uniformly: provision, bootstrap, stage runner, upload `0600` config, tail JSONL events, renew leases, raise `PreemptedRun` on loss, and terminate in `finally`. Built-in implementations live in `backend/src/blockquant/providers/colab/backend.py` and `backend/src/blockquant/providers/runpod/backend.py`.

## Architectures and debugging

- `backend/arch_support.json` lists supported architectures and vision-tower defaults. Keep `backend/src/blockquant/runtime_pins.py` and `docker/Dockerfile.runpod` in lockstep when bumping `EXLLAMAV3_REF` or wheel pins (`backend/tests/test_runtime_pins.py`).
- Inspect state and events with `bq jobs get <job_id>` and `bq jobs events <job_id>` (supports `Last-Event-ID`).
- Recover crashed RunPod runs with `backend/scripts/cleanup_pods.py` and `backend/scripts/rescue_upload.py`.
