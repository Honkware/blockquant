# HTTP API

The FastAPI app runs standalone with `uvicorn` and exposes the `/health` check alongside request validation on `/api/v1/quant`. The Discord bot does not submit jobs through it; it runs them on RunPod via `backend/scripts/run_runpod_job.py`.

The legacy Celery worker has been retired, so `/api/v1/quant` and `/api/v1/jobs/{job_id}` currently return HTTP `503` (`Background job queue not configured`).

It has no built-in authentication. Bind it to localhost unless another service handles auth.

## Start

```bash
cd backend
set -a; source ../.env; set +a
PYTHONPATH=src .venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

## Health

```http
GET /health
```

Response:

```json
{
  "status": "ok",
  "celery": false
}
```

`/health` reports service liveness (`status: "ok"`). The `celery` flag remains `false` while the legacy worker is retired.

## Submit a job

```http
POST /api/v1/quant
Content-Type: application/json
```

Minimal EXL3 request:

```json
{
  "model_id": "Qwen/Qwen2.5-7B-Instruct",
  "format": "exl3",
  "variants": ["4.5"],
  "provider": "local",
  "hf_org": ""
}
```

RunPod request:

```json
{
  "model_id": "Qwen/Qwen2.5-7B-Instruct",
  "format": "exl3",
  "variants": ["4.5"],
  "provider": "runpod",
  "hf_org": "",
  "runpod_gpu_type": "NVIDIA H100 80GB HBM3",
  "runpod_cloud_type": "COMMUNITY",
  "runpod_container_disk_gb": 150,
  "runpod_volume_gb": 100,
  "runpod_ssh_key_path": "~/.ssh/id_rsa"
}
```

Invalid payloads fail validation with HTTP `422`. Valid requests currently return HTTP `503` (`{"detail": "Background job queue not configured"}`) while the legacy Celery worker is retired.

## Request fields

| Field | Default | Notes |
|---|---|---|
| `model_id` | required | HuggingFace model ID. URLs should be normalized by callers before submitting. |
| `format` | `exl3` | Only `exl3`. |
| `variants` | `["4.0"]` | EXL3 bpw strings such as `4.0`. |
| `provider` | `local` | `local` or `runpod`. |
| `hf_org` | `""` | Blank uploads to the token owner's namespace. |
| `workspace` | `null` | Optional override for `workspace_dir`. |
| `parallel_mode` | `false` | Passed through to the quant config. |
| `high_quality_bpws` | `[]` | EXL3 variants that should use the high-quality path. |
| `head_bits_8_bpws` | `[]` | EXL3 variants that should use 8-bit heads. |
| `verify_quality` | `true` | Enables the quality stage where supported. |
| `codebook` | `mul1` | ExLlamaV3 codebook name. |
| `runpod_gpu_type` | `NVIDIA H100 80GB HBM3` | Preferred RunPod GPU. |
| `runpod_cloud_type` | `COMMUNITY` | `COMMUNITY` or `SECURE`. |
| `runpod_container_disk_gb` | `150` | Must be positive. |
| `runpod_volume_gb` | `100` | Must be positive. |
| `runpod_ssh_key_path` | `~/.ssh/id_rsa` | Private key path for SSH/SFTP. |

`runpod_api_key` exists in the request model for compatibility, but normal deployments should use `RUNPOD_API_KEY` from the backend environment or the RunPod CLI flags.

## Poll a job

```http
GET /api/v1/jobs/{job_id}
```

Currently returns HTTP `503` (`{"detail": "Background job queue not configured"}`) while the legacy Celery worker is retired.

## curl example

```bash
curl -sS http://127.0.0.1:8000/health
```
