# Control Plane API

The FastAPI control plane (`backend/src/api/main.py`) owns preflight, quoting, SQLite WAL state, orchestration, and SSE event streaming.

## Authentication

All `/api/v1/*` routes except `GET /health` and redacted `GET /api/v1/health` require `Authorization: Bearer <token>`, verified via `hmac.compare_digest` (HTTP `503` if unconfigured):

- `BLOCKQUANT_API_TOKEN`: client token for the Discord bot and `bq` CLI.
- `BLOCKQUANT_ADMIN_TOKEN`: admin token for approvals, denials, settings, Colab account management, OAuth start, and provider balances.

## Health and settings

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | none | Liveness check (`{"status":"ok","version":"0.1.0"}`) |
| `GET` | `/api/v1/health` | optional (admin for balances) | Status, `paused`, active runs, provider availability; balances require admin |
| `GET` | `/api/v1/settings` | API | Read `paused`, `quanter_role_id`, `default_provider`, `max_variants`, `stale_pending_hours`, `reminder_interval_hours`, `kl_eval`, `kl_split` |
| `PATCH` | `/api/v1/settings` | admin | Update settings (`extra="forbid"`) |

## Preflight, quoting, and jobs

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `POST` | `/api/v1/preflight` | API | Check HF repo, architecture support, size, vision defaults, existing variants, donor |
| `POST` | `/api/v1/quote` | API | Provider routing (`auto`, `colab`, `runpod`), RunPod fallback flags, GPU, runtime, USD estimate, `conflicts` |
| `POST` | `/api/v1/jobs` | API | Create quant or CatBench job (`201`); enforces `paused`, variant cap (`<= 12`), quanter lease, `ack_runpod_spend` |
| `GET` | `/api/v1/jobs` | API | List jobs (`status`, `kind`, `model_id`, `requester_id`, `stale`, `limit`, `offset`) |
| `GET` | `/api/v1/jobs/{job_id}` | API | Job details, `runs`, `metadata`, and `result` |
| `PATCH` | `/api/v1/jobs/{job_id}/metadata` | API | Save Discord IDs (`channel_id`, `card_message_id`, `thread_id`, `progress_message_id`, `result_message_id`, `reminded_at`) |
| `POST` | `/api/v1/jobs/{job_id}/approve` | admin | Approve pending job (`approved_by`, optional `ack_runpod_spend`) |
| `POST` | `/api/v1/jobs/{job_id}/deny` | admin | Deny pending job |
| `POST` | `/api/v1/jobs/{job_id}/cancel` | API | Cancel `pending_approval` job |
| `POST` | `/api/v1/jobs/{job_id}/stop` | API | Stop `queued`/`running`/`interrupted` job and terminate instance |
| `POST` | `/api/v1/jobs/{job_id}/retry` | API | Retry skipping uploaded variants and bumping `min_vram` after OOM |
| `GET` | `/api/v1/jobs/{job_id}/events` | API | SSE stream with `Last-Event-ID` / `?after_id=` replay and `: ping` keepalives |

## CatBench

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `POST` | `/api/v1/catbench/preflight` | API | Check weight presence, `bf16`/`exl3` format, and 64 GB single-GPU cap |
| `POST` | `/api/v1/catbench` | API | Launch CatBench job (`201`) with global lease (`catbench:global`) and `ack_runpod_spend` |
| `GET` | `/api/v1/catbench/{job_id}` | API | Job status, runs, and rendered result |
| `GET` | `/api/v1/catbench/{job_id}/events` | API | SSE progress stream |
| `POST` | `/api/v1/catbench/{job_id}/stop` | API | Stop active run and release global lease |
| `POST` | `/api/v1/catbench/{job_id}/store` | API | Validate and persist completed run locally and to optional HF dataset |

## Colab OAuth and pool

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/auth/colab/start` | admin | Create single-use CSRF state (600s TTL) and return Google OAuth URL |
| `GET` | `/auth/colab/callback` | CSRF state | Exchange OAuth code and store encrypted refresh token |
| `GET` | `/api/v1/colab/accounts` | admin | List enrolled accounts (no tokens or ciphertext) |
| `POST` | `/api/v1/colab/accounts` | admin | Enroll account with refresh token (`201`) |
| `DELETE` | `/api/v1/colab/accounts/{account_id}` | admin | Remove enrolled account |

## Examples

```sh
curl -s http://127.0.0.1:8000/api/v1/health | jq .
curl -s -X POST http://127.0.0.1:8000/api/v1/quote \
  -H "Authorization: Bearer $BLOCKQUANT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model_id":"Qwen/Qwen3-8B","variants":["4.0"],"provider":"auto"}' | jq .
curl -N -H "Authorization: Bearer $BLOCKQUANT_API_TOKEN" -H "Last-Event-ID: 0" \
  http://127.0.0.1:8000/api/v1/jobs/<job_id>/events
```

## Operator CLI (`bq`)

```sh
bq health | bq preflight Qwen/Qwen3-8B | bq settings get | bq colab list-accounts
bq quote Qwen/Qwen3-8B --variants 4.0 --provider auto
bq jobs list --status queued,running
bq jobs create Qwen/Qwen3-8B --variants 4.0 --provider auto
bq jobs approve <job_id> --ack-runpod-spend
bq jobs events <job_id>
bq jobs stop <job_id>
bq settings set --default-provider auto --paused false
```
