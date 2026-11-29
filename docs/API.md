# Control Plane API

The FastAPI control plane (`backend/src/api/main.py`) owns preflight, quoting, job persistence (SQLite WAL), compute orchestration, and Server-Sent Events (SSE) progress streaming.

## Authentication

All `/api/v1/*` routes (except liveness `GET /health` and public redacted `GET /api/v1/health`) require a bearer token in `Authorization: Bearer <token>`, verified with `hmac.compare_digest`:

- `BLOCKQUANT_API_TOKEN`: standard client token used by the thin Discord bot and `bq` CLI.
- `BLOCKQUANT_ADMIN_TOKEN`: admin token required for approvals, denials, settings updates, Colab account management, OAuth enrollment, and unredacted provider balances.

Both fail closed with HTTP `503` when unconfigured on the server.

## Health and settings

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | none | Minimal liveness check (`{"status":"ok","version":"0.1.0"}`) |
| `GET` | `/api/v1/health` | optional (admin for balances) | Status, paused flag, active runs, and provider availability; financial balances and burn rates appear only with `BLOCKQUANT_ADMIN_TOKEN` |
| `GET` | `/api/v1/settings` | API | Read settings (`paused`, `quanter_role_id`, `default_provider`, `max_variants`, `stale_pending_hours`, `reminder_interval_hours`, `kl_eval`, `kl_split`) |
| `PATCH` | `/api/v1/settings` | admin | Update settings (`extra="forbid"`) |

## Preflight, quoting, and quant jobs

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `POST` | `/api/v1/preflight` | API | Verify HF repo existence, architecture support, weight size, vision defaults, existing variants, and donor lookup |
| `POST` | `/api/v1/quote` | API | Compute provider selection (`auto`, `colab`, `runpod`), fallback visibility (`fallback_to_runpod`, `fallback_reason`, `requires_runpod_spend_ack`), GPU choice, runtime band, USD estimate, and existing repo `conflicts` |
| `POST` | `/api/v1/jobs` | API | Create a quant or CatBench job (`201`); enforces `paused`, variant cap (`<= 12`), quanter lease, and `ack_runpod_spend` on RunPod fallback |
| `GET` | `/api/v1/jobs` | API | List jobs with filters `status` (comma-separated), `kind`, `model_id`, `requester_id`, `stale`, `limit`, `offset` |
| `GET` | `/api/v1/jobs/{job_id}` | API | Fetch job details, `runs`, `metadata`, and `result` |
| `PATCH` | `/api/v1/jobs/{job_id}/metadata` | API | Persist Discord IDs (`channel_id`, `card_message_id`, `thread_id`, `progress_message_id`, `result_message_id`, `reminded_at`) |
| `POST` | `/api/v1/jobs/{job_id}/approve` | admin | Approve a pending job (`{"approved_by":"...", "ack_runpod_spend":true}` when RunPod fallback applies) |
| `POST` | `/api/v1/jobs/{job_id}/deny` | admin | Reject a pending job |
| `POST` | `/api/v1/jobs/{job_id}/cancel` | API | Cancel a job while `pending_approval` |
| `POST` | `/api/v1/jobs/{job_id}/stop` | API | Stop a `queued`, `running`, or `interrupted` job and terminate its compute instance |
| `POST` | `/api/v1/jobs/{job_id}/retry` | API | Create a retry job skipping already-uploaded variants and bumping `min_vram` on OOM failures |
| `GET` | `/api/v1/jobs/{job_id}/events` | API | SSE stream (`text/event-stream`) with `Last-Event-ID` or `?after_id=` replay and `: ping` keepalives |

## CatBench endpoints

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `POST` | `/api/v1/catbench/preflight` | API | Check weight presence, format compatibility (`bf16`/`exl3`), and 64 GB single-GPU size cap |
| `POST` | `/api/v1/catbench` | API | Launch a CatBench run (`201`) on Colab or RunPod with global concurrency lease (`catbench:global`) and `ack_runpod_spend` enforcement |
| `GET` | `/api/v1/catbench/{job_id}` | API | Fetch CatBench job status, runs, and rendered result payload |
| `GET` | `/api/v1/catbench/{job_id}/events` | API | SSE progress stream for a CatBench job |
| `POST` | `/api/v1/catbench/{job_id}/stop` | API | Stop an active CatBench run and release the global lease |
| `POST` | `/api/v1/catbench/{job_id}/store` | API | Validate and persist a completed CatBench run to local mirror and optional HF dataset |

## Colab OAuth and pool routes

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/auth/colab/start` | admin | Create a single-use CSRF state lease (600s TTL) and return the Google OAuth URL |
| `GET` | `/auth/colab/callback` | CSRF state | Exchange OAuth code and store encrypted refresh token in SQLite |
| `GET` | `/api/v1/colab/accounts` | admin | List enrolled Colab accounts (sanitized; never includes tokens or ciphertext) |
| `POST` | `/api/v1/colab/accounts` | admin | Enroll a Colab account directly with a refresh token (`201`) |
| `DELETE` | `/api/v1/colab/accounts/{account_id}` | admin | Remove an enrolled Colab account |

## Examples

```bash
# Public health check (no balances)
curl -s http://127.0.0.1:8000/api/v1/health | jq .

# Quote a model with provider=auto
curl -s -X POST http://127.0.0.1:8000/api/v1/quote \
  -H "Authorization: Bearer $BLOCKQUANT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model_id":"Qwen/Qwen3-8B","variants":["4.0"],"provider":"auto"}' | jq .

# Tail SSE events with Last-Event-ID resume
curl -N -H "Authorization: Bearer $BLOCKQUANT_API_TOKEN" \
  -H "Last-Event-ID: 0" \
  http://127.0.0.1:8000/api/v1/jobs/<job_id>/events
```

## Operator CLI (`bq`)

```bash
bq health
bq preflight Qwen/Qwen3-8B
bq quote Qwen/Qwen3-8B --variants 4.0 --provider auto
bq jobs list --status queued,running
bq jobs create Qwen/Qwen3-8B --variants 4.0 --provider auto
bq jobs approve <job_id> --ack-runpod-spend
bq jobs events <job_id>
bq jobs stop <job_id>
bq settings get
bq settings set --default-provider auto --paused false
bq colab list-accounts
```
