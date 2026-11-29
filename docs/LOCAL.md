# Local Development and Deployment

## Running locally without Docker

### 1. Start the FastAPI control plane

```bash
cd backend
uv venv .venv
uv pip install --python .venv/bin/python -r requirements-test.txt
uv pip install --python .venv/bin/python --no-deps -e .

export BLOCKQUANT_DB_PATH=/tmp/blockquant.db
export BLOCKQUANT_API_TOKEN=dev-api-token
export BLOCKQUANT_ADMIN_TOKEN=dev-admin-token
export BLOCKQUANT_SECRET_KEY=$(.venv/bin/python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())")

.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000 --app-dir src
```

Verify liveness:

```bash
curl -s http://127.0.0.1:8000/api/v1/health
```

### 2. Start the thin Discord bot

In a second terminal from the repository root:

```bash
npm ci
export BLOCKQUANT_API_URL=http://127.0.0.1:8000
export BLOCKQUANT_API_TOKEN=dev-api-token
export BLOCKQUANT_ADMIN_TOKEN=dev-admin-token
npm run dev
```

On startup, the bot registers guild slash commands, queries `GET /api/v1/jobs?status=queued,running,interrupted&kind=quant` to re-attach SSE progress streams to any active Discord threads, and starts the hourly stale-approval reminder sweep. Restarting the bot does not interrupt running compute jobs; the control plane owns job execution and replays missed SSE events via `Last-Event-ID`.

### 3. Check in-flight jobs

```bash
npm run status
```

`scripts/status.mjs` queries `GET /api/v1/jobs?status=queued,running,interrupted` on the control plane and exits 1 if any jobs are active.

## Running the portable runner directly on a local CUDA GPU

If you have a local CUDA GPU with `exllamav3` installed (see `backend/pyproject.toml` `[project.optional-dependencies].ml`), you can invoke the same `blockquant.runner` package directly without Discord or the FastAPI server:

```bash
python -m blockquant \
  --model Qwen/Qwen3-8B \
  --variants 4.0 \
  --hf-org Honkware \
  --provider local \
  --work-root /tmp/blockquant-work
```

## Running the test suites

```bash
# Python tests (660+ offline tests)
cd backend && .venv/bin/pytest tests -v --tb=short

# Node lint and Vitest tests
npm run check
```

## Production Docker Compose deploy

```bash
cp .env.example .env
# Edit .env with tokens, Discord IDs, HF credentials, Colab OAuth / RunPod keys, and CADDY_DOMAIN
docker compose config --no-interpolate
docker compose up -d --build
docker compose ps
```

`docker-compose.yml` isolates `api` on the internal bridge network (no published host ports), persists SQLite WAL state on `blockquant-data:/data`, starts `bot` only after `api` passes its `/api/v1/health` healthcheck, and exposes only `/api/*` and `/auth/colab/*` through `caddy` on ports 80 and 443.
