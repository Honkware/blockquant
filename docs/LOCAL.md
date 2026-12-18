# Local Development

## Control plane

```sh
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

Check liveness with `curl -s http://127.0.0.1:8000/api/v1/health`.

## Discord bot

In a second terminal at the repo root:

```sh
npm ci
export BLOCKQUANT_API_URL=http://127.0.0.1:8000
export BLOCKQUANT_API_TOKEN=dev-api-token
export BLOCKQUANT_ADMIN_TOKEN=dev-admin-token
npm run dev
```

On boot the bot registers guild slash commands, re-attaches SSE streams to active quant jobs, and starts the hourly stale-approval sweep. Restarting the bot does not interrupt running jobs; missed events replay via `Last-Event-ID`. Use `npm run status` (`scripts/status.mjs`) to check active jobs (exits `1` if any are in flight).

## Direct CUDA runner

With a local CUDA GPU and `exllamav3` installed (`backend/pyproject.toml` `[ml]`):

```sh
python -m blockquant \
  --model Qwen/Qwen3-8B --variants 4.0 \
  --hf-org Honkware --provider local \
  --work-root /tmp/blockquant-work
```

## Tests

```sh
# Offline Python tests
cd backend && .venv/bin/pytest tests -v --tb=short
npm run check
```

## Docker Compose

```sh
cp .env.example .env
docker compose config --no-interpolate
docker compose up -d --build
docker compose ps
```

`docker-compose.yml` keeps `api` internal-only, persists SQLite WAL on `blockquant-data:/data`, waits for `/api/v1/health` before starting `bot`, and exposes only `/api/*` and `/auth/colab/*` through `caddy` on 80/443. See [ORACLE.md](ORACLE.md) for a full VM walkthrough.
