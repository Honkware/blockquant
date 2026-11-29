# Local Setup

The Discord bot runs quantization jobs on RunPod via `backend/scripts/run_runpod_job.py` (see `README.md`). This document covers setting up the Python backend and Discord bot locally for development, testing, and deployment.

## Prerequisites

- Python 3.10+ (3.12 recommended)
- Node.js 20+
- Git
- NVIDIA CUDA GPU (only required if running local quantization directly)

## 1. Clone and Enter the Repo

```bash
cd path/to/blockquant
```

## 2. Python Backend

### 2.1 Create Virtual Environment

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
```

### 2.2 Install Dependencies

```bash
pip install -r requirements-test.txt
```

### 2.3 Verify ExLlamaV3 (optional, local GPU only)

If running local conversions, clone ExLlamaV3 at `exllamav3/` beside the repo root (set `EXLLAMAV3_DIR` if it lives elsewhere) and verify:

```bash
python -c "import exllamav3; print('ExLlamaV3 OK')"
```

### 2.4 Start FastAPI Server (optional)

```bash
cd backend
export HF_TOKEN="your_huggingface_token"
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

## 3. Discord Bot

### 3.1 Install Node Dependencies

```bash
cd path/to/blockquant
npm ci
```

### 3.2 Configure Environment

Copy `.env.example` to `.env` in the repo root and set the required values:

```env
BOT_TOKEN=your_discord_bot_token
CLIENT_ID=your_discord_app_client_id
GUILD_ID=your_discord_server_id
HF_TOKEN=your_huggingface_token
RUNPOD_API_KEY=your_runpod_api_key
```

### 3.3 Start the Bot

```bash
cd path/to/blockquant
node src/index.js
```

The bot registers slash commands on startup and appears online in your Discord server.

## 4. Verify Everything Works

### 4.1 API Health Check

```bash
curl -s http://localhost:8000/health
```

### 4.2 Test Suites

```bash
# Node lint + unit tests
npm run check

# Python mocked test suite
cd backend && .venv/bin/pytest tests -v --tb=short
```

## 5. RunPod Cloud Provider

1. Sign up at https://runpod.io and get an API key from your dashboard
2. Generate an SSH key pair (if you don't have one):
   ```bash
   ssh-keygen -t rsa -b 4096 -f ~/.ssh/id_rsa -N ""
   ```
3. Add your public key to RunPod:
   ```bash
   runpod ssh add-key --public-key ~/.ssh/id_rsa.pub
   ```
4. Set `RUNPOD_API_KEY` in your environment or `.env`.
5. Use `/quant` in Discord, or run the CLI directly:
   ```bash
   python backend/scripts/run_runpod_job.py --model <model_id> --variants 4.5 --gpu "NVIDIA H100 80GB HBM3"
   ```

## Deploying a change

A `/quant` run takes hours and a `/catbench` run takes 20 minutes, both on paid
GPUs, so check before you restart:

```bash
npm run --silent status && pm2 restart blockquant
```

`npm run status` lists every controller still running and exits non-zero if
there is one, so the `&&` holds the restart back. Restarting anyway is safe for
the work itself (controllers are reparented to init and pm2's tree kill cannot
reach them, see `src/services/detached.js`), but it is not safe for the Discord
side of it:

- the progress embed for a running job stops updating and never completes;
- for `/quant`, the repo cards and the collection are written by the bot after
  the upload, so they are skipped. Re-run them by hand once the quant lands:
  `backend/venv/bin/python backend/scripts/publish_quant.py --base <model_id>`;
- for `/catbench`, the result JSON is left in `backend/logs/` and nothing posts it.

The bot logs both cases on the next boot ("controller survived the restart",
"finished while the bot was down") with the log file to watch.

## Troubleshooting

### "ExLlamaV3 convert.py not found"

Set `EXLLAMAV3_DIR` environment variable to the absolute path of your `exllamav3/` directory.

### Discord commands not appearing

- Make sure `CLIENT_ID` and `GUILD_ID` are correct in `.env`
- The bot needs `applications.commands` scope in your Discord app
- Restart the bot after adding new commands

### Download or quantize stage seems slow

Large models (35B+) can take 20-40 minutes to download and hours to quantize. Check the controller log under `backend/logs/` for Hugging Face Hub or RunPod pod errors.
