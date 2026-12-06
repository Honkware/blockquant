# BlockQuant

Hosted EXL3 quantization control plane, Google Colab and RunPod compute backends, operator CLI (`bq`), and thin Discord bot.

Models are quantized with [ExLlamaV3](https://github.com/turboderp-org/exllamav3), evaluated with KL divergence, and uploaded to Hugging Face. Requests run through a FastAPI control plane backed by SQLite (WAL mode), choosing Google Colab automatically when the model fits and pool accounts have quota, and falling back to RunPod only with explicit visibility on the approval card or CLI flag.

## Quick start (Docker Compose)

1. Copy `.env.example` to `.env` and set `BLOCKQUANT_API_TOKEN`, `BLOCKQUANT_ADMIN_TOKEN`, `BLOCKQUANT_SECRET_KEY`, `BOT_TOKEN`, `CLIENT_ID`, `GUILD_ID`, `ADMIN_IDS`, `HF_TOKEN`, and `HF_ORG`.
2. Add `COLAB_OAUTH_CLIENT_ID`, `COLAB_OAUTH_CLIENT_SECRET`, `COLAB_OAUTH_REDIRECT_URI`, and `BLOCKQUANT_CHECKPOINT_REPO` (private HF dataset for preemption resume) for Google Colab, and/or `RUNPOD_API_KEY` (plus the optional `~/.ssh` mount in `docker-compose.yml`) for RunPod fallback.
3. Set `CADDY_DOMAIN` to your hostname (or keep `localhost` for local testing).
4. Start the stack:

```bash
docker compose up -d --build
```

The Compose stack runs three services:
- `api`: FastAPI control plane on an internal bridge network only, persisting SQLite WAL data in `blockquant-data:/data`.
- `bot`: Thin Node 20 Discord adapter talking to `http://api:8000` over HTTP and SSE.
- `caddy`: Reverse proxy on ports 80 and 443 forwarding `/api/*` (with SSE flushing) and `/auth/colab/*` to `api:8000`.

Enroll Google Colab accounts via `bq colab add-account` or the admin-protected `/auth/colab/start` OAuth route, or set `BLOCKQUANT_COLAB_TRANSPORT=cli` to go through Google's `colab` CLI with a single sign-in instead. With `provider=auto`, single-GPU jobs that fit Colab hardware gates (L4 24 GB, A100 40 GB, or H100 80 GB, T4 excluded, <=200 GB disk, <=83 GB RAM) run on Colab when an enrolled account has capacity; multi-GPU or larger jobs fall back to RunPod with explicit spend acknowledgement. See [docs/COLAB.md](docs/COLAB.md) and [docs/RUNPOD.md](docs/RUNPOD.md).

## Discord commands

### `/quant`

Posts a request card in the channel with Approve, Deny, and Cancel buttons (or starts immediately for users holding the configured quanter role, unless `provider=auto` fell back to RunPod, which always requires explicit approval). Public cards never expose account balances or burn rates; private balance summaries go only to admin DMs and `/diag`.

| Option | Required | Meaning |
| --- | --- | --- |
| `url` | yes | Hugging Face URL or `org/model` |
| `bpw` | yes | Comma-separated bitrates (`3.0,4.0,5.0`) or presets `low`, `mid`, `high`, `ladder` (with autocomplete, max 12) |
| `provider` | no | `auto` (Colab if eligible, else RunPod), `colab`, or `runpod` |
| `prompt` | no | Smoke-test prompt run on each finished quant; SVG replies render as PNG |
| `sc` | no | Self-calibrated conversion from a per-tensor recipe (requires `head_bits`) |
| `sc_mode` | no | `full` (default) or `trace` (own-output trace + `-hq 2`, no measure) |
| `head_bits` | no | Output head bits (`1-8` or `16`). Required when `sc` is enabled; default `6` otherwise |
| `vision_bits` | no | Vision tower bits (`1-8` or `16` unquantized). Default depends on architecture |
| `codebook` | no | `auto` (`mul1` dense, `mcg` MoE), `mul1`, `mcg`, `3inst` |
| `subfolder` | no | Subdirectory for multi-format repos (e.g. `BF16`) |
| `gpu_count` | no | GPU count (`1-4`; multi-GPU routes to RunPod) |
| `mtp_bits` | no | MTP head bits (`1-8`, `1.5/2.5/3.5`, or `16`; default `4`) |
| `ngram_bits` | no | N-gram embedding table bits (`1-8`) |
| `draft_model` | no | Optional drafter repo quantized beside the base model |
| `hq` | no | Promote select layers N times (`0-4`; default `0`, or `2` with `sc_mode:trace`) |

Active jobs stream live SSE progress into a thread, including Colab bootstrapping, preemption, and checkpoint resume states, with a Stop button on both the request card and progress card.

Published repos are named `{model}-exl3-{bpw}bpw`, or `-exl3-SC-{bpw}bpw-H{n}` for self-calibrated builds (`-SCT-` for `sc_mode:trace`). Suffixes `-V{n}`, `-M{n}`, `-NG{n}`, and `-HQ{n}` appear only when those options were pinned and took effect.

### Other commands

| Command | Access | What it does |
| --- | --- | --- |
| `/catbench [model] [provider] [revision] [refresh] [contribute]` | everyone (`refresh`/`contribute` admin) | Look up or run the two-prompt CatBench benchmark on Colab or RunPod with live progress and a Stop button |
| `/quants [model]` | everyone | List EXL3 quants of a model on Hugging Face, or recent org publishes |
| `/queue` | everyone | Active and pending jobs with short IDs, provider labels, and thread/card links |
| `/history [model] [user] [status]` | everyone | Finished jobs with optional filters, provider labels, costs, and links |
| `/health` | everyone | Bot uptime, control plane status, queue counts, and provider availability (no balances) |
| `/stop [job]` | admin, quanter (own quant), requester (own CatBench) | Stop an active job and terminate its instance (with job autocomplete) |
| `/config show` | admin | Display live control plane settings and provider readiness |
| `/config quanter-role [role]` | admin | Set or clear the role allowed to auto-start eligible jobs |
| `/pause`, `/resume` | admin | Pause or resume new job submissions and approvals |
| `/diag` | admin | Private diagnostics including Colab CU balances, RunPod USD balance/burn rate, and DB counts |

## Operator CLI and local execution

Install the backend package (`pip install -e ./backend`) to use the `bq` CLI against the hosted control plane:

```bash
export BLOCKQUANT_API_URL=https://bq.example.com
export BLOCKQUANT_API_TOKEN=...
export BLOCKQUANT_ADMIN_TOKEN=...

bq health
bq quote Qwen/Qwen3-8B --variants 4.0 --provider auto
bq jobs create Qwen/Qwen3-8B --variants 4.0 --provider auto --auto-start
bq jobs events <job_id>
bq colab list-accounts
```

To run the portable runner directly on a local CUDA machine (with `pip install -e "./backend[ml]"` and `exllamav3` installed) without Discord or the control plane:

```bash
python -m blockquant --model Qwen/Qwen3-8B --variants 4.0 --hf-org Honkware --provider local
```

## Layout

```text
src/                       Thin Node 20 Discord bot (HTTP + SSE client over FastAPI)
backend/src/api/           FastAPI control plane, bearer auth, SSE event bus, JobExecutor
backend/src/blockquant/    Core package: db, preflight, planner, orchestrator, cli, catbench_store
backend/src/blockquant/providers/   ComputeBackend contract, ColabBackend + pool, RunPodBackend
backend/src/blockquant/runner/      Portable runner (convert, selfcal, KL eval, checkpoints, catbench)
backend/src/blockquant/selfcal/     Vendored self-calibration scripts (SHA-256 locked)
docker/                    Pre-baked RunPod GPU image (Dockerfile.runpod)
Dockerfile                 Multi-stage non-root Node 20 image for the thin Discord bot
backend/Dockerfile         Multi-stage non-root Python 3.12 image for the control plane
docker-compose.yml         Production topology: api (internal), bot, caddy
Caddyfile                  TLS reverse proxy for /api/* (SSE) and /auth/colab/*
```

## Documentation

- [docs/COLAB.md](docs/COLAB.md): Google Colab OAuth pool or `colab` CLI transport, hardware gates, `uv` bootstrap, and checkpoint preemption resume
- [docs/ORACLE.md](docs/ORACLE.md): Deploying the Compose stack on an Oracle Cloud VM
- [docs/API.md](docs/API.md): Control plane endpoints, auth headers, SSE replay, and `bq` CLI
- [docs/RUNPOD.md](docs/RUNPOD.md): RunPod backend, pricing table, SSH setup, and orphan pod watchdog
- [docs/LOCAL.md](docs/LOCAL.md): Local development setup, tests, and local GPU runner
- [docs/RECEIPTS.md](docs/RECEIPTS.md): Published provenance files and local job receipts
- [CONTRIBUTING.md](CONTRIBUTING.md): Architecture notes, `ComputeBackend` contract, and test suite
