<div align="center">

<h1>BlockQuant</h1>

<p>EXL3 quantization control plane, Colab and RunPod runners, operator CLI, and thin Discord bot.</p>

<p>
  <a href="backend/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12+-3776AB.svg" alt="Python 3.12+"></a>
  <a href="package.json"><img src="https://img.shields.io/badge/node-20+-339933.svg" alt="Node 20+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

<p>
  <a href="#about">About</a> |
  <a href="#getting-started">Getting Started</a> |
  <a href="#tests">Tests</a> |
  <a href="#docs">Docs</a> |
  <a href="#credits">Credits</a>
</p>

</div>

## About

BlockQuant quantizes models with [ExLlamaV3](https://github.com/turboderp-org/exllamav3), measures KL divergence, and publishes model cards and receipts to Hugging Face through a FastAPI and SQLite WAL control plane.

- Routes single-GPU jobs to Google Colab (OAuth account pool or `colab` CLI transport, with checkpoint resume on preemption) when the model fits hardware gates, and falls back to RunPod with explicit spend approval for larger or multi-GPU runs.
- Streams Hugging Face safetensors shards on demand through a bounded cache, compacts consumed shards during compilation, evaluates KL divergence layer-by-layer (or piggybacked on conversion), and sizes VRAM, RAM, and disk from per-layer working sets.
- Exposes the control plane through the `bq` CLI, a portable local CUDA runner (`python -m blockquant`), optional self-calibration (`sc`) and CatBench runs, and a thin Node 20 Discord bot over HTTP and SSE.

## Getting Started

Run the hosted stack (`api`, `bot`, `caddy`) with Docker Compose:

```sh
cp .env.example .env
# Fill in API/admin/Discord/HF tokens and Colab or RunPod credentials
docker compose up -d --build
```

Install the `bq` operator CLI (`pip install -e ./backend`):

```sh
export BLOCKQUANT_API_URL=https://bq.example.com
export BLOCKQUANT_API_TOKEN=...
bq quote Qwen/Qwen3-8B --variants 4.0 --provider auto
bq jobs create Qwen/Qwen3-8B --variants 4.0 --provider auto --auto-start
```

Or quantize directly on a local CUDA machine (`pip install -e "./backend[ml]"` with `exllamav3` installed):

```sh
python -m blockquant --model Qwen/Qwen3-8B --variants 4.0 --hf-org Honkware --provider local
```

## Tests

```sh
cd backend && pytest tests -v
npm run check
```

## Docs

- [docs/DISCORD.md](docs/DISCORD.md): Discord slash commands (`/quant`, `/catbench`, admin controls) and published repo naming
- [docs/COLAB.md](docs/COLAB.md): Colab OAuth pool, `colab` CLI transport, hardware gates, and preemption resume
- [docs/RUNPOD.md](docs/RUNPOD.md): RunPod backend, pricing table, SSH setup, and pod cleanup/rescue scripts
- [docs/API.md](docs/API.md): Control plane endpoints, auth headers, SSE replay, and `bq` CLI
- [docs/ORACLE.md](docs/ORACLE.md): Deploying the Compose stack on an Oracle Cloud VM
- [docs/LOCAL.md](docs/LOCAL.md): Local development setup and direct GPU runner
- [docs/RECEIPTS.md](docs/RECEIPTS.md): Published provenance files and local job receipts
- [CONTRIBUTING.md](CONTRIBUTING.md): Architecture layout and `ComputeBackend` contract

## Credits

- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for EXL3 quantization, self-calibration, and qbench KL evaluation.

## License

MIT.
