# Discord Bot Commands

## `/quant`

Posts a request card with Approve, Deny, and Cancel buttons (quanter role auto-starts unless `provider=auto` falls back to RunPod, which always needs approval). Progress streams via SSE into a thread with Stop buttons on both cards. Balances never appear on public cards.

| Option | Required | Meaning |
| --- | --- | --- |
| `url` | yes | Hugging Face URL or `org/model` |
| `bpw` | yes | Comma-separated bitrates (`3.0,4.0,5.0`) or presets `low`, `mid`, `high`, `ladder` (max 12) |
| `provider` | no | `auto`, `colab`, or `runpod` |
| `prompt` | no | Smoke-test prompt run on each quant (SVG replies render as PNG) |
| `sc` | no | Self-calibrated build from per-tensor recipe (requires `head_bits`) |
| `sc_mode` | no | `full` (default) or `trace` (own-output trace + `-hq 2`, no measure) |
| `head_bits` | no | Output head bits (`1-8` or `16`; required with `sc`, default `6`) |
| `vision_bits` | no | Vision tower bits (`1-8` or `16` unquantized; default per architecture) |
| `codebook` | no | `auto` (`mul1` dense, `mcg` MoE), `mul1`, `mcg`, `3inst` |
| `subfolder` | no | Subdirectory for multi-format repos (e.g. `BF16`) |
| `gpu_count` | no | GPU count (`1-4`; multi-GPU routes to RunPod) |
| `mtp_bits` | no | MTP head bits (`1-8`, `1.5/2.5/3.5`, or `16`; default `4`) |
| `ngram_bits` | no | N-gram embedding table bits (`1-8`) |
| `draft_model` | no | Optional drafter repo quantized alongside the base model |
| `hq` | no | Promote select layers N times (`0-4`; default `0`, or `2` with `sc_mode:trace`) |

Repo names: `{model}-exl3-{bpw}bpw` (or `-exl3-SC-{bpw}bpw-H{n}` / `-SCT-` for self-calibrated builds). Suffixes `-V{n}`, `-M{n}`, `-NG{n}`, and `-HQ{n}` appear only when set and effective.

## Other commands

| Command | Access | Purpose |
| --- | --- | --- |
| `/catbench [model] [provider] [revision] [refresh] [contribute]` | everyone (`refresh`/`contribute` admin) | Look up or run two-prompt CatBench on Colab or RunPod |
| `/quants [model]` | everyone | List EXL3 quants on HF, or recent org publishes |
| `/queue` | everyone | Active and pending jobs with provider labels and links |
| `/history [model] [user] [status]` | everyone | Finished jobs with filters, costs, and links |
| `/health` | everyone | Bot uptime, control plane status, queue counts, provider readiness |
| `/stop [job]` | admin, quanter (own quant), requester (own CatBench) | Stop job and terminate its instance |
| `/config show` | admin | Show control plane settings and provider readiness |
| `/config quanter-role [role]` | admin | Set or clear auto-start role |
| `/pause`, `/resume` | admin | Pause or resume submissions and approvals |
| `/diag` | admin | Private diagnostics with balances, burn rate, and DB counts |
