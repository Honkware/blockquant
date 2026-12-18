# Discord Bot Commands

## `/quant`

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

## Other commands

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
