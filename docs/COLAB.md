# Google Colab Backend

BlockQuant can drive Google Colab GPU runtimes from a hosted server through an operator-managed pool of encrypted Google OAuth accounts.

## 1. Prerequisites

1. Create a Google OAuth 2.0 client (Desktop or Web application) and note `COLAB_OAUTH_CLIENT_ID` and `COLAB_OAUTH_CLIENT_SECRET`.
2. Generate an encryption key for `BLOCKQUANT_SECRET_KEY`:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

3. If hosting behind Caddy, set `COLAB_OAUTH_REDIRECT_URI=https://<CADDY_DOMAIN>/auth/colab/callback` and add that URI to your OAuth client's authorized redirect URIs.
4. Set `BLOCKQUANT_CHECKPOINT_REPO` to a private Hugging Face dataset repository (for example `your-org/bq-checkpoints`) so preempted Colab runs can resume on another account in the pool.

## 1a. Colab CLI transport (no OAuth client needed)

Set `BLOCKQUANT_COLAB_TRANSPORT=cli` to drive Colab through Google's [`colab` CLI](https://github.com/googlecolab/google-colab-cli) instead of the pooled OAuth client. The API image ships the CLI (pinned `google-colab-cli==0.8.1`) in its own venv, so nothing in sections 1 and 2 is needed: no Google OAuth client, no `BLOCKQUANT_SECRET_KEY` for Colab, no account enrollment. Routing, hardware gates, bootstrap and checkpoint resume (sections 3 to 5) are unchanged.

Sign in once. The CLI prints a Google URL, you approve in any browser, and paste back the code Google shows:

```bash
docker compose exec -it api colab --auth oauth2 usage
```

The token lands in a file keyring on the `colab-cli` volume, so it survives restarts and rebuilds. Running `colab usage` again should print your compute-unit balance without prompting. If it ever prompts again, the refresh token was revoked; repeat the sign-in.

What the backend does per job:
- `colab new -s bq-<run_id> --gpu <L4|A100|H100>`, then the same `nvidia-smi`/disk/RAM probe as the API transport.
- Every remote command is one `colab exec` that runs it under `bash -c` and reports stdout, stderr and the exit code back in a single line. Environment values (the HF token) are uploaded as a short-lived JSON file and deleted before the command starts, so they never appear in `colab` argv or in the CLI's execution history.
- `colab stop` on finish, failure or `/stop`, then the session's CLI history file is removed.
- If `colab new` fails or times out, any assignment that appeared during the attempt with no local session name is stopped too. Colab can finish allocating a VM after the client gives up, and it bills until unassigned.

Gating: a job is Colab-eligible when `colab usage` succeeds, the balance is at least `BLOCKQUANT_COLAB_CLI_MIN_BALANCE` (default 1 CU), and fewer than `BLOCKQUANT_COLAB_CLI_MAX_SESSIONS` (default 1) runtimes are active on the account. Otherwise `provider=auto` falls back to RunPod with the usual spend acknowledgement. `BLOCKQUANT_COLAB_CLI_HIGH_MEM=1` adds `--high-mem` (Pro/Pro+; L4 ignores it).

To check nothing is left running (and billing):

```bash
docker compose exec api colab usage      # Active assignments: 0
docker compose exec api colab sessions   # "[?]" rows are assignments with no local session
docker compose exec api colab stop -s <endpoint-or-name>
```

## 2. Enrolling Colab accounts

Accounts are stored encrypted in SQLite (`provider_accounts`) using Fernet keyed by `BLOCKQUANT_SECRET_KEY`. Credentials are never returned by API endpoints or logged.

### Via the `bq` CLI

```bash
# Enroll via the hosted control plane API (requires BLOCKQUANT_ADMIN_TOKEN)
bq colab add-account --label colab-pro-1 --tier pro_plus --refresh-token-stdin

# Or obtain an OAuth authorization URL from the control plane
bq colab add-account --label colab-pro-1 --tier pro_plus --oauth-start

# Inspect and manage enrolled accounts
bq colab list-accounts
bq colab remove-account <account_id>
```

You can also enroll directly into a local SQLite file before booting the server with `bq colab --local --db-path /data/blockquant.db --secret-key "$BLOCKQUANT_SECRET_KEY" add-account ...`.

### Via the admin OAuth callback

1. Request `GET /auth/colab/start?label=colab-1&tier=pro_plus` with `Authorization: Bearer <BLOCKQUANT_ADMIN_TOKEN>`.
2. Open the returned `auth_url` in a browser and authorize the Google account.
3. Google redirects to `/auth/colab/callback`, which validates the single-use CSRF `state` token (600s TTL), exchanges the authorization code, and writes the encrypted credentials into the pool.

## 3. Routing, tiers, and hardware gates

When `provider=auto` (default), the planner routes a job to Colab if all of the following hold:
- Single GPU requested (`gpu_count == 1`).
- Required VRAM fits within Colab GPU tiers: `L4` (24 GB, models up to 14B), `A100` (40 GB), or `H100` (80 GB). T4 runtimes are excluded.
- Estimated disk usage fits within 200 GB and host RAM requirement fits within 83 GB.
- At least one non-cooled-down account in the pool has available quota and free concurrency capacity.

If any gate fails:
- `provider=auto` falls back to RunPod with `fallback_to_runpod=true`, `fallback_reason`, and `requires_runpod_spend_ack=true`. Neither Discord nor the API will silently spend RunPod balance without explicit acknowledgement.
- `provider=colab` fails cleanly with HTTP `503` and the exact eligibility reason.

Before downloading model weights, `ColabBackend` runs a live pre-download probe on the allocated runtime checking GPU model (rejecting T4), VRAM, free disk space, and free system RAM.

## 4. Runtime bootstrap

On every allocated Colab runtime, `ColabBackend.bootstrap()` checks the host Python, PyTorch, and CUDA ABI first:
- If the host matches the prebuilt `exllamav3` wheel ABI pinned in `backend/src/blockquant/runtime_pins.py`, host Python is reused.
- Otherwise, `ColabBackend` installs `uv` and bootstraps an isolated Python 3.12 environment at `/content/.bq-venv` with the SHA-256 verified `exllamav3` wheel, `flash-linear-attention`, `hf_transfer`, `datasets`, and pinned `standard_cal_data/*.utf8` files matching `EXLLAMAV3_REF`.

## 5. Preemption resume and checkpoints

When `BLOCKQUANT_CHECKPOINT_REPO` is configured, the runner periodically syncs ExLlamaV3 `-r` layer checkpoints, `sc_trace` waves, and `sc_measure` passes to the private HF dataset under `jobs/<job_id>/`.

If a Colab runtime disconnects mid-run:
1. `RemoteJobRunner` detects `is_alive() == False` and raises `PreemptedRun`.
2. `JobExecutor` places the preempted account on cooldown (`BLOCKQUANT_COLAB_COOLDOWN_S`, default 900s), emits a `preempted` SSE event, and selects the next eligible pool account.
3. The new runtime restores the latest checkpoint from `BLOCKQUANT_CHECKPOINT_REPO` and resumes where the previous attempt stopped, up to `BLOCKQUANT_MAX_PREEMPTION_RESUMES` attempts (default 5).
4. Once all variants publish cleanly, the job's checkpoint prefix is automatically pruned from the dataset.

## 6. Advanced overrides

For custom proxies or offline integration testing, `ColabBackend` and `ColabAccountPool` also honor `COLAB_OAUTH_AUTH_URL`, `COLAB_OAUTH_TOKEN_URL`, `COLAB_OAUTH_SCOPES`, `COLAB_API_BASE_URL`, `COLAB_GAPI_BASE_URL`, and `COLAB_CCU_INFO_URL`.
