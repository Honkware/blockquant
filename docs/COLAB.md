# Google Colab Backend

BlockQuant runs single-GPU jobs on Google Colab through the `colab` CLI (recommended) or an operator-managed pool of encrypted OAuth accounts.

## CLI transport (recommended)

Set `BLOCKQUANT_COLAB_TRANSPORT=cli` to use the bundled [`colab` CLI](https://github.com/googlecolab/google-colab-cli) (`google-colab-cli==0.8.1`). No Google OAuth client, `BLOCKQUANT_SECRET_KEY`, or account enrollment is required.

Sign in once and paste back the code from Google:

```sh
docker compose exec -it api colab --auth oauth2 usage
```

The refresh token persists in a file keyring on the `colab-cli` volume. Repeat sign-in if it is revoked.

Per job, the backend:
- Allocates with `colab new -s bq-<run_id> --gpu <L4|A100|H100>` and runs the `nvidia-smi`/disk/RAM probe.
- Runs commands via `colab exec` under `bash -c` (stdout, stderr, and exit code on one line). Env vars such as `HF_TOKEN` pass via a short-lived JSON file deleted before execution so they stay out of argv and CLI history.
- Calls `colab stop` and deletes session history on finish, failure, or `/stop`. If `colab new` fails or times out, any newly allocated unassigned VM is also stopped.

Eligibility requires `colab usage` to succeed, balance >= `BLOCKQUANT_COLAB_CLI_MIN_BALANCE` (default `1` CU), and active sessions < `BLOCKQUANT_COLAB_CLI_MAX_SESSIONS` (default `1`). Otherwise `provider=auto` falls back to RunPod with spend acknowledgement. Set `BLOCKQUANT_COLAB_CLI_HIGH_MEM=1` to pass `--high-mem` (Pro/Pro+; L4 ignores it).

Check for active (billing) sessions:

```sh
docker compose exec api colab usage
docker compose exec api colab sessions   # "[?]" rows have no local session
docker compose exec api colab stop -s <endpoint-or-name>
```

## OAuth account pool

If not using CLI transport, create a Google OAuth 2.0 client (`COLAB_OAUTH_CLIENT_ID`, `COLAB_OAUTH_CLIENT_SECRET`), set `COLAB_OAUTH_REDIRECT_URI=https://<CADDY_DOMAIN>/auth/colab/callback` (and register it on the OAuth client), and generate `BLOCKQUANT_SECRET_KEY`:

```sh
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Credentials are stored Fernet-encrypted in SQLite (`provider_accounts`) and never logged or returned by API routes.

```sh
bq colab add-account --label colab-pro-1 --tier pro_plus --refresh-token-stdin
bq colab add-account --label colab-pro-1 --tier pro_plus --oauth-start
bq colab list-accounts
bq colab remove-account <account_id>
```

To enroll directly into SQLite before startup, pass `--local --db-path /data/blockquant.db --secret-key "$BLOCKQUANT_SECRET_KEY"` after `bq colab`. Alternatively, call `GET /auth/colab/start?label=colab-1&tier=pro_plus` with `BLOCKQUANT_ADMIN_TOKEN`, open the returned `auth_url`, and let `/auth/colab/callback` validate the single-use CSRF `state` (600s TTL) and store the credentials.

## Routing and hardware gates

`provider=auto` selects Colab when all gates pass:
- `gpu_count == 1`.
- VRAM fits `L4` (24 GB, <=14B), `A100` (40 GB, <=40B dense / <=20B MoE), or `H100` (80 GB). T4 is excluded.
- Estimated disk <= 200 GB and host RAM <= 83 GB.
- Quota and concurrency are available on a non-cooled-down account.

If any gate fails, `provider=auto` falls back to RunPod (`fallback_to_runpod=true`, `fallback_reason`, `requires_runpod_spend_ack=true`); `provider=colab` returns HTTP `503`. Before downloading weights, a live probe verifies GPU model, VRAM, free disk, and free RAM.

## Runtime bootstrap

`ColabRuntimeBase.bootstrap()` checks host Python, PyTorch, and CUDA ABI against `backend/src/blockquant/runtime_pins.py`. Matching hosts reuse system Python; otherwise it installs `uv` and creates `/content/.bq-venv` (Python 3.12) with the SHA-256 verified `exllamav3` wheel, `flash-linear-attention`, `hf_transfer`, `datasets`, and pinned `standard_cal_data/*.utf8` files matching `EXLLAMAV3_REF`.

## Preemption resume

Set `BLOCKQUANT_CHECKPOINT_REPO` to a private Hugging Face dataset repository to sync `-r` layer checkpoints, `sc_trace` waves, and `sc_measure` passes under `jobs/<job_id>/`. On runtime loss, `RemoteJobRunner` raises `PreemptedRun`, `JobExecutor` cools down the account (`BLOCKQUANT_COLAB_COOLDOWN_S`, default `900`), emits a `preempted` SSE event, and resumes on the next eligible account up to `BLOCKQUANT_MAX_PREEMPTION_RESUMES` times (default `5`). Checkpoints auto-prune after clean publish.

## Overrides

For custom proxies or offline tests, `ColabBackend` and `ColabAccountPool` honor `COLAB_OAUTH_AUTH_URL`, `COLAB_OAUTH_TOKEN_URL`, `COLAB_OAUTH_SCOPES`, `COLAB_API_BASE_URL`, `COLAB_GAPI_BASE_URL`, and `COLAB_CCU_INFO_URL`.
