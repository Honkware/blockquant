# Receipts and Provenance

## Published provenance

Each EXL3 publish writes two JSON files alongside `README.md` and `config.json` in one atomic Hub commit (`create_commit`):

| File | Source | Contents |
| --- | --- | --- |
| `blockquant.json` | `backend/src/blockquant/runner/provenance.py` | Base model/SHA, ExLlamaV3 SHA, codebook, head/vision/MTP/n-gram bitrates, SC/SCT mode, donor, variant metadata |
| `bq_quality.json` | `backend/src/blockquant/runner/cli.py` | Median/mean `KL(fp16||quant)`, calibration row count, KL eval method |

Control plane runs persist config, attempts, JSONL events, and results in SQLite (`jobs`, `job_runs`, `run_events`). Secrets (`HF_TOKEN`, `RUNPOD_API_KEY`, OAuth credentials) are never recorded.

## Local job receipts

`backend/src/blockquant/receipts.py` writes `blockquant-job.json` atomically for local audit trails:

- `job_id`, `model_id`, `provider`, `format`, `variants`, `status`, `created_at`, `updated_at`
- `stages`: stage name -> `pending`, `running`, `success`, `failed`, or `skipped`
- `remote`: optional compute instance metadata
- `outputs`: serialized `QuantOutput` entries (`variant`, `format`, `output_path`, `verified`, `verification`, `hf_repo_id`, `hf_revision`, `hf_url`, `quality`)
- `recipe`: base model, quant settings, and runtime parameters

## Verification statuses

| Status | Meaning |
| --- | --- |
| `pending` | Verification not yet run |
| `passed` | Output directory and artifact checks succeeded |
| `failed` | Output missing or failed verification |
| `skipped` | Optional verifier dependency unavailable |
