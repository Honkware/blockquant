# Receipts and Provenance

BlockQuant records structured provenance both in published Hugging Face repositories and in optional local job receipts.

## Published repository provenance

Every EXL3 quant published by `blockquant.runner` writes two JSON files alongside `README.md` and `config.json` in a single atomic Hub commit (`create_commit`):

| File | Written by | Purpose |
| --- | --- | --- |
| `blockquant.json` | `backend/src/blockquant/runner/provenance.py` | Base model repo and commit SHA, ExLlamaV3 commit SHA, codebook, head/vision/MTP/n-gram bitrates, SC/SCT mode, donor repo, and variant metadata |
| `bq_quality.json` | `backend/src/blockquant/runner/cli.py` | Median and mean `KL(fp16||quant)` scores, calibration row count, and KL evaluation method |

Control plane runs persist full job configuration, per-attempt compute runs, structured JSONL runner events, and terminal results in SQLite (`jobs`, `job_runs`, `run_events`).

## Local job receipts (`receipts.py`)

`backend/src/blockquant/receipts.py` provides an atomic JSON job receipt writer (`blockquant-job.json`) for local workflows and structured audit trails.

A receipt tracks:
- `job_id`, `model_id`, `provider`, `format`, `variants`, `status`, `created_at`, `updated_at`
- `stages`: map of stage names to `pending`, `running`, `success`, `failed`, or `skipped`
- `remote`: optional compute instance metadata
- `outputs`: list of serialized `QuantOutput` records (`variant`, `format`, `output_path`, `verified`, `verification`, `hf_repo_id`, `hf_revision`, `hf_url`, `quality`)
- `recipe`: reproducible base model, quantization settings, and runtime parameters

Secrets such as `HF_TOKEN`, `RUNPOD_API_KEY`, and OAuth credentials are never persisted in receipts or published provenance files.

## Verification status values

| Status | Meaning |
| --- | --- |
| `pending` | Verification has not run yet |
| `passed` | Output directory and artifact checks succeeded |
| `failed` | Output was missing or failed verification |
| `skipped` | Verifier skipped due to an optional dependency |
