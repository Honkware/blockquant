"""RunPod provider paths and API constants."""
from __future__ import annotations

# Remote paths: kept under /root so they survive bootstrap but stay pod-local.
REMOTE_SCRIPT = "/root/quant.py"
REMOTE_LOG = "/root/bq.log"
REMOTE_RESULT = "/root/bq-result.json"
REMOTE_RUNNER = "/root/bq-run.sh"
BOOTSTRAP_MARKER = "/root/.bq-bootstrapped"

REST_BASE_URL = "https://rest.runpod.io/v1"
GRAPHQL_URL = "https://api.runpod.io/graphql"
CONSOLE_URL = "https://www.runpod.io/console/pods"

# Must stay in sync with docker/Dockerfile.runpod ENV declarations.
POD_ENV: dict[str, str] = {
    "HF_DATASETS_CACHE": "/opt/blockquant/datasets",
}

TERMINAL_POD_STATES = frozenset({"EXITED", "TERMINATED", "FAILED", "GONE"})
DEFAULT_IMAGE = "runpod/pytorch:1.0.3-cu1290-torch280-ubuntu2204"
MIN_EXLLAMAV3 = (1, 7, 0)
BAKED_OPT_DIR = "/opt/blockquant"
REMOTE_WORK_ROOT = "/quant"
