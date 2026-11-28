"""Google Colab compute provider package."""
from __future__ import annotations

from blockquant.providers.colab.backend import ColabBackend
from blockquant.providers.colab.client import ColabAssignment, ColabClient, strip_xssi_prefix
from blockquant.providers.colab.pool import (
    AccountAuthError,
    AccountRefreshError,
    ColabAccountPool,
    SecretKeyError,
    sanitize_account,
)

__all__ = [
    "AccountAuthError",
    "AccountRefreshError",
    "ColabAccountPool",
    "ColabAssignment",
    "ColabBackend",
    "ColabClient",
    "SecretKeyError",
    "sanitize_account",
    "strip_xssi_prefix",
]
