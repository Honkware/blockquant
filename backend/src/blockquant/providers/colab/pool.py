"""Encrypted SQLite-backed Google Colab OAuth account pool."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Collection
from typing import Any

import httpx
from cryptography.fernet import Fernet, InvalidToken

from blockquant.db import Database
from blockquant.providers.base import BackendError, QuotaExhaustedError

DEFAULT_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
COLAB_LEASE_KIND = "colab_account"
VALID_TIERS = frozenset({"pro", "pro_plus", "enterprise", "unknown"})
TIER_RANK = {
    "enterprise": 4,
    "pro_plus": 3,
    "pro": 2,
    "unknown": 1,
}
_PERMANENT_OAUTH_ERRORS = frozenset({"invalid_grant", "unauthorized_client"})


class SecretKeyError(ValueError):
    """Raised when BLOCKQUANT_SECRET_KEY is missing, empty, or fails decryption."""


class AccountAuthError(BackendError):
    """Raised on permanent OAuth failure such as invalid_grant or revoked token."""


class AccountRefreshError(BackendError):
    """Raised on transient OAuth refresh failure (network, 429, or 5xx)."""


def _build_fernet(secret_key: str | None) -> Fernet:
    raw = (secret_key or "").strip()
    if not raw:
        raise SecretKeyError("BLOCKQUANT_SECRET_KEY is required for Colab credential encryption")
    try:
        return Fernet(raw.encode("ascii"))
    except (ValueError, UnicodeEncodeError):
        derived = base64.urlsafe_b64encode(hashlib.sha256(raw.encode("utf-8")).digest())
        return Fernet(derived)


def _sanitize_error_text(text: str | None, max_len: int = 200) -> str | None:
    if not text:
        return None
    cleaned = " ".join(str(text).split())
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


class AccountRecord(dict):
    """Dict-backed account or lease record with attribute access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def sanitize_account(row: dict[str, Any]) -> AccountRecord:
    """Return account metadata with encrypted credentials and secrets stripped."""
    disabled = bool(row.get("disabled"))
    active = int(row.get("active_count") or 0)
    cu = row.get("cu_balance")
    return AccountRecord(
        {
            "id": row["id"],
            "provider": row["provider"],
            "label": row["label"],
            "email": row.get("email"),
            "tier": row.get("tier") or "unknown",
            "cu_balance": cu,
            "cu_remaining": cu,
            "cu_burn_rate": row.get("cu_burn_rate"),
            "active_count": active,
            "active_runs": active,
            "max_concurrency": int(row.get("max_concurrency") or 1),
            "cooldown_until": row.get("cooldown_until"),
            "enabled": not disabled,
            "disabled": disabled,
            "healthy": not disabled,
            "status": "disabled" if disabled else "active",
            "last_error": row.get("last_error"),
            "last_checked_at": row.get("last_checked_at"),
            "created_at": row.get("created_at"),
            "updated_at": row.get("updated_at"),
        }
    )


def _lease_key_for(account_id: str, owner_id: str) -> str:
    return f"colab:account:{account_id}:{owner_id}"


def _account_id_from_lease_row(row: Any) -> str | None:
    try:
        meta = json.loads(row["metadata_json"] or "{}")
    except (TypeError, ValueError):
        meta = {}
    if isinstance(meta, dict) and meta.get("account_id"):
        return str(meta["account_id"])
    key = str(row["lease_key"] or "")
    parts = key.split(":")
    if len(parts) >= 4 and parts[0] == "colab" and parts[1] == "account":
        return parts[2]
    return None


class ColabAccountPool:
    """Manages encrypted Colab OAuth accounts, selection, and atomic leases."""

    def __init__(
        self,
        db: Database,
        *,
        secret_key: str | None = None,
        allow_missing_key: bool = False,
        oauth_token_url: str | None = None,
        oauth_client_id: str | None = None,
        oauth_client_secret: str | None = None,
        http_client: httpx.Client | None = None,
        default_cooldown_s: float = 60.0,
        request_timeout_s: float = 20.0,
        _now: Callable[[], float] = time.time,
    ) -> None:
        self._db = db
        self._secret_key = secret_key
        if not allow_missing_key:
            self.require_secret_key()
        self._oauth_token_url = oauth_token_url
        self._oauth_client_id = oauth_client_id
        self._oauth_client_secret = oauth_client_secret
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=request_timeout_s)
        self._default_cooldown_s = float(default_cooldown_s)
        self._now = _now
        self._refresh_locks_guard = threading.Lock()
        self._refresh_locks: dict[str, threading.Lock] = {}

    def _account_refresh_lock(self, account_id: str) -> threading.Lock:
        with self._refresh_locks_guard:
            lock = self._refresh_locks.get(account_id)
            if lock is None:
                lock = threading.Lock()
                self._refresh_locks[account_id] = lock
            return lock

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def _resolve_secret_key(self) -> str:
        if self._secret_key is not None:
            return self._secret_key
        return os.environ.get("BLOCKQUANT_SECRET_KEY", "")

    def require_secret_key(self) -> Fernet:
        """Validate BLOCKQUANT_SECRET_KEY and return a Fernet cipher."""
        return _build_fernet(self._resolve_secret_key())

    def encrypt_credentials(self, creds: dict[str, Any]) -> str:
        cipher = self.require_secret_key()
        payload = json.dumps(creds, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return cipher.encrypt(payload).decode("ascii")

    def decrypt_credentials(self, ciphertext: str) -> dict[str, Any]:
        cipher = self.require_secret_key()
        if not ciphertext:
            raise SecretKeyError("Stored Colab credentials are empty")
        try:
            raw = cipher.decrypt(ciphertext.encode("ascii"))
        except (InvalidToken, ValueError, UnicodeEncodeError) as exc:
            raise SecretKeyError(
                "Failed to decrypt Colab credentials (invalid BLOCKQUANT_SECRET_KEY or corrupted data)"
            ) from exc
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise SecretKeyError("Decrypted Colab credentials are not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise SecretKeyError("Decrypted Colab credentials payload must be a JSON object")
        return parsed

    def enroll_account(
        self,
        *,
        label: str,
        refresh_token: str,
        access_token: str | None = None,
        token_expiry: float | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        email: str | None = None,
        tier: str = "pro",
        cu_balance: float | None = None,
        cu_burn_rate: float | None = None,
        max_concurrency: int = 1,
        account_id: str | None = None,
    ) -> dict[str, Any]:
        clean_label = (label or "").strip()
        if not clean_label:
            raise ValueError("Account label is required")
        clean_refresh = (refresh_token or "").strip()
        if not clean_refresh:
            raise ValueError("OAuth refresh_token is required")
        clean_tier = (tier or "unknown").strip().lower()
        if clean_tier not in VALID_TIERS:
            raise ValueError(f"Unsupported Colab tier: {tier!r}")
        if int(max_concurrency) < 1:
            raise ValueError("max_concurrency must be >= 1")
        if cu_balance is not None and float(cu_balance) < 0.0:
            raise ValueError("cu_balance must be >= 0")

        creds = {
            "refresh_token": clean_refresh,
            "access_token": (access_token or "").strip() or None,
            "token_expiry": float(token_expiry) if token_expiry is not None else None,
            "client_id": (client_id or "").strip() or None,
            "client_secret": (client_secret or "").strip() or None,
            "email": (email or "").strip() or None,
        }
        encrypted = self.encrypt_credentials(creds)
        row = self._db.upsert_provider_account(
            {
                "id": account_id or uuid.uuid4().hex[:16],
                "provider": "colab",
                "label": clean_label,
                "email": creds["email"],
                "tier": clean_tier,
                "encrypted_credentials": encrypted,
                "token_expires_at": creds["token_expiry"],
                "cu_balance": float(cu_balance) if cu_balance is not None else None,
                "cu_burn_rate": float(cu_burn_rate) if cu_burn_rate is not None else None,
                "max_concurrency": int(max_concurrency),
                "active_count": 0,
                "cooldown_until": None,
                "disabled": False,
                "last_error": None,
                "last_checked_at": self._now() if cu_balance is not None else None,
            }
        )
        return sanitize_account(row)

    def add_account(self, **kwargs: Any) -> AccountRecord:
        return self.enroll_account(**kwargs)

    def list_accounts(self, *, include_disabled: bool = False) -> list[AccountRecord]:
        rows = self._db.list_provider_accounts("colab", include_disabled=include_disabled)
        return [sanitize_account(r) for r in rows]

    def get_account(self, account_id: str) -> AccountRecord | None:
        row = self._db.get_provider_account(account_id)
        if row is None or row.get("provider") != "colab":
            return None
        return sanitize_account(row)

    def get_credentials(self, account_id: str) -> dict[str, Any]:
        row = self._db.get_provider_account(account_id)
        if row is None or row.get("provider") != "colab":
            raise BackendError(f"Colab account not found: {account_id}")
        return self.decrypt_credentials(row["encrypted_credentials"])

    def get_refresh_token(self, account_id: str) -> str:
        return str(self.get_credentials(account_id).get("refresh_token") or "")

    def remove_account(self, account_id: str) -> bool:
        row = self._db.get_provider_account(account_id)
        if row is None or row.get("provider") != "colab":
            clean = (account_id or "").strip()
            row = next(
                (
                    item
                    for item in self._db.list_provider_accounts("colab", include_disabled=True)
                    if item.get("label") == clean
                ),
                None,
            )
            if row is None:
                return False
        return self._db.delete_provider_account(row["id"])

    def _live_lease_counts(self, conn: Any, ts: float) -> dict[str, int]:
        rows = conn.execute(
            "SELECT lease_key, metadata_json FROM leases WHERE kind = ? AND expires_at > ?",
            (COLAB_LEASE_KIND, ts),
        ).fetchall()
        counts: dict[str, int] = {}
        for row in rows:
            acc_id = _account_id_from_lease_row(row)
            if acc_id:
                counts[acc_id] = counts.get(acc_id, 0) + 1
        return counts

    def acquire_account(
        self,
        owner_id: str,
        *,
        ttl_s: float = 300.0,
        exclude_account_ids: Collection[str] | None = None,
        min_cu: float = 0.0,
        now: float | None = None,
    ) -> tuple[dict[str, Any], str]:
        ts = self._now() if now is None else float(now)
        excluded = set(exclude_account_ids or ())
        expires_at = ts + float(ttl_s)

        with self._db.transaction() as conn:
            conn.execute(
                "DELETE FROM leases WHERE kind = ? AND expires_at <= ?",
                (COLAB_LEASE_KIND, ts),
            )
            live_counts = self._live_lease_counts(conn, ts)

            rows = conn.execute(
                "SELECT * FROM provider_accounts WHERE provider = 'colab' ORDER BY created_at ASC"
            ).fetchall()

            # Reconcile drifted active_count values after expired leases or crashes.
            for row in rows:
                acc_id = row["id"]
                live = live_counts.get(acc_id, 0)
                if int(row["active_count"] or 0) != live:
                    conn.execute(
                        "UPDATE provider_accounts SET active_count = ?, updated_at = ? WHERE id = ?",
                        (live, ts, acc_id),
                    )

            if not rows:
                raise QuotaExhaustedError("No Colab accounts configured")

            candidates: list[tuple[tuple[Any, ...], Any, int]] = []
            disabled_n = 0
            cooldown_n = 0
            busy_n = 0
            no_quota_n = 0

            for row in rows:
                acc_id = row["id"]
                if acc_id in excluded:
                    continue
                if bool(row["disabled"]):
                    disabled_n += 1
                    continue
                cd = row["cooldown_until"]
                if cd is not None and float(cd) > ts:
                    cooldown_n += 1
                    continue
                live = live_counts.get(acc_id, 0)
                max_conc = max(1, int(row["max_concurrency"] or 1))
                if live >= max_conc:
                    busy_n += 1
                    continue
                cu = row["cu_balance"]
                if cu is not None and float(cu) <= float(min_cu):
                    no_quota_n += 1
                    continue

                tier_score = TIER_RANK.get(str(row["tier"] or "unknown").lower(), 1)
                cu_rank = (1, float(cu)) if cu is not None else (0, 0.0)
                sort_key = (tier_score, cu_rank[0], cu_rank[1], -live, -float(row["created_at"] or 0.0))
                candidates.append((sort_key, row, live))

            if not candidates:
                reasons: list[str] = []
                if cooldown_n:
                    reasons.append(f"{cooldown_n} in cooldown")
                if busy_n:
                    reasons.append(f"{busy_n} at max concurrency")
                if no_quota_n:
                    reasons.append(f"{no_quota_n} out of compute units")
                if disabled_n:
                    reasons.append(f"{disabled_n} disabled")
                if excluded and not reasons:
                    reasons.append("all eligible accounts already tried")
                detail = ", ".join(reasons) if reasons else "none eligible"
                raise QuotaExhaustedError(f"No eligible Colab accounts available ({detail})")

            candidates.sort(key=lambda item: item[0], reverse=True)
            _, chosen, _ = candidates[0]
            acc_id = chosen["id"]
            lease_key = _lease_key_for(acc_id, owner_id)
            meta_json = json.dumps({"account_id": acc_id}, separators=(",", ":"))
            conn.execute(
                """
                INSERT INTO leases (lease_key, owner_id, kind, expires_at, acquired_at, updated_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lease_key) DO UPDATE SET
                    owner_id = excluded.owner_id,
                    expires_at = excluded.expires_at,
                    updated_at = excluded.updated_at,
                    metadata_json = excluded.metadata_json
                """,
                (lease_key, owner_id, COLAB_LEASE_KIND, expires_at, ts, ts, meta_json),
            )
            new_live = self._live_lease_counts(conn, ts).get(acc_id, 0)
            conn.execute(
                "UPDATE provider_accounts SET active_count = ?, updated_at = ? WHERE id = ?",
                (new_live, ts, acc_id),
            )
            updated = conn.execute("SELECT * FROM provider_accounts WHERE id = ?", (acc_id,)).fetchone()

        assert updated is not None
        return sanitize_account(self._db._row_to_account(updated)), lease_key

    def select_account(
        self,
        gpu_tier: str | None = None,
        *,
        exclude_account_ids: Collection[str] | None = None,
        min_cu: float = 0.0,
        now: float | None = None,
    ) -> AccountRecord | None:
        ts = self._now() if now is None else float(now)
        excluded = set(exclude_account_ids or ())
        prefer_high_tier = (gpu_tier or "").strip().upper() in ("H100", "A100")

        all_rows = self._db.list_provider_accounts("colab", include_disabled=True)
        if not all_rows:
            return None

        lease_rows = self._db._read(
            "SELECT lease_key, metadata_json FROM leases WHERE kind = ? AND expires_at > ?",
            (COLAB_LEASE_KIND, ts),
        )
        live_counts: dict[str, int] = {}
        for lr in lease_rows:
            acc_id = _account_id_from_lease_row(lr)
            if acc_id:
                live_counts[acc_id] = live_counts.get(acc_id, 0) + 1

        candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for row in all_rows:
            acc_id = row["id"]
            if acc_id in excluded or bool(row.get("disabled")):
                continue
            cd = row.get("cooldown_until")
            if cd is not None and float(cd) > ts:
                continue
            live = live_counts.get(acc_id, 0)
            max_conc = max(1, int(row.get("max_concurrency") or 1))
            if live >= max_conc:
                continue
            cu = row.get("cu_balance")
            if cu is not None and float(cu) <= float(min_cu):
                continue

            tier_name = str(row.get("tier") or "unknown").lower()
            tier_score = TIER_RANK.get(tier_name, 1)
            high_tier_match = 1 if (prefer_high_tier and tier_name in ("pro_plus", "enterprise")) else 0
            cu_rank = (1, float(cu)) if cu is not None else (0, 0.0)
            sort_key = (
                high_tier_match,
                tier_score,
                cu_rank[0],
                cu_rank[1],
                -live,
                -float(row.get("created_at") or 0.0),
            )
            candidates.append((sort_key, row))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return sanitize_account(candidates[0][1])

    def acquire_lease(
        self,
        account_id: str,
        *,
        job_id: str | None = None,
        owner_id: str | None = None,
        ttl_s: float = 300.0,
        now: float | None = None,
    ) -> AccountRecord:
        ts = self._now() if now is None else float(now)
        resolved_owner = (owner_id or job_id or f"lease-{uuid.uuid4().hex[:12]}").strip()
        expires_at = ts + float(ttl_s)

        with self._db.transaction() as conn:
            conn.execute(
                "DELETE FROM leases WHERE kind = ? AND expires_at <= ?",
                (COLAB_LEASE_KIND, ts),
            )
            row = conn.execute(
                "SELECT * FROM provider_accounts WHERE id = ? AND provider = 'colab'",
                (account_id,),
            ).fetchone()
            if row is None:
                raise BackendError(f"Colab account not found: {account_id}")
            if bool(row["disabled"]):
                raise QuotaExhaustedError(f"Colab account {account_id} is disabled")
            cd = row["cooldown_until"]
            if cd is not None and float(cd) > ts:
                raise QuotaExhaustedError(f"Colab account {account_id} is in cooldown")

            live_counts = self._live_lease_counts(conn, ts)
            live = live_counts.get(account_id, 0)
            max_conc = max(1, int(row["max_concurrency"] or 1))
            lease_key = _lease_key_for(account_id, resolved_owner)
            existing = conn.execute(
                "SELECT 1 FROM leases WHERE lease_key = ? AND expires_at > ?",
                (lease_key, ts),
            ).fetchone()
            if existing is None and live >= max_conc:
                raise QuotaExhaustedError(f"Colab account {account_id} is at max concurrency")

            meta_json = json.dumps(
                {"account_id": account_id, "job_id": job_id},
                separators=(",", ":"),
            )
            conn.execute(
                """
                INSERT INTO leases (lease_key, owner_id, kind, expires_at, acquired_at, updated_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lease_key) DO UPDATE SET
                    owner_id = excluded.owner_id,
                    expires_at = excluded.expires_at,
                    updated_at = excluded.updated_at,
                    metadata_json = excluded.metadata_json
                """,
                (lease_key, resolved_owner, COLAB_LEASE_KIND, expires_at, ts, ts, meta_json),
            )
            new_live = self._live_lease_counts(conn, ts).get(account_id, 0)
            conn.execute(
                "UPDATE provider_accounts SET active_count = ?, updated_at = ? WHERE id = ?",
                (new_live, ts, account_id),
            )

        return AccountRecord(
            {
                "lease_key": lease_key,
                "account_id": account_id,
                "owner_id": resolved_owner,
                "job_id": job_id,
                "expires_at": expires_at,
            }
        )

    def release_lease(
        self,
        lease: dict[str, Any] | str,
        *,
        owner_id: str | None = None,
        now: float | None = None,
    ) -> None:
        ts = self._now() if now is None else float(now)
        account_id: str | None = None
        resolved_owner = owner_id
        lease_key: str | None = None

        if isinstance(lease, dict):
            lease_key = str(lease.get("lease_key") or "").strip() or None
            account_id = str(lease.get("account_id") or "").strip() or None
            if not resolved_owner:
                resolved_owner = str(lease.get("owner_id") or lease.get("job_id") or "").strip() or None
        elif isinstance(lease, str):
            lease_key = lease.strip() or None

        if not lease_key and account_id and resolved_owner:
            lease_key = _lease_key_for(account_id, resolved_owner)
        if not lease_key:
            return

        with self._db.transaction() as conn:
            if not account_id:
                existing = conn.execute(
                    "SELECT lease_key, metadata_json FROM leases WHERE lease_key = ?",
                    (lease_key,),
                ).fetchone()
                if existing is not None:
                    account_id = _account_id_from_lease_row(existing)
            if resolved_owner:
                conn.execute(
                    "DELETE FROM leases WHERE lease_key = ? AND owner_id = ?",
                    (lease_key, resolved_owner),
                )
            else:
                conn.execute("DELETE FROM leases WHERE lease_key = ?", (lease_key,))
            conn.execute(
                "DELETE FROM leases WHERE kind = ? AND expires_at <= ?",
                (COLAB_LEASE_KIND, ts),
            )
            if account_id:
                live = self._live_lease_counts(conn, ts).get(account_id, 0)
                conn.execute(
                    "UPDATE provider_accounts SET active_count = ?, updated_at = ? WHERE id = ?",
                    (live, ts, account_id),
                )

    def renew_account_lease(
        self,
        lease_key: str,
        owner_id: str,
        ttl_s: float = 300.0,
        *,
        now: float | None = None,
    ) -> bool:
        ts = self._now() if now is None else float(now)
        return self._db.renew_lease(lease_key, owner_id, ttl_s, now=ts)

    def renew_lease(
        self,
        account_id: str,
        owner_id: str,
        ttl_s: float = 300.0,
        *,
        now: float | None = None,
    ) -> bool:
        return self.renew_account_lease(_lease_key_for(account_id, owner_id), owner_id, ttl_s, now=now)

    def release_account(
        self,
        account_id: str,
        owner_id: str,
        *,
        cooldown_s: float | None = None,
        error: str | None = None,
        disable: bool = False,
        now: float | None = None,
    ) -> None:
        ts = self._now() if now is None else float(now)
        lease_key = _lease_key_for(account_id, owner_id)
        with self._db.transaction() as conn:
            conn.execute(
                "DELETE FROM leases WHERE lease_key = ? AND owner_id = ?",
                (lease_key, owner_id),
            )
            conn.execute(
                "DELETE FROM leases WHERE kind = ? AND expires_at <= ?",
                (COLAB_LEASE_KIND, ts),
            )
            live = self._live_lease_counts(conn, ts).get(account_id, 0)
            sets = ["active_count = ?", "updated_at = ?"]
            params: list[Any] = [live, ts]
            if cooldown_s is not None and float(cooldown_s) > 0:
                sets.append("cooldown_until = ?")
                params.append(ts + float(cooldown_s))
            if error is not None:
                sets.append("last_error = ?")
                params.append(_sanitize_error_text(error))
            if disable:
                sets.append("disabled = 1")
            params.append(account_id)
            conn.execute(
                f"UPDATE provider_accounts SET {', '.join(sets)} WHERE id = ?",
                tuple(params),
            )

    def set_cooldown(
        self,
        account_id: str,
        cooldown_s: float,
        *,
        error: str | None = None,
        now: float | None = None,
    ) -> AccountRecord | None:
        ts = self._now() if now is None else float(now)
        fields: dict[str, Any] = {"cooldown_until": ts + max(0.0, float(cooldown_s))}
        if error is not None:
            fields["last_error"] = _sanitize_error_text(error)
        updated = self._db.update_provider_account(account_id, **fields)
        return sanitize_account(updated) if updated is not None else None

    def mark_cooldown(
        self,
        account_id: str,
        seconds: float = 60.0,
        *,
        error: str | None = None,
        now: float | None = None,
    ) -> AccountRecord | None:
        return self.set_cooldown(account_id, seconds, error=error, now=now)

    def update_quota(
        self,
        account_id: str,
        *,
        cu_balance: float | None = None,
        cu_burn_rate: float | None = None,
        tier: str | None = None,
        now: float | None = None,
    ) -> AccountRecord | None:
        ts = self._now() if now is None else float(now)
        fields: dict[str, Any] = {"last_checked_at": ts}
        if cu_balance is not None:
            fields["cu_balance"] = max(0.0, float(cu_balance))
        if cu_burn_rate is not None:
            fields["cu_burn_rate"] = max(0.0, float(cu_burn_rate))
        if tier is not None and tier.strip().lower() in VALID_TIERS:
            fields["tier"] = tier.strip().lower()
        updated = self._db.update_provider_account(account_id, **fields)
        return sanitize_account(updated) if updated is not None else None

    def _token_url(self) -> str:
        return (
            self._oauth_token_url
            or os.environ.get("COLAB_OAUTH_TOKEN_URL")
            or os.environ.get("GOOGLE_OAUTH_TOKEN_URL")
            or DEFAULT_OAUTH_TOKEN_URL
        ).strip()

    def refresh_access_token(
        self,
        account_id: str,
        *,
        force: bool = False,
        skew_s: float = 120.0,
        now: float | None = None,
    ) -> str:
        with self._account_refresh_lock(account_id):
            ts = self._now() if now is None else float(now)
            row = self._db.get_provider_account(account_id)
            if row is None or row.get("provider") != "colab":
                raise BackendError(f"Colab account not found: {account_id}")

            creds = self.decrypt_credentials(row["encrypted_credentials"])
            cached = (creds.get("access_token") or "").strip()
            expiry = creds.get("token_expiry")
            if not force and cached and expiry is not None and float(expiry) > ts + float(skew_s):
                return cached

            refresh_token = (creds.get("refresh_token") or "").strip()
            if not refresh_token:
                self._db.update_provider_account(
                    account_id,
                    disabled=True,
                    last_error="OAuth refresh token missing",
                )
                raise AccountAuthError(f"Colab account {account_id} has no refresh token")

            client_id = (
                creds.get("client_id")
                or self._oauth_client_id
                or os.environ.get("COLAB_OAUTH_CLIENT_ID")
                or ""
            ).strip()
            client_secret = (
                creds.get("client_secret")
                or self._oauth_client_secret
                or os.environ.get("COLAB_OAUTH_CLIENT_SECRET")
                or ""
            ).strip()

            form: dict[str, str] = {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            }
            if client_id:
                form["client_id"] = client_id
            if client_secret:
                form["client_secret"] = client_secret

            try:
                resp = self._http.post(self._token_url(), data=form)
            except httpx.RequestError as exc:
                self.set_cooldown(account_id, self._default_cooldown_s, error="OAuth token endpoint unreachable", now=ts)
                raise AccountRefreshError(f"Transient OAuth network error for account {account_id}") from exc

            try:
                body = resp.json()
            except ValueError:
                body = {}
            if not isinstance(body, dict):
                body = {}

            if resp.status_code in (400, 401):
                err_code = str(body.get("error") or "").strip().lower()
                err_desc = str(body.get("error_description") or "").strip().lower()
                if (
                    err_code in _PERMANENT_OAUTH_ERRORS
                    or "revoked" in err_desc
                    or "expired" in err_desc
                    or "invalid_grant" in err_desc
                ):
                    self._db.update_provider_account(
                        account_id,
                        disabled=True,
                        last_error="OAuth refresh token invalid or revoked",
                    )
                    raise AccountAuthError(
                        f"Colab account {account_id} refresh token invalid or revoked ({err_code or resp.status_code})"
                    )
                self.set_cooldown(
                    account_id,
                    self._default_cooldown_s,
                    error=f"OAuth refresh rejected (HTTP {resp.status_code})",
                    now=ts,
                )
                raise AccountRefreshError(f"OAuth refresh rejected for account {account_id} (HTTP {resp.status_code})")

            if resp.status_code == 429 or resp.status_code >= 500 or resp.status_code != 200:
                self.set_cooldown(
                    account_id,
                    self._default_cooldown_s,
                    error=f"OAuth refresh temporary error (HTTP {resp.status_code})",
                    now=ts,
                )
                raise AccountRefreshError(f"OAuth refresh temporary error for account {account_id} (HTTP {resp.status_code})")

            new_access = str(body.get("access_token") or "").strip()
            if not new_access:
                self.set_cooldown(account_id, self._default_cooldown_s, error="OAuth response missing access_token", now=ts)
                raise AccountRefreshError(f"OAuth token response missing access_token for account {account_id}")

            expires_in = body.get("expires_in", 3600)
            try:
                new_expiry = ts + max(60.0, float(expires_in))
            except (TypeError, ValueError):
                new_expiry = ts + 3600.0

            updated_creds = dict(creds)
            updated_creds["access_token"] = new_access
            updated_creds["token_expiry"] = new_expiry
            rotated_refresh = str(body.get("refresh_token") or "").strip()
            if rotated_refresh:
                updated_creds["refresh_token"] = rotated_refresh

            encrypted = self.encrypt_credentials(updated_creds)
            self._db.update_provider_account(
                account_id,
                encrypted_credentials=encrypted,
                token_expires_at=new_expiry,
                last_error=None,
                last_checked_at=ts,
            )
            return new_access

    def pool_status(self, *, min_cu: float = 0.0, now: float | None = None) -> dict[str, Any]:
        ts = self._now() if now is None else float(now)
        all_accounts = self._db.list_provider_accounts("colab", include_disabled=True)
        if not all_accounts:
            return {
                "available": False,
                "total_accounts": 0,
                "enabled_accounts": 0,
                "eligible_accounts": 0,
                "total_cu_balance": None,
                "burn_rate": None,
                "best_tier": None,
                "reason": "No Colab accounts configured",
            }

        if not self._resolve_secret_key().strip():
            enabled_n = sum(1 for acc in all_accounts if not acc.get("disabled"))
            return {
                "available": False,
                "total_accounts": len(all_accounts),
                "enabled_accounts": enabled_n,
                "eligible_accounts": 0,
                "total_cu_balance": None,
                "burn_rate": None,
                "best_tier": None,
                "reason": "BLOCKQUANT_SECRET_KEY is not configured",
            }

        lease_rows = self._db._read(
            "SELECT lease_key, metadata_json FROM leases WHERE kind = ? AND expires_at > ?",
            (COLAB_LEASE_KIND, ts),
        )
        live_counts: dict[str, int] = {}
        for lr in lease_rows:
            acc_id = _account_id_from_lease_row(lr)
            if acc_id:
                live_counts[acc_id] = live_counts.get(acc_id, 0) + 1

        enabled_n = 0
        eligible: list[dict[str, Any]] = []
        cooldown_n = 0
        busy_n = 0
        no_quota_n = 0
        disabled_n = 0

        for acc in all_accounts:
            if acc.get("disabled"):
                disabled_n += 1
                continue
            enabled_n += 1
            cd = acc.get("cooldown_until")
            if cd is not None and float(cd) > ts:
                cooldown_n += 1
                continue
            live = live_counts.get(acc["id"], 0)
            max_conc = max(1, int(acc.get("max_concurrency") or 1))
            if live >= max_conc:
                busy_n += 1
                continue
            cu = acc.get("cu_balance")
            if cu is not None and float(cu) <= float(min_cu):
                no_quota_n += 1
                continue
            eligible.append(acc)

        known_cu = [float(a["cu_balance"]) for a in eligible if a.get("cu_balance") is not None]
        total_cu = round(sum(known_cu), 2) if known_cu else None
        burn_rates = [float(a["cu_burn_rate"]) for a in eligible if a.get("cu_burn_rate") is not None]
        burn_rate = round(min(burn_rates), 2) if burn_rates else None
        best_tier = (
            max((str(a.get("tier") or "unknown").lower() for a in eligible), key=lambda t: TIER_RANK.get(t, 1))
            if eligible
            else None
        )

        reason = None
        if not eligible:
            parts: list[str] = []
            if cooldown_n:
                parts.append(f"{cooldown_n} cooling down")
            if busy_n:
                parts.append(f"{busy_n} busy")
            if no_quota_n:
                parts.append(f"{no_quota_n} out of compute units")
            if disabled_n:
                parts.append(f"{disabled_n} disabled")
            reason = f"All Colab accounts unavailable ({', '.join(parts)})" if parts else "No eligible Colab accounts"

        return {
            "available": len(eligible) > 0,
            "total_accounts": len(all_accounts),
            "enabled_accounts": enabled_n,
            "eligible_accounts": len(eligible),
            "total_cu_balance": total_cu,
            "burn_rate": burn_rate,
            "best_tier": best_tier,
            "reason": reason,
        }
