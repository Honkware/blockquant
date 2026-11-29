"""Unit tests for the encrypted Google Colab OAuth account pool."""
from __future__ import annotations

import threading

import httpx
import pytest
from cryptography.fernet import Fernet

from blockquant.db import Database
from blockquant.providers.base import QuotaExhaustedError
from blockquant.providers.colab.pool import (
    AccountAuthError,
    AccountRefreshError,
    ColabAccountPool,
    SecretKeyError,
)


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fernet_encryption_supports_raw_key_and_passphrase_and_fails_closed(monkeypatch):
    db = Database(":memory:")
    try:
        # Missing or empty secret key fails closed immediately during __init__.
        monkeypatch.delenv("BLOCKQUANT_SECRET_KEY", raising=False)
        with pytest.raises(SecretKeyError):
            ColabAccountPool(db, secret_key=None)
        monkeypatch.setenv("BLOCKQUANT_SECRET_KEY", "")
        with pytest.raises(SecretKeyError):
            ColabAccountPool(db, secret_key=None)
        with pytest.raises(SecretKeyError):
            ColabAccountPool(db, secret_key="")

        # allow_missing_key=True defers validation for server boot while keeping crypto fail-closed.
        pool_missing = ColabAccountPool(db, secret_key="", allow_missing_key=True)
        try:
            with pytest.raises(SecretKeyError):
                pool_missing.require_secret_key()
            with pytest.raises(SecretKeyError):
                pool_missing.encrypt_credentials({"refresh_token": "rt-0"})
            with pytest.raises(SecretKeyError):
                pool_missing.decrypt_credentials("gAAAAABfake")
            with pytest.raises(SecretKeyError):
                pool_missing.enroll_account(label="acc-none", refresh_token="rt-secret-0")
        finally:
            pool_missing.close()

        # Valid Fernet key works directly.
        fkey = Fernet.generate_key().decode("ascii")
        pool = ColabAccountPool(db, secret_key=fkey)
        acc = pool.enroll_account(
            label="primary",
            refresh_token="rt-secret-alpha",
            access_token="at-secret-alpha",
            token_expiry=999999.0,
            client_id="cid-1",
            client_secret="csec-1",
            email="ops@example.com",
            tier="pro_plus",
            cu_balance=85.5,
        )

        # Sanitized output never leaks tokens or ciphertext.
        assert "encrypted_credentials" not in acc
        assert "refresh_token" not in acc
        assert "access_token" not in acc
        assert "rt-secret-alpha" not in str(acc)
        assert "at-secret-alpha" not in str(acc)
        assert acc["enabled"] is True
        assert acc["disabled"] is False
        assert acc["cu_balance"] == 85.5
        assert acc["cu_remaining"] == 85.5

        # Raw DB row stores only ciphertext, never plaintext tokens.
        raw_row = db.get_provider_account(acc["id"])
        assert raw_row is not None
        assert "rt-secret-alpha" not in raw_row["encrypted_credentials"]
        assert "at-secret-alpha" not in raw_row["encrypted_credentials"]
        assert "csec-1" not in raw_row["encrypted_credentials"]

        # Decrypt round-trip works with matching key and fails closed with wrong key.
        creds = pool.get_credentials(acc["id"])
        assert creds["refresh_token"] == "rt-secret-alpha"
        assert creds["access_token"] == "at-secret-alpha"
        assert creds["client_secret"] == "csec-1"

        wrong_pool = ColabAccountPool(db, secret_key=Fernet.generate_key().decode("ascii"))
        with pytest.raises(SecretKeyError):
            wrong_pool.get_credentials(acc["id"])

        # Non-Fernet passphrase derives deterministic 32-byte key.
        pass_pool_1 = ColabAccountPool(db, secret_key="operator-passphrase-for-server")
        acc2 = pass_pool_1.enroll_account(label="derived", refresh_token="rt-derived-1")
        pass_pool_2 = ColabAccountPool(db, secret_key="operator-passphrase-for-server")
        assert pass_pool_2.get_credentials(acc2["id"])["refresh_token"] == "rt-derived-1"
    finally:
        db.close()


def test_account_selection_ranking_cooldown_and_expiry_reconciliation():
    now = [1000.0]
    db = Database(":memory:")
    try:
        pool = ColabAccountPool(db, secret_key="pool-rank-key", _now=lambda: now[0])
        a_pro_hi = pool.enroll_account(label="pro-hi", refresh_token="rt-1", tier="pro", cu_balance=90.0)
        a_pro_plus_lo = pool.enroll_account(label="pp-lo", refresh_token="rt-2", tier="pro_plus", cu_balance=40.0)
        a_pro_plus_hi = pool.enroll_account(label="pp-hi", refresh_token="rt-3", tier="pro_plus", cu_balance=120.0)
        a_ent_zero = pool.enroll_account(label="ent-zero", refresh_token="rt-4", tier="enterprise", cu_balance=0.0)

        # Enterprise with 0 CU is excluded; highest tier + highest CU wins.
        acc1, lease1 = pool.acquire_account("run-1", ttl_s=60.0)
        assert acc1["id"] == a_pro_plus_hi["id"]
        assert acc1["active_count"] == 1
        assert lease1.startswith(f"colab:account:{acc1['id']}:")

        # Second acquire picks remaining pro_plus account.
        acc2, _ = pool.acquire_account("run-2", ttl_s=60.0)
        assert acc2["id"] == a_pro_plus_lo["id"]

        # Cool down pro account -> no eligible accounts remain.
        pool.set_cooldown(a_pro_hi["id"], 300.0, error="preempted")
        with pytest.raises(QuotaExhaustedError):
            pool.acquire_account("run-3", ttl_s=60.0)

        # Double release is idempotent and never drives active_count negative.
        pool.release_account(acc1["id"], "run-1")
        pool.release_account(acc1["id"], "run-1")
        assert pool.get_account(acc1["id"])["active_count"] == 0

        # Expired leases self-heal active_count automatically on next acquire.
        now[0] = 1100.0
        acc3, _ = pool.acquire_account("run-3", ttl_s=60.0, exclude_account_ids={a_pro_plus_hi["id"]})
        assert acc3["id"] == a_pro_plus_lo["id"]
        assert acc3["active_count"] == 1

        # Account with 0 CU stays ineligible until quota is topped up.
        pool.update_quota(a_ent_zero["id"], cu_balance=50.0, cu_burn_rate=2.0)
        acc4, _ = pool.acquire_account("run-4", ttl_s=60.0)
        assert acc4["id"] == a_ent_zero["id"]
    finally:
        db.close()


def test_atomic_acquire_prevents_concurrent_oversubscription(tmp_path):
    db = Database(tmp_path / "pool_race.db")
    try:
        pool = ColabAccountPool(db, secret_key="race-secret-key")
        acc = pool.enroll_account(
            label="single-slot",
            refresh_token="rt-race",
            tier="pro_plus",
            cu_balance=100.0,
            max_concurrency=1,
        )
        barrier = threading.Barrier(4)
        winners: list[str] = []
        errors: list[Exception] = []
        lock = threading.Lock()

        def _worker(run_id: str) -> None:
            barrier.wait()
            try:
                chosen, _ = pool.acquire_account(run_id, ttl_s=120.0)
                with lock:
                    winners.append(chosen["id"])
            except QuotaExhaustedError as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(f"run-{i}",)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert winners == [acc["id"]]
        assert len(errors) == 3
        assert pool.get_account(acc["id"])["active_count"] == 1
    finally:
        db.close()


def test_oauth_refresh_success_invalid_grant_and_transient_error():
    now = [2000.0]
    calls: list[dict[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = dict(httpx.QueryParams(request.content.decode("utf-8")))
        calls.append(body)
        rt = body.get("refresh_token")
        if rt == "rt-valid":
            return httpx.Response(200, json={"access_token": "at-fresh-123", "expires_in": 3600})
        if rt == "rt-revoked":
            return httpx.Response(
                400,
                json={"error": "invalid_grant", "error_description": "Token has been expired or revoked."},
            )
        return httpx.Response(503, json={"error": "temporarily_unavailable"})

    db = Database(":memory:")
    client = _mock_client(_handler)
    try:
        pool = ColabAccountPool(
            db,
            secret_key="oauth-test-key",
            oauth_token_url="https://oauth.local/token",
            http_client=client,
            default_cooldown_s=90.0,
            _now=lambda: now[0],
        )
        good = pool.enroll_account(
            label="good",
            refresh_token="rt-valid",
            access_token="at-old",
            token_expiry=1900.0,
            client_id="cid",
            client_secret="csec",
        )
        revoked = pool.enroll_account(label="revoked", refresh_token="rt-revoked")
        flaky = pool.enroll_account(label="flaky", refresh_token="rt-flaky")

        # Expired token refreshes and caches new token.
        tok = pool.refresh_access_token(good["id"])
        assert tok == "at-fresh-123"
        assert len(calls) == 1
        # Cached fresh token does not hit network again.
        assert pool.refresh_access_token(good["id"]) == "at-fresh-123"
        assert len(calls) == 1

        # invalid_grant disables the revoked account cleanly without affecting others.
        with pytest.raises(AccountAuthError):
            pool.refresh_access_token(revoked["id"])
        rev_row = pool.get_account(revoked["id"])
        assert rev_row["disabled"] is True
        assert rev_row["enabled"] is False
        assert "revoked" in (rev_row["last_error"] or "").lower()
        assert "rt-revoked" not in (rev_row["last_error"] or "")

        # Transient 503 applies cooldown without disabling.
        with pytest.raises(AccountRefreshError):
            pool.refresh_access_token(flaky["id"])
        flaky_row = pool.get_account(flaky["id"])
        assert flaky_row["disabled"] is False
        assert flaky_row["cooldown_until"] == pytest.approx(2090.0)

        # Good account remains eligible in pool_status.
        status = pool.pool_status()
        assert status["available"] is True
        assert status["eligible_accounts"] == 1
    finally:
        client.close()
        db.close()


def test_pool_helpers_select_lease_label_remove_and_google_token_env(monkeypatch):
    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"access_token": "at-google-env", "expires_in": 3600})

    monkeypatch.delenv("COLAB_OAUTH_TOKEN_URL", raising=False)
    monkeypatch.setenv("GOOGLE_OAUTH_TOKEN_URL", "https://google-oauth.local/token")

    now = [1000.0]
    db = Database(":memory:")
    client = _mock_client(_handler)
    try:
        pool = ColabAccountPool(
            db,
            secret_key="pool-helpers-key",
            http_client=client,
            _now=lambda: now[0],
        )
        a_pro = pool.add_account(
            label="ops-pro",
            email="pro@honkware.test",
            refresh_token="rt-pro",
            tier="pro",
            cu_balance=90.0,
        )
        a_plus = pool.add_account(
            label="ops-plus",
            email="plus@honkware.test",
            refresh_token="rt-plus",
            tier="pro_plus",
            cu_balance=140.0,
        )
        assert a_plus.id == a_plus["id"]
        assert a_plus.healthy is True
        assert a_plus.status == "active"
        assert pool.get_refresh_token(a_plus.id) == "rt-plus"

        chosen = pool.select_account(gpu_tier="H100")
        assert chosen is not None and chosen.label == "ops-plus"

        lease = pool.acquire_lease(a_plus.id, job_id="job-lease-1")
        assert lease.account_id == a_plus.id
        pool.release_lease(lease)
        assert db._read("SELECT * FROM leases") == []

        pool.mark_cooldown(a_plus.id, seconds=300.0, error="preempted")
        fallback = pool.select_account(gpu_tier="H100")
        assert fallback is not None and fallback.label == "ops-pro"

        pool.mark_cooldown(a_pro.id, seconds=300.0)
        assert pool.select_account(gpu_tier="A100") is None

        tok = pool.refresh_access_token(a_pro.id, force=True)
        assert tok == "at-google-env"
        assert seen_urls == ["https://google-oauth.local/token"]

        assert pool.remove_account("ops-pro") is True
        assert pool.remove_account("ops-pro") is False
        assert pool.get_account(a_pro.id) is None
    finally:
        client.close()
        db.close()


def test_pool_status_fails_closed_when_secret_key_missing_on_seeded_db(monkeypatch):
    monkeypatch.delenv("BLOCKQUANT_SECRET_KEY", raising=False)
    db = Database(":memory:")
    try:
        empty_pool = ColabAccountPool(db, secret_key="", allow_missing_key=True)
        try:
            empty_status = empty_pool.pool_status()
            assert empty_status["available"] is False
            assert empty_status["total_accounts"] == 0
            assert empty_status["eligible_accounts"] == 0
            assert empty_status["reason"] == "No Colab accounts configured"
        finally:
            empty_pool.close()

        seeded_pool = ColabAccountPool(db, secret_key=Fernet.generate_key().decode("ascii"))
        try:
            seeded_pool.enroll_account(
                label="seeded-active",
                refresh_token="rt-seeded",
                tier="pro_plus",
                cu_balance=85.0,
            )
        finally:
            seeded_pool.close()

        nokey_pool = ColabAccountPool(db, secret_key="", allow_missing_key=True)
        try:
            st = nokey_pool.pool_status()
            assert st["available"] is False
            assert st["total_accounts"] == 1
            assert st["enabled_accounts"] == 1
            assert st["eligible_accounts"] == 0
            assert st["total_cu_balance"] is None
            assert st["best_tier"] is None
            assert st["reason"] == "BLOCKQUANT_SECRET_KEY is not configured"
        finally:
            nokey_pool.close()
    finally:
        db.close()


def test_refresh_access_token_serializes_concurrent_threads_under_token_rotation():
    import threading
    import time

    db = Database(":memory:")
    calls: list[str] = []
    call_lock = threading.Lock()
    current_refresh = {"value": "rt-v1"}

    def _handler(request: httpx.Request) -> httpx.Response:
        form = dict(
            pair.split("=", 1)
            for pair in request.content.decode("utf-8").split("&")
            if "=" in pair
        )
        submitted = form.get("refresh_token", "")
        with call_lock:
            calls.append(submitted)
            if submitted != current_refresh["value"]:
                return httpx.Response(400, json={"error": "invalid_grant"})
            current_refresh["value"] = "rt-v2"
        time.sleep(0.05)
        return httpx.Response(
            200,
            json={"access_token": "at-v2", "refresh_token": "rt-v2", "expires_in": 3600},
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        pool = ColabAccountPool(
            db,
            secret_key=Fernet.generate_key().decode("ascii"),
            oauth_token_url="https://oauth.local/token",
            http_client=client,
        )
        acc = pool.enroll_account(
            label="rot-acct",
            refresh_token="rt-v1",
            access_token="at-expired",
            token_expiry=time.time() - 60.0,
            tier="pro_plus",
            max_concurrency=2,
        )

        barrier = threading.Barrier(2)
        results: list[str] = []
        errors: list[Exception] = []

        def _worker():
            try:
                barrier.wait(timeout=5.0)
                tok = pool.refresh_access_token(acc.id)
                results.append(tok)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker), threading.Thread(target=_worker)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert errors == []
        assert results == ["at-v2", "at-v2"]
        assert calls == ["rt-v1"]
        updated = pool.get_account(acc.id)
        assert updated is not None
        assert updated.disabled is False
        assert pool.get_refresh_token(acc.id) == "rt-v2"
    finally:
        client.close()
        db.close()


def test_exceeds_l4_model_cap_falls_back_to_size_gb_when_params_b_is_zero():
    from blockquant.providers.colab.backend import _exceeds_l4_model_cap

    assert _exceeds_l4_model_cap(0, 40.0) is True
    assert _exceeds_l4_model_cap(0.0, 14.0) is False
    assert _exceeds_l4_model_cap(-1.0, 40.0) is True
    assert _exceeds_l4_model_cap(14.0, 40.0) is False
    assert _exceeds_l4_model_cap(32.0, 10.0) is True

