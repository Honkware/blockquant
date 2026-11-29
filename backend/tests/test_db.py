"""Unit tests for the SQLite WAL persistence layer (blockquant.db)."""
from __future__ import annotations

import sqlite3
import threading

import pytest

from blockquant.db import DEFAULT_SETTINGS, Database


def test_file_backed_database_enables_wal_foreign_keys_and_busy_timeout(tmp_path):
    db = Database(tmp_path / "state.db")
    try:
        assert str(db.pragma("journal_mode")).lower() == "wal"
        assert db.pragma("foreign_keys") == 1
        assert db.pragma("busy_timeout") == 5000

        # Foreign-key enforcement rejects orphan job_runs.
        with pytest.raises(sqlite3.IntegrityError):
            db.create_run({"job_id": "nonexistent-job", "provider": "runpod"})
    finally:
        db.close()


def test_job_crud_metadata_patch_and_stale_filter():
    db = Database(":memory:")
    try:
        j1 = db.create_job(
            {
                "id": "job-old",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "status": "pending_approval",
                "requester_id": "u1",
                "created_at": 1000.0,
            }
        )
        db.create_job(
            {
                "id": "job-fresh",
                "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
                "status": "pending_approval",
                "requester_id": "u2",
                "created_at": 30_000.0,
            }
        )
        assert j1["status"] == "pending_approval"

        stale_jobs, total = db.list_jobs(stale=True, stale_older_than_s=21600.0, remind_every_s=43200.0, now=35_000.0)
        assert total == 1
        assert [j["id"] for j in stale_jobs] == ["job-old"]

        # Patch metadata including reminded_at -> indexed reminded_at column updates and suppresses reminder.
        patched = db.patch_job_metadata("job-old", {"channel_id": "ch-1", "reminded_at": 34_000.0})
        assert patched["metadata"]["channel_id"] == "ch-1"
        assert patched["reminded_at"] == 34_000.0

        stale_after, _ = db.list_jobs(stale=True, stale_older_than_s=21600.0, remind_every_s=43200.0, now=35_000.0)
        assert stale_after == []

        # Once reminder interval passes, both old and now-aged fresh jobs appear oldest-first.
        stale_again, _ = db.list_jobs(stale=True, stale_older_than_s=21600.0, remind_every_s=43200.0, now=80_000.0)
        assert [j["id"] for j in stale_again] == ["job-old", "job-fresh"]
    finally:
        db.close()


def test_atomic_status_transition_prevents_concurrent_double_approval(tmp_path):
    db = Database(tmp_path / "race.db")
    try:
        db.create_job(
            {
                "id": "job-race",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "status": "pending_approval",
            }
        )
        barrier = threading.Barrier(4)
        outcomes: list[bool] = []
        lock = threading.Lock()

        def _approve(who: str):
            barrier.wait()
            ok, _ = db.transition_job_status(
                "job-race",
                {"pending_approval"},
                "queued",
                approved_by=who,
            )
            with lock:
                outcomes.append(ok)

        threads = [threading.Thread(target=_approve, args=(f"admin-{i}",)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert outcomes.count(True) == 1
        assert outcomes.count(False) == 3
        assert db.get_job("job-race")["status"] == "queued"
    finally:
        db.close()


def test_run_events_append_and_after_id_cursor_replay():
    db = Database(":memory:")
    try:
        db.create_job({"id": "job-ev", "model_id": "Qwen/Qwen2.5-7B-Instruct", "status": "running"})
        run = db.create_run({"id": "run-1", "job_id": "job-ev", "provider": "runpod", "status": "running"})
        e1 = db.append_event("job-ev", "progress", {"pct": 10}, run_id=run["id"], stage="quantize")
        e2 = db.append_event("job-ev", "progress", {"pct": 50}, run_id=run["id"], stage="quantize")
        e3 = db.append_event("job-ev", "status", {"status": "completed"}, run_id=run["id"], stage="done")
        assert e1["id"] < e2["id"] < e3["id"]

        all_ev = db.list_events("job-ev")
        assert [e["id"] for e in all_ev] == [e1["id"], e2["id"], e3["id"]]

        tail = db.list_events("job-ev", after_id=e1["id"])
        assert [e["id"] for e in tail] == [e2["id"], e3["id"]]
        assert db.list_events("job-ev", after_id=e3["id"]) == []
    finally:
        db.close()


def test_leases_contention_ttl_expiry_renewal_and_release():
    db = Database(":memory:")
    try:
        assert db.acquire_lease("quanter:u1", "job-1", "quanter", ttl_s=60.0, now=100.0) is True
        assert db.acquire_lease("quanter:u1", "job-2", "quanter", ttl_s=60.0, now=110.0) is False
        # Same owner refreshes cleanly.
        assert db.acquire_lease("quanter:u1", "job-1", "quanter", ttl_s=60.0, now=120.0) is True
        assert db.renew_lease("quanter:u1", "job-2", ttl_s=60.0, now=130.0) is False
        assert db.renew_lease("quanter:u1", "job-1", ttl_s=60.0, now=130.0) is True
        assert db.get_lease("quanter:u1", now=185.0)["owner_id"] == "job-1"

        # After expiry, another owner can acquire.
        assert db.get_lease("quanter:u1", now=200.0) is None
        assert db.acquire_lease("quanter:u1", "job-2", "quanter", ttl_s=30.0, now=200.0) is True
        assert db.release_lease("quanter:u1", owner_id="job-1") is False
        assert db.release_lease("quanter:u1", owner_id="job-2") is True
        assert db.get_lease("quanter:u1", now=205.0) is None
    finally:
        db.close()


def test_settings_and_provider_accounts_crud():
    db = Database(":memory:")
    try:
        assert db.get_settings() == DEFAULT_SETTINGS
        updated = db.patch_settings({"paused": True, "max_variants": 8})
        assert updated["paused"] is True
        assert updated["max_variants"] == 8
        assert updated["default_provider"] == "auto"

        acc = db.upsert_provider_account(
            {
                "id": "acc-1",
                "provider": "colab",
                "label": "primary",
                "email": "ops@example.com",
                "tier": "pro_plus",
                "encrypted_credentials": "ciphertext",
                "cu_balance": 100.0,
            }
        )
        assert acc["label"] == "primary"
        assert len(db.list_provider_accounts("colab")) == 1

        updated_acc = db.update_provider_account("acc-1", cu_balance=42.5, cooldown_until=999.0, disabled=True)
        assert updated_acc is not None
        assert updated_acc["cu_balance"] == 42.5
        assert updated_acc["cooldown_until"] == 999.0
        assert updated_acc["disabled"] is True
        assert updated_acc["label"] == "primary"

        with pytest.raises(ValueError):
            db.update_provider_account("acc-1", unknown_col="nope")

        # Deleting an account also deletes its active Colab account leases.
        assert db.acquire_lease("colab:account:acc-1:run-1", "run-1", "colab_account", ttl_s=60.0, now=100.0) is True
        assert db.delete_provider_account("acc-1") is True
        assert db.get_provider_account("acc-1") is None
        assert db.get_lease("colab:account:acc-1:run-1", now=105.0) is None
    finally:
        db.close()


def test_consume_lease_is_single_use_and_respects_expiry():
    db = Database(":memory:")
    try:
        assert db.acquire_lease(
            "colab:oauth_state:tok-1",
            "oauth",
            "colab_oauth_state",
            ttl_s=60.0,
            metadata={"label": "ops"},
            now=500.0,
        )
        # First consume succeeds and returns metadata.
        consumed = db.consume_lease("colab:oauth_state:tok-1", kind="colab_oauth_state", now=510.0)
        assert consumed is not None
        assert consumed["metadata"]["label"] == "ops"

        # Replay fails atomically.
        assert db.consume_lease("colab:oauth_state:tok-1", kind="colab_oauth_state", now=511.0) is None

        # Expired state fails cleanly.
        assert db.acquire_lease(
            "colab:oauth_state:tok-2",
            "oauth",
            "colab_oauth_state",
            ttl_s=30.0,
            now=500.0,
        )
        assert db.consume_lease("colab:oauth_state:tok-2", kind="colab_oauth_state", now=535.0) is None
    finally:
        db.close()


def test_delete_provider_account_uses_exact_lease_prefix():
    db = Database(":memory:")
    try:
        db.upsert_provider_account(
            {
                "id": "acct_1",
                "provider": "colab",
                "label": "underscore",
                "tier": "pro",
                "encrypted_credentials": "enc-1",
            }
        )
        db.upsert_provider_account(
            {
                "id": "acctX1",
                "provider": "colab",
                "label": "sibling",
                "tier": "pro",
                "encrypted_credentials": "enc-2",
            }
        )
        assert db.acquire_lease("colab:account:acct_1:run-1", "run-1", "colab_account", ttl_s=120.0, now=100.0)
        assert db.acquire_lease("colab:account:acctX1:run-2", "run-2", "colab_account", ttl_s=120.0, now=100.0)

        assert db.delete_provider_account("acct_1") is True
        assert db.get_lease("colab:account:acct_1:run-1", now=105.0) is None
        assert db.get_lease("colab:account:acctX1:run-2", now=105.0) is not None
    finally:
        db.close()


def test_get_settings_honors_kl_env_vars_and_db_overrides(monkeypatch):
    monkeypatch.setenv("BLOCKQUANT_KL_EVAL", "0")
    monkeypatch.setenv("BLOCKQUANT_KL_SPLIT", "false")
    db = Database(":memory:")
    try:
        s = db.get_settings()
        assert s["kl_eval"] is False
        assert s["kl_split"] is False

        patched = db.patch_settings({"kl_eval": True, "kl_split": True})
        assert patched["kl_eval"] is True
        assert patched["kl_split"] is True
    finally:
        db.close()


def test_reconcile_orphaned_jobs_transitions_active_jobs_and_releases_leases():
    db = Database(":memory:")
    try:
        db.upsert_provider_account(
            {
                "id": "acc-1",
                "provider": "colab",
                "label": "acct",
                "tier": "pro",
                "encrypted_credentials": "enc",
                "active_count": 1,
            }
        )
        db.create_job(
            {
                "id": "job-q-run",
                "kind": "quant",
                "status": "running",
                "model_id": "Qwen/Qwen3-8B",
                "requester_id": "quanter-1",
            }
        )
        db.create_job(
            {
                "id": "job-cb-run",
                "kind": "catbench",
                "status": "queued",
                "model_id": "Qwen/Qwen3-8B",
                "requester_id": "user-2",
            }
        )
        db.create_job(
            {
                "id": "job-pending",
                "kind": "quant",
                "status": "pending_approval",
                "model_id": "Qwen/Qwen3-8B",
                "requester_id": "user-3",
            }
        )
        run = db.create_run({"id": "run-1", "job_id": "job-q-run", "provider": "colab", "status": "running"})
        assert db.acquire_lease("quanter:quanter-1", "job-q-run", "quanter", ttl_s=300.0, now=100.0)
        assert db.acquire_lease("catbench:global", "job-cb-run", "catbench", ttl_s=300.0, now=100.0)
        assert db.acquire_lease(
            "colab:account:acc-1:run-1",
            run["id"],
            "colab_account",
            ttl_s=300.0,
            metadata={"account_id": "acc-1", "job_id": "job-q-run"},
            now=100.0,
        )
        assert db.acquire_lease("expired:key", "old", "other", ttl_s=1.0, now=50.0)

        summary = db.reconcile_orphaned_jobs(now=200.0)
        assert set(summary["jobs"]) == {"job-q-run", "job-cb-run"}
        assert summary["runs"] == ["run-1"]
        assert db.count_active_runs() == 0
        assert db.count_active_jobs_for_requester("quanter-1") == 0

        j_q = db.get_job("job-q-run", include_runs=True)
        assert j_q["status"] == "interrupted"
        assert j_q["runs"][0]["status"] == "failed"
        assert j_q["runs"][0]["ended_at"] == 200.0
        evs_q = db.list_events("job-q-run")
        assert evs_q[-1]["kind"] == "status"
        assert evs_q[-1]["stage"] == "interrupted"
        assert evs_q[-1]["payload"]["status"] == "interrupted"

        assert db.get_job("job-cb-run")["status"] == "interrupted"
        assert db.get_job("job-pending")["status"] == "pending_approval"
        assert db.get_lease("quanter:quanter-1", now=200.0) is None
        assert db.get_lease("catbench:global", now=200.0) is None
        assert db.get_lease("colab:account:acc-1:run-1", now=200.0) is None
        assert db.get_provider_account("acc-1")["active_count"] == 0
    finally:
        db.close()


