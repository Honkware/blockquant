"""Unit tests for the `bq` operator CLI against an in-memory FastAPI control plane."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from api.main import create_app
from blockquant.cli import main as cli_main


def _make_client():
    app = create_app(
        db_path=":memory:",
        api_token="api-cli-tok",
        admin_token="adm-cli-tok",
        secret_key="cli-secret-key-for-colab",
        backends={},
        preflight_fn=lambda model_id, **kw: {
            "model_id": model_id,
            "exists": True,
            "arch": "Qwen2ForCausalLM",
            "arch_supported": True,
            "size_gb": 15.2,
        },
    )
    return app, TestClient(app)


def test_cli_health_preflight_quote_jobs_settings_and_colab_remote_api(capsys):
    app, client = _make_client()
    try:
        rc = cli_main(["--json", "health"], client=client)
        assert rc == 0
        assert json.loads(capsys.readouterr().out)["status"] == "ok"

        rc = cli_main(["--token", "api-cli-tok", "--json", "preflight", "Qwen/Qwen2.5-7B-Instruct"], client=client)
        assert rc == 0
        assert json.loads(capsys.readouterr().out)["size_gb"] == 15.2

        rc = cli_main(
            ["--token", "api-cli-tok", "--json", "quote", "Qwen/Qwen2.5-7B-Instruct", "--variants", "4.0,5.0", "--size-gb", "15.2"],
            client=client,
        )
        assert rc == 0
        q = json.loads(capsys.readouterr().out)
        assert q["provider_selected"] == "runpod"
        assert q["fallback_to_runpod"] is True

        rc = cli_main(
            ["--token", "api-cli-tok", "--json", "jobs", "create", "Qwen/Qwen2.5-7B-Instruct", "--variants", "4.0", "--provider", "runpod"],
            client=client,
        )
        assert rc == 0
        job_id = json.loads(capsys.readouterr().out)["id"]

        rc = cli_main(["--token", "api-cli-tok", "--json", "jobs", "list"], client=client)
        assert rc == 0
        assert json.loads(capsys.readouterr().out)["total"] == 1

        rc = cli_main(["--token", "api-cli-tok", "--json", "jobs", "get", job_id], client=client)
        assert rc == 0
        assert json.loads(capsys.readouterr().out)["id"] == job_id

        rc = cli_main(["--token", "api-cli-tok", "--json", "jobs", "cancel", job_id, "--reason", "operator"], client=client)
        assert rc == 0
        assert json.loads(capsys.readouterr().out)["status"] == "cancelled"

        # Events stream replays persisted events and exits cleanly for terminal job.
        rc = cli_main(["--token", "api-cli-tok", "jobs", "events", job_id], client=client)
        assert rc == 0
        ev_lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
        assert len(ev_lines) >= 2
        assert ev_lines[-1]["payload"]["status"] == "cancelled"

        # Settings get and admin set.
        rc = cli_main(
            ["--admin-token", "adm-cli-tok", "--json", "settings", "set", "--paused", "true", "--max-variants", "8"],
            client=client,
        )
        assert rc == 0
        st = json.loads(capsys.readouterr().out)
        assert st["paused"] is True and st["max_variants"] == 8

        rc = cli_main(["--token", "api-cli-tok", "--json", "settings", "get"], client=client)
        assert rc == 0
        assert json.loads(capsys.readouterr().out)["max_variants"] == 8

        # Colab remote API mode: add-account, list-accounts, remove-account (zero token echo).
        rc = cli_main(
            [
                "--admin-token",
                "adm-cli-tok",
                "--json",
                "colab",
                "add-account",
                "--label",
                "ops-primary",
                "--refresh-token",
                "rt-secret-cli-remote",
                "--tier",
                "pro_plus",
                "--cu-balance",
                "95.0",
            ],
            client=client,
        )
        assert rc == 0
        add_out = capsys.readouterr().out
        assert "rt-secret-cli-remote" not in add_out
        assert "encrypted_credentials" not in add_out
        added = json.loads(add_out)
        acc_id = added["id"]
        assert added["label"] == "ops-primary"
        assert added["tier"] == "pro_plus"

        rc = cli_main(["--admin-token", "adm-cli-tok", "--json", "colab", "list-accounts"], client=client)
        assert rc == 0
        list_out = capsys.readouterr().out
        assert "rt-secret-cli-remote" not in list_out
        assert "encrypted_credentials" not in list_out
        listed = json.loads(list_out)
        assert len(listed["accounts"]) == 1
        assert listed["accounts"][0]["id"] == acc_id

        rc = cli_main(["--admin-token", "adm-cli-tok", "--json", "colab", "remove-account", acc_id], client=client)
        assert rc == 0
        assert json.loads(capsys.readouterr().out)["deleted"] is True
    finally:
        client.close()
        app.state.db.close()


def test_cli_colab_local_db_mode(tmp_path, capsys):
    db_file = tmp_path / "local_colab.db"

    # Missing secret key fails closed with exit 1.
    rc = cli_main(
        [
            "--json",
            "colab",
            "--db-path",
            str(db_file),
            "--secret-key",
            "",
            "add-account",
            "--label",
            "local-1",
            "--refresh-token",
            "rt-local-secret",
        ]
    )
    assert rc == 1
    assert "BLOCKQUANT_SECRET_KEY" in capsys.readouterr().err

    # Valid secret key enrolls, lists, and removes cleanly with zero secret output.
    rc = cli_main(
        [
            "--json",
            "colab",
            "--db-path",
            str(db_file),
            "--secret-key",
            "local-secret-pass",
            "add-account",
            "--label",
            "local-1",
            "--refresh-token",
            "rt-local-secret",
            "--tier",
            "enterprise",
        ]
    )
    assert rc == 0
    out_add = capsys.readouterr().out
    assert "rt-local-secret" not in out_add
    assert "encrypted_credentials" not in out_add
    acc_id = json.loads(out_add)["id"]

    rc = cli_main(
        ["--json", "colab", "--db-path", str(db_file), "list-accounts"]
    )
    assert rc == 0
    out_list = capsys.readouterr().out
    assert "rt-local-secret" not in out_list
    assert len(json.loads(out_list)["accounts"]) == 1

    rc = cli_main(
        ["--json", "colab", "--db-path", str(db_file), "remove-account", acc_id]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["deleted"] is True

    rc = cli_main(
        [
            "--json",
            "colab",
            "--db-path",
            str(db_file),
            "--secret-key",
            "local-secret-pass",
            "add-account",
            "--label",
            "local-by-label",
            "--refresh-token",
            "rt-local-label",
            "--tier",
            "pro_plus",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    rc = cli_main(
        ["--json", "colab", "--db-path", str(db_file), "remove-account", "local-by-label"]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["deleted"] is True


def test_cli_handles_httpx_request_error_cleanly(capsys):
    import httpx

    def _fail_transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    broken_client = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(_fail_transport))
    try:
        rc = cli_main(["--json", "health"], client=broken_client)
        assert rc == 1
        err = capsys.readouterr().err
        assert "Request failed" in err
        assert "connection refused" in err
    finally:
        broken_client.close()


