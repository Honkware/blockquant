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


def test_cli_health_preflight_quote_jobs_settings_and_colab_stub(capsys):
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

        # Colab placeholder exits 2 with clear stderr note.
        rc = cli_main(["colab", "list-accounts"], client=client)
        assert rc == 2
        assert "PR 3" in capsys.readouterr().err
    finally:
        client.close()
        app.state.db.close()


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

