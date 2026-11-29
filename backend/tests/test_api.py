from fastapi.testclient import TestClient

import api.main as api_main


client = TestClient(api_main.app)


def test_health_returns_service_status():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "celery" in response.json()


def test_submit_job_returns_503_when_unconfigured():
    response = client.post(
        "/api/v1/quant",
        json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"]},
    )

    assert response.status_code == 503


def test_submit_job_rejects_bad_payloads():
    response = client.post(
        "/api/v1/quant",
        json={"model_id": "../bad", "provider": "lambda", "variants": ["../../oops"]},
    )

    assert response.status_code == 422


def test_get_job_returns_503_when_unconfigured():
    response = client.get("/api/v1/jobs/job-123")

    assert response.status_code == 503
