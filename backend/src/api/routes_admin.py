"""Health and settings routes for the BlockQuant control plane."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from api.auth import is_admin_token_present, require_admin_token, require_api_token
from api.schemas import SettingsPatch

router = APIRouter()

API_VERSION = "0.1.0"


def _provider_health(backend, provider: str, unit: str, *, include_financial: bool) -> dict[str, Any]:
    if backend is None:
        return {
            "available": False,
            "unit": unit,
            "balance": None,
            "rate_per_hour": None,
            "details": {"configured": False},
        }
    try:
        q = backend.quota_status()
    except Exception as exc:
        details: dict[str, Any] = {"configured": True}
        if include_financial:
            details["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        else:
            details["error"] = "Provider quota check failed"
        return {
            "available": False,
            "unit": unit,
            "balance": None,
            "rate_per_hour": None,
            "details": details,
        }
    details = dict(q.details or {})
    if not include_financial:
        for key in (
            "current_spend_per_hr",
            "balance",
            "cu_balance",
            "cu_burn_rate",
            "total_cu_balance",
            "burn_rate",
        ):
            details.pop(key, None)
    return {
        "available": bool(q.available),
        "unit": q.unit or unit,
        "balance": q.balance if include_financial else None,
        "rate_per_hour": q.rate_per_hour if include_financial else None,
        "details": details,
    }


@router.get("/health")
def liveness() -> dict[str, str]:
    return {"status": "ok", "version": API_VERSION}


@router.get("/api/v1/health")
def api_health(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    backends = request.app.state.backends
    show_balances = is_admin_token_present(request)
    settings = db.get_settings()
    return {
        "status": "ok",
        "version": API_VERSION,
        "paused": bool(settings.get("paused", False)),
        "active_runs": db.count_active_runs(),
        "providers": {
            "colab": _provider_health(backends.get("colab"), "colab", "cu", include_financial=show_balances),
            "runpod": _provider_health(backends.get("runpod"), "runpod", "usd", include_financial=show_balances),
        },
    }


@router.get("/api/v1/settings", dependencies=[Depends(require_api_token)])
def get_settings(request: Request) -> dict[str, Any]:
    return request.app.state.db.get_settings()


@router.patch("/api/v1/settings", dependencies=[Depends(require_admin_token)])
def patch_settings(payload: SettingsPatch, request: Request) -> dict[str, Any]:
    updates = {k: getattr(payload, k) for k in payload.model_fields_set}
    if not updates:
        return request.app.state.db.get_settings()
    return request.app.state.db.patch_settings(updates)
