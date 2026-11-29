"""Admin-protected Google Colab OAuth enrollment and account pool routes."""
from __future__ import annotations

import os
import secrets
import time
import urllib.parse
from typing import Any, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from api.auth import require_admin_token
from api.schemas import EnrollColabAccountRequest
from blockquant.providers.colab.pool import DEFAULT_OAUTH_TOKEN_URL, SecretKeyError

router = APIRouter()

DEFAULT_OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
DEFAULT_OAUTH_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
DEFAULT_OAUTH_SCOPES = "https://www.googleapis.com/auth/colaboratory openid email"
OAUTH_STATE_KIND = "colab_oauth_state"
DEFAULT_OAUTH_STATE_TTL_S = 600.0


def _oauth_client_id(request: Request) -> str:
    return (
        getattr(request.app.state, "colab_oauth_client_id", None)
        or os.environ.get("COLAB_OAUTH_CLIENT_ID")
        or ""
    ).strip()


def _oauth_client_secret(request: Request) -> str:
    return (
        getattr(request.app.state, "colab_oauth_client_secret", None)
        or os.environ.get("COLAB_OAUTH_CLIENT_SECRET")
        or ""
    ).strip()


def _oauth_auth_url(request: Request) -> str:
    return (
        getattr(request.app.state, "colab_oauth_auth_url", None)
        or os.environ.get("COLAB_OAUTH_AUTH_URL")
        or os.environ.get("GOOGLE_OAUTH_AUTH_URL")
        or DEFAULT_OAUTH_AUTH_URL
    ).strip()


def _oauth_token_url(request: Request) -> str:
    return (
        getattr(request.app.state, "colab_oauth_token_url", None)
        or os.environ.get("COLAB_OAUTH_TOKEN_URL")
        or os.environ.get("GOOGLE_OAUTH_TOKEN_URL")
        or DEFAULT_OAUTH_TOKEN_URL
    ).strip()


def _oauth_userinfo_url(request: Request) -> str:
    return (
        getattr(request.app.state, "colab_oauth_userinfo_url", None)
        or os.environ.get("COLAB_OAUTH_USERINFO_URL")
        or os.environ.get("GOOGLE_OAUTH_USERINFO_URL")
        or os.environ.get("GOOGLE_USERINFO_URL")
        or DEFAULT_OAUTH_USERINFO_URL
    ).strip()


def _oauth_redirect_uri(request: Request, explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    configured = (
        getattr(request.app.state, "colab_oauth_redirect_uri", None)
        or os.environ.get("COLAB_OAUTH_REDIRECT_URI")
        or ""
    ).strip()
    if configured:
        return configured
    return str(request.url_for("colab_oauth_callback"))


@router.get("/auth/colab/start", dependencies=[Depends(require_admin_token)])
def colab_oauth_start(
    request: Request,
    label: str = Query(default="colab-account", min_length=1, max_length=120),
    tier: Literal["pro", "pro_plus", "enterprise", "unknown"] = Query(default="pro"),
    max_concurrency: int = Query(default=1, ge=1, le=8),
    redirect_uri: str | None = Query(default=None),
    redirect: bool = Query(default=False),
) -> Any:
    pool = request.app.state.colab_pool
    db = request.app.state.db

    client_id = _oauth_client_id(request)
    if not client_id:
        raise HTTPException(status_code=503, detail="COLAB_OAUTH_CLIENT_ID is not configured")
    try:
        pool.require_secret_key()
    except SecretKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    ttl_s = float(getattr(request.app.state, "colab_oauth_state_ttl_s", DEFAULT_OAUTH_STATE_TTL_S))
    resolved_redirect = _oauth_redirect_uri(request, redirect_uri)
    state = secrets.token_urlsafe(32)
    lease_key = f"colab:oauth_state:{state}"
    ok = db.acquire_lease(
        lease_key,
        owner_id="oauth",
        kind=OAUTH_STATE_KIND,
        ttl_s=ttl_s,
        metadata={
            "label": label.strip(),
            "tier": tier,
            "max_concurrency": max_concurrency,
            "redirect_uri": resolved_redirect,
        },
    )
    if not ok:
        raise HTTPException(status_code=500, detail="Could not persist OAuth CSRF state")

    query = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": resolved_redirect,
            "response_type": "code",
            "scope": os.environ.get("COLAB_OAUTH_SCOPES", DEFAULT_OAUTH_SCOPES),
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
    )
    auth_url = f"{_oauth_auth_url(request)}?{query}"
    if redirect:
        return RedirectResponse(url=auth_url, status_code=302)
    return {
        "url": auth_url,
        "auth_url": auth_url,
        "state": state,
        "expires_in": int(ttl_s),
    }


@router.get("/auth/colab/callback", name="colab_oauth_callback")
def colab_oauth_callback(
    request: Request,
    state: str | None = Query(default=None),
    code: str | None = Query(default=None),
    error: str | None = Query(default=None),
) -> dict[str, Any]:
    pool = request.app.state.colab_pool
    try:
        pool.require_secret_key()
    except SecretKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not state or not state.strip():
        raise HTTPException(status_code=400, detail="Missing OAuth state")

    db = request.app.state.db
    consumed = db.consume_lease(f"colab:oauth_state:{state.strip()}", kind=OAUTH_STATE_KIND)
    if consumed is None:
        raise HTTPException(status_code=400, detail="Invalid, expired, or reused OAuth state")

    if error:
        safe_err = " ".join(str(error).split())[:120]
        raise HTTPException(status_code=400, detail=f"OAuth authorization rejected: {safe_err}")
    if not code or not code.strip():
        raise HTTPException(status_code=400, detail="Missing OAuth authorization code")

    meta = consumed.get("metadata") or {}
    client_id = _oauth_client_id(request)
    client_secret = _oauth_client_secret(request)
    redirect_uri = str(meta.get("redirect_uri") or _oauth_redirect_uri(request))

    form: dict[str, str] = {
        "grant_type": "authorization_code",
        "code": code.strip(),
        "redirect_uri": redirect_uri,
    }
    if client_id:
        form["client_id"] = client_id
    if client_secret:
        form["client_secret"] = client_secret

    oauth_http = getattr(request.app.state, "oauth_client", None)
    owns_http = oauth_http is None
    http = oauth_http or httpx.Client(timeout=20.0)
    email = ""
    try:
        try:
            resp = http.post(_oauth_token_url(request), data=form)
        except httpx.RequestError as exc:
            raise HTTPException(status_code=502, detail="Failed to reach Google OAuth token endpoint") from exc

        try:
            tok_body = resp.json()
        except ValueError:
            tok_body = {}
        if not isinstance(tok_body, dict):
            tok_body = {}

        if resp.status_code != 200:
            err_code = str(tok_body.get("error") or f"HTTP {resp.status_code}")[:80]
            raise HTTPException(status_code=400, detail=f"OAuth token exchange failed ({err_code})")

        refresh_token = str(tok_body.get("refresh_token") or "").strip()
        if not refresh_token:
            raise HTTPException(
                status_code=400,
                detail="OAuth token response did not include a refresh_token (ensure prompt=consent)",
            )

        access_token = str(tok_body.get("access_token") or "").strip() or None
        expires_in = tok_body.get("expires_in")
        token_expiry: float | None = None
        if expires_in is not None:
            try:
                token_expiry = time.time() + max(60.0, float(expires_in))
            except (TypeError, ValueError):
                token_expiry = None

        email = str(tok_body.get("email") or "").strip()
        if not email and access_token:
            try:
                ui_resp = http.get(
                    _oauth_userinfo_url(request),
                    headers={"Authorization": f"Bearer {access_token}"},
                )
                if ui_resp.status_code == 200:
                    ui_body = ui_resp.json()
                    if isinstance(ui_body, dict):
                        email = str(ui_body.get("email") or "").strip()
            except Exception:
                pass
    finally:
        if owns_http:
            http.close()

    try:
        account = pool.enroll_account(
            label=str(meta.get("label") or "colab-account"),
            refresh_token=refresh_token,
            access_token=access_token,
            token_expiry=token_expiry,
            client_id=client_id or None,
            client_secret=client_secret or None,
            email=email or None,
            tier=str(meta.get("tier") or "pro"),
            max_concurrency=int(meta.get("max_concurrency") or 1),
        )
    except SecretKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if access_token:
        backends = getattr(request.app.state, "backends", None) or {}
        colab_be = backends.get("colab")
        client = getattr(colab_be, "_client", None) if colab_be is not None else None
        if (
            client is not None
            and getattr(colab_be, "_refresh_quota_on_status", True)
            and hasattr(client, "ccu_info")
        ):
            try:
                info = client.ccu_info(access_token)
                if isinstance(info, dict):
                    updated = pool.update_quota(
                        account["id"],
                        cu_balance=info.get("cu_balance"),
                        cu_burn_rate=info.get("cu_burn_rate"),
                        tier=info.get("tier"),
                    )
                    if updated is not None:
                        account = updated
            except Exception:
                pass

    return {
        "enrolled": True,
        "id": account["id"],
        "label": account["label"],
        "email": account["email"],
        "account": account,
    }


@router.get("/api/v1/colab/accounts", dependencies=[Depends(require_admin_token)])
def list_colab_accounts(
    request: Request,
    include_disabled: bool = Query(default=True),
) -> dict[str, Any]:
    pool = request.app.state.colab_pool
    return {"accounts": pool.list_accounts(include_disabled=include_disabled)}


@router.post("/api/v1/colab/accounts", status_code=201, dependencies=[Depends(require_admin_token)])
def enroll_colab_account(
    payload: EnrollColabAccountRequest,
    request: Request,
) -> dict[str, Any]:
    pool = request.app.state.colab_pool
    try:
        return pool.enroll_account(
            label=payload.label,
            refresh_token=payload.refresh_token,
            access_token=payload.access_token,
            token_expiry=payload.token_expiry,
            client_id=payload.client_id,
            client_secret=payload.client_secret,
            email=payload.email,
            tier=payload.tier,
            cu_balance=payload.cu_balance,
            cu_burn_rate=payload.cu_burn_rate,
            max_concurrency=payload.max_concurrency,
        )
    except SecretKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/api/v1/colab/accounts/{account_id}", dependencies=[Depends(require_admin_token)])
def delete_colab_account(account_id: str, request: Request) -> dict[str, Any]:
    pool = request.app.state.colab_pool
    if not pool.remove_account(account_id):
        raise HTTPException(status_code=404, detail=f"Colab account {account_id!r} not found")
    return {"deleted": True, "id": account_id}
