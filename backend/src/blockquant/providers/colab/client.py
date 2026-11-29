"""HTTP and Jupyter WebSocket client for the Google Colab runtime API."""
from __future__ import annotations

import base64
import json
import os
import posixpath
import re
import time
import urllib.parse
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import connect as ws_sync_connect

from blockquant.providers.base import (
    BackendError,
    BackendTimeoutError,
    CapacityError,
    PreemptedRun,
    QuotaExhaustedError,
)

DEFAULT_COLAB_API_BASE = "https://colab.research.google.com"
DEFAULT_COLAB_GAPI_BASE = "https://colab.pa.googleapis.com"
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SHELL_SENTINEL = "__BQ_SHELL_RESULT_9f4b__:"


@dataclass
class ColabAssignment:
    endpoint: str
    proxy_url: str
    proxy_token: str
    proxy_token_expires_at: float
    accelerator: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def strip_xssi_prefix(text: str) -> str:
    """Remove Google's XSSI JSON prefix if present."""
    if text.startswith(")]}'\r\n"):
        return text[6:]
    if text.startswith(")]}'\n"):
        return text[5:]
    if text.startswith(")]}'"):
        return text[4:].lstrip("\r\n")
    return text


def _validate_contents_candidate(candidate: str, original: str) -> str:
    if not candidate or "\x00" in candidate or "\\" in candidate:
        raise ValueError(f"Invalid remote path (traversal rejected): {original!r}")
    raw_parts = candidate.split("/")
    if any(part == ".." for part in raw_parts):
        raise ValueError(f"Invalid remote path (traversal rejected): {original!r}")
    cleaned = [p for p in raw_parts if p and p != "."]
    if not cleaned:
        raise ValueError(f"Invalid remote path (empty): {original!r}")
    normed = posixpath.normpath("/".join(cleaned))
    if normed in (".", "..") or normed.startswith("../") or "/../" in f"/{normed}/":
        raise ValueError(f"Invalid remote path (traversal rejected): {original!r}")
    return normed.lstrip("/")


def normalize_contents_path(remote_path: str) -> str:
    """Validate and normalize a Jupyter Contents API path, rejecting traversal."""
    normed = _validate_contents_candidate(remote_path, remote_path)

    for seg in remote_path.split("/"):
        dec_seg = seg
        for _ in range(3):
            nxt = urllib.parse.unquote(dec_seg)
            if nxt == dec_seg:
                break
            dec_seg = nxt
        if "/" in dec_seg or "\\" in dec_seg or "\x00" in dec_seg or dec_seg == "..":
            raise ValueError(f"Invalid remote path (traversal rejected): {remote_path!r}")

    decoded = remote_path
    for _ in range(3):
        nxt = urllib.parse.unquote(decoded)
        if nxt == decoded:
            break
        decoded = nxt
    if decoded != remote_path:
        _validate_contents_candidate(decoded, remote_path)

    return normed


def _encode_contents_path(norm_path: str) -> str:
    return "/".join(urllib.parse.quote(seg, safe="") for seg in norm_path.split("/"))


def _parse_json_xssi(resp: httpx.Response, *, context: str) -> dict[str, Any]:
    cleaned = strip_xssi_prefix(resp.text or "").strip()
    if not cleaned:
        return {}
    try:
        data = json.loads(cleaned)
    except ValueError as exc:
        preview = cleaned[:160].replace("\n", " ")
        raise BackendError(f"Invalid JSON from Colab {context} (HTTP {resp.status_code}): {preview}") from exc
    if not isinstance(data, dict):
        raise BackendError(f"Unexpected JSON payload from Colab {context} (HTTP {resp.status_code})")
    return data


def _extract_xsrf_token(resp: httpx.Response, data: dict[str, Any]) -> str:
    tok = (
        data.get("token")
        or data.get("xsrfToken")
        or data.get("xsrf_token")
        or resp.headers.get("X-Goog-Colab-Token")
        or ""
    )
    return str(tok).strip()


def _ws_uri_for_kernel(proxy_url: str, kernel_id: str, session_id: str) -> str:
    base = proxy_url.rstrip("/")
    if base.startswith("https://"):
        ws_base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        ws_base = "ws://" + base[len("http://") :]
    elif base.startswith(("ws://", "wss://")):
        ws_base = base
    else:
        ws_base = "wss://" + base
    return f"{ws_base}/api/kernels/{urllib.parse.quote(kernel_id, safe='')}/channels?session_id={urllib.parse.quote(session_id, safe='')}"


class ColabClient:
    """Isolated httpx and WebSocket client for Colab assignment and Jupyter proxy APIs."""

    def __init__(
        self,
        *,
        api_base_url: str | None = None,
        gapi_base_url: str | None = None,
        ccu_info_url: str | None = None,
        http_client: httpx.Client | None = None,
        ws_connect: Callable[..., Any] | None = None,
        client_agent: str = "vscode",
        request_timeout_s: float = 30.0,
        post_reply_grace_s: float = 2.0,
        _now: Callable[[], float] = time.monotonic,
        _wall_now: Callable[[], float] = time.time,
        _sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_base = (
            api_base_url or os.environ.get("COLAB_API_BASE_URL") or DEFAULT_COLAB_API_BASE
        ).rstrip("/")
        self._gapi_base = (
            gapi_base_url or os.environ.get("COLAB_GAPI_BASE_URL") or DEFAULT_COLAB_GAPI_BASE
        ).rstrip("/")
        self._ccu_info_url = (ccu_info_url or os.environ.get("COLAB_CCU_INFO_URL") or "").strip()
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=request_timeout_s)
        self._ws_connect = ws_connect or ws_sync_connect
        self._client_agent = client_agent
        self._post_reply_grace_s = max(0.05, float(post_reply_grace_s))
        self._now = _now
        self._wall_now = _wall_now
        self._sleep = _sleep

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def _auth_headers(self, access_token: str, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {access_token}",
            "X-Colab-Client-Agent": self._client_agent,
        }
        if extra:
            headers.update(extra)
        return headers

    def _proxy_headers(self, proxy_token: str) -> dict[str, str]:
        return {
            "X-Colab-Runtime-Proxy-Token": proxy_token,
            "X-Colab-Client-Agent": self._client_agent,
        }

    def _request_with_refresh(
        self,
        method: str,
        url: str,
        access_token: str,
        *,
        params: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        refresh_token_cb: Callable[[], str] | None = None,
    ) -> tuple[httpx.Response, str]:
        token = access_token
        for attempt in range(2):
            try:
                resp = self._http.request(
                    method,
                    url,
                    params=params,
                    headers=self._auth_headers(token, extra_headers),
                    json=json_body,
                )
            except httpx.RequestError as exc:
                raise BackendError(f"Colab HTTP request failed ({method} {url}): {type(exc).__name__}") from exc

            if resp.status_code == 401 and attempt == 0 and refresh_token_cb is not None:
                token = refresh_token_cb()
                continue
            return resp, token
        raise BackendError(f"Colab HTTP request failed after token refresh ({method} {url})")

    def _parse_assignment(self, data: dict[str, Any], requested_accel: str) -> ColabAssignment:
        endpoint = str(data.get("endpoint") or "").strip()
        proxy_info = data.get("runtimeProxyInfo") if isinstance(data.get("runtimeProxyInfo"), dict) else {}
        proxy_url = str(proxy_info.get("url") or data.get("proxy_url") or data.get("url") or "").strip()
        proxy_token = str(proxy_info.get("token") or data.get("proxy_token") or "").strip()
        expires_in = proxy_info.get("tokenExpiresInSeconds") or data.get("tokenExpiresInSeconds") or 3600
        try:
            expires_at = self._wall_now() + float(expires_in)
        except (TypeError, ValueError):
            expires_at = self._wall_now() + 3600.0
        accel = str(data.get("accelerator") or requested_accel or "").strip()
        if not endpoint or not proxy_url or not proxy_token:
            raise BackendError("Colab assign response missing endpoint or runtimeProxyInfo")
        return ColabAssignment(
            endpoint=endpoint,
            proxy_url=proxy_url.rstrip("/"),
            proxy_token=proxy_token,
            proxy_token_expires_at=expires_at,
            accelerator=accel,
            raw=data,
        )

    def _classify_assign_failure(self, status_code: int, data: dict[str, Any], raw_text: str) -> None:
        outcome = data.get("outcome")
        msg = str(
            data.get("error")
            or data.get("message")
            or data.get("reason")
            or raw_text[:200]
            or f"HTTP {status_code}"
        ).strip()
        low = msg.lower()

        if (
            status_code in (402, 403, 429)
            or outcome in (1, 2)
            or any(k in low for k in ("quota", "compute unit", "usage limit", "denylist", "insufficient"))
        ):
            raise QuotaExhaustedError(f"Colab quota exhausted: {msg}")
        if (
            status_code in (404, 409, 500, 503)
            or outcome == 5
            or any(k in low for k in ("capacity", "unavailable", "busy", "no backend", "out of stock"))
        ):
            raise CapacityError(f"Colab capacity unavailable: {msg}")
        if status_code == 401:
            raise QuotaExhaustedError("Colab authentication rejected (HTTP 401)")
        if status_code >= 400 or (outcome is not None and outcome not in (0, 4)):
            raise BackendError(f"Colab assign failed (HTTP {status_code}, outcome={outcome}): {msg}")

    def assign(
        self,
        access_token: str,
        *,
        accelerator: str,
        notebook_hash: str,
        high_ram: bool = True,
        refresh_token_cb: Callable[[], str] | None = None,
    ) -> ColabAssignment:
        params: dict[str, str] = {
            "nbh": notebook_hash,
            "variant": "GPU",
            "accelerator": accelerator,
        }
        if high_ram:
            params["shape"] = "hm"

        url = f"{self._api_base}/tun/m/assign"
        resp, token = self._request_with_refresh(
            "GET", url, access_token, params=params, refresh_token_cb=refresh_token_cb
        )
        data = _parse_json_xssi(resp, context="assign GET") if resp.text else {}
        if resp.status_code >= 400:
            self._classify_assign_failure(resp.status_code, data, resp.text)

        # Some Colab assign calls reuse an existing nbh runtime directly on GET.
        if data.get("endpoint") and (data.get("runtimeProxyInfo") or data.get("proxy_url")):
            return self._parse_assignment(data, accelerator)

        xsrf = _extract_xsrf_token(resp, data)
        if not xsrf:
            raise BackendError("Colab assign XSRF handshake did not return a token")

        post_resp, _ = self._request_with_refresh(
            "POST",
            url,
            token,
            params=params,
            extra_headers={"X-Goog-Colab-Token": xsrf},
            refresh_token_cb=refresh_token_cb,
        )
        post_data = _parse_json_xssi(post_resp, context="assign POST") if post_resp.text else {}
        if post_resp.status_code >= 400 or (
            post_data.get("outcome") is not None and post_data.get("outcome") not in (0, 4)
        ):
            self._classify_assign_failure(post_resp.status_code, post_data, post_resp.text)
        return self._parse_assignment(post_data, accelerator)

    def unassign(
        self,
        endpoint: str,
        access_token: str,
        *,
        refresh_token_cb: Callable[[], str] | None = None,
    ) -> bool:
        encoded = urllib.parse.quote(endpoint, safe="")
        url = f"{self._api_base}/tun/m/unassign/{encoded}"
        resp, token = self._request_with_refresh(
            "GET", url, access_token, refresh_token_cb=refresh_token_cb
        )
        if resp.status_code == 404:
            return True
        data = _parse_json_xssi(resp, context="unassign GET") if resp.text and resp.status_code < 500 else {}
        if resp.status_code >= 500:
            raise BackendError(f"Colab unassign GET failed (HTTP {resp.status_code})")

        xsrf = _extract_xsrf_token(resp, data)
        extra = {"X-Goog-Colab-Token": xsrf} if xsrf else None
        post_resp, _ = self._request_with_refresh(
            "POST",
            url,
            token,
            extra_headers=extra,
            refresh_token_cb=refresh_token_cb,
        )
        if post_resp.status_code in (200, 204, 404):
            return True
        raise BackendError(f"Colab unassign POST failed (HTTP {post_resp.status_code})")

    def keep_alive(
        self,
        endpoint: str,
        access_token: str,
        *,
        refresh_token_cb: Callable[[], str] | None = None,
    ) -> bool:
        url = f"{self._api_base}/tun/m/keep-alive"
        resp, _ = self._request_with_refresh(
            "GET",
            url,
            access_token,
            params={"endpoint": endpoint},
            extra_headers={"X-Colab-Tunnel": "Google"},
            refresh_token_cb=refresh_token_cb,
        )
        if resp.status_code in (401, 403, 404, 410):
            return False
        if resp.status_code >= 500:
            raise BackendError(f"Colab keep-alive server error (HTTP {resp.status_code})")
        if resp.status_code >= 400:
            return False
        if resp.text and resp.text.strip():
            data = _parse_json_xssi(resp, context="keep-alive")
            if data.get("alive") is False:
                return False
            if str(data.get("status") or "").strip().lower() in ("gone", "disconnected", "terminated", "unassigned"):
                return False
        return True

    def ccu_info(
        self,
        access_token: str,
        *,
        refresh_token_cb: Callable[[], str] | None = None,
    ) -> dict[str, Any]:
        url = self._ccu_info_url or f"{self._api_base}/tun/m/ccu-info"
        resp, _ = self._request_with_refresh(
            "GET", url, access_token, refresh_token_cb=refresh_token_cb
        )
        if resp.status_code in (401, 403):
            raise QuotaExhaustedError(f"Colab ccu-info unauthorized (HTTP {resp.status_code})")
        if resp.status_code >= 400:
            raise BackendError(f"Colab ccu-info failed (HTTP {resp.status_code})")
        data = _parse_json_xssi(resp, context="ccu-info")
        raw_balance = (
            data.get("currentBalance")
            if data.get("currentBalance") is not None
            else data.get("paidComputeUnitsBalance", data.get("cu_balance"))
        )
        raw_burn = (
            data.get("consumptionRateHourly")
            if data.get("consumptionRateHourly") is not None
            else data.get("cu_burn_rate")
        )
        raw_tier = data.get("proTier") or data.get("subscriptionTier") or data.get("tier")
        tier = str(raw_tier).strip().lower() if isinstance(raw_tier, str) and raw_tier.strip() else None
        return {
            "cu_balance": float(raw_balance) if raw_balance is not None else None,
            "cu_burn_rate": float(raw_burn) if raw_burn is not None else None,
            "tier": tier,
            "eligible_gpus": list(data.get("eligibleGpus") or data.get("eligible_gpus") or []),
            "ineligible_gpus": list(data.get("ineligibleGpus") or data.get("ineligible_gpus") or []),
            "assignments_count": int(data.get("assignmentsCount") or data.get("assignments_count") or 0),
            "raw": data,
        }

    def proxy_status(self, proxy_url: str, proxy_token: str) -> dict[str, Any]:
        base = proxy_url.rstrip("/")
        headers = self._proxy_headers(proxy_token)
        try:
            resp = self._http.get(f"{base}/api/status", headers=headers)
            if resp.status_code == 404:
                resp = self._http.get(f"{base}/api/kernels", headers=headers)
        except httpx.RequestError as exc:
            raise BackendError(f"Colab proxy status unreachable: {type(exc).__name__}") from exc
        if resp.status_code in (401, 403, 410):
            raise PreemptedRun(f"Colab runtime proxy rejected request (HTTP {resp.status_code})")
        if resp.status_code >= 400:
            raise BackendError(f"Colab proxy status failed (HTTP {resp.status_code})")
        try:
            parsed = resp.json()
        except ValueError:
            return {"ok": True}
        return parsed if isinstance(parsed, dict) else {"kernels": parsed}

    def contents_mkdir_p(self, proxy_url: str, proxy_token: str, remote_dir: str) -> None:
        norm = normalize_contents_path(remote_dir)
        base = proxy_url.rstrip("/")
        headers = self._proxy_headers(proxy_token)
        parts = norm.split("/")
        for idx in range(1, len(parts) + 1):
            prefix = "/".join(parts[:idx])
            encoded = _encode_contents_path(prefix)
            try:
                resp = self._http.put(
                    f"{base}/api/contents/{encoded}",
                    headers=headers,
                    json={"type": "directory"},
                )
            except httpx.RequestError as exc:
                raise BackendError(f"Colab contents mkdir failed: {type(exc).__name__}") from exc
            if resp.status_code in (200, 201, 409):
                continue
            if resp.status_code in (401, 403, 410):
                raise PreemptedRun(f"Colab proxy unavailable during mkdir (HTTP {resp.status_code})")
            raise BackendError(f"Colab contents mkdir failed for {prefix!r} (HTTP {resp.status_code})")

    def contents_put(self, proxy_url: str, proxy_token: str, remote_path: str, data: bytes) -> None:
        norm = normalize_contents_path(remote_path)
        parent = posixpath.dirname(norm)
        if parent:
            self.contents_mkdir_p(proxy_url, proxy_token, parent)
        encoded = _encode_contents_path(norm)
        payload = {
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(data).decode("ascii"),
        }
        try:
            resp = self._http.put(
                f"{proxy_url.rstrip('/')}/api/contents/{encoded}",
                headers=self._proxy_headers(proxy_token),
                json=payload,
            )
        except httpx.RequestError as exc:
            raise BackendError(f"Colab contents PUT failed: {type(exc).__name__}") from exc
        if resp.status_code in (200, 201):
            return
        if resp.status_code in (401, 403, 410):
            raise PreemptedRun(f"Colab proxy unavailable during upload (HTTP {resp.status_code})")
        raise BackendError(f"Colab contents PUT failed for {remote_path!r} (HTTP {resp.status_code})")

    def contents_get(self, proxy_url: str, proxy_token: str, remote_path: str) -> bytes:
        norm = normalize_contents_path(remote_path)
        encoded = _encode_contents_path(norm)
        try:
            resp = self._http.get(
                f"{proxy_url.rstrip('/')}/api/contents/{encoded}",
                params={"content": "1", "format": "base64"},
                headers=self._proxy_headers(proxy_token),
            )
        except httpx.RequestError as exc:
            raise BackendError(f"Colab contents GET failed: {type(exc).__name__}") from exc
        if resp.status_code == 404:
            raise FileNotFoundError(remote_path)
        if resp.status_code in (401, 403, 410):
            raise PreemptedRun(f"Colab proxy unavailable during download (HTTP {resp.status_code})")
        if resp.status_code >= 400:
            raise BackendError(f"Colab contents GET failed for {remote_path!r} (HTTP {resp.status_code})")
        try:
            body = resp.json()
        except ValueError as exc:
            raise BackendError(f"Invalid JSON from Colab contents GET for {remote_path!r}") from exc
        if not isinstance(body, dict):
            raise BackendError(f"Unexpected Colab contents payload for {remote_path!r}")
        if body.get("type") == "directory":
            raise IsADirectoryError(remote_path)
        fmt = str(body.get("format") or "").lower()
        content = body.get("content")
        if fmt == "base64":
            return base64.b64decode(content or "")
        if isinstance(content, bytes):
            return content
        return str(content or "").encode("utf-8")

    def create_kernel(self, proxy_url: str, proxy_token: str, *, name: str = "python3") -> str:
        try:
            resp = self._http.post(
                f"{proxy_url.rstrip('/')}/api/kernels",
                headers=self._proxy_headers(proxy_token),
                json={"name": name},
            )
        except httpx.RequestError as exc:
            raise BackendError(f"Colab kernel creation failed: {type(exc).__name__}") from exc
        if resp.status_code in (401, 403, 410):
            raise PreemptedRun(f"Colab proxy rejected kernel creation (HTTP {resp.status_code})")
        if resp.status_code >= 400:
            raise BackendError(f"Colab kernel creation failed (HTTP {resp.status_code})")
        data = resp.json()
        kernel_id = str(data.get("id") or "").strip() if isinstance(data, dict) else ""
        if not kernel_id:
            raise BackendError("Colab kernel creation response missing kernel id")
        return kernel_id

    def delete_kernel(self, proxy_url: str, proxy_token: str, kernel_id: str) -> None:
        if not kernel_id:
            return
        try:
            self._http.delete(
                f"{proxy_url.rstrip('/')}/api/kernels/{urllib.parse.quote(kernel_id, safe='')}",
                headers=self._proxy_headers(proxy_token),
            )
        except httpx.RequestError:
            return

    def interrupt_kernel(self, proxy_url: str, proxy_token: str, kernel_id: str) -> None:
        if not kernel_id:
            return
        try:
            self._http.post(
                f"{proxy_url.rstrip('/')}/api/kernels/{urllib.parse.quote(kernel_id, safe='')}/interrupt",
                headers=self._proxy_headers(proxy_token),
            )
        except httpx.RequestError:
            return

    def execute_python(
        self,
        proxy_url: str,
        proxy_token: str,
        kernel_id: str,
        code: str,
        *,
        timeout_s: float = 300.0,
    ) -> tuple[str, str, dict[str, Any]]:
        session_id = uuid.uuid4().hex
        msg_id = uuid.uuid4().hex
        uri = _ws_uri_for_kernel(proxy_url, kernel_id, session_id)
        deadline = self._now() + max(0.05, float(timeout_s))

        request_msg = {
            "header": {
                "msg_id": msg_id,
                "username": "blockquant",
                "session": session_id,
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "channel": "shell",
        }

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        reply: dict[str, Any] = {}
        reply_seen = False
        idle_seen = False
        post_reply_deadline: float | None = None

        try:
            with self._ws_connect(
                uri,
                additional_headers=self._proxy_headers(proxy_token),
                open_timeout=min(30.0, max(1.0, float(timeout_s))),
                close_timeout=5.0,
                max_size=16 * 1024 * 1024,
            ) as ws:
                ws.send(json.dumps(request_msg))
                while not (reply_seen and idle_seen):
                    now = self._now()
                    if reply_seen:
                        assert post_reply_deadline is not None
                        remaining = post_reply_deadline - now
                        if remaining <= 0:
                            break
                        recv_timeout = remaining
                    else:
                        remaining = deadline - now
                        if remaining <= 0:
                            self.interrupt_kernel(proxy_url, proxy_token, kernel_id)
                            raise BackendTimeoutError(f"Colab kernel execution timed out after {timeout_s}s")
                        recv_timeout = remaining
                    try:
                        raw = ws.recv(timeout=recv_timeout)
                    except TimeoutError as exc:
                        if reply_seen:
                            break
                        self.interrupt_kernel(proxy_url, proxy_token, kernel_id)
                        raise BackendTimeoutError(f"Colab kernel execution timed out after {timeout_s}s") from exc

                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    try:
                        msg = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    parent = msg.get("parent_header") or {}
                    if parent.get("msg_id") != msg_id:
                        continue
                    msg_type = msg.get("msg_type") or (msg.get("header") or {}).get("msg_type")
                    content = msg.get("content") if isinstance(msg.get("content"), dict) else {}

                    if msg_type == "stream":
                        text = str(content.get("text") or "")
                        if content.get("name") == "stderr":
                            stderr_parts.append(text)
                        else:
                            stdout_parts.append(text)
                    elif msg_type == "error":
                        ename = str(content.get("ename") or "KernelError")
                        evalue = str(content.get("evalue") or "")
                        tb = content.get("traceback") or []
                        err_line = f"{ename}: {evalue}".strip(": ")
                        stderr_parts.append("\n".join(str(x) for x in tb) if tb else err_line)
                        reply = {"status": "error", "ename": ename, "evalue": evalue}
                    elif msg_type == "execute_reply":
                        reply = content
                        if not reply_seen:
                            reply_seen = True
                            post_reply_deadline = min(deadline, self._now() + self._post_reply_grace_s)
                    elif msg_type == "status" and content.get("execution_state") == "idle":
                        idle_seen = True
        except BackendTimeoutError:
            raise
        except TimeoutError as exc:
            raise BackendTimeoutError(f"Colab kernel WebSocket connect timed out after {timeout_s}s") from exc
        except (ConnectionClosed, WebSocketException, OSError) as exc:
            raise PreemptedRun(f"Colab kernel WebSocket closed during execution: {type(exc).__name__}") from exc

        return "".join(stdout_parts), "".join(stderr_parts), reply

    def execute_shell_bytes(
        self,
        proxy_url: str,
        proxy_token: str,
        kernel_id: str,
        cmd: str,
        *,
        timeout_s: float = 300.0,
        env: dict[str, str] | None = None,
    ) -> tuple[bytes, bytes, int]:
        clean_env: dict[str, str] = {}
        for k, v in (env or {}).items():
            if not _ENV_KEY_RE.match(str(k)):
                raise ValueError(f"Invalid environment variable name: {k!r}")
            clean_env[str(k)] = str(v)

        sub_timeout = max(0.05, float(timeout_s))
        code = (
            "import base64, json, os, subprocess\n"
            f"_env = os.environ.copy()\n"
            f"_env.update({json.dumps(clean_env)})\n"
            "try:\n"
            "    _p = subprocess.run(\n"
            f"        ['bash', '-lc', {json.dumps(cmd)}],\n"
            "        env=_env,\n"
            "        stdin=subprocess.DEVNULL,\n"
            "        stdout=subprocess.PIPE,\n"
            "        stderr=subprocess.PIPE,\n"
            f"        timeout={sub_timeout!r},\n"
            "    )\n"
            f"    print({json.dumps(_SHELL_SENTINEL)} + json.dumps({{\n"
            "        'code': _p.returncode,\n"
            "        'stdout_b64': base64.b64encode(_p.stdout).decode('ascii'),\n"
            "        'stderr_b64': base64.b64encode(_p.stderr).decode('ascii'),\n"
            "    }))\n"
            "except subprocess.TimeoutExpired:\n"
            f"    print({json.dumps(_SHELL_SENTINEL)} + json.dumps({{'timeout': True}}))\n"
        )

        ws_timeout = sub_timeout + 15.0 if sub_timeout >= 1.0 else sub_timeout + 1.0
        out, err, reply = self.execute_python(
            proxy_url,
            proxy_token,
            kernel_id,
            code,
            timeout_s=ws_timeout,
        )

        for line in reversed(out.splitlines()):
            if line.startswith(_SHELL_SENTINEL):
                payload = json.loads(line[len(_SHELL_SENTINEL) :])
                if payload.get("timeout"):
                    raise BackendTimeoutError(f"Remote command timed out after {timeout_s}s")
                stdout_b = base64.b64decode(payload.get("stdout_b64") or "")
                stderr_b = base64.b64decode(payload.get("stderr_b64") or "")
                return stdout_b, stderr_b, int(payload.get("code", 0))

        if reply.get("status") != "ok" or err:
            return out.encode("utf-8"), err.encode("utf-8"), 1
        return out.encode("utf-8"), err.encode("utf-8"), 0
