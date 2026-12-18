"""Runner configuration, path resolution, JSONL events, and completion helpers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_WORK_ROOT = "/quant"
DEFAULT_CONFIG_PATH = "/root/bq-config.json"
DEFAULT_RESULT_PATH = "/root/bq-result.json"
DEFAULT_PROVIDER = "runpod"

_EVENT_LOCK = threading.Lock()


def normalize_checkpoint_prefix(raw: str | None) -> str:
    """Strip outer slashes and whitespace, rejecting traversal or unsafe checkpoint prefixes."""
    if raw is None:
        return ""
    text = str(raw)
    if "\x00" in text or "\\" in text:
        return ""
    prev = None
    while text != prev:
        prev = text
        text = text.strip().strip("/")
    if not text:
        return ""
    parts = text.split("/")
    if any(not p.strip() or p.strip() in (".", "..") for p in parts):
        return ""
    return "/".join(parts)


@dataclass(frozen=True)
class RunnerPaths:
    work_root: Path
    config_path: Path
    result_path: Path
    events_path: Path | None = None
    provider: str = DEFAULT_PROVIDER
    checkpoint_repo: str = ""
    checkpoint_prefix: str = ""

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> RunnerPaths:
        src = os.environ if env is None else env
        work_root = Path(src.get("BQ_WORK_ROOT") or DEFAULT_WORK_ROOT)
        config_path = Path(src.get("BQ_CONFIG_PATH") or DEFAULT_CONFIG_PATH)
        result_path = Path(src.get("BQ_RESULT_PATH") or DEFAULT_RESULT_PATH)
        raw_events = (src.get("BQ_EVENTS_PATH") or "").strip()
        events_path = Path(raw_events) if raw_events else None
        provider = (src.get("BQ_PROVIDER") or DEFAULT_PROVIDER).strip().lower() or DEFAULT_PROVIDER
        checkpoint_repo = (
            src.get("BQ_CHECKPOINT_REPO") or src.get("BLOCKQUANT_CHECKPOINT_REPO") or ""
        ).strip()
        checkpoint_prefix = normalize_checkpoint_prefix(src.get("BQ_CHECKPOINT_PREFIX"))
        return cls(
            work_root=work_root,
            config_path=config_path,
            result_path=result_path,
            events_path=events_path,
            provider=provider,
            checkpoint_repo=checkpoint_repo,
            checkpoint_prefix=checkpoint_prefix,
        )

    @property
    def workspace(self) -> Path:
        return self.work_root / "blockquant"

    @property
    def model_dir(self) -> Path:
        return self.workspace / "model"

    @property
    def hf_cache(self) -> Path:
        return self.workspace / ".hf-cache"

    @property
    def sc_work(self) -> Path:
        return self.workspace / "selfcal"

    @property
    def donor_dir(self) -> Path:
        return self.workspace / "donor"


@dataclass
class RunnerConfig:
    model_id: str
    variants: list[str]
    hf_token: str = ""
    hf_org: str = ""
    head_bits: int | None = None
    vision_bits: int | None = None
    gpu_count: int = 1
    subfolder: str = ""
    sc: bool = False
    donor_repo: str = ""
    sc_lite: bool = False
    mtp_bits: float | None = None
    ngram_bits: int | None = None
    hq: int | None = None
    cal_rows: int | None = None
    cal_cols: int | None = None
    codebook: str = "mul1"
    kl_eval: bool = True
    kl_rows: int = 40
    backfill_kl: bool = False
    kl_only_repos: list[str] = field(default_factory=list)
    test_prompt: str = ""
    draft_model: str = ""
    drafter_repo: str | None = None
    job_id: str | None = None
    keep_pod: bool = False
    pod_id: str = ""
    runpod_api_key: str = ""
    self_terminate_grace_seconds: float = 300.0
    checkpoint_repo: str = ""
    checkpoint_prefix: str = ""
    checkpoint_interval_s: float = 120.0
    checkpoint_layer_interval: int = 4
    shard_streaming: bool = False
    compact_compile: bool = False
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> RunnerConfig:
        raw_hb = cfg.get("head_bits")
        head_bits = int(raw_hb) if raw_hb is not None else None
        raw_vb = cfg.get("vision_bits")
        vision_bits = int(raw_vb) if raw_vb is not None else None
        gpu_count = max(1, int(cfg.get("gpu_count", 1) or 1))
        subfolder = (cfg.get("subfolder") or "").strip().strip("/")
        sc = bool(cfg.get("sc", False))
        donor_repo = (cfg.get("donor_repo") or "").strip()
        sc_lite = sc and bool(cfg.get("sc_lite", False))
        mtp_bits = cfg.get("mtp_bits")
        ngram_bits = cfg.get("ngram_bits")
        hq = cfg.get("hq")
        if sc_lite and hq is None:
            hq = 2
        cal_rows = cfg.get("cal_rows")
        cal_cols = cfg.get("cal_cols")
        codebook = (cfg.get("codebook") or "mul1").strip().lower()
        if not codebook or codebook == "auto":
            codebook = "mul1"
        kl_eval = bool(cfg.get("kl_eval", True))
        kl_rows = int(cfg.get("kl_rows", 40))
        backfill_kl = bool(cfg.get("backfill_kl", False))
        kl_only_repos = [r for r in cfg.get("kl_only_repos") or [] if r]
        test_prompt = (cfg.get("test_prompt") or "").strip()
        draft_model = (cfg.get("draft_model") or "").strip()
        drafter_repo = cfg.get("drafter_repo") or None
        job_id = cfg.get("job_id") or None
        keep_pod = bool(cfg.get("keep_pod", False))
        pod_id = str(cfg.get("pod_id", "") or "")
        runpod_api_key = str(cfg.get("runpod_api_key", "") or "")
        try:
            grace = float(cfg.get("self_terminate_grace_seconds", 300))
        except (TypeError, ValueError):
            grace = 300.0
        if grace < 0:
            grace = 300.0
        raw_hf_token = cfg.get("hf_token")
        hf_token = os.environ.get("HF_TOKEN", "") if raw_hf_token is None else str(raw_hf_token)
        checkpoint_repo = (cfg.get("checkpoint_repo") or "").strip()
        checkpoint_prefix = normalize_checkpoint_prefix(cfg.get("checkpoint_prefix"))
        try:
            ckpt_interval_s = max(0.0, float(cfg.get("checkpoint_interval_s", 120.0)))
        except (TypeError, ValueError):
            ckpt_interval_s = 120.0
        try:
            ckpt_layer_interval = max(1, int(cfg.get("checkpoint_layer_interval", 4)))
        except (TypeError, ValueError):
            ckpt_layer_interval = 4
        shard_streaming = bool(cfg.get("shard_streaming", False))
        compact_compile = bool(cfg.get("compact_compile", False))
        return cls(
            model_id=cfg["model_id"],
            variants=[str(v) for v in cfg["variants"]],
            hf_token=hf_token,
            hf_org=cfg.get("hf_org", ""),
            head_bits=head_bits,
            vision_bits=vision_bits,
            gpu_count=gpu_count,
            subfolder=subfolder,
            sc=sc,
            donor_repo=donor_repo,
            sc_lite=sc_lite,
            mtp_bits=mtp_bits,
            ngram_bits=ngram_bits,
            hq=hq,
            cal_rows=cal_rows,
            cal_cols=cal_cols,
            codebook=codebook,
            kl_eval=kl_eval,
            kl_rows=kl_rows,
            backfill_kl=backfill_kl,
            kl_only_repos=kl_only_repos,
            test_prompt=test_prompt,
            draft_model=draft_model,
            drafter_repo=drafter_repo,
            job_id=job_id,
            keep_pod=keep_pod,
            pod_id=pod_id,
            runpod_api_key=runpod_api_key,
            self_terminate_grace_seconds=grace,
            checkpoint_repo=checkpoint_repo,
            checkpoint_prefix=checkpoint_prefix,
            checkpoint_interval_s=ckpt_interval_s,
            checkpoint_layer_interval=ckpt_layer_interval,
            shard_streaming=shard_streaming,
            compact_compile=compact_compile,
            raw=dict(cfg),
        )

    @classmethod
    def load_and_unlink(cls, path: Path | str, *, unlink: bool = True) -> RunnerConfig:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        # Shred the config file once loaded in memory because it carries secrets.
        if unlink:
            try:
                os.unlink(p)
            except OSError:
                pass
        return cls.from_dict(data)

    @property
    def sc_cal_rows(self) -> int:
        return int(self.cal_rows or 250)

    @property
    def sc_cal_cols(self) -> int:
        return int(self.cal_cols or 2048)

    @property
    def pinned(self) -> dict[str, Any]:
        return {
            k: v
            for k, v in (("mtp_bits", self.mtp_bits), ("ngram_bits", self.ngram_bits), ("hq", self.hq))
            if v
        }

    @property
    def initial_name_parts(self) -> dict[str, Any]:
        if self.sc:
            base: dict[str, Any] = {
                ("sc_lite" if self.sc_lite else "sc"): True,
                "head_bits": self.head_bits,
                "vision_bits": self.vision_bits,
            }
        else:
            base = {"vision_bits": self.vision_bits} if self.vision_bits else {}
        return base | self.pinned


def load_job_config(
    path: Path | str | None = None,
    *,
    unlink: bool = True,
) -> RunnerConfig:
    """Load a runner job config from disk and unlink it immediately by default."""
    target = Path(path) if path is not None else RunnerPaths.from_env().config_path
    return RunnerConfig.load_and_unlink(target, unlink=unlink)


def _dir_size_gb(path: Path) -> float | None:
    try:
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return total / 1e9 if total else None
    except OSError:
        return None


def emit_event(
    kind: str,
    stage: str,
    *,
    variant: str | None = None,
    pct: int | float | None = None,
    layer: int | None = None,
    layers: int | None = None,
    eta_s: float | None = None,
    msg: str | None = None,
    extra: dict[str, Any] | None = None,
    events_path: Path | str | None = None,
) -> dict[str, Any]:
    """Append one structured JSONL progress event when an events path is configured."""
    event: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kind": kind,
        "stage": stage,
        "variant": variant,
        "pct": pct,
        "layer": layer,
        "layers": layers,
        "eta_s": eta_s,
        "msg": msg,
    }
    if extra:
        event.update(extra)
    target = events_path
    if target is None:
        raw = (os.environ.get("BQ_EVENTS_PATH") or "").strip()
        target = Path(raw) if raw else None
    else:
        target = Path(target)
    if target is None:
        return event
    line = json.dumps(event, separators=(",", ":"), ensure_ascii=False) + "\n"
    try:
        with _EVENT_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
    except OSError:
        pass
    return event


def emit_result(payload: dict[str, Any], result_path: Path | str | None = None) -> None:
    """Write the final result JSON for the orchestrator or local caller."""
    target = Path(
        result_path
        if result_path is not None
        else (os.environ.get("BQ_RESULT_PATH") or DEFAULT_RESULT_PATH)
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    except Exception as e:
        print(f"[fatal] could not write result: {e}", flush=True)


def _arm_self_terminate_backstop(pod_id: str, api_key: str, grace_seconds: float) -> None:
    """Spawn a detached process that terminates a RunPod pod after a grace window."""
    # Pass pod id + key via env, not argv, so ps and /proc/cmdline never expose them.
    code = (
        "import os, time, urllib.request as u;"
        f"time.sleep({float(grace_seconds)});"
        "u.urlopen(u.Request('https://rest.runpod.io/v1/pods/' + os.environ['BQ_POD'], "
        "method='DELETE', headers={'Authorization': 'Bearer ' + os.environ['BQ_KEY']}), timeout=20)"
    )
    subprocess.Popen(
        [sys.executable, "-c", code],
        env={**os.environ, "BQ_POD": pod_id, "BQ_KEY": api_key},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _finish(
    cfg: RunnerConfig | dict[str, Any],
    outputs: list[dict[str, Any]],
    drafter_repo: str | None,
    t0: float,
    *,
    paths: RunnerPaths | None = None,
) -> int:
    """Report the final result and arm the RunPod self-terminate backstop when applicable."""
    if isinstance(cfg, RunnerConfig):
        keep_pod = cfg.keep_pod
        pid = cfg.pod_id
        key = cfg.runpod_api_key
        grace = cfg.self_terminate_grace_seconds
    else:
        keep_pod = bool(cfg.get("keep_pod"))
        pid = str(cfg.get("pod_id", "") or "")
        key = str(cfg.get("runpod_api_key", "") or "")
        try:
            grace = float(cfg.get("self_terminate_grace_seconds", 300))
        except (TypeError, ValueError):
            grace = 300.0
        if grace < 0:
            grace = 300.0

    result_path = paths.result_path if paths is not None else None
    events_path = paths.events_path if paths is not None else None
    total_time = time.time() - t0
    emit_result(
        {
            "status": "complete",
            "outputs": outputs,
            "drafter_repo": drafter_repo,
            "total_time": total_time,
        },
        result_path=result_path,
    )
    emit_event(
        "complete",
        "done",
        pct=100,
        msg=f"{len(outputs)} variant(s) complete",
        extra={"total_time": round(total_time, 1)},
        events_path=events_path,
    )
    print("[done]", flush=True)

    provider = (
        paths.provider
        if paths is not None
        else (os.environ.get("BQ_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    )
    if provider != "runpod":
        print(f"[self-terminate] skipped (provider={provider})", flush=True)
        return 0

    if not keep_pod:
        if pid and key:
            _arm_self_terminate_backstop(pid, key, grace)
            print(f"[self-terminate] backstop armed ({grace:g}s)", flush=True)
        else:
            print("[self-terminate] skipped (missing pod_id or api_key)", flush=True)
    else:
        print("[self-terminate] skipped (--keep-pod)", flush=True)
    return 0
