"""Self-calibration stage runner, cache restore/save, and cgroup RAM budgeting."""
from __future__ import annotations

import json
import os
import re
import select
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Callable

from blockquant.runner.config import emit_event

_SC_CACHE_FILES = ("trace.json", "cal.safetensors", "rfn.json", "measure.json")


def _rfn_count(rfn_path: Path) -> int:
    """How many tensors sc_rfn_probe found, or 0 if unreadable."""
    try:
        d = json.loads(rfn_path.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            # Key presence, not truthiness: an empty results list is 0.
            for k in ("results", "tensors"):
                if k in d:
                    return len(d[k])
        return len(d)
    except Exception:
        return 0


def _measured_all(measure_path: Path, rfn_path: Path) -> bool:
    """True once sc_measure has a result covering every tensor found by sc_rfn_probe."""
    exp = _rfn_count(rfn_path)
    if not exp:
        return False
    try:
        data = json.loads(measure_path.read_text(encoding="utf-8"))
        res = data.get("results") if isinstance(data, dict) else None
        if not isinstance(res, list):
            return False
    except Exception:
        return False
    covered = 0
    for r in res:
        if not isinstance(r, dict):
            continue
        if "members" in r:
            members = r["members"]
            if isinstance(members, list):
                covered += len(members)
        else:
            covered += 1
    return covered >= exp


def _heartbeat(
    proc,
    name: str,
    every: float = 30.0,
    *,
    events_path: Path | None = None,
    on_heartbeat: Callable[[str], None] | None = None,
) -> list[str]:
    """Stream stage progress heartbeats from a subprocess pipe and return its tail lines."""
    keep: deque[str] = deque(maxlen=12)
    buf = ""
    start = last = time.monotonic()
    fd = proc.stdout.fileno()
    while True:
        ready, _, _ = select.select([fd], [], [], max(0.0, every - (time.monotonic() - last)))
        if ready:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk.decode("utf-8", "replace")
            parts = re.split(r"[\r\n]", buf)
            buf = parts.pop()
            for frag in parts:
                f = frag.strip()
                if not f:
                    continue
                keep.append(f)
                if f.startswith(("--", "!!")):
                    t = time.monotonic()
                    msg = f"{int(t - start)}s {f[:150]}"
                    print(f"[sc] {name}: {msg}", flush=True)
                    emit_event("heartbeat", f"sc:{name}", msg=msg, events_path=events_path)
                    if on_heartbeat is not None:
                        try:
                            on_heartbeat(name)
                        except Exception:
                            pass
                    last = t
        now = time.monotonic()
        if now - last >= every:
            cur = buf.strip() or (keep[-1] if keep else "working")
            msg = f"{int(now - start)}s {cur[:150]}"
            print(f"[sc] {name}: {msg}", flush=True)
            emit_event("heartbeat", f"sc:{name}", msg=msg, events_path=events_path)
            if on_heartbeat is not None:
                try:
                    on_heartbeat(name)
                except Exception:
                    pass
            last = now
    if buf.strip():
        keep.append(buf.strip())
    return list(keep)


def _sc_cache_repo(owner: str, model_name: str) -> str:
    return f"{owner}/{model_name}-exl3-selfcal"


def _sc_cache_key(
    model_id: str,
    model_rev: str,
    donor_repo: str,
    cal_rows: int,
    cal_cols: int,
) -> dict:
    try:
        import exllamav3

        exl = getattr(exllamav3, "__version__", "?")
    except Exception:
        exl = "?"
    return {
        "model_id": model_id,
        "model_rev": model_rev or "",
        "donor_repo": donor_repo or "",
        "cal_rows": int(cal_rows),
        "cal_cols": int(cal_cols),
        "exllamav3": exl,
        "noise": "shaped+rfn_ref",
        "schema": 2,
    }


def _sc_cache_restore(
    api,
    repo_id: str,
    key: dict,
    work_root: Path,
    trace_only: bool = False,
) -> bool:
    """Pull a matching self-calibration cache into work_root."""
    from huggingface_hub import hf_hub_download

    try:
        man = hf_hub_download(
            repo_id=repo_id,
            filename="manifest.json",
            repo_type="dataset",
            token=api.token,
        )
        have = json.loads(Path(man).read_text(encoding="utf-8"))
    except Exception:
        return False
    if have != key:
        diff = [k for k in key if have.get(k) != key.get(k)]
        print(
            f"[sc] cache at {repo_id} does not match ({', '.join(diff)}); rebuilding",
            flush=True,
        )
        return False
    want = ("trace.json", "cal.safetensors") if trace_only else _SC_CACHE_FILES
    work_root.mkdir(parents=True, exist_ok=True)
    got = 0
    for name in want:
        try:
            src = hf_hub_download(
                repo_id=repo_id,
                filename=name,
                repo_type="dataset",
                token=api.token,
            )
            shutil.copyfile(src, work_root / name)
            got += 1
        except Exception as e:
            print(f"[sc] cache miss for {name}: {type(e).__name__}", flush=True)
    if got:
        print(f"[sc] restored {got}/{len(want)} artifacts from {repo_id}", flush=True)
    return got == len(want)


def _sc_cache_save(api, repo_id: str, key: dict, work_root: Path) -> None:
    """Best-effort upload of self-calibration artifacts to the HF dataset cache."""
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
        for name in _SC_CACHE_FILES:
            f = work_root / name
            if f.exists() and f.stat().st_size > 0:
                api.upload_file(
                    path_or_fileobj=str(f),
                    path_in_repo=name,
                    repo_id=repo_id,
                    repo_type="dataset",
                )
        # Upload manifest last so it only exists once all referenced artifacts land.
        api.upload_file(
            path_or_fileobj=json.dumps(key, indent=2).encode("utf-8"),
            path_in_repo="manifest.json",
            repo_id=repo_id,
            repo_type="dataset",
        )
        print(f"[sc] cached calibration -> {repo_id}", flush=True)
    except Exception as e:
        print(f"[sc] WARN could not cache ({type(e).__name__}: {e})", flush=True)


def _container_ram_budget_gb(frac: float = 0.4, root: str = "/sys/fs/cgroup") -> float | None:
    """Compute system RAM budget for sc_measure from the container cgroup limit."""
    def num(path):
        try:
            v = Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return None if v in ("", "max") else int(v)

    def stat(path, key):
        try:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                k, _, v = line.partition(" ")
                if k == key:
                    return int(v)
        except (OSError, ValueError):
            pass
        return 0

    r = Path(root)
    if (r / "memory.max").exists():
        limit = num(r / "memory.max")
        used = num(r / "memory.current") or 0
        reclaim = stat(r / "memory.stat", "inactive_file")
    else:
        limit = num(r / "memory" / "memory.limit_in_bytes")
        used = num(r / "memory" / "memory.usage_in_bytes") or 0
        reclaim = stat(r / "memory" / "memory.stat", "total_inactive_file")
    if not limit or limit >= 1 << 60:
        return None
    avail = limit - max(0, used - reclaim)
    if avail <= 0:
        return None
    return max(4.0, round(avail * frac / 1024**3, 1))


def _has_mtp(model_dir: Path) -> bool:
    """True if the model directory contains usable multi-token-prediction weights."""
    try:
        idx = Path(model_dir) / "model.safetensors.index.json"
        if idx.is_file():
            w = json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}
            return any(k.startswith("mtp.") or ".mtp." in k for k in w)
        from safetensors import safe_open

        for f in sorted(Path(model_dir).glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as h:
                if any(k.startswith("mtp.") or ".mtp." in k for k in h.keys()):
                    return True
        return False
    except Exception:
        return False


def _selfcal_dir() -> Path | None:
    """Locate the vendored selfcal directory across repo, staged bundle, and image layouts."""
    candidates: list[Path] = []
    env_dir = (os.environ.get("BQ_SELFCAL_DIR") or "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            Path(__file__).parent / "selfcal",
            Path(__file__).parent.parent / "selfcal",
            Path("/opt/blockquant/selfcal"),
        ]
    )
    for cand in candidates:
        if (cand / "sc_measure.py").is_file():
            return cand
    return None


def _run_sc_stages(
    model_dir: Path,
    donor_dir: Path | None,
    work_root: Path,
    bpw: float,
    head_bits: int | None,
    cal_rows: int,
    cal_cols: int,
    timings: dict | None = None,
    on_built: Callable[[str], None] | None = None,
    on_checkpoint: Callable[[str], None] | None = None,
    trace_only: bool = False,
    *,
    events_path: Path | None = None,
    shard_manifest: Path | None = None,
) -> tuple[Path | None, Path]:
    """Run vendored self-calibration stages and return (recipe_path, cal_path)."""
    sc = _selfcal_dir()
    if sc is None:
        raise RuntimeError("vendored selfcal scripts not found on this pod")
    work_root.mkdir(parents=True, exist_ok=True)
    trace = work_root / "trace.json"
    cal = work_root / "cal.safetensors"
    rfn = work_root / "rfn.json"
    measure = work_root / "measure.json"
    recipe = work_root / f"recipe-{bpw}.yaml"

    stream_env: dict[str, str] | None = None
    if shard_manifest is not None and Path(shard_manifest).is_file():
        from blockquant.runner.shard_stream import write_subprocess_sitecustomize

        site_dir = work_root.parent / ".bq-site"
        write_subprocess_sitecustomize(site_dir)
        src_root = str(Path(__file__).resolve().parents[2])
        stream_env = dict(os.environ)
        stream_env["BQ_SHARD_MANIFEST"] = str(shard_manifest)
        existing_pp = stream_env.get("PYTHONPATH", "")
        parts = [str(site_dir), src_root]
        if existing_pp:
            parts.append(existing_pp)
        stream_env["PYTHONPATH"] = os.pathsep.join(parts)

    def stage(name: str, args: list[str], produces: Path, done=None) -> None:
        ok = done or (lambda p: p.stat().st_size > 0)
        if produces.exists() and ok(produces):
            print(f"[sc] {name} already done -> {produces.name}", flush=True)
            if timings is not None:
                timings[name] = 0.0
            emit_event("stage_done", f"sc:{name}", msg="reused", events_path=events_path)
            return
        _t0 = time.monotonic()
        print(f"[sc] {name} ...", flush=True)
        emit_event("stage_start", f"sc:{name}", msg=f"starting {name}", events_path=events_path)
        popen_env = stream_env if (stream_env is not None and name in ("sc_rfn_probe", "sc_measure")) else None
        proc = subprocess.Popen(
            [sys.executable, "-u", str(sc / f"{name}.py"), *args],
            cwd=str(sc),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=popen_env,
        )
        tail = _heartbeat(proc, name, events_path=events_path, on_heartbeat=on_checkpoint)
        rc = proc.wait()
        if not (produces.exists() and ok(produces)):
            raise RuntimeError(
                f"sc stage {name} left no usable {produces.name} "
                f"(exit {rc}): " + " | ".join(tail)
            )
        _el = time.monotonic() - _t0
        if timings is not None:
            timings[name] = round(_el, 1)
        print(f"[sc] {name} done -> {produces.name} ({_el / 60:.1f}m)", flush=True)
        emit_event(
            "stage_done",
            f"sc:{name}",
            msg=f"{produces.name} ({_el / 60:.1f}m)",
            events_path=events_path,
        )
        if on_built is not None and name in ("sc_trace", "sc_rfn_probe", "sc_measure"):
            on_built(name)

    trace_argv = [
        "-m",
        str(donor_dir),
        "-o",
        str(trace),
        "-co",
        str(cal),
        "-cr",
        str(cal_rows),
        "-cc",
        str(cal_cols),
    ]
    if donor_dir is not None and _has_mtp(donor_dir):
        try:
            stage("sc_trace", trace_argv + ["-mtp"], cal)
        except RuntimeError as e:
            print(f"[sc] MTP drafting failed ({e}); retrying without it", flush=True)
            stage("sc_trace", trace_argv, cal)
    else:
        stage("sc_trace", trace_argv, cal)
    if trace_only:
        if donor_dir is not None and Path(donor_dir).exists():
            shutil.rmtree(donor_dir, ignore_errors=True)
        return None, cal
    stage("sc_rfn_probe", ["-mq", str(donor_dir), "-mr", str(model_dir), "-o", str(rfn)], rfn)
    if donor_dir is not None and Path(donor_dir).exists():
        shutil.rmtree(donor_dir, ignore_errors=True)

    measure_argv = [
        "-m",
        str(model_dir),
        "-o",
        str(measure),
        "--load-mode",
        "auto",
        "-tr",
        str(cal),
        "--shaped",
        "-rr",
        str(rfn),
    ]
    sys_gb = _container_ram_budget_gb()
    if sys_gb:
        measure_argv += ["--max-sys", str(sys_gb)]
        print(
            f"[sc] sc_measure system RAM budget {sys_gb} GB (from the cgroup limit)",
            flush=True,
        )
    stage(
        "sc_measure",
        measure_argv,
        measure,
        done=lambda p: _measured_all(p, rfn),
    )
    opt_argv = ["-m", str(measure), "-b", str(bpw), "-rr", str(rfn), "-o", str(recipe)]
    if head_bits is not None:
        opt_argv += ["-hb", str(int(head_bits))]
    stage("sc_optimize", opt_argv, recipe)
    return recipe, cal
