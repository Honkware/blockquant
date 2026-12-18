"""Shared Colab ComputeBackend runtime base (accelerator resolution, HW gates, bootstrap, shell exec)."""
from __future__ import annotations

import json
import posixpath
import re
import shlex
import threading
import time
from abc import abstractmethod
from collections.abc import Callable
from typing import Any

from blockquant import runtime_pins
from blockquant.planner.colab import (
    COLAB_A100_MAX_MOE_PARAMS_B as A100_MAX_MOE_PARAMS_B,
    COLAB_A100_MAX_PARAMS_B as A100_MAX_PARAMS_B,
    COLAB_L4_MAX_PARAMS_B as L4_MAX_PARAMS_B,
    exceeds_a100_model_cap as _exceeds_a100_model_cap,
    exceeds_l4_model_cap as _exceeds_l4_model_cap,
)
from blockquant.providers.base import (
    BackendCapabilities,
    BackendError,
    BootstrapError,
    CapacityError,
    ComputeBackend,
    ComputeSpec,
    ExecResult,
    InstanceHandle,
    LogChunk,
)

SUPPORTED_ACCELERATORS = ("L4", "A100", "H100")
ACCELERATOR_VRAM_GB = {
    "L4": 24,
    "A100": 40,
    "H100": 80,
}
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_T4_RE = re.compile(r"(?:^|[^A-Z0-9])T4(?:$|[^A-Z0-9])", re.IGNORECASE)
_L4_RE = re.compile(r"(?:^|[^A-Z0-9])L4(?:$|[^A-Z0-9])", re.IGNORECASE)
_VRAM_TOLERANCE_GIB = 1.6
_RAM_TOLERANCE_GIB = 0.5


def _trim_incomplete_utf8(raw: bytes) -> bytes:
    """Hold back an incomplete trailing UTF-8 sequence so byte-offset tailing never splits a character."""
    if not raw:
        return raw
    n = len(raw)
    tail_start = max(0, n - 4)
    idx = n - 1
    while idx >= tail_start and (raw[idx] & 0xC0) == 0x80:
        idx -= 1
    if idx < tail_start:
        return raw
    lead = raw[idx]
    if lead < 0x80:
        expected = 1
    elif (lead & 0xE0) == 0xC0:
        expected = 2
    elif (lead & 0xF0) == 0xE0:
        expected = 3
    elif (lead & 0xF8) == 0xF0:
        expected = 4
    else:
        return raw
    if n - idx < expected:
        return raw[:idx]
    return raw


def _nominal_vram_gb(gpu_name: str, vram_mib: int) -> int:
    vram_gib = vram_mib / 1024.0
    upper = gpu_name.upper()
    if _L4_RE.search(upper) and 22.0 <= vram_gib <= 24.5:
        return 24
    if ("H100" in upper or "A100" in upper) and 79.0 <= vram_gib <= 81.5:
        return 80
    if "A100" in upper and 39.0 <= vram_gib <= 41.5:
        return 40
    return max(0, int(round(vram_gib)))


def _known_assigned_vram_gb(assigned_upper: str) -> int:
    if _L4_RE.search(assigned_upper):
        return 24
    if "H100" in assigned_upper:
        return 80
    if "A100" in assigned_upper:
        return 80 if "80" in assigned_upper else 40
    return ACCELERATOR_VRAM_GB.get(assigned_upper, 0)


class ColabRuntimeBase(ComputeBackend):
    """Shared hardware-gating, uv bootstrap, and shell execution contract for Colab transports."""

    name = "colab"
    WORK_ROOT = "/content/bq"
    VENV_DIR = "/content/.bq-venv"
    VENV_PYTHON = "/content/.bq-venv/bin/python"

    def __init__(
        self,
        *,
        _sleep: Callable[[float], None] = time.sleep,
        _now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sleep = _sleep
        self._now = _now
        self._exec_locks_guard = threading.Lock()
        self._exec_locks: dict[str, threading.RLock] = {}
        self._term_lock = threading.Lock()
        self._terminated_ids: set[str] = set()
        self._dead_ids: set[str] = set()
        self._alive_failures: dict[str, int] = {}

    def _lock_for(self, instance_id: str) -> threading.RLock:
        with self._exec_locks_guard:
            lock = self._exec_locks.get(instance_id)
            if lock is None:
                lock = threading.RLock()
                self._exec_locks[instance_id] = lock
            return lock

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name=self.name,
            max_gpu_count=1,
            supports_ssh=False,
            supports_spot_resume=True,
            supports_disk_sizing=False,
            gpu_tiers=SUPPORTED_ACCELERATORS,
            billing_unit="cu",
        )

    def work_root(self, handle: InstanceHandle) -> str:
        return self.WORK_ROOT

    def _resolve_accelerator(self, spec: ComputeSpec) -> str:
        if int(spec.gpu_count) < 1:
            raise ValueError(f"gpu_count must be >= 1, got {spec.gpu_count}")
        if int(spec.gpu_count) > 1:
            raise CapacityError(
                f"Colab supports single-GPU runtimes only (requested gpu_count={spec.gpu_count})"
            )

        params_b = spec.metadata.get("params_b")
        size_gb = spec.metadata.get("size_gb")
        is_moe = bool(spec.metadata.get("is_moe", False))
        over_l4_cap = _exceeds_l4_model_cap(params_b, size_gb)
        over_a100_cap = _exceeds_a100_model_cap(params_b, size_gb, is_moe=is_moe)
        min_vram = int(spec.min_vram_gb or 0)

        if spec.gpu_type:
            raw = spec.gpu_type.strip().upper()
            if _T4_RE.search(raw):
                raise CapacityError("Colab T4 GPUs are unsupported and rejected")
            if "H100" in raw:
                accel = "H100"
            elif "A100" in raw:
                accel = "A100"
            elif _L4_RE.search(raw):
                accel = "L4"
            else:
                raise CapacityError(f"Unsupported Colab GPU tier: {spec.gpu_type!r}")

            if accel == "L4" and (over_l4_cap or min_vram > 24):
                raise CapacityError("Colab L4 is only allowed for models <= 14B and <= 24GB VRAM")
            if accel == "A100" and (over_a100_cap or min_vram > 40):
                raise CapacityError(
                    "Colab A100 is only allowed for models <= 40B dense / <= 20B MoE and <= 40GB VRAM"
                )
            if min_vram > 80:
                raise CapacityError(
                    f"Requested min_vram_gb={min_vram} exceeds single Colab GPU cap (80GB)"
                )
            return accel

        if min_vram > 80:
            raise CapacityError(
                f"Requested min_vram_gb={min_vram} exceeds single Colab GPU cap (80GB)"
            )
        if min_vram > 40 or over_a100_cap:
            return "H100"
        if min_vram <= 24 and not over_l4_cap:
            preferred = str(spec.metadata.get("colab_tier") or spec.metadata.get("preferred_gpu") or "").upper()
            if preferred in SUPPORTED_ACCELERATORS:
                return preferred
            return "L4"
        return "A100"

    def _probe_hardware_gates(self, handle: InstanceHandle) -> None:
        meta = handle.metadata or {}
        min_vram_gb = int(meta.get("min_vram_gb") or 0)
        min_disk_gb = int(meta.get("min_disk_gb") or 0)
        min_ram_gb = int(meta.get("min_ram_gb") or 0)
        params_b = meta.get("params_b")
        size_gb = meta.get("size_gb")
        is_moe = bool(meta.get("is_moe", False))

        gpu_res = self.exec(
            handle,
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits",
            timeout_s=60,
        )
        if gpu_res.code != 0 or not gpu_res.stdout.strip():
            raise CapacityError("nvidia-smi hardware probe failed on Colab runtime")
        first_line = gpu_res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 2:
            raise CapacityError(f"Unparseable nvidia-smi output on Colab runtime: {first_line!r}")

        gpu_name = parts[0]
        try:
            vram_mib = int(float(parts[1]))
        except ValueError as exc:
            raise CapacityError(f"Unparseable GPU VRAM from nvidia-smi: {first_line!r}") from exc

        if _T4_RE.search(gpu_name):
            raise CapacityError(f"Colab downgraded runtime to unsupported GPU: {gpu_name}")
        if _L4_RE.search(gpu_name) and _exceeds_l4_model_cap(params_b, size_gb):
            raise CapacityError(f"Colab assigned {gpu_name} for model exceeding 14B L4 limit")
        if "A100" in gpu_name.upper() and _exceeds_a100_model_cap(params_b, size_gb, is_moe=is_moe):
            raise CapacityError(
                f"Colab assigned {gpu_name} for model exceeding A100 param limit "
                f"(>{int(A100_MAX_MOE_PARAMS_B)}B MoE / >{int(A100_MAX_PARAMS_B)}B dense)"
            )

        # Real drivers reserve ~0.5-1.5 GiB (L4 reports 23034 MiB, H100 reports 81559 MiB).
        vram_gib = vram_mib / 1024.0
        if min_vram_gb > 0 and (vram_gib + _VRAM_TOLERANCE_GIB) < float(min_vram_gb):
            raise CapacityError(
                f"Colab GPU {gpu_name} VRAM {vram_gib:.1f}GB ({vram_mib} MiB) < required {min_vram_gb}GB"
            )

        disk_res = self.exec(
            handle,
            "df -BG --output=avail /content 2>/dev/null | tail -n 1 || df -BG /content | awk 'NR==2 {print $4}'",
            timeout_s=30,
        )
        disk_lines = [ln.strip() for ln in (disk_res.stdout or "").splitlines() if ln.strip()]
        disk_target = ""
        if disk_lines:
            last_cols = disk_lines[-1].split()
            disk_target = last_cols[3] if len(last_cols) >= 4 else disk_lines[-1]
        disk_match = re.search(r"(\d+)", disk_target)
        if disk_res.code != 0 or not disk_match:
            raise CapacityError("Disk free-space probe failed on Colab runtime")
        free_disk_gb = int(disk_match.group(1))
        if min_disk_gb > 0 and free_disk_gb < min_disk_gb:
            raise CapacityError(f"Colab free disk {free_disk_gb}GB < required {min_disk_gb}GB")

        ram_res = self.exec(handle, "awk '/^MemTotal:/ {print $2}' /proc/meminfo", timeout_s=30)
        ram_match = re.search(r"(\d+)", ram_res.stdout or "")
        if ram_res.code != 0 or not ram_match:
            raise CapacityError("System RAM probe failed on Colab runtime")
        ram_gb = int(ram_match.group(1)) / (1024.0 * 1024.0)
        if min_ram_gb > 0 and (ram_gb + _RAM_TOLERANCE_GIB) < float(min_ram_gb):
            raise CapacityError(f"Colab system RAM {ram_gb:.1f}GB < required {min_ram_gb}GB")

        handle.gpu_type = gpu_name
        handle.vram_gb = _nominal_vram_gb(gpu_name, vram_mib)
        handle.metadata["hw_probe"] = {
            "gpu_name": gpu_name,
            "vram_mib": vram_mib,
            "disk_free_gb": free_disk_gb,
            "ram_total_gb": round(ram_gb, 2),
        }

    def bootstrap(self, handle: InstanceHandle) -> bool:
        torch_major_minor = ".".join(runtime_pins.TORCH_VERSION.split(".")[:2]) + "."
        min_exl = list(runtime_pins.MIN_EXLLAMAV3)
        cal_files = list(runtime_pins.STANDARD_CAL_DATA_FILES)
        ref = runtime_pins.EXLLAMAV3_REF
        dev_tag = f".g{ref[:8]}" if f".g{ref[:8]}" in runtime_pins.EXLLAMAV3_WHEEL_FILENAME else ""

        probe_script = (
            "import importlib.metadata as m, importlib.util as u, json, os, sys\n"
            "res = {'ok': False, 'abi_match': False, 'python': sys.executable}\n"
            "try:\n"
            "    if sys.version_info[:2] != (3, 12):\n"
            "        raise RuntimeError('python_abi')\n"
            "    import torch\n"
            "    res['torch'] = str(torch.__version__)\n"
            f"    if not torch.__version__.startswith({torch_major_minor!r}):\n"
            "        raise RuntimeError('torch_version')\n"
            "    cuda_v = str(getattr(torch.version, 'cuda', None) or '')\n"
            "    res['cuda'] = cuda_v\n"
            f"    if not (cuda_v.startswith({runtime_pins.TORCH_CUDA_VERSION!r}) or {runtime_pins.TORCH_CUDA_TAG!r} in torch.__version__):\n"
            "        raise RuntimeError('cuda_abi')\n"
            "    res['abi_match'] = True\n"
            "    for mod in ('exllamav3', 'exllamav3_ext', 'fla', 'hf_transfer', 'datasets'):\n"
            "        if u.find_spec(mod) is None:\n"
            "            raise RuntimeError('missing_' + mod)\n"
            "    exl_ver_str = m.version('exllamav3')\n"
            "    exl_ver = tuple(int(x) for x in exl_ver_str.split('+')[0].split('.')[:3])\n"
            f"    if exl_ver < tuple({min_exl!r}):\n"
            "        raise RuntimeError('exl_version')\n"
            f"    if {dev_tag!r} and {dev_tag!r} not in exl_ver_str:\n"
            "        raise RuntimeError('exl_ref')\n"
            "    spec = u.find_spec('exllamav3')\n"
            "    cal_dir = os.path.join(os.path.dirname(spec.origin), 'conversion', 'standard_cal_data')\n"
            f"    for fname in {cal_files!r}:\n"
            "        p = os.path.join(cal_dir, fname)\n"
            "        if not (os.path.isfile(p) and os.path.getsize(p) > 0):\n"
            "            raise RuntimeError('missing_cal_' + fname)\n"
            "    res['ok'] = True\n"
            "except Exception as exc:\n"
            "    res['reason'] = str(exc)\n"
            "print(json.dumps(res))\n"
        )

        probe_data: dict[str, Any] = {}
        probe_res = self.exec(handle, f"python3 -c {shlex.quote(probe_script)}", timeout_s=60)
        if probe_res.code == 0 and probe_res.stdout.strip():
            try:
                parsed_probe = json.loads(probe_res.stdout.strip().splitlines()[-1])
                if isinstance(parsed_probe, dict):
                    probe_data = parsed_probe
            except ValueError:
                probe_data = {}
            if probe_data.get("ok"):
                self.exec(
                    handle,
                    f"mkdir -p /opt/blockquant 2>/dev/null && printf '%s\\n' {shlex.quote(ref)} > /opt/blockquant/exllamav3_ref || true",
                    timeout_s=15,
                )
                raw_py = str(probe_data.get("python") or "").strip()
                host_py = "python3" if (not raw_py or re.match(r"^\d+\.\d+", raw_py)) else raw_py
                handle.metadata["remote_python"] = host_py
                handle.metadata["bootstrap_mode"] = "host"
                return True

        abi_match = bool(probe_data.get("abi_match"))
        if not abi_match and probe_data:
            py_val = str(probe_data.get("python") or "").strip()
            torch_val = str(probe_data.get("torch") or "").strip()
            cuda_val = str(probe_data.get("cuda") or "").strip()
            py_ok = py_val == runtime_pins.PYTHON_VERSION or py_val.startswith(f"{runtime_pins.PYTHON_VERSION}.")
            torch_ok = torch_val.startswith(torch_major_minor)
            cuda_short = runtime_pins.TORCH_CUDA_VERSION.replace(".", "")
            cuda_ok = (
                cuda_val.startswith(runtime_pins.TORCH_CUDA_VERSION)
                or cuda_val == cuda_short
                or runtime_pins.TORCH_CUDA_TAG in torch_val
            )
            abi_match = py_ok and torch_ok and cuda_ok

        uv_prefix = 'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; '
        if abi_match:
            raw_py = str(probe_data.get("python") or "").strip()
            target_python = "python3" if (not raw_py or re.match(r"^\d+\.\d+", raw_py)) else raw_py
            bootstrap_mode = "host"
            pip_install_prefix = f"{shlex.quote(target_python)} -m pip install"
        else:
            uv_res = self.exec(
                handle,
                uv_prefix + "command -v uv >/dev/null 2>&1 || (curl -LsSf https://astral.sh/uv/install.sh | sh) && command -v uv >/dev/null 2>&1",
                timeout_s=180,
            )
            if uv_res.code != 0:
                raise BootstrapError(f"Colab bootstrap failed installing uv: {uv_res.stderr[:300]}")

            venv_res = self.exec(
                handle,
                uv_prefix + f"uv venv --python {shlex.quote(runtime_pins.PYTHON_VERSION)} {shlex.quote(self.VENV_DIR)}",
                timeout_s=180,
            )
            if venv_res.code != 0:
                raise BootstrapError(f"Colab bootstrap failed creating Python 3.12 venv: {venv_res.stderr[:300]}")

            torch_res = self.exec(
                handle,
                uv_prefix
                + f"uv pip install --python {shlex.quote(self.VENV_PYTHON)} "
                + shlex.quote(f"torch=={runtime_pins.TORCH_VERSION}")
                + f" --index-url {shlex.quote(runtime_pins.TORCH_INDEX_URL)}",
                timeout_s=600,
            )
            if torch_res.code != 0:
                raise BootstrapError(f"Colab bootstrap failed installing torch: {torch_res.stderr[:300]}")

            target_python = self.VENV_PYTHON
            bootstrap_mode = "uv-venv"
            pip_install_prefix = uv_prefix + f"uv pip install --python {shlex.quote(target_python)}"

        wheel_path = f"/tmp/{runtime_pins.EXLLAMAV3_WHEEL_FILENAME}"
        dl_and_hash_cmd = (
            f"curl -fsSL -o {shlex.quote(wheel_path)} {shlex.quote(runtime_pins.EXLLAMAV3_WHEEL)} "
            f"&& sha256sum {shlex.quote(wheel_path)} | awk '{{print $1}}'"
        )
        dl_res = self.exec(handle, dl_and_hash_cmd, timeout_s=300)
        if dl_res.code != 0:
            self.exec(handle, f"rm -f {shlex.quote(wheel_path)}", timeout_s=15)
            raise BootstrapError(f"Colab bootstrap failed downloading exllamav3 wheel: {dl_res.stderr[:300]}")

        actual_sha = dl_res.stdout.strip().splitlines()[-1].strip().lower() if dl_res.stdout.strip() else ""
        if actual_sha != runtime_pins.EXLLAMAV3_WHEEL_SHA256.lower():
            self.exec(handle, f"rm -f {shlex.quote(wheel_path)}", timeout_s=15)
            raise BootstrapError(
                f"EXLLAMAV3_WHEEL SHA-256 verification failed (expected {runtime_pins.EXLLAMAV3_WHEEL_SHA256}, got {actual_sha or 'empty'})"
            )

        exl_res = self.exec(
            handle,
            f"{pip_install_prefix} --no-deps {shlex.quote(wheel_path)} && rm -f {shlex.quote(wheel_path)}",
            timeout_s=180,
        )
        if exl_res.code != 0:
            raise BootstrapError(f"Colab bootstrap failed installing exllamav3 wheel: {exl_res.stderr[:300]}")

        deps_quoted = " ".join(shlex.quote(dep) for dep in runtime_pins.RUNTIME_PIP_DEPS)
        deps_res = self.exec(
            handle,
            f"{pip_install_prefix} {deps_quoted}",
            timeout_s=600,
        )
        if deps_res.code != 0:
            raise BootstrapError(f"Colab bootstrap failed installing runtime dependencies: {deps_res.stderr[:300]}")

        base_cal_url = runtime_pins.STANDARD_CAL_DATA_URL_TEMPLATE.format(ref=ref)
        fetch_cal_script = (
            "import importlib.util as u, os, urllib.request\n"
            "spec = u.find_spec('exllamav3')\n"
            "assert spec and spec.origin, 'exllamav3 not installed'\n"
            "d = os.path.join(os.path.dirname(spec.origin), 'conversion', 'standard_cal_data')\n"
            "os.makedirs(d, exist_ok=True)\n"
            "open(os.path.join(d, '__init__.py'), 'a').close()\n"
            f"base = {base_cal_url!r}\n"
            f"for name in {cal_files!r}:\n"
            "    dst = os.path.join(d, name)\n"
            "    if not (os.path.isfile(dst) and os.path.getsize(dst) > 0):\n"
            "        urllib.request.urlretrieve(base + name, dst)\n"
            "    assert os.path.isfile(dst) and os.path.getsize(dst) > 0, f'empty {name}'\n"
            "print('cal_data_ok')\n"
        )
        cal_res = self.exec(
            handle,
            f"{shlex.quote(target_python)} -c {shlex.quote(fetch_cal_script)}",
            timeout_s=300,
        )
        if cal_res.code != 0:
            raise BootstrapError(f"Colab bootstrap failed fetching standard_cal_data: {cal_res.stderr[:300]}")

        self.exec(
            handle,
            f"mkdir -p /opt/blockquant 2>/dev/null && printf '%s\\n' {shlex.quote(ref)} > /opt/blockquant/exllamav3_ref || true",
            timeout_s=15,
        )

        verify_script = (
            "import importlib.util as u, os, sys, torch\n"
            "assert sys.version_info[:2] == (3, 12)\n"
            f"assert torch.__version__.startswith({torch_major_minor!r})\n"
            "assert u.find_spec('exllamav3_ext') is not None\n"
            "import exllamav3, hf_transfer, datasets\n"
            "spec = u.find_spec('exllamav3')\n"
            "c4 = os.path.join(os.path.dirname(spec.origin), 'conversion', 'standard_cal_data', 'c4.utf8')\n"
            "assert os.path.isfile(c4) and os.path.getsize(c4) > 0\n"
            "print('venv_ok')\n"
        )
        verify_res = self.exec(
            handle,
            f"{shlex.quote(target_python)} -c {shlex.quote(verify_script)}",
            timeout_s=120,
        )
        if verify_res.code != 0:
            raise BootstrapError(f"Colab bootstrap verification failed: {verify_res.stderr[:300]}")

        handle.metadata["remote_python"] = target_python
        handle.metadata["bootstrap_mode"] = bootstrap_mode
        return True

    @abstractmethod
    def _exec_bytes(
        self,
        handle: InstanceHandle,
        cmd: str,
        *,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
    ) -> tuple[bytes, bytes, int]:
        """Run a shell command in the Colab runtime and return raw `(stdout, stderr, code)`."""

    def exec(
        self,
        handle: InstanceHandle,
        cmd: str,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        out_b, err_b, code = self._exec_bytes(handle, cmd, timeout_s=timeout_s, env=env)
        return ExecResult(
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
            code=code,
        )

    def spawn_detached(
        self,
        handle: InstanceHandle,
        cmd: str,
        log_path: str,
        pid_path: str,
        env: dict[str, str] | None = None,
    ) -> int | None:
        for k in (env or {}):
            if not _ENV_KEY_RE.match(str(k)):
                raise ValueError(f"Invalid environment variable name: {k!r}")
        log_dir = posixpath.dirname(log_path) or "."
        pid_dir = posixpath.dirname(pid_path) or "."
        launch = (
            f"mkdir -p {shlex.quote(log_dir)} {shlex.quote(pid_dir)} && "
            f"nohup setsid sh -c {shlex.quote(cmd)} > {shlex.quote(log_path)} 2>&1 < /dev/null & "
            f"pid=$!; printf '%s\\n' \"$pid\" > {shlex.quote(pid_path)}; printf '%s\\n' \"$pid\""
        )
        res = self.exec(handle, launch, timeout_s=30, env=env)
        if res.code != 0:
            raise BackendError(f"Failed to spawn detached process on Colab: {res.stderr[:200]}")
        raw_pid = res.stdout.strip().splitlines()[-1].strip() if res.stdout.strip() else ""
        return int(raw_pid) if raw_pid.isdigit() else None

    def tail_log(
        self,
        handle: InstanceHandle,
        log_path: str,
        offset_bytes: int = 0,
        *,
        max_bytes: int = 1_048_576,
    ) -> LogChunk:
        offset = max(0, int(offset_bytes))
        cmd = (
            f"tail -c +{offset + 1} {shlex.quote(log_path)} 2>/dev/null "
            f"| head -c {int(max_bytes)} || true"
        )
        raw, _, _ = self._exec_bytes(handle, cmd, timeout_s=30)
        if not raw:
            return LogChunk(text="", next_offset=offset)
        emit_raw = _trim_incomplete_utf8(raw)
        if not emit_raw:
            return LogChunk(text="", next_offset=offset)
        return LogChunk(
            text=emit_raw.decode("utf-8", errors="replace"),
            next_offset=offset + len(emit_raw),
        )
