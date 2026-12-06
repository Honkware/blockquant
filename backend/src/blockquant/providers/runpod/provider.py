"""RunPod GPU provider: on-demand pods with SSH + tail-log progress.

Design:

    launch()              -> create_pod(start_ssh=True, env={PUBLIC_KEY})
    wait_for_active()     -> poll get_pod() until public SSH port exposed
    bootstrap()           -> idempotent deps install (marker file)
    run_pipeline()        -> SFTP /root/quant.py, start via `nohup ... &`, return
    get_progress()        -> `tail -n 30 /root/bq.log`
    is_pipeline_running() -> `pgrep -f /root/quant.py`
    get_result()          -> read /root/bq-result.json
    terminate()           -> REST v1 DELETE /v1/pods/{id} (always in finally)

Requirements:
    1. RUNPOD_API_KEY env var.
    2. SSH key pair at ~/.ssh/id_rsa{,.pub}. The public key is injected into
       the pod via env["PUBLIC_KEY"] on create, so there is no need to
       pre-register it with `runpod ssh add-key`.
"""
from __future__ import annotations

import errno
import json
import logging
import os
import shlex
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from blockquant.providers.base import Provider
from blockquant.providers.runpod.constants import (
    BOOTSTRAP_MARKER, REMOTE_LOG, REMOTE_RESULT, REMOTE_RUNNER, REMOTE_SCRIPT,
)
from blockquant.providers.runpod.deps import _ensure_paramiko, _ensure_runpod
from blockquant.providers.runpod.pricing import lookup_live_price, lookup_max_gpu_count, static_price
from blockquant.utils.logger import get_logger

logger = get_logger(__name__)

# Minimum ExLlamaV3 a pre-baked image must ship. Older bakes are rejected at
# boot so they can't silently quantize with outdated kernels or fail on newer
# model architectures. Keep in sync with EXLLAMAV3_REF in
# docker/Dockerfile.runpod. quant.py passes -mb/-ngb and a leveled -hq, which
# 1.5 rejects outright, so an older bake has to fail here rather than at
# convert time with the pod already billing.
_MIN_EXLLAMAV3 = (1, 7, 0)



# Runs quant.py and writes how it ended as the last log line. A kill from
# outside, usually the kernel's OOM killer, leaves Python nothing to print and
# the log just stops. The container's own cgroup counts OOM kills, so read it
# before and after.
# "?" when this kernel exposes neither the v2 nor the v1 file.
RUNNER = r"""
oom() {
  for f in /sys/fs/cgroup/memory.events /sys/fs/cgroup/memory/memory.oom_control; do
    [ -r "$f" ] && { awk '$1=="oom_kill"{print $2; exit}' "$f"; return; }
  done
  echo "?"
}
mem() { cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo "?"; }
b=$(oom)
"$@"
rc=$?
a=$(oom)
case "$a$b" in *[!0-9]*|"") k="?" ;; *) k=$((a - b)) ;; esac
printf '\n[exit] code=%s oom_kills=%s mem_limit=%s\n' "$rc" "$k" "$(mem)"
"""

class RunPodProvider(Provider):
    name = "runpod"

    DEFAULT_SSH_KEY = Path.home() / ".ssh" / "id_rsa"



    def __init__(
        self,
        api_key: str = "",
        gpu_type: str = "NVIDIA H100 80GB HBM3",
        gpu_count: int = 1,
        cloud_type: str = "ALL",
        container_disk_gb: int = 150,
        volume_gb: int = 100,
        ssh_key_path: str = "",
        ssh_wait_timeout: int = 600,
        network_volume_id: str = "",
        data_center_id: str = "",
        install_flash_attn: bool = False,
        image: str = "",
        name_prefix: str = "blockquant",
    ):
        api_key = api_key or os.environ.get("RUNPOD_API_KEY", "")
        if not api_key:
            raise ValueError(
                "RunPod API key required. Set RUNPOD_API_KEY env var or pass api_key."
            )
        self.api_key = api_key
        self.gpu_type = gpu_type
        if int(gpu_count) < 1:
            raise ValueError(f"gpu_count must be at least 1, got {gpu_count}")
        # RunPod bills per card, so an N-GPU pod burns N x the card's listed
        # rate. get_cost_per_hour() reports the pod total for that reason and
        # everything that compares against a cap uses that number.
        self.gpu_count = int(gpu_count)
        self.cloud_type = cloud_type
        self.container_disk_gb = container_disk_gb
        self.volume_gb = volume_gb
        self.ssh_key_path = Path(ssh_key_path).expanduser() if ssh_key_path else self.DEFAULT_SSH_KEY
        self.ssh_wait_timeout = ssh_wait_timeout
        self.network_volume_id = network_volume_id
        self.data_center_id = data_center_id
        self.install_flash_attn = install_flash_attn
        # Pods are named "{name_prefix}-{ts}". A unique prefix per run lets the
        # launcher clean up only its OWN create-then-raise orphans without
        # touching pods from other concurrent jobs (e.g. run_parallel_quants).
        self.name_prefix = name_prefix
        if not self.ssh_key_path.exists():
            raise ValueError(
                f"SSH private key not found at {self.ssh_key_path}. "
                f"Generate one with: ssh-keygen -t rsa -b 4096 -f {self.ssh_key_path} -N ''"
            )
        pubkey_path = self.ssh_key_path.with_suffix(self.ssh_key_path.suffix + ".pub") \
            if self.ssh_key_path.suffix else Path(str(self.ssh_key_path) + ".pub")
        if not pubkey_path.exists():
            raise ValueError(
                f"SSH public key not found at {pubkey_path}. "
                f"It is read and injected into the pod via env[PUBLIC_KEY]."
            )
        self._pubkey = pubkey_path.read_text(encoding="utf-8").strip()
        self._pod_id: str | None = None
        self._ssh_endpoint: dict | None = None
        self._last_result: dict | None = None
        self._gpu_price_cache: dict[str, float] | None = None
        # Python interpreter inside the pod, discovered during bootstrap.
        self._remote_py: str = "python3"
        # Override the pod image. When this points at our pre-baked
        # ghcr.io/honkware/blockquant:* image, bootstrap() short-circuits
        # to a no-op since every dep is already installed.
        self.image = image or os.environ.get("BLOCKQUANT_RUNPOD_IMAGE", "")
        # Suppress Paramiko's WARN-level transient TCP messages (Socket
        # exception, Error reading SSH protocol banner). The SSH retry
        # wrappers in run() / _get_pod_resilient() handle reconnects
        # transparently; surfacing them only adds noise to the dashboard
        # ledger. Real ERROR-level output still passes through.
        logging.getLogger("paramiko.transport").setLevel(logging.ERROR)

    @staticmethod
    def _base_download_gb(model_id: str, token: str = "", subfolder: str = "") -> float | None:
        """What the pod will actually download, in GB, or None on lookup failure.

        Only the subfolder when there is one. Summing the whole repo priced and
        floored the nerkyor job as a 434 GB model and sized its disk to match,
        when it pulled the 57 GB BF16 folder and nothing else. Only the shards
        the index names, too (see weights.py).
        """
        try:
            from blockquant.weights import repo_weights
            base_gb = repo_weights(model_id, token, subfolder)[2] / 1e9
        except Exception:
            return None
        return base_gb if base_gb > 0 else None

    @staticmethod
    def _base_vocab(model_id: str, token: str = "", subfolder: str = "") -> int | None:
        """vocab_size from the model's config.json, or None on lookup failure.
        Drives the KL-stage term in recommend_container_gb."""
        import json
        from pathlib import Path
        try:
            from huggingface_hub import hf_hub_download
            cfg_name = f"{subfolder.strip('/')}/config.json" if subfolder else "config.json"
            p = hf_hub_download(model_id, cfg_name, token=token or None)
            cfg = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            return None
        v = cfg.get("vocab_size") or (cfg.get("text_config") or {}).get("vocab_size")
        return int(v) if v else None

    @staticmethod
    def recommend_container_gb(
        model_id: str, variants, token: str = "", floor_gb: int = 120,
        sc: bool = False, subfolder: str = "",
    ) -> int:
        """Size the local-NVMe container disk for the SERIAL pipeline. remote/
        quant.py now quantizes -> kl-evals -> uploads -> DELETES each variant
        before the next, and everything (model, cache, work, outputs) lives on
        the container disk -- the /workspace volume is a stub. So the peak is
        bounded to one variant, NOT the sum:

            base_gb                       fp16 download, ~1x on disk via local_dir
          + base_gb * max_bpw/16          largest single output
          + base_gb * max_bpw/16          largest single work dir (~one output)
          + kl_rows*seq_len*vocab*2        fp16 logits staged for the KL eval
          + 30                             OS + torch/deps + scratch

        Self-calibration adds a donor quant (another output-sized download) and
        its working set -- the packed calibration rows, the measurement JSON and
        a recipe per bitrate. The measurement is the big one: it is a per-tensor
        record, tens of MB, but the trace at 250x2048 tokens and the donor are
        real. Budget the donor plus 20 GB rather than pretend the stages are free.

        Falls back generously when the HF lookups fail; never below floor_gb.
        """
        import math
        base_gb = RunPodProvider._base_download_gb(model_id, token, subfolder)
        if base_gb is None:
            return max(floor_gb, 200)
        bpws = []
        for v in variants:
            try:
                bpws.append(float(v))
            except (TypeError, ValueError):
                bpws.append(8.0)  # non-numeric: worst case
        max_bpw = max(bpws) if bpws else 8.0
        out = work = base_gb * max_bpw / 16.0
        vocab = RunPodProvider._base_vocab(model_id, token, subfolder) or 200000
        kl = 32 * 2048 * vocab * 2 / 1024**3
        needed = base_gb + out + work + kl + 30.0
        if sc:
            # Donor is a quant of this model, so it is output-sized; the trace,
            # measurement and recipes are small next to it but not nothing.
            needed += out + 20.0
        return max(floor_gb, int(math.ceil(needed / 10.0) * 10))

    # Lifecycle

    def launch(self, config: dict) -> str:
        rp = _ensure_runpod()
        rp.api_key = self.api_key
        logger.info(f"Creating RunPod pod with GPU: {self.gpu_type} x{self.gpu_count}")

        # Image priority:
        #   1. Explicit override (constructor arg or BLOCKQUANT_RUNPOD_IMAGE env)
        #   2. Default to RunPod's pytorch base (bootstrap installs everything)
        # When the image is our pre-baked ghcr.io/honkware/blockquant:*, bootstrap
        # short-circuits because every dep is already installed (see bootstrap()).
        image = self.image or "runpod/pytorch:1.0.3-cu1290-torch280-ubuntu2204"

        # Always inject the public key so `start_ssh=True` actually works.
        # (Without PUBLIC_KEY, RunPod's SSH daemon comes up with no authorized_keys.)
        env = {"PUBLIC_KEY": self._pubkey}
        env.update(config.get("env", {}) or {})

        kwargs = dict(
            name=f"{self.name_prefix}-{int(time.time())}",
            image_name=image,
            gpu_type_id=self.gpu_type,
            # Never passed before: the SDK defaults it to 1, which is why
            # every pod this launcher rented came back single-GPU.
            gpu_count=self.gpu_count,
            cloud_type=self.cloud_type,
            container_disk_in_gb=self.container_disk_gb,
            volume_in_gb=self.volume_gb,
            # Mount the volume at /workspace, where remote/quant.py puts the
            # model, HF cache, work dir, and outputs. The runpod SDK defaults
            # this to /runpod-volume, which left the volume unused and crammed
            # everything onto the (smaller) container disk; the big 35B model
            # then overflowed it and the quant never started.
            volume_mount_path="/workspace",
            support_public_ip=True,
            start_ssh=True,
            ports="22/tcp",
            env=env,
        )
        if self.network_volume_id:
            kwargs["network_volume_id"] = self.network_volume_id
            # Network volumes are region-pinned.
            if self.data_center_id:
                kwargs["data_center_id"] = self.data_center_id

        pod = rp.create_pod(**kwargs)
        self._pod_id = pod["id"]
        self._ssh_endpoint = None
        self._last_result = None
        logger.info(f"RunPod created: {self._pod_id}")
        return self._pod_id

    # Pod stops billing once it hits one of these, or 404s.
    _TERMINAL_STATES = ("EXITED", "TERMINATED", "FAILED", "GONE")
    _CONSOLE_URL = "https://www.runpod.io/console/pods"

    def get_pod_status(self, instance_id: str) -> str:
        """Pod state from RunPod. Returns desiredStatus, or GONE if missing."""
        pod = self._get_pod_resilient(instance_id)
        if pod is None:
            return "GONE"
        return pod.get("desiredStatus", "UNKNOWN")

    def pod_is_gone(self, instance_id: str) -> bool:
        """True when the pod no longer exists or has reached a terminal state,
        per the RunPod control plane (not SSH). The poll loop uses this to tell
        a self-terminated pod (the run finished and the pod tore itself down)
        apart from a transient SSH blip, so it exits promptly instead of
        waiting out the whole stall timeout. Fails closed (False) on an API
        error so a flaky control-plane call can't end a live run early."""
        try:
            return self.get_pod_status(instance_id) in self._TERMINAL_STATES
        except Exception:
            return False

    def terminate(
        self,
        instance_id: str,
        retries: int = 5,
        verify: bool = True,
        verify_timeout: int = 120,
        poll_interval: int = 5,
    ) -> bool:
        """Terminate a pod and confirm it stopped.

        A one-shot terminate can leave a pod running: one transient API error
        and it keeps billing behind a single warning log. So retry the call,
        then poll until the pod reports a terminal state or 404s. Returns True
        only when confirmed. On failure, logs the console URL and returns
        False. Never raises, so it is safe in a finally.
        """
        _gone = object()

        def _request_terminate():
            req = urllib.request.Request(
                f"https://rest.runpod.io/v1/pods/{instance_id}",
                method="DELETE",
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=20):
                    return None
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return _gone
                return e
            except Exception as e:  # noqa: BLE001
                return e

        last_err = None
        for attempt in range(retries):
            last_err = _request_terminate()
            if last_err is _gone:
                logger.info(f"RunPod terminate confirmed: {instance_id} (404)")
                return True
            if last_err is None:
                logger.info(f"RunPod terminate requested: {instance_id}")
                break
            wait = min(2 ** attempt, 30)
            logger.warning(
                f"terminate attempt {attempt + 1}/{retries} failed for "
                f"{instance_id}: {last_err}; retry in {wait}s"
            )
            time.sleep(wait)

        if not verify:
            return last_err is None

        # A successful request does not prove the pod stopped, so poll the
        # control plane. Re-issue terminate each loop in case it did not take.
        deadline = time.time() + verify_timeout
        while time.time() < deadline:
            try:
                status = self.get_pod_status(instance_id)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"status check failed for {instance_id}: {e}")
                status = "UNKNOWN"
            if status in self._TERMINAL_STATES:
                logger.info(f"RunPod terminate confirmed: {instance_id} ({status})")
                return True
            if _request_terminate() is _gone:
                logger.info(f"RunPod terminate confirmed: {instance_id} (404)")
                return True
            time.sleep(poll_interval)

        logger.error(
            f"COULD NOT CONFIRM TERMINATION of pod {instance_id} after "
            f"{verify_timeout}s. It may still be running and billing. "
            f"Terminate it manually at {self._CONSOLE_URL} (last error: {last_err})"
        )
        return False

    def _get_pod_resilient(self, instance_id: str):
        """rp.get_pod() with retry on transient network errors (TLS reset, etc.)."""
        rp = _ensure_runpod()
        rp.api_key = self.api_key
        for attempt in range(5):
            try:
                return rp.get_pod(instance_id)
            except Exception as e:
                # requests.ConnectionError, urllib3 ProtocolError, ssl errors, etc.
                msg = str(e).lower()
                transient = any(s in msg for s in (
                    "connection reset", "connection aborted", "connectionreset",
                    "remote host", "10054", "timed out", "temporarily unavailable",
                    "eof occurred", "max retries",
                ))
                if not transient or attempt == 4:
                    raise
                wait = min(2 ** attempt, 15)
                logger.warning(f"get_pod transient error, retry {attempt + 1}/5 in {wait}s: {e}")
                time.sleep(wait)

    def _get_ssh_endpoint(self, instance_id: str, timeout: int | None = None, interval: int = 5) -> dict:
        if self._ssh_endpoint is not None:
            return self._ssh_endpoint

        timeout = timeout or self.ssh_wait_timeout
        t0 = time.time()
        while time.time() - t0 < timeout:
            pod = self._get_pod_resilient(instance_id)
            if pod is None:
                raise RuntimeError(f"Pod {instance_id} not found")
            status = pod.get("desiredStatus", "UNKNOWN")
            if status in ("EXITED", "TERMINATED", "FAILED"):
                raise RuntimeError(f"Pod {instance_id} reached terminal state: {status}")
            runtime = pod.get("runtime")
            if runtime:
                ports = runtime.get("ports") or []
                for p in ports:
                    if p.get("privatePort") == 22 and p.get("isIpPublic"):
                        self._ssh_endpoint = {"host": p["ip"], "port": int(p["publicPort"])}
                        logger.info(
                            f"SSH endpoint ready: {self._ssh_endpoint['host']}:{self._ssh_endpoint['port']}"
                        )
                        return self._ssh_endpoint
            time.sleep(interval)
        raise TimeoutError(
            f"Pod {instance_id} did not expose public SSH endpoint within {timeout}s"
        )

    def wait_for_active(self, instance_id: str, timeout: int | None = None, interval: int = 5) -> dict:
        try:
            ssh = self._get_ssh_endpoint(instance_id, timeout=timeout, interval=interval)
            return {"status": "active", "id": instance_id, "ssh": ssh}
        except TimeoutError as e:
            return {"status": "timeout", "id": instance_id, "error": str(e)}
        except RuntimeError as e:
            return {"status": "failed", "id": instance_id, "error": str(e)}

    # SSH

    def _connect_ssh(self, instance_id: str, retries: int = 20):
        """Open a paramiko SSH client with keepalive and exp-backoff retries."""
        paramiko = _ensure_paramiko()
        endpoint = self._get_ssh_endpoint(instance_id)
        last_err = None
        for attempt in range(retries):
            client = paramiko.SSHClient()
            # AutoAddPolicy is intentional: each RunPod pod is ephemeral and
            # gets a fresh host key, so strict checking would require either
            # known_hosts gymnastics or skipping the integrity check anyway.
            # The pod's identity is verified via the API (we requested it,
            # we know the pod_id), and traffic to it is over SSH (encrypted).
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            try:
                client.connect(
                    hostname=endpoint["host"],
                    port=endpoint["port"],
                    username="root",
                    key_filename=str(self.ssh_key_path),
                    timeout=60,
                    banner_timeout=60,
                )
                # Keepalive is critical: RunPod's ingress silently drops idle
                # exec channels on multi-hour runs otherwise.
                transport = client.get_transport()
                if transport is not None:
                    transport.set_keepalive(30)
                return client
            except Exception as e:
                last_err = e
                wait = min(2 ** attempt, 10)
                logger.debug(f"SSH connect {attempt + 1}/{retries} failed, retry in {wait}s: {e}")
                client.close()
                time.sleep(wait)
        raise RuntimeError(
            f"Unable to connect to SSH at {endpoint['host']}:{endpoint['port']} "
            f"after {retries} attempts: {last_err}"
        )

    def _exec(self, client, command: str, timeout: int = 3600) -> dict:
        stdin, stdout, stderr = client.exec_command(self._with_pod_env(command), timeout=timeout)
        err_chunks: list[bytes] = []
        err_exc: list[BaseException] = []

        def _drain_stderr() -> None:
            try:
                err_chunks.append(stderr.read())
            except BaseException as exc:  # noqa: BLE001
                err_exc.append(exc)

        t = threading.Thread(target=_drain_stderr, daemon=True)
        t.start()
        try:
            out_bytes = stdout.read()
        except BaseException:
            try:
                stdout.channel.close()
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            t.join(timeout=5)
        if err_exc:
            raise err_exc[0]
        exit_code = stdout.channel.recv_exit_status()
        out = out_bytes.decode("utf-8", errors="replace")
        err = (err_chunks[0] if err_chunks else b"").decode("utf-8", errors="replace")
        return {"stdout": out, "stderr": err, "code": exit_code}

    # sshd on a RunPod pod is started outside the container's process tree, so
    # an SSH session inherits none of the image's ENV. Without HF_DATASETS_CACHE
    # qbench cannot see the wikitext-2 warmed into the image and goes back to
    # the network for it mid-job, silently. Prepend it to everything we run.
    # (TORCH_CUDA_ARCH_LIST used to live here too, for the JIT build. The image
    # installs the prebuilt wheel now and has no nvcc to JIT with.)
    POD_ENV = {
        "HF_DATASETS_CACHE": "/opt/blockquant/datasets",
    }

    @classmethod
    def _with_pod_env(cls, command: str) -> str:
        exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in cls.POD_ENV.items())
        return f"export {exports}; {command}"

    def run(self, instance_id: str, command: str, retries: int = 4, timeout: int = 300) -> dict:
        """Run a command via SSH with reconnect-on-transient-error.

        The poll-loop callers (get_progress, is_pipeline_running) hit this
        every ~20s for hours; over a long run, paramiko's idle SSH channel
        will eventually be reset by TCP / RunPod ingress. Without retry, that
        single reset terminates the whole pod via the outer finally block,
        losing hours of remote quant progress for a recoverable network blip.
        """
        paramiko = _ensure_paramiko()
        transient_excs = (
            paramiko.SSHException,
            EOFError,
            OSError,
            ConnectionResetError,
        )
        last_err = None
        for attempt in range(retries):
            try:
                client = self._connect_ssh(instance_id, retries=3)
            except Exception as e:
                last_err = e
                self._ssh_endpoint = None
                wait = min(2 ** attempt, 15)
                logger.warning(
                    f"SSH connect failed (run attempt {attempt + 1}/{retries}, "
                    f"retry in {wait}s): {e}"
                )
                time.sleep(wait)
                continue
            try:
                return self._exec(client, command, timeout=timeout)
            except transient_excs as e:
                last_err = e
                self._ssh_endpoint = None
                if attempt == retries - 1:
                    raise
                wait = min(2 ** attempt, 15)
                logger.warning(
                    f"SSH exec transient error (attempt {attempt + 1}/{retries}, "
                    f"retry in {wait}s): {e}"
                )
                time.sleep(wait)
            finally:
                try:
                    client.close()
                except Exception:
                    pass
        raise RuntimeError(
            f"run() exhausted {retries} retries on {instance_id}: {last_err}"
        )

    def run_detached(self, instance_id: str, command: str, read_timeout: int = 20) -> dict:
        """Launch a fire-and-forget command without waiting for it to exit.

        A backgrounded remote process keeps the SSH channel open long after it
        has started, so run() (which blocks on recv_exit_status) stalls the
        caller for minutes on a launch, leaving the progress poll and embed
        frozen until the launch finally returned. Here we send the command,
        read the one line it echoes (the pid), and return immediately, leaving
        the process running.
        """
        client = self._connect_ssh(instance_id)
        try:
            stdin, stdout, stderr = client.exec_command(
                self._with_pod_env(command), timeout=read_timeout)
            try:
                stdout.channel.settimeout(read_timeout)
                out = stdout.readline()
            except Exception:
                out = ""
            return {"stdout": out.strip(), "stderr": "", "code": 0}
        finally:
            try:
                client.close()
            except Exception:
                pass

    def _sftp_put_with_retry(self, instance_id: str, fn, retries: int = 5):
        """Run a single SFTP operation with reconnect-on-transient-error.

        `fn(sftp)` does the actual put / write. We open a fresh SSH+SFTP
        per attempt so a stale connection from a previous error doesn't
        carry over.
        """
        paramiko = _ensure_paramiko()
        transient = (paramiko.SSHException, EOFError, OSError, ConnectionResetError)
        last_err = None
        for attempt in range(retries):
            try:
                client = self._connect_ssh(instance_id)
            except Exception as e:
                last_err = e
                if attempt == retries - 1:
                    raise
                wait = min(2 ** attempt, 15)
                logger.warning(f"SFTP connect retry {attempt + 1}/{retries} in {wait}s: {e}")
                time.sleep(wait)
                continue
            try:
                sftp = client.open_sftp()
                try:
                    return fn(sftp)
                finally:
                    sftp.close()
            except transient as e:
                # Deterministic filesystem errors (missing parent dir, perms)
                # never succeed on retry, so surface them immediately instead
                # of spinning through the backoff.
                if isinstance(e, OSError) and e.errno in (
                    errno.ENOENT, errno.EACCES, errno.EISDIR, errno.ENOTDIR
                ):
                    raise
                last_err = e
                if attempt == retries - 1:
                    raise
                wait = min(2 ** attempt, 15)
                logger.warning(f"SFTP transient error retry {attempt + 1}/{retries} in {wait}s: {e}")
                time.sleep(wait)
            finally:
                try: client.close()
                except Exception: pass

    def _upload_file(self, instance_id: str, local_path: Path, remote_path: str):
        self._sftp_put_with_retry(
            instance_id,
            lambda sftp: sftp.put(str(local_path), remote_path),
        )

    def _upload_bytes(self, instance_id: str, data: bytes, remote_path: str, mode: int | None = None):
        def _put(sftp):
            with sftp.file(remote_path, "wb") as f:
                f.write(data)
            if mode is not None:
                sftp.chmod(remote_path, mode)
        self._sftp_put_with_retry(instance_id, _put)

    def _upload_directory(self, instance_id: str, local_dir: Path, remote_dir: str):
        """Upload a directory tree via SFTP with per-file retry + reconnect.

        Long SFTP sessions can be killed mid-stream by transient network drops
        (RunPod ingress, local Windows TCP, antivirus). On any SFTP/EOF error
        we reopen the connection and retry just that file, up to 5 times each.
        """
        paramiko = _ensure_paramiko()
        transient_errs = (
            paramiko.SSHException,
            EOFError,
            OSError,
            ConnectionResetError,
        )

        def _open():
            c = self._connect_ssh(instance_id)
            return c, c.open_sftp()

        client, sftp = _open()
        try:
            try:
                sftp.mkdir(remote_dir)
            except IOError:
                pass

            for root, dirs, files in os.walk(local_dir):
                rel_root = Path(root).relative_to(local_dir)
                for d in dirs:
                    remote_path = f"{remote_dir}/{rel_root}/{d}".replace("\\", "/")
                    try:
                        sftp.mkdir(remote_path)
                    except IOError:
                        pass

                for f in files:
                    local_path = Path(root) / f
                    remote_path = f"{remote_dir}/{rel_root}/{f}".replace("\\", "/")
                    for attempt in range(5):
                        try:
                            sftp.put(str(local_path), remote_path)
                            break
                        except transient_errs as e:
                            if attempt == 4:
                                raise
                            wait = min(2 ** attempt, 15)
                            logger.warning(
                                f"SFTP put({remote_path}) failed (attempt {attempt + 1}/5, "
                                f"retry in {wait}s): {e}"
                            )
                            try:
                                sftp.close()
                                client.close()
                            except Exception:
                                pass
                            time.sleep(wait)
                            client, sftp = _open()
        finally:
            try:
                sftp.close()
            except Exception:
                pass
            try:
                client.close()
            except Exception:
                pass

    # Bootstrap (idempotent)

    def _probe_remote_python(self, instance_id: str) -> str:
        """Discover the python binary inside the pod that has torch importable.

        The base image's torch is in a specific interpreter (often `python` on
        the venv path, not `/usr/bin/python3.11`). We prefer an interpreter with
        torch already installed; if none qualify, fall back to the first python
        found so we can at least install our own stack.
        """
        probe = self.run(
            instance_id,
            # Try candidates in preference order. The one with torch wins.
            # If none have torch, return the first one that exists at all.
            "set -u; FIRST=''; WINNER=''; "
            "for p in python python3 python3.12 python3.11 python3.10 python3.13; do "
            "  command -v $p >/dev/null 2>&1 || continue; "
            "  [ -z \"$FIRST\" ] && FIRST=$p; "
            "  if $p -c 'import torch' >/dev/null 2>&1; then WINNER=$p; break; fi; "
            "done; "
            "echo ${WINNER:-$FIRST}",
            timeout=60,
        )
        py = probe["stdout"].strip() or "python3"
        self._remote_py = py
        return py

    def bootstrap(self, instance_id: str, exllamav3_local_dir: Path | None = None) -> bool:
        # Pre-baked image short-circuit: every dep is in the image already
        # and /opt/blockquant/quant.py is in place. Run the health check
        # and return.
        if self.image and "blockquant" in self.image.lower():
            py = self._probe_remote_python(instance_id)
            logger.info(f"Pre-baked image detected ({self.image}); skipping bootstrap")
            print(f"      pre-baked image: {self.image}", flush=True)
            # Health check + hard version gate. The remote exits non-zero if
            # torch/exllamav3 fail to import OR exllamav3 is older than the
            # minimum, so a stale bake fails fast here instead of silently
            # quantizing with outdated kernels.
            # A git/source install does not set exllamav3.__version__ at top
            # level the way a wheel does, so prefer package metadata and fall
            # back through module attrs. If the version cannot be determined,
            # fail open because the import already succeeded.
            mn = _MIN_EXLLAMAV3
            health_code = (
                "import torch, sys\n"
                "print('[gpu]', torch.cuda.get_device_name(0))\n"
                "try:\n"
                "    import triton; print('[triton]', triton.__version__)\n"
                "except Exception as e:\n"
                "    print('[triton] ERR', repr(e))\n"
                "import exllamav3\n"
                "v = ''\n"
                "try:\n"
                "    from importlib.metadata import version as _ver\n"
                "    v = _ver('exllamav3')\n"
                "except Exception:\n"
                "    v = getattr(exllamav3, '__version__', '') or "
                "getattr(getattr(exllamav3, 'version', None), '__version__', '') or ''\n"
                "print('[ok] exllamav3', v or '(version unknown)')\n"
                # A wheel reports 1.6.5+cu128.torch2.8.0; the local part after
                # "+" made "5+cu128" non-numeric, so 1.6.5 read as (1, 6) and
                # failed a (1, 6, 5) minimum.
                "p = tuple(int(x) for x in v.split('+')[0].split('.')[:3] if x.isdigit())\n"
                f"sys.exit(7 if (p and p < {mn}) else 0)\n"
            )
            health = self.run(instance_id, f"{py} -c {shlex.quote(health_code)}", timeout=60)
            if health["code"] == 7:
                logger.error(
                    f"Pre-baked image {self.image} ships an ExLlamaV3 older than "
                    f"the required {'.'.join(map(str, mn))}; rebuild and push the "
                    f"image (docker/Dockerfile.runpod) before using it.\n"
                    f"{health['stdout'].strip()}"
                )
                return False
            if health["code"] != 0:
                logger.error(
                    f"Pre-baked health check failed (code {health['code']}):\n"
                    f"{health['stdout'].strip()}\n...\n{health['stderr'][-2500:]}"
                )
                return False
            logger.info(f"Health check output:\n{health['stdout'].strip()}")
            # Skip pip when hf_transfer is already baked into the image.
            self.run(
                instance_id,
                f"{py} -c 'import hf_transfer' 2>/dev/null || {py} -m pip install -q hf_transfer || true",
                timeout=120,
            )
            return True

        # Always probe so run_pipeline has the right interpreter, even on fast-path.
        py = self._probe_remote_python(instance_id)
        # Log whether the selected interpreter already has torch.
        torch_check = self.run(
            instance_id,
            f"{py} -c 'import torch; print(torch.__version__)' 2>/dev/null || echo MISSING",
            timeout=60,
        )
        torch_ver = torch_check["stdout"].strip()
        logger.info(f"Using remote interpreter: {py}  (torch: {torch_ver})")
        print(f"      remote python: {py}  torch: {torch_ver}", flush=True)

        # Fast-path: if a prior run on this pod already bootstrapped, skip.
        check = self.run(instance_id, f"test -f {BOOTSTRAP_MARKER} && echo yes || echo no", timeout=30)
        if check["stdout"].strip() == "yes":
            logger.info("Pod already bootstrapped")
            return True

        # The base image ships torch + CUDA; only add what is missing.
        # ninja-build + build-essential are required for exllamav3's JIT C++ extension.
        logger.info("Installing system packages...")
        result = self.run(
            instance_id,
            "apt-get update && apt-get install -y --no-install-recommends "
            "git wget ca-certificates ninja-build build-essential",
            timeout=1800,
        )
        if result["code"] != 0:
            logger.error(f"System bootstrap failed: {result['stderr'][:2000]}")
            return False

        result = self.run(instance_id, f"{py} -m pip install --upgrade pip", timeout=600)
        if result["code"] != 0:
            logger.warning(f"pip upgrade warning: {result['stderr'][:200]}")

        # If the selected interpreter has no torch, install it against the image's CUDA.
        if torch_ver in ("", "MISSING"):
            logger.info("No torch on selected interpreter; installing torch==2.6 cu124...")
            print("      installing torch==2.6 (base image has no torch on this python)", flush=True)
            result = self.run(
                instance_id,
                f"{py} -m pip install --no-cache-dir torch==2.6.0 "
                f"--index-url https://download.pytorch.org/whl/cu124",
                timeout=1800,
            )
            if result["code"] != 0:
                logger.error(f"torch install failed: {result['stderr'][:2000]}")
                return False

        # huggingface_hub is needed early by the remote quant.py to download the model,
        # and transformers/sentencepiece are used across the stack. These overlap with
        # exllamav3's own requirements.txt but we install them first so a pre-upload
        # failure is cheap to diagnose.
        # The full runtime set exllamav3 needs, matching the prebaked image.
        # We install these explicitly because exllamav3 is installed --no-deps
        # below (its 0.0.37 metadata hard-requires flash-attn, which has no
        # wheel for this torch/CUDA and fails to build).
        logger.info("Installing HF + exllamav3 runtime deps...")
        result = self.run(
            instance_id,
            f"{py} -m pip install --no-cache-dir --upgrade "
            "huggingface-hub hf_transfer transformers tokenizers safetensors datasets "
            "numpy Pillow marisa-trie pydantic kbnf formatron rich tqdm "
            "psutil sentencepiece pyyaml typing_extensions",
        )
        if result["code"] != 0:
            logger.error(f"runtime deps install failed: {result['stderr'][:2000]}")
            return False

        if self.install_flash_attn:
            logger.info("Installing flash-attn (falls back to SDPA if build fails)...")
            # Let flash-attn pip-resolve the wheel that matches the image's torch.
            result = self.run(
                instance_id,
                f"{py} -m pip install flash-attn --no-build-isolation",
            )
            if result["code"] != 0:
                stderr_preview = result["stderr"][:300].encode("ascii", "replace").decode("ascii")
                logger.warning(f"flash-attn install failed (will use SDPA fallback): {stderr_preview}")
        else:
            logger.info("Skipping flash-attn (SDPA is adequate for quantization calibration)")

        if exllamav3_local_dir and exllamav3_local_dir.exists():
            logger.info(f"Uploading local exllamav3 from {exllamav3_local_dir}...")
            remote_dir = "/workspace/exllamav3"
            self._upload_directory(instance_id, exllamav3_local_dir, remote_dir)
            # Install upstream requirements minus flash_attn (we own that path
            # separately via install_flash_attn). This picks up marisa_trie,
            # rich, typing_extensions, pillow, pyyaml, and the exact
            # formatron/pydantic/kbnf pins the code was tested against.
            # Exclude torch AND flash_attn from the upstream upgrade.
            # - torch: the base image's torch (e.g. 2.8.0+cu129) is matched to the
            #   pod's NVIDIA driver. Letting pip pull torch>=2.6.0 from PyPI ends
            #   up installing a cu13x build that the older driver rejects.
            # - flash_attn: opt-in via install_flash_attn; SDPA is fine for quant.
            logger.info("Installing exllamav3 requirements.txt (excluding torch + flash_attn)...")
            result = self.run(
                instance_id,
                f"cd {remote_dir} && "
                f"grep -v -E '^(flash_attn|flash-attn|torch)' requirements.txt > /tmp/exl3-reqs.txt && "
                f"{py} -m pip install --no-cache-dir --upgrade -r /tmp/exl3-reqs.txt",
            )
            if result["code"] != 0:
                logger.error(f"exllamav3 requirements install failed: {result['stderr'][:2000]}")
                return False
            result = self.run(
                instance_id,
                f"cd {remote_dir} && {py} -m pip install -e . --no-deps",
            )
        else:
            logger.info("Installing exllamav3 from PyPI (--no-deps; flash-attn excluded)...")
            result = self.run(
                instance_id,
                f"{py} -m pip install --no-cache-dir --upgrade --no-deps exllamav3",
            )

        if result["code"] != 0:
            logger.error(f"exllamav3 install failed: {result['stderr'][:2000]}")
            return False

        # exllamav3 0.0.37 imports flash_attn unconditionally and its dispatch
        # wrappers call it whenever the arg shapes match, so it crashes during
        # calibration when flash-attn is absent. We do not install real
        # flash-attn (no wheel for this torch/CUDA), so patch the wrappers to
        # fall back to exllamav3's own SDPA backend instead.
        if not self.install_flash_attn:
            self._upload_bytes(
                instance_id, self._FLASH_PATCH.read_bytes(), "/tmp/patch_flash_attn.py"
            )
            result = self.run(instance_id, f"{py} /tmp/patch_flash_attn.py")
            if result["code"] != 0:
                logger.error(
                    "flash_attn SDPA-fallback patch failed: "
                    f"{result['stdout'].strip()} {result['stderr'][:1000]}"
                )
                return False
            logger.info(f"flash_attn SDPA-fallback patch: {result['stdout'].strip()}")

        # exllamav3's PyPI wheel omits the bundled calibration corpus, so
        # convert.py can't find conversion/standard_cal_data/c4.utf8. Fetch it
        # from the source repo into the installed package.
        self._upload_bytes(
            instance_id, self._CAL_DATA_FETCH.read_bytes(), "/tmp/fetch_cal_data.py"
        )
        result = self.run(instance_id, f"{py} /tmp/fetch_cal_data.py")
        if result["code"] != 0:
            logger.error(
                "calibration data fetch failed: "
                f"{result['stdout'].strip()} {result['stderr'][:1000]}"
            )
            return False
        logger.info(f"calibration data: {result['stdout'].strip()}")

        # Formatron is chronically broken against current pydantic in many base images,
        # and the exllamav3 top-level __init__ hard-imports FormatronFilter even for
        # quant-only workflows that never touch generation. Test whether the import
        # works; if not, neuter it with a stub so conversion still imports.
        probe_formatron = self.run(
            instance_id,
            f"{py} -c 'from formatron.formatter import FormatterBuilder' 2>&1 || echo __FORMATRON_BROKEN__",
        )
        if "__FORMATRON_BROKEN__" in probe_formatron["stdout"]:
            logger.warning("formatron import broken; stubbing FormatronFilter for quant-only use")
            formatron_shim = (
                "class FormatronFilter:\n"
                "    def __init__(self, *a, **kw):\n"
                "        raise RuntimeError('FormatronFilter stubbed out (formatron broken in env)')\n"
            )
            # Locate the installed formatron.py WITHOUT importing exllamav3.
            # Its __init__ hard-imports the broken FormatronFilter, so importing
            # it is exactly what fails here. find_spec resolves the path without
            # executing the package, and works for PyPI and editable installs.
            locate = self.run(
                instance_id,
                f"{py} -c \"import importlib.util as u, os; "
                "s = u.find_spec('exllamav3'); "
                "print(os.path.join(os.path.dirname(s.origin), 'generator', 'filter', 'formatron.py') "
                "if s and s.origin else '')\"",
            )
            lines = [ln for ln in locate["stdout"].strip().splitlines() if ln.strip()]
            remote_formatron = lines[-1] if lines else ""
            if not remote_formatron:
                logger.error("Could not locate exllamav3 formatron module to stub")
                return False
            self._upload_bytes(
                instance_id, formatron_shim.encode("utf-8"), remote_formatron
            )
            logger.info(f"Stubbed {remote_formatron}")

        logger.info("Health check...")
        result = self.run(
            instance_id,
            f"{py} -c \"import torch; print('[gpu]', torch.cuda.get_device_name(0)); "
            "import exllamav3; print('[ok] exllamav3 imported')\"",
        )
        if result["code"] != 0:
            logger.error(f"Health check failed: {result['stderr'][:2000]}")
            return False
        logger.info(f"Health check output:\n{result['stdout'].strip()}")

        # Mark bootstrapped so a re-run on the same pod is cheap.
        self.run(instance_id, f"touch {BOOTSTRAP_MARKER}", timeout=30)
        logger.info("Bootstrap complete")
        return True

    # Pipeline (fire-and-forget; progress via tail-log)

    # Single source of truth: the remote quant script lives at
    # backend/src/blockquant/remote/quant.py and is read at import time.
    # Pre-baked Docker images bake the same file at /opt/blockquant/quant.py
    # so we don't have to SFTP it on every run when using those.
    _REMOTE_QUANT_PATH = Path(__file__).resolve().parents[2] / "remote" / "quant.py"
    _BAKED_REMOTE_QUANT = "/opt/blockquant/quant.py"
    # Card renderer + template shipped next to quant.py so the in-pod script
    # can produce the polished README. parents[2] is the blockquant package;
    # parents[4] is the backend/ root that holds templates/.
    _PKG_DIR = Path(__file__).resolve().parents[2]
    _RUNNER_DIR = _PKG_DIR / "runner"
    _CARDS_PATH = _PKG_DIR / "cards.py"
    _WEIGHTS_PATH = _PKG_DIR / "weights.py"
    _TEMPLATE_PATH = Path(__file__).resolve().parents[4] / "templates" / "card_template.md"
    _FLASH_PATCH = Path(__file__).resolve().parents[5] / "docker" / "patch_flash_attn.py"
    _CAL_DATA_FETCH = Path(__file__).resolve().parents[5] / "docker" / "fetch_cal_data.py"

    @classmethod
    def _load_quant_script(cls) -> bytes:
        """Read the canonical remote quant script as bytes."""
        return cls._REMOTE_QUANT_PATH.read_bytes()

    def run_pipeline(
        self,
        instance_id: str,
        model_id: str,
        format: str,
        variants: list[str],
        hf_token: str = "",
        hf_org: str = "",
        head_bits: int | None = None,
        subfolder: str = "",
        sc: bool = False,
        donor_repo: str = "",
        vision_bits: int | None = None,
        cal_rows: int | None = None,
        cal_cols: int | None = None,
        keep_pod: bool = False,
        test_prompt: str | None = None,
        codebook: str = "mul1",
        sc_lite: bool = False,
        mtp_bits: float | None = None,
        ngram_bits: int | None = None,
        hq: int | None = None,
        draft_model: str = "",
        job_id: str = "",
        kl_eval: bool | None = None,
        kl_only_repos: list[str] | None = None,
        drafter_repo: str = "",
    ) -> dict:
        """Start the remote quant script in the background. Returns immediately.

        ``cal_rows``/``cal_cols`` override ExLlamaV3's calibration defaults
        (250 × 2048). Lower values trade quality for speed.
        ``codebook`` is the EXL3 trellis codebook (mcg, mul1 or 3inst).
        """
        # Reset any cached result from a prior call.
        self._last_result = None

        # Forward KL(fp16||quant) runs for every job by default -- the fp16 is
        # already on the pod, so it's just one extra forward pass (best-effort:
        # skips if the fp16 won't fit the GPU, e.g. a big MoE like Mixtral). Set
        # BLOCKQUANT_KL_EVAL=0 to turn it off globally. The launcher turns it
        # off for a conversion it has sent to a card too small for the fp16,
        # and runs it on a second pod (kl_only_repos) afterwards.
        if kl_eval is None:
            kl_eval = os.environ.get("BLOCKQUANT_KL_EVAL", "1").strip().lower() not in ("0", "false", "no", "")
        # Backfilling KL into existing sibling quants re-downloads each of them,
        # so that stays opt-in per base via BLOCKQUANT_KL_BACKFILL_MODELS.
        _bf_allow = {m.strip() for m in
                     os.environ.get("BLOCKQUANT_KL_BACKFILL_MODELS", "").split(",") if m.strip()}
        backfill_kl = model_id in _bf_allow

        # 1. Config JSON (keeps secrets out of command lines / logs).
        # pod_id + runpod_api_key + keep_pod arm the in-pod self-terminate
        # backstop after [done] for the case where the local controller dies.
        # See remote/quant.py:_arm_self_terminate_backstop.
        cfg: dict = {
            "model_id": model_id,
            "variants": list(variants),
            "hf_token": hf_token,
            "hf_org": hf_org,
            "head_bits": head_bits,
            "subfolder": subfolder or "",
            # Self-calibration, and the quant of this model it calibrates
            # through. quant.py refuses --sc without the donor.
            "sc": bool(sc),
            "donor_repo": donor_repo or "",
            "vision_bits": vision_bits,
            "sc_lite": bool(sc_lite),
            "mtp_bits": mtp_bits,
            "ngram_bits": ngram_bits,
            "hq": hq,
            "draft_model": draft_model or "",
            "job_id": job_id or "",
            "codebook": codebook,
            "pod_id": instance_id,
            "runpod_api_key": self.api_key,
            "keep_pod": bool(keep_pod),
            # Forward KL per new variant (default on); sibling backfill opt-in.
            "kl_eval": kl_eval,
            "backfill_kl": backfill_kl,
            "kl_only_repos": list(kl_only_repos or []),
            "drafter_repo": drafter_repo or "",
            # exllamav3's convert defaults to --devices 0, so without this the
            # extra cards on a multi-GPU pod sit idle and bill.
            "gpu_count": self.gpu_count,
        }
        if cal_rows is not None:
            cfg["cal_rows"] = int(cal_rows)
        if cal_cols is not None:
            cfg["cal_cols"] = int(cal_cols)
        if test_prompt:
            cfg["test_prompt"] = str(test_prompt)
        # 0600 + quant.py unlinks it right after parse: it holds the HF token + key.
        self._upload_bytes(instance_id, json.dumps(cfg).encode("utf-8"), "/root/bq-config.json", mode=0o600)

        # 2. Locate the remote quant script. On pre-baked images it lives
        # at /opt/blockquant/quant.py; otherwise we SFTP the canonical
        # source from `remote/quant.py`.
        # ALWAYS upload the current remote/quant.py, even on pre-baked images.
        # The baked copy can lag the repo (the image is rebuilt rarely), and a
        # stale quant.py silently loses fixes like the download heartbeat. The
        # script is a few KB, so re-uploading costs nothing. When a baked copy
        # exists we overwrite it in place so cards.py stays a sibling; otherwise
        # we drop it at /root. This way the image gives us fast deps while the
        # code is always canonical.
        check = self.run(
            instance_id,
            f"test -f {self._BAKED_REMOTE_QUANT} && echo BAKED || echo MISSING",
        )
        script_path = self._BAKED_REMOTE_QUANT if "BAKED" in check["stdout"] else REMOTE_SCRIPT
        self._upload_bytes(instance_id, self._load_quant_script(), script_path)
        self.run(instance_id, f"chmod +x {script_path}")
        logger.info(f"Uploaded current quant script to {script_path}")

        # Ship the card renderer + template next to the script (idempotent;
        # gives even pre-baked pods the current card without an image rebuild).
        script_dir = os.path.dirname(script_path)
        # Not optional like the card: quant.py picks its download with it.
        self._upload_bytes(instance_id, self._WEIGHTS_PATH.read_bytes(), f"{script_dir}/weights.py")
        try:
            self._upload_bytes(instance_id, self._CARDS_PATH.read_bytes(),
                               f"{script_dir}/cards.py")
            self._upload_bytes(instance_id, self._TEMPLATE_PATH.read_bytes(),
                               f"{script_dir}/card_template.md")
        except Exception as exc:
            logger.warning(f"Could not ship card renderer to pod: {exc}")

        # Stage blockquant/ and blockquant/runner/ next to the thin quant.py shim.
        self.run(instance_id, f"mkdir -p {script_dir}/blockquant/runner")
        for fname in ("__init__.py", "cards.py", "weights.py"):
            src = self._PKG_DIR / fname
            if src.is_file():
                self._upload_bytes(instance_id, src.read_bytes(), f"{script_dir}/blockquant/{fname}")
        if self._TEMPLATE_PATH.is_file():
            try:
                self._upload_bytes(
                    instance_id,
                    self._TEMPLATE_PATH.read_bytes(),
                    f"{script_dir}/blockquant/card_template.md",
                )
            except Exception as exc:
                logger.warning(f"Could not ship blockquant card template to pod: {exc}")
        if self._RUNNER_DIR.is_dir():
            for py_file in sorted(self._RUNNER_DIR.glob("*.py")):
                self._upload_bytes(
                    instance_id,
                    py_file.read_bytes(),
                    f"{script_dir}/blockquant/runner/{py_file.name}",
                )

        # 3. Fire-and-forget. setsid so the process survives our SSH channel.
        # Under the runner, so a kill from outside still says how it ended.
        self._upload_bytes(instance_id, RUNNER.encode(), REMOTE_RUNNER)
        launch_cmd = (
            f"rm -f {REMOTE_RESULT} {REMOTE_LOG} && "
            f"nohup setsid sh {REMOTE_RUNNER} {self._remote_py} -X faulthandler {script_path} "
            f"> {REMOTE_LOG} 2>&1 < /dev/null & echo $!"
        )
        # Detached: a normal run() here blocks on recv_exit_status until the
        # backgrounded process releases the channel (minutes), freezing the
        # progress poll. run_detached returns as soon as the pid is echoed.
        result = self.run_detached(instance_id, launch_cmd)
        logger.info(f"Remote pipeline started on {instance_id} (pid={result['stdout'].strip() or '?'})")
        return {"status": "started"}

    # Progress markers worth streaming to the controller/embed. Everything else
    # in the log (exllamav3's per-submodule "Quantized: ...experts.N..." flood,
    # hundreds of lines per MoE layer) is dropped so it can't drown the clean
    # [progress] heartbeat or overwhelm the controller->bot stream, which left
    # the embed frozen on a 35B MoE. The [progress] line already carries the
    # quantize stage + percent, so we don't need the per-layer flood.
    # Every phase that can run for minutes has to be in here, and not only so
    # the embed moves: poll_remote's stall clock is driven by this string
    # changing. A phase whose lines are all filtered out looks identical to a
    # hung pod, so the controller terminates a healthy one at stall_timeout.
    # Self-calibration is four such stages and the longest part of an SC job.
    _PROGRESS_MARKERS = (
        r"\[download\]|\[progress\]|\[quantize\]|\[upload\]|\[done\]|"
        r"\[sc\]|\[kl\]|\[backfill\]|\[card\]|\[fatal\]|\[drafter\]|"
        r"\[sample\]|\[exit\]|\[joberror\]|\[checkpoint\]|"
        r"Bootstrap complete|Pod ID|ERROR|Traceback|self-terminate"
    )

    def get_progress(self, instance_id: str, lines: int = 15, raw: bool = False) -> str:
        """Return recent progress-marker lines from the remote log.

        By default the log is filtered to the meaningful markers (see
        _PROGRESS_MARKERS) so the MoE per-submodule flood can't bury the
        heartbeat. Pass ``raw=True`` (and a larger ``lines``) for a final drain
        after the run to capture the full unfiltered tail.
        """
        if raw:
            cmd = f"tail -n {int(lines)} {REMOTE_LOG} 2>/dev/null || echo NO_LOG"
        else:
            cmd = (
                f"grep -aE '{self._PROGRESS_MARKERS}' {REMOTE_LOG} 2>/dev/null "
                f"| tail -n {int(lines)} || echo NO_LOG"
            )
        result = self.run(instance_id, cmd, timeout=30)
        return result["stdout"]

    def is_pipeline_running(self, instance_id: str) -> bool:
        """True while the remote quant.py process is alive."""
        # Match BOTH launch paths. run_pipeline runs the baked copy at
        # /opt/blockquant/quant.py whenever the image has one (which every
        # current image does) and only falls back to REMOTE_SCRIPT on a
        # bootstrap pod, so probing REMOTE_SCRIPT alone never matched a real
        # run. That was invisible while the pattern self-matched its own probe
        # and always said "running"; once the self-match was fixed it inverted
        # into "done" on the first two polls, so the controller declared every
        # baked run finished ~30s in, found no result file, and killed the pod.
        #
        # Bracketing the first char is what stops the self-match: as a regex
        # "[/]opt/..." matches "/opt/..." but not the literal "[/]opt/..." in
        # the probe's own bash -c command line.
        pats = "|".join(f"[{p[0]}]{p[1:]}" for p in (self._BAKED_REMOTE_QUANT, REMOTE_SCRIPT))
        # No pgrep (a lean image without procps) must not read as "finished":
        # fail closed to running and let stall_timeout/max_runtime bound the run,
        # the same way poll_remote treats an SSH error.
        result = self.run(
            instance_id,
            f"command -v pgrep >/dev/null 2>&1 || {{ echo running; exit 0; }}; "
            f"pgrep -f '{pats}' >/dev/null && echo running || echo done",
            timeout=30,
        )
        return result["stdout"].strip() == "running"

    def get_result(self) -> dict | None:
        """Return the parsed /root/bq-result.json from the most recent run."""
        if self._last_result is not None:
            return self._last_result
        if self._pod_id is None:
            return None
        try:
            fetched = self.run(
                self._pod_id,
                f"cat {REMOTE_RESULT} 2>/dev/null || echo ''",
                timeout=60,
            )
            raw = fetched["stdout"].strip()
            if not raw:
                return None
            self._last_result = json.loads(raw)
            return self._last_result
        except Exception as e:
            logger.warning(f"get_result() failed: {e}")
            return None

    def sync_outputs(self, instance_id: str, local_dir: Path, remote_rel_path: str = "") -> list[Path]:
        # The remote script uploads directly to HuggingFace; nothing to sync.
        logger.info("RunPod: outputs uploaded to HF by remote script, skipping local sync")
        return []

    # Cost (dynamic via SDK with hardcoded fallback)

    def _lookup_live_price(self) -> float | None:
        """Live-fetch the price for self.gpu_type. Cached per instance."""
        if self._gpu_price_cache is not None:
            return self._gpu_price_cache.get(self.gpu_type)
        rp = _ensure_runpod()
        self._gpu_price_cache = {}
        try:
            price = lookup_live_price(rp, self.api_key, self.gpu_type, self.cloud_type)
            if price is not None:
                self._gpu_price_cache[self.gpu_type] = price
                return price
        except Exception as e:
            logger.debug(f"Live GPU price lookup failed ({e}); using static table")
        return None

    def get_cost_per_hour(self) -> float:
        """$/hr for the whole pod, i.e. the card's rate times gpu_count. The
        price lookups are all per-card; handing that figure to a cost estimate
        or a price cap would understate a multi-GPU pod by exactly gpu_count,
        which is how you rent an 8x H100 while believing you capped at one."""
        live = self._lookup_live_price()
        rate = live if live is not None else static_price(self.gpu_type)
        return rate * self.gpu_count

    def max_gpu_count(self) -> int | None:
        """How many of self.gpu_type RunPod will put in one pod, or None if the
        lookup fails (caller should then just try the create)."""
        rp = _ensure_runpod()
        try:
            return lookup_max_gpu_count(rp, self.api_key, self.gpu_type)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"maxGpuCount lookup failed ({e}); letting the create decide")
            return None
