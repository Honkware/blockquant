"""Private Hugging Face dataset checkpointing for preemption-resumable runs."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from blockquant.runner.config import emit_event, normalize_checkpoint_prefix

MANIFEST_FILENAME = "checkpoint_manifest.json"
STATE_FILENAME = "state.json"
_EXCLUDED_SUFFIXES = (".tmp", ".part", ".lock")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_rel_path(rel_path: str, target_root: Path) -> Path:
    if not rel_path or "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise ValueError(f"Unsafe checkpoint relative path: {rel_path!r}")
    parts = rel_path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsafe checkpoint relative path: {rel_path!r}")
    root_resolved = target_root.resolve()
    dest = (root_resolved / rel_path).resolve()
    try:
        dest.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Checkpoint path escapes target directory: {rel_path!r}") from exc
    return dest


def _validate_json_file(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    name = path.name
    if name == "measure.json":
        if not isinstance(data, dict) or ("results" in data and not isinstance(data["results"], list)):
            raise ValueError("measure.json missing valid results list")
        return
    if name == "trace.json":
        if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
            raise ValueError("trace.json missing valid rows list")
        return
    if name == "rfn.json":
        if isinstance(data, list):
            return
        if isinstance(data, dict) and ("results" in data or "tensors" in data):
            return
        raise ValueError("rfn.json has unexpected structure")
    if not isinstance(data, (dict, list)):
        raise ValueError(f"{name} is not a JSON object or array")


def _validate_safetensors_file(path: Path) -> None:
    size = path.stat().st_size
    if size < 8:
        raise ValueError(f"{path.name} is truncated (< 8 bytes)")
    with open(path, "rb") as fh:
        hdr_len = int.from_bytes(fh.read(8), "little")
        if hdr_len <= 0 or hdr_len > size - 8:
            raise ValueError(f"{path.name} has invalid safetensors header length {hdr_len}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"{path.name} safetensors header is not a JSON object")
    data_len = size - 8 - hdr_len
    for key, entry in hdr.items():
        if key == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"{path.name} safetensors entry {key!r} is not an object")
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
            raise ValueError(f"{path.name} safetensors entry {key!r} has invalid data_offsets")
        start, end = offsets
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or start > end
            or end > data_len
        ):
            raise ValueError(
                f"{path.name} safetensors entry {key!r} data_offsets {offsets!r} out of bounds (data_len={data_len})"
            )


def _is_not_found_error(exc: Exception) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    name = type(exc).__name__
    if name in ("EntryNotFoundError", "RepositoryNotFoundError", "RemoteEntryNotFoundError"):
        return True
    resp = getattr(exc, "response", None)
    if getattr(resp, "status_code", None) == 404:
        return True
    return "404" in str(exc)


def _variant_subdir(variant: str) -> str:
    try:
        return f"work-{float(variant)}"
    except (TypeError, ValueError):
        clean = str(variant).strip().replace("/", "_")
        return f"work-{clean}"


class CheckpointManager:
    """Incrementally syncs and restores runner checkpoints in a private HF dataset repo."""

    def __init__(
        self,
        api: Any,
        repo_id: str,
        prefix: str,
        *,
        token: str | None = None,
        min_interval_s: float = 120.0,
        events_path: Path | None = None,
        download_fn: Callable[[str], str | Path] | None = None,
        _now: Callable[[], float] = time.monotonic,
    ) -> None:
        self.api = api
        self.repo_id = repo_id.strip()
        self.prefix = normalize_checkpoint_prefix(prefix)
        if not self.prefix:
            raise ValueError("checkpoint prefix must be non-empty")
        self._token = token if token is not None else getattr(api, "token", None)
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._events_path = events_path
        self._download_fn = download_fn
        self._now = _now

        self._lock = threading.Lock()
        self._repo_ensured = False
        self._synced_state: dict[str, tuple[int, int]] = {}
        self._last_sync_at: dict[str, float] = {}
        self._published_variants: dict[str, dict[str, Any]] = {}

    def _remote_path(self, *parts: str) -> str:
        cleaned = [self.prefix] + [p.strip("/") for p in parts if p and p.strip("/")]
        return "/".join(cleaned)

    def _ensure_repo(self) -> None:
        if self._repo_ensured:
            return
        self.api.create_repo(
            repo_id=self.repo_id,
            repo_type="dataset",
            private=True,
            exist_ok=True,
        )
        self._repo_ensured = True

    def _download_file(self, path_in_repo: str) -> Path:
        if self._download_fn is not None:
            return Path(self._download_fn(path_in_repo))
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(
            repo_id=self.repo_id,
            filename=path_in_repo,
            repo_type="dataset",
            token=self._token or None,
        )
        return Path(local)

    def _iter_sync_files(self, local_dir: Path) -> list[tuple[str, Path]]:
        files: list[tuple[str, Path]] = []
        if not local_dir.is_dir():
            return files
        for p in sorted(local_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.name.startswith(".") or p.name == MANIFEST_FILENAME:
                continue
            if p.name.endswith(_EXCLUDED_SUFFIXES):
                continue
            rel = p.relative_to(local_dir).as_posix()
            if any(part.startswith(".") for part in rel.split("/")):
                continue
            files.append((rel, p))
        return files

    def _sync_dir(
        self,
        local_dir: Path,
        subdir: str,
        *,
        manifest_meta: dict[str, Any],
        force: bool = False,
    ) -> bool:
        with self._lock:
            now = self._now()
            last = self._last_sync_at.get(subdir)
            if not force and last is not None and (now - last) < self._min_interval_s:
                return False

            candidates = self._iter_sync_files(local_dir)
            if not candidates:
                return False

            try:
                self._ensure_repo()
                manifest_files: dict[str, dict[str, Any]] = {}
                uploaded = 0
                for rel, path in candidates:
                    st = path.stat()
                    sig = (st.st_size, st.st_mtime_ns)
                    remote_rel = self._remote_path(subdir, rel)
                    digest = _sha256_file(path)
                    manifest_files[rel] = {"size": st.st_size, "sha256": digest}
                    if self._synced_state.get(remote_rel) == sig:
                        continue
                    self.api.upload_file(
                        path_or_fileobj=str(path),
                        path_in_repo=remote_rel,
                        repo_id=self.repo_id,
                        repo_type="dataset",
                        commit_message=f"checkpoint {self.prefix}/{subdir}: {rel}",
                    )
                    self._synced_state[remote_rel] = sig
                    uploaded += 1

                if uploaded == 0 and last is not None and not force:
                    return False

                manifest = {
                    "schema": 1,
                    "updated_at": time.time(),
                    **manifest_meta,
                    "files": manifest_files,
                }
                manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
                self.api.upload_file(
                    path_or_fileobj=manifest_bytes,
                    path_in_repo=self._remote_path(subdir, MANIFEST_FILENAME),
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    commit_message=f"checkpoint manifest {self.prefix}/{subdir}",
                )
                self._last_sync_at[subdir] = self._now()
                emit_event(
                    "checkpoint_sync",
                    subdir,
                    msg=f"synced {uploaded} file(s) ({len(manifest_files)} total)",
                    extra={"repo_id": self.repo_id, "prefix": self.prefix, "uploaded": uploaded},
                    events_path=self._events_path,
                )
                return True
            except Exception as exc:
                print(
                    f"[checkpoint] WARN sync failed for {subdir} ({type(exc).__name__}: {exc})",
                    flush=True,
                )
                return False

    def _restore_dir(
        self,
        target_dir: Path,
        subdir: str,
        *,
        expected_model_id: str,
        expected_variant: str | None = None,
        expected_base_revision: str = "",
    ) -> bool:
        manifest_remote = self._remote_path(subdir, MANIFEST_FILENAME)
        try:
            manifest_local = self._download_file(manifest_remote)
        except Exception as exc:
            if _is_not_found_error(exc):
                return False
            print(
                f"[checkpoint] WARN manifest fetch failed for {subdir} ({type(exc).__name__}: {exc})",
                flush=True,
            )
            return False

        stage_dir = Path(tempfile.mkdtemp(prefix="bq-ckpt-restore-"))
        try:
            manifest = json.loads(manifest_local.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("checkpoint manifest is not a JSON object")
            if expected_model_id and manifest.get("model_id") != expected_model_id:
                raise ValueError(
                    f"model_id mismatch ({manifest.get('model_id')!r} != {expected_model_id!r})"
                )
            if expected_variant is not None and str(manifest.get("variant")) != str(expected_variant):
                raise ValueError(
                    f"variant mismatch ({manifest.get('variant')!r} != {expected_variant!r})"
                )
            m_rev = str(manifest.get("base_revision") or "")
            if expected_base_revision and m_rev and m_rev != expected_base_revision:
                raise ValueError(f"base_revision mismatch ({m_rev!r} != {expected_base_revision!r})")

            files = manifest.get("files")
            if not isinstance(files, dict) or not files:
                raise ValueError("checkpoint manifest has no files")

            for rel, meta in files.items():
                if not isinstance(meta, dict):
                    raise ValueError(f"invalid file entry for {rel!r}")
                staged_dest = _validate_rel_path(str(rel), stage_dir)
                _validate_rel_path(str(rel), target_dir)
                staged_dest.parent.mkdir(parents=True, exist_ok=True)
                remote_rel = self._remote_path(subdir, str(rel))
                downloaded = self._download_file(remote_rel)
                shutil.copyfile(downloaded, staged_dest)

                exp_size = meta.get("size")
                if exp_size is not None and staged_dest.stat().st_size != int(exp_size):
                    raise ValueError(
                        f"size mismatch for {rel}: got {staged_dest.stat().st_size}, expected {exp_size}"
                    )
                exp_sha = meta.get("sha256")
                if exp_sha and _sha256_file(staged_dest) != str(exp_sha):
                    raise ValueError(f"sha256 mismatch for {rel}")
                if staged_dest.suffix == ".json":
                    _validate_json_file(staged_dest)
                elif staged_dest.suffix == ".safetensors":
                    _validate_safetensors_file(staged_dest)

            shutil.rmtree(target_dir, ignore_errors=True)
            target_dir.mkdir(parents=True, exist_ok=True)
            with self._lock:
                for rel in files:
                    src = stage_dir / str(rel)
                    dst = target_dir / str(rel)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    st = dst.stat()
                    self._synced_state[self._remote_path(subdir, str(rel))] = (st.st_size, st.st_mtime_ns)
                self._last_sync_at[subdir] = self._now()

            print(
                f"[checkpoint] restored {len(files)} file(s) for {subdir} from {self.repo_id}",
                flush=True,
            )
            emit_event(
                "checkpoint_restore",
                subdir,
                msg=f"restored {len(files)} file(s)",
                extra={"repo_id": self.repo_id, "prefix": self.prefix, "files": len(files)},
                events_path=self._events_path,
            )
            return True
        except Exception as exc:
            shutil.rmtree(target_dir, ignore_errors=True)
            print(
                f"[checkpoint] corrupt checkpoint for {subdir} ({exc}); wiped local dir and restarting from scratch",
                flush=True,
            )
            emit_event(
                "checkpoint_corrupt",
                subdir,
                msg=str(exc),
                extra={"repo_id": self.repo_id, "prefix": self.prefix},
                events_path=self._events_path,
            )
            return False
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def sync_work_dir(
        self,
        variant: str,
        work_dir: Path,
        *,
        model_id: str,
        base_revision: str = "",
        layer: int | None = None,
        force: bool = False,
    ) -> bool:
        subdir = _variant_subdir(variant)
        return self._sync_dir(
            work_dir,
            subdir,
            manifest_meta={
                "kind": "work_dir",
                "model_id": model_id,
                "variant": str(variant),
                "base_revision": base_revision or "",
                "layer": layer,
            },
            force=force,
        )

    def restore_work_dir(
        self,
        variant: str,
        work_dir: Path,
        *,
        model_id: str,
        base_revision: str = "",
    ) -> bool:
        subdir = _variant_subdir(variant)
        return self._restore_dir(
            work_dir,
            subdir,
            expected_model_id=model_id,
            expected_variant=str(variant),
            expected_base_revision=base_revision,
        )

    def sync_selfcal(
        self,
        sc_work: Path,
        *,
        model_id: str,
        base_revision: str = "",
        stage: str = "",
        force: bool = False,
    ) -> bool:
        return self._sync_dir(
            sc_work,
            "selfcal",
            manifest_meta={
                "kind": "selfcal",
                "model_id": model_id,
                "base_revision": base_revision or "",
                "stage": stage,
            },
            force=force,
        )

    def restore_selfcal(
        self,
        sc_work: Path,
        *,
        model_id: str,
        base_revision: str = "",
    ) -> bool:
        return self._restore_dir(
            sc_work,
            "selfcal",
            expected_model_id=model_id,
            expected_base_revision=base_revision,
        )

    def restore_job_state(
        self,
        *,
        model_id: str,
        base_revision: str = "",
    ) -> dict[str, dict[str, Any]]:
        remote = self._remote_path(STATE_FILENAME)
        try:
            local = self._download_file(remote)
        except Exception as exc:
            if not _is_not_found_error(exc):
                print(
                    f"[checkpoint] WARN state fetch failed ({type(exc).__name__}: {exc})",
                    flush=True,
                )
            return {}
        try:
            data = json.loads(local.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {}
            if model_id and data.get("model_id") != model_id:
                return {}
            st_rev = str(data.get("base_revision") or "")
            if base_revision and st_rev and st_rev != base_revision:
                return {}
            completed = data.get("completed_outputs")
            if not isinstance(completed, list):
                return {}
            by_variant: dict[str, dict[str, Any]] = {}
            for rec in completed:
                if isinstance(rec, dict) and rec.get("variant") and rec.get("hf_repo_id"):
                    by_variant[str(rec["variant"])] = dict(rec)
            with self._lock:
                self._published_variants.update(by_variant)
            return by_variant
        except Exception as exc:
            print(f"[checkpoint] WARN corrupt state.json ignored ({exc})", flush=True)
            return {}

    def record_published_variant(
        self,
        rec: dict[str, Any],
        *,
        model_id: str,
        base_revision: str = "",
    ) -> bool:
        variant = str(rec.get("variant") or "")
        if not variant or not rec.get("hf_repo_id"):
            return False
        with self._lock:
            self._published_variants[variant] = dict(rec)
            payload = {
                "schema": 1,
                "model_id": model_id,
                "base_revision": base_revision or "",
                "updated_at": time.time(),
                "completed_outputs": list(self._published_variants.values()),
            }
            try:
                self._ensure_repo()
                self.api.upload_file(
                    path_or_fileobj=json.dumps(payload, indent=2, default=str).encode("utf-8"),
                    path_in_repo=self._remote_path(STATE_FILENAME),
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    commit_message=f"checkpoint state {self.prefix}: published {variant}",
                )
                return True
            except Exception as exc:
                print(
                    f"[checkpoint] WARN could not record state.json ({type(exc).__name__}: {exc})",
                    flush=True,
                )
                return False

    def prune(self) -> bool:
        """Delete all checkpoint files under this job's prefix after verified publish."""
        with self._lock:
            clean_prefix = normalize_checkpoint_prefix(self.prefix)
            if not clean_prefix:
                return False
            try:
                delete_folder = getattr(self.api, "delete_folder", None)
                if callable(delete_folder):
                    delete_folder(
                        path_in_repo=clean_prefix,
                        repo_id=self.repo_id,
                        repo_type="dataset",
                        commit_message=f"prune checkpoint {clean_prefix} after verified publish",
                    )
                else:
                    files = self.api.list_repo_files(repo_id=self.repo_id, repo_type="dataset")
                    prefix_slash = clean_prefix + "/"
                    for path in files:
                        if path == clean_prefix or path.startswith(prefix_slash):
                            self.api.delete_file(
                                path_in_repo=path,
                                repo_id=self.repo_id,
                                repo_type="dataset",
                                commit_message=f"prune checkpoint {clean_prefix}",
                            )
                print(f"[checkpoint] pruned {self.repo_id}/{clean_prefix}", flush=True)
                emit_event(
                    "checkpoint_prune",
                    "cleanup",
                    msg=f"pruned {clean_prefix}",
                    extra={"repo_id": self.repo_id, "prefix": clean_prefix},
                    events_path=self._events_path,
                )
                return True
            except Exception as exc:
                if _is_not_found_error(exc):
                    return True
                print(
                    f"[checkpoint] WARN prune failed for {clean_prefix} ({type(exc).__name__}: {exc})",
                    flush=True,
                )
                return False


class CheckpointSync:
    """High-level checkpoint sync facade over a private HF dataset prefix."""

    def __init__(
        self,
        *,
        repo_id: str,
        prefix: str,
        token: str | None = None,
        api: Any = None,
        events_path: Path | None = None,
        download_fn: Callable[[str], str | Path] | None = None,
    ) -> None:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token or None)
        self._manager = CheckpointManager(
            api=api,
            repo_id=repo_id,
            prefix=prefix,
            token=token,
            min_interval_s=0.0,
            events_path=events_path,
            download_fn=download_fn,
        )
        self.repo_id = self._manager.repo_id
        self.prefix = self._manager.prefix

    def push(
        self,
        local_dir: Path | str,
        *,
        stage: str = "convert",
        force: bool = True,
    ) -> bool:
        return self._manager._sync_dir(
            Path(local_dir),
            "",
            manifest_meta={"kind": stage, "stage": stage},
            force=force,
        )

    def pull(
        self,
        target_dir: Path | str,
        *,
        expected_model_id: str = "",
    ) -> bool:
        return self._manager._restore_dir(
            Path(target_dir),
            "",
            expected_model_id=expected_model_id,
        )

    def prune(self) -> bool:
        return self._manager.prune()
