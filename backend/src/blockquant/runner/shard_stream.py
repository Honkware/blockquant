"""On-demand safetensors shard streaming and compile-time disk compaction."""
from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import json
import math
import os
import shutil
import threading
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

MANIFEST_FILENAME = "shard_stream_manifest.json"
MAX_HEADER_SIZE = 100 * 1024 * 1024
DEFAULT_INITIAL_CHUNK = 65536
DEFAULT_RESERVE_GB = 15.0

_DTYPE_SIZES: dict[str, int] = {
    "I32": 4,
    "I64": 8,
    "I8": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U8": 1,
}


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _apply_name_fixes(header: dict[str, Any], tensor_name_fixes: dict[str, str] | None) -> dict[str, Any]:
    if not tensor_name_fixes:
        return dict(header)
    out = dict(header)
    renames: list[tuple[str, str, Any]] = []
    for k, v in out.items():
        if k in ("__metadata__", "_header_offset"):
            continue
        for old_suffix, new_suffix in tensor_name_fixes.items():
            if k.endswith(old_suffix):
                renames.append((k, k[: -len(old_suffix)] + new_suffix, v))
    for old_k, new_k, val in renames:
        del out[old_k]
        out[new_k] = val
    return out


def parse_safetensors_header_bytes(
    raw_prefix: bytes,
    file_size: int,
    filename: str = "<remote>",
    tensor_name_fixes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate and parse a safetensors header from its leading bytes."""
    if file_size < 8 or len(raw_prefix) < 8:
        raise ValueError(f"{filename} is too small to be a safetensors file")

    header_size = int.from_bytes(raw_prefix[:8], "little")
    if not 0 < header_size <= MAX_HEADER_SIZE:
        raise ValueError(
            f"Invalid safetensors header size in {filename}: {header_size} (must be 1..{MAX_HEADER_SIZE})"
        )
    data_offset = 8 + header_size
    if data_offset > file_size:
        raise ValueError(
            f"Truncated safetensors header in {filename}: header claims {header_size} bytes, "
            f"file is {file_size} bytes"
        )
    if len(raw_prefix) < data_offset:
        raise ValueError(
            f"Truncated safetensors header in {filename}: wanted {header_size} bytes, "
            f"got {max(0, len(raw_prefix) - 8)}"
        )

    header = json.loads(raw_prefix[8:data_offset].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header in {filename}: not a JSON object")

    metadata = header.get("__metadata__")
    if metadata is not None and not (
        isinstance(metadata, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())
    ):
        raise ValueError(f"Invalid __metadata__ in {filename}: must be a string -> string map")

    for key, entry in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid entry for {key} in {filename}: must be a JSON object")
        shape = entry.get("shape")
        if not (isinstance(shape, list) and all(_is_plain_int(s) and s >= 0 for s in shape)):
            raise ValueError(f"Invalid shape for {key} in {filename}: {shape}")
        offsets = entry.get("data_offsets")
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(_is_plain_int(o) for o in offsets)):
            raise ValueError(f"Invalid data_offsets for {key} in {filename}: {offsets}")
        beg, end = offsets
        if not 0 <= beg <= end:
            raise ValueError(f"Invalid data_offsets for {key} in {filename}: {offsets}")
        if data_offset + end > file_size:
            raise ValueError(
                f"Tensor {key} in {filename} extends past end of file: needs "
                f"{data_offset + end} bytes, file is {file_size} bytes"
            )
        esize = _DTYPE_SIZES.get(str(entry.get("dtype") or ""))
        if esize is not None:
            expected = math.prod(shape) * esize
            if end - beg != expected:
                raise ValueError(
                    f"Size mismatch for {key} in {filename}: data_offsets span {end - beg} bytes, "
                    f"shape {shape} of {entry['dtype']} is {expected} bytes"
                )

    out = _apply_name_fixes(header, tensor_name_fixes)
    out["_header_offset"] = data_offset
    return out


def _http_range_get(url: str, start: int, end: int, token: str = "", timeout_s: float = 60.0) -> bytes:
    """Fetch inclusive byte range [start, end], dropping Authorization on cross-host redirects."""
    import requests

    orig_host = urlparse(url).netloc
    cur_url = url
    session = requests.Session()
    try:
        for _ in range(10):
            headers = {"Range": f"bytes={start}-{end}"}
            if token and urlparse(cur_url).netloc == orig_host:
                headers["Authorization"] = f"Bearer {token}"
            resp = session.get(cur_url, headers=headers, allow_redirects=False, timeout=timeout_s)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                if not loc:
                    resp.raise_for_status()
                cur_url = requests.compat.urljoin(cur_url, loc)
                continue
            resp.raise_for_status()
            data = resp.content
            if resp.status_code == 200 and (start > 0 or len(data) > end - start + 1):
                return data[start : end + 1]
            return data
        raise RuntimeError(f"Too many redirects fetching {url}")
    finally:
        session.close()


def fetch_remote_safetensors_header(
    url: str,
    *,
    file_size: int,
    token: str = "",
    initial_chunk: int = DEFAULT_INITIAL_CHUNK,
    fetch_range_fn=None,
) -> dict[str, Any]:
    """Fetch and validate a remote safetensors header via 1–2 HTTP Range requests."""
    if file_size < 8:
        raise ValueError(f"{url} is too small to be a safetensors file ({file_size} bytes)")
    range_fn = fetch_range_fn or (lambda u, s, e: _http_range_get(u, s, e, token=token))
    first_end = min(max(8, int(initial_chunk)), int(file_size)) - 1
    buf = range_fn(url, 0, first_end)
    if len(buf) < 8:
        raise ValueError(f"Truncated safetensors header prefix from {url}: got {len(buf)} bytes")
    header_size = int.from_bytes(buf[:8], "little")
    if not 0 < header_size <= MAX_HEADER_SIZE:
        raise ValueError(f"Invalid safetensors header size in {url}: {header_size}")
    need_total = 8 + header_size
    if need_total > file_size:
        raise ValueError(
            f"Truncated safetensors header in {url}: claims {header_size} bytes, file is {file_size}"
        )
    if need_total > len(buf):
        buf = buf + range_fn(url, len(buf), need_total - 1)
    return parse_safetensors_header_bytes(buf, file_size, url)


def _read_local_safetensors_header(path: Path) -> dict[str, Any]:
    file_size = path.stat().st_size
    with open(path, "rb") as fh:
        prefix = fh.read(8)
        if len(prefix) < 8:
            raise ValueError(f"{path} is too small to be a safetensors file")
        header_size = int.from_bytes(prefix, "little")
        if not 0 < header_size <= MAX_HEADER_SIZE or 8 + header_size > file_size:
            raise ValueError(f"Invalid safetensors header size in {path}: {header_size}")
        body = fh.read(header_size)
    return parse_safetensors_header_bytes(prefix + body, file_size, str(path))


def hf_resolve_url(model_id: str, repo_path: str, revision: str | None = None) -> str:
    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    rev = quote((revision or "main").strip() or "main", safe="")
    clean_path = quote(repo_path.lstrip("/"), safe="/")
    return f"{endpoint}/{model_id}/resolve/{rev}/{clean_path}"


def prepare_streaming_manifest(
    *,
    model_id: str,
    revision: str | None,
    subfolder: str,
    hf_token: str,
    model_dir: Path,
    manifest_path: Path,
    cache_dir: Path,
    shard_files: list[tuple[str, int]],
    fetch_header_fn=None,
) -> Path:
    """Fetch headers for all source safetensors shards and atomically write a streaming manifest."""
    resolved_model_dir = model_dir / subfolder if subfolder else model_dir
    resolved_model_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_shards = sorted(((str(p), int(sz)) for p, sz in shard_files), key=lambda x: x[0])

    def _load_one(item: tuple[str, int]) -> dict[str, Any]:
        repo_path, size_bytes = item
        local_path = (cache_dir / repo_path).resolve()
        url = hf_resolve_url(model_id, repo_path, revision)
        if local_path.is_file() and (size_bytes <= 0 or local_path.stat().st_size == size_bytes):
            hdr = _read_local_safetensors_header(local_path)
            size_actual = local_path.stat().st_size
        elif fetch_header_fn is not None:
            hdr = fetch_header_fn(repo_path, url, size_bytes)
            size_actual = size_bytes
        else:
            hdr = fetch_remote_safetensors_header(url, file_size=size_bytes, token=hf_token)
            size_actual = size_bytes
        return {
            "repo_path": repo_path,
            "local_path": str(local_path),
            "size_bytes": int(size_actual),
            "header": hdr,
        }

    shards: list[dict[str, Any]]
    if len(sorted_shards) <= 1:
        shards = [_load_one(item) for item in sorted_shards]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(sorted_shards))) as pool:
            shards = list(pool.map(_load_one, sorted_shards))

    payload = {
        "schema": 1,
        "model_id": model_id,
        "revision": revision or "main",
        "subfolder": subfolder,
        "model_dir_real": os.path.realpath(str(resolved_model_dir)),
        "cache_dir": os.path.realpath(str(cache_dir)),
        "shards": shards,
    }
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest_path


class StreamingShardCache:
    """Adaptive spare-disk cache with scan-resistant MRU eviction and 1-shard-ahead prefetch."""

    def __init__(
        self,
        manifest: dict[str, Any],
        *,
        hf_token: str = "",
        reserve_gb: float = DEFAULT_RESERVE_GB,
        download_fn=None,
        disk_free_fn=None,
        enable_prefetch: bool = True,
    ) -> None:
        self.model_id = str(manifest["model_id"])
        self.revision = str(manifest.get("revision") or "main")
        self.model_dir_real = os.path.realpath(str(manifest["model_dir_real"]))
        self.cache_dir = Path(str(manifest["cache_dir"]))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hf_token = hf_token
        self._reserve_bytes = max(0, int(float(reserve_gb) * (1024**3)))
        self._download_fn = download_fn
        self._disk_free_fn = disk_free_fn
        self._enable_prefetch = bool(enable_prefetch)

        self._lock = threading.RLock()
        self.shard_order: list[str] = []
        self.shard_index: dict[str, int] = {}
        self._shards: dict[str, dict[str, Any]] = {}
        self._present: dict[str, int] = {}
        self._pinned: dict[str, int] = {}
        self._inflight: dict[str, threading.Event] = {}
        self._inflight_err: dict[str, Exception] = {}
        self._prefetch_executor = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="bq-prefetch")
            if self._enable_prefetch
            else None
        )
        self._closed = False
        self.stats: dict[str, int] = {
            "hits": 0,
            "downloads": 0,
            "evictions": 0,
            "prefetches": 0,
        }

        for idx, shard in enumerate(manifest.get("shards") or []):
            local_path = os.path.realpath(str(shard["local_path"]))
            entry = {
                "repo_path": str(shard["repo_path"]),
                "local_path": local_path,
                "size_bytes": int(shard.get("size_bytes") or 0),
                "header": dict(shard["header"]),
            }
            self.shard_order.append(local_path)
            self.shard_index[local_path] = idx
            self._shards[local_path] = entry
            if os.path.isfile(local_path):
                try:
                    actual = os.path.getsize(local_path)
                except OSError:
                    actual = 0
                if entry["size_bytes"] <= 0 or actual == entry["size_bytes"]:
                    self._present[local_path] = actual or entry["size_bytes"]

    @classmethod
    def from_manifest(cls, manifest_path: Path | str, **kwargs: Any) -> StreamingShardCache:
        data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        return cls(data, **kwargs)

    def build_headers(
        self, tensor_name_fixes: dict[str, str] | None = None
    ) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, str]]:
        """Return (tensor_files, file_headers, tensor_file_map) matching SafetensorsCollection."""
        files: list[str] = []
        headers: dict[str, dict[str, Any]] = {}
        tensor_map: dict[str, str] = {}
        for local_path in self.shard_order:
            fixed = _apply_name_fixes(self._shards[local_path]["header"], tensor_name_fixes)
            files.append(local_path)
            headers[local_path] = fixed
            for key in fixed:
                if key in ("__metadata__", "_header_offset"):
                    continue
                tensor_map[key] = local_path
        return files, headers, tensor_map

    def _free_bytes(self) -> int:
        if self._disk_free_fn is not None:
            return int(self._disk_free_fn(self.cache_dir))
        return int(shutil.disk_usage(self.cache_dir).free)

    def _unlink_shard_locked(self, local_path: str) -> int:
        sz = self._present.pop(local_path, 0)
        try:
            if os.path.isfile(local_path):
                if sz <= 0:
                    sz = os.path.getsize(local_path)
                os.unlink(local_path)
                self.stats["evictions"] += 1
        except OSError:
            pass
        return sz

    def _eviction_order_locked(self, protect_idx: int) -> list[str]:
        """Scan-resistant MRU order: evict closest scanned shards behind cursor first, preserving prefix."""
        behind: list[tuple[int, str]] = []
        ahead: list[tuple[int, str]] = []
        for path in self._present:
            if self._pinned.get(path, 0) > 0 or path in self._inflight:
                continue
            idx = self.shard_index.get(path, -1)
            if idx == protect_idx:
                continue
            if idx < protect_idx:
                behind.append((idx, path))
            else:
                ahead.append((idx, path))
        # Behind cursor: highest index first (MRU behind scan head, leaving prefix 0, 1... longest).
        behind.sort(key=lambda x: x[0], reverse=True)
        # Ahead of cursor: farthest ahead first (protect protect_idx + 1).
        ahead.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in behind] + [p for _, p in ahead]

    def _make_room_locked(self, needed_bytes: int, *, protect_idx: int) -> bool:
        free = self._free_bytes()
        target_free = self._reserve_bytes + max(0, int(needed_bytes))
        if free >= target_free:
            return True
        for cand in self._eviction_order_locked(protect_idx):
            reclaimed = self._unlink_shard_locked(cand)
            free += reclaimed
            if free >= target_free:
                return True
        return free >= max(0, int(needed_bytes))

    def _do_download(self, entry: dict[str, Any]) -> None:
        repo_path = entry["repo_path"]
        local_path = entry["local_path"]
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        if self._download_fn is not None:
            self._download_fn(
                repo_id=self.model_id,
                filename=repo_path,
                revision=self.revision,
                local_dir=str(self.cache_dir),
                token=self.hf_token or None,
                target_path=local_path,
            )
            return
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=self.model_id,
            filename=repo_path,
            revision=self.revision,
            local_dir=str(self.cache_dir),
            token=self.hf_token or None,
        )
        if os.path.realpath(downloaded) != os.path.realpath(local_path) and os.path.isfile(downloaded):
            shutil.move(downloaded, local_path)

    def _download_or_wait(self, local_path: str, *, pin: bool) -> str:
        local_path = os.path.realpath(local_path)
        with self._lock:
            entry = self._shards.get(local_path)
            if entry is None:
                return local_path
            if pin:
                self._pinned[local_path] = self._pinned.get(local_path, 0) + 1
            cur_idx = self.shard_index[local_path]
            size_bytes = entry["size_bytes"]
            if os.path.isfile(local_path):
                try:
                    actual = os.path.getsize(local_path)
                except OSError:
                    actual = 0
                if size_bytes <= 0 or actual == size_bytes:
                    self._present[local_path] = actual or size_bytes
                    self.stats["hits"] += 1
                    self._schedule_prefetch_locked(cur_idx + 1)
                    return local_path
            ev = self._inflight.get(local_path)
            if ev is not None:
                is_owner = False
            else:
                ev = threading.Event()
                self._inflight[local_path] = ev
                self._inflight_err.pop(local_path, None)
                is_owner = True

        if not is_owner:
            ev.wait()
            with self._lock:
                err = self._inflight_err.get(local_path)
                if err is not None:
                    if pin:
                        self._unpin_locked(local_path)
                    raise err
                self.stats["hits"] += 1
                self._schedule_prefetch_locked(cur_idx + 1)
                return local_path

        try:
            with self._lock:
                self._make_room_locked(size_bytes, protect_idx=cur_idx)
            self._do_download(entry)
            actual = os.path.getsize(local_path) if os.path.isfile(local_path) else size_bytes
            with self._lock:
                self._present[local_path] = actual or size_bytes
                self.stats["downloads"] += 1
                self._schedule_prefetch_locked(cur_idx + 1)
            return local_path
        except Exception as exc:
            with self._lock:
                self._inflight_err[local_path] = exc
                if pin:
                    self._unpin_locked(local_path)
            raise
        finally:
            with self._lock:
                self._inflight.pop(local_path, None)
                ev.set()

    def _schedule_prefetch_locked(self, next_idx: int) -> None:
        if not self._enable_prefetch or self._closed or self._prefetch_executor is None:
            return
        if next_idx < 0 or next_idx >= len(self.shard_order):
            return
        next_path = self.shard_order[next_idx]
        if next_path in self._present or next_path in self._inflight:
            return
        next_size = self._shards[next_path]["size_bytes"]
        evictable = sum(
            self._present[p]
            for p in self._present
            if self._pinned.get(p, 0) == 0 and p not in self._inflight and p != next_path
        )
        if self._free_bytes() + evictable < self._reserve_bytes + next_size:
            return

        def _bg() -> None:
            try:
                if self._closed:
                    return
                with self._lock:
                    if self._closed or next_path in self._present or next_path in self._inflight:
                        return
                    self.stats["prefetches"] += 1
                self._download_or_wait(next_path, pin=False)
            except Exception:  # ignore: prefetch failure will be retried on foreground demand
                pass

        try:
            self._prefetch_executor.submit(_bg)
        except RuntimeError:
            pass

    def ensure_ready(self, local_path: str) -> str:
        """Ensure shard is cached on disk and pin it until release_file/close."""
        return self._download_or_wait(local_path, pin=True)

    def _unpin_locked(self, local_path: str) -> None:
        cur = self._pinned.get(local_path, 0)
        if cur <= 1:
            self._pinned.pop(local_path, None)
        else:
            self._pinned[local_path] = cur - 1

    def unpin(self, local_path: str) -> None:
        local_path = os.path.realpath(local_path)
        with self._lock:
            self._unpin_locked(local_path)

    def unpin_all(self, *, keep: set[str] | None = None) -> None:
        keep_real = {os.path.realpath(p) for p in (keep or ())}
        with self._lock:
            if not keep_real:
                self._pinned.clear()
                return
            for p in list(self._pinned):
                if p not in keep_real:
                    self._pinned.pop(p, None)

    def evict_all_unpinned(self) -> int:
        """Wait for active background prefetches and unlink all unpinned cached shards."""
        events: list[threading.Event]
        with self._lock:
            events = list(self._inflight.values())
        for ev in events:
            ev.wait()
        reclaimed = 0
        with self._lock:
            for p in list(self._present):
                if self._pinned.get(p, 0) == 0 and p not in self._inflight:
                    reclaimed += self._unlink_shard_locked(p)
        return reclaimed

    def close(self) -> None:
        with self._lock:
            self._closed = True
            ex = self._prefetch_executor
            self._prefetch_executor = None
        if ex is not None:
            ex.shutdown(wait=True, cancel_futures=True)
        self.unpin_all()
        self.evict_all_unpinned()


@contextlib.contextmanager
def activate_shard_streaming(cache: StreamingShardCache, *, stc_cls=None):
    """Patch SafetensorsCollection in-process so model_dir reads stream on-demand shards."""
    if stc_cls is None:
        from exllamav3.loader.safetensors import SafetensorsCollection

        stc_cls = SafetensorsCollection

    orig_add = stc_cls.add_tensor_files
    orig_get_tensor = stc_cls.get_tensor
    orig_get_marker = getattr(stc_cls, "get_codebook_marker", None)
    orig_get_handle = getattr(stc_cls, "get_tensor_handle", None)
    orig_release_file = getattr(stc_cls, "release_file", None)
    orig_close = getattr(stc_cls, "close", None)
    orig_end_deferred = getattr(stc_cls, "end_deferred_load", None)
    orig_abort_deferred = getattr(stc_cls, "abort_deferred_load", None)

    def _disk_handle_files(self) -> set[str]:
        return {
            os.path.realpath(str(getattr(h, "filename", "")))
            for h in getattr(self, "disk_handles", ()) or ()
            if getattr(h, "filename", None)
        }

    def _close_open_handles(self, keep: set[str]) -> None:
        handles = getattr(self, "handles", None)
        if not isinstance(handles, dict):
            return
        if orig_release_file is not None:
            for fn in list(handles):
                if handles.get(fn) and os.path.realpath(fn) not in keep:
                    orig_release_file(self, fn)

    def add_tensor_files(self, directory: str, warn_if_override: bool = True):
        if os.path.realpath(str(directory)) != cache.model_dir_real:
            return orig_add(self, directory, warn_if_override=warn_if_override)
        self._bq_stream_cache = cache
        files, headers, tensor_map = cache.build_headers(getattr(self, "tensor_name_fixes", None))
        self.tensor_files.extend(files)
        for st_file in files:
            self.handles[st_file] = None
            self.file_headers[st_file] = headers[st_file]
        for key, st_file in tensor_map.items():
            if key in self.tensor_file_map and warn_if_override:
                print(f" !! Overriding {key} from {self.tensor_file_map[key]} with {st_file}")
            self.tensor_file_map[key] = st_file

    def _ensure_key_ready(self, key: str) -> None:
        if getattr(self, "_bq_stream_cache", None) is not cache:
            return
        new_t = getattr(self, "new_tensors", None)
        if new_t and key in new_t:
            return
        filename = self.tensor_file_map.get(key)
        if filename is not None:
            cache.ensure_ready(filename)

    def get_tensor(self, key: str, *args: Any, **kwargs: Any):
        _ensure_key_ready(self, key)
        return orig_get_tensor(self, key, *args, **kwargs)

    def get_codebook_marker(self, key: str, value: int):
        _ensure_key_ready(self, key)
        return orig_get_marker(self, key, value)

    def get_tensor_handle(self, key: str, optional: bool = False):
        _ensure_key_ready(self, key)
        return orig_get_handle(self, key, optional=optional)

    def release_file(self, filename: str):
        try:
            if orig_release_file is not None:
                return orig_release_file(self, filename)
        finally:
            if getattr(self, "_bq_stream_cache", None) is cache:
                cache.unpin(filename)

    def close(self):
        try:
            if orig_close is not None:
                return orig_close(self)
        finally:
            if getattr(self, "_bq_stream_cache", None) is cache:
                cache.unpin_all()

    def end_deferred_load(self):
        res = orig_end_deferred(self)
        if getattr(self, "_bq_stream_cache", None) is cache:
            keep = _disk_handle_files(self)
            _close_open_handles(self, keep)
            cache.unpin_all(keep=keep)
        return res

    def abort_deferred_load(self):
        res = orig_abort_deferred(self)
        if getattr(self, "_bq_stream_cache", None) is cache:
            keep = _disk_handle_files(self)
            _close_open_handles(self, keep)
            cache.unpin_all(keep=keep)
        return res

    stc_cls.add_tensor_files = add_tensor_files
    stc_cls.get_tensor = get_tensor
    if orig_get_marker is not None:
        stc_cls.get_codebook_marker = get_codebook_marker
    if orig_get_handle is not None:
        stc_cls.get_tensor_handle = get_tensor_handle
    if orig_release_file is not None:
        stc_cls.release_file = release_file
    if orig_close is not None:
        stc_cls.close = close
    if orig_end_deferred is not None:
        stc_cls.end_deferred_load = end_deferred_load
    if orig_abort_deferred is not None:
        stc_cls.abort_deferred_load = abort_deferred_load
    try:
        yield cache
    finally:
        stc_cls.add_tensor_files = orig_add
        stc_cls.get_tensor = orig_get_tensor
        if orig_get_marker is not None:
            stc_cls.get_codebook_marker = orig_get_marker
        if orig_get_handle is not None:
            stc_cls.get_tensor_handle = orig_get_handle
        if orig_release_file is not None:
            stc_cls.release_file = orig_release_file
        if orig_close is not None:
            stc_cls.close = orig_close
        if orig_end_deferred is not None:
            stc_cls.end_deferred_load = orig_end_deferred
        if orig_abort_deferred is not None:
            stc_cls.abort_deferred_load = orig_abort_deferred


_SUBPROCESS_SITECUSTOMIZE = """\
import atexit, os
_manifest = (os.environ.get("BQ_SHARD_MANIFEST") or "").strip()
if _manifest and os.path.isfile(_manifest):
    from blockquant.runner.shard_stream import StreamingShardCache, activate_shard_streaming
    _cache = StreamingShardCache.from_manifest(_manifest, hf_token=os.environ.get("HF_TOKEN", ""))
    _ctx = activate_shard_streaming(_cache)
    _ctx.__enter__()
    def _cleanup():
        try:
            _ctx.__exit__(None, None, None)
        finally:
            _cache.close()
    atexit.register(_cleanup)
"""


def write_subprocess_sitecustomize(site_dir: Path) -> Path:
    """Write a minimal sitecustomize.py activating shard streaming in child processes."""
    site_dir.mkdir(parents=True, exist_ok=True)
    target = site_dir / "sitecustomize.py"
    target.write_text(_SUBPROCESS_SITECUSTOMIZE, encoding="utf-8")
    return target


def manifest_has_tensor(manifest_path: Path, match) -> bool:
    """Inspect tensor keys recorded in a streaming manifest without downloading shards."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for shard in data.get("shards") or []:
        hdr = shard.get("header") or {}
        for key in hdr:
            if key in ("__metadata__", "_header_offset"):
                continue
            if match(key):
                return True
    return False


def _scan_qtensors_dir(
    qtensors_dir: Path,
    tensor_name_fixes: dict[str, str] | None = None,
) -> tuple[dict[str, Path], dict[Path, set[str]]]:
    key_to_file: dict[str, Path] = {}
    remaining: dict[Path, set[str]] = {}
    if not qtensors_dir.is_dir():
        return key_to_file, remaining
    for path in sorted(qtensors_dir.glob("*.safetensors")):
        try:
            hdr = _read_local_safetensors_header(path)
        except Exception:  # ignore: skip unreadable or corrupt quantized shard headers
            continue
        if tensor_name_fixes:
            hdr = _apply_name_fixes(hdr, tensor_name_fixes)
        keys = {k for k in hdr if k not in ("__metadata__", "_header_offset")}
        if not keys:
            continue
        remaining[path] = keys
        for k in keys:
            key_to_file[k] = path
    return key_to_file, remaining


@contextlib.contextmanager
def activate_compile_compaction(
    work_dir: Path,
    *,
    shard_cache: StreamingShardCache | None = None,
    enabled: bool = True,
    compile_mod=None,
    convert_mod=None,
):
    """Shrink peak compile disk from ~2x to ~1x output size by retiring consumed qtensors."""
    if not enabled:
        yield
        return

    if compile_mod is None:
        import exllamav3.conversion.compile as compile_mod
        if convert_mod is None:
            import exllamav3.conversion.convert_model as convert_mod

    orig_compile_fn = compile_mod.compile_model
    orig_convert_compile = getattr(convert_mod, "compile_model", None) if convert_mod is not None else None
    orig_save_file = compile_mod.save_file

    def _compact_compile(*args: Any, **kwargs: Any):
        if shard_cache is not None:
            reclaimed = shard_cache.evict_all_unpinned()
            if reclaimed > 0:
                print(
                    f"[disk] evicted {reclaimed / (1024**3):.2f} GiB cached source shards before compile",
                    flush=True,
                )
        for ckpt_name in ("ckpt", "ckpt_old", "ckpt_new"):
            shutil.rmtree(work_dir / ckpt_name, ignore_errors=True)

        cfg_arg = kwargs.get("config") if "config" in kwargs else (args[2] if len(args) > 2 else None)
        fixes = None
        if cfg_arg is not None and hasattr(cfg_arg, "get_tensor_name_fixes"):
            try:
                fixes = cfg_arg.get_tensor_name_fixes()
            except Exception:
                fixes = None
        key_to_file, remaining = _scan_qtensors_dir(work_dir / "qtensors", tensor_name_fixes=fixes)

        def _compact_save_file(file_dict: dict[str, Any], out_path: str, *s_args: Any, **s_kwargs: Any):
            res = orig_save_file(file_dict, out_path, *s_args, **s_kwargs)
            freed_bytes = 0
            freed_files = 0
            for k in file_dict:
                qf = key_to_file.pop(k, None)
                if qf is None:
                    continue
                rem = remaining.get(qf)
                if rem is None:
                    continue
                rem.discard(k)
                if not rem:
                    remaining.pop(qf, None)
                    try:
                        sz = qf.stat().st_size if qf.exists() else 0
                        qf.unlink(missing_ok=True)
                        freed_bytes += sz
                        freed_files += 1
                    except OSError:
                        pass
            if freed_files:
                print(
                    f"[disk] compact compile retired {freed_files} qtensor file(s), "
                    f"reclaimed {freed_bytes / (1024**2):.0f} MiB",
                    flush=True,
                )
            return res

        compile_mod.save_file = _compact_save_file
        try:
            return orig_compile_fn(*args, **kwargs)
        finally:
            compile_mod.save_file = orig_save_file

    compile_mod.compile_model = _compact_compile
    if convert_mod is not None and orig_convert_compile is not None:
        convert_mod.compile_model = _compact_compile
    try:
        yield
    finally:
        compile_mod.compile_model = orig_compile_fn
        if convert_mod is not None and orig_convert_compile is not None:
            convert_mod.compile_model = orig_convert_compile
