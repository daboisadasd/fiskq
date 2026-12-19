"""Background Google Drive REST API v3 uploader with SHA-256 verification & two-flag deletion gate.

Strict rules:
  - ZERO writes through /content/drive FUSE (prevents DriveFS content_cache disk exhaustion!).
  - Uses Google Drive REST API v3 resumable chunked uploads (64 MiB chunks) with exponential backoff.
  - Verifies Drive API's returned sha256Checksum and byte size against streaming local SHA-256.
  - STRICT TWO-FLAG DELETION GATE: a local .gguf is deleted ONLY after BOTH:
      (a) Drive SHA-256 + byte-size verification passes, AND
      (b) its benchmark eval run has finished (mark_eval_done).
    On any checksum mismatch or upload error, local deletion is REFUSED.
  - Maintains a resumable state.json manifest in the target Drive folder so restarting after a
    24-hour Colab recycle skips already-verified tiers and completed evaluations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Protocol


CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB resumable upload chunk


def compute_file_sha256(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> tuple[str, int]:
    """Computes streaming SHA-256 hex digest and exact byte size for a local file."""
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
            total += len(buf)
    return h.hexdigest().lower(), total


class DriveBackend(Protocol):
    """Minimal Drive REST interface (implemented by GoogleDriveRestBackend and unit-test mocks)."""

    def ensure_folder_path(self, folder_path: str) -> str:
        ...

    def find_file(self, folder_id: str, name: str) -> dict[str, Any] | None:
        ...

    def upload_resumable(
        self,
        local_path: Path,
        folder_id: str,
        remote_name: str,
        *,
        mime_type: str = "application/octet-stream",
        existing_file_id: str | None = None,
    ) -> dict[str, Any]:
        """Returns metadata dict containing at least {'id', 'name', 'size', 'sha256Checksum'}."""
        ...

    def download_bytes(self, file_id: str) -> bytes:
        ...


class GoogleDriveRestBackend:
    """Pure Google Drive REST API v3 client (zero /content/drive FUSE dependency)."""

    SCOPES = ["https://www.googleapis.com/auth/drive"]

    def __init__(self, credentials=None, service_account_json: str | None = None):
        from googleapiclient.discovery import build

        if credentials is None:
            credentials = self._discover_credentials(service_account_json)
        self._credentials = credentials
        self._lock = threading.Lock()
        self._service = build("drive", "v3", credentials=credentials, cache_discovery=False)

    @classmethod
    def _discover_credentials(cls, service_account_json: str | None = None):
        if service_account_json and Path(service_account_json).exists():
            from google.oauth2 import service_account
            return service_account.Credentials.from_service_account_file(service_account_json, scopes=cls.SCOPES)
        # Try Google Colab user auth first
        try:
            import google.auth
            creds, _ = google.auth.default(scopes=cls.SCOPES)
            return creds
        except Exception:
            pass
        # Fallback: standard OAuth token file
        token_path = Path(os.environ.get("GDRIVE_TOKEN_JSON", "/content/gdrive_token.json"))
        if token_path.exists():
            from google.oauth2.credentials import Credentials
            return Credentials.from_authorized_user_file(str(token_path), cls.SCOPES)
        raise RuntimeError(
            "No Google Drive credentials found. In Colab, run:\n"
            "  from google.colab import auth; auth.authenticate_user()\n"
            "or pass --service-account-json / set GDRIVE_TOKEN_JSON."
        )

    def _svc(self):
        # googleapiclient httplib2 objects are not thread-safe across concurrent calls;
        # serialize quick metadata calls or construct thread-local service per worker thread.
        from googleapiclient.discovery import build
        return build("drive", "v3", credentials=self._credentials, cache_discovery=False)

    def ensure_folder_path(self, folder_path: str) -> str:
        parts = [p for p in folder_path.replace("\\", "/").split("/") if p and p != "MyDrive"]
        parent_id = "root"
        svc = self._svc()
        for part in parts:
            safe_part = part.replace("'", "\\'")
            q = (
                f"name = '{safe_part}' and '{parent_id}' in parents "
                f"and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
            )
            resp = svc.files().list(q=q, fields="files(id, name)", pageSize=5).execute()
            files = resp.get("files") or []
            if files:
                parent_id = files[0]["id"]
            else:
                created = svc.files().create(
                    body={
                        "name": part,
                        "mimeType": "application/vnd.google-apps.folder",
                        "parents": [parent_id],
                    },
                    fields="id",
                ).execute()
                parent_id = created["id"]
        return parent_id

    def find_file(self, folder_id: str, name: str) -> dict[str, Any] | None:
        safe = name.replace("'", "\\'")
        q = f"name = '{safe}' and '{folder_id}' in parents and trashed = false"
        svc = self._svc()
        resp = svc.files().list(
            q=q, fields="files(id, name, size, sha256Checksum)", pageSize=5
        ).execute()
        files = resp.get("files") or []
        return files[0] if files else None

    def upload_resumable(
        self,
        local_path: Path,
        folder_id: str,
        remote_name: str,
        *,
        mime_type: str = "application/octet-stream",
        existing_file_id: str | None = None,
    ) -> dict[str, Any]:
        from googleapiclient.http import MediaFileUpload

        svc = self._svc()
        media = MediaFileUpload(str(local_path), mimetype=mime_type, chunksize=CHUNK_BYTES, resumable=True)
        fields = "id, name, size, sha256Checksum"
        if existing_file_id:
            req = svc.files().update(fileId=existing_file_id, media_body=media, fields=fields)
        else:
            body = {"name": remote_name, "parents": [folder_id]}
            req = svc.files().create(body=body, media_body=media, fields=fields)

        response = None
        last_pct = -10
        while response is None:
            status, response = req.next_chunk()
            if status is not None:
                pct = int(status.progress() * 100)
                if pct >= last_pct + 10:
                    last_pct = pct
                    print(f"  [Drive Upload] {remote_name}: {pct}%", flush=True)
        return response

    def download_bytes(self, file_id: str) -> bytes:
        from googleapiclient.http import MediaIoBaseDownload

        svc = self._svc()
        req = svc.files().get_media(fileId=file_id)
        buf = io.BytesIO()
        dl = MediaIoBaseDownload(buf, req)
        done = False
        while not done:
            _, done = dl.next_chunk()
        return buf.getvalue()


@dataclass
class TrackedArtifact:
    local_path: Path
    remote_name: str
    subfolder: str
    model_tag: str
    tier: str
    delete_after_both: bool = True
    upload_verified: bool = False
    eval_done: bool = False
    deleted: bool = False
    local_sha256: str = ""
    local_size: int = 0
    drive_file_id: str = ""
    error: str = ""


class BackgroundDriveUploader:
    """Dedicated background uploader enforcing SHA-256 verification and strict two-flag deletion."""

    def __init__(
        self,
        backend: DriveBackend,
        root_folder_path: str = "MyDrive/Models/Qwen4-V11-Colab",
        *,
        max_retries: int = 6,
        retry_base_sec: float = 2.0,
        local_state_path: str | Path = "/content/colab_sweep_state.json",
    ):
        self.backend = backend
        self.root_folder_path = root_folder_path
        self.root_folder_id = backend.ensure_folder_path(root_folder_path)
        self.max_retries = int(max_retries)
        self.retry_base_sec = float(retry_base_sec)
        self.local_state_path = Path(local_state_path)

        self._lock = threading.Lock()
        self._tracked: dict[str, TrackedArtifact] = {}
        self._folder_cache: dict[str, str] = {"": self.root_folder_id}
        self._q: queue.Queue[str | None] = queue.Queue()
        self._errors: list[str] = []
        self._state: dict[str, Any] = self._load_remote_state()

        self._worker = threading.Thread(target=self._run_worker, name="DriveUploadWorker", daemon=True)
        self._worker.start()

    def _folder_id(self, subfolder: str = "") -> str:
        key = subfolder.strip("/")
        with self._lock:
            if key in self._folder_cache:
                return self._folder_cache[key]
        fid = self.backend.ensure_folder_path(f"{self.root_folder_path}/{key}" if key else self.root_folder_path)
        with self._lock:
            self._folder_cache[key] = fid
        return fid

    def _load_remote_state(self) -> dict[str, Any]:
        """Loads resumable state.json from Drive (falling back to local copy or fresh manifest)."""
        try:
            meta = self.backend.find_file(self.root_folder_id, "state.json")
            if meta and meta.get("id"):
                raw = self.backend.download_bytes(meta["id"])
                st = json.loads(raw.decode("utf-8"))
                print(f"[Drive State] Loaded resumable state.json from Drive ({len(st.get('models', {}))} models tracked)", flush=True)
                return st
        except Exception as exc:
            print(f"[Drive State] Could not load remote state.json ({exc}); starting/falling back local.", flush=True)
        if self.local_state_path.exists():
            try:
                return json.loads(self.local_state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"version": 1, "models": {}}

    @property
    def state(self) -> dict[str, Any]:
        return self._state

    def save_state(self) -> None:
        """Persists resumable state.json locally AND uploads it atomically to Drive."""
        self.local_state_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = json.dumps(self._state, indent=2, sort_keys=True)
        tmp = self.local_state_path.with_suffix(".json.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self.local_state_path)
        self.upload_small_file(self.local_state_path, "state.json", subfolder="", mime_type="application/json")

    def upload_small_file(
        self,
        local_path: str | Path,
        remote_name: str,
        *,
        subfolder: str = "",
        mime_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        """Synchronously uploads/updates small JSON/Markdown artifacts with retries."""
        lp = Path(local_path)
        fid = self._folder_id(subfolder)
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                existing = self.backend.find_file(fid, remote_name)
                ex_id = existing["id"] if existing else None
                return self.backend.upload_resumable(lp, fid, remote_name, mime_type=mime_type, existing_file_id=ex_id)
            except Exception as exc:
                last_exc = exc
                wait = self.retry_base_sec * (2 ** attempt)
                print(f"[Drive Retry] {remote_name} attempt {attempt + 1}/{self.max_retries} failed ({exc}); sleeping {wait:.1f}s", flush=True)
                time.sleep(wait)
        raise RuntimeError(f"Failed uploading {remote_name} after {self.max_retries} retries: {last_exc}")

    def enqueue_gguf(
        self,
        local_path: str | Path,
        *,
        remote_name: str | None = None,
        subfolder: str = "",
        model_tag: str = "",
        tier: str = "",
        delete_after_both: bool = True,
    ) -> str:
        """Enqueues a finished GGUF for background Drive REST upload + SHA-256 verification."""
        lp = Path(local_path).resolve()
        key = str(lp)
        rname = remote_name or lp.name
        art = TrackedArtifact(
            local_path=lp,
            remote_name=rname,
            subfolder=subfolder,
            model_tag=model_tag,
            tier=tier,
            delete_after_both=delete_after_both,
        )
        with self._lock:
            if key in self._tracked:
                # Preserve eval_done if already marked before enqueue
                art.eval_done = self._tracked[key].eval_done
            self._tracked[key] = art
        self._q.put(key)
        print(f"[Drive Queue] Enqueued {rname} ({lp.stat().st_size / 1e9:.3f} GB) for background upload", flush=True)
        return key

    def mark_eval_done(self, local_path: str | Path) -> bool:
        """Marks evaluation complete for local_path; deletes ONLY if Drive SHA-256 is ALREADY verified."""
        key = str(Path(local_path).resolve())
        with self._lock:
            art = self._tracked.get(key)
            if art is None:
                return False
            art.eval_done = True
            return self._maybe_delete_locked(art)

    def _maybe_delete_locked(self, art: TrackedArtifact) -> bool:
        """Strict two-flag gate: deletes local_path ONLY when BOTH upload_verified AND eval_done are True."""
        if not art.delete_after_both or art.deleted:
            return False
        if not (art.upload_verified and art.eval_done):
            return False
        if art.error:
            return False
        if art.local_path.exists():
            sz_gb = art.local_path.stat().st_size / 1e9
            art.local_path.unlink()
            art.deleted = True
            print(
                f"[Drive Gate] Deleted local {art.local_path.name} ({sz_gb:.3f} GB) "
                f"[SHA-256 verified={art.local_sha256[:12]}... + eval_done=True]",
                flush=True,
            )
            return True
        art.deleted = True
        return True

    def _upload_and_verify_one(self, art: TrackedArtifact) -> None:
        t0 = time.perf_counter()
        local_sha, local_size = compute_file_sha256(art.local_path)
        art.local_sha256 = local_sha
        art.local_size = local_size
        fid = self._folder_id(art.subfolder)

        # Resumable fast-skip: if identical file with matching SHA-256 & size already exists in Drive!
        existing = self.backend.find_file(fid, art.remote_name)
        if existing:
            ex_sha = str(existing.get("sha256Checksum") or "").lower()
            ex_sz = int(existing.get("size") or 0)
            if ex_sha == local_sha and ex_sz == local_size:
                print(
                    f"[Drive Verify] {art.remote_name} ALREADY verified in Drive "
                    f"(id={existing['id']}, sha256={local_sha[:12]}..., {local_size / 1e9:.3f} GB)",
                    flush=True,
                )
                self._record_verified(art, existing["id"], local_sha, local_size)
                return

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                ex_id = existing["id"] if existing else None
                meta = self.backend.upload_resumable(
                    art.local_path, fid, art.remote_name, existing_file_id=ex_id
                )
                rem_sha = str(meta.get("sha256Checksum") or "").lower()
                rem_size = int(meta.get("size") or -1)
                if rem_sha != local_sha or rem_size != local_size:
                    raise RuntimeError(
                        f"Drive checksum/size mismatch for {art.remote_name}: "
                        f"local=({local_sha[:12]}..., {local_size}) vs remote=({rem_sha[:12]}..., {rem_size})"
                    )
                dt = time.perf_counter() - t0
                mbps = (local_size / 1e6) / max(dt, 1e-6)
                print(
                    f"[Drive Verified] {art.remote_name} -> id={meta['id']} | "
                    f"sha256={rem_sha[:12]}... OK | {local_size / 1e9:.3f} GB in {dt:.1f}s ({mbps:.1f} MB/s)",
                    flush=True,
                )
                self._record_verified(art, str(meta["id"]), local_sha, local_size)
                return
            except Exception as exc:
                last_exc = exc
                wait = self.retry_base_sec * (2 ** attempt)
                print(
                    f"[Drive Error] {art.remote_name} attempt {attempt + 1}/{self.max_retries}: {exc} "
                    f"(retrying in {wait:.1f}s)",
                    flush=True,
                )
                time.sleep(wait)

        err_msg = f"REFUSED DELETION: {art.remote_name} failed upload/SHA-256 verification: {last_exc}"
        with self._lock:
            art.error = err_msg
            art.upload_verified = False
            self._errors.append(err_msg)
        print(f"[Drive FATAL] {err_msg}", flush=True)

    def _record_verified(self, art: TrackedArtifact, file_id: str, sha256: str, size: int) -> None:
        with self._lock:
            art.drive_file_id = file_id
            art.local_sha256 = sha256
            art.local_size = size
            art.upload_verified = True
            if art.model_tag and art.tier:
                m_entry = self._state.setdefault("models", {}).setdefault(art.model_tag, {})
                t_entry = m_entry.setdefault("tiers", {}).setdefault(art.tier, {})
                t_entry["drive_file_id"] = file_id
                t_entry["remote_name"] = art.remote_name
                t_entry["sha256"] = sha256
                t_entry["size_bytes"] = size
                t_entry["upload_verified"] = True
            self._maybe_delete_locked(art)
        self.save_state()

    def _run_worker(self) -> None:
        while True:
            key = self._q.get()
            if key is None:
                self._q.task_done()
                return
            try:
                with self._lock:
                    art = self._tracked.get(key)
                if art is not None:
                    self._upload_and_verify_one(art)
            except Exception as exc:
                with self._lock:
                    self._errors.append(f"Unexpected worker error for {key}: {exc}")
            finally:
                self._q.task_done()

    def get_status(self, local_path: str | Path) -> TrackedArtifact | None:
        key = str(Path(local_path).resolve())
        with self._lock:
            return self._tracked.get(key)

    def wait_all(self, raise_on_error: bool = True) -> None:
        """Blocks until all queued background uploads finish and verifies zero checksum errors."""
        self._q.join()
        with self._lock:
            errs = list(self._errors)
        if errs and raise_on_error:
            raise RuntimeError("Background Drive uploader encountered errors:\n  " + "\n  ".join(errs))

    def close(self, raise_on_error: bool = True) -> None:
        self.wait_all(raise_on_error=raise_on_error)
        self._q.put(None)
        self._worker.join(timeout=30.0)
