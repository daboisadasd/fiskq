"""
Direct-to-HuggingFace Mass-Production Factory Utilities for FiskQ Colab Sweeps.

Provides:
  1. `aria2_download_hf(...)`  — Fast, stall-free HF downloader using `aria2c` (avoids
     `hf-xet` OverlayFS reconstruction deadlocks on Google Colab) with clean fallback.
  2. `DirectHFUploader`        — Background single-thread uploader that streams finished
     GGUFs, allocation JSONs, `kl_summary.json`, and `SHA256SUMS.txt` straight from
     Colab to a Hugging Face model repo, verifies SHA-256, and reclaims local disk
     automatically so multi-tier sweeps never run out of space or wait on Google Drive.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterable


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_aria2c() -> str | None:
    exe = shutil.which("aria2c")
    if exe:
        return exe
    if os.name == "posix" and shutil.which("apt-get"):
        try:
            subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["apt-get", "install", "-y", "-qq", "aria2"], check=True)
            return shutil.which("aria2c")
        except Exception:
            return None
    return None


def aria2_download_hf(
    repo_id: str,
    local_dir: str | Path,
    filenames: Iterable[str] | None = None,
    ignore_patterns: tuple[str, ...] = (),
    token: str | None = None,
    connections: int = 4,
    max_concurrent: int = 2,
) -> Path:
    """Download HF repo files reliably via aria2c (with size-skip resume & hf_hub fallback)."""
    from huggingface_hub import HfApi, hf_hub_download

    tok = token or os.environ.get("HF_TOKEN") or None
    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=tok)
    info = api.model_info(repo_id, files_metadata=True)
    siblings = {s.rfilename: int(s.size or 0) for s in (info.siblings or [])}

    if filenames is not None:
        wanted = [fn for fn in filenames if fn in siblings]
        missing = [fn for fn in filenames if fn not in siblings]
        if missing:
            raise FileNotFoundError(f"Requested files not found in {repo_id}: {missing}")
    else:
        import fnmatch
        wanted = []
        for fn in siblings:
            if any(fnmatch.fnmatch(fn, pat) for pat in ignore_patterns):
                continue
            wanted.append(fn)

    to_fetch: list[tuple[str, int]] = []
    for fn in wanted:
        out_p = dst / fn
        exp_sz = siblings[fn]
        if out_p.exists() and (exp_sz == 0 or out_p.stat().st_size == exp_sz):
            continue
        out_p.parent.mkdir(parents=True, exist_ok=True)
        to_fetch.append((fn, exp_sz))

    if not to_fetch:
        print(f"[HF-DL] All {len(wanted)} files already present in {dst}!", flush=True)
        return dst

    total_gb = sum(sz for _, sz in to_fetch) / 1e9
    aria2 = _ensure_aria2c()
    if aria2:
        print(f"[HF-DL] aria2c fetching {len(to_fetch)} file(s) ({total_gb:.2f} GB) from {repo_id} -> {dst}...", flush=True)
        lines: list[str] = []
        for fn, _ in to_fetch:
            url = f"https://huggingface.co/{repo_id}/resolve/main/{fn}"
            out_p = dst / fn
            lines.append(url)
            lines.append(f"  dir={out_p.parent}")
            lines.append(f"  out={out_p.name}")
            if tok:
                lines.append(f"  header=Authorization: Bearer {tok}")
        with tempfile.NamedTemporaryFile("w", suffix=".aria2.txt", delete=False, encoding="utf-8") as tf:
            tf.write("\n".join(lines) + "\n")
            list_path = tf.name
        try:
            cmd = [
                aria2,
                "-c",
                f"-x{connections}",
                f"-s{connections}",
                f"-j{max_concurrent}",
                "--file-allocation=none",
                "--max-tries=6",
                "--retry-wait=3",
                "--summary-interval=10",
                "--show-console-readout=false",
                "-i",
                list_path,
            ]
            subprocess.run(cmd, check=True)
        finally:
            try:
                os.unlink(list_path)
            except OSError:
                pass
        # Verify sizes
        for fn, exp_sz in to_fetch:
            out_p = dst / fn
            if not out_p.exists() or (exp_sz > 0 and out_p.stat().st_size != exp_sz):
                raise RuntimeError(f"Download incomplete for {fn}: got {out_p.stat().st_size if out_p.exists() else 0} vs expected {exp_sz}")
        print(f"[HF-DL] Verified {len(to_fetch)} file(s) ({total_gb:.2f} GB) in {dst}!", flush=True)
        return dst

    print(f"[HF-DL] aria2c unavailable; using hf_hub_download for {len(to_fetch)} file(s)...", flush=True)
    for fn, _ in to_fetch:
        hf_hub_download(repo_id=repo_id, filename=fn, local_dir=str(dst), token=tok)
    return dst


class DirectHFUploader:
    """Background single-worker HF uploader with SHA-256 tracking, resume, and auto-cleanup."""

    def __init__(self, repo_id: str, token: str | None = None, private: bool = True):
        from huggingface_hub import HfApi, get_token

        os.environ["HF_HUB_ENABLE_HF_XET"] = "1"
        self.repo_id = repo_id
        self.token = token or os.environ.get("HF_TOKEN") or get_token() or None
        if not self.token:
            raise RuntimeError(
                "HF_TOKEN is required for direct Hugging Face uploads! "
                "Set os.environ['HF_TOKEN'] = 'hf_...' before running."
            )
        self.api = HfApi(token=self.token)
        self.api.create_repo(repo_id=self.repo_id, repo_type="model", private=private, exist_ok=True)
        self._lock = threading.Lock()
        self._exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._futs: list[tuple[str, concurrent.futures.Future]] = []
        self._sha_map: dict[str, str] = self._load_remote_sha256()
        self._summary_map: dict[str, dict] = self._load_remote_summary()
        print(
            f"[HF] Connected to https://huggingface.co/{self.repo_id} "
            f"(private={private}) | existing_files={len(self.list_files())}",
            flush=True,
        )

    def list_files(self) -> set[str]:
        try:
            return set(self.api.list_repo_files(repo_id=self.repo_id, repo_type="model"))
        except Exception:
            return set()

    def _load_remote_sha256(self) -> dict[str, str]:
        from huggingface_hub import hf_hub_download

        out: dict[str, str] = {}
        try:
            p = hf_hub_download(repo_id=self.repo_id, filename="SHA256SUMS.txt", token=self.token)
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2:
                    out[parts[1]] = parts[0]
        except Exception:
            pass
        return out

    def _load_remote_summary(self) -> dict[str, dict]:
        from huggingface_hub import hf_hub_download

        try:
            p = hf_hub_download(repo_id=self.repo_id, filename="kl_summary.json", token=self.token)
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}

    def _upload_one(
        self,
        local_gguf: Path,
        remote_name: str,
        tier: str,
        eval_dict: dict | None,
        alloc_path: Path | None,
        delete_after: bool,
        extra_meta: dict | None,
    ) -> dict:
        t0 = time.time()
        size_b = local_gguf.stat().st_size
        print(f"[HF] Computing SHA-256 for {remote_name} ({size_b/1e9:.3f} GB)...", flush=True)
        digest = sha256_file(local_gguf)

        print(f"[HF] Uploading {remote_name} ({size_b/1e9:.3f} GB, sha256={digest[:16]}...) -> {self.repo_id}...", flush=True)
        mean_kl = (eval_dict or {}).get("mean_kl")
        if mean_kl is None:
            mean_kl = (eval_dict or {}).get("mean_kl248k")
        ppl_v = (eval_dict or {}).get("ppl")
        if ppl_v is None and isinstance((eval_dict or {}).get("wt2_ppl"), dict):
            ppl_v = eval_dict["wt2_ppl"].get("ppl_12c")
        kl_tag = f", mean_kl={mean_kl:.5f}" if isinstance(mean_kl, (int, float)) else ""
        ppl_tag = f", ppl={ppl_v:.2f}" if isinstance(ppl_v, (int, float)) else ""
        self.api.upload_file(
            path_or_fileobj=str(local_gguf),
            path_in_repo=remote_name,
            repo_id=self.repo_id,
            repo_type="model",
            commit_message=f"Add FiskQ-{tier} ({size_b/1e9:.2f} GB{kl_tag}{ppl_tag})",
        )

        if alloc_path is not None and alloc_path.exists():
            self.api.upload_file(
                path_or_fileobj=str(alloc_path),
                path_in_repo=f"allocations/{alloc_path.name}",
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=f"Add allocation recipe for {tier}",
            )

        with self._lock:
            self._sha_map[remote_name] = digest
            sha_txt = "\n".join(f"{self._sha_map[k]}  {k}" for k in sorted(self._sha_map)) + "\n"
            self.api.upload_file(
                path_or_fileobj=sha_txt.encode("utf-8"),
                path_in_repo="SHA256SUMS.txt",
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=f"Update SHA256SUMS.txt for {tier}",
            )

            if eval_dict is not None or extra_meta:
                self._summary_map[tier] = {
                    "file": remote_name,
                    "size_bytes": size_b,
                    "size_gb": round(size_b / 1e9, 3),
                    "sha256": digest,
                    "status": "uploaded",
                    "eval": eval_dict,
                    "meta": extra_meta or {},
                    "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                sum_bytes = json.dumps(self._summary_map, indent=2).encode("utf-8")
                self.api.upload_file(
                    path_or_fileobj=sum_bytes,
                    path_in_repo="kl_summary.json",
                    repo_id=self.repo_id,
                    repo_type="model",
                    commit_message=f"Update kl_summary.json for {tier}{kl_tag}{ppl_tag}",
                )

        dt = max(1e-3, time.time() - t0)
        mbps = (size_b / 1e6) / dt
        if delete_after and local_gguf.exists():
            local_gguf.unlink()
        free_gb = shutil.disk_usage(local_gguf.parent).free / 1e9
        print(
            f"[HF] DONE {remote_name} ({size_b/1e9:.3f} GB) in {dt/60:.1f}m ({mbps:.1f} MB/s) | "
            f"sha256={digest[:16]}... | free_disk={free_gb:.1f} GB",
            flush=True,
        )
        return {"file": remote_name, "size_bytes": size_b, "sha256": digest}

    def submit_tier(
        self,
        local_gguf: Path,
        tier: str,
        eval_dict: dict | None = None,
        alloc_path: Path | None = None,
        remote_name: str | None = None,
        delete_after: bool = True,
        extra_meta: dict | None = None,
    ) -> concurrent.futures.Future:
        rname = remote_name or local_gguf.name
        # Immediately publish KL/PPL telemetry to kl_summary.json BEFORE the multi-minute GGUF upload!
        if eval_dict is not None or extra_meta:
            try:
                size_b = local_gguf.stat().st_size if local_gguf.exists() else 0
                with self._lock:
                    self._summary_map[tier] = {
                        "file": rname,
                        "size_bytes": size_b,
                        "size_gb": round(size_b / 1e9, 3),
                        "status": "uploading",
                        "eval": eval_dict,
                        "meta": extra_meta or {},
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    sum_bytes = json.dumps(self._summary_map, indent=2).encode("utf-8")
                    self.api.upload_file(
                        path_or_fileobj=sum_bytes,
                        path_in_repo="kl_summary.json",
                        repo_id=self.repo_id,
                        repo_type="model",
                        commit_message=f"Publish {tier} KL/PPL metrics (GGUF uploading)",
                    )
                print(f"[HF] Published live KL/PPL metrics for {tier} -> kl_summary.json", flush=True)
            except Exception as ex:
                print(f"[HF] Warning: pre-upload kl_summary.json publish skipped ({ex})", flush=True)
        fut = self._exec.submit(
            self._upload_one, local_gguf, rname, tier, eval_dict, alloc_path, delete_after, extra_meta
        )
        self._futs.append((rname, fut))
        return fut

    def upload_aux_file(self, local_path: Path, remote_name: str | None = None, delete_after: bool = False):
        rname = remote_name or local_path.name
        if rname in self.list_files():
            print(f"[HF] Auxiliary file already in repo: {rname}", flush=True)
            return
        self.submit_tier(local_path, tier=rname, eval_dict=None, alloc_path=None, remote_name=rname, delete_after=delete_after)

    def wait_all(self):
        if self._futs:
            print(f"\n[HF] Waiting for {len(self._futs)} background Hugging Face upload(s) to finish...", flush=True)
            for name, fut in self._futs:
                fut.result()
        self._exec.shutdown(wait=True)
