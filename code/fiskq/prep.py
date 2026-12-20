"""Model download (hf_xet), arch-aware llama.cpp compilation, and BF16 skeleton/PLE conversion."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

from fiskq import runtime as rt

# Tensors that Stage 1 always replaces from HF BF16 weights (never copied from skeleton payload!)
_REPLACED_SUFFIXES = (
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
    "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
    "attn_q.weight", "attn_output.weight",
    "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
)


def _is_replaced_tensor(name: str) -> bool:
    return name == "output.weight" or any(name.endswith(s) for s in _REPLACED_SUFFIXES)


def purge_hf_xet_cache(model_dir: str | Path | None = None) -> None:
    """Reclaims HuggingFace Xet/download scratch caches immediately after snapshot_download."""
    candidates = [
        Path.home() / ".cache" / "huggingface" / "xet",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    if model_dir is not None:
        candidates.append(Path(model_dir) / ".cache")
    for c in candidates:
        if c.exists():
            shutil.rmtree(c, ignore_errors=True)
            print(f"[Prep] Purged HF cache dir: {c}", flush=True)


def prune_pure_ple_hf_shards(model_dir: str | Path) -> int:
    """Deletes HF safetensor shards that contain ONLY ngram_embedding.* weights (~41 GB)
    after ngram-BF16.gguf has been exported and header-verified."""
    mdir = Path(model_dir)
    idx_file = mdir / "model.safetensors.index.json"
    if not idx_file.exists():
        return 0
    wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
    by_shard: dict[str, list[str]] = {}
    for k, s in wmap.items():
        by_shard.setdefault(s, []).append(k)
    reclaimed = 0
    n_del = 0
    for shard, keys in sorted(by_shard.items()):
        if keys and all("ngram_embedding" in k for k in keys):
            sp = mdir / shard
            if sp.exists():
                reclaimed += sp.stat().st_size
                sp.unlink()
                n_del += 1
    if n_del:
        print(f"[Prep] Deleted {n_del} pure-PLE HF shards (reclaimed {reclaimed / 1e9:.2f} GB)!", flush=True)
    return reclaimed


def compact_skeleton_gguf(src_gguf: str | Path, dst_gguf: str | Path) -> Path:
    """Shrinks a 70.5 GB BF16 trunk GGUF into a ~2.3 GB compact skeleton GGUF by keeping ONLY
    the GGUF header, KV metadata, and untouched F32/BF16 tensors (omitting payloads for the
    230+ tensors that Stage 1 overwrites from HF safetensors)."""
    rt.add_engine_to_syspath()
    import build_qwen38_iq3xxs_gguf as bld

    src_p = Path(src_gguf)
    dst_p = Path(dst_gguf)
    tmp_p = dst_p.with_suffix(".gguf.tmp")
    alignment = 32
    tensors = []

    with open(src_p, "rb") as fin:
        magic = fin.read(4)
        assert magic == b"GGUF", f"Invalid GGUF magic: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", fin.read(20))
        assert ver == 3, f"Expected GGUF v3, got v{ver}"
        for _ in range(n_kv):
            key = bld.GGUFSkeletonWriter._read_str(fin)
            vt = struct.unpack("<I", fin.read(4))[0]
            val = bld.GGUFSkeletonWriter._skip_val(fin, vt)
            if key == "general.alignment" and isinstance(val, int):
                alignment = val
        kv_end = fin.tell()

        for _ in range(n_tensors):
            name = bld.GGUFSkeletonWriter._read_str(fin)
            nd = struct.unpack("<I", fin.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", fin.read(8 * nd))
            gtype, off = struct.unpack("<IQ", fin.read(12))
            tensors.append({
                "name": name,
                "dims": dims,
                "gtype": gtype,
                "orig_offset": off,
                "nbytes": bld.tensor_nbytes(dims, gtype),
                "replaced": _is_replaced_tensor(name),
            })
        orig_data_start = bld.align_up(fin.tell(), alignment)
        fin.seek(0)
        header_and_kv = fin.read(kv_end)

        tinfo_buf = bytearray()
        cur_rel = 0
        for t in tensors:
            if t["replaced"]:
                t["new_offset"] = 0
            else:
                t["new_offset"] = cur_rel
                cur_rel = bld.align_up(cur_rel + t["nbytes"], alignment)
            nb = t["name"].encode("utf-8")
            tinfo_buf.extend(struct.pack("<Q", len(nb)))
            tinfo_buf.extend(nb)
            tinfo_buf.extend(struct.pack("<I", len(t["dims"])))
            for d in t["dims"]:
                tinfo_buf.extend(struct.pack("<Q", int(d)))
            tinfo_buf.extend(struct.pack("<IQ", t["gtype"], t["new_offset"]))

        new_data_start = bld.align_up(len(header_and_kv) + len(tinfo_buf), alignment)
        total_size = new_data_start + cur_rel

        with open(tmp_p, "wb") as fout:
            fout.write(header_and_kv)
            fout.write(tinfo_buf)
            pad = new_data_start - fout.tell()
            if pad > 0:
                fout.write(b"\x00" * pad)
            if total_size > fout.tell():
                fout.seek(total_size - 1)
                fout.write(b"\x00")
            chunk_sz = 16 * 1024 * 1024
            for t in tensors:
                if t["replaced"]:
                    continue
                fin.seek(orig_data_start + t["orig_offset"])
                fout.seek(new_data_start + t["new_offset"])
                rem = t["nbytes"]
                while rem > 0:
                    buf = fin.read(min(chunk_sz, rem))
                    fout.write(buf)
                    rem -= len(buf)

    os.replace(tmp_p, dst_p)
    print(
        f"[Prep] Compacted skeleton {src_p.stat().st_size / 1e9:.2f} GB -> "
        f"{dst_p.stat().st_size / 1e9:.2f} GB ({sum(not t['replaced'] for t in tensors)} untouched tensors)",
        flush=True,
    )
    return dst_p


def _run(cmd: list[str], cwd: str | Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[Prep] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def download_hf_model(
    repo_id: str,
    local_dir: str | Path,
    *,
    hf_token: str | None = None,
    allow_patterns: list[str] | None = None,
    ple_ready: bool = False,
) -> Path:
    """Downloads a HuggingFace BF16 model repo using hf_xet fast streaming into local_dir."""
    os.environ["HF_HUB_ENABLE_HF_XET"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download

    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    token = hf_token or os.environ.get("HF_TOKEN") or None

    # Resumable fast-path check: require all shards unless BF16 PLE GGUF is already exported & verified!
    idx_file = dst / "model.safetensors.index.json"
    has_tok = any((dst / f).exists() for f in ("tokenizer.json", "tiktoken.model", "tokenizer.model"))
    if (dst / "config.json").exists() and idx_file.exists():
        wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        by_shard: dict[str, list[str]] = {}
        for k, s in wmap.items():
            by_shard.setdefault(s, []).append(k)
        req_shards = sorted(
            s for s, ks in by_shard.items()
            if (not ple_ready) or (not all("ngram_embedding" in k for k in ks))
        )
        if req_shards and all((dst / s).exists() and (dst / s).stat().st_size > 0 for s in req_shards):
            if not has_tok:
                print(f"[Prep] Fetching tiny tokenizer/code files (*.model, *.tiktoken, *.py) for {repo_id}...", flush=True)
                snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(dst),
                    token=token,
                    allow_patterns=["*.model", "*.tiktoken", "*.py", "tokenizer*", "*.json", "*.txt", "*.jinja"],
                    ignore_patterns=["*.safetensors", "*.gguf", "*.bin", "*.pt", "original/*"],
                )
            print(f"[Prep] Local HF model already complete at {dst} ({len(req_shards)} required shards)", flush=True)
            purge_hf_xet_cache(dst)
            return dst

    t0 = time.perf_counter()
    print(f"[Prep] Downloading {repo_id} -> {dst} (hf_xet enabled)...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dst),
        token=token,
        allow_patterns=allow_patterns or [
            "*.json",
            "*.safetensors",
            "*.model",
            "*.tiktoken",
            "*.py",
            "*.txt",
            "*.jinja",
            "tokenizer*",
            "merges.txt",
            "vocab*",
        ],
        ignore_patterns=["*.gguf", "*.bin", "*.pt", "original/*", "assets/*", "charts/*", "docs/*", "*.png", "*.webp"],
    )
    purge_hf_xet_cache(dst)
    print(f"[Prep] Downloaded {repo_id} in {time.perf_counter() - t0:.1f}s", flush=True)
    return dst


def build_llama_cpp(
    llama_dir: str | Path = "./work/llama.cpp",
    profile: rt.GpuProfile | None = None,
    *,
    repo_url: str = "https://github.com/ggml-org/llama.cpp.git",
    jobs: int | None = None,
    compile_binaries: bool = True,
) -> dict[str, Path]:
    """Clones llama.cpp (and compiles llama-server + llama-perplexity when compile_binaries=True)."""
    if profile is None:
        profile = rt.detect_gpu()
    ldir = Path(llama_dir)
    bdir = ldir / "build"
    srv = bdir / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    ppl = bdir / "bin" / ("llama-perplexity.exe" if os.name == "nt" else "llama-perplexity")
    conv = ldir / "convert_hf_to_gguf.py"

    if not compile_binaries:
        if not conv.exists():
            _run(["git", "clone", "--depth", "1", repo_url, str(ldir)])
        print(f"[Prep] llama.cpp converter ready (eval skipped; binary build omitted): {conv}", flush=True)
        return {"llama_dir": ldir, "llama_server": srv, "llama_perplexity": ppl, "convert_script": conv}

    if srv.exists() and ppl.exists() and conv.exists():
        print(f"[Prep] llama.cpp already built for {profile.sm_arch}: {srv}", flush=True)
        return {"llama_dir": ldir, "llama_server": srv, "llama_perplexity": ppl, "convert_script": conv}

    if not ldir.exists():
        _run(["git", "clone", "--depth", "1", repo_url, str(ldir)])

    n_jobs = int(jobs or max(4, (os.cpu_count() or 8)))
    t0 = time.perf_counter()
    print(f"[Prep] Building llama.cpp for CUDA arch {profile.cmake_cuda_arch} ({profile.sm_arch}) with -j{n_jobs}...", flush=True)
    _run([
        "cmake", "-S", str(ldir), "-B", str(bdir),
        "-DGGML_CUDA=ON",
        "-DGGML_CUDA_FA_ALL_QUANTS=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={profile.cmake_cuda_arch}",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_CURL=OFF",
    ])
    _run([
        "cmake", "--build", str(bdir),
        "--config", "Release",
        "--target", "llama-server", "llama-perplexity",
        "-j", str(n_jobs),
    ])
    if not srv.exists():
        # Fallback for multi-config generators
        alt_srv = bdir / "bin" / "Release" / srv.name
        alt_ppl = bdir / "bin" / "Release" / ppl.name
        if alt_srv.exists():
            srv, ppl = alt_srv, alt_ppl
    if not srv.exists():
        raise FileNotFoundError(f"llama-server binary not found after build: {srv}")
    print(f"[Prep] llama.cpp compiled in {time.perf_counter() - t0:.1f}s -> {srv}", flush=True)
    return {"llama_dir": ldir, "llama_server": srv, "llama_perplexity": ppl, "convert_script": conv}


def is_valid_unmerged_trunk40_skeleton(skel_path: str | Path) -> bool:
    """Checks that skeleton GGUF has the exact unmerged 40-layer trunk40 schema (no merged qkv_gate/hc_down_inject, no blk.40 MTP)."""
    sp = Path(skel_path)
    if not sp.exists() or sp.stat().st_size < 1_000_000 or sp.stat().st_size > 10_000_000_000:
        return False
    rt.add_engine_to_syspath()
    import build_qwen38_v2_sm120 as v2

    try:
        _, tmap = v2.read_gguf_tensor_map(str(sp))
    except Exception:
        return False
    must_have = (
        "token_embd.weight", "output.weight", "output_hc_norm.weight",
        "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight",
        "blk.0.hc_attn_down.weight", "blk.0.hc_attn_inject.weight",
        "blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight",
        "blk.39.ffn_down_exps.weight",
    )
    if not all(k in tmap for k in must_have):
        return False
    if any(k.startswith("blk.40.") or "down_inject" in k or "attn_qkv_gate" in k or "ssm_beta_alpha" in k for k in tmap):
        return False
    return True


def export_unmerged_trunk40_skeleton(
    model_dir: str | Path,
    skel_path: str | Path,
    llama_dir: str | Path,
) -> Path:
    """Exports an exact unmerged 40-layer compact trunk40 skeleton (~2.15 GB, ~15s, ZERO 70 GB temp file!).

    Uses mainline llama.cpp's convert_hf_to_gguf with:
      - Qwen4ExpTextModel._SHARED_INPUT_MERGES = ()  (preserves exact unmerged trunk40 tensor names!)
      - --no-ple --no-mtp --outtype bf16             (exact 40 layers, zero blk.40 MTP!)
      - Lazy skip of the 591 replaced tensor payloads (only writes the 430 untouched F32/BF16 tensors -> ~2.15 GB!)
      - Safe handling when the 10 pure-PLE HF shards have already been pruned.
    """
    mdir = Path(model_dir)
    sp = Path(skel_path)
    tmp_sp = sp.with_suffix(".compact.gguf.tmp")
    if tmp_sp.exists():
        tmp_sp.unlink()

    helper_code = r'''
import os, struct, sys
from pathlib import Path

llama_dir, model_dir, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, llama_dir)
sys.path.insert(0, os.path.join(llama_dir, "gguf-py"))

import gguf
from gguf.gguf_writer import GGUFWriter, WriterState
from conversion.qwen4exp import Qwen4ExpTextModel
import convert_hf_to_gguf as chg

REPLACED_SUFFIXES = (
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
    "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
    "attn_q.weight", "attn_output.weight",
    "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
    "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
)
def is_replaced(name: str) -> bool:
    return name == "output.weight" or any(name.endswith(s) for s in REPLACED_SUFFIXES)

# 1. Disable shared-input tensor merging so tensor names match stock trunk40 100%!
Qwen4ExpTextModel._SHARED_INPUT_MERGES = ()

# 2. Allow --no-ple even if pure-PLE HF shards were already pruned after ngram-BF16.gguf export
import json as _json
_orig_json_load = _json.load
def _filtered_json_load(fp, *a, **kw):
    obj = _orig_json_load(fp, *a, **kw)
    if isinstance(obj, dict) and isinstance(obj.get("weight_map"), dict) and str(getattr(fp, "name", "")).endswith("model.safetensors.index.json"):
        mdir_p = Path(fp.name).parent
        wm = obj["weight_map"]
        obj["weight_map"] = {
            k: s for k, s in wm.items()
            if (mdir_p / s).exists() or (".ngram_embedding.shard_" not in k)
        }
    return obj
_json.load = _filtered_json_load

_orig_prep = Qwen4ExpTextModel.prepare_tensors
def _safe_prep(self):
    if getattr(self, "no_ple", False):
        for k in [k for k in list(self.model_tensors) if ".ngram_embedding.shard_" in k]:
            self.model_tensors.pop(k, None)
        self._has_ple = True
        self._ple_row_dim = 128
    return _orig_prep(self)
Qwen4ExpTextModel.prepare_tensors = _safe_prep

# 3. Compact skeleton writer: emit exact header/KV/tensor-info for ALL 1,021 tensors,
#    but write payload ONLY for the 430 untouched tensors (offset=0 for the 591 replaced tensors -> ~2.15 GB in ~15s!)
def _compact_write_ti(self):
    assert self.fout is not None
    if self.state != WriterState.KV_DATA:
        self.write_kv_data_to_file()
    for fout, tensors in zip(self.fout, self.tensors):
        cur_rel = 0
        for name, ti in tensors.items():
            off = 0 if is_replaced(name) else cur_rel
            if not is_replaced(name):
                rem = ti.nbytes % self.data_alignment
                pad = 0 if rem == 0 else self.data_alignment - rem
                cur_rel += ti.nbytes + pad
            bname = name.encode("utf-8")
            fout.write(struct.pack("<Q", len(bname)))
            fout.write(bname)
            fout.write(struct.pack("<I", len(ti.shape)))
            for dim in reversed(ti.shape):
                fout.write(struct.pack("<Q", int(dim)))
            fout.write(struct.pack("<IQ", int(ti.dtype), off))
    self.state = WriterState.TI_DATA

def _compact_write_tensors(self, *, progress: bool = False):
    _compact_write_ti(self)
    assert self.fout is not None
    for fout in self.fout:
        self.write_padding(fout, fout.tell())
    for fout, tensors in zip(self.fout, self.tensors):
        for name, ti in tensors.items():
            if is_replaced(name):
                ti.tensor = None
                continue
            assert ti.tensor is not None
            ti.tensor.tofile(fout)
            self.write_padding(fout, ti.nbytes)
            ti.tensor = None
    self.state = WriterState.WEIGHTS

GGUFWriter.write_tensors_to_file = _compact_write_tensors

sys.argv = ["convert_hf_to_gguf.py", model_dir, "--no-ple", "--no-mtp", "--outtype", "bf16", "--outfile", out_file]
chg.main()
'''
    t0 = time.perf_counter()
    print(f"[Prep] Exporting unmerged 40-layer compact trunk40 skeleton -> {sp}...", flush=True)
    _run([sys.executable, "-c", helper_code, str(llama_dir), str(mdir), str(tmp_sp)])
    os.replace(tmp_sp, sp)
    if not is_valid_unmerged_trunk40_skeleton(sp):
        raise RuntimeError(f"Exported skeleton failed trunk40 schema validation: {sp}")
    print(f"[Prep] Compact unmerged trunk40 skeleton ready ({sp.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s!", flush=True)
    return sp


def export_mmproj_bf16(
    model_dir: str | Path,
    out_path: str | Path,
    llama_dir: str | Path,
) -> Path:
    """Exports the lossless BF16 multimodal vision projector (--mmproj --outtype bf16),
    safely skipping any pure-PLE HF shards that were already pruned after ngram-BF16 export."""
    mdir = Path(model_dir)
    op = Path(out_path)
    tmp_op = op.with_suffix(".gguf.tmp")
    if tmp_op.exists():
        tmp_op.unlink()

    helper_code = r'''
import json as _json, os, sys
from pathlib import Path

llama_dir, model_dir, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, llama_dir)
sys.path.insert(0, os.path.join(llama_dir, "gguf-py"))

_orig_json_load = _json.load
def _filtered_json_load(fp, *a, **kw):
    obj = _orig_json_load(fp, *a, **kw)
    if isinstance(obj, dict) and isinstance(obj.get("weight_map"), dict) and str(getattr(fp, "name", "")).endswith("model.safetensors.index.json"):
        mdir_p = Path(fp.name).parent
        wm = obj["weight_map"]
        obj["weight_map"] = {
            k: s for k, s in wm.items()
            if (mdir_p / s).exists() or ("ngram_embedding" not in k)
        }
    return obj
_json.load = _filtered_json_load

import convert_hf_to_gguf as chg
sys.argv = ["convert_hf_to_gguf.py", model_dir, "--mmproj", "--outtype", "bf16", "--outfile", out_file]
chg.main()
'''
    t0 = time.perf_counter()
    print(f"[Prep] Exporting BF16 vision projector -> {op.name}...", flush=True)
    _run([sys.executable, "-c", helper_code, str(llama_dir), str(mdir), str(tmp_op)])
    os.replace(tmp_op, op)
    print(f"[Prep] BF16 mmproj ready ({op.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s!", flush=True)
    return op


def convert_bf16_skeleton_and_ple(
    model_dir: str | Path,
    out_dir: str | Path,
    llama_dir: str | Path,
    tag: str,
) -> dict[str, Path]:
    """Converts HF Qwen4 BF16 weights into:
      1) Unmerged 40-layer compact trunk40 skeleton GGUF (~2.15 GB, zero blk.40 MTP, zero 70 GB temp!)
      2) BF16 PLE sidecar GGUF (--ple-only --outtype bf16) — NEVER Q8_0 PLE!
    """
    mdir = Path(model_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    conv = Path(llama_dir) / "convert_hf_to_gguf.py"
    if not conv.exists():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found at {conv}")

    skel_path = odir / f"{tag}-trunk-bf16.gguf"
    ple_path = odir / f"{tag}-ngram-BF16.gguf"

    if not ple_path.exists() or ple_path.stat().st_size < 1_000_000:
        tmp_ple = ple_path.with_suffix(".gguf.tmp")
        if tmp_ple.exists():
            tmp_ple.unlink()
        t0 = time.perf_counter()
        print(f"[Prep] Exporting BF16 PLE GGUF -> {ple_path}...", flush=True)
        _run([
            sys.executable, str(conv), str(mdir),
            "--ple-only", "--outtype", "bf16",
            "--outfile", str(tmp_ple),
        ])
        os.replace(tmp_ple, ple_path)
        print(f"[Prep] BF16 PLE ready ({ple_path.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        print(f"[Prep] Reusing existing BF16 PLE: {ple_path}", flush=True)

    # Strict BF16 PLE header verification (blocks Q8_0!)
    rt.assert_bf16_ple(ple_path, check_header=True)
    # Reclaim ~38-41 GB of pure-PLE HF safetensors immediately after BF16 PLE GGUF is verified!
    prune_pure_ple_hf_shards(mdir)

    if not is_valid_unmerged_trunk40_skeleton(skel_path):
        if skel_path.exists():
            print(f"[Prep] Existing {skel_path.name} has merged/MTP layout; regenerating clean unmerged trunk40 skeleton...", flush=True)
            skel_path.unlink()
        export_unmerged_trunk40_skeleton(mdir, skel_path, llama_dir)
    else:
        print(f"[Prep] Reusing valid compact unmerged trunk40 skeleton: {skel_path} ({skel_path.stat().st_size / 1e9:.2f} GB)", flush=True)

    return {"skeleton_gguf": skel_path, "ple_gguf": ple_path}


def cleanup_dir_safely(path: str | Path, label: str = "") -> None:
    """Reclaims temporary workspace directories safely."""
    p = Path(path)
    if not p.exists():
        return
    try:
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
        print(f"[Cleanup] Reclaimed {label or p} ({p})", flush=True)
    except Exception as exc:
        print(f"[Cleanup WARN] Failed removing {p}: {exc}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Prepare HF weights, llama.cpp binaries, and BF16 PLE/skeleton GGUFs.")
    p.add_argument("--repo-id", type=str, required=True)
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--work-dir", type=str, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--llama-dir", type=str, default="./work/llama.cpp")
    p.add_argument("--skip-llama-build", action="store_true")
    args = p.parse_args()

    profile = rt.detect_gpu()
    print(f"[Prep] Detected GPU: {profile.name} ({profile.sm_arch}, {profile.vram_gib:.1f} GiB VRAM, fp8={profile.supports_fp8})", flush=True)
    if not args.skip_llama_build:
        build_llama_cpp(args.llama_dir, profile)
    download_hf_model(args.repo_id, args.model_dir)
    convert_bf16_skeleton_and_ple(args.model_dir, args.work_dir, args.llama_dir, args.tag)


if __name__ == "__main__":
    main()
