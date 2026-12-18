"""GGUF metadata sanitizer and tensor-payload SHA-256 verifier.

Rewrites ONLY the GGUF header/KV metadata block to ensure every published quant carries:
  - Clean `general.name`, `general.basename`, `general.size_label`, `general.license`
  - Exact canonical GGML `general.file_type` matching the target tier
  - Zero stale donor `quantize.imatrix.*` or third-party provenance keys
while copying the entire aligned tensor data payload byte-for-byte and verifying an exact
SHA-256 match between source and output tensor payloads.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import struct
from typing import Any

# Canonical GGML LlamaFileType enum values (from llama.cpp / gguf-py)
TIER_FILE_TYPE: dict[str, int] = {
    # Mixed IQ + K tiers
    "IQ2_S":    28,  # MOSTLY_IQ2_S
    "IQ3_XXS":  23,  # MOSTLY_IQ3_XXS
    "IQ3_S":    26,  # MOSTLY_IQ3_S
    "IQ4_XS":   30,  # MOSTLY_IQ4_XS
    # Pure K-quant tiers (zero IQ lookup tables -> faster dequant on CPU/Metal/older GPUs)
    "Q2_K_XL":  10,  # MOSTLY_Q2_K
    "Q3_K_XXS": 11,  # MOSTLY_Q3_K_S
    "Q3_K":     12,  # MOSTLY_Q3_K_M
    "Q4_K_S":   14,  # MOSTLY_Q4_K_S
    "Q4_K_M":   15,  # MOSTLY_Q4_K_M
}

_SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_SCALAR_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _read_val(f, vt: int):
    if vt in _SCALAR_FMT:
        return struct.unpack(_SCALAR_FMT[vt], f.read(_SCALAR_SZ[vt]))[0]
    if vt == 8:
        return _read_str(f)
    if vt == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        if et in _SCALAR_SZ:
            raw = f.read(n * _SCALAR_SZ[et])
            return (et, n, raw)
        return (et, [_read_val(f, et) for _ in range(n)])
    raise ValueError(f"Unsupported GGUF KV value type: {vt}")


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_val(vt: int, val: Any) -> bytes:
    if vt in _SCALAR_FMT:
        return struct.pack(_SCALAR_FMT[vt], val)
    if vt == 8:
        return _pack_str(val)
    if vt == 9:
        et = val[0]
        if len(val) == 3 and isinstance(val[2], (bytes, bytearray)):
            return struct.pack("<IQ", et, val[1]) + val[2]
        items = val[1]
        return struct.pack("<IQ", et, len(items)) + b"".join(_pack_val(et, it) for it in items)
    raise ValueError(f"Unsupported GGUF KV value type: {vt}")


def _align_up(n: int, a: int) -> int:
    r = n % a
    return n if r == 0 else n + (a - r)


def sanitize_gguf(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    tier_name: str,
    model_name: str = "Qwen4-35B-A3B",
    method_tag: str = "FiskQ",
    license_id: str = "apache-2.0",
    file_type: int | None = None,
) -> dict[str, Any]:
    """Rewrites GGUF metadata cleanly and verifies 100% bit-exact tensor payload SHA-256."""
    src_p = Path(src_path)
    dst_p = Path(dst_path)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_p.with_suffix(".gguf.tmp")
    ft_id = int(file_type if file_type is not None else TIER_FILE_TYPE.get(tier_name, 23))

    with open(src_p, "rb") as fin:
        magic = fin.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {src_p}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", fin.read(20))
        if ver != 3:
            raise ValueError(f"Expected GGUF v3, got v{ver}")

        kvs: list[tuple[str, int, Any]] = []
        alignment = 32
        for _ in range(n_kv):
            k = _read_str(fin)
            vt = struct.unpack("<I", fin.read(4))[0]
            val = _read_val(fin, vt)
            if k == "general.alignment":
                alignment = int(val)
            kvs.append((k, vt, val))

        ti_start = fin.tell()
        for _ in range(n_tensors):
            _ = _read_str(fin)
            nd = struct.unpack("<I", fin.read(4))[0]
            fin.seek(8 * nd + 12, os.SEEK_CUR)
        ti_end = fin.tell()
        fin.seek(ti_start)
        ti_bytes = fin.read(ti_end - ti_start)
        src_data_start = _align_up(ti_end, alignment)

        # Strip stale donor imatrix / third-party provenance keys and set clean metadata
        drop_prefixes = ("quantize.imatrix.",)
        drop_exact = {
            "general.name", "general.file_type", "general.basename",
            "general.size_label", "general.license", "general.quantized_by",
        }
        new_kvs = [
            (k, vt, val) for (k, vt, val) in kvs
            if (k not in drop_exact) and (not any(k.startswith(p) for p in drop_prefixes))
        ]
        full_name = f"{model_name}-{method_tag}-{tier_name}" if method_tag else f"{model_name}-{tier_name}"
        new_kvs.extend([
            ("general.name", 8, full_name),
            ("general.basename", 8, model_name),
            ("general.size_label", 8, "35B-A3B"),
            ("general.license", 8, license_id),
            ("general.file_type", 4, ft_id),
        ])

        hdr = bytearray()
        hdr.extend(b"GGUF")
        hdr.extend(struct.pack("<IQQ", ver, n_tensors, len(new_kvs)))
        for k, vt, val in new_kvs:
            hdr.extend(_pack_str(k))
            hdr.extend(struct.pack("<I", vt))
            hdr.extend(_pack_val(vt, val))
        hdr.extend(ti_bytes)
        dst_data_start = _align_up(len(hdr), alignment)
        hdr.extend(b"\x00" * (dst_data_start - len(hdr)))

        src_payload_hash = hashlib.sha256()
        dst_file_hash = hashlib.sha256()
        dst_file_hash.update(hdr)

        fin.seek(src_data_start)
        payload_bytes = 0
        chunk_sz = 32 * 1024 * 1024
        with open(tmp_p, "wb") as fout:
            fout.write(hdr)
            while True:
                buf = fin.read(chunk_sz)
                if not buf:
                    break
                src_payload_hash.update(buf)
                dst_file_hash.update(buf)
                fout.write(buf)
                payload_bytes += len(buf)

    # Re-verify written tensor payload bytes bit-for-bit before atomic rename
    dst_payload_hash = hashlib.sha256()
    with open(tmp_p, "rb") as fchk:
        fchk.seek(dst_data_start)
        while True:
            buf = fchk.read(chunk_sz)
            if not buf:
                break
            dst_payload_hash.update(buf)

    if src_payload_hash.hexdigest() != dst_payload_hash.hexdigest():
        tmp_p.unlink(missing_ok=True)
        raise RuntimeError(f"Payload SHA-256 mismatch while sanitizing {src_p} -> {dst_p}!")

    os.replace(tmp_p, dst_p)
    return {
        "path": str(dst_p),
        "tier": tier_name,
        "file_type": ft_id,
        "size_bytes": dst_p.stat().st_size,
        "payload_bytes": payload_bytes,
        "payload_sha256": dst_payload_hash.hexdigest(),
        "file_sha256": dst_file_hash.hexdigest(),
    }
