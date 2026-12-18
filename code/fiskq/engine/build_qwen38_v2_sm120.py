import argparse
from collections import Counter
import json
import math
import os
import struct
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_gguf_formats_v2 as f2
import build_qwen38_iq3xxs_gguf as bld

torch.set_float32_matmul_precision("high")
QK_K = 256

# Ensure GGUFSkeletonWriter knows every GGML type used by Qwen3.8 + our 8-format ladder
bld.GGML_TYPE_SPEC.update({
    0:  (1, 4),      # F32
    1:  (1, 2),      # F16
    10: (256, 84),   # Q2_K
    12: (256, 144),  # Q4_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    30: (1, 2),      # BF16
})

# Empirically calibrated post-CD-VP error retention factors relative to fast imatrix
ETA_CD_V2 = {
    "IQ2_XXS": 0.64,
    "IQ2_XS":  0.66,
    "IQ2_S":   0.68,
    "Q2_K":    0.70,
    "IQ3_XXS": 0.70,
    "IQ3_S":   0.72,
    "IQ4_XS":  0.76,
    "Q4_K":    0.78,
}


# ---------------------------------------------------------------------------
# Self-Contained GGUF Raw Tensor Reader (F32 / BF16 skeleton tensors)
# ---------------------------------------------------------------------------
def read_gguf_tensor_map(path: str):
    """Parse GGUF v3 header and return (data_start, {name: (dims, gtype, rel_offset)})."""
    def _rstr(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    fmt_map = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
    }

    def _skip(f, vt):
        if vt in fmt_map:
            sz = struct.calcsize(fmt_map[vt])
            return struct.unpack(fmt_map[vt], f.read(sz))[0]
        if vt == 8:
            return _rstr(f)
        if vt == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et in fmt_map:
                f.seek(n * struct.calcsize(fmt_map[et]), os.SEEK_CUR)
                return None
            for _ in range(n):
                _skip(f, et)
            return None
        raise ValueError(f"Unsupported GGUF metadata value type: {vt}")

    align = 32
    tensors = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "Invalid GGUF magic"
        ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3, f"Expected GGUF v3, got v{ver}"
        for _ in range(n_kv):
            k = _rstr(f)
            vt = struct.unpack("<I", f.read(4))[0]
            val = _skip(f, vt)
            if k == "general.alignment" and isinstance(val, int):
                align = val
        for _ in range(n_t):
            name = _rstr(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, gt, off)
        data_start = ((f.tell() + align - 1) // align) * align
    return data_start, tensors


def load_gguf_unquantized_tensor(path: str, data_start: int, tmap: dict, name: str) -> torch.Tensor:
    dims, gt, off = tmap[name]
    py_shape = tuple(reversed(dims))
    n_elems = 1
    for d in py_shape:
        n_elems *= int(d)
    bpe = 4 if gt == 0 else (2 if gt in (1, 30) else None)
    assert bpe is not None, f"{name} is not F32/F16/BF16 (gtype={gt})"
    with open(path, "rb") as f:
        f.seek(data_start + off)
        buf = bytearray(f.read(n_elems * bpe))
    u8 = torch.frombuffer(buf, dtype=torch.uint8)
    if gt == 0:
        return u8.view(torch.float32).reshape(py_shape).clone()
    if gt == 30:
        return u8.view(torch.bfloat16).reshape(py_shape).clone()
    return u8.view(torch.float16).reshape(py_shape).clone()


# ---------------------------------------------------------------------------
# Haar-Orthogonal Global R1 Matrix (5120 x 5120) + Exact Norm Folding
# ---------------------------------------------------------------------------
def build_or_load_r1_matrix(hidden_size: int, path: str, device: torch.device, seed: int = 42) -> torch.Tensor:
    if os.path.exists(path):
        Q = torch.load(path, map_location=device, weights_only=True).float().contiguous()
        if Q.shape == (hidden_size, hidden_size):
            err = (Q.T @ Q - torch.eye(hidden_size, device=device)).abs().max().item()
            assert err < 1e-4, f"Cached R1 matrix failed orthogonality check: {err}"
            print(f"[R1] Loaded orthogonal rotation matrix {path} (ortho err={err:.2e})")
            return Q
    t0 = time.perf_counter()
    g = torch.Generator(device=device).manual_seed(seed)
    A = torch.randn((hidden_size, hidden_size), device=device, dtype=torch.float64, generator=g)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diagonal(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    err64 = (Q.T @ Q - torch.eye(hidden_size, device=device, dtype=torch.float64)).abs().max().item()
    assert err64 < 1e-11, f"QR orthogonality failed: {err64}"
    Q32 = Q.float().contiguous()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(Q32.cpu(), path)
    print(f"[R1] Generated {hidden_size}x{hidden_size} Haar-orthogonal Q in {time.perf_counter() - t0:.2f}s (fp64 err={err64:.2e}) -> {path}")
    return Q32


@torch.no_grad()
def extract_and_neutralize_rmsnorm(norm_mod: nn.Module, skel_w_f32: torch.Tensor = None):
    """
    Exact RMSNorm effective gain extraction (handles both standard w and Qwen3.5 1+w conventions).
    Sets norm_mod so it acts as identity gain (1.0) and returns gamma_eff (float32, on norm_mod's device).
    """
    dev = norm_mod.weight.device
    d = norm_mod.weight.numel()
    eps = float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6)))
    ones = torch.ones((1, 1, d), device=dev, dtype=norm_mod.weight.dtype)
    eff = norm_mod(ones).float().reshape(-1) * math.sqrt(1.0 + eps)
    if skel_w_f32 is not None:
        diff = (eff.cpu() - skel_w_f32.float()).abs().max().item()
        assert diff < 1e-2, f"RMSNorm mismatch vs GGUF skeleton: max_diff={diff:.6f}"
    offset = round(float((eff - norm_mod.weight.detach().float()).mean().item()))
    neutral_val = 1.0 - float(offset)
    norm_mod.weight.data.fill_(neutral_val)
    chk = norm_mod(ones).float().reshape(-1) * math.sqrt(1.0 + eps)
    assert (chk - 1.0).abs().max().item() < 1e-3, f"Failed to neutralize RMSNorm (offset={offset})"
    return eff


@torch.no_grad()
def apply_r1_to_layer(layer: nn.Module, is_lin: bool, Q: torch.Tensor,
                      skel_attn_norm: torch.Tensor = None,
                      skel_post_norm: torch.Tensor = None):
    """
    Fold input_layernorm & post_attention_layernorm and rotate all residual-touching linears by Q.
    Returns (gamma1, gamma2) in float32 on Q's device.
    """
    gamma1 = extract_and_neutralize_rmsnorm(layer.input_layernorm, skel_attn_norm)
    gamma2 = extract_and_neutralize_rmsnorm(layer.post_attention_layernorm, skel_post_norm)

    def _rot_in(mod, gamma):
        W = mod.weight.detach().float()
        W_rot = (W * gamma.unsqueeze(0)) @ Q
        mod.weight.data.copy_(W_rot.to(mod.weight.dtype))

    def _rot_out(mod):
        W = mod.weight.detach().float()
        W_rot = Q.T @ W
        mod.weight.data.copy_(W_rot.to(mod.weight.dtype))

    if is_lin:
        _rot_in(layer.linear_attn.in_proj_qkv, gamma1)
        _rot_in(layer.linear_attn.in_proj_z, gamma1)
        _rot_in(layer.linear_attn.in_proj_a, gamma1)
        _rot_in(layer.linear_attn.in_proj_b, gamma1)
        _rot_out(layer.linear_attn.out_proj)
    else:
        _rot_in(layer.self_attn.q_proj, gamma1)
        _rot_in(layer.self_attn.k_proj, gamma1)
        _rot_in(layer.self_attn.v_proj, gamma1)
        _rot_out(layer.self_attn.o_proj)

    _rot_in(layer.mlp.gate_proj, gamma2)
    _rot_in(layer.mlp.up_proj, gamma2)
    _rot_out(layer.mlp.down_proj)
    return gamma1, gamma2


@torch.no_grad()
def verify_r1_layer_parity(layer: nn.Module, idx: int, lt: str, is_lin: bool,
                           Q: torch.Tensor, rotary_emb: nn.Module, device: torch.device,
                           skel_attn_norm: torch.Tensor, skel_post_norm: torch.Tensor):
    """Run a 1x64 test forward before & after R1 folding to guarantee exact functional equivalence."""
    g = torch.Generator(device=device).manual_seed(100 + idx)
    x0 = torch.randn((1, 64, Q.shape[0]), device=device, dtype=torch.bfloat16, generator=g) * 0.5
    pos_ids = torch.arange(64, device=device).unsqueeze(0)
    pos_emb = rotary_emb(x0, pos_ids)
    mask = core.make_layer_mask(lt, 1, 64, torch.bfloat16, device)

    y_orig = layer(x0, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
    if isinstance(y_orig, tuple):
        y_orig = y_orig[0]
    y_orig = y_orig.float()

    gamma1, gamma2 = apply_r1_to_layer(layer, is_lin, Q, skel_attn_norm, skel_post_norm)

    x_rot = (x0.float() @ Q).to(torch.bfloat16)
    y_rot = layer(x_rot, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
    if isinstance(y_rot, tuple):
        y_rot = y_rot[0]
    y_rot = y_rot.float()

    y_expected = y_orig @ Q
    rel_err = ((y_rot - y_expected).norm() / (y_expected.norm() + 1e-12)).item()
    print(f"[R1 Parity] Layer {idx} ({'lin' if is_lin else 'att'}): rel_L2_err = {rel_err:.5f} (BF16 exactness check)")
    assert rel_err < 0.02, f"R1 parity check failed on layer {idx}: rel_err={rel_err}"
    return gamma1, gamma2


# ---------------------------------------------------------------------------
# Diverse Calibration Loader (FineWeb-Edu + Code + Math, Zero WikiText Leak)
# ---------------------------------------------------------------------------
def _stream_chunks(tokenizer, ds, text_fn, need_seqs: int, seq_len: int, min_chars: int = 400):
    chunks = []
    got = 0
    for row in ds:
        txt = (text_fn(row) or "").strip()
        if len(txt) < min_chars:
            continue
        ids = tokenizer(txt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        if ids.numel() < seq_len:
            continue
        take = min(ids.numel() // seq_len, need_seqs - got)
        if take <= 0:
            break
        chunks.append(ids[:take * seq_len].view(take, seq_len))
        got += take
        if got >= need_seqs:
            break
    return torch.cat(chunks, dim=0) if chunks else torch.empty((0, seq_len), dtype=torch.long)


def load_diverse_calibration_tokens(tokenizer, calib: str, n_train: int, seq_len: int):
    if calib == "wikitext":
        return bld.load_calibration_tokens(tokenizer, "wikitext", n_train, seq_len)

    if calib == "fineweb":
        return bld.load_calibration_tokens(tokenizer, "fineweb", n_train, seq_len)

    # Default "mixed": ~60% FineWeb-Edu, ~20% Code, ~20% Math (with automatic fallback)
    n_code = max(1, n_train // 5)
    n_math = max(1, n_train // 5)
    n_web = n_train - n_code - n_math
    parts = []

    # 1. Code stream
    code_got = torch.empty((0, seq_len), dtype=torch.long)
    for ds_name, cfg, tfn in [
        ("bigcode/the-stack-smol", "data/python", lambda r: r.get("content", "")),
        ("HuggingFaceTB/smollm-corpus", "python-edu", lambda r: r.get("text", "")),
        ("iamtarun/python_code_instructions_18k_alpaca", None, lambda r: (r.get("instruction", "") + "\n" + r.get("output", ""))),
    ]:
        try:
            print(f"[Calib] Streaming {n_code}x{seq_len} code tokens from {ds_name}...")
            ds = load_dataset(ds_name, cfg, split="train", streaming=True) if cfg else load_dataset(ds_name, split="train", streaming=True)
            code_got = _stream_chunks(tokenizer, ds, tfn, n_code, seq_len, min_chars=300)
            if code_got.shape[0] > 0:
                print(f"  got {code_got.shape[0]} code sequences from {ds_name}")
                break
        except Exception as e:
            print(f"  code source {ds_name} skipped ({e})")
    if code_got.shape[0] > 0:
        parts.append(code_got)

    # 2. Math stream
    math_got = torch.empty((0, seq_len), dtype=torch.long)
    for ds_name, cfg, tfn in [
        ("nvidia/OpenMathInstruct-2", None, lambda r: (r.get("problem", "") + "\n" + r.get("generated_solution", ""))),
        ("TIGER-Lab/MathInstruct", None, lambda r: (r.get("instruction", "") + "\n" + r.get("output", ""))),
        ("openai/gsm8k", "main", lambda r: (r.get("question", "") + "\n" + r.get("answer", ""))),
    ]:
        try:
            print(f"[Calib] Streaming {n_math}x{seq_len} math tokens from {ds_name}...")
            ds = load_dataset(ds_name, cfg, split="train", streaming=True) if cfg else load_dataset(ds_name, split="train", streaming=True)
            # Concatenate shorter math problems into seq_len blocks
            buf = []
            buf_len = 0
            m_chunks = []
            for row in ds:
                txt = (tfn(row) or "").strip()
                if len(txt) < 80:
                    continue
                ids = tokenizer(txt + "\n\n", return_tensors="pt", add_special_tokens=False)["input_ids"][0]
                buf.append(ids)
                buf_len += ids.numel()
                if buf_len >= seq_len:
                    cat = torch.cat(buf, dim=0)
                    take = min(cat.numel() // seq_len, n_math - len(m_chunks))
                    for k in range(take):
                        m_chunks.append(cat[k * seq_len:(k + 1) * seq_len])
                    rem = cat[take * seq_len:]
                    buf = [rem] if rem.numel() > 0 else []
                    buf_len = rem.numel()
                    if len(m_chunks) >= n_math:
                        break
            if m_chunks:
                math_got = torch.stack(m_chunks[:n_math], dim=0)
                print(f"  got {math_got.shape[0]} math sequences from {ds_name}")
                break
        except Exception as e:
            print(f"  math source {ds_name} skipped ({e})")
    if math_got.shape[0] > 0:
        parts.append(math_got)

    # 3. Fill remainder with FineWeb-Edu
    rem_web = n_train - sum(p.shape[0] for p in parts)
    web_got = bld.load_calibration_tokens(tokenizer, "fineweb", rem_web, seq_len)
    parts.append(web_got)

    # Interleave so both contiguous halves (Empirical Bayes split!) have identical domain mix
    all_ids = torch.cat(parts, dim=0)[:n_train]
    g = torch.Generator().manual_seed(1234)
    perm = torch.randperm(all_ids.shape[0], generator=g)
    all_ids = all_ids[perm].contiguous()
    print(f"[Calib] Ready: {all_ids.shape[0]}x{all_ids.shape[1]} = {all_ids.numel():,} mixed tokens "
          f"(web={web_got.shape[0]}, code={code_got.shape[0]}, math={math_got.shape[0]})")
    return all_ids


def load_hf_tensor(model_dir, weight_map, key, device, dtype=torch.bfloat16):
    shard = os.path.join(model_dir, weight_map[key])
    with safe_open(shard, framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(device=device, dtype=dtype)


@torch.no_grad()
def forward_layer_cpu(blk, X_cpu, rotary_emb, lt, micro_bs, device):
    n_seq, seq_len, d = X_cpu.shape
    out_cpu = torch.empty_like(X_cpu)
    for s in range(0, n_seq, micro_bs):
        e = min(n_seq, s + micro_bs)
        bs = e - s
        x = X_cpu[s:e].to(device=device, dtype=torch.bfloat16)
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bs, -1)
        pos_emb = rotary_emb(x, pos_ids)
        mask = core.make_layer_mask(lt, bs, seq_len, torch.bfloat16, device)
        y = blk(x, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
        if isinstance(y, tuple):
            y = y[0]
        out_cpu[s:e].copy_(y.to("cpu", dtype=torch.bfloat16))
    return out_cpu


# ---------------------------------------------------------------------------
# Pass 1: Rotated-Basis Streaming Reverse-Mode KL-Fisher + 8-Format Probe
# ---------------------------------------------------------------------------
def run_kl_fisher_probe_v2(model_dir, text_cfg, loader, eng, fisher_ids, v_perm, Q,
                           skel_path, skel_data_start, skel_tmap, device, micro_bs=2):
    layer_types = text_cfg.layer_types
    n_layers = len(layer_types)
    n_seq, seq_len = fisher_ids.shape
    n_tok = float(n_seq * seq_len)
    rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    n_kh = int(text_cfg.linear_num_key_heads)
    d_k = int(text_cfg.linear_key_head_dim)
    qk_rows = 2 * n_kh * d_k

    # 1. Forward BF16 stream in rotated basis (saves 64 residual checkpoints in CPU RAM)
    print(f"\n[Pass 1/2] Forward rotated BF16 stream ({n_seq}x{seq_len} = {int(n_tok):,} tokens, micro_bs={micro_bs})...")
    t0 = time.perf_counter()
    with torch.no_grad():
        emb_w = load_hf_tensor(model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
        X = (emb_w[fisher_ids].float().to(device) @ Q).to("cpu", dtype=torch.bfloat16).contiguous()
        del emb_w

    X_ckpts = [None] * n_layers
    for idx in range(n_layers):
        X_ckpts[idx] = X
        lt = layer_types[idx]
        is_lin = (lt == "linear_attention")
        blk = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx)
        loader.load_into_module(blk, f"model.language_model.layers.{idx}.")
        blk.to(device).eval()
        if Q is not None:
            if idx in (0, 3):
                sn1 = load_gguf_unquantized_tensor(skel_path, skel_data_start, skel_tmap, f"blk.{idx}.attn_norm.weight")
                sn2 = load_gguf_unquantized_tensor(skel_path, skel_data_start, skel_tmap, f"blk.{idx}.post_attention_norm.weight")
                verify_r1_layer_parity(blk, idx, lt, is_lin, Q, rotary_emb, device, sn1, sn2)
            else:
                apply_r1_to_layer(blk, is_lin, Q)
        X = forward_layer_cpu(blk, X, rotary_emb, lt, micro_bs=micro_bs, device=device)
        del blk
        torch.cuda.empty_cache()
        if (idx + 1) % 16 == 0:
            print(f"  forward {idx + 1:2d}/{n_layers} ({time.perf_counter() - t0:.1f}s)")

    # 2. Exact unbiased KL-Fisher seed gradient at lm_head in rotated basis
    print("[Pass 1/2] Sampling unbiased KL-Fisher gradients at lm_head...")
    norm_mod = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    loader.load_into_module(norm_mod, "model.language_model.norm.")
    norm_mod.to(device).eval()
    for p in norm_mod.parameters():
        p.requires_grad_(False)
    sn_out = load_gguf_unquantized_tensor(skel_path, skel_data_start, skel_tmap, "output_norm.weight")
    gamma_f = extract_and_neutralize_rmsnorm(norm_mod, sn_out) if Q is not None else None

    lm_key = next(
        cand for cand in ("lm_head.weight", "model.language_model.lm_head.weight", "model.language_model.embed_tokens.weight")
        if cand in loader.weight_map
    )
    W_lm = load_hf_tensor(model_dir, loader.weight_map, lm_key, device, dtype=torch.bfloat16)
    if Q is not None:
        W_lm = ((W_lm.float() * gamma_f.unsqueeze(0)) @ Q).to(torch.bfloat16).contiguous()

    G_cur = torch.empty((n_seq, seq_len, text_cfg.hidden_size), dtype=torch.float32)
    gen = torch.Generator(device=device).manual_seed(42)
    tok_chunk = 256
    for s in range(0, n_seq, micro_bs):
        e = min(n_seq, s + micro_bs)
        x_seq = X[s:e].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
        h_norm = norm_mod(x_seq)
        h_flat = h_norm.detach().reshape(-1, text_cfg.hidden_size)
        g_h_flat = torch.empty_like(h_flat, dtype=torch.float32)
        with torch.no_grad():
            for c0 in range(0, h_flat.shape[0], tok_chunk):
                c1 = min(h_flat.shape[0], c0 + tok_chunk)
                logits = torch.mm(h_flat[c0:c1], W_lm.T).float()
                probs = torch.softmax(logits, dim=-1)
                y_tilde = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                probs[torch.arange(c1 - c0, device=device), y_tilde] -= 1.0
                g_h_flat[c0:c1] = torch.mm(probs.to(torch.bfloat16), W_lm).float()
        gh = g_h_flat.view_as(h_norm)
        rms = float(gh.pow(2).mean().sqrt().item())
        sc = 1.0 / max(rms, 1e-12)
        h_norm.backward((gh * sc).to(torch.bfloat16))
        G_cur[s:e] = torch.nan_to_num(x_seq.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0).cpu()
        del x_seq, h_norm, h_flat, g_h_flat, gh
    del W_lm, norm_mod, X
    torch.cuda.empty_cache()

    # 3. Reverse stream (63 -> 0) + 8-format sensitivity probes in rotated basis
    print(f"[Pass 1/2] Reverse KL-Fisher stream + 8-format sensitivity probe (63 -> 0, micro_bs={micro_bs})...")
    t_rev = time.perf_counter()
    probe_records = {}

    for idx in range(n_layers - 1, -1, -1):
        lt = layer_types[idx]
        is_lin = (lt == "linear_attention")
        X_in = X_ckpts[idx]
        X_ckpts[idx] = None

        blk = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx)
        loader.load_into_module(blk, f"model.language_model.layers.{idx}.")
        blk.to(device).eval()
        if Q is not None:
            apply_r1_to_layer(blk, is_lin, Q)
        for p in blk.parameters():
            p.requires_grad_(False)

        mods = dict(blk.named_modules())
        target_names = [n for grp in core.get_stream_groups(lt) for n in grp]
        I_acc = {n: torch.zeros(mods[n].in_features, device=device, dtype=torch.float32) for n in target_names}
        F_acc = {n: torch.zeros(mods[n].out_features, device=device, dtype=torch.float32) for n in target_names}
        cur_sc = [1.0]
        handles = []

        def make_fwd_hook(tname, d_in, d_out):
            def _fwd(_, inp, out):
                x2 = inp[0].detach().reshape(-1, d_in).float()
                I_acc[tname].add_((x2 * x2).sum(dim=0))
                def _bwd(g):
                    inv_sc = 1.0 / cur_sc[0]
                    g2 = g.detach().reshape(-1, d_out).float() * inv_sc
                    F_acc[tname].add_((g2 * g2).sum(dim=0))
                out.register_hook(_bwd)
            return _fwd

        for n in target_names:
            handles.append(mods[n].register_forward_hook(make_fwd_hook(n, mods[n].in_features, mods[n].out_features)))

        try:
            for s in range(0, n_seq, micro_bs):
                e = min(n_seq, s + micro_bs)
                bs = e - s
                x_seq = X_in[s:e].to(device=device, dtype=torch.bfloat16).detach().requires_grad_(True)
                pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bs, -1)
                pos_emb = rotary_emb(x_seq, pos_ids)
                mask = core.make_layer_mask(lt, bs, seq_len, torch.bfloat16, device)
                out = blk(x_seq, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
                if isinstance(out, tuple):
                    out = out[0]
                g_slice = G_cur[s:e].to(device=device, dtype=torch.float32)
                rms = float(g_slice.pow(2).mean().sqrt().item())
                sc = 1.0 / max(rms, 1e-12)
                cur_sc[0] = sc
                out.backward((g_slice * sc).to(torch.bfloat16))
                G_cur[s:e] = torch.nan_to_num(x_seq.grad.detach().float() / sc, nan=0.0, posinf=0.0, neginf=0.0).cpu()
                del x_seq, out, g_slice
        finally:
            for h in handles:
                h.remove()

        # Fast 8-format GPU probes while rotated layer weights are resident
        with torch.no_grad():
            for n in target_names:
                gname = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[n]}"
                W_hf = mods[n].weight.detach().float()
                I_vec = (I_acc[n] / n_tok).clamp(min=1e-12)
                F_vec = (F_acc[n] / n_tok).clamp(min=0.0)

                if n == "linear_attn.in_proj_z":
                    W_use, I_use, F_use = W_hf[v_perm].contiguous(), I_vec, F_vec[v_perm].contiguous()
                elif n == "linear_attn.in_proj_qkv":
                    W_use = torch.cat([W_hf[:qk_rows], W_hf[qk_rows:][v_perm]], dim=0).contiguous()
                    I_use = I_vec
                    F_use = torch.cat([F_vec[:qk_rows], F_vec[qk_rows:][v_perm]], dim=0).contiguous()
                elif n == "linear_attn.out_proj":
                    W_use, I_use, F_use = W_hf[:, v_perm].contiguous(), I_vec[v_perm].contiguous(), F_vec
                else:
                    W_use, I_use, F_use = W_hf.contiguous(), I_vec, F_vec

                n_elems = int(W_use.numel())
                cands = {}
                for fmt in f2.LADDER_V2:
                    _, W_in = eng.quantize_imatrix_fast(fmt, W_use, I_use)
                    err = (W_in - W_use).pow_(2)
                    kl_est = 0.5 * ETA_CD_V2[fmt] * float(((err @ I_use) * F_use).sum().item())
                    cands[fmt] = {
                        "bytes": (n_elems // QK_K) * f2.FORMAT_META_V2[fmt]["bytes"],
                        "kl": kl_est,
                    }
                    del W_in, err
                probe_records[gname] = {
                    "layer": idx,
                    "hf_name": n,
                    "n_elems": n_elems,
                    "fisher_norm": float(F_use.sum().item()),
                    "formats": cands,
                }
                del W_hf, W_use, I_vec, F_vec, I_use, F_use

        del blk, I_acc, F_acc, X_in
        torch.cuda.empty_cache()

        done = n_layers - idx
        if done % 8 == 0 or idx == 0:
            el = time.perf_counter() - t_rev
            eta = (el / done) * (n_layers - done)
            print(f"  reverse+probe {done:2d}/{n_layers} | elapsed={el/60:4.1f}m ETA={eta/60:4.1f}m")

    del G_cur
    return probe_records


# ---------------------------------------------------------------------------
# Exact Lagrangian Marginal-Gain Multiple-Choice Knapsack Solver
# ---------------------------------------------------------------------------
def solve_mckp_allocation_v2(probe_records: dict, budget_bytes: int):
    items = []
    for gname, rec in probe_records.items():
        raw = [(fmt, rec["formats"][fmt]["bytes"], rec["formats"][fmt]["kl"]) for fmt in f2.LADDER_V2]
        raw.sort(key=lambda x: x[1])
        pruned = [raw[0]]
        for fmt, b, kl in raw[1:]:
            if kl < pruned[-1][2]:
                pruned.append((fmt, b, kl))
        items.append((gname, pruned))

    min_b = sum(p[0][1] for _, p in items)
    max_b = sum(p[-1][1] for _, p in items)
    target = max(min_b, min(max_b, int(budget_bytes)))

    def eval_lambda(lam):
        chosen = []
        tot_b = 0
        for _, opts in items:
            best_k = min(range(len(opts)), key=lambda k: opts[k][2] + lam * opts[k][1])
            chosen.append(best_k)
            tot_b += opts[best_k][1]
        return chosen, tot_b

    lam_lo, lam_hi = 0.0, 1e-12
    while eval_lambda(lam_hi)[1] > target and lam_hi < 1e20:
        lam_hi *= 4.0
    for _ in range(70):
        mid = 0.5 * (lam_lo + lam_hi)
        _, b_mid = eval_lambda(mid)
        if b_mid > target:
            lam_lo = mid
        else:
            lam_hi = mid

    chosen, cur_b = eval_lambda(lam_hi)
    rem = target - cur_b
    while rem > 0:
        best_move = None
        best_gain = -1.0
        for i, (_, opts) in enumerate(items):
            k = chosen[i]
            for nk in range(k + 1, len(opts)):
                db = opts[nk][1] - opts[k][1]
                if 0 < db <= rem:
                    gain = (opts[k][2] - opts[nk][2]) / float(db)
                    if gain > best_gain:
                        best_gain = gain
                        best_move = (i, nk, db)
        if best_move is None:
            break
        i, nk, db = best_move
        chosen[i] = nk
        cur_b += db
        rem -= db

    alloc = {}
    tot_kl = 0.0
    for (gname, opts), k in zip(items, chosen):
        fmt, _, kl = opts[k]
        alloc[gname] = fmt
        tot_kl += kl
    return alloc, cur_b, tot_kl


# ---------------------------------------------------------------------------
# Cross-Stream GPTAQ Hessian Helper + SwiGLU Scaling Search
# ---------------------------------------------------------------------------
@torch.no_grad()
def finalize_eb_and_gptaq(H_a, n_a, H_b, n_b, H_fq, beta: float):
    """
    Computes EB-shrunk H_reg, H_diag, alpha and (if beta > 0) returns
    H_eff = H_reg + beta * S_alpha(H_fq - H_qq) in-place inside H_fq.
    """
    if H_fq is not None and beta > 0.0:
        H_fq.sub_(H_a).sub_(H_b)  # now H_fq == H_fq_orig - H_qq
    H_reg, H_diag, alpha = bld.compute_eb_shrunk_hessian_lowmem(H_a, n_a, H_b, n_b)
    if H_fq is None or beta <= 0.0:
        return H_reg, H_diag, alpha, None
    d_diag = H_fq.diagonal().clone()
    H_fq.mul_(1.0 - alpha)
    H_fq.diagonal().copy_(d_diag)
    del d_diag
    H_fq.mul_(beta).add_(H_reg)  # H_fq is now H_eff
    return H_reg, H_diag, alpha, H_fq


@torch.no_grad()
def find_best_swiglu_scale(W_down_fp32: torch.Tensor, a_sq: torch.Tensor, fmt_down: str, eng):
    """
    Exact SwiGLU diagonal scaling search for down_proj:
      up_proj <- diag(s^-1) up_proj,  down_proj <- down_proj diag(s)
    Zero extra error on up_proj (row-wise scaled in GGUF); strictly minimizes down_proj error.
    """
    a_rms = a_sq.clamp(min=1e-12).sqrt()
    a_med = a_rms.median().clamp(min=1e-8)
    ratio = (a_rms / a_med).clamp(min=1e-4, max=1e4)

    best_gamma = 0.0
    best_s = torch.ones_like(a_rms)
    best_loss = float("inf")

    for gamma in (0.0, 0.20, 0.35, 0.50, 0.65, 0.80):
        s = torch.ones_like(a_rms) if gamma == 0.0 else ratio.pow(gamma).clamp(min=0.125, max=8.0)
        W_s = (W_down_fp32 * s.unsqueeze(0)).contiguous()
        I_s = (a_sq / (s * s)).clamp(min=1e-12)
        _, W_sq = eng.quantize_imatrix_fast(fmt_down, W_s, I_s)
        loss = float(((W_sq - W_s).pow_(2) @ I_s).sum().item())
        del W_s, W_sq
        if loss < best_loss:
            best_loss = loss
            best_gamma = gamma
            best_s = s
    return best_s, best_gamma


@torch.no_grad()
def quantize_large_vocab_matrix(W_cpu_bf16, fmt, eng, H_reg, H_diag, Q=None, gamma_in=None,
                                H_eff=None, use_cd=False, sweeps=3, row_chunk=16384):
    d_out, _ = W_cpu_bf16.shape
    dev = eng.device
    chunks_raw = []
    for r0 in range(0, d_out, row_chunk):
        r1 = min(d_out, r0 + row_chunk)
        W_c = W_cpu_bf16[r0:r1].to(device=dev, dtype=torch.float32)
        if gamma_in is not None:
            W_c.mul_(gamma_in.unsqueeze(0))
        if Q is not None:
            W_c = torch.mm(W_c, Q)
        W_c = W_c.contiguous()
        if use_cd:
            HW_t = torch.mm(W_c, H_eff) if H_eff is not None else None
            raw_c, _ = eng.quantize_cd_vp(fmt, W_c, H_reg, H_diag, sweeps=sweeps, HW_target=HW_t)
            del HW_t
        else:
            raw_c, _ = eng.quantize_imatrix_fast(fmt, W_c, H_diag)
        chunks_raw.append(raw_c.cpu())
        del W_c, raw_c
        torch.cuda.empty_cache()
    return torch.cat(chunks_raw, dim=0).contiguous()


# ---------------------------------------------------------------------------
# Main 64-Layer v2 Builder
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--skeleton-gguf", type=str, default="")
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--target-bpw", type=float, default=3.00)
    p.add_argument("--emb-fmt", type=str, default="IQ2_S", choices=f2.LADDER_V2)
    p.add_argument("--head-fmt", type=str, default="IQ4_XS", choices=f2.LADDER_V2)
    p.add_argument("--calib", type=str, choices=["mixed", "fineweb", "wikitext"], default="mixed")
    p.add_argument("--n-fisher", type=int, default=16)
    p.add_argument("--n-train", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-seqs", type=int, default=2)
    p.add_argument("--sweeps", type=int, default=4)
    p.add_argument("--gptaq-beta", type=float, default=0.25)
    p.add_argument("--no-r1", action="store_true", help="Disable Global R1 residual rotation (keeps unmodified mmproj)")
    p.add_argument("--no-swiglu-scale", action="store_true")
    p.add_argument("--r1-path", type=str, default="")
    p.add_argument("--probe-cache", type=str, default="")
    p.add_argument("--teacher-cache", type=str, default="")
    p.add_argument("--recompute-probe", action="store_true")
    args = p.parse_args()

    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    use_r1 = not args.no_r1
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | Target: {args.target_bpw:.2f} bpw | "
          f"8-format v2 (R1={use_r1}, SwiGLU={not args.no_swiglu_scale}, GPTAQ_beta={args.gptaq_beta})")

    eng = f2.SM120EightFormatEngine(device)
    config = AutoConfig.from_pretrained(args.model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    layer_types = text_cfg.layer_types
    n_layers = len(layer_types)
    hidden_size = int(text_cfg.hidden_size)

    n_kh = int(text_cfg.linear_num_key_heads)
    n_vh = int(text_cfg.linear_num_value_heads)
    d_k = int(text_cfg.linear_key_head_dim)
    d_v = int(text_cfg.linear_value_head_dim)
    v_per_k = n_vh // n_kh
    qk_rows = 2 * n_kh * d_k
    v_dim = n_vh * d_v
    v_perm = torch.arange(v_dim, device=device, dtype=torch.long).view(n_kh, v_per_k, d_v).permute(1, 0, 2).reshape(-1)
    inv_v_perm = torch.argsort(v_perm)

    Q = build_or_load_r1_matrix(hidden_size, args.r1_path, device) if use_r1 else None
    skel_data_start, skel_tmap = read_gguf_tensor_map(args.skeleton_gguf)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    loader = core.ShardedWeightsLoader(args.model_dir)
    train_ids = load_diverse_calibration_tokens(tokenizer, args.calib, max(args.n_train, args.n_fisher), args.seq_len)

    # ---- Pass 1: KL-Fisher + 8-Format Probe ----
    if os.path.exists(args.probe_cache) and not args.recompute_probe:
        print(f"[Pass 1/2] Loading cached v2 KL-Fisher probe from {args.probe_cache}")
        with open(args.probe_cache, "r", encoding="utf-8") as f:
            probe_records = json.load(f)
    else:
        probe_records = run_kl_fisher_probe_v2(
            args.model_dir, text_cfg, loader, eng, train_ids[:args.n_fisher], v_perm, Q,
            args.skeleton_gguf, skel_data_start, skel_tmap, device, micro_bs=args.batch_seqs,
        )
        with open(args.probe_cache, "w", encoding="utf-8") as f:
            json.dump(probe_records, f, indent=2)
        print(f"[Pass 1/2] Saved v2 KL-Fisher probe cache to {args.probe_cache}")

    # ---- Exact 8-Format MCKP Budget Solve ----
    total_params = 0
    fixed_bytes = 0
    for tname, (dims, gt, _) in skel_tmap.items():
        ne = 1
        for d in dims:
            ne *= int(d)
        total_params += ne
        if tname == "token_embd.weight":
            fixed_bytes += (ne // QK_K) * f2.FORMAT_META_V2[args.emb_fmt]["bytes"]
        elif tname == "output.weight":
            fixed_bytes += (ne // QK_K) * f2.FORMAT_META_V2[args.head_fmt]["bytes"]
        elif tname not in probe_records:
            fixed_bytes += bld.tensor_nbytes(dims, gt)

    target_total_bytes = int(round(total_params * args.target_bpw / 8.0))
    linear_budget_bytes = target_total_bytes - fixed_bytes
    t_knap = time.perf_counter()
    alloc, linear_bytes, _ = solve_mckp_allocation_v2(probe_records, linear_budget_bytes)
    actual_bpw = 8.0 * (fixed_bytes + linear_bytes) / float(total_params)
    counts = Counter(alloc.values())

    print(f"\n[MCKP] Solved 8-format allocation in {(time.perf_counter() - t_knap)*1000:.1f} ms | "
          f"Whole-file bpw: {actual_bpw:.4f} ({(fixed_bytes + linear_bytes)/1e9:.2f} GB)")
    print("  400-linear histogram:", ", ".join(f"{k}={counts[k]}" for k in f2.LADDER_V2 if counts[k] > 0))
    print(f"  Embeddings: token_embd={args.emb_fmt}, output={args.head_fmt} (fresh BF16, R1={use_r1})")
    role_bpw = {}
    for gname, fmt in alloc.items():
        role = gname.split(".", 2)[2]
        role_bpw.setdefault(role, []).append(f2.FORMAT_META_V2[fmt]["bpw"])
    print("  Avg bpw by role:", ", ".join(f"{r}={sum(v)/len(v):.2f}" for r, v in sorted(role_bpw.items())))

    alloc_txt = os.path.splitext(args.out_gguf)[0] + ".alloc.txt"
    with open(alloc_txt, "w", encoding="utf-8") as f:
        f.write(f"# target_bpw={args.target_bpw:.3f} | actual_bpw={actual_bpw:.4f} | R1={use_r1}\n")
        f.write(f"token_embd.weight: {args.emb_fmt}\noutput.weight: {args.head_fmt}\n")
        for gname in sorted(alloc.keys()):
            f.write(f"{gname}: {alloc[gname]}\n")
    print(f"  Saved allocation map to {alloc_txt}")

    # ---- Initialize GGUF Writer (400 linears + token_embd + output + R1-modified norms/ssm_alpha/beta) ----
    replace_types = {gname: f2.FORMAT_META_V2[fmt]["id"] for gname, fmt in alloc.items()}
    replace_types["token_embd.weight"] = f2.FORMAT_META_V2[args.emb_fmt]["id"]
    replace_types["output.weight"] = f2.FORMAT_META_V2[args.head_fmt]["id"]
    if use_r1:
        replace_types["output_norm.weight"] = 0  # F32
        for idx, lt in enumerate(layer_types):
            replace_types[f"blk.{idx}.attn_norm.weight"] = 0
            replace_types[f"blk.{idx}.post_attention_norm.weight"] = 0
            if lt == "linear_attention":
                replace_types[f"blk.{idx}.ssm_alpha.weight"] = skel_tmap[f"blk.{idx}.ssm_alpha.weight"][1]
                replace_types[f"blk.{idx}.ssm_beta.weight"] = skel_tmap[f"blk.{idx}.ssm_beta.weight"][1]

    writer = bld.GGUFSkeletonWriter(args.skeleton_gguf, args.out_gguf, replace_types)

    # ---- Freshly Quantize token_embd.weight (rotated if R1) ----
    print(f"\n[Pass 2/2] Quantizing token_embd.weight ({args.emb_fmt}) fresh from BF16...")
    t_emb = time.perf_counter()
    W_emb_cpu = load_hf_tensor(args.model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    H_diag_emb = torch.ones(hidden_size, device=device, dtype=torch.float32)
    raw_emb = quantize_large_vocab_matrix(W_emb_cpu, args.emb_fmt, eng, None, H_diag_emb, Q=Q, use_cd=False)
    writer.write_tensor("token_embd.weight", raw_emb)
    print(f"  token_embd.weight packed ({raw_emb.numel()/1e6:.1f} MB) in {time.perf_counter() - t_emb:.1f}s")

    # Build dual streams: X_q (quantized embeddings) and X_fp (clean BF16 embeddings) in rotated basis
    with torch.no_grad():
        cal_ids = train_ids[:args.n_train]
        uniq_ids, inv_idx = torch.unique(cal_ids, return_inverse=True)
        emb_q_rows = eng.unpack(args.emb_fmt, raw_emb[uniq_ids].to(device)).to("cpu", dtype=torch.bfloat16)
        X_q = emb_q_rows[inv_idx].contiguous()
        emb_fp_rows = W_emb_cpu[uniq_ids].to(device=device, dtype=torch.float32)
        if Q is not None:
            emb_fp_rows = torch.mm(emb_fp_rows, Q)
        X_fp = emb_fp_rows.to("cpu", dtype=torch.bfloat16)[inv_idx].contiguous()
        del W_emb_cpu, raw_emb, emb_q_rows, emb_fp_rows, uniq_ids, inv_idx
        torch.cuda.empty_cache()

    # ---- Pass 2: 64-Layer Rotated + SwiGLU-Scaled + Cross-Stream GPTAQ Build ----
    rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)
    half_seqs = args.n_train // 2
    ones_norm_u8 = torch.ones(hidden_size, dtype=torch.float32).contiguous().view(torch.uint8)
    t_p2 = time.perf_counter()

    for idx in range(n_layers):
        t_l0 = time.perf_counter()
        lt = layer_types[idx]
        is_lin = (lt == "linear_attention")
        layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx)
        loader.load_into_module(layer, f"model.language_model.layers.{idx}.")
        layer.to(device).eval()

        # Apply exact Global R1 rotation + write rotated norms & ssm_alpha/ssm_beta to GGUF
        if use_r1:
            sn1 = load_gguf_unquantized_tensor(args.skeleton_gguf, skel_data_start, skel_tmap, f"blk.{idx}.attn_norm.weight")
            sn2 = load_gguf_unquantized_tensor(args.skeleton_gguf, skel_data_start, skel_tmap, f"blk.{idx}.post_attention_norm.weight")
            if idx in (0, 3) and os.path.exists(args.probe_cache):
                gamma1, gamma2 = verify_r1_layer_parity(layer, idx, lt, is_lin, Q, rotary_emb, device, sn1, sn2)
            else:
                gamma1, gamma2 = apply_r1_to_layer(layer, is_lin, Q, sn1, sn2)
            writer.write_tensor(f"blk.{idx}.attn_norm.weight", ones_norm_u8)
            writer.write_tensor(f"blk.{idx}.post_attention_norm.weight", ones_norm_u8)
            if is_lin:
                for sfx in ("ssm_alpha.weight", "ssm_beta.weight"):
                    gname = f"blk.{idx}.{sfx}"
                    w_sk = load_gguf_unquantized_tensor(args.skeleton_gguf, skel_data_start, skel_tmap, gname)
                    orig_dt = w_sk.dtype
                    w_rot = ((w_sk.to(device=device, dtype=torch.float32) * gamma1.unsqueeze(0)) @ Q).to(orig_dt).cpu().contiguous()
                    writer.write_tensor(gname, w_rot.view(torch.uint8))
                    del w_sk, w_rot

        mods = dict(layer.named_modules())
        attn_in_names = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"] if is_lin else [
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"
        ]
        attn_out_name = "linear_attn.out_proj" if is_lin else "self_attn.o_proj"
        t_opt, t_fwd = 0.0, 0.0

        # ---- 0. Clean BF16 Teacher Pass on X_fp (captures a_fp_cpu, h_mid_fp, and saves FP MLP weights) ----
        tf0 = time.perf_counter()
        ao_mod = mods[attn_out_name]
        a_fp_cpu = []
        if args.gptaq_beta > 0.0:
            def _fp_ao_hook(_, inp, out):
                a_fp_cpu.append(inp[0].detach().to("cpu", dtype=torch.bfloat16))
            h_fp = ao_mod.register_forward_hook(_fp_ao_hook)
            h_mid_fp = torch.empty_like(X_fp)
            X_fp_next = torch.empty_like(X_fp)
            try:
                with torch.no_grad():
                    for bi, s in enumerate(range(0, args.n_train, args.batch_seqs)):
                        e = min(args.n_train, s + args.batch_seqs)
                        bs = e - s
                        xf = X_fp[s:e].to(device=device, dtype=torch.bfloat16)
                        pos_ids = torch.arange(args.seq_len, device=device).unsqueeze(0).expand(bs, -1)
                        pos_emb = rotary_emb(xf, pos_ids)
                        mask = core.make_layer_mask(lt, bs, args.seq_len, torch.bfloat16, device)
                        yf = layer(xf, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
                        if isinstance(yf, tuple):
                            yf = yf[0]
                        X_fp_next[s:e].copy_(yf.to("cpu", dtype=torch.bfloat16))
                        a_f = a_fp_cpu[bi].to(device=device, dtype=torch.bfloat16)
                        h_mid_fp[s:e].copy_((xf + ao_mod(a_f)).to("cpu", dtype=torch.bfloat16))
            finally:
                h_fp.remove()
            W_gate_fp_cpu = mods["mlp.gate_proj"].weight.detach().to("cpu", dtype=torch.bfloat16).clone()
            W_up_fp_cpu = mods["mlp.up_proj"].weight.detach().to("cpu", dtype=torch.bfloat16).clone()
        else:
            h_mid_fp, X_fp_next, W_gate_fp_cpu, W_up_fp_cpu = None, None, None, None
        t_fwd += time.perf_counter() - tf0

        # ---- 1. Attention Input Projections ----
        tf0 = time.perf_counter()
        d_in = mods[attn_in_names[0]].in_features
        H_a = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
        H_b = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
        H_fq = torch.zeros((d_in, d_in), device=device, dtype=torch.float32) if args.gptaq_beta > 0.0 else None
        n_a, n_b = 0, 0
        with torch.no_grad():
            for s in range(0, args.n_train, args.batch_seqs):
                e = min(args.n_train, s + args.batch_seqs)
                xq = layer.input_layernorm(X_q[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, d_in).float()
                if s < half_seqs:
                    H_a.addmm_(xq.T, xq); n_a += xq.shape[0]
                else:
                    H_b.addmm_(xq.T, xq); n_b += xq.shape[0]
                if H_fq is not None:
                    xf = layer.input_layernorm(X_fp[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, d_in).float()
                    H_fq.addmm_(xf.T, xq)
        H_reg, H_diag, _, H_eff = finalize_eb_and_gptaq(H_a, n_a, H_b, n_b, H_fq, args.gptaq_beta)
        del H_a, H_b
        t_fwd += time.perf_counter() - tf0

        for name in attn_in_names:
            gname = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[name]}"
            fmt = alloc[gname]
            W_hf = mods[name].weight.detach().float()
            if name == "linear_attn.in_proj_z":
                W_gguf = W_hf[v_perm].contiguous()
            elif name == "linear_attn.in_proj_qkv":
                W_gguf = torch.cat([W_hf[:qk_rows], W_hf[qk_rows:][v_perm]], dim=0).contiguous()
            else:
                W_gguf = W_hf.contiguous()
            HW_t = torch.mm(W_gguf, H_eff) if H_eff is not None else None
            core.sync(device)
            t0 = time.perf_counter()
            sw = 3 if fmt in ("IQ2_XXS", "IQ2_XS", "IQ2_S") else args.sweeps
            raw, W_gguf_q = eng.quantize_cd_vp(fmt, W_gguf, H_reg, H_diag, sweeps=sw, HW_target=HW_t)
            core.sync(device)
            t_opt += time.perf_counter() - t0
            writer.write_tensor(gname, raw)
            if name == "linear_attn.in_proj_z":
                W_hf_q = W_gguf_q[inv_v_perm].contiguous()
            elif name == "linear_attn.in_proj_qkv":
                W_hf_q = torch.cat([W_gguf_q[:qk_rows], W_gguf_q[qk_rows:][inv_v_perm]], dim=0).contiguous()
            else:
                W_hf_q = W_gguf_q
            with torch.no_grad():
                mods[name].weight.copy_(W_hf_q.to(torch.bfloat16))
            del W_hf, W_gguf, HW_t, raw, W_gguf_q, W_hf_q
        del H_reg, H_diag, H_eff
        torch.cuda.empty_cache()

        # ---- 2. Single Attention/DeltaNet Pass on X_q + Quantize attn_out ----
        tf0 = time.perf_counter()
        d_ao = ao_mod.in_features
        H_a = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32)
        H_b = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32)
        H_fq = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32) if args.gptaq_beta > 0.0 else None
        a_q_cpu = []
        st = {"s": 0, "bi": 0, "n_a": 0, "n_b": 0}

        def _q_ao_hook(_, inp, out):
            tin = inp[0].detach()
            a_q_cpu.append(tin.to("cpu", dtype=torch.bfloat16))
            xq = tin.reshape(-1, d_ao).float()
            if st["s"] < half_seqs:
                H_a.addmm_(xq.T, xq); st["n_a"] += xq.shape[0]
            else:
                H_b.addmm_(xq.T, xq); st["n_b"] += xq.shape[0]
            if H_fq is not None:
                xf = a_fp_cpu[st["bi"]].to(device=device, dtype=torch.float32).reshape(-1, d_ao)
                H_fq.addmm_(xf.T, xq)

        h1 = ao_mod.register_forward_hook(_q_ao_hook)
        try:
            with torch.no_grad():
                for bi, s in enumerate(range(0, args.n_train, args.batch_seqs)):
                    st["s"] = s
                    st["bi"] = bi
                    e = min(args.n_train, s + args.batch_seqs)
                    bs = e - s
                    x = X_q[s:e].to(device=device, dtype=torch.bfloat16)
                    pos_ids = torch.arange(args.seq_len, device=device).unsqueeze(0).expand(bs, -1)
                    pos_emb = rotary_emb(x, pos_ids)
                    mask = core.make_layer_mask(lt, bs, args.seq_len, torch.bfloat16, device)
                    layer(x, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
        finally:
            h1.remove()
        del a_fp_cpu
        H_reg, H_diag, _, H_eff = finalize_eb_and_gptaq(H_a, st["n_a"], H_b, st["n_b"], H_fq, args.gptaq_beta)
        del H_a, H_b
        t_fwd += time.perf_counter() - tf0

        gname_ao = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[attn_out_name]}"
        fmt_ao = alloc[gname_ao]
        W_hf = ao_mod.weight.detach().float()
        if is_lin:
            W_gguf = W_hf[:, v_perm].contiguous()
            H_reg_u = H_reg[v_perm][:, v_perm].contiguous()
            H_diag_u = H_diag[v_perm].contiguous()
            HW_t = torch.mm(W_gguf, H_eff[v_perm][:, v_perm].contiguous()) if H_eff is not None else None
        else:
            W_gguf, H_reg_u, H_diag_u = W_hf.contiguous(), H_reg, H_diag
            HW_t = torch.mm(W_gguf, H_eff) if H_eff is not None else None

        core.sync(device)
        t0 = time.perf_counter()
        sw = 3 if fmt_ao in ("IQ2_XXS", "IQ2_XS", "IQ2_S") else args.sweeps
        raw, W_gguf_q = eng.quantize_cd_vp(fmt_ao, W_gguf, H_reg_u, H_diag_u, sweeps=sw, HW_target=HW_t)
        core.sync(device)
        t_opt += time.perf_counter() - t0
        writer.write_tensor(gname_ao, raw)
        W_hf_q = W_gguf_q[:, inv_v_perm].contiguous() if is_lin else W_gguf_q
        with torch.no_grad():
            ao_mod.weight.copy_(W_hf_q.to(torch.bfloat16))
        del W_hf, W_gguf, HW_t, raw, W_gguf_q, W_hf_q, H_reg, H_diag, H_eff, H_reg_u, H_diag_u
        torch.cuda.empty_cache()

        # ---- 3. Reconstruct h_mid_q + Optional Exact SwiGLU Scaling Search + Quantize gate/up ----
        tf0 = time.perf_counter()
        d_mlp_in = mods["mlp.gate_proj"].in_features
        d_inter = mods["mlp.down_proj"].in_features
        H_a = torch.zeros((d_mlp_in, d_mlp_in), device=device, dtype=torch.float32)
        H_b = torch.zeros((d_mlp_in, d_mlp_in), device=device, dtype=torch.float32)
        H_fq = torch.zeros((d_mlp_in, d_mlp_in), device=device, dtype=torch.float32) if args.gptaq_beta > 0.0 else None
        a_sq_swiglu = torch.zeros(d_inter, device=device, dtype=torch.float32) if not args.no_swiglu_scale else None
        n_a, n_b, n_tok_m = 0, 0, 0
        with torch.no_grad():
            for bi, s in enumerate(range(0, args.n_train, args.batch_seqs)):
                e = min(args.n_train, s + args.batch_seqs)
                x = X_q[s:e].to(device=device, dtype=torch.bfloat16)
                a_in = a_q_cpu[bi].to(device=device, dtype=torch.bfloat16)
                h_mid = x + ao_mod(a_in)
                X_q[s:e].copy_(h_mid.cpu())  # X_q now holds h_mid_q
                hn = layer.post_attention_layernorm(h_mid).reshape(-1, d_mlp_in)
                hn_f = hn.float()
                if s < half_seqs:
                    H_a.addmm_(hn_f.T, hn_f); n_a += hn_f.shape[0]
                else:
                    H_b.addmm_(hn_f.T, hn_f); n_b += hn_f.shape[0]
                if H_fq is not None:
                    hn_fp = layer.post_attention_layernorm(h_mid_fp[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, d_mlp_in).float()
                    H_fq.addmm_(hn_fp.T, hn_f)
                if a_sq_swiglu is not None:
                    act = (F.silu(mods["mlp.gate_proj"](hn)) * mods["mlp.up_proj"](hn)).float()
                    a_sq_swiglu.add_((act * act).sum(dim=0))
                    n_tok_m += act.shape[0]
                    del act
        del a_q_cpu
        H_reg, H_diag, _, H_eff = finalize_eb_and_gptaq(H_a, n_a, H_b, n_b, H_fq, args.gptaq_beta)
        del H_a, H_b

        gname_dn = f"blk.{idx}.ffn_down.weight"
        fmt_down = alloc[gname_dn]
        if a_sq_swiglu is not None:
            a_sq_swiglu.div_(max(1, n_tok_m))
            W_dn_f = mods["mlp.down_proj"].weight.detach().float()
            s_swi, gamma_swi = find_best_swiglu_scale(W_dn_f, a_sq_swiglu, fmt_down, eng)
            del W_dn_f, a_sq_swiglu
            if gamma_swi > 0.0:
                with torch.no_grad():
                    mods["mlp.up_proj"].weight.copy_((mods["mlp.up_proj"].weight.float() / s_swi.unsqueeze(1)).to(torch.bfloat16))
                    mods["mlp.down_proj"].weight.copy_((mods["mlp.down_proj"].weight.float() * s_swi.unsqueeze(0)).to(torch.bfloat16))
        else:
            s_swi, gamma_swi = None, 0.0
        t_fwd += time.perf_counter() - tf0

        for name in ("mlp.gate_proj", "mlp.up_proj"):
            gname = f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[name]}"
            fmt = alloc[gname]
            W_hf = mods[name].weight.detach().float().contiguous()
            HW_t = torch.mm(W_hf, H_eff) if H_eff is not None else None
            core.sync(device)
            t0 = time.perf_counter()
            sw = 3 if fmt in ("IQ2_XXS", "IQ2_XS", "IQ2_S") else args.sweeps
            raw, W_q = eng.quantize_cd_vp(fmt, W_hf, H_reg, H_diag, sweeps=sw, HW_target=HW_t)
            core.sync(device)
            t_opt += time.perf_counter() - t0
            writer.write_tensor(gname, raw)
            with torch.no_grad():
                mods[name].weight.copy_(W_q.to(torch.bfloat16))
            del W_hf, HW_t, raw, W_q
        del H_reg, H_diag, H_eff
        torch.cuda.empty_cache()

        # ---- 4. Quantize mlp.down_proj (with matching SwiGLU-scaled teacher stream) & Advance X_q/X_fp ----
        tf0 = time.perf_counter()
        down_mod = mods["mlp.down_proj"]
        d_down = down_mod.in_features
        H_a = torch.zeros((d_down, d_down), device=device, dtype=torch.float32)
        H_b = torch.zeros((d_down, d_down), device=device, dtype=torch.float32)
        H_fq = torch.zeros((d_down, d_down), device=device, dtype=torch.float32) if args.gptaq_beta > 0.0 else None
        W_g_fp_gpu = W_gate_fp_cpu.to(device) if W_gate_fp_cpu is not None else None
        W_u_fp_gpu = W_up_fp_cpu.to(device) if W_up_fp_cpu is not None else None
        if W_u_fp_gpu is not None and s_swi is not None and gamma_swi > 0.0:
            W_u_fp_gpu = (W_u_fp_gpu.float() / s_swi.unsqueeze(1)).to(torch.bfloat16)
        del W_gate_fp_cpu, W_up_fp_cpu
        n_a, n_b = 0, 0
        with torch.no_grad():
            for s in range(0, args.n_train, args.batch_seqs):
                e = min(args.n_train, s + args.batch_seqs)
                hn_q = layer.post_attention_layernorm(X_q[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, d_mlp_in)
                aq = (F.silu(mods["mlp.gate_proj"](hn_q)) * mods["mlp.up_proj"](hn_q)).float()
                if s < half_seqs:
                    H_a.addmm_(aq.T, aq); n_a += aq.shape[0]
                else:
                    H_b.addmm_(aq.T, aq); n_b += aq.shape[0]
                if H_fq is not None:
                    hn_fp = layer.post_attention_layernorm(h_mid_fp[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, d_mlp_in)
                    af = (F.silu(F.linear(hn_fp, W_g_fp_gpu)) * F.linear(hn_fp, W_u_fp_gpu)).float()
                    H_fq.addmm_(af.T, aq)
                    del hn_fp, af
                del hn_q, aq
        del W_g_fp_gpu, W_u_fp_gpu, h_mid_fp, s_swi
        H_reg, H_diag, alpha_down, H_eff = finalize_eb_and_gptaq(H_a, n_a, H_b, n_b, H_fq, args.gptaq_beta)
        del H_a, H_b
        t_fwd += time.perf_counter() - tf0

        W_hf = down_mod.weight.detach().float().contiguous()
        HW_t = torch.mm(W_hf, H_eff) if H_eff is not None else None
        del H_eff
        core.sync(device)
        t0 = time.perf_counter()
        sw = 3 if fmt_down in ("IQ2_XXS", "IQ2_XS", "IQ2_S") else args.sweeps
        raw, W_q = eng.quantize_cd_vp(fmt_down, W_hf, H_reg, H_diag, sweeps=sw, HW_target=HW_t)
        core.sync(device)
        t_opt += time.perf_counter() - t0
        writer.write_tensor(gname_dn, raw)
        with torch.no_grad():
            down_mod.weight.copy_(W_q.to(torch.bfloat16))
        del W_hf, HW_t, raw, W_q, H_reg, H_diag

        tf0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, args.n_train, args.batch_seqs):
                e = min(args.n_train, s + args.batch_seqs)
                h_mid = X_q[s:e].to(device=device, dtype=torch.bfloat16)
                x_next = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
                X_q[s:e].copy_(x_next.cpu())
        if X_fp_next is not None:
            X_fp = X_fp_next
            X_fp_next = None
        t_fwd += time.perf_counter() - tf0
        del layer
        torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t_p2
        eta = (elapsed / (idx + 1)) * (n_layers - idx - 1)
        print(
            f"Layer {idx+1:2d}/{n_layers} ({'lin' if is_lin else 'att'}) | "
            f"out={fmt_ao:7s} down={fmt_down:7s} swi={gamma_swi:.2f} | "
            f"opt={t_opt:4.1f}s fwd={t_fwd:4.1f}s | a_dn={alpha_down:.3f} | "
            f"el={elapsed/60:4.1f}m ETA={eta/60:4.1f}m"
        )

    # ---- Freshly Quantize output.weight (lm_head) + Save Teacher Top-64 Logits ----
    print(f"\n[Pass 2/2] Quantizing output.weight ({args.head_fmt}) via sm_120 CUBIN CD-VP...")
    t_hd = time.perf_counter()
    norm_mod = Qwen3_5RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
    loader.load_into_module(norm_mod, "model.language_model.norm.")
    norm_mod.to(device).eval()
    if use_r1:
        sn_out = load_gguf_unquantized_tensor(args.skeleton_gguf, skel_data_start, skel_tmap, "output_norm.weight")
        gamma_f = extract_and_neutralize_rmsnorm(norm_mod, sn_out)
        writer.write_tensor("output_norm.weight", ones_norm_u8)
    else:
        gamma_f = None

    H_a = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
    H_b = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
    H_fq = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32) if args.gptaq_beta > 0.0 else None
    n_a, n_b = 0, 0
    with torch.no_grad():
        for s in range(0, args.n_train, args.batch_seqs):
            e = min(args.n_train, s + args.batch_seqs)
            xq = norm_mod(X_q[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size).float()
            if s < half_seqs:
                H_a.addmm_(xq.T, xq); n_a += xq.shape[0]
            else:
                H_b.addmm_(xq.T, xq); n_b += xq.shape[0]
            if H_fq is not None:
                xf = norm_mod(X_fp[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size).float()
                H_fq.addmm_(xf.T, xq)
    H_reg, H_diag, alpha_hd, H_eff = finalize_eb_and_gptaq(H_a, n_a, H_b, n_b, H_fq, args.gptaq_beta)
    del H_a, H_b, X_q

    lm_key = next(
        cand for cand in ("lm_head.weight", "model.language_model.lm_head.weight", "model.language_model.embed_tokens.weight")
        if cand in loader.weight_map
    )
    W_lm_cpu = load_hf_tensor(args.model_dir, loader.weight_map, lm_key, "cpu", dtype=torch.bfloat16)
    raw_hd = quantize_large_vocab_matrix(
        W_lm_cpu, args.head_fmt, eng, H_reg, H_diag, Q=Q, gamma_in=gamma_f,
        H_eff=H_eff, use_cd=True, sweeps=3,
    )
    writer.write_tensor("output.weight", raw_hd)
    del H_reg, H_diag, H_eff, raw_hd
    writer.close()
    print(f"  output.weight packed (alpha={alpha_hd:.3f}) in {time.perf_counter() - t_hd:.1f}s")

    # Cache exact BF16 teacher top-64 log-probs for Stage 2 KL Recovery Tuning (0 extra model loads!)
    if args.gptaq_beta > 0.0 and args.teacher_cache:
        t_tc = time.perf_counter()
        print(f"[Teacher Cache] Saving BF16 teacher top-64 log-probs to {args.teacher_cache}...")
        with torch.no_grad():
            W_lm_rot = W_lm_cpu.to(device=device, dtype=torch.float32)
            if gamma_f is not None:
                W_lm_rot.mul_(gamma_f.unsqueeze(0))
            if Q is not None:
                W_lm_rot = torch.mm(W_lm_rot, Q)
            W_lm_rot = W_lm_rot.to(torch.bfloat16).contiguous()
            del W_lm_cpu
            topk_idx = torch.empty((args.n_train, args.seq_len, 64), dtype=torch.int32)
            topk_logp = torch.empty((args.n_train, args.seq_len, 64), dtype=torch.float16)
            for s in range(args.n_train):
                hn = norm_mod(X_fp[s:s + 1].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size)
                for c0 in range(0, args.seq_len, 256):
                    c1 = min(args.seq_len, c0 + 256)
                    logits = torch.mm(hn[c0:c1], W_lm_rot.T).float()
                    logp = F.log_softmax(logits, dim=-1)
                    vals, inds = torch.topk(logp, k=64, dim=-1)
                    topk_idx[s, c0:c1].copy_(inds.to("cpu", dtype=torch.int32))
                    topk_logp[s, c0:c1].copy_(vals.to("cpu", dtype=torch.float16))
            torch.save({
                "input_ids": train_ids[:args.n_train].to(torch.int32),
                "topk_idx": topk_idx,
                "topk_logp": topk_logp,
            }, args.teacher_cache)
            del W_lm_rot, topk_idx, topk_logp
        print(f"  Saved {args.teacher_cache} ({os.path.getsize(args.teacher_cache)/1e6:.1f} MB) in {time.perf_counter() - t_tc:.1f}s")

    print(
        f"\nDONE! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1e9:.2f} GB, "
        f"{actual_bpw:.4f} bpw) in {(time.perf_counter() - t_all0)/60:.2f} min total."
    )


if __name__ == "__main__":
    main()