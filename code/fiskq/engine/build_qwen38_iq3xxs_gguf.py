import argparse
import os
import struct
import sys
import time

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5TextRotaryEmbedding,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core

torch.set_float32_matmul_precision("high")
QK_K = 256

# Complete GGML block layout table: type_id -> (block_elems, block_bytes)
GGML_TYPE_SPEC = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}


def align_up(pos: int, alignment: int) -> int:
    rem = pos % alignment
    return pos if rem == 0 else pos + (alignment - rem)


def tensor_nbytes(dims, gtype: int) -> int:
    if gtype not in GGML_TYPE_SPEC:
        raise KeyError(f"Unknown GGML type id {gtype}")
    blk_elems, blk_bytes = GGML_TYPE_SPEC[gtype]
    n_elems = 1
    for d in dims:
        n_elems *= int(d)
    assert n_elems % blk_elems == 0, f"Shape {dims} not divisible by block size {blk_elems}"
    return (n_elems // blk_elems) * blk_bytes


# ---------------------------------------------------------------------------
# Streaming GGUF v3 Skeleton Cloner & Zero-RAM Offset Writer
# ---------------------------------------------------------------------------
class GGUFSkeletonWriter:
    def __init__(self, skeleton_path: str, out_path: str, replace_types: dict):
        self.skeleton_path = skeleton_path
        self.out_path = out_path
        self.alignment = 32
        self.tensors = []  # list of dicts with orig + new metadata
        self.new_offsets = {}  # name -> (abs_file_offset, expected_nbytes)
        self._parse_and_prepare(replace_types)

    @staticmethod
    def _read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    @classmethod
    def _skip_val(cls, f, vtype):
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if vtype in fmt:
            sz = struct.calcsize(fmt[vtype])
            return struct.unpack(fmt[vtype], f.read(sz))[0]
        if vtype == 8:
            return cls._read_str(f)
        if vtype == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et in fmt:
                f.seek(n * struct.calcsize(fmt[et]), os.SEEK_CUR)
                return None
            for _ in range(n):
                cls._skip_val(f, et)
            return None
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")

    def _parse_and_prepare(self, replace_types: dict):
        skel_size = os.path.getsize(self.skeleton_path)
        with open(self.skeleton_path, "rb") as f:
            magic = f.read(4)
            assert magic == b"GGUF", f"Invalid GGUF magic: {magic}"
            ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            assert ver == 3, f"Expected GGUF v3, got v{ver}"
            for _ in range(n_kv):
                key = self._read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                val = self._skip_val(f, vt)
                if key == "general.alignment" and isinstance(val, int):
                    self.alignment = val
            kv_end = f.tell()

            for _ in range(n_tensors):
                name = self._read_str(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
                gtype, offset = struct.unpack("<IQ", f.read(12))
                new_gtype = replace_types.get(name, gtype)
                self.tensors.append({
                    "name": name,
                    "dims": dims,
                    "orig_gtype": gtype,
                    "orig_offset": offset,
                    "orig_nbytes": tensor_nbytes(dims, gtype),
                    "new_gtype": new_gtype,
                    "new_nbytes": tensor_nbytes(dims, new_gtype),
                    "replaced": name in replace_types,
                })
            orig_data_start = align_up(f.tell(), self.alignment)
            f.seek(0)
            header_and_kv = f.read(kv_end)

        # Verify skeleton byte bounds against actual file size (replaced tensors may be omitted in compact skeletons)
        for t in self.tensors:
            if t["replaced"]:
                continue
            end_pos = orig_data_start + t["orig_offset"] + t["orig_nbytes"]
            assert end_pos <= skel_size, f"Skeleton tensor {t['name']} overflows file ({end_pos} > {skel_size})"

        # Assign aligned new offsets & serialize updated tensor info table
        tinfo_buf = bytearray()
        cur_rel = 0
        for t in self.tensors:
            t["new_offset"] = cur_rel
            cur_rel = align_up(cur_rel + t["new_nbytes"], self.alignment)
            nb = t["name"].encode("utf-8")
            tinfo_buf.extend(struct.pack("<Q", len(nb)))
            tinfo_buf.extend(nb)
            tinfo_buf.extend(struct.pack("<I", len(t["dims"])))
            for d in t["dims"]:
                tinfo_buf.extend(struct.pack("<Q", int(d)))
            tinfo_buf.extend(struct.pack("<IQ", t["new_gtype"], t["new_offset"]))

        new_data_start = align_up(len(header_and_kv) + len(tinfo_buf), self.alignment)
        self.total_size = new_data_start + cur_rel
        for t in self.tensors:
            self.new_offsets[t["name"]] = (new_data_start + t["new_offset"], t["new_nbytes"])

        # Write header + copy all untouched skeleton tensors (embeddings, head, norms, SSM params)
        os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
        t0 = time.perf_counter()
        n_skel = sum(1 for t in self.tensors if not t["replaced"])
        skel_bytes = sum(t["orig_nbytes"] for t in self.tensors if not t["replaced"])
        print(
            f"[GGUF] Initializing {self.out_path} ({self.total_size / 1e9:.2f} GB) | "
            f"copying {n_skel} skeleton tensors ({skel_bytes / 1e6:.1f} MB)..."
        )
        with open(self.skeleton_path, "rb") as fin, open(self.out_path, "wb") as fout:
            fout.write(header_and_kv)
            fout.write(tinfo_buf)
            pad = new_data_start - fout.tell()
            if pad > 0:
                fout.write(b"\x00" * pad)

            # Set final file length cleanly
            fout.seek(self.total_size - 1)
            fout.write(b"\x00")

            chunk_sz = 16 * 1024 * 1024
            for t in self.tensors:
                if t["replaced"]:
                    continue
                fin.seek(orig_data_start + t["orig_offset"])
                fout.seek(new_data_start + t["new_offset"])
                rem = t["orig_nbytes"]
                while rem > 0:
                    buf = fin.read(min(chunk_sz, rem))
                    fout.write(buf)
                    rem -= len(buf)

        print(f"[GGUF] Skeleton ready in {time.perf_counter() - t0:.1f}s")
        self._fp = open(self.out_path, "r+b")

    def write_tensor(self, name: str, raw_u8: torch.Tensor):
        abs_off, exp_nbytes = self.new_offsets[name]
        data = raw_u8.detach().to("cpu", dtype=torch.uint8).contiguous().numpy().tobytes()
        assert len(data) == exp_nbytes, f"{name}: got {len(data)} bytes, expected {exp_nbytes}"
        self._fp.seek(abs_off)
        self._fp.write(data)

    def close(self):
        self._fp.flush()
        self._fp.close()
        actual = os.path.getsize(self.out_path)
        assert actual == self.total_size, f"Size mismatch: {actual} != {self.total_size}"


# ---------------------------------------------------------------------------
# Contiguous-Half Low-VRAM Empirical Bayes Off-Diagonal Shrinkage
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_eb_shrunk_hessian_lowmem(H_a, n_a, H_b, n_b, min_damp=1e-4):
    d_in = H_a.shape[0]
    n_tot = float(max(1, n_a + n_b))
    inv_n_tot = 1.0 / n_tot

    H_full = H_a + H_b
    H_diag = H_full.diagonal().clone()
    inv_sqrt = (H_diag * inv_n_tot).clamp(min=1e-12).rsqrt()

    # Reuse H_a in-place for half-split difference in correlation space
    H_a.mul_(1.0 / max(1, n_a)).sub_(H_b, alpha=1.0 / max(1, n_b))
    del H_b
    H_a.mul_(inv_sqrt.unsqueeze(1)).mul_(inv_sqrt.unsqueeze(0))
    off_var2 = 0.25 * float((H_a * H_a).sum().item() - (H_a.diagonal() ** 2).sum().item())
    del H_a

    # Chunked Frobenius norm of H_hat off-diagonals (zero extra 1.2 GB allocation)
    off_tot2 = 0.0
    for r0 in range(0, d_in, 1024):
        r1 = min(d_in, r0 + 1024)
        blk = H_full[r0:r1] * (inv_n_tot * inv_sqrt[r0:r1].unsqueeze(1)) * inv_sqrt.unsqueeze(0)
        off_tot2 += float((blk * blk).sum().item())
    diag_hat = (H_diag * inv_n_tot) * (inv_sqrt * inv_sqrt)
    off_tot2 -= float((diag_hat * diag_hat).sum().item())

    alpha = max(0.0, min(1.0, off_var2 / max(off_tot2, 1e-12)))

    H_full.mul_(1.0 - alpha)
    H_full.diagonal().copy_(H_diag)
    damp = min_damp * float(H_diag.mean().clamp(min=1e-6).item())
    H_full.diagonal().add_(damp)
    return H_full, H_diag, alpha


# ---------------------------------------------------------------------------
# General-Domain Calibration Loader (FineWeb-Edu streaming or WikiText-2)
# ---------------------------------------------------------------------------
def load_calibration_tokens(tokenizer, calib: str, n_train: int, seq_len: int):
    need = n_train * seq_len
    if calib == "fineweb":
        try:
            print(f"[Calib] Streaming {need:,} tokens from HuggingFaceFW/fineweb-edu (sample-10BT)...")
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            chunks = []
            got = 0
            for row in ds:
                txt = row.get("text", "").strip()
                if len(txt) < 200:
                    continue
                ids = tokenizer(txt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
                if ids.numel() < seq_len:
                    continue
                take = min(ids.numel() // seq_len, (need - got) // seq_len)
                if take > 0:
                    chunks.append(ids[: take * seq_len].view(take, seq_len))
                    got += take * seq_len
                if got >= need:
                    break
            if got >= need:
                return torch.cat(chunks, dim=0)[:n_train].contiguous()
        except Exception as e:
            print(f"[Calib] FineWeb-Edu streaming unavailable ({e}) -> falling back to Salesforce/wikitext")

    print(f"[Calib] Loading {need:,} tokens from Salesforce/wikitext (train)...")
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 0)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    return ids[:need].view(n_train, seq_len).contiguous()


# ---------------------------------------------------------------------------
# Quantize One Matrix into Exact GGUF Format (IQ3_XXS or Q2_K)
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_matrix(W_fp32, H_reg, H_diag, fmt, kernels, tables, sweeps):
    if fmt == "IQ3_XXS":
        d_grid_u32, d_ksigns_u8, grid_f32, ksigns_sgn = tables
        q0, s0, l0, d0 = core.quantize_imatrix_iq3xxs(W_fp32, H_diag, grid_f32, ksigns_sgn, iters=5)
        q, s, l, d = core.run_iq3xxs_nvrtc_strided(
            q0, s0, l0, d0, W_fp32, H_reg, kernels, d_grid_u32, d_ksigns_u8, grid_f32, ksigns_sgn, sweeps=sweeps
        )
        raw = core.pack_iq3_xxs(q, s, l, d)
        W_q = core.unpack_iq3_xxs(raw, grid_f32, ksigns_sgn)
        del q0, s0, l0, d0, q, s, l, d
        return raw, W_q
    else:
        Q0, sc0, m0, d0, dm0 = core.quantize_imatrix_q2k(W_fp32, H_diag)
        Q, sc, m, d, dm = core.run_q2k_nvrtc_strided(Q0, sc0, m0, d0, dm0, W_fp32, H_reg, kernels, sweeps=sweeps)
        raw = core.pack_q2_k(Q, sc, m, d, dm)
        W_q = core.unpack_q2_k(raw)
        del Q0, sc0, m0, d0, dm0, Q, sc, m, d, dm
        return raw, W_q


# ---------------------------------------------------------------------------
# Main 64-Layer Builder
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--skeleton-gguf", type=str, default="")
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--fmt", type=str, choices=["IQ3_XXS", "Q2_K"], default="IQ3_XXS")
    p.add_argument("--calib", type=str, choices=["fineweb", "wikitext"], default="fineweb")
    p.add_argument("--n-train", type=int, default=128, help="128=65k tokens (~6m); 256=131k tokens (~8m)")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--sweeps", type=int, default=4)
    p.add_argument("--batch-seqs", type=int, default=2)
    args = p.parse_args()

    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | Target: {args.fmt} | Calib: {args.calib} ({args.n_train}x{args.seq_len})")

    # Load exact llama.cpp tables & compile sm_120 CUBIN
    grid_list, ksigns_list = core.load_iq3xxs_tables()
    d_grid_u32 = torch.tensor(grid_list, device=device, dtype=torch.int64).to(torch.uint32)
    d_ksigns_u8 = torch.tensor(ksigns_list, device=device, dtype=torch.uint8)
    grid_f32 = d_grid_u32.view(torch.uint8).view(256, 4).float().contiguous()
    bit_pos = torch.arange(8, device=device, dtype=torch.uint8).view(1, 8)
    ksigns_sgn = torch.where(((d_ksigns_u8.unsqueeze(1) >> bit_pos) & 1).bool(), -1.0, 1.0).contiguous()
    tables = (d_grid_u32, d_ksigns_u8, grid_f32, ksigns_sgn)
    kernels = core.BlackwellNVRTCKernels(core.CUDA_KERNELS_SRC)

    config = AutoConfig.from_pretrained(args.model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    layer_types = text_cfg.layer_types
    n_layers = len(layer_types)

    # Gated DeltaNet V-head permutation parameters (verified cos=0.978 against llama.cpp)
    n_kh = int(text_cfg.linear_num_key_heads)
    n_vh = int(text_cfg.linear_num_value_heads)
    v_per_k = n_vh // n_kh
    d_k = int(text_cfg.linear_key_head_dim)
    d_v = int(text_cfg.linear_value_head_dim)
    qk_rows = 2 * n_kh * d_k
    v_dim = n_vh * d_v
    v_perm = torch.arange(v_dim, device=device, dtype=torch.long).view(n_kh, v_per_k, d_v).permute(1, 0, 2).reshape(-1)
    inv_v_perm = torch.argsort(v_perm)

    # Pre-declare all 400 transformer linear GGUF names to replace
    gtype_id = 18 if args.fmt == "IQ3_XXS" else 10
    replace_types = {}
    for idx, lt in enumerate(layer_types):
        for grp in core.get_stream_groups(lt):
            for hf_name in grp:
                replace_types[f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[hf_name]}"] = gtype_id

    writer = GGUFSkeletonWriter(args.skeleton_gguf, args.out_gguf, replace_types)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    train_ids = load_calibration_tokens(tokenizer, args.calib, args.n_train, args.seq_len)
    loader = core.ShardedWeightsLoader(args.model_dir)
    rotary_emb = Qwen3_5TextRotaryEmbedding(text_cfg).to(device)

    embed = nn.Embedding(text_cfg.vocab_size, text_cfg.hidden_size)
    loader.load_into_module(embed, "model.language_model.embed_tokens.")
    with torch.no_grad():
        X_train = embed(train_ids).to(torch.bfloat16)
    del embed

    half_seqs = args.n_train // 2
    t_build0 = time.perf_counter()

    for idx in range(n_layers):
        tl0 = time.perf_counter()
        lt = layer_types[idx]
        is_lin = (lt == "linear_attention")

        layer = Qwen3_5DecoderLayer(text_cfg, layer_idx=idx)
        loader.load_into_module(layer, f"model.language_model.layers.{idx}.")
        layer.to(device).eval()
        mods = dict(layer.named_modules())

        t_opt = 0.0
        t_fwd = 0.0

        # ------------------------------------------------------------------
        # 1. Attention input projections (direct input_layernorm — zero DeltaNet!)
        # ------------------------------------------------------------------
        attn_in_names = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"] if is_lin else [
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"
        ]
        attn_out_name = "linear_attn.out_proj" if is_lin else "self_attn.o_proj"

        tf0 = time.perf_counter()
        d_in = mods[attn_in_names[0]].in_features
        H_a = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
        H_b = torch.zeros((d_in, d_in), device=device, dtype=torch.float32)
        n_a = n_b = 0
        with torch.no_grad():
            for s in range(0, args.n_train, args.batch_seqs):
                x = X_train[s : s + args.batch_seqs].to(device=device, dtype=torch.bfloat16)
                xn = layer.input_layernorm(x).reshape(-1, d_in).float()
                if s < half_seqs:
                    H_a.addmm_(xn.T, xn)
                    n_a += xn.shape[0]
                else:
                    H_b.addmm_(xn.T, xn)
                    n_b += xn.shape[0]
        H_reg, H_diag, _ = compute_eb_shrunk_hessian_lowmem(H_a, n_a, H_b, n_b)
        del H_a, H_b
        t_fwd += time.perf_counter() - tf0

        for name in attn_in_names:
            W_hf = mods[name].weight.detach().float()
            if name == "linear_attn.in_proj_z":
                W_gguf = W_hf[v_perm].contiguous()
            elif name == "linear_attn.in_proj_qkv":
                W_gguf = torch.cat([W_hf[:qk_rows], W_hf[qk_rows:][v_perm]], dim=0).contiguous()
            else:
                W_gguf = W_hf.contiguous()

            core.sync(device)
            to0 = time.perf_counter()
            raw, W_gguf_q = quantize_matrix(W_gguf, H_reg, H_diag, args.fmt, kernels, tables, args.sweeps)
            core.sync(device)
            t_opt += time.perf_counter() - to0

            writer.write_tensor(f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[name]}", raw)
            if name == "linear_attn.in_proj_z":
                W_hf_q = W_gguf_q[inv_v_perm].contiguous()
            elif name == "linear_attn.in_proj_qkv":
                W_hf_q = torch.cat([W_gguf_q[:qk_rows], W_gguf_q[qk_rows:][inv_v_perm]], dim=0).contiguous()
            else:
                W_hf_q = W_gguf_q
            with torch.no_grad():
                mods[name].weight.copy_(W_hf_q.to(torch.bfloat16))
            del W_hf, W_gguf, raw, W_gguf_q, W_hf_q
        del H_reg, H_diag
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 2. Single Attention/DeltaNet pass -> capture attn_out H + cached a_in
        # ------------------------------------------------------------------
        tf0 = time.perf_counter()
        ao_mod = mods[attn_out_name]
        d_ao = ao_mod.in_features
        H_a = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32)
        H_b = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32)
        a_in_cpu = []
        st = {"s": 0, "n_a": 0, "n_b": 0, "hmid_check": None}

        def _ao_hook(_m, inp, _out):
            t_in = inp[0].detach()
            a_in_cpu.append(t_in.to("cpu", dtype=torch.bfloat16))
            x2 = t_in.reshape(-1, d_ao).float()
            if st["s"] < half_seqs:
                H_a.addmm_(x2.T, x2)
                st["n_a"] += x2.shape[0]
            else:
                H_b.addmm_(x2.T, x2)
                st["n_b"] += x2.shape[0]

        def _hmid_hook(_m, inp, _out):
            if st["hmid_check"] is None:
                st["hmid_check"] = inp[0].detach().float().cpu()

        h1 = ao_mod.register_forward_hook(_ao_hook)
        h2 = layer.post_attention_layernorm.register_forward_hook(_hmid_hook) if idx in (0, 3) else None
        try:
            with torch.no_grad():
                for s in range(0, args.n_train, args.batch_seqs):
                    st["s"] = s
                    x = X_train[s : s + args.batch_seqs].to(device=device, dtype=torch.bfloat16)
                    bs = x.shape[0]
                    pos_ids = torch.arange(args.seq_len, device=device).unsqueeze(0).expand(bs, -1)
                    pos_emb = rotary_emb(x, pos_ids)
                    mask = core.make_layer_mask(lt, bs, args.seq_len, torch.bfloat16, device)
                    _ = layer(x, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)
        finally:
            h1.remove()
            if h2 is not None:
                h2.remove()

        # Verify 1-pass h_mid reconstruction on Layer 0 (linear_attn) and Layer 3 (full_attn)
        if idx in (0, 3):
            with torch.no_grad():
                x0 = X_train[: args.batch_seqs].to(device=device, dtype=torch.bfloat16)
                a0 = a_in_cpu[0].to(device=device, dtype=torch.bfloat16)
                recon = (x0 + ao_mod(a0)).float().cpu()
                err = float((recon - st["hmid_check"]).abs().max().item())
                assert err < 0.05, f"h_mid reconstruction mismatch on layer {idx}: max_err={err}"

        H_reg, H_diag, _ = compute_eb_shrunk_hessian_lowmem(H_a, st["n_a"], H_b, st["n_b"])
        del H_a, H_b
        t_fwd += time.perf_counter() - tf0

        # Quantize attn_out (with column perm on ssm_out!)
        W_hf = ao_mod.weight.detach().float()
        if is_lin:
            W_gguf = W_hf[:, v_perm].contiguous()
            H_reg_use = H_reg[v_perm][:, v_perm].contiguous()
            H_diag_use = H_diag[v_perm].contiguous()
        else:
            W_gguf = W_hf.contiguous()
            H_reg_use = H_reg
            H_diag_use = H_diag

        core.sync(device)
        to0 = time.perf_counter()
        raw, W_gguf_q = quantize_matrix(W_gguf, H_reg_use, H_diag_use, args.fmt, kernels, tables, args.sweeps)
        core.sync(device)
        t_opt += time.perf_counter() - to0

        writer.write_tensor(f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[attn_out_name]}", raw)
        W_hf_q = W_gguf_q[:, inv_v_perm].contiguous() if is_lin else W_gguf_q
        with torch.no_grad():
            ao_mod.weight.copy_(W_hf_q.to(torch.bfloat16))
        del W_hf, W_gguf, raw, W_gguf_q, W_hf_q, H_reg, H_diag, H_reg_use, H_diag_use
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 3. Reconstruct quantized H_mid + capture MLP gate/up Hessian (zero DeltaNet!)
        # ------------------------------------------------------------------
        tf0 = time.perf_counter()
        d_mlp_in = mods["mlp.gate_proj"].in_features
        H_a = torch.zeros((d_mlp_in, d_mlp_in), device=device, dtype=torch.float32)
        H_b = torch.zeros((d_mlp_in, d_mlp_in), device=device, dtype=torch.float32)
        n_a = n_b = 0
        with torch.no_grad():
            for bi, s in enumerate(range(0, args.n_train, args.batch_seqs)):
                e = min(args.n_train, s + args.batch_seqs)
                x = X_train[s:e].to(device=device, dtype=torch.bfloat16)
                a_in = a_in_cpu[bi].to(device=device, dtype=torch.bfloat16)
                h_mid = x + ao_mod(a_in)
                X_train[s:e].copy_(h_mid.cpu())  # overwrite X_train in-place with H_mid
                hn = layer.post_attention_layernorm(h_mid).reshape(-1, d_mlp_in).float()
                if s < half_seqs:
                    H_a.addmm_(hn.T, hn)
                    n_a += hn.shape[0]
                else:
                    H_b.addmm_(hn.T, hn)
                    n_b += hn.shape[0]
        del a_in_cpu
        H_reg, H_diag, _ = compute_eb_shrunk_hessian_lowmem(H_a, n_a, H_b, n_b)
        del H_a, H_b
        t_fwd += time.perf_counter() - tf0

        for name in ("mlp.gate_proj", "mlp.up_proj"):
            W_hf = mods[name].weight.detach().float().contiguous()
            core.sync(device)
            to0 = time.perf_counter()
            raw, W_q = quantize_matrix(W_hf, H_reg, H_diag, args.fmt, kernels, tables, args.sweeps)
            core.sync(device)
            t_opt += time.perf_counter() - to0
            writer.write_tensor(f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX[name]}", raw)
            with torch.no_grad():
                mods[name].weight.copy_(W_q.to(torch.bfloat16))
            del W_hf, raw, W_q
        del H_reg, H_diag
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 4. Capture mlp.down_proj Hessian -> quantize -> propagate X_next
        # ------------------------------------------------------------------
        tf0 = time.perf_counter()
        down_mod = mods["mlp.down_proj"]
        d_down = down_mod.in_features
        H_a = torch.zeros((d_down, d_down), device=device, dtype=torch.float32)
        H_b = torch.zeros((d_down, d_down), device=device, dtype=torch.float32)
        st_d = {"s": 0, "n_a": 0, "n_b": 0}

        def _down_hook(_m, inp, _out):
            x2 = inp[0].detach().reshape(-1, d_down).float()
            if st_d["s"] < half_seqs:
                H_a.addmm_(x2.T, x2)
                st_d["n_a"] += x2.shape[0]
            else:
                H_b.addmm_(x2.T, x2)
                st_d["n_b"] += x2.shape[0]

        hd = down_mod.register_forward_hook(_down_hook)
        try:
            with torch.no_grad():
                for s in range(0, args.n_train, args.batch_seqs):
                    st_d["s"] = s
                    h_mid = X_train[s : s + args.batch_seqs].to(device=device, dtype=torch.bfloat16)
                    _ = layer.mlp(layer.post_attention_layernorm(h_mid))
        finally:
            hd.remove()

        H_reg, H_diag, alpha_down = compute_eb_shrunk_hessian_lowmem(H_a, st_d["n_a"], H_b, st_d["n_b"])
        del H_a, H_b
        t_fwd += time.perf_counter() - tf0

        W_hf = down_mod.weight.detach().float().contiguous()
        core.sync(device)
        to0 = time.perf_counter()
        raw, W_q = quantize_matrix(W_hf, H_reg, H_diag, args.fmt, kernels, tables, args.sweeps)
        core.sync(device)
        t_opt += time.perf_counter() - to0
        writer.write_tensor(f"blk.{idx}.{core.HF_TO_GGUF_SUFFIX['mlp.down_proj']}", raw)
        with torch.no_grad():
            down_mod.weight.copy_(W_q.to(torch.bfloat16))
        del W_hf, raw, W_q, H_reg, H_diag

        # Final MLP advance: X_next = H_mid + quantized_mlp(post_attn_norm(H_mid))
        tf0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, args.n_train, args.batch_seqs):
                e = min(args.n_train, s + args.batch_seqs)
                h_mid = X_train[s:e].to(device=device, dtype=torch.bfloat16)
                x_next = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
                X_train[s:e].copy_(x_next.cpu())
        t_fwd += time.perf_counter() - tf0

        del layer
        torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t_build0
        eta = (elapsed / (idx + 1)) * (n_layers - idx - 1)
        print(
            f"Layer {idx + 1:2d}/{n_layers} ({'lin' if is_lin else 'att'}) | "
            f"opt={t_opt:4.1f}s fwd={t_fwd:4.1f}s tot={time.perf_counter()-tl0:4.1f}s | "
            f"alpha_down={alpha_down:.3f} | elapsed={elapsed/60:4.1f}m ETA={eta/60:4.1f}m"
        )

    writer.close()
    total_m = (time.perf_counter() - t_build0) / 60.0
    print(f"\nDONE! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1e9:.2f} GB) in {total_m:.2f} min.")


if __name__ == "__main__":
    main()