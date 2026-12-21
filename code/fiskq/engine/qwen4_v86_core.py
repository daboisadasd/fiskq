"""V8.6 core helpers: FP32 MoE routing, tiled 248k full-vocab KL, multi-domain Stage 1 calib, and BF16-PLE teacher capture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import sys
import time
import types
import torch
import torch.nn as nn
import torch.nn.functional as F

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

ROOT = Path.cwd()
DEFAULT_MODEL_DIR = ROOT / "work" / "Qwen4-35B-A3B-BF16"
DEFAULT_PLE_BF16 = ROOT / "work" / "Qwen4-35B-A3B-ngram-BF16.gguf"


def _fp32_router_forward(self, hidden_states: torch.Tensor):
    x = hidden_states.reshape(-1, self.hidden_dim)
    prior = torch.get_float32_matmul_precision()
    change = x.device.type == "cuda" and prior != "highest"
    if change:
        torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.float(), self.weight.float())
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            top_val, top_idx = torch.topk(probs, self.top_k, dim=-1)
            if self.norm_topk_prob:
                top_val = top_val / top_val.sum(dim=-1, keepdim=True)
    finally:
        if change:
            torch.set_float32_matmul_precision(prior)
    return logits, top_val.to(x.dtype), top_idx


def _fp32_shared_gate_forward(self, hidden_states: torch.Tensor):
    prior = torch.get_float32_matmul_precision()
    change = hidden_states.device.type == "cuda" and prior != "highest"
    if change:
        torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            out = F.linear(hidden_states.float(), self.weight.float())
    finally:
        if change:
            torch.set_float32_matmul_precision(prior)
    return out.to(hidden_states.dtype)


def install_fp32_router(mod) -> None:
    """Patches Qwen4ExpTextTopKRouter (and shared_expert_gate when present) to run in IEEE FP32 (matching llama.cpp/Strata)."""
    gate = mod.mlp.gate if hasattr(mod, "mlp") and hasattr(mod.mlp, "gate") else mod
    gate.forward = types.MethodType(_fp32_router_forward, gate)
    if hasattr(mod, "mlp") and hasattr(mod.mlp, "shared_expert_gate"):
        mod.mlp.shared_expert_gate.forward = types.MethodType(_fp32_shared_gate_forward, mod.mlp.shared_expert_gate)


def _grouped_experts_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
    import grouped_moe as _gmoe
    gu = self.gate_up_proj
    dn = self.down_proj
    inter = dn.shape[-1]
    x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    out = _gmoe.grouped_moe_ffn(
        x_2d, top_k_index, top_k_weights,
        gu[:, inter:, :].contiguous(), dn,
        w_gate=gu[:, :inter, :].contiguous(),
        act="swiglu",
    )
    return out.reshape_as(hidden_states)


def install_grouped_moe(mod) -> None:
    """Patches Qwen4ExpTextExperts.forward to use CUTLASS torch._grouped_mm (5.0x faster, 0.0 fwd diff, preserves gate_up_proj/down_proj)."""
    if hasattr(mod, "mlp") and hasattr(mod.mlp, "experts"):
        exps = mod.mlp.experts
        if hasattr(exps, "gate_up_proj") and hasattr(exps, "down_proj") and hasattr(torch, "_grouped_mm"):
            exps.forward = types.MethodType(_grouped_experts_forward, exps)


def load_bf16_lm_head(model_dir: str | Path) -> torch.Tensor:
    """Reads exact BF16 lm_head.weight (248320, 2048) from HF safetensors into CPU memory."""
    from safetensors import safe_open
    root = Path(model_dir)
    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard = root / idx["lm_head.weight"]
    with safe_open(shard, framework="pt", device="cpu") as f:
        w = f.get_tensor("lm_head.weight")
    if w.dtype != torch.bfloat16:
        w = w.to(torch.bfloat16)
    return w.contiguous()


@torch.no_grad()
def full_vocab_kl_tiled_inplace(
    logits: torch.Tensor,
    h_teacher: torch.Tensor,
    W_lm_bf16: torch.Tensor,
    exposure: torch.Tensor | None = None,
    inv_total_tokens: float = 1.0,
    backward: bool = True,
    tile: int = 128,
) -> tuple[float, torch.Tensor | None]:
    """
    Exact 248,320-token forward KL D(P_teacher || Q_student) and in-place logit gradient.
    Projects compact BF16 pre-head teacher hidden states `h_teacher` (N, D) against `W_lm_bf16` (V, D)
    in `tile`-row chunks so no full (N, V) teacher logit tensor is materialized.

    When `backward=True`, overwrites `logits` in place with `(Q - P) * (exposure * inv_total_tokens)`.
    Returns `(mean_weighted_kl, logits if backward else None)`.
    """
    if logits.ndim != 2 or h_teacher.ndim != 2 or W_lm_bf16.ndim != 2:
        raise ValueError("Expected 2D (N, V) logits, (N, D) h_teacher, (V, D) W_lm_bf16")
    n, v = logits.shape
    if h_teacher.shape[0] != n or W_lm_bf16.shape != (v, h_teacher.shape[1]):
        raise ValueError(f"Shape mismatch: logits={logits.shape}, h_teacher={h_teacher.shape}, W_lm={W_lm_bf16.shape}")
    if logits.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"Expected FP32/FP64 student logits, got {logits.dtype}")

    dev = logits.device
    dt = logits.dtype
    exp_1d = None
    if exposure is not None:
        exp_1d = exposure.to(device=dev, dtype=dt).reshape(-1)
        if exp_1d.shape[0] != n:
            raise ValueError(f"Exposure length {exp_1d.shape[0]} != {n}")

    kl_sum = 0.0
    for j in range(0, n, tile):
        k = min(n, j + tile)
        hs = h_teacher[j:k].to(device=dev, dtype=W_lm_bf16.dtype)
        if dev.type == "cuda" and dt == torch.float32 and W_lm_bf16.dtype == torch.bfloat16:
            zt = torch.mm(hs, W_lm_bf16.T, out_dtype=torch.float32)
        else:
            zt = torch.mm(hs.to(dt), W_lm_bf16.T.to(dt))
        lp = F.log_softmax(zt, dim=-1)
        p = lp.exp()
        del zt
        logq = F.log_softmax(logits[j:k], dim=-1)
        kl_t = (p * (lp - logq)).sum(dim=-1)
        del lp
        if exp_1d is not None:
            wt = exp_1d[j:k]
            kl_sum += float((kl_t * wt).sum().item())
            if backward:
                g = logq.exp().sub_(p).mul_((wt * inv_total_tokens).unsqueeze(-1))
                logits[j:k].copy_(g)
                del g
        else:
            kl_sum += float(kl_t.sum().item())
            if backward:
                g = logq.exp().sub_(p).mul_(inv_total_tokens)
                logits[j:k].copy_(g)
                del g
        del p, logq, kl_t
    return kl_sum / max(1, n), (logits if backward else None)


def build_multidomain_stage1_calib(
    out_path: str | Path = ROOT / "calib_qwen4_v86_multidomain_256x1024.pt",
    fw_calib_path: str | Path = ROOT / "calib_qwen4_fineweb_192x1024.pt",
    mathcode_path: str | Path = ROOT / "teacher_top64_qwen4_mathcode_128x512.pt",
    longctx_path: str | Path = ROOT / "teacher_top64_qwen4_longctx_16x4096.pt",
    chat_path: str | Path = ROOT / "teacher_top64_qwen4_v85_prefix.pt",
) -> Path:
    """
    Builds a balanced 256x1024 Stage 1 calibration tensor strictly from existing retained training caches:
      - 160 FineWeb (1024-tok)
      -  32 Math (1024-tok paired from 64x512 math rows)
      -  32 Code (1024-tok paired from 64x512 code rows)
      -  16 Long-Context (first 1024 tok of 16x4096 rows)
      -  16 Causal Chat (training split ONLY, strictly disjoint from validation sources, covering </think>/EOS)
    """
    import qwen4_v85_closure as closure
    import qwen4_v85_prefix as prefix

    fw = torch.load(fw_calib_path, map_location="cpu", weights_only=True)
    fw_ids = (fw["tokens"] if isinstance(fw, dict) else fw)[:160, :1024].to(torch.int32)
    assert fw_ids.shape == (160, 1024), f"Unexpected FineWeb calib shape: {fw_ids.shape}"

    mc = torch.load(mathcode_path, map_location="cpu", weights_only=True)
    n_m = int(mc.get("n_math", 64))
    mc_ids = mc["input_ids"].to(torch.int32)
    # Strictly skip reported val rows (0:16 math, n_m:n_m+16 code)
    math_1024 = mc_ids[16:n_m].reshape(-1, 1024)
    code_1024 = mc_ids[n_m + 16 : n_m + 64].reshape(-1, 1024)

    lc = torch.load(longctx_path, map_location="cpu", weights_only=True)
    n_lc_val = int(lc.get("n_val", min(8, len(lc["input_ids"]) // 2)))
    lc_1024 = lc["input_ids"][n_lc_val:, :2048].reshape(-1, 1024)[:16].to(torch.int32)
    assert lc_1024.shape == (16, 1024)

    chat = closure.load_chat(str(chat_path), require_pairs=True)
    prefix.validate(chat, scored=False)
    val_rows = closure.split(chat)
    val_sources = set(chat["source_ids"][:val_rows].tolist())
    close_m, end_m = closure.masks(chat)[:2]
    train_sources_order = []
    seen = set()
    # Prioritize training sources that contain both close & end, then close/end, then remaining training sources.
    candidates = []
    for r in range(val_rows, len(chat["input_ids"])):
        src = int(chat["source_ids"][r])
        if src in val_sources:
            raise ValueError(f"Split leak: source {src} in both train and val")
        has_c = bool(close_m[r].any())
        has_e = bool(end_m[r].any())
        end_pos = int(chat["starts"][r]) + 512
        candidates.append((has_c and has_e, has_c or has_e, -src, src, end_pos))
    candidates.sort(reverse=True)
    for _, _, _, src, end_pos in candidates:
        if src not in seen:
            seen.add(src)
            train_sources_order.append((src, end_pos))
            if len(train_sources_order) == 16:
                break
    assert len(train_sources_order) == 16
    chat_rows = []
    for src, end_pos in train_sources_order:
        t = chat["turn_ids"][src].to(torch.int32)
        hi = min(len(t), max(1024, end_pos))
        lo = max(0, hi - 1024)
        sl = t[lo:hi]
        if len(sl) < 1024:
            sl = F.pad(sl, (0, 1024 - len(sl)), value=closure.EOT)
        chat_rows.append(sl)
    chat_1024 = torch.stack(chat_rows, dim=0)
    assert chat_1024.shape == (16, 1024)

    tokens = torch.cat([fw_ids, math_1024, code_1024, lc_1024, chat_1024], dim=0).contiguous()
    assert tokens.shape == (256, 1024)
    out = Path(out_path)
    tmp = out.with_suffix(".pt.tmp")
    torch.save(
        {
            "tokens": tokens,
            "composition": {"fineweb": 160, "math": 32, "code": 32, "longctx": 16, "chat_train": 16},
            "chat_train_sources": [src for src, _ in train_sources_order],
            "val_sources_excluded": sorted(val_sources),
        },
        tmp,
    )
    os.replace(tmp, out)
    print(f"[V8.6 Calib] Wrote {out} ({tuple(tokens.shape)}, 160 FW + 32 Math + 32 Code + 16 Long + 16 ChatTrain)", flush=True)
    return out


@torch.no_grad()
def capture_bf16_teacher_v86(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    ple_gguf: str | Path = DEFAULT_PLE_BF16,
    out_dir: str | Path = ROOT,
    device: torch.device | None = None,
) -> dict[str, Path]:
    """
    Single-pass GPU BF16 teacher capture with exact BF16 PLE + FP32 router.
    Streams all 40 BF16 layers ONCE from disk and captures BOTH exact top-64 logprobs AND compact
    2048-dim BF16 pre-head hidden states (`h_pre_lm`) for all V8.6 Stage 2 datasets:
      - FineWeb (512x512)
      - MathCode (128x512)
      - WikiText-2 (12x512)
      - LongCtx (16x4096)
      - Intact Causal Prefix Chat (91 rows, preserving exact turn_ids/splits/masks/tail16/causal_sha256)
    """
    from transformers import AutoConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual, Qwen4ExpTextRotaryEmbedding
    import test_iq3xxs_vs_ista as core
    import sm120_gguf_qwen4_formats as q4f
    import build_qwen38_v2_sm120 as v2
    import build_qwen4_v6_sm120 as q4b
    import tune_kl_recovery_qwen4_v6_sm120 as tkrq4
    import qwen4_stage2_fast as s2
    import qwen4_v7_data_builder as db
    import qwen4_v85_closure as closure
    import qwen4_v85_prefix as prefix
    import qwen4_v85_recovery as rec

    t0 = time.perf_counter()
    device = device or torch.device("cuda")
    out_root = Path(out_dir)
    q4f.install_sm120_deltanet_qwen4()

    fw_src = torch.load(ROOT / "teacher_top64_qwen4_fineweb_512x512.pt", map_location="cpu", weights_only=True)
    mc_src = torch.load(ROOT / "teacher_top64_qwen4_mathcode_128x512.pt", map_location="cpu", weights_only=True)
    wt_src = torch.load(ROOT / "teacher_top64_qwen4_wikitext_12x512.pt", map_location="cpu", weights_only=True)
    lc_src = torch.load(ROOT / "teacher_top64_qwen4_longctx_16x4096.pt", map_location="cpu", weights_only=True)
    chat_src = closure.load_chat(str(ROOT / "teacher_top64_qwen4_v85_prefix.pt"), require_pairs=True)
    prefix.validate(chat_src, scored=True)

    fw_ids = fw_src["input_ids"].long()
    mc_ids = mc_src["input_ids"].long()
    wt_ids = wt_src["input_ids"].long()
    lc_ids = lc_src["input_ids"].long()
    all_512 = torch.cat([fw_ids, mc_ids, wt_ids], dim=0)
    n_fw, n_mc, n_wt = len(fw_ids), len(mc_ids), len(wt_ids)
    n_512 = len(all_512)

    chat_rows = range(len(chat_src["input_ids"]))
    chat_turns = prefix.inputs(chat_src, chat_rows)

    config = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    inter = int(text_cfg.moe_intermediate_size)
    loader = core.ShardedWeightsLoader(str(model_dir))

    print(f"[V8.6 Teacher] Precomputing exact PLE from {Path(ple_gguf).name} (single gather for all 5 datasets)...", flush=True)
    ple_batches = [all_512, lc_ids] + list(chat_turns.values())
    gathered = s2.precompute_ple(q4f, str(model_dir), loader, text_cfg, str(ple_gguf), ple_batches, device)
    ple_512 = gathered[0]
    ple_lc = gathered[1]
    ple_chat_list = gathered[2:]
    del gathered, ple_batches

    W_emb = v2.load_hf_tensor(str(model_dir), loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    X_512 = W_emb[all_512].repeat(1, 1, hc_count).contiguous()
    X_lc = W_emb[lc_ids].repeat(1, 1, hc_count).contiguous()
    chat_states = prefix.Corpus(chat_src, chat_turns, W_emb, ple_chat_list, hc_count).batch(chat_rows)
    ple_mod = q4f.PrecomputedPLEEmbedding(ple_512)
    del W_emb, ple_chat_list
    gc.collect()

    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    bs_512 = 16
    bs_lc = 2
    pos_512, mq_512, ml_512 = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, bs_512, 512, device)
    pos_lc, mq_lc, ml_lc = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, bs_lc, int(lc_ids.shape[1]), device)
    _chat_mask_cache = {}

    def chat_masks(n):
        cached = _chat_mask_cache.get(n)
        if cached is None:
            if len(_chat_mask_cache) >= 2:
                _chat_mask_cache.clear()
            cached = q4b.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, 1, n, device)
            _chat_mask_cache[n] = cached
        return cached

    print(f"[V8.6 Teacher] Single-pass BF16 + FP32-router forward: {n_512}x512 + {len(lc_ids)}x{lc_ids.shape[1]} + {len(chat_src['input_ids'])} causal chat rows...", flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(q4b.load_qwen4_layer_cpu, text_cfg, loader, 0, None)
        for idx in range(n_layers):
            layer = fut.result()
            if idx + 1 < n_layers:
                fut = pool.submit(q4b.load_qwen4_layer_cpu, text_cfg, loader, idx + 1, ple_mod if (idx + 1) == ple_lidx else None)
            layer.to(device).eval()
            install_fp32_router(layer)
            gu = layer.mlp.experts.gate_up_proj
            layer.mlp.experts = tkrq4._FixedMoEExperts(
                gu[:, :inter, :].contiguous(), gu[:, inter:, :].contiguous(), layer.mlp.experts.down_proj
            )
            # 1) 512-tok batch (FW + MC + WT)
            if idx == ple_lidx:
                ple_mod.ple_emb_cpu = ple_512
            X_512 = q4b.forward_qwen4_layer_hoisted(
                layer, X_512, (ple_mod if idx == ple_lidx else None), bs_512, pos_512, mq_512, ml_512, device, inplace=True
            )
            # 2) Long-context batch (16x4096)
            if idx == ple_lidx:
                ple_mod.ple_emb_cpu = ple_lc
            X_lc = q4b.forward_qwen4_layer_hoisted(
                layer, X_lc, (ple_mod if idx == ple_lidx else None), bs_lc, pos_lc, mq_lc, ml_lc, device, inplace=True
            )
            # 3) Intact causal chat turns
            chat_states.advance(layer, ple_mod, chat_masks, device)
            del layer, gu
            _chat_mask_cache.clear()
            if (idx + 1) % 8 == 0 or idx == n_layers - 1:
                torch.cuda.empty_cache()
                print(f"  BF16+FP32-router layer {idx+1:2d}/{n_layers} ({time.perf_counter()-t0:.1f}s)", flush=True)

    X_chat = chat_states.gather()
    del chat_states, ple_512, ple_lc
    gc.collect()
    torch.cuda.empty_cache()

    with torch.device("meta"):
        hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
    for nm, _ in list(hc_head.named_parameters()):
        fk = f"model.language_model.hyper_connection_mixer.{nm}"
        t = v2.load_hf_tensor(str(model_dir), loader.weight_map, fk, device, dtype=torch.bfloat16)
        par = hc_head
        parts = nm.split(".")
        for pt in parts[:-1]:
            par = getattr(par, pt)
        setattr(par, parts[-1], nn.Parameter(t, requires_grad=False))
    hc_head.eval()
    W_lm = load_bf16_lm_head(model_dir).to(device=device, dtype=torch.bfloat16)

    def _score_block(X_cpu: torch.Tensor, forced_ids, with_tail: bool = False):
        n_tot, sl, _ = X_cpu.shape
        h_out = torch.empty((n_tot, sl, hidden_size), dtype=torch.bfloat16)
        topk_idx = torch.empty((n_tot, sl, 64), dtype=torch.int32)
        topk_logp = torch.empty((n_tot, sl, 64), dtype=torch.float16)
        tail16 = torch.empty((n_tot, sl, rec.BUCKETS), dtype=torch.float16) if with_tail else None
        head_bs = max(1, min(4, 2048 // sl))
        for s0 in range(0, n_tot, head_bs):
            s1 = min(n_tot, s0 + head_bs)
            hn = hc_head(X_cpu[s0:s1].to(device=device, dtype=torch.bfloat16))
            h_out[s0:s1].copy_(hn.to("cpu", dtype=torch.bfloat16))
            hf = hn.reshape(-1, hidden_size)
            vals_b = torch.empty((hf.shape[0], 64), device=device, dtype=torch.float16)
            inds_b = torch.empty((hf.shape[0], 64), device=device, dtype=torch.int32)
            for c0 in range(0, hf.shape[0], 1024):
                c1 = min(hf.shape[0], c0 + 1024)
                lp = F.log_softmax(torch.mm(hf[c0:c1], W_lm.T, out_dtype=torch.float32), dim=-1)
                v, i = db.topk_with_forced_tokens(lp, k=64, forced_ids=forced_ids)
                if with_tail:
                    tail16[s0:s1].view(-1, rec.BUCKETS)[c0:c1].copy_(rec.teacher_tail(lp, i).cpu())
                vals_b[c0:c1] = v.to(torch.float16)
                inds_b[c0:c1] = i.to(torch.int32)
            topk_idx[s0:s1].copy_(inds_b.view(s1 - s0, sl, 64).cpu())
            topk_logp[s0:s1].copy_(vals_b.view(s1 - s0, sl, 64).cpu())
        return h_out, topk_idx, topk_logp, tail16

    forced = db.QWEN4_FORCED_KL_TOKEN_IDS
    h_512, idx_512, lp_512, _ = _score_block(X_512, forced, with_tail=False)
    del X_512
    h_lc, idx_lc, lp_lc, _ = _score_block(X_lc, forced, with_tail=False)
    del X_lc
    h_chat, idx_chat, lp_chat, tail_chat = _score_block(X_chat, forced, with_tail=True)
    del X_chat, W_lm, hc_head
    gc.collect()
    torch.cuda.empty_cache()

    def _save(name: str, payload: dict) -> Path:
        p = out_root / name
        tmp = p.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, p)
        return p

    meta = {"v86_teacher": True, "ple_type": "BF16" if "BF16" in Path(ple_gguf).name.upper() else "Q8_0", "fp32_router": True}
    paths = {}
    paths["fineweb"] = _save("teacher_v86_bf16ple_fineweb_512x512.pt", {
        "input_ids": fw_src["input_ids"].clone(),
        "topk_idx": idx_512[:n_fw].clone(),
        "topk_logp": lp_512[:n_fw].clone(),
        "h_pre_lm": h_512[:n_fw].clone(),
        "forced_ids": list(forced),
        **meta,
    })
    paths["mathcode"] = _save("teacher_v86_bf16ple_mathcode_128x512.pt", {
        "input_ids": mc_src["input_ids"].clone(),
        "n_math": int(mc_src.get("n_math", 64)),
        "topk_idx": idx_512[n_fw:n_fw + n_mc].clone(),
        "topk_logp": lp_512[n_fw:n_fw + n_mc].clone(),
        "h_pre_lm": h_512[n_fw:n_fw + n_mc].clone(),
        "forced_ids": list(forced),
        **meta,
    })
    paths["wikitext"] = _save("teacher_v86_bf16ple_wikitext_12x512.pt", {
        "input_ids": wt_src["input_ids"].clone(),
        "topk_idx": idx_512[n_fw + n_mc:].clone(),
        "topk_logp": lp_512[n_fw + n_mc:].clone(),
        "h_pre_lm": h_512[n_fw + n_mc:].clone(),
        "forced_ids": list(forced),
        **meta,
    })
    paths["longctx"] = _save("teacher_v86_bf16ple_longctx_16x4096.pt", {
        "input_ids": lc_src["input_ids"],
        "topk_idx": idx_lc.contiguous(),
        "topk_logp": lp_lc.contiguous(),
        "h_pre_lm": h_lc.contiguous(),
        "forced_ids": list(forced),
        **meta,
    })
    chat_out = dict(chat_src)
    chat_out.update(
        topk_idx=idx_chat.contiguous(),
        topk_logp=lp_chat.contiguous(),
        tail16=tail_chat.contiguous(),
        tail_rule=rec.TAIL_RULE,
        h_pre_lm=h_chat.contiguous(),
        forced_ids=list(forced),
        scoring=prefix.SCHEME,
        **meta,
    )
    chat_out["causal_sha256"] = prefix.digest(chat_out)
    prefix.validate(chat_out, scored=True)
    report = prefix.boundary_report(chat_out)
    paths["chat"] = _save("teacher_v86_bf16ple_chat_prefix.pt", chat_out)
    print(f"[V8.6 Teacher] All 5 BF16-PLE+FP32-router caches saved in {(time.perf_counter()-t0)/60:.2f} min!", flush=True)
    print(f"[V8.6 Teacher] Causal chat boundary support: {report}", flush=True)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-calib", action="store_true", help="Build 256x1024 multi-domain Stage 1 calib tensor")
    p.add_argument("--build-caches", action="store_true", help="Capture V8.6 BF16-PLE + FP32-router teacher caches + h_pre_lm")
    p.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--ple-gguf", type=str, default=str(DEFAULT_PLE_BF16))
    args = p.parse_args()
    if args.build_calib:
        build_multidomain_stage1_calib()
    if args.build_caches:
        capture_bf16_teacher_v86(args.model_dir, args.ple_gguf)


if __name__ == "__main__":
    main()
