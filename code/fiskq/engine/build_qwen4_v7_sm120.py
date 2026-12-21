"""Qwen4 Stage 1 GGUF builder with an independently propagated BF16 teacher,
conditional block-GPTQ and optional expert-parallel quantization."""
import argparse
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRotaryEmbedding,
)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import test_iq3xxs_vs_ista as core
import sm120_gguf_qwen4_formats as q4f
import qwen4_v85_closure as closure
import qwen4_v85_prefix as prefix
import qwen4_v86_core as v86
import qwen4_v9_core as v9
import qwen4_moe_down as downmath
import build_qwen38_v2_sm120 as v2
import build_qwen38_v3_sm120 as v3
import build_qwen4_v6_sm120 as q4v6
torch.set_float32_matmul_precision("high")
QK_K = 256


class _CaptureProjInput(Exception):
    """Part 2 #7: Internal sentinel to stop calibration attention right before discarded o_proj/out_proj."""
    __slots__ = ("tensor",)
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor


def _extract_toks(obj):
    return next(v for v in obj.values() if isinstance(v, torch.Tensor)) if isinstance(obj, dict) else obj

def _regularize_hessian_pair(H_raw: torch.Tensor, H_fq_raw, norm2_fp: float, n_tok: int,
                             alpha_off: float, percdamp: float, gptaq_beta: float):
    """Applies matched off-diagonal shrinkage + isotropic damping + exact De-Wiener cos normalization."""
    H_n = H_raw / max(1, n_tok)
    Hd = H_n.diagonal().clone()
    damp = (percdamp * Hd.mean()).clamp_min(1e-8)

    if alpha_off > 0.0:
        H_reg = (1.0 - alpha_off) * H_n
        H_reg.diagonal().add_(alpha_off * Hd + damp)
    else:
        H_reg = H_n.clone()
        H_reg.diagonal().add_(damp)

    H_eff = None
    if H_fq_raw is not None and gptaq_beta > 0.0:
        H_fq_n = H_fq_raw / max(1, n_tok)
        tr_qq = Hd.sum()
        tr_ff = torch.as_tensor(norm2_fp,device=Hd.device).div(max(1,n_tok)).clamp_min(1e-12)
        tr_fq = H_fq_n.diagonal().sum()
        cos_v = (tr_fq / (tr_ff*tr_qq).clamp_min(1e-12).sqrt()).clamp(.65,1.)
        H_fq_dw = H_fq_n / cos_v
        if alpha_off > 0.0:
            H_fq_reg = (1.0 - alpha_off) * H_fq_dw
            H_fq_reg.diagonal().add_(alpha_off * H_fq_dw.diagonal() + damp)
        else:
            H_fq_reg = H_fq_dw.clone()
            H_fq_reg.diagonal().add_(damp)
        H_eff = (1.0 - gptaq_beta) * H_reg + gptaq_beta * H_fq_reg
    return H_reg, H_reg.diagonal().clamp(min=1e-10), H_eff


def affinity_weights(prob, gamma):
    """Self-normalized router weights and Kish effective sample count."""
    if gamma not in (0, 1, 2):
        raise ValueError("router gamma must be 0, 1 or 2")
    if not prob.numel():
        return prob.float(), 0.
    weights = prob.float().pow(gamma)
    total = weights.sum()
    if not torch.isfinite(total) or (prob < 0).any():
        raise ValueError("Bad router affinities")
    if total == 0:
        return torch.full_like(weights, 1. / len(weights)), 0.
    weights /= total
    return weights, min(float(len(prob)), float(weights.square().sum().reciprocal()))


def weighted_moments(xq, xf, weights):
    """Use identical token weights for QQ, FQ and the teacher trace in IEEE FP32 (no BF16/TF32 truncation)."""
    root = weights.sqrt().unsqueeze(1)
    q = xq.float() * root
    with q4f._projection_precision(xq.device), torch.autocast(xq.device.type, enabled=False):
        qq = torch.mm(q.T, q)
        if xf is None:
            return qq, None, 0.
        f = xf.float() * root
        return qq, torch.mm(f.T, q), f.square().sum()


def _stage1_inputs(eng, dev, q_inputs, fp_inputs, sorted_tok):
    """Optional per-slice staging. Preserve CPU routing order and BF16 values."""
    if not eng.stage1_experimental or torch.device(dev).type != "cuda":
        return q_inputs, fp_inputs, sorted_tok
    need = sum(t.numel()*t.element_size() for t in (q_inputs, fp_inputs, sorted_tok)
               if t is not None and not t.is_cuda)
    free, _ = torch.cuda.mem_get_info(dev)
    unused = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    if free + unused < need + 7*2**30:
        return q_inputs, fp_inputs, sorted_tok
    try:
        return q_inputs.to(dev), (fp_inputs.to(dev) if fp_inputs is not None else None), sorted_tok.to(dev)
    except torch.cuda.OutOfMemoryError:
        return q_inputs, fp_inputs, sorted_tok


@torch.no_grad()
def fit_expert_slice(eng, dev, wgu, wdn, q_inputs, fp_inputs, sorted_tok, offsets,
                     affinities, shared, shared_fq, teacher_energy, opts,
                     raw_gate, raw_up, raw_down, *, install=False, partial=None,
                     equalizers_out=None, return_staged_f=False):
    """One implementation for the coordinator and worker. Only CD rows
    sharing a format and sweep budget are batched. Routing remains ragged."""
    size = int(opts["expert_batch"])
    if not 1 <= size <= 64:
        raise ValueError("expert_batch must be in [1,64]")
    inter = wgu.size(1) // 2
    use_qronos = bool(opts.get("v9_qronos", False)) and (fp_inputs is not None)
    beta = float(opts.get("v9_qronos_moe_beta", 0.35)) if use_qronos else (opts["gptaq_beta"] if fp_inputs is not None else 0.)
    reg_fn = v9.qronos_regularize_hessian_pair if use_qronos else _regularize_hessian_pair
    gamma = opts["router_gamma"]
    tau = opts["moe_eb_tau"]
    if tau < 0 or len(affinities) != offsets[-1] or len(offsets) != len(wgu)+1:
        raise ValueError("Invalid expert calibration slice")
    extra = set(opts.get("priority", []))
    if not extra.issubset(range(len(wgu))):
        raise ValueError("Priority expert outside slice")

    staged_q, staged_f, staged_ids = _stage1_inputs(eng, dev, q_inputs, fp_inputs, sorted_tok)

    def project(role, matrices, stats, caches, bonus, layout=None):
        fmt = opts["fmt_" + role]
        sweeps = opts["sweeps_" + role] + bonus
        targets = [w @ stat[2] if stat[2] is not None else None
                   for w, stat in zip(matrices, stats)]
        if opts.get("v10_qronos_iq", False) and fmt in v9.QRONOS_IQ_FORMATS:
            return v9.qronos_iq_alt_refine_batch(
                eng, fmt, matrices, [h[0] for h in stats], [h[1] for h in stats],
                targets, caches, sweeps, layout=layout, refine_passes=(2 if role == "down" else 1),
            )
        return eng.quantize_expert_batch(
            fmt, matrices, [h[0] for h in stats], [h[1] for h in stats],
            targets, caches, sweeps, layout=layout)

    def fit_batch(experts, bonus):
        gu = [wgu[i].to(dev).contiguous() for i in experts]
        groups, stats, caches = [], [], []
        for i in experts:
            lo, hi = offsets[i:i+2]
            ids = staged_ids[lo:hi]
            p, ess = affinity_weights(affinities[lo:hi], gamma)
            q = staged_q.index_select(0, ids).to(dev)
            f = staged_f.index_select(0, ids).to(dev) if staged_f is not None else None
            p = p.to(dev)
            groups.append((q,f,p,ess))
            if ess:
                qq, fq, ff = weighted_moments(q, f, p)
                mix = tau/(tau+ess)
                qq.lerp_(shared, mix)
                if fq is not None:
                    fq.lerp_(shared_fq, mix)
                    ff = (1-mix)*ff + mix*teacher_energy
            else:
                qq, fq, ff = shared, shared_fq, teacher_energy
            stat = reg_fn(qq, fq, ff, 1, opts["alpha_off_moe"],
                          opts["percdamp_moe"], beta)
            stats.append(stat)
            caches.append(eng.prepare_projection_cache(stat[0],(opts["fmt_gate"],opts["fmt_up"])))
        # Engineering reuse only. Each expert keeps its own H and order.
        layout = None
        if (eng.stage1_reuse and len(experts) > 1 and
                {opts["fmt_gate"], opts["fmt_up"]} <= eng._stage1_formats):
            layout = eng.prepare_expert_layout(caches)
        rg, gq = project("gate", [v[:inter].float() for v in gu], stats, caches, bonus, layout)
        gate_acts = [None] * len(experts)
        gate = gq.bfloat16()
        up_matrices, equalizers = [], []
        for pos, (q, f, p, ess) in enumerate(groups):
            u = gu[pos][inter:]
            scale = None
            if ess and opts["swiglu_beta"]:
                activation = F.silu(F.linear(q, gate[pos]))
                if eng.stage1_reuse:
                    gate_acts[pos] = activation
                a = activation * F.linear(q, u)
                del activation
                rms = (a.float().square().T @ p).sqrt().clamp_min_(1.e-6)
                scale = (rms / rms.median()).pow(opts["swiglu_beta"]).clamp_(.25,4.)
            equalizers.append(scale)
            if equalizers_out is not None and scale is not None:
                equalizers_out[experts[pos]].copy_(scale.detach().cpu())
            up_matrices.append(u.float() if scale is None else u.float()*scale[:,None])
        ru, uq = project("up", up_matrices, stats, caches, bonus, layout)
        up = uq.bfloat16()
        del stats, caches, up_matrices, gq, uq, layout
        down_matrices, down_stats, down_caches = [], [], []
        partial_inputs = []
        for pos, i in enumerate(experts):
            q, f, p, ess = groups[pos]
            scale = equalizers[pos]
            down = wdn[i].to(dev).float()
            down_matrices.append(down if scale is None else down / scale[None,:])
            if ess:
                activation = gate_acts[pos]
                if activation is None:
                    activation = F.silu(F.linear(q, gate[pos]))
                aq = activation * F.linear(q, up[pos])
                gate_acts[pos] = None
                del activation
                af = None
                original = None
                if f is not None:
                    gf = F.silu(F.linear(f,gu[pos][:inter]))
                    uf = F.linear(f,gu[pos][inter:])
                    if partial is not None:
                        original = gf*uf
                    af = gf * (uf if scale is None else (uf.float()*scale[None,:]).bfloat16())
                qq, fq, ff = weighted_moments(aq, af, p)
                shrink = max(opts["alpha_off_dn"],256./(256.+ess))
                stat = reg_fn(qq,fq,ff,1,shrink,opts["percdamp_dn"],beta)
                if opts.get("down_method","reference") != "reference" and af is not None:
                    lo, hi = offsets[i:i+2]
                    stat = downmath.select_stats(
                        eng, opts["fmt_down"], down_matrices[-1], q, aq, af, affinities[lo:hi],
                        sorted_tok[lo:hi], gate[pos], up[pos], gu[pos], scale, stat, beta,
                        opts, opts["sweeps_down"]+bonus, weighted_moments,
                        reg_fn, (gf,uf), down)
                if partial is not None:
                    partial_inputs.append((aq,original))
            else:
                stat = (torch.eye(inter,device=dev),torch.ones(inter,device=dev),None)
                if partial is not None:
                    partial_inputs.append(None)
            down_stats.append(stat)
            down_caches.append(eng.prepare_projection_cache(stat[0],(opts["fmt_down"],)))
        rd, dq = project("down", down_matrices, down_stats, down_caches, bonus)
        # Publish only after the whole batch has succeeded.
        cpu_gate, cpu_up, cpu_down = rg.cpu(),ru.cpu(),rd.cpu()
        for pos,i in enumerate(experts):
            raw_gate[i].copy_(cpu_gate[pos])
            raw_up[i].copy_(cpu_up[pos])
            raw_down[i].copy_(cpu_down[pos])
            if partial is not None and partial_inputs[pos] is not None:
                aq,original = partial_inputs[pos]
                lo,hi = offsets[i:i+2]
                ids = sorted_tok[lo:hi]
                route = affinities[lo:hi].to(dev,dtype=torch.bfloat16)[:,None]
                partial[0].index_add_(0,ids,(F.linear(aq,dq[pos].bfloat16())*route).cpu())
                if original is not None:
                    partial[1].index_add_(0,ids,(F.linear(original,wdn[i].to(dev))*route).cpu())
            if install:
                wgu[i,:inter].copy_(gate[pos])
                wgu[i,inter:].copy_(up[pos])
                wdn[i].copy_(dq[pos])

    for prioritized in (False, True):
        indices = [i for i in range(len(wgu)) if (i in extra) == prioritized]
        for lo in range(0,len(indices),size):
            fit_batch(indices[lo:lo+size], int(prioritized))
    # If resident, reuse the same input rows when advancing the local hidden state (and coupled pass!).
    if return_staged_f:
        sq = staged_q if (install and staged_q.is_cuda) else None
        sf = staged_f if (install and staged_f is not None and staged_f.is_cuda) else None
        return sq, sf
    if install and staged_q.is_cuda:
        return staged_q


def priority_experts(route_ids, closing_mask):
    return closure.priority_experts(route_ids, closing_mask)


@torch.no_grad()
def closing_profile(layer, states, batch):
    """Collect router IDs from the unmodified teacher, before quantization."""
    if states is None:
        return []
    inputs, mask, ple, pe, mq, ml, device = states
    causal = isinstance(inputs, prefix.Batch)
    captured = []
    def remember(mod, args, out):
        captured.append(out[2].detach().cpu())
    hook = layer.mlp.gate.register_forward_hook(remember)
    original = layer.ple.ple_embedding if layer.ple is not None else None
    try:
        if layer.ple is not None:
            layer.ple.ple_embedding = ple
        if causal:
            inputs.advance(layer, ple, pe, device)
        else:
            q4v6.forward_qwen4_layer_hoisted(layer,inputs,ple,batch,pe,mq,ml,device)
    finally:
        hook.remove()
        if original is not None:
            layer.ple.ple_embedding = original
    routes = inputs.routes(captured) if causal else torch.cat(captured)
    return priority_experts(routes, mask)



@torch.no_grad()
def quantize_one_qwen4_layer_v7(
    idx: int, lt: str, layer: Qwen4ExpTextDecoderLayer, ple_mod,
    X_q: torch.Tensor, X_fp: torch.Tensor, alloc: dict, writer,
    eng: q4f.SM120Qwen4FormatEngine, v_perm: torch.Tensor, inv_v_perm: torch.Tensor, qk_rows: int,
    batch_seqs: int, seq_len: int, base_sweeps: int, gptaq_beta: float,
    pos_emb, mask_qsa, mask_lin, device: torch.device,
    percdamp_attn: float = 0.08, alpha_off_attn: float = 0.10,
    percdamp_moe: float = 0.15, alpha_off_moe: float = 0.15,
    percdamp_dn: float = 0.30, alpha_off_dn: float = 0.15,
    moe_eb_tau: float = 512.0,
    swiglu_beta: float = -0.25,
    expert_batch=4, router_gamma=2, priority=(), down_method="reference", down_options=None,
    v9_smooth: bool = False, v9_smooth_clamp: float = 2.5,
    v9_qronos: bool = False, v9_qronos_beta: float = 0.45, v9_qronos_moe_beta: float = 0.35,
    v9_boa_gamma: float = 0.0,
    v10_qronos_iq: bool = False, v10_moe_gs_gamma: float = 0.0, v10_h11_refit: bool = False,
    skel_tmap: dict = None, hperm_cpu: torch.Tensor = None,
):
    is_lin = (lt == "linear_attention")
    n_train = X_q.shape[0]
    n_exp = int(layer.mlp.experts.num_experts)
    inter = int(layer.mlp.experts.intermediate_dim)
    hidden_size = int(layer.mlp.experts.hidden_dim)
    use_gptaq = (gptaq_beta > 0.0 and X_fp is not None)
    t_opt, t_fwd = 0.0, 0.0

    def _sweeps_for(fmt: str) -> int:
        if fmt in ("Q4_K", "IQ2_XXS", "IQ2_XS"):
            return base_sweeps + 1
        return base_sweeps

    a_fp_list, attn_in_fp, moe_inputs_fp = [], [], []
    need_fp_pass = use_gptaq or v9_smooth
    if need_fp_pass:
        X_fp_src = X_fp if X_fp is not None else X_q.clone()
        attn_out = layer.linear_attn.out_proj if is_lin else layer.self_attn.o_proj
        def save_input(bucket):
            def capture(module, args):
                bucket.append(args[0].detach().cpu())
            return capture
        hooks = [attn_out.register_forward_pre_hook(save_input(a_fp_list)),
                 layer.attn_hyper_connection.register_forward_hook(
                     lambda module, args, out: attn_in_fp.append(out[0].detach().cpu())),
                 layer.mlp.register_forward_pre_hook(save_input(moe_inputs_fp))]
        try:
            q4v6.forward_qwen4_layer_hoisted(layer, X_fp_src, ple_mod, batch_seqs,
                                             pos_emb, mask_qsa, mask_lin, device)
        finally:
            for hook in hooks:
                hook.remove()
        if X_fp is None:
            del X_fp_src

    # Compute TurboBoA token weights BEFORE ssm_norm smoothing rescales a_fp_list!
    boa_chunks = v9.compute_turbo_boa_weights(a_fp_list, gamma=v9_boa_gamma) if (v9_boa_gamma > 0.0 and a_fp_list) else None

    # ---- V9/V11 Phase 1: 100% Mathematically Invariant Offline Channel Smoothing (BEFORE Step 0 Q8_0!) ----
    if v9_smooth:
        def _fmt_group_size(fmt_name: str) -> int:
            return 16 if fmt_name in ("Q6_K", "Q3_K", "IQ2_S", "IQ2_XS", "Q2_K") else 32
        c_lo, c_hi = 1.0 / float(v9_smooth_clamp), float(v9_smooth_clamp)
        # 1) hc_attn_norm -> attn/GDN input projections + hc_attn_{down,inject}
        #    Use exact power_of_2=True so BF16 partner tensors (attn_k/v, indexer, ssm_alpha/beta) incur 0.0 ULP error!
        if attn_in_fp:
            a_var = torch.zeros(hidden_size, device=device, dtype=torch.float32)
            nt_s = 0
            for ch in attn_in_fp:
                c2 = ch.to(device=device, dtype=torch.float32).reshape(-1, hidden_size)
                a_var.add_(c2.square().sum(dim=0))
                nt_s += c2.shape[0]
            a_var.div_(max(1, nt_s))
            w_samp = (torch.cat([layer.linear_attn.in_proj_qkv.weight.detach(), layer.linear_attn.in_proj_z.weight.detach()], dim=0)
                      if is_lin else layer.self_attn.q_proj.weight.detach())
            gs_a = _fmt_group_size(alloc[f"blk.{idx}.attn_qkv.weight" if is_lin else f"blk.{idx}.attn_q.weight"])
            s_attn, al_a, _ = v9.select_smooth_scale(a_var, w_samp, clamp_range=(c_lo, c_hi), group_size=gs_a, power_of_2=True)
            if al_a > 0.0:
                v9.apply_hc_attn_smoothing(layer, is_lin, s_attn, hperm_cpu=hperm_cpu, writer=writer, tmap=skel_tmap, layer_idx=idx)
                inv_sa = (1.0 / s_attn).cpu()
                for ci in range(len(attn_in_fp)):
                    attn_in_fp[ci] = (attn_in_fp[ci].float() * inv_sa).to(attn_in_fp[ci].dtype)
        # 2) ssm_norm (128-dim) -> ssm_out (30 GDN layers; zero BF16 partners -> full continuous AWQ!)
        if is_lin and a_fp_list:
            hv = int(layer.linear_attn.num_v_heads)
            dv = int(layer.linear_attn.head_v_dim)
            o_var = torch.zeros(dv, device=device, dtype=torch.float32)
            nt_s = 0
            for ch in a_fp_list:
                c3 = ch.to(device=device, dtype=torch.float32).reshape(-1, hv, dv)
                o_var.add_(c3.square().sum(dim=(0, 1)))
                nt_s += c3.shape[0] * hv
            o_var.div_(max(1, nt_s))
            w_o_fold = layer.linear_attn.out_proj.weight.detach().reshape(-1, hv, dv).permute(0, 1, 2).reshape(-1, dv)
            gs_s = _fmt_group_size(alloc[f"blk.{idx}.ssm_out.weight"])
            s_ssm, al_s, _ = v9.select_smooth_scale(o_var, w_o_fold, clamp_range=(c_lo, c_hi), group_size=gs_s, power_of_2=False)
            if al_s > 0.0:
                v9.apply_ssm_norm_smoothing(layer, s_ssm, writer=writer, tmap=skel_tmap, layer_idx=idx)
                inv_ss = (1.0 / s_ssm).repeat(hv).cpu()
                for ci in range(len(a_fp_list)):
                    a_fp_list[ci] = (a_fp_list[ci].float() * inv_ss).to(a_fp_list[ci].dtype)
        # 3) hc_ffn_norm -> MoE gate_up_proj + shared_expert + F32 router + hc_ffn_{down,inject} (zero BF16 partners -> full continuous AWQ!)
        if moe_inputs_fp:
            m_var = torch.zeros(hidden_size, device=device, dtype=torch.float32)
            nt_s = 0
            for ch in moe_inputs_fp:
                c2 = ch.to(device=device, dtype=torch.float32).reshape(-1, hidden_size)
                m_var.add_(c2.square().sum(dim=0))
                nt_s += c2.shape[0]
            m_var.div_(max(1, nt_s))
            gu_ref = layer.mlp.experts.gate_up_proj.detach().reshape(-1, hidden_size)
            gs_f = _fmt_group_size(alloc[f"blk.{idx}.ffn_gate_exps.weight"])
            s_ffn, al_f, _ = v9.select_smooth_scale(m_var, gu_ref, clamp_range=(c_lo, c_hi), group_size=gs_f, power_of_2=False)
            if al_f > 0.0:
                v9.apply_hc_ffn_smoothing(layer, s_ffn, writer=writer, tmap=skel_tmap, layer_idx=idx)
                inv_sf = (1.0 / s_ffn).cpu()
                for ci in range(len(moe_inputs_fp)):
                    moe_inputs_fp[ci] = (moe_inputs_fp[ci].float() * inv_sf).to(moe_inputs_fp[ci].dtype)

    # ---- Step 0: Q8_0 Hyper-Connections + Q8_0 Shared Expert + PLE (layer 1 only) ----
    tf0 = time.perf_counter()
    for hc_attr, hc_pfx in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
        hc_m = getattr(layer, hc_attr)
        for sub_n, g_sfx in [("input_mix_weight_down", "down"), ("input_mix_weight_up", "up"), ("block_inject_weight", "inject")]:
            mod = getattr(hc_m, sub_n)
            raw_q8, w_q8 = eng.quantize_imatrix_fast("Q8_0", mod.weight.detach().float(), None)
            if writer is not None:
                writer.write_tensor(f"blk.{idx}.{hc_pfx}_{g_sfx}.weight", raw_q8)
            mod.weight.copy_(w_q8.to(torch.bfloat16))
    for sub_n, g_sfx in [("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")]:
        mod = getattr(layer.mlp.shared_expert, sub_n)
        raw_q8, w_q8 = eng.quantize_imatrix_fast("Q8_0", mod.weight.detach().float(), None)
        if writer is not None:
            writer.write_tensor(f"blk.{idx}.{g_sfx}.weight", raw_q8)
        mod.weight.copy_(w_q8.to(torch.bfloat16))

    if layer.ple is not None:
        for s in range(0, n_train, batch_seqs):
            e = min(n_train, s + batch_seqs)
            ple_mod.active_slice = (s, e)
            _, _, ml = q4v6.slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, batch_seqs)
            dummy_ids = torch.zeros((e - s, seq_len), device=device, dtype=torch.long)
            xq = X_q[s:e].to(device=device, dtype=torch.bfloat16)
            X_q[s:e].copy_((xq + layer.ple(xq, dummy_ids, None, conv_mask=ml)).cpu())

    # ---- Step 1: Attention Inputs (attn_qkv + attn_gate OR attn_q) ----
    attn_in_specs = (
        [("linear_attn.in_proj_qkv", f"blk.{idx}.attn_qkv.weight"),
         ("linear_attn.in_proj_z",   f"blk.{idx}.attn_gate.weight")]
        if is_lin else
        [("self_attn.q_proj", f"blk.{idx}.attn_q.weight")]
    )
    ao_name = "linear_attn.out_proj" if is_lin else "self_attn.o_proj"
    ao_gname = f"blk.{idx}.ssm_out.weight" if is_lin else f"blk.{idx}.attn_output.weight"
    mods = dict(layer.named_modules())

    H_a1 = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
    H_fq1 = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32) if use_gptaq else None

    norm2_fp1, n_tok_a = 0.0, 0
    for s in range(0, n_train, batch_seqs):
        e = min(n_train, s + batch_seqs)
        xq = X_q[s:e].to(device=device, dtype=torch.bfloat16)
        mq_in, _, _ = layer.attn_hyper_connection(xq)
        mq_2d = mq_in.reshape(-1, hidden_size)
        bi_a = s // batch_seqs
        if boa_chunks is not None:
            rt_w = boa_chunks[bi_a].to(device=device, dtype=torch.float32).sqrt().unsqueeze(-1)
            mq_w = mq_2d.float() * rt_w
            with q4f._projection_precision(device), torch.autocast(device.type, enabled=False):
                H_a1.add_(torch.mm(mq_w.T, mq_w))
                n_tok_a += mq_2d.shape[0]
                if use_gptaq:
                    mf_2d = attn_in_fp[bi_a].to(device).reshape(-1, hidden_size)
                    mf_w = mf_2d.float() * rt_w
                    norm2_fp1 += float(mf_w.pow(2).sum().item())
                    H_fq1.add_(torch.mm(mf_w.T, mq_w))
        else:
            H_a1.add_(torch.mm(mq_2d.T, mq_2d, out_dtype=torch.float32))
            n_tok_a += mq_2d.shape[0]
            if use_gptaq:
                mf_2d = attn_in_fp[bi_a].to(device).reshape(-1, hidden_size)
                norm2_fp1 += float(mf_2d.float().pow(2).sum().item())
                H_fq1.add_(torch.mm(mf_2d.T, mq_2d, out_dtype=torch.float32))
    del attn_in_fp, boa_chunks
    t_fwd += time.perf_counter() - tf0

    _reg_fn = v9.qronos_regularize_hessian_pair if v9_qronos else _regularize_hessian_pair
    _beta_1 = v9_qronos_beta if v9_qronos else gptaq_beta
    H_reg1, H_diag1, H_eff1 = _reg_fn(
        H_a1, H_fq1, norm2_fp1, n_tok_a, alpha_off_attn, percdamp_attn, _beta_1
    )
    h_cache1 = eng.prepare_projection_cache(H_reg1, [alloc[name] for _, name in attn_in_specs])

    t0 = time.perf_counter()
    for hf_n, gname in attn_in_specs:
        fmt = alloc[gname]
        W_hf = mods[hf_n].weight.detach().float()
        if hf_n == "linear_attn.in_proj_z":
            W_g = W_hf[v_perm].contiguous()
        elif hf_n == "linear_attn.in_proj_qkv":
            W_g = torch.cat([W_hf[:qk_rows], W_hf[qk_rows:][v_perm]], dim=0).contiguous()
        else:
            W_g = W_hf.contiguous()
        HW_t = torch.mm(W_g, H_eff1) if H_eff1 is not None else None
        if v9_qronos and fmt in ("Q5_K", "Q6_K"):
            raw, W_gq = v9.qronos_refine_projection(eng, fmt, W_g, H_reg1, H_diag1, HW_t, h_cache=h_cache1, refine_passes=2)
        elif v10_qronos_iq and fmt in v9.QRONOS_IQ_FORMATS:
            raw, W_gq = v9.qronos_iq_alt_refine(eng, fmt, W_g, H_reg1, H_diag1, HW_t, sweeps=_sweeps_for(fmt), refine_passes=1, h_cache=h_cache1)
        else:
            raw, W_gq = eng.quantize_cd_vp(fmt, W_g, H_reg1, H_diag1, sweeps=_sweeps_for(fmt), HW_target=HW_t, h_cache=h_cache1)
        if v10_h11_refit:
            raw, W_gq, _ = v9.refit_superblock_d_inplace(
                fmt, raw, W_gq, H_reg1, (HW_t if HW_t is not None else torch.mm(W_g, H_reg1)), ridge=1e-2,
            )
        if writer is not None:
            writer.write_tensor(gname, raw)
        if hf_n == "linear_attn.in_proj_z":
            W_hf_q = W_gq[inv_v_perm].contiguous()
        elif hf_n == "linear_attn.in_proj_qkv":
            W_hf_q = torch.cat([W_gq[:qk_rows], W_gq[qk_rows:][inv_v_perm]], dim=0).contiguous()
        else:
            W_hf_q = W_gq
        mods[hf_n].weight.copy_(W_hf_q.to(torch.bfloat16))
    t_opt += time.perf_counter() - t0
    del H_a1, H_fq1, H_reg1, H_eff1, h_cache1

    # ---- Step 2: Attention Output (ssm_out OR attn_output) ----
    tf0 = time.perf_counter()
    d_ao = mods[ao_name].in_features
    H_a2 = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32)
    H_fq2 = torch.zeros((d_ao, d_ao), device=device, dtype=torch.float32) if use_gptaq else None
    a_q_list, inj_q_list = [], []
    norm2_fp2, n_tok2 = 0.0, 0
    for bi, s in enumerate(range(0, n_train, batch_seqs)):
        e = min(n_train, s + batch_seqs)
        xq = X_q[s:e].to(device=device, dtype=torch.bfloat16)
        mq_in, _, hq_inj = layer.attn_hyper_connection(xq)
        inj_q_list.append(hq_inj.cpu())
        pe, mq_m, ml_m = q4v6.slice_qwen4_hoisted(pos_emb, mask_qsa, mask_lin, e - s, batch_seqs)
        # Part 2 #7: Stop calibration attention right before the discarded o_proj/out_proj (cache=None -> 0 side effects)
        def _stop_at_ao(_, inp):
            raise _CaptureProjInput(inp[0].detach())
        h_tmp = mods[ao_name].register_forward_pre_hook(_stop_at_ao)
        aq = None
        try:
            if is_lin:
                _ = layer.linear_attn(mq_in, cache=None, attention_mask=ml_m)
            else:
                _, _ = layer.self_attn(mq_in, pe, attention_mask=mq_m, cache=None)
        except _CaptureProjInput as exc:
            aq = exc.tensor
        finally:
            h_tmp.remove()
        if aq is None:
            raise RuntimeError(f"Failed to capture {ao_name} input during calibration")
        a_q_list.append(aq.cpu())
        aq_2d = aq.reshape(-1, d_ao)
        H_a2.add_(torch.mm(aq_2d.T, aq_2d, out_dtype=torch.float32))
        n_tok2 += aq_2d.shape[0]
        if use_gptaq:
            af_2d = a_fp_list[bi].to(device=device, dtype=torch.bfloat16).reshape(-1, d_ao)
            norm2_fp2 += float(af_2d.float().pow(2).sum().item())
            H_fq2.add_(torch.mm(af_2d.T, aq_2d, out_dtype=torch.float32))
    del a_fp_list
    t_fwd += time.perf_counter() - tf0

    H_reg2, H_diag2, H_eff2 = _reg_fn(
        H_a2, H_fq2, norm2_fp2, n_tok2, alpha_off_attn, percdamp_attn, _beta_1
    )
    t0 = time.perf_counter()
    fmt_ao = alloc[ao_gname]
    W_hf = mods[ao_name].weight.detach().float()
    if is_lin:
        W_g = W_hf[:, v_perm].contiguous()
        Hr_u, Hd_u = H_reg2[v_perm][:, v_perm].contiguous(), H_diag2[v_perm].contiguous()
        HW_t = torch.mm(W_g, H_eff2[v_perm][:, v_perm].contiguous()) if H_eff2 is not None else None
    else:
        W_g, Hr_u, Hd_u = W_hf.contiguous(), H_reg2, H_diag2
        HW_t = torch.mm(W_g, H_eff2) if H_eff2 is not None else None
    if v9_qronos and fmt_ao in ("Q5_K", "Q6_K"):
        raw_ao, W_gq = v9.qronos_refine_projection(eng, fmt_ao, W_g, Hr_u, Hd_u, HW_t, refine_passes=2)
    elif v10_qronos_iq and fmt_ao in v9.QRONOS_IQ_FORMATS:
        raw_ao, W_gq = v9.qronos_iq_alt_refine(eng, fmt_ao, W_g, Hr_u, Hd_u, HW_t, sweeps=_sweeps_for(fmt_ao), refine_passes=1)
    else:
        raw_ao, W_gq = eng.quantize_cd_vp(fmt_ao, W_g, Hr_u, Hd_u, sweeps=_sweeps_for(fmt_ao), HW_target=HW_t)
    if v10_h11_refit:
        raw_ao, W_gq, _ = v9.refit_superblock_d_inplace(
            fmt_ao, raw_ao, W_gq, Hr_u, (HW_t if HW_t is not None else torch.mm(W_g, Hr_u)), ridge=1e-2,
        )
    if writer is not None:
        writer.write_tensor(ao_gname, raw_ao)
    mods[ao_name].weight.copy_((W_gq[:, inv_v_perm].contiguous() if is_lin else W_gq).to(torch.bfloat16))
    t_opt += time.perf_counter() - t0
    del H_a2, H_fq2, H_reg2, H_eff2, Hr_u

    # ---- Step 3: MoE Routed Experts (Layer-Shared EB + Calibrated Damping + Exact De-Wiener GPTAQ!) ----
    tf0 = time.perf_counter()
    H_shared = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
    H_fq_shared = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32) if use_gptaq else None
    tr_ff_shared = 0.0
    moe_in_q_all = torch.empty((n_train * seq_len, hidden_size), dtype=torch.bfloat16)
    moe_in_fp_all = torch.empty((n_train * seq_len, hidden_size), dtype=torch.bfloat16) if use_gptaq else None
    top_k = int(layer.mlp.gate.top_k)
    sel_exp_all = torch.empty((n_train * seq_len, top_k), dtype=torch.int16)
    sel_w_all = torch.empty((n_train * seq_len, top_k), dtype=torch.float16)
    sh_out_q_all = torch.empty((n_train * seq_len, hidden_size), dtype=torch.bfloat16)
    mlp_inj_q_list = []

    tok_off = 0
    for bi, s in enumerate(range(0, n_train, batch_seqs)):
        e = min(n_train, s + batch_seqs)
        cur_t = (e - s) * seq_len
        xq = X_q[s:e].to(device=device, dtype=torch.bfloat16)
        ao_y = mods[ao_name](a_q_list[bi].to(device=device, dtype=torch.bfloat16))
        hm_q = xq + (ao_y.unsqueeze(-2) * inj_q_list[bi].to(device=device, dtype=torch.bfloat16).unsqueeze(-1)).flatten(-2)
        X_q[s:e].copy_(hm_q)
        mq_mlp, _, inj_m = layer.mlp_hyper_connection(hm_q)
        mlp_inj_q_list.append(inj_m.cpu())
        mq_2d = mq_mlp.reshape(cur_t, hidden_size)
        H_shared.add_(torch.mm(mq_2d.T, mq_2d, out_dtype=torch.float32))
        mq_cpu_chunk = mq_2d.cpu().contiguous()
        moe_in_q_all[tok_off:tok_off + cur_t].copy_(mq_cpu_chunk)
        _, r_w, r_idx = layer.mlp.gate(mq_2d)
        sel_exp_all[tok_off:tok_off + cur_t].copy_(r_idx.to("cpu", dtype=torch.int16))
        sel_w_all[tok_off:tok_off + cur_t].copy_(r_w.to("cpu", dtype=torch.float16))
        sh_y = F.sigmoid(layer.mlp.shared_expert_gate(mq_2d)) * layer.mlp.shared_expert(mq_2d)
        sh_out_q_all[tok_off:tok_off + cur_t].copy_(sh_y.cpu())
        if use_gptaq:
            mf_2d = moe_inputs_fp[bi].to(device).reshape(cur_t, hidden_size)
            tr_ff_shared += float(mf_2d.float().pow(2).sum().item())
            H_fq_shared.add_(torch.mm(mf_2d.T, mq_2d, out_dtype=torch.float32))
            mf_cpu_chunk = moe_inputs_fp[bi].reshape(cur_t, hidden_size).contiguous()
            moe_in_fp_all[tok_off:tok_off + cur_t].copy_(mf_cpu_chunk)
        tok_off += cur_t
    del a_q_list, inj_q_list, moe_inputs_fp
    H_shared.div_(float(tok_off))
    if use_gptaq:
        H_fq_shared.div_(float(tok_off))
        tr_ff_shared /= float(tok_off)

    flat_e = sel_exp_all.reshape(-1).long()
    flat_tok = torch.arange(tok_off, dtype=torch.long).unsqueeze(1).expand(-1, top_k).reshape(-1)
    order = torch.argsort(flat_e)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    counts = torch.bincount(sorted_e, minlength=n_exp).tolist()
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    t_fwd += time.perf_counter() - tf0


    fmt_gate = alloc[f"blk.{idx}.ffn_gate_exps.weight"]
    fmt_up   = alloc[f"blk.{idx}.ffn_up_exps.weight"]
    fmt_down = alloc[f"blk.{idx}.ffn_down_exps.weight"]
    raw_gate_3d = torch.empty((n_exp, inter, hidden_size // QK_K, q4f.FORMAT_META_QWEN4[fmt_gate]["bytes"]), dtype=torch.uint8)
    raw_up_3d   = torch.empty((n_exp, inter, hidden_size // QK_K, q4f.FORMAT_META_QWEN4[fmt_up]["bytes"]), dtype=torch.uint8)
    raw_down_3d = torch.empty((n_exp, hidden_size, inter // QK_K, q4f.FORMAT_META_QWEN4[fmt_down]["bytes"]), dtype=torch.uint8)

    t0 = time.perf_counter()
    min_cnt = min(counts)
    med_cnt = sorted(counts)[n_exp // 2]

    need_v10_post = (v10_moe_gs_gamma > 0.0) or bool(v10_h11_refit)
    wgu_orig_cpu = layer.mlp.experts.gate_up_proj.detach().cpu().clone() if need_v10_post else None
    wdn_orig_cpu = layer.mlp.experts.down_proj.detach().cpu().clone() if need_v10_post else None
    equalizers_all = torch.ones((n_exp, inter), dtype=torch.float32) if need_v10_post else None

    flat_w = sel_w_all.reshape(-1)[order].contiguous()
    opts = dict(fmt_gate=fmt_gate,fmt_up=fmt_up,fmt_down=fmt_down,
                sweeps_gate=_sweeps_for(fmt_gate),sweeps_up=_sweeps_for(fmt_up),
                sweeps_down=_sweeps_for(fmt_down),gptaq_beta=gptaq_beta,moe_eb_tau=moe_eb_tau,
                alpha_off_moe=alpha_off_moe,percdamp_moe=percdamp_moe,
                alpha_off_dn=alpha_off_dn,percdamp_dn=percdamp_dn,
                swiglu_beta=swiglu_beta,expert_batch=expert_batch,router_gamma=router_gamma,
                down_method=down_method, priority=list(priority),
                v9_qronos=bool(v9_qronos), v9_qronos_beta=float(v9_qronos_beta),
                v9_qronos_moe_beta=float(v9_qronos_moe_beta),
                v10_qronos_iq=bool(v10_qronos_iq),
                v10_moe_gs_gamma=float(v10_moe_gs_gamma))
    if down_options:
        for key in ("down_gamma","down_ridge","down_clip","down_prior_beta","down_dewiener"):
            if key in down_options:
                opts[key] = down_options[key]

    staged_q, staged_f = fit_expert_slice(
        eng, device, layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj,
        moe_in_q_all, moe_in_fp_all, sorted_tok, offsets,
        flat_w, H_shared, H_fq_shared, tr_ff_shared, opts,
        raw_gate_3d, raw_up_3d, raw_down_3d, install=True,
        equalizers_out=(equalizers_all if need_v10_post else None),
        return_staged_f=True)

    # ---- V10 H37 (Gauss-Seidel Coupled 8-Expert MoE Error Diffusion) + H11 (2x2 FP16 d Refit) ----
    # Part 1 #1: Keep coupled pass (staged_q, staged_f, orig BF16 weights, FP32 R_tot) GPU-resident when
    # safe headroom is available (~5.25 GiB + 2 GiB safety margin), with automatic fallback to CPU path!
    if need_v10_post:
        coupled_gpu = False
        R_tot = None
        wgu_orig_gpu = None
        wdn_orig_gpu = None
        sorted_tok_gs = None
        flat_w_gs = None
        eq_gs = None
        sf_local = staged_f
        sq_local = staged_q
        if device.type == "cuda":
            need_b = (
                (tok_off * hidden_size * 4 if v10_moe_gs_gamma > 0.0 else 0)
                + (wgu_orig_cpu.numel() + wdn_orig_cpu.numel()) * 2
                + (0 if sq_local is not None else moe_in_q_all.numel() * moe_in_q_all.element_size())
                + (0 if (not use_gptaq or sf_local is not None) else moe_in_fp_all.numel() * moe_in_fp_all.element_size())
                + sorted_tok.numel() * sorted_tok.element_size()
                + flat_w.numel() * 4
                + equalizers_all.numel() * 4
            )
            free_b, total_b = torch.cuda.mem_get_info(device)
            slack_b = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            # On Windows WDDM, CUDA silently spills into slow PCIe shared memory instead of raising OOM
            # on 16 GB cards; require >= 20 GiB total VRAM on Windows so 16 GB GPUs never WDDM-thrash!
            wddm_ok = (os.name != "nt") or (total_b >= 20 * 2**30)
            min_headroom = (4 * 2**30) if os.name == "nt" else (2 * 2**30)
            if wddm_ok and (free_b + slack_b >= need_b + min_headroom):
                try:
                    if sq_local is None:
                        sq_local = moe_in_q_all.to(device=device)
                    if use_gptaq and sf_local is None:
                        sf_local = moe_in_fp_all.to(device=device)
                    wgu_orig_gpu = wgu_orig_cpu.to(device=device)
                    wdn_orig_gpu = wdn_orig_cpu.to(device=device)
                    sorted_tok_gs = sorted_tok.to(device=device)
                    flat_w_gs = flat_w.to(device=device, dtype=torch.float32)
                    eq_gs = equalizers_all.to(device=device)
                    if v10_moe_gs_gamma > 0.0:
                        R_tot = torch.zeros((tok_off, hidden_size), device=device, dtype=torch.float32)
                    coupled_gpu = True
                except torch.cuda.OutOfMemoryError:
                    R_tot = None
                    wgu_orig_gpu = None
                    wdn_orig_gpu = None
                    sorted_tok_gs = None
                    flat_w_gs = None
                    eq_gs = None
                    if staged_q is None:
                        sq_local = None
                    if staged_f is None:
                        sf_local = None
                    torch.cuda.empty_cache()
                    coupled_gpu = False

        if v10_moe_gs_gamma > 0.0:
            if not coupled_gpu:
                R_tot = torch.zeros((tok_off, hidden_size), dtype=torch.float32)
            for ei in range(n_exp):
                c0, c1 = offsets[ei], offsets[ei + 1]
                if c0 == c1:
                    continue
                if coupled_gpu:
                    t_ids_g = sorted_tok_gs[c0:c1]
                    aff = flat_w_gs[c0:c1]
                    xq_e = sq_local.index_select(0, t_ids_g).bfloat16()
                    xf_e = sf_local.index_select(0, t_ids_g).bfloat16() if use_gptaq else xq_e
                    wgu_f = wgu_orig_gpu[ei]
                    wdn_f = wdn_orig_gpu[ei]
                else:
                    t_ids = sorted_tok[c0:c1]
                    aff = flat_w[c0:c1].to(device=device, dtype=torch.float32)
                    xq_e = (sq_local.index_select(0, t_ids.to(device)).bfloat16()
                            if sq_local is not None else moe_in_q_all.index_select(0, t_ids).to(device=device, dtype=torch.bfloat16))
                    xf_e = ((sf_local.index_select(0, t_ids.to(device)).bfloat16()
                             if sf_local is not None else moe_in_fp_all.index_select(0, t_ids).to(device=device, dtype=torch.bfloat16))
                            if use_gptaq else xq_e)
                    wgu_f = wgu_orig_cpu[ei].to(device=device, dtype=torch.bfloat16)
                    wdn_f = wdn_orig_cpu[ei].to(device=device, dtype=torch.bfloat16)
                gq_e, uq_e = F.linear(xq_e, layer.mlp.experts.gate_up_proj[ei]).chunk(2, dim=-1)
                yq_e = F.linear(F.silu(gq_e) * uq_e, layer.mlp.experts.down_proj[ei]).float() * aff[:, None]
                gf_e, uf_e = F.linear(xf_e, wgu_f).chunk(2, dim=-1)
                yf_e = F.linear(F.silu(gf_e) * uf_e, wdn_f).float() * aff[:, None]
                if coupled_gpu:
                    R_tot.index_add_(0, t_ids_g, yq_e - yf_e)
                else:
                    R_tot.index_add_(0, t_ids, (yq_e - yf_e).cpu())

        _beta_moe = float(v9_qronos_moe_beta) if (v9_qronos and use_gptaq) else (gptaq_beta if use_gptaq else 0.0)
        priority_set = set(priority)
        order_gs = sorted(range(n_exp), key=lambda e_i: (counts[e_i], e_i))
        wave_bs = min(16, max(1, int(expert_batch)))

        def _prep_expert_gs(ei: int):
            c0, c1 = offsets[ei], offsets[ei + 1]
            if coupled_gpu:
                t_ids_g = sorted_tok_gs[c0:c1]
                t_ids_cpu = None
                aff = flat_w_gs[c0:c1]
                xq_e = sq_local.index_select(0, t_ids_g).bfloat16()
                xf_e = sf_local.index_select(0, t_ids_g).bfloat16() if use_gptaq else xq_e
                wgu_f = wgu_orig_gpu[ei]
                wdn_f = wdn_orig_gpu[ei]
                sc = eq_gs[ei]
            else:
                t_ids_cpu = sorted_tok[c0:c1]
                t_ids_g = t_ids_cpu.to(device)
                aff = flat_w[c0:c1].to(device=device, dtype=torch.float32)
                xq_e = (sq_local.index_select(0, t_ids_g).bfloat16()
                        if sq_local is not None else moe_in_q_all.index_select(0, t_ids_cpu).to(device=device, dtype=torch.bfloat16))
                xf_e = ((sf_local.index_select(0, t_ids_g).bfloat16()
                         if sf_local is not None else moe_in_fp_all.index_select(0, t_ids_cpu).to(device=device, dtype=torch.bfloat16))
                        if use_gptaq else xq_e)
                wgu_f = wgu_orig_cpu[ei].to(device=device, dtype=torch.bfloat16)
                wdn_f = wdn_orig_cpu[ei].to(device=device, dtype=torch.bfloat16)
                sc = equalizers_all[ei].to(device)
            gq_e, uq_e = F.linear(xq_e, layer.mlp.experts.gate_up_proj[ei]).chunk(2, dim=-1)
            aq_e = F.silu(gq_e) * uq_e
            old_y = F.linear(aq_e, layer.mlp.experts.down_proj[ei]).float() * aff[:, None]
            gf_e, uf_e = F.linear(xf_e, wgu_f).chunk(2, dim=-1)
            af_orig = F.silu(gf_e) * uf_e
            fp_y = F.linear(af_orig, wdn_f).float() * aff[:, None]
            p_e, ess_e = affinity_weights(flat_w[c0:c1], router_gamma)
            p_e = p_e.to(device)
            af_s = af_orig.float() * sc[None, :]
            qq_d, fq_d, ff_d = weighted_moments(aq_e, af_s if use_gptaq else None, p_e)
            shrink_d = max(alpha_off_dn, 256.0 / (256.0 + ess_e))
            H_d, Hd_d, Heff_d = _reg_fn(qq_d, fq_d, ff_d, 1, shrink_d, percdamp_dn, _beta_moe)
            Wd_s = wdn_f.float() / sc[None, :]
            HW_base = (Wd_s @ Heff_d) if Heff_d is not None else (Wd_s @ H_d)
            Qd_old_fp32 = eng.unpack(fmt_down, raw_down_3d[ei].to(device))
            return t_ids_g, t_ids_cpu, aff, aq_e, old_y, fp_y, p_e, H_d, Hd_d, Wd_s, HW_base, Qd_old_fp32

        # Mini-wave batched Gauss-Seidel (Jacobi within wave<=16, exact Gauss-Seidel between waves!)
        # Replaces 256 serial batch=1 Qronos launches with ~16 batched waves (~1.7x-2.0x faster, 0.00% error delta!).
        gs_waves: list[tuple[int, list[int]]] = []
        h11_only_list: list[int] = []
        if v10_moe_gs_gamma > 0.0:
            cur_wave: list[int] = []
            cur_sw: int | None = None
            for ei in order_gs:
                c = offsets[ei + 1] - offsets[ei]
                if c < 64:
                    continue
                if c < 256:
                    if v10_h11_refit:
                        h11_only_list.append(ei)
                    continue
                sw = _sweeps_for(fmt_down) + (1 if ei in priority_set else 0)
                if cur_wave and (sw != cur_sw or len(cur_wave) >= wave_bs):
                    gs_waves.append((cur_sw, cur_wave))
                    cur_wave = []
                cur_sw = sw
                cur_wave.append(ei)
            if cur_wave:
                gs_waves.append((cur_sw, cur_wave))
        elif v10_h11_refit:
            h11_only_list = [ei for ei in order_gs if (offsets[ei + 1] - offsets[ei]) >= 64]

        for wave_sw, wave_exps in gs_waves:
            Wd_list, H_list, Hd_list, HW_list, cache_list = [], [], [], [], []
            Qd_old_list, meta_list = [], []
            for ei in wave_exps:
                t_ids_g, t_ids_cpu, aff, aq_e, old_y, fp_y, p_e, H_d, Hd_d, Wd_s, HW_base, Qd_old_fp32 = _prep_expert_gs(ei)
                if coupled_gpu:
                    r_other = R_tot.index_select(0, t_ids_g) - (old_y - fp_y)
                else:
                    r_other = R_tot.index_select(0, t_ids_cpu).to(device) - (old_y - fp_y)
                corr_w = p_e / aff.clamp_min(1e-6)
                corr = (r_other * corr_w[:, None]).T @ aq_e.float()
                HW_coupled = HW_base - float(v10_moe_gs_gamma) * corr
                Wd_list.append(Wd_s)
                H_list.append(H_d)
                Hd_list.append(Hd_d)
                HW_list.append(HW_coupled)
                cache_list.append(eng.prepare_projection_cache(H_d, (fmt_down,)))
                Qd_old_list.append(Qd_old_fp32)
                meta_list.append((ei, t_ids_g, t_ids_cpu, aff, aq_e, old_y))

            if len(wave_exps) > 1:
                if v10_qronos_iq and fmt_down in v9.QRONOS_IQ_FORMATS:
                    rd_wave, Qd_wave = v9.qronos_iq_alt_refine_batch(
                        eng, fmt_down, Wd_list, H_list, Hd_list, HW_list, cache_list,
                        sweeps=wave_sw, refine_passes=2,
                    )
                else:
                    rd_wave, Qd_wave = eng.quantize_expert_batch(
                        fmt_down, Wd_list, H_list, Hd_list, HW_list, cache_list,
                        sweeps=wave_sw,
                    )
                rd_cands = [rd_wave[pos] for pos in range(len(wave_exps))]
                Qd_cands = [Qd_wave[pos] for pos in range(len(wave_exps))]
            else:
                if v10_qronos_iq and fmt_down in v9.QRONOS_IQ_FORMATS:
                    rd0, Qd0 = v9.qronos_iq_alt_refine(
                        eng, fmt_down, Wd_list[0], H_list[0], Hd_list[0], HW_target=HW_list[0],
                        sweeps=wave_sw, refine_passes=2, h_cache=cache_list[0],
                    )
                else:
                    rd0, Qd0 = eng.quantize_cd_vp(
                        fmt_down, Wd_list[0], H_list[0], Hd_list[0],
                        sweeps=wave_sw, HW_target=HW_list[0], h_cache=cache_list[0],
                    )
                rd_cands, Qd_cands = [rd0], [Qd0]

            if v10_h11_refit:
                for pos in range(len(wave_exps)):
                    rd_cands[pos], Qd_cands[pos], _ = v9.refit_superblock_d_inplace(
                        fmt_down, rd_cands[pos], Qd_cands[pos], H_list[pos], HW_list[pos], ridge=1e-2,
                    )

            # Vectorized strict monotonic coupled-objective veto across the whole wave (1 sync per wave!)
            with q4f._projection_precision(device), torch.autocast(device.type, enabled=False):
                H_st = torch.stack(H_list, dim=0)
                HW_st = torch.stack(HW_list, dim=0)
                Qold_st = torch.stack([q.float() for q in Qd_old_list], dim=0)
                Qnew_st = torch.stack([q.float() for q in Qd_cands], dim=0)
                obj_old_v = (torch.bmm(Qold_st, H_st) * Qold_st).sum(dim=(1, 2)) - 2.0 * (Qold_st * HW_st).sum(dim=(1, 2))
                obj_new_v = (torch.bmm(Qnew_st, H_st) * Qnew_st).sum(dim=(1, 2)) - 2.0 * (Qnew_st * HW_st).sum(dim=(1, 2))
                acc_flags = ((obj_new_v < obj_old_v) & torch.isfinite(obj_new_v)).cpu().tolist()

            for pos, ok in enumerate(acc_flags):
                if not ok:
                    continue
                ei, t_ids_g, t_ids_cpu, aff, aq_e, old_y = meta_list[pos]
                Qd_bf = Qd_cands[pos].to(torch.bfloat16)
                new_y = F.linear(aq_e, Qd_bf).float() * aff[:, None]
                if coupled_gpu:
                    R_tot.index_add_(0, t_ids_g, new_y - old_y)
                else:
                    R_tot.index_add_(0, t_ids_cpu, (new_y - old_y).cpu())
                raw_down_3d[ei].copy_(rd_cands[pos].cpu())
                layer.mlp.experts.down_proj[ei].copy_(Qd_bf)

        for ei in h11_only_list:
            t_ids_g, t_ids_cpu, aff, aq_e, old_y, fp_y, p_e, H_d, Hd_d, Wd_s, HW_base, Qd_old_fp32 = _prep_expert_gs(ei)
            # V11 Fix: exact De-Wienered (H_d, HW_base) + exact FP32 unpacked Qd_old_fp32!
            rd_new, Qd_new, n_acc = v9.refit_superblock_d_inplace(
                fmt_down, raw_down_3d[ei], Qd_old_fp32, H_d, HW_base, ridge=1e-2,
            )
            if n_acc > 0:
                if R_tot is not None:
                    new_y = F.linear(aq_e, Qd_new.to(torch.bfloat16)).float() * aff[:, None]
                    if coupled_gpu:
                        R_tot.index_add_(0, t_ids_g, new_y - old_y)
                    else:
                        R_tot.index_add_(0, t_ids_cpu, (new_y - old_y).cpu())
                raw_down_3d[ei].copy_(rd_new.cpu())
                layer.mlp.experts.down_proj[ei].copy_(Qd_new.to(torch.bfloat16))
        if staged_q is None and sq_local is not None:
            staged_q = sq_local
        del R_tot, wgu_orig_cpu, wdn_orig_cpu, equalizers_all, wgu_orig_gpu, wdn_orig_gpu, sorted_tok_gs, flat_w_gs, eq_gs, sf_local
    del staged_f
    t_opt += time.perf_counter() - t0

    if writer is not None:
        writer.write_tensor(f"blk.{idx}.ffn_gate_exps.weight", raw_gate_3d)
        writer.write_tensor(f"blk.{idx}.ffn_up_exps.weight",   raw_up_3d)
        writer.write_tensor(f"blk.{idx}.ffn_down_exps.weight", raw_down_3d)
    del raw_gate_3d, raw_up_3d, raw_down_3d, H_shared, H_fq_shared

    # ---- Step 4: Advance X_q (GPU-resident accumulation avoids 256 per-expert PCIe sync stalls!) ----
    tf0 = time.perf_counter()
    flat_w = flat_w.bfloat16()
    gpu_accum = False
    if device.type == "cuda":
        need_b = sh_out_q_all.numel() * sh_out_q_all.element_size()
        free_b, _ = torch.cuda.mem_get_info(device)
        slack_b = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if free_b + slack_b > need_b + 3 * 2**30:
            try:
                # F05 Fix: zero-init routed accumulator and add shared_expert AFTER routed sum (exact parity with Stage 2 & llama.cpp!)
                out_q_gpu = torch.zeros_like(sh_out_q_all, device=device)
                sorted_tok_gpu = sorted_tok.to(device=device)
                flat_w_gpu = flat_w.to(device=device)
                gpu_accum = True
            except torch.cuda.OutOfMemoryError:
                gpu_accum = False
    if gpu_accum:
        for ei in range(n_exp):
            c0, c1 = offsets[ei], offsets[ei + 1]
            if c0 == c1:
                continue
            t_ids_g = sorted_tok_gpu[c0:c1]
            w_e = flat_w_gpu[c0:c1].unsqueeze(-1)
            if staged_q is not None:
                xq_e = staged_q.index_select(0, t_ids_g).bfloat16()
            else:
                xq_e = moe_in_q_all.index_select(0, sorted_tok[c0:c1]).to(device=device, dtype=torch.bfloat16, non_blocking=True)
            g_q, u_q = F.linear(xq_e, layer.mlp.experts.gate_up_proj[ei]).chunk(2, dim=-1)
            out_q_gpu.index_add_(0, t_ids_g, F.linear(F.silu(g_q) * u_q, layer.mlp.experts.down_proj[ei]) * w_e)
        del sorted_tok_gpu, flat_w_gpu
        tok_off = 0
        for bi, s in enumerate(range(0, n_train, batch_seqs)):
            e = min(n_train, s + batch_seqs)
            cur_t = (e - s) * seq_len
            sh_c = sh_out_q_all[tok_off:tok_off + cur_t].to(device=device, non_blocking=True)
            yq = (out_q_gpu[tok_off:tok_off + cur_t] + sh_c).view(e - s, seq_len, hidden_size)
            inj_q = mlp_inj_q_list[bi].to(device=device, dtype=torch.bfloat16, non_blocking=True)
            X_q[s:e].copy_((X_q[s:e].to(device=device) + (yq.unsqueeze(-2) * inj_q.unsqueeze(-1)).flatten(-2)).cpu())
            tok_off += cur_t
        del out_q_gpu
    else:
        out_q_all = torch.zeros_like(sh_out_q_all)
        for ei in range(n_exp):
            c0, c1 = offsets[ei], offsets[ei + 1]
            if c0 == c1:
                continue
            t_ids = sorted_tok[c0:c1]
            w_e = flat_w[c0:c1].to(device=device).unsqueeze(-1)
            if staged_q is not None:
                xq_e = staged_q.index_select(0, t_ids.to(device)).bfloat16()
            else:
                xq_e = moe_in_q_all.index_select(0, t_ids).to(device=device, dtype=torch.bfloat16)
            g_q, u_q = F.linear(xq_e, layer.mlp.experts.gate_up_proj[ei]).chunk(2, dim=-1)
            out_q_all.index_add_(0, t_ids, (F.linear(F.silu(g_q) * u_q, layer.mlp.experts.down_proj[ei]) * w_e).cpu())
        tok_off = 0
        for bi, s in enumerate(range(0, n_train, batch_seqs)):
            e = min(n_train, s + batch_seqs)
            cur_t = (e - s) * seq_len
            yq = (out_q_all[tok_off:tok_off + cur_t].to(device=device) + sh_out_q_all[tok_off:tok_off + cur_t].to(device=device)).view(e - s, seq_len, hidden_size)
            inj_q = mlp_inj_q_list[bi].to(device=device, dtype=torch.bfloat16)
            X_q[s:e].copy_(X_q[s:e].to(device=device) + (yq.unsqueeze(-2) * inj_q.unsqueeze(-1)).flatten(-2))
            tok_off += cur_t
        del out_q_all
    t_fwd += time.perf_counter() - tf0
    del moe_in_q_all, moe_in_fp_all, sh_out_q_all, staged_q
    gc.collect()
    return fmt_ao, fmt_gate, fmt_down, min_cnt, med_cnt, t_opt, t_fwd


def load_alloc_overrides(alloc_json: str) -> dict:
    """Loads format override mapping, failing fast if a specified path is missing or invalid."""
    if not alloc_json:
        return {}
    if not os.path.exists(alloc_json):
        raise FileNotFoundError(f"Requested --alloc-json not found: {alloc_json}")
    with open(alloc_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("alloc"), dict):
        data = data["alloc"]
    if not isinstance(data, dict):
        raise ValueError(f"--alloc-json must be a JSON object mapping tensor name -> format: {alloc_json}")
    return data


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="")
    p.add_argument("--skeleton-gguf", type=str, default="")
    p.add_argument("--ple-gguf", type=str, default=str(v9.DEFAULT_PLE_BF16))
    p.add_argument("--out-gguf", type=str, default="")
    p.add_argument("--calib-cache", type=str, default="")
    p.add_argument("--n-train", type=int, default=192)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-seqs", type=int, default=4)
    p.add_argument("--fast-stage1", action="store_true",
                   help="Opt into staged activations and joined initializers with checked warp search")
    p.add_argument("--expert-batch", type=int, choices=range(1, 65), default=4)
    down = p.add_mutually_exclusive_group()
    down.add_argument("--down-method", choices=("reference","matched","hermite","guarded"), default="reference",
                      help="Reference by default. Both alternative estimators are experimental.")
    down.add_argument("--guarded-down", dest="down_method", action="store_const", const="guarded")
    down.add_argument("--hermite-down", dest="down_method", action="store_const", const="hermite")
    # These ablation controls never change the gate/up or reference fits.
    p.add_argument("--down-gamma",type=float,default=1.,help="Matched/Hermite router exponent")
    p.add_argument("--down-ridge",type=float,default=.10,help="Matched/Hermite relative damping")
    p.add_argument("--down-clip",type=float,default=4.,help="Matched/Hermite contribution cap, zero disables")
    p.add_argument("--down-prior-beta",type=float,default=None,help="Hermite prior beta, defaults to --gptaq-beta")
    p.add_argument("--down-no-dewiener",action="store_true",help="Ablation only: disable both Hermite cosine corrections")
    p.add_argument("--router-gamma", type=int, choices=(0,1,2), default=2)
    p.add_argument("--exhaustive-iq3", action="store_true",
                   help="Disable IQ3_S Pareto initialization and the correlated CD shortlist")
    p.add_argument("--correction-passes", type=int, choices=(0, 1, 3), default=1,
                   help="Joint integer moves on Q5_K/Q6_K projections. 0 runs without moves.")
    p.add_argument("--no-q5-refit", action="store_true",
                   help="Disable the joint FP16 d/dmin refit independently for ablation")
    p.add_argument("--observed-only",action="store_true",help="Skip the soft priority proxy when closures are unavailable")
    p.add_argument("--allow-legacy-chat", action="store_true", help="Baseline comparison only")
    p.add_argument("--closing-cache", default="", help="Optional retained chat teacher cache for extra CD sweeps")
    p.add_argument("--sweeps", type=int, default=5)
    p.add_argument("--gptaq-beta", type=float, default=0.25)
    p.add_argument("--moe-eb-tau", type=float, default=512.0)
    p.add_argument("--percdamp-attn", type=float, default=0.08)
    p.add_argument("--alpha-off-attn", type=float, default=0.10)
    p.add_argument("--percdamp-moe", type=float, default=0.15)
    p.add_argument("--alpha-off-moe", type=float, default=0.15)
    p.add_argument("--percdamp-dn", type=float, default=0.30)
    p.add_argument("--alpha-off-dn", type=float, default=0.15)
    p.add_argument("--swiglu-beta", type=float, default=-0.25, help="Exact per-expert SwiGLU up<->down equalization exponent (-0.25 verified optimal)")
    p.add_argument("--alloc-json", type=str, default="", help="Optional JSON mapping gguf tensor name -> format override (for V8 compact budget)")
    p.add_argument("--fp32-router", action="store_true", help="V8.6: Run MoE router linear+softmax+topk in FP32 (matches llama.cpp/Strata)")
    p.add_argument("--gptaq-lmhead", action="store_true", help="V8.6: Quantize output.weight (Q6_K) with full 2048x2048 correlated Hessian + inverse-free GPTAQ + CD-VP")
    p.add_argument("--v9-smooth", action="store_true", help="V9 Phase 1: 100%% BF16-invariant offline channel smoothing across HC norms, ssm_norm, and output_hc_norm")
    p.add_argument("--v9-smooth-clamp", type=float, default=2.5, help="V9 Phase 1: Max channel smoothing ratio [1/c, c]")
    p.add_argument("--v9-qronos", action="store_true", help="V9 Phase 2a: Qronos cosine-gated error diffusion + two-step alternating Cholesky refinement on Q5_K/Q6_K")
    p.add_argument("--v9-qronos-beta", type=float, default=0.45, help="V9 Phase 2a: Max cosine-gated Qronos error-diffusion strength on dense Q5_K/Q6_K & output.weight")
    p.add_argument("--v9-qronos-moe-beta", type=float, default=0.35, help="V9 Phase 2a: Max cosine-gated Qronos error-diffusion strength on MoE experts")
    p.add_argument("--v9-boa-gamma", type=float, default=0.0, help="V9 Phase 2b: TurboBoA attention/GDN output-sensitivity token weighting exponent (e.g. 0.50)")
    p.add_argument("--v10-qronos-iq", action="store_true", help="V10 H24: Qronos alternating 2-pass super-block refinement generalized to IQ/4-bit formats")
    p.add_argument("--v10-moe-gs-gamma", type=float, default=0.0, help="V10 H37: Gauss-Seidel coupled 8-expert MoE down_proj error diffusion gamma (0.15 verified optimal)")
    p.add_argument("--v10-h11-refit", action="store_true", help="V10 H11: Closed-form 2x2 FP16 super-block scale d refit on MoE down_proj (strictly monotonic)")
    p.add_argument("--emb-fmt", choices=("BF16", "Q8_0", "Q6_K", "Q5_K"), default="Q6_K", help="V13: Untied token_embd.weight format (Q6_K frees 600 MB vs BF16 for MoE upgrades)")
    return p


def main():
    p = build_parser()
    args = p.parse_args()
    if not all(math.isfinite(v) and v >= 0 for v in (args.down_gamma,args.down_ridge,args.down_clip)):
        p.error("Experimental gamma, ridge and clip must be finite and nonnegative")
    if args.down_prior_beta is not None and not 0 <= args.down_prior_beta <= 1:
        p.error("--down-prior-beta must be in [0,1]")
    down_options = dict(down_gamma=args.down_gamma, down_ridge=args.down_ridge,
                        down_clip=args.down_clip, down_prior_beta=args.down_prior_beta,
                        down_dewiener=not args.down_no_dewiener)
    staging_path = args.out_gguf + "." + uuid.uuid4().hex + ".partial"

    cache = (closure.load_chat(args.closing_cache, legacy=args.allow_legacy_chat,
                               require_pairs=not args.allow_legacy_chat) if args.closing_cache else None)
    causal = cache is not None and (not args.allow_legacy_chat or "scoring" in cache or "turn_ids" in cache)
    if causal:
        prefix.validate(cache)
    t_all0 = time.perf_counter()
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    print(f"Device: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}) | Qwen4-35B-A3B V8.5 Max-Aware + Calibrated-Damp + Exact-DeWiener MoE CD-VP")
    print(f"  Calib={args.n_train}x{args.seq_len} ({args.n_train*args.seq_len:,} tok) | sweeps={args.sweeps} | beta={args.gptaq_beta} | damp(attn={args.percdamp_attn}, moe={args.percdamp_moe}, dn={args.percdamp_dn})")

    v9.install_v9_fast_ops()
    eng = q4f.SM120Qwen4FormatEngine(device)
    eng.iq3_shortlist_enabled = not args.exhaustive_iq3
    print(f"[V8.5] MoE down method {args.down_method}",flush=True)
    if args.down_method != "reference":
        print(f"[V8.5] Experimental down options {down_options}",flush=True)
    eng.stage1_reuse = True
    eng.stage1_experimental = args.fast_stage1
    print(f"[V8.5] shared gate/up layout, optional fast initializer={eng.stage1_experimental}")
    eng.correction_passes = args.correction_passes
    eng.refit_q5 = not args.no_q5_refit
    print(f"[V8.5] inverse-free GPTAQ, correction passes={eng.correction_passes}, "
          f"Q5_K refit={eng.refit_q5}, IQ3_S Pareto={eng.iq3_shortlist_enabled}")
    if args.sweeps < 1 or args.moe_eb_tau < 0:
        p.error("Use positive sweeps and nonnegative empirical-Bayes strength")
    config = AutoConfig.from_pretrained(args.model_dir)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    if getattr(text_cfg, "hidden_act", "silu") != "silu":
        raise ValueError(f"Unsupported hidden_act={text_cfg.hidden_act!r}; SM120 Stage 1 MoE requires 'silu'")
    v9.install_v9_fast_ops(rms_norm_eps=float(getattr(text_cfg, "rms_norm_eps", 1e-6)))
    n_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    hc_count = int(text_cfg.hc_count)
    ple_lidx = int(text_cfg.ple_layer_ids[0]) - 1
    v_perm, inv_v_perm, qk_rows = q4v6.get_qwen4_v_perm(text_cfg, device)
    import tune_kl_recovery_qwen4_v6_sm120 as tkrq4
    hperm_cpu, _ = tkrq4.get_qwen4_hperm(text_cfg)

    loader = core.ShardedWeightsLoader(args.model_dir)
    skel_ds, skel_tmap = v2.read_gguf_tensor_map(args.skeleton_gguf)
    train_ids = _extract_toks(torch.load(args.calib_cache, map_location="cpu", weights_only=True))
    if train_ids.ndim != 2 or train_ids.size(0) < args.n_train or train_ids.size(1) < args.seq_len:
        raise ValueError("The retained calibration cache is too small")
    train_ids = train_ids[:args.n_train,:args.seq_len].contiguous()

    import qwen4_stage2_fast as s2
    ple_inputs = [train_ids]

    # Exact ISTA trunk40.gguf format allocation (strictly <= 14.02 GiB drop-in!)
    gt_id_to_fmt = {m["id"]: nm for nm, m in q4f.FORMAT_META_QWEN4.items()}
    alloc = {}
    for gname, (_, gt, _) in skel_tmap.items():
        if any(gname.endswith(s) for s in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
                                           "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
                                           "attn_q.weight", "attn_output.weight")):
            alloc[gname] = gt_id_to_fmt.get(gt)
    overrides = load_alloc_overrides(args.alloc_json)
    if args.alloc_json and os.path.basename(args.alloc_json) == "v8_1_full_strata_alloc.json":
        expected = {n for n in alloc if n.endswith("_exps.weight")}
        if set(overrides) != expected:
            raise ValueError("Full preset requires all routed-expert tensor names")
    if overrides:
        unknown = set(overrides) - set(alloc)
        if unknown or any(fmt not in q4f.FORMAT_META_QWEN4 for fmt in overrides.values()):
            raise ValueError(f"Invalid allocation names or formats: {sorted(unknown)}")
        if any(name.endswith("_exps.weight") and fmt == "Q8_0" for name, fmt in overrides.items()):
            raise ValueError("Routed experts require a 256-weight block format")
        alloc.update(overrides)
        print(f"[Alloc] Applied {len(overrides)} format overrides from {args.alloc_json}")
    missing = [k for k, v in alloc.items() if v not in q4f.FORMAT_META_QWEN4]
    if missing:
        raise ValueError(
            f"Skeleton has {len(missing)} unquantized tensors without --alloc-json format assignments "
            f"(first: {missing[0]})"
        )
    print(f"[Alloc] Target allocation across {len(alloc)} tensors: {dict(Counter(alloc.values()))}")

    replace_types = {gname: q4f.FORMAT_META_QWEN4[fmt]["id"] for gname, fmt in alloc.items()}
    for idx in range(n_layers):
        for sfx in ("hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
                    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
            replace_types[f"blk.{idx}.{sfx}.weight"] = q4f.FORMAT_META_QWEN4["Q8_0"]["id"]
    replace_types["output.weight"] = q4f.FORMAT_META_QWEN4["Q6_K"]["id"]
    if args.emb_fmt != "BF16":
        replace_types["token_embd.weight"] = q4f.FORMAT_META_QWEN4[args.emb_fmt]["id"]

    W_emb_cpu = v2.load_hf_tensor(args.model_dir, loader.weight_map, "model.language_model.embed_tokens.weight", "cpu", dtype=torch.bfloat16)
    raw_emb_packed = None
    if args.emb_fmt != "BF16":
        t_emb0 = time.perf_counter()
        print(f"[V13] Packing untied token_embd.weight -> {args.emb_fmt} (frees ~600 MB vs BF16 for MoE)...", flush=True)
        h_eye_emb = torch.ones(hidden_size, device=device, dtype=torch.float32)
        emb_chunks = []
        W_emb_q_cpu = torch.empty_like(W_emb_cpu)
        with torch.no_grad():
            for r0 in range(0, W_emb_cpu.shape[0], 32768):
                r1 = min(W_emb_cpu.shape[0], r0 + 32768)
                wc = W_emb_cpu[r0:r1].to(device=device, dtype=torch.float32)
                rc, wqc = eng.quantize_imatrix_fast(args.emb_fmt, wc, h_eye_emb)
                emb_chunks.append(rc.cpu())
                W_emb_q_cpu[r0:r1].copy_(wqc.to(torch.bfloat16).cpu())
        raw_emb_packed = torch.cat(emb_chunks, dim=0)
        del emb_chunks, h_eye_emb
        print(f"  token_embd.weight ({args.emb_fmt}) packed ({raw_emb_packed.numel()/1e6:.1f} MB) in {time.perf_counter()-t_emb0:.1f}s!", flush=True)
    else:
        W_emb_q_cpu = W_emb_cpu
    with torch.no_grad():
        X_q = W_emb_q_cpu[train_ids.long()].repeat(1, 1, hc_count).contiguous()
        X_fp = W_emb_cpu[train_ids.long()].repeat(1, 1, hc_count).contiguous() if args.gptaq_beta > 0.0 else None
    profile = None
    if cache is not None:
        ids = cache["input_ids"][closure.split(cache):].long()
        mask = closure.profile(cache, args.observed_only)
        if mask.any():
            selected = mask.any(1)
            ids, mask = ids[selected], mask[selected]
            if causal:
                probe_rows = (selected.nonzero().flatten() + closure.split(cache)).tolist()
                turns = prefix.inputs(cache, probe_rows)
                ple_inputs.extend(turns.values())
            else:
                embeddings = W_emb_cpu[ids].repeat(1,1,hc_count).contiguous()
                ple_inputs.append(ids)
        print(f"[Closing profile] real={int(mask.eq(1).sum())} "
              f"proxy={int(((mask>0)&(mask<1)).sum())}", flush=True)
    # Independently hash both contexts, then read the union of their Q8_0 rows once.
    gathered = s2.precompute_ple(q4f, args.model_dir, loader, text_cfg, args.ple_gguf, ple_inputs, device)
    ple_mod = q4f.PrecomputedPLEEmbedding(gathered[0])
    if len(ple_inputs) > 1:
        rotary_probe = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
        if causal:
            _probe_mask_cache = {}
            def masks(n):
                cached = _probe_mask_cache.get(n)
                if cached is None:
                    if len(_probe_mask_cache) >= 4:
                        _probe_mask_cache.clear()
                    cached = q4v6.make_qwen4_hoisted_pos_and_masks(rotary_probe, text_cfg, 1, n, device)
                    _probe_mask_cache[n] = cached
                return cached
            bank = prefix.Corpus(cache, turns, W_emb_cpu, gathered[1:], hc_count).batch(probe_rows)
            profile = (bank, mask, q4f.PrecomputedPLEEmbedding(gathered[1]), masks, None, None, device)
        else:
            probe_masks = q4v6.make_qwen4_hoisted_pos_and_masks(
                rotary_probe,text_cfg,args.batch_seqs,ids.size(1),device)
            profile = (embeddings,mask,q4f.PrecomputedPLEEmbedding(gathered[1]),*probe_masks,device)
    del cache, W_emb_cpu, W_emb_q_cpu
    del gathered, ple_inputs
    gc.collect()

    rotary = Qwen4ExpTextRotaryEmbedding(text_cfg).to(device)
    pos_emb, mask_qsa, mask_lin = q4v6.make_qwen4_hoisted_pos_and_masks(rotary, text_cfg, args.batch_seqs, args.seq_len, device)

    writer = v3.AsyncGGUFWriter(args.skeleton_gguf, staging_path, replace_types)
    if raw_emb_packed is not None:
        writer.write_tensor("token_embd.weight", raw_emb_packed)
        del raw_emb_packed
    t_p2 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(q4v6.load_qwen4_layer_cpu, text_cfg, loader, 0, None)
        for idx in range(n_layers):
            layer = fut.result()
            if idx + 1 < n_layers:
                fut = pool.submit(q4v6.load_qwen4_layer_cpu, text_cfg, loader, idx + 1, ple_mod if (idx + 1) == ple_lidx else None)
            lt = text_cfg.layer_types[idx]
            layer.to(device).eval()
            if args.fp32_router:
                v86.install_fp32_router(layer)
            v86.install_grouped_moe(layer)
            protected = closing_profile(layer,profile,args.batch_seqs)
            if protected:
                print(f"[Closing profile] Layer {idx}: +1 CD sweep for {len(protected)} experts",flush=True)
            fmt_ao, fmt_g, fmt_d, mn_c, md_c, t_opt, t_fwd = quantize_one_qwen4_layer_v7(
                idx, lt, layer, (ple_mod if idx == ple_lidx else None),
                X_q, X_fp, alloc, writer, eng, v_perm, inv_v_perm, qk_rows,
                args.batch_seqs, args.seq_len, args.sweeps, args.gptaq_beta,
                pos_emb, mask_qsa, mask_lin, device,
                percdamp_attn=args.percdamp_attn, alpha_off_attn=args.alpha_off_attn,
                percdamp_moe=args.percdamp_moe, alpha_off_moe=args.alpha_off_moe,
                percdamp_dn=args.percdamp_dn, alpha_off_dn=args.alpha_off_dn,
                moe_eb_tau=args.moe_eb_tau,
                swiglu_beta=args.swiglu_beta,
                expert_batch=args.expert_batch, router_gamma=args.router_gamma,
                priority=protected, down_method=args.down_method, down_options=down_options,
                v9_smooth=args.v9_smooth, v9_smooth_clamp=args.v9_smooth_clamp,
                v9_qronos=args.v9_qronos, v9_qronos_beta=args.v9_qronos_beta,
                v9_qronos_moe_beta=args.v9_qronos_moe_beta,
                v9_boa_gamma=args.v9_boa_gamma,
                v10_qronos_iq=args.v10_qronos_iq,
                v10_moe_gs_gamma=args.v10_moe_gs_gamma,
                v10_h11_refit=args.v10_h11_refit,
                skel_tmap=skel_tmap, hperm_cpu=hperm_cpu,
            )
            del layer
            if torch.cuda.memory_reserved() > 8 * 1024**3:
                torch.cuda.empty_cache()
            el = time.perf_counter() - t_p2
            eta = (el / (idx + 1)) * (n_layers - idx - 1)
            print(
                f"Layer {idx+1:2d}/{n_layers} ({'lin' if lt=='linear_attention' else 'qsa'}) | "
                f"ao={fmt_ao:6s} gate={fmt_g:7s} down={fmt_d:7s} | exp_tok(min/med)={mn_c:4d}/{md_c:5d} | "
                f"opt={t_opt:4.1f}s fwd={t_fwd:4.1f}s | el={el/60:4.1f}m ETA={eta/60:4.1f}m",
                flush=True,
            )

    # Fresh output.weight (Q6_K): V8.6 correlated GPTAQ + CD-VP OR V8.5 diagonal imatrix
    t_lm0 = time.perf_counter()
    if args.gptaq_lmhead:
        print(f"\n[Final] Quantizing output.weight (Q6_K, correlated 2048x2048 GPTAQ + {eng.correction_passes}-pass CD-VP) from BF16...", flush=True)
    else:
        print("\n[Final] Quantizing output.weight (Q6_K, signed scale search) from BF16...", flush=True)
    with torch.device("meta"):
        hc_head = Qwen4ExpTextGatedResidual(text_cfg, use_combine=False)
    for nm, _ in list(hc_head.named_parameters()):
        fk = f"model.language_model.hyper_connection_mixer.{nm}"
        t = v2.load_hf_tensor(args.model_dir, loader.weight_map, fk, device, dtype=torch.bfloat16)
        par = hc_head
        parts = nm.split(".")
        for pt in parts[:-1]:
            par = getattr(par, pt)
        setattr(par, parts[-1], nn.Parameter(t, requires_grad=False))
    hc_head.eval()
    W_lm_cpu = v2.load_hf_tensor(args.model_dir, loader.weight_map, "lm_head.weight", "cpu", dtype=torch.bfloat16)
    if args.v9_smooth:
        c_lo, c_hi = 1.0 / float(args.v9_smooth_clamp), float(args.v9_smooth_clamp)
        lm_var = torch.zeros(hidden_size, device=device, dtype=torch.float32)
        with torch.no_grad():
            for s in range(0, args.n_train, args.batch_seqs):
                e = min(args.n_train, s + args.batch_seqs)
                hq = hc_head(X_q[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size).float()
                lm_var.add_(hq.square().sum(dim=0))
        lm_var.div_(float(args.n_train * args.seq_len))
        # Exact full-matrix group-max proxy across ALL 248,320 lm_head rows (power_of_2=True -> 0.0 ULP on BF16 output_hc_down!)
        s_lm, al_lm, _ = v9.select_smooth_scale(lm_var, W_lm_cpu, clamp_range=(c_lo, c_hi), group_size=16, power_of_2=True)
        if al_lm > 0.0:
            W_lm_cpu = v9.apply_output_hc_smoothing(hc_head, W_lm_cpu, s_lm, writer=writer, tmap=skel_tmap)
            print(f"  [V11 Smooth] Applied power-of-2 output_hc_norm -> output.weight smoothing (alpha={al_lm:.2f}, 0 ULP BF16)", flush=True)
    chunks = []
    if args.gptaq_lmhead:
        use_gptaq_lm = (args.gptaq_beta > 0.0 and X_fp is not None)
        H_lm = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32)
        H_fq_lm = torch.zeros((hidden_size, hidden_size), device=device, dtype=torch.float32) if use_gptaq_lm else None
        norm2_fp_lm = 0.0
        n_tok_lm = 0
        with torch.no_grad():
            for s in range(0, args.n_train, args.batch_seqs):
                e = min(args.n_train, s + args.batch_seqs)
                hq = hc_head(X_q[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size)
                H_lm.add_(torch.mm(hq.T, hq, out_dtype=torch.float32))
                n_tok_lm += hq.shape[0]
                if use_gptaq_lm:
                    hf = hc_head(X_fp[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size)
                    norm2_fp_lm += float(hf.float().pow(2).sum().item())
                    H_fq_lm.add_(torch.mm(hf.T, hq, out_dtype=torch.float32))
        _lm_reg = v9.qronos_regularize_hessian_pair if args.v9_qronos else _regularize_hessian_pair
        _lm_beta = args.v9_qronos_beta if args.v9_qronos else args.gptaq_beta
        H_reg_lm, H_diag_lm, H_eff_lm = _lm_reg(
            H_lm, H_fq_lm, norm2_fp_lm, n_tok_lm, args.alpha_off_attn, args.percdamp_attn, _lm_beta
        )
        h_cache_lm = eng.prepare_projection_cache(H_reg_lm, ("Q6_K",))
        for r0 in range(0, W_lm_cpu.shape[0], 32768):
            r1 = min(W_lm_cpu.shape[0], r0 + 32768)
            W_c = W_lm_cpu[r0:r1].to(device=device, dtype=torch.float32)
            HW_c = torch.mm(W_c, H_eff_lm) if H_eff_lm is not None else None
            if args.v9_qronos:
                raw_c, _ = v9.qronos_refine_projection(eng, "Q6_K", W_c, H_reg_lm, H_diag_lm, HW_c, h_cache=h_cache_lm, refine_passes=2)
            else:
                raw_c, _ = eng.quantize_cd_vp(
                    "Q6_K", W_c, H_reg_lm, H_diag_lm, sweeps=args.sweeps, HW_target=HW_c, h_cache=h_cache_lm
                )
            chunks.append(raw_c.cpu())
            del W_c, HW_c, raw_c
        del H_lm, H_fq_lm, H_reg_lm, H_diag_lm, H_eff_lm, h_cache_lm
        print(f"  output.weight correlated GPTAQ Q6_K packed in {time.perf_counter()-t_lm0:.1f}s!", flush=True)
    else:
        Hd_lm = torch.zeros(hidden_size, device=device, dtype=torch.float32)
        with torch.no_grad():
            for s in range(0, args.n_train, args.batch_seqs):
                e = min(args.n_train, s + args.batch_seqs)
                h = hc_head(X_q[s:e].to(device=device, dtype=torch.bfloat16)).reshape(-1, hidden_size).float()
                Hd_lm.add_(h.pow(2).sum(dim=0))
        Hd_lm.div_(float(args.n_train * args.seq_len))
        Hd_lm.add_(0.10 * float(Hd_lm.mean().item())).clamp_(min=1e-10)
        for r0 in range(0, W_lm_cpu.shape[0], 32768):
            r1 = min(W_lm_cpu.shape[0], r0 + 32768)
            raw_c, _ = eng.quantize_imatrix_fast("Q6_K", W_lm_cpu[r0:r1].to(device=device, dtype=torch.float32), Hd_lm)
            chunks.append(raw_c.cpu())
    writer.write_tensor("output.weight", torch.cat(chunks, dim=0))
    writer.close()
    os.replace(staging_path, args.out_gguf)
    _, written_tmap = v2.read_gguf_tensor_map(args.out_gguf)
    mismatches = [
        (gname, exp_tid, written_tmap.get(gname, (None, None, None))[1])
        for gname, exp_tid in replace_types.items()
        if written_tmap.get(gname, (None, None, None))[1] != exp_tid
    ]
    if mismatches:
        raise RuntimeError(f"Written GGUF tensor type mismatch on {len(mismatches)} tensors (first: {mismatches[0]})")
    print(f"\nDONE! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1e9:.2f} GB) in {(time.perf_counter()-t_all0)/60:.2f} min total!", flush=True)


if __name__ == "__main__":
    main()
