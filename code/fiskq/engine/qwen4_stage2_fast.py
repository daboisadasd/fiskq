"""V8.4 Stage 2. Preserve expert GEMM shapes, FP32 STE and BF16 routing order."""
import torch
from torch import nn
from torch.nn import functional as F

import tune_kl_recovery_qwen4_v6_sm120 as v6
import tune_kl_recovery_qwen4_v7_sm120 as v7
import v6_subblock_lmhead_tune as sub


def _routes(x, ids, weights, experts):
    # Use exactly the reference sort (including its tie order) for dW reductions.
    order = ids.reshape(-1).argsort()
    tok = torch.div(order, ids.shape[-1], rounding_mode="floor")
    sw = weights.reshape(-1).to(x.dtype)[order]
    # Known expert count. Avoid bincount's CUDA min/max synchronizations.
    hist = torch.zeros(experts, device=ids.device, dtype=torch.int32)
    hist.scatter_add_(0, ids.reshape(-1).long(), torch.ones_like(order, dtype=torch.int32))
    counts = hist.tolist()
    # One rank per routing slot. Each token originally visits experts in
    # ascending expert order, rounding to BF16 after EACH addition.
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.numel(), device=x.device))
    by_token = inverse.view_as(ids).sort(dim=-1).values.T.contiguous()
    return order, tok, sw, counts, by_token


def _ordered_sum(y, by_token):
    out = y.new_zeros((by_token.size(1), y.size(-1)))
    for rank in by_token.unbind():
        out.add_(y.index_select(0, rank))
    return out


def _mm_routes(x, weights, counts, transposed=True):
    # One unpadded matmul per active expert. Elementwise work and routing
    # happen once per microbatch. Do not change K or use TF32 for gradients.
    out = x.new_empty((len(x), weights.size(1 if transposed else 2)))
    mats = (weights.mT if transposed else weights).unbind()
    for n, src, mat, dst in zip(counts, x.split(counts), mats, out.split(counts)):
        if n:
            torch.mm(src, mat, out=dst)
    return out


def _forward(x, ids, weights, wg, wu, wd):
    order, tok, sw, counts, by_token = _routes(x, ids, weights, len(wg))
    xe = x.index_select(0, tok)
    gate = _mm_routes(xe, wg, counts)
    up = _mm_routes(xe, wu, counts)
    silu = F.silu(gate)
    act = silu * up
    y = _mm_routes(act, wd, counts)
    out = _ordered_sum(y * sw[:, None], by_token)
    return out, counts, (order, tok, sw, by_token, xe, gate, up, silu, act, y)


class FixedExperts(nn.Module):
    def __init__(self, wg, wu, wd):
        super().__init__()
        self.weights = wg, wu, wd

    @torch.no_grad()
    def forward(self, x, top_k_index, top_k_weights):
        return _forward(x, top_k_index, top_k_weights, *self.weights)[0]


def _weight_grads(dy, x, counts, w, pos, neg, inv, basis, spec, use_min, use_ls):
    """Reduce a bounded tile of independent expert dW matrices at once."""
    experts, rows, width = w.shape
    blocks = width // 256
    ns, length = spec
    sd = torch.empty((experts, rows, blocks), dtype=torch.float32, device=w.device)
    dm = torch.empty_like(sd) if use_min else None
    ls = sd.new_empty((*sd.shape, ns)) if use_ls else None
    # Cap the common 512x2048 / 2048x512 dW scratch at 64 MiB.
    tile = max(1, min(experts, (16*1024**2)//(rows*width)))
    scratch = sd.new_empty((tile, rows, width))
    left, right = dy.split(counts), x.split(counts)
    for start in range(0, experts, tile):
        end = min(start+tile, experts)
        gw = scratch[:end-start]
        for i, target in enumerate(gw.unbind(), start):
            if not counts[i]:
                target.zero_()
            elif dy.is_cuda:
                torch.mm(left[i].T, right[i], out_dtype=torch.float32, out=target)
            else:
                # CPU oracle for BF16 inputs, since mm(dtype_out) is CUDA-only.
                torch.mm(left[i].float().T, right[i].float(), out=target)
        part = slice(start, end)
        main = pos if use_min else w
        if use_ls:
            p = (gw * main[part]).view(-1, blocks, ns, length).sum(-1, dtype=torch.float32)
            sd[part] = p.sum(-1).view(end-start, rows, blocks)
            ls[part] = sub.subblock_gradient(
                basis, start*rows, p, gw.reshape(-1, width)).view(end-start, rows, blocks, ns)
        else:
            sd[part] = (gw * main[part]).view(end-start, rows, blocks, 256).sum(-1, dtype=torch.float32)
        if use_min:
            dm[part] = (gw * neg[part]).view(end-start, rows, blocks, 256).sum(-1, dtype=torch.float32)
        else:
            sd[part].mul_(inv[part])
    return sd, dm, ls


class _TrainExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, weights, *p):
        out, ctx.counts, saved = _forward(x, ids, weights, *p[:3])
        ctx.save_for_backward(*saved, *p[:9], *p[18:21])
        ctx.bases = p[21:24]
        ctx.specs = p[24:27]
        ctx.flags = [(p[4+2*i] is not None and p[10+3*i] is not None,
                      p[11+3*i] is not None and p[21+i] is not None) for i in range(3)]
        ctx.route_shape = weights.shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (order, tok, sw, by_token, xe, gate, up, silu, act, y,
         wg, wu, wd, gp, gn, upos, un, dp, dn, ig, iu, idn) = ctx.saved_tensors
        go = grad_out.bfloat16().index_select(0, tok)
        route = torch.empty_like(sw)
        route[order] = (go*y).sum(-1)
        gy = (go.float() * sw.float()[:, None]).bfloat16()
        counts = ctx.counts
        def reduce(i, dz, src, w, pos, neg, inv):
            return _weight_grads(dz, src, counts, w, pos, neg, inv, ctx.bases[i],
                                 ctx.specs[i], *ctx.flags[i])
        down = reduce(2, gy, act, wd, dp, dn, idn)
        ga = _mm_routes(gy, wd, counts, False)
        gu = ga * silu
        gg = torch.ops.aten.silu_backward(ga * up, gate)
        gate_grad = reduce(0, gg, xe, wg, gp, gn, ig)
        up_grad = reduce(1, gu, xe, wu, upos, un, iu)
        gx = _mm_routes(gg, wg, counts, False)
        gx.add_(_mm_routes(gu, wu, counts, False))
        return (_ordered_sum(gx, by_token), None, route.view(ctx.route_shape),
                *([None]*9), *gate_grad, *up_grad, *down, *([None]*9))


class TrainExperts(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return _TrainExperts.apply(hidden_states, top_k_index, top_k_weights, *self.args)


def verify_experts(device, full=False):
    """Compare every output and gradient exactly. No global RNG consumption."""
    device = torch.device(device)
    gen = torch.Generator(device=device).manual_seed(8402)
    def random(*shape):
        return torch.randn(*shape, generator=gen, device=device)
    E, D, M, T, K = (19, 2048, 512, 213, 8) if full else (9, 512, 256, 37, 4)
    x = random(T, D).bfloat16().requires_grad_()
    ids = random(T, E-1).topk(K, dim=1).indices  # one completely inactive expert
    prob = random(T, K).softmax(1).bfloat16().requires_grad_()
    weights = [(random(E, r, c)*.02).bfloat16() for r, c in ((M,D), (M,D), (D,M))]
    incoming = random(T, D).bfloat16()
    ref = v6._FixedMoEExperts(*weights)(x.detach(), ids, prob.detach())
    torch.testing.assert_close(FixedExperts(*weights)(x, ids, prob), ref, rtol=0, atol=0)
    for with_ls in (False, True):
        parts, params, inv, bases, specs, diff = [], [], [], [], [], [x, prob]
        for i, w in enumerate(weights):
            shape = (*w.shape[:2], w.size(-1)//256)
            ns = 16 if i == 1 else 8
            two = (i == 1 and not full)
            parts += [w, -w] if two else [None, None]
            sd = torch.ones(shape, device=device, requires_grad=True)
            dm = torch.ones_like(sd, requires_grad=True) if two else None
            ls = torch.zeros((*shape, ns), device=device, requires_grad=True) if with_ls else None
            params.extend((sd, dm, ls))
            diff.extend(v for v in (sd, dm, ls) if v is not None)
            inv.append(None if two else random(*shape))
            basis = random(*shape, ns) if with_ls else None
            if two and with_ls:
                zi = torch.tensor([1, basis.numel()//2, basis.numel()-2], device=device)
                basis = sub.ZeroScaleSlopes(basis, zi, random(3, 256//ns))
            bases.append(basis)
            specs.append((ns, 256//ns) if with_ls else (0,0))
        args = (*weights, *parts, *params, *inv, *bases, *specs)
        def get(typ):
            with torch.enable_grad():
                y = typ(*args)(x, ids, prob)
                return (y.detach(), *torch.autograd.grad(y, diff, incoming))
        if device.type == "cpu":
            # Original implementation requires CUDA for FP32 mm output.
            from unittest.mock import patch
            class FP32Oracle:
                def __getattr__(self, name):
                    return getattr(torch, name)

                def mm(self, a, b, **kw):
                    if kw.get("out_dtype") == torch.float32:
                        return torch.mm(a.float(), b.float())
                    return torch.mm(a, b, **kw)
            with patch.object(v7, "torch", FP32Oracle()):
                expected = get(v7.QuantScaledMoEExpertsV7)
        else:
            expected = get(v7.QuantScaledMoEExpertsV7)
        actual = get(TrainExperts)
        assert len(actual) == len(expected)
        for value, gold in zip(actual, expected):
            torch.testing.assert_close(value, gold, rtol=0, atol=0)


def choose_experts(device, enabled=True):
    if not enabled:
        return False
    try:
        verify_experts(device, full=True)
    except (AssertionError, RuntimeError, TypeError, NotImplementedError) as error:
        print(f"[Stage 2] Using reference MoE after parity check: {str(error)[:320]}", flush=True)
        return False
    print("[Stage 2] MoE exact forward, input, router, scale and STE checks passed", flush=True)
    return True


# Sub-block layouts used by the full allocation. (byte offset, stride, paired)
_NIBBLES = {
    "IQ3_S": (106, 1, True), "IQ2_XS": (66, 1, True), "IQ2_S": (74, 1, True),
    "IQ2_XXS": (9, 8, False), "IQ3_XXS": (69, 4, False),
}


def patch_codes(raw, fmt, indices, values):
    """Only write the nibbles which changed. Works identically on CPU or CUDA-resident raw."""
    if not indices.numel():
        return
    off, stride, paired = _NIBBLES[fmt]
    nsub = sub.SUBBLOCK_LS_SPEC[fmt][0]
    ids = indices.to(device=raw.device, dtype=torch.long)
    byte = (ids // nsub)*raw.size(-1) + off
    b = raw.view(-1)
    vals = values.to(device=raw.device, dtype=torch.uint8)
    if paired:
        byte += (ids % nsub) >> 1
        # Indices are unique, byte addresses can repeat across low/high lanes.
        # Separate writes preserve the new sibling and avoid duplicate scatter.
        low = (ids & 1) == 0
        lo = byte[low]
        b[lo] = (b[lo] & 240) | vals[low]
        hi = byte[~low]
        b[hi] = (b[hi] & 15) | (vals[~low] << 4)
    else:
        byte += (ids % nsub)*stride
        b[byte] = (b[byte] & 15) | (vals << 4)


def _hit(g):
    # Empty tensor means no active experts, None means all active.
    active = g.abs().amax(tuple(range(1, g.ndim))).gt(0).cpu()
    return None if active.all() else active.nonzero().flatten()


def _load(x, selected, dev):
    if selected is not None:
        x = x.index_select(0, selected.to(x.device, non_blocking=True))
    # Transfer stored BF16/FP16/INT8 first, then widen. Avoid host FP32 copies.
    return x.to(dev, non_blocking=True).float()


def _store(dst, selected, x):
    # Round to the exact storage dtype before the return transfer.
    val = x.to(dst.dtype)
    if selected is None:
        dst.copy_(val)
    else:
        dst.index_copy_(0, selected.to(dst.device, non_blocking=True), val.to(dst.device))


def _counters(steps, selected, dev):
    if selected is None:
        steps.add_(1)
        used = steps
    else:
        steps[selected] += 1
        used = steps[selected]
    return used.to(dev, dtype=torch.float32)


@torch.no_grad()
def masked_moe_adamw_step(p_cpu, g_gpu, m_cpu_bf, v_cpu_bf, exp_steps, lr,
                          anchor_wd=.02, anchor_scalar=1., rms_eps_ratio=.25,
                          clamp_range=(.5, 1.5)):
    g = torch.nan_to_num(g_gpu.float(), nan=0., posinf=0., neginf=0.)
    idx = _hit(g)
    if idx is not None and idx.numel() == 0:
        return
    dev = g.device
    st = _counters(exp_steps, idx, dev)
    b1, b2 = .85, .98
    bc1 = (1.-b1**st).view(-1,1,1)
    bc2 = (1.-b2**st).sqrt().view(-1,1,1)
    p, m, v = [_load(x, idx, dev) for x in (p_cpu, m_cpu_bf, v_cpu_bf)]
    if idx is not None:
        g = g.index_select(0, idx.to(dev))
    m.mul_(b1).add_(g, alpha=1.-b1)
    v.mul_(b2).addcmul_(g, g, value=1.-b2)
    vh = v.sqrt().div_(bc2)
    denom = vh.add_((rms_eps_ratio*vh.mean((1,2), keepdim=True)).clamp(min=1e-8))
    if anchor_wd > 0.:
        p.sub_(p-anchor_scalar, alpha=lr*anchor_wd)
    p.sub_((lr/bc1)*(m/denom)).clamp_(*clamp_range)
    for dst, val in ((p_cpu,p), (m_cpu_bf,m), (v_cpu_bf,v)):
        _store(dst, idx, val)


@torch.no_grad()
def ls_ste_step_and_write_v7(qm, g_ls_gpu, step, lr_ls, max_ls_shift, is_moe, *, remote=False):
    fmt = qm["fmt"]
    if not is_moe or fmt not in _NIBBLES or not qm["raw"].is_contiguous():
        return v7.ls_ste_step_and_write_v7(qm, g_ls_gpu, step, lr_ls, max_ls_shift, is_moe)
    if remote:
        qm["_ls_packet"] = None
    dev = g_ls_gpu.device
    g = torch.nan_to_num(g_ls_gpu.float(), nan=0., posinf=0., neginf=0.)
    idx = _hit(g)
    if idx is not None and idx.numel() == 0:
        return 0
    st = _counters(qm["ls_steps"], idx, dev)
    b1, b2 = .80, .95
    bc1 = (1.-b1**st).view(-1,1,1,1)
    bc2 = (1.-b2**st).sqrt().view(-1,1,1,1)
    orig, delta, m, v = [_load(qm[k], idx, dev) for k in ("ls_orig","ls_delta","m_ls","v_ls")]
    if idx is not None:
        g = g.index_select(0, idx.to(dev))
    prev = (orig + delta).round().clamp_(0, 15).to(torch.int8)
    m.mul_(b1).add_(g, alpha=1.-b1)
    v.mul_(b2).addcmul_(g, g, value=1.-b2)
    vh = v.sqrt().div_(bc2)
    denom = vh.add_((.35*vh.mean((1,2,3), keepdim=True)).clamp(min=1e-8))
    # Magnitude-aware low-ls damping: prevents violent +200%/-67% ls=0<->1 flips from uniform AdamW steps
    cur_f = prev.float()
    step_damp = (cur_f + 0.5) / (cur_f + 2.5)
    delta.mul_(1.-lr_ls*.05)
    delta.sub_((lr_ls/bc1)*(m/denom)*step_damp)
    # Exact representable bounds [max(-max_ls_shift, 0-orig), min(max_ls_shift, 15-orig)] (zero boundary windup!)
    lo_b = (-orig).clamp(min=-max_ls_shift)
    hi_b = (15.0 - orig).clamp(max=max_ls_shift)
    delta.clamp_(min=lo_b, max=hi_b)
    # The stored FP16 delta determines rounding, including half-to-even ties.
    stored = delta.half()
    cur = (orig + stored.float()).round().clamp_(0, 15).to(torch.int8)
    changed = cur.ne(prev)
    flips, count = torch.stack(((cur != orig).sum(), changed.sum())).tolist()
    if count:
        raw_dev = qm["raw"].device
        if count <= cur.numel()//32:
            local = changed.view(-1).nonzero().flatten()
            vals = cur.view(-1).index_select(0, local).to(raw_dev)
            offsets = local.to(device=raw_dev, dtype=torch.int32)
            if idx is not None:
                size = cur[0].numel()
                idx_d = idx.to(raw_dev)
                offsets = (idx_d[offsets.long()//size]*size + offsets%size).int()
            patch_codes(qm["raw"], fmt, offsets, vals)
        else:
            # Dense changes still need only the scale bytes, never expert copies.
            off, stride, paired = _NIBBLES[fmt]
            if paired:
                packed = (cur[..., ::2] | (cur[..., 1::2] << 4)).to(torch.uint8)
            else:
                packed = (cur << 4).to(torch.uint8)
            dst = qm["raw"][..., off:off+stride*packed.size(-1):stride]
            values = packed.to(raw_dev)
            if not paired:
                current = dst if idx is None else dst.index_select(0, idx.to(raw_dev))
                values |= current & 15
            _store(dst, idx, values)
    for key, value in (("ls_delta",stored), ("m_ls",m), ("v_ls",v)):
        _store(qm[key], idx, value)
    return flips


def verify_optimizer(device):
    """Exercise sparse, paired, dense, empty, masked and reversion updates."""
    import copy
    device = torch.device(device)
    gen = torch.Generator().manual_seed(8403)
    def eq(a,b):
        torch.testing.assert_close(a.cpu(),b.cpu(),rtol=0,atol=0)
    for fmt, width in (("IQ3_S",110),("IQ2_XS",74),("IQ2_S",82),
                       ("IQ2_XXS",66),("IQ3_XXS",98)):
        r = torch.randint(256,(7,5,3,width),dtype=torch.uint8,generator=gen)
        base = {"raw":r, "fmt":fmt, **v7._init_ls_state(r,fmt,True,True)}
        base["ls_delta"].view(-1)[10:12].fill_(.495)
        base["ls_delta"].view(-1)[5:7].fill_(-.495)
        test = copy.deepcopy(base)
        for k in ("m_ls", "v_ls"):
            test[k] = test[k].to(device)
        reference = [torch.ones((7,5,3)), torch.zeros(7,5,3,dtype=torch.bfloat16),
                     torch.zeros(7,5,3,dtype=torch.bfloat16), torch.zeros(7,dtype=torch.int32)]
        actual = copy.deepcopy(reference)
        for k in (1, 2):
            actual[k] = actual[k].to(device)
        copy_raw = r.clone()
        for step, lr in enumerate((.075, .075, .075, 1.1, .8, .9),1):
            g = torch.randn(base["ls_delta"].shape, generator=gen).to(device)
            if step == 1:
                g.zero_()
            if step in (2,4):
                g[1::2].zero_()
            if step == 3:
                g[0].fill_(float("nan"))
            before = test["raw"].clone()
            a = v7.ls_ste_step_and_write_v7(base,g,step,lr,1.25,True)
            b = ls_ste_step_and_write_v7(test,g,step,lr,1.25,True,remote=True)
            assert a == b
            for k in ("raw","ls_delta","ls_steps","m_ls","v_ls"):
                eq(base[k], test[k])
            packet = test.pop("_ls_packet")
            if packet is not None:
                patch_codes(copy_raw, fmt, *packet)
            else:
                eq(before, test["raw"])
            eq(copy_raw, base["raw"])
            grad = g[..., 0].contiguous()
            v7.masked_moe_adamw_step(reference[0], grad, *reference[1:], .00055)
            masked_moe_adamw_step(actual[0], grad, *actual[1:], .00055)
            for x,y in zip(reference,actual):
                eq(x,y)


def choose_optimizer(device, enabled=True):
    if not enabled:
        return False
    try:
        verify_optimizer(device)
    except (AssertionError, RuntimeError, TypeError, NotImplementedError) as error:
        print(f"[Stage 2] Reference optimizer after parity check: {str(error)[:320]}", flush=True)
        return False
    print("[Stage 2] Masked Adam, STE, optimizer state and packet parity passed", flush=True)
    return True


def checkpoints(layers, width, short_batch, long_batch=0, long_length=0):
    """The next batch starts only after every backward has consumed the current one."""
    cap = max(short_batch*512, long_batch*long_length)
    bank = [torch.empty((cap, width), dtype=torch.bfloat16) for _ in range(layers)]
    def view(n, t):
        return [item[:n*t].view(n, t, width) for item in bank]
    return view(short_batch, 512), (view(long_batch, long_length) if long_batch else None)



@torch.no_grad()
def grouped_eval(sets, device, layers, mount, head, ple, ple_index, batch, masks, slice_masks, *, on_layer=None, capture_out=None):
    """Mount each frozen layer once. Never combine rows from distinct eval batches."""
    xs = [emb.to(device=device, dtype=torch.bfloat16, copy=True) for emb, _, _, _ in sets]
    # Match the original masks and microbatch size even for each short tail.
    plans = {}
    for x in xs:
        for s in range(0, len(x), batch):
            n = min(len(x)-s, batch)
            if n not in plans:
                plans[n] = (*slice_masks(*masks, n, batch),
                            torch.zeros((n, x.size(1)), device=device, dtype=torch.long))
    for i, layer in enumerate(layers):
        blk = mount(layer)
        for x, (_, embeddings, _, _) in zip(xs, sets):
            if i == ple_index:
                ple.ple_emb_cpu = embeddings
            for s in range(0, len(x), batch):
                e = min(s+batch, len(x))
                if i == ple_index:
                    ple.active_slice = (s, e)
                pe, mq, ml, dum = plans[e-s]
                x[s:e].copy_(blk(x[s:e], position_embeddings=pe, attention_mask=mq,
                                  conv_mask=ml, cache=None, ple_input_ids=dum))
        if on_layer is not None:
            on_layer(i, blk)
        del blk
    if capture_out is not None:
        capture_out.extend(x.detach().cpu() for x in xs)
    return [float(head(x, idx, lp)) for x, (_, _, idx, lp) in zip(xs, sets)]


def split_eval_sets(sets, fraction):
    left, right = [], []
    for data in sets:
        n = len(data[0])
        r = max(1, min(n-1, int(round(n*fraction))))
        left.append(tuple(t[:n-r] for t in data))
        right.append(tuple(t[n-r:] for t in data))
    return left, right


def merge_eval_scores(left, right, local, remote):
    if not (len(left) == len(right) == len(local) == len(remote)):
        raise ValueError("Missing validation split from worker")
    return [(len(a[0])*x + len(b[0])*y)/float(len(a[0])+len(b[0]))
            for a, b, x, y in zip(left, right, local, remote)]

def keep_moments(layers, device, limit_gib):
    """Keep only optimizer-exclusive MoE buffers in spare VRAM. No extra copies."""
    if device.type != "cuda" or limit_gib <= 0:
        return 0
    free, _ = torch.cuda.mem_get_info(device)
    # On 16 GiB, leave at least 9 GiB free for activations, dequantization,
    # attention workspaces and long steps, including existing allocator slack.
    slack = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    budget = min(int(limit_gib*2**30), max(0, free + slack - 9*2**30))
    used = 0
    for pair in (("m_ls","v_ls"), ("m_d","v_d"), ("m_dm","v_dm")):
        for layer in layers:
            for qm in layer["moe_q"].values():
                if qm.get(pair[0]) is None or qm["fmt"] not in _NIBBLES:
                    continue
                size = sum(qm[key].numel()*qm[key].element_size() for key in pair)
                if used + size > budget:
                    continue
                try:
                    first, second = (qm[key].to(device, non_blocking=True) for key in pair)
                except torch.cuda.OutOfMemoryError:
                    return used
                qm[pair[0]], qm[pair[1]] = first, second
                used += size
    return used


def release_optimizer(layers):
    # Snapshot restore and export consume only parameters and ls_delta.
    for ld in layers:
        ld["unq_opt"].clear()
        for group in ("dense_q", "moe_q"):
            for qm in ld[group].values():
                for key in ("m_ls", "v_ls", "m_d", "v_d", "m_dm", "v_dm"):
                    qm.pop(key, None)


def expand_streams(x, count):
    return x.repeat(1, 1, count) if count > 1 else x

def _read_ple_rows(reader, rows):
    """Read dense page ranges in parallel. Keep only selected Q8_0 bytes."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    if len(rows) < 131072:
        return torch.from_numpy(reader._mm[rows])
    if rows[0] < 0 or rows[-1] >= reader.n_rows:
        raise ValueError("PLE row index outside the Q8_0 table")
    width = reader.row_bytes
    # torch.unique returns sorted IDs. Each thread reads one disjoint range
    # sequentially, bounding working memory to four 8.5 MiB staging buffers.
    bounds = np.linspace(0, len(rows), 5, dtype=np.int64)
    buf = np.empty((len(rows), width), dtype=np.uint8)
    def gather(lo, hi):
        with open(reader.path, "rb", buffering=0) as f:
            while lo < hi:
                start = int(rows[lo])
                end = min(reader.n_rows, start+65536)
                j = min(hi, int(rows.searchsorted(end)))
                stop = int(rows[j-1])+1
                f.seek(reader.byte_offset + start*width)
                block = f.read((stop-start)*width)
                if len(block) != (stop-start)*width:
                    raise EOFError("Short read of Q8_0 embedding rows")
                buf[lo:j] = np.frombuffer(block, dtype=np.uint8).reshape(-1, width)[rows[lo:j]-start]
                lo = j
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(gather, bounds[:-1], bounds[1:]))
    return torch.from_numpy(buf)


@torch.no_grad()
def precompute_ple(engine, model_dir, loader, cfg, path, batches, device):
    """Hash each sequence independently, share a single sorted Q8_0 gather."""
    import time
    start = time.perf_counter()
    prefix = f"model.language_model.layers.{int(cfg.ple_layer_ids[0])-1}.ple.ple_embedding."
    aux = [engine.v2.load_hf_tensor(model_dir, loader.weight_map, prefix+key, "cpu", dtype=None)
           for key in ("layer_multipliers","ngram_heads_vocab_sizes","ngram_heads_offsets")]
    eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
    reader = engine.PLEEngramQ8Reader(path)
    try:
        ids = [reader.compute_ngram_ids(batch, *aux, ngram_size=int(cfg.ngram_size),
               heads_per_ngram=int(cfg.heads_per_ngram), eos_token_id=int(eos)) for batch in batches]
        unique, inv = torch.unique(torch.cat([t.flatten() for t in ids]), sorted=True, return_inverse=True)
        raw = _read_ple_rows(reader, unique.numpy())
        if getattr(reader, "ggml_type", 8) == 30:
            packed = raw.contiguous().view(torch.bfloat16).reshape(len(unique), reader.head_dim)
            kind_str = "BF16"
        else:
            packed = torch.empty((len(unique), reader.head_dim), dtype=torch.bfloat16)
            for i in range(0, len(raw), 65536):
                rc = raw[i:i+65536].to(device).view(-1, reader.blocks_per_row, 34)
                packed[i:i+65536].copy_(engine.unpack_q8_0(rc).to("cpu", dtype=torch.bfloat16))
            kind_str = "Q8_0"
        del raw
        result = [packed[ix].view(*x.shape[:2], -1).contiguous()
                  for ix, x in zip(inv.split([t.numel() for t in ids]), ids)]
    finally:
        reader.close()
    print(f"[Stage 2] {len(unique):,} unique {kind_str} PLE rows in {time.perf_counter()-start:.1f}s", flush=True)
    return result
