"""V8.5 partitioned KL, optional teacher tail buckets and guarded Q6_K moves."""
import math
import torch
import torch.nn.functional as F

K = 64
BUCKETS = 16
TAIL_RULE = "id_mod_16_conditional_v1"


def teacher_tail(log_probs, top_ids, *, fp32: bool = True):
    """Conditional teacher masses, computed in FP32 (F07 fix) before throwing away full logits."""
    if log_probs.shape[-1] % BUCKETS:
        raise ValueError("Expected vocabulary divisible by 16")
    rest = log_probs.float().exp()
    rest.scatter_(-1, top_ids.long(), 0.)
    buckets = rest.view(*rest.shape[:-1], -1, BUCKETS).sum(-2)
    out = buckets / buckets.sum(-1, keepdim=True).clamp_min(1e-30)
    return out.float() if fp32 else out.half()


def source_weights(mask, ids=None):
    # Preserve the original domain's total weight. Give each prompt one vote
    # and split that vote equally across its non-overlapping target windows.
    w = mask.float() * (mask.size(1) / mask.sum(1, keepdim=True).float())
    if ids is not None:
        unique, inv, count = torch.unique(ids, return_inverse=True, return_counts=True)
        w.mul_((len(ids) / (len(unique) * count[inv].float()))[:, None])
    return w


def attach(cache, adaptive=False):
    """Use field 64 for per-token exposure and 65..80 for optional tail masses."""
    lp = cache["topk_logp"].float()
    if lp.size(-1) != K:
        raise ValueError("V8.5 requires 64 distinct teacher token IDs")
    mask = cache.get("valid_mask")
    if mask is None:
        mask = torch.ones_like(lp[...,0], dtype=torch.bool)
    if mask.shape != lp.shape[:-1] or not mask.any(1).all():
        raise ValueError("Empty loss row or incorrect padding mask")
    if "source_ids" in cache and "val_rows" in cache:
        cut = int(cache["val_rows"])
        ids = cache["source_ids"]
        if (ids.shape != mask.shape[:1] or not 0 < cut < len(ids)
                or torch.isin(ids[:cut], ids[cut:]).any()):
            raise ValueError("Bad or overlapping chat partitions")
        w = torch.cat([source_weights(mask[a], ids[a])
                       for a in (slice(None, cut), slice(cut, None))])
    else:
        w = source_weights(mask)
    fields = [lp, w[...,None]]
    if adaptive:
        if cache.get("tail_rule") != TAIL_RULE or "tail16" not in cache:
            raise ValueError("Rescore the chat cache for 16-way tail supervision")
        tail = cache["tail16"].float()
        mass = tail.sum(-1)
        if (tail.shape != (*lp.shape[:-1], BUCKETS) or not torch.isfinite(tail).all()
                or (tail < 0).any() or ((mass > 0) & ((mass-1).abs() > .002)).any()):
            raise ValueError("Invalid conditional teacher tail")
        fields.append(tail)
    return torch.cat(fields, -1)


def as_width(lp, width):
    if width == lp.size(-1):
        return lp
    if lp.size(-1) not in (64,65) or width not in (65,81):
        raise ValueError("Incompatible V8.5 supervision")
    if lp.size(-1) == K:
        lp = torch.cat((lp, torch.ones_like(lp[...,:1])), -1)
    return F.pad(lp, (0,width-lp.size(-1)))


def cat_lp(rows):
    width = max(t.size(-1) for t in rows)
    return torch.cat([as_width(t,width) for t in rows], 0)


def partition(logits, ids, packet, inv_total_tokens, backward, *, tail=True):
    """Return weighted per-position KL and optionally overwrite logits with dKL/dz.

    Codebook and validation acceptance always use base 65-way KL. The optional
    term is alpha * p_tail * KL(P(bucket|tail) || Q(bucket|tail)).
    """
    if packet.shape[-1] not in (64,65,81) or ids.shape != packet[...,:K].shape:
        raise ValueError("Inconsistent top-k supervision")
    lp = packet[:, :K].to(logits.dtype)
    wt = packet[:, K:K+1].to(logits.dtype) if packet.size(1)>K else 1.
    eps = 1e-30
    p = lp.exp()
    norm = p.sum(1,keepdim=True).clamp_min(1.)
    p = p / norm
    rest = (1.-p.sum(1,keepdim=True)).clamp_min(0.)
    logits.sub_(logits.amax(1,keepdim=True))
    z = logits.gather(1, ids)
    top = z.exp()
    logits.exp_().scatter_(1, ids, 0.)
    tz = logits.sum(1,keepdim=True).clamp_min(eps)
    total = (top.sum(1,keepdim=True) + tz).clamp_min(1e-20)
    logZ = total.log()
    loss = (p * (lp-norm.log() - (z-logZ))).sum(1,keepdim=True)
    loss += torch.where(rest>1e-12, rest*(rest.clamp_min(eps).log()-(tz.log()-logZ)),0.)
    if tail and packet.size(-1)==81:
        if logits.size(1)%BUCKETS:
            raise ValueError("Expected vocabulary divisible by 16")
        bins = logits.view(len(logits), -1, BUCKETS)
        bz = bins.sum(1).clamp_min(eps)
        mass = packet[:,65:].to(logits.dtype)
        mt = mass.sum(1,keepdim=True)
        mass = mass / mt.clamp_min(eps)
        # Smoothly reduce the extra term for near-deterministic tokens.
        alpha = torch.where(mt>0, rest/(rest+.05), 0.)
        extra = (mass*(mass.clamp_min(eps).log() - (bz.log()-tz.log()))).sum(1,keepdim=True)
        loss += alpha * rest * extra
        if backward:
            factor = 1./total - (1.-alpha)*rest/tz - alpha*rest*mass/bz
            bins.mul_((factor * (wt*inv_total_tokens)).unsqueeze(1))
    elif backward:
        logits.mul_((1./total-rest/tz)*(wt*inv_total_tokens))
    if backward:
        logits.scatter_(1,ids,(top/total-p)*(wt*inv_total_tokens))
    return (loss*wt).squeeze(1), logits if backward else None


def valid_token_kl(logits, idx, packet):
    """Unweighted KL for each valid token/event. Exclude padding, retain true zero loss."""
    # Column K encodes exposure for training. It is only a mask for this gate.
    if packet.shape[-1] not in (K, K+1, K+1+BUCKETS):
        raise ValueError("Invalid validation packet")
    loss, _ = partition(logits, idx, packet[:, :K], 1., False, tail=False)
    return loss if packet.size(1) == K else loss[packet[:, K] > 0]


def kl_inplace(logits, idx, packet, inv_total_tokens, backward):
    # Preserve the existing path for ordinary FineWeb, math/code and long rows.
    if packet.shape[-1] == K:
        import tune_kl_recovery_sm120 as original
        return original._eval_partition65_kl_and_grad_inplace(
            logits,idx,packet,inv_total_tokens=inv_total_tokens,backward=backward)
    loss, grad = partition(logits,idx,packet,inv_total_tokens,backward,tail=backward)
    return float(loss.mean()), grad

def q6_codes(raw):
    """Unpack only Q6_K integer codes in physical GGUF order."""
    if raw.ndim != 3 or raw.size(-1)!=210 or raw.dtype!=torch.uint8:
        raise ValueError("Expected packed Q6_K rows")
    low = raw[..., :128].reshape(*raw.shape[:2],2,64).int()
    high = raw[..., 128:192].reshape(*raw.shape[:2],2,32).int()
    parts = []
    for j in range(4):
        lo = (low[..., (j%2)*32:(j%2+1)*32] >> (4*(j//2))) & 15
        parts.append(lo | (((high >> (2*j)) & 3) << 4))
    return torch.cat(parts, -1).reshape(len(raw), -1)-32


def q6_steps(raw):
    scale = raw[...,192:208].contiguous().view(torch.int8).float()
    base = raw[...,208:210].contiguous().view(torch.float16).float()
    return (base*scale).repeat_interleave(16, dim=-1).reshape(len(raw), -1)


def set_codes(raw, rows, cols, values):
    """At most one move per vocabulary row. Never modify d or sc."""
    out = raw.clone()
    b = cols // 256
    half = (cols%256)//128
    j = (cols%128)//32
    lane = cols%32
    l = half*64 + (j%2)*32 + lane
    h = 128 + half*32 + lane
    lo_shift, hi_shift = (j//2)*4, j*2
    u = values.long()+32
    out[rows,b,l] = ((out[rows,b,l].long() & ~(15 << lo_shift)) | ((u & 15) << lo_shift)).byte()
    out[rows,b,h] = ((out[rows,b,h].long() & ~(3 << hi_shift)) | ((u >> 4) << hi_shift)).byte()
    return out


def anchored_codes(raw, teacher, ha, hb, ga, gb):
    """One legal integer move per selected row, with two independent KL vetoes.

    Estimate correlated reconstruction gradient in each calibration half.
    Attenuate cross-terms when the halves disagree. A proposed change must
    improve both first-order KL predictions and beat a disagreement penalty.
    """
    q, steps = q6_codes(raw), q6_steps(raw)
    w = (q*steps).bfloat16().float()
    if teacher.shape != w.shape or ga.shape != w.shape or gb.shape != w.shape:
        raise ValueError("Reference/gradient rows disagree with packed Q6_K rows")
    if ha.shape != (w.size(1), w.size(1)) or hb.shape != ha.shape:
        raise ValueError("Missing calibration feature covariance")
    residual = w - teacher.float()
    a = residual @ ha - residual*ha.diagonal()
    b = residual @ hb - residual*hb.diagonal()
    shrink = (4*(a*b).sum(0)/(a+b).square().sum(0).clamp_min(1e-30)).clamp(0.,1.)
    h = .5*(ha.diagonal()+hb.diagonal())
    g = residual*h + .5*shrink*(a+b)
    conf = .5*shrink*(a-b).abs()
    nxt = (q-torch.sign(steps*g).int()).clamp(-32,31)
    delta = (nxt*steps).bfloat16().float()-w
    gain = -g*delta-.5*h*delta.square()-conf*delta.abs()
    ok = (ga*delta<0) & (gb*delta<0) & torch.isfinite(gain)
    best,col = gain.masked_fill(~ok,-torch.inf).max(1)
    rows = (best>0).nonzero().flatten()
    col = col[rows]
    return set_codes(raw,rows,col,nxt[rows,col]),len(rows)


def reference_rows(model_dir, selected):
    from pathlib import Path
    from safetensors import safe_open
    import json
    root = Path(model_dir)
    index = json.loads((root/"model.safetensors.index.json").read_text(encoding="utf-8"))
    name = "lm_head.weight"
    with safe_open(root/index["weight_map"][name], framework="pt", device="cpu") as f:
        return f.get_tensor(name).index_select(0,selected.long().cpu()).float()


@torch.no_grad()
def recover_head(raw, W, train, valid, reference, decode, limit=1024, protected=(248069,248046,248044), tail_tol=0.0):
    """Single candidate, evaluated against the incumbent without modifying it.

    train and valid are sequences of (features, topk IDs, supervised packet).
    Training halves must be disjoint. Validation contains whole separate splits.
    The caller provides deployed BF16 weights and the production GGUF decoder.
    """
    if len(train)!=2 or not valid:
        raise ValueError("Expected two calibration folds and independent validation")
    device = W.device
    if W.dtype != torch.bfloat16 or raw.shape != (len(W),W.size(1)//256,210):
        raise ValueError("Expected deployed BF16 head and matching Q6_K blocks")
    score = torch.zeros(len(W), dtype=torch.float64)
    for _, idx, lp in train:
        mass = lp[..., :K].float().cpu().exp()
        if lp.size(-1)>K:
            mass *= lp[..., K:K+1].float().cpu()
        score.scatter_add_(0,idx.long().cpu().flatten(),mass.flatten().double())
    selected = score.topk(min(limit,len(W))).indices
    selected = selected[score[selected]>0]
    mandatory = torch.tensor([i for i in protected if 0<=i<len(W)],dtype=torch.long)
    selected = torch.unique(torch.cat([selected,mandatory]),sorted=True)
    if not len(selected):
        return raw,False,{"moves":0}
    sel = selected.to(device)
    def batches(data):
        x, idx, packet = data
        x = x.reshape(-1,W.size(1))
        idx = idx.reshape(-1,K)
        packet = packet.reshape(-1,packet.size(-1))
        if len(idx)!=len(x) or len(x)!=len(packet):
            raise ValueError("Misaligned head validation rows")
        for i in range(0,len(x),256):
            z = slice(i,i+256)
            yield x[z].to(device,dtype=torch.bfloat16),idx[z].to(device,dtype=torch.long),packet[z].to(device)
    def fold(data):
        g = torch.zeros((len(sel),W.size(1)),device=device)
        h = torch.zeros((W.size(1),W.size(1)),device=device)
        for x,ix,lp in batches(data):
            z = torch.mm(x, W.T, out_dtype=torch.float32)
            _, dz = partition(z,ix,lp,1.,True,tail=False)
            g.addmm_(dz.index_select(1,sel).T,x.float())
            valid_w = lp[:,K:K+1] if lp.size(1)>K else 1.
            h.addmm_(x.float().T,x.float()*valid_w)
        count = data[1].numel()//K
        return g/count,h/count
    ga,ha = fold(train[0])
    gb,hb = fold(train[1])
    original = raw.index_select(0,selected).to(device)
    changed,n = anchored_codes(original,reference(selected).to(device),ha,hb,ga,gb)
    audit = {"moves":n,"selected":len(selected)}
    if not n:
        return raw,False,audit
    def measure():
        losses = []
        for data in valid:
            held = []
            for x,ix,lp in batches(data):
                held.append(valid_token_kl(torch.mm(x, W.T, out_dtype=torch.float32),ix,lp).cpu())
            losses.append(torch.cat(held))
        return losses
    prior = W.index_select(0,sel)
    if not torch.equal(prior,decode(original).bfloat16()):
        raise ValueError("Head incumbent differs from its GGUF bytes")
    baseline = measure()
    # Mutate only a private, temporary head and always restore it on failure.
    try:
        W.index_copy_(0,sel,decode(changed).bfloat16())
        trial = measure()
    finally:
        W.index_copy_(0,sel,prior)
    def summary(parts):
        return [(float(v.mean()),float(v.quantile(.999))) if len(v) else None for v in parts]
    audit.update(before=summary(baseline), after=summary(trial))
    if not accept(baseline,trial,tail_tol=tail_tol):
        return raw,False,audit
    # Also guard the exposure-weighted split KL used to choose the trunk.
    for prev, proposed, (_, _, lp) in zip(baseline, trial, valid):
        if lp.size(-1) > K:
            weights = lp[..., K].flatten().cpu().double()
            weights = weights[weights > 0]
            if (proposed.double()-prev.double()).dot(weights) > 0:
                audit["veto"] = "source-weighted KL"
                return raw,False,audit
    result = raw.clone()
    result.index_copy_(0,selected,changed.cpu())
    return result,True,audit


def consensus_stats(features, logits, idx, packet, selected, *, tail=False):
    """FP32 gradients and softmax diagonal Fisher proxy on selected vocabulary rows."""
    # Used in bounded chunks. Fisher is a proposal metric, not an exact
    # Hessian of the aggregated-tail objective.
    z = logits.float()
    prob = (z.index_select(1,selected)-torch.logsumexp(z,1,keepdim=True)).exp()
    weight = packet[:,64:65] if packet.size(1)>K else 1.
    _, dz = partition(z,idx,packet,1.,True,tail=tail)
    x = features.float()
    return dz.index_select(1,selected).T @ x, (prob*(1.-prob)*weight).T @ x.square()


def accept(before, after, tolerance=1e-7, tail_tol=0.0):
    """One fixed proposal. Require lower mean and no per-split mean or p99.9 regression."""
    if len(before)!=len(after) or not before:
        return False
    reductions = []
    for idx, (x, y) in enumerate(zip(before, after)):
        if not (x.shape==y.shape and x.numel() and torch.isfinite(x).all() and torch.isfinite(y).all()):
            return False
        mean_lim = x.double().mean() * (1.0 + tail_tol if (tail_tol > 0.0 and idx >= 2) else 1.0)
        q999_lim = x.float().quantile(.999) * (1.0 + tail_tol if tail_tol > 0.0 else 1.0)
        if y.double().mean() > mean_lim or y.float().quantile(.999) > q999_lim:
            return False
        reductions.append(float(x.double().mean()-y.double().mean()))
    return sum(reductions)/len(reductions) > tolerance

