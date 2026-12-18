"""V8.5 build-time SwiGLU down estimates. No GGUF or inference changes."""
import math
import warnings
from functools import lru_cache
import torch
import torch.nn.functional as F


@lru_cache(maxsize=8)
def _quadrature(device):
    # Fixed discretized N(0,1) measure, shared across experts.
    t = torch.arange(-5., 5.01, .25, dtype=torch.float32, device=device)
    p = (-.5*t.square()).softmax(0)
    return t, torch.stack((p, .5*(t.square()-1)*p), 1)


def _series(g, u):
    # Orthogonal projection of SiLU(z) on 1, z, z^2 - E[z^2].
    # The odd part of SiLU is exactly z/2.
    var = g.square().sum(1).clamp_min(1.e-20)
    t, weights = _quadrature(g.device)
    moments = F.silu(var.sqrt()[:,None]*t) @ weights
    return g, u, moments[:,0], moments[:,1]/var, (g*u).sum(1)


def _moment(left, right):
    """E[SiLU(g_i x) u_i x * SiLU(k_j x) v_j x], with x standard Gaussian.

    The formula is exact for our quadratic approximation. Gaussian integration
    by parts gives a term for u.v and three second-derivative terms. These are
    uncentered moments, as required by the linear projection loss.
    """
    g, u, m, k, d = left
    h, v, n, l, e = right
    gg, uu, ug, gv = g@h.T, u@v.T, u@h.T, g@v.T
    kl = k[:,None]*l
    ff = m[:,None]*n + .25*gg + 2*kl*gg.square()
    joint = .25 + 4*kl*gg
    return (uu*ff + joint*(d[:,None]*e + ug*gv)
            + (2*d*k)[:,None]*gv*n + (2*l*e)*ug*m[:,None])


def _teacher_trace(series):
    """Diagonal sum of _moment(series, series), without another four GEMMs."""
    g, u, m, k, d = series
    v = g.square().sum(1)
    ff = m.square() + .25*v + 2*k.square()*v.square()
    return (u.square().sum(1)*ff + d.square()*(.5 + 8*k.square()*v + 4*k*m)).sum()


def _prior(gq, uq, gf, uf, *, with_trace=False):
    student = _series(gq, uq)
    teacher = _series(gf, uf)
    pair = _moment(student, student), _moment(teacher, student)
    return (*pair, _teacher_trace(teacher)) if with_trace else pair


# Only scalar route weights, indices and norms scale with N. All FP32 feature
# buffers, including those for a non-contiguous guard split, are chunked.
CHUNK = 1024


def _chunks(n, size=CHUNK):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def _rows(x, indices, sl):
    return x[sl] if indices is None else x.index_select(0, indices[sl])


def _weights(aq, probs, gamma, clip, indices=None):
    if gamma < 0 or clip < 0:
        raise ValueError("Negative router exponent or contribution cap")
    p = probs.to(aq.device, dtype=torch.float32)
    if indices is not None:
        p = p.index_select(0, indices)
    p = p.pow(gamma)
    if clip:
        energy = torch.empty_like(p)
        for sl in _chunks(len(p)):
            energy[sl] = p[sl]*_rows(aq, indices, sl).float().square().mean(1)
        cap = clip*energy.median()
        p *= torch.where(cap > 0, (cap/energy.clamp_min(1.e-30)).clamp_max(1.), 1.)
    total = p.sum()
    return torch.where(total > 0, p/total.clamp_min(1.e-30), 1./len(p))


def _moments(aq, af, p, indices=None, original=None):
    """Accumulate uncentered QQ, F^T Q and ||F||² in bounded row tiles."""
    qq = fq = ff = None
    for sl in _chunks(len(p)):
        q = _rows(aq, indices, sl)
        f = _rows(af, indices, sl)
        if original is not None:
            a, b, norm = original(q, f, p[sl])
        else:
            root = p[sl].sqrt()[:,None]
            q = (q.float()*root).bfloat16().float()
            f = (f.float()*root).bfloat16().float()
            a, b, norm = q.T@q, f.T@q, f.square().sum()
        if qq is None:
            qq, fq, ff = a, b, norm
        else:
            qq.add_(a)
            fq.add_(b)
            ff.add_(norm)
    return qq, fq, ff


def _repeatability(a, b):
    """Agreement of the two gate covariance residuals after removing each
    half's *own* weighted, clipped diagonal-input contribution.
    """
    a = a.clone()
    b = b.clone()
    a.diagonal().zero_()
    b.diagonal().zero_()
    return (4*(a*b).sum()/(a+b).square().sum().clamp_min(1.e-24)).clamp(0.,.9)


def _symmetric_root(cov):
    # Rank deficiency is normal. Do not add a jitter term to this covariance.
    values, vectors = torch.linalg.eigh(.5*(cov+cov.T))
    root = (vectors*values.clamp_min_(0.).sqrt_()) @ vectors.T
    return .5*(root+root.T)


def _input_geometry(x, p, gq, *, indices=None, adaptive=True):
    """Return per-feature RMS, token-space factor or symmetric root, and rho.

    Both priors use z_i = sqrt(p_i) * clip_i * x_i. The separate radial
    cap changes the input prior only. p includes the same router power and
    contribution clipping as the empirical QQ/FQ. No centering is applied.
    """
    n, d = len(p), x.size(1)
    size = min(CHUNK,d)
    rms = torch.empty_like(p)
    for sl in _chunks(n, size):
        rms[sl] = _rows(x, indices, sl).float().square().mean(1).sqrt()
    cap = 2*rms.median()
    coeff = p.sqrt()*(cap/rms.clamp_min(1.e-12)).clamp_max(1.)
    mass = [p[::2].sum(),p[1::2].sum()]
    if not adaptive:
        diagonal = p.new_zeros(d)
        for sl in _chunks(n, size):
            z = _rows(x, indices, sl).float()*coeff[sl,None]
            diagonal.add_(z.square().sum(0))
        return diagonal.sqrt(), None, p.new_zeros(())
    if n <= d:
        z = (_rows(x,indices,slice(0,n)).float()*coeff[:,None]).T
        halves = []
        for j in range(2):
            part = z[:,j::2]
            gate = gq@part
            diag = part.square().sum(1)
            residual = gate@gate.T - (gq*diag)@gq.T
            halves.append(residual/mass[j].clamp_min(1.e-20))
        std = z.square().sum(1).sqrt()
        factor = z
    else:
        # No N x D copy and no N x intermediate projections. Keep global
        # even/odd assignment at tile boundaries, including a final odd row.
        covs = [p.new_zeros(d,d),p.new_zeros(d,d)]
        for sl in _chunks(n,size):
            tile = _rows(x, indices, sl).float()*coeff[sl,None]
            for j in range(2):
                part = tile[(j-sl.start)%2::2]
                if len(part):
                    covs[j].addmm_(part.T,part)
        del part, tile
        # Project the off-diagonal remainder. This is algebraically the
        # same as subtracting (G * diag(C_half)) G.T after projection.
        halves = []
        for j, cov in enumerate(covs):
            off = cov.clone()
            off.diagonal().zero_()
            halves.append(((gq@off)@gq.T)/mass[j].clamp_min(1.e-20))
        combined = covs[0].add_(covs[1])
        del cov, off, covs
        std = combined.diagonal().clamp_min(0.).sqrt()
        factor = _symmetric_root(combined)
    # If one half has no router mass its residual is zero, hence rho=0.
    return std, factor, .25*_repeatability(*halves)


def _normalize(prior, trace):
    # Scale all three moments in the same units, preserving the joint cosine.
    h, c, ff = prior
    ratio = trace/h.trace().clamp_min(1.e-20)
    return h*ratio, c*ratio, ff*ratio


def _input_prior(gq, uq, gf, uf, std, factor, rho, trace):
    h, c, ff = _normalize(_prior(gq*std,uq*std,gf*std,uf*std,with_trace=True),trace)
    if factor is not None:
        other = _prior(gq@factor,uq@factor,gf@factor,uf@factor,with_trace=True)
        h1, c1, ff1 = _normalize(other,trace)
        h.lerp_(h1,rho)
        c.lerp_(c1,rho)
        ff.lerp_(ff1,rho)
    return h,c,ff


def _de_wiener(qq, fq, ff):
    # Same cosine clamp and orientation as _regularize_hessian_pair.
    denom = (ff.clamp_min(1.e-12)*qq.trace()).clamp_min(1.e-12).sqrt()
    return fq / (fq.trace()/denom).clamp(.65,1.)


def _statistics(xq, aq, af, probs, gq, uq, gf, uf, scale, beta, *,
                adaptive=True, mass=8192., ridge=.10, prior_beta=None, clip=4., gamma=1.,
                dewiener=True, indices=None):
    n = len(aq) if indices is None else len(indices)
    if n < 2 or af is None or beta <= 0:
        raise ValueError("Need paired teacher inputs and at least two routes")
    if mass < 0 or ridge < 0 or (prior_beta is not None and not 0 <= prior_beta <= 1):
        raise ValueError("Invalid prior strength, damping or beta")
    p = _weights(aq, probs, gamma, clip, indices)
    qq, fq, ff = _moments(aq, af, p, indices)
    if dewiener:
        fq = _de_wiener(qq,fq,ff)
    if mass:
        gq, uq, gf, uf = gq.float(), uq.float(), gf.float(), uf.float()
        if scale is not None:
            uf = uf * scale[:,None]  # Wu only. The builder already scaled af and Wd.
        std, factor, rho = _input_geometry(xq,p,gq,indices=indices,adaptive=adaptive)
        h0,c0,ff0 = _input_prior(gq,uq,gf,uf,std,factor,rho,qq.trace())
        if dewiener:
            c0 = _de_wiener(h0,c0,ff0)
        neff = p.square().sum().clamp_min(1.e-20).reciprocal()
        t = neff/(neff+mass)
        pb = beta if prior_beta is None else prior_beta
        h = qq*t + h0*(1.-t)
        cross = (beta*t)*(fq-qq) + (pb*(1.-t))*(c0-h0)
    else:
        # Pure empirical control. Same weights, normalization and damping.
        h, cross = qq, beta*(fq-qq)
    h = .5*(h+h.T)
    h.diagonal().add_((ridge*h.diagonal().mean()).clamp_min(1.e-8))
    return h, h.diagonal().clamp_min(1.e-10), h+cross

def _fallback(message, baseline):
    # Called only after the exception frame (and temporary buffers) unwinds.
    torch.cuda.empty_cache()
    warnings.warn(message, RuntimeWarning, stacklevel=3)
    return baseline


@torch.no_grad()
def statistics(xq, aq, af, probs, gq, uq, gf, uf, scale, beta, *,
               adaptive=True, mass=8192., ridge=.10, prior_beta=None, clip=4., gamma=1.,
               dewiener=True, indices=None, baseline=None):
    """Optional prior. CUDA OOM returns the supplied baseline, or None without one.

    Both empirical and prior targets default to De-Wiener with the same beta.
    The analytic component is still a zero-mean, shared-input surrogate. Only
    the paired empirical F^T Q directly observes upstream drift.
    """
    try:
        prior = torch.get_float32_matmul_precision()
        change = xq.is_cuda and prior != "highest"
        try:
            if change:
                torch.set_float32_matmul_precision("highest")
            with torch.autocast(xq.device.type, enabled=False):
                return _statistics(xq,aq,af,probs,gq,uq,gf,uf,scale,beta,adaptive=adaptive,
                                   mass=mass,ridge=ridge,prior_beta=prior_beta,clip=clip,
                                   gamma=gamma,dewiener=dewiener,indices=indices)
        finally:
            if change:
                torch.set_float32_matmul_precision(prior)
    except torch.cuda.OutOfMemoryError:
        pass
    except torch.linalg.LinAlgError:
        warnings.warn("Down covariance factorization failed. Retaining reference.", RuntimeWarning)
        return baseline
    return _fallback("CUDA OOM during down statistics. Retaining reference.",baseline)


def matched_stats(aq, af, prob, beta, opts, regularize, *, gamma=1., ridge=.10,
                  clip=4., indices=None, original=None):
    """Reference shrinkage and De-Wiener, changing only the requested knobs."""
    p = _weights(aq,prob,gamma,clip,indices)
    qq, fq, ff = _moments(aq,af,p,indices,original)
    ess = p.square().sum().clamp_min(1.e-20).reciprocal()
    shrink = max(opts["alpha_off_dn"],256./(256.+float(ess)))
    return regularize(qq,fq,ff,1,shrink,ridge,beta)


def _votes(err_a, err_b, norm_a, norm_b, norm_ref, prob):
    def metrics(err, norm):
        routed = err*prob.float().square()
        tail = routed.topk(max(1,math.ceil(.1*len(err)))).values.mean()
        # Penalize both attenuation and amplification of routed output RMS.
        rms_gap = ((norm@prob.float().square()).sqrt() -
                   (norm_ref@prob.float().square()).sqrt()).abs()
        return torch.stack((routed.mean(),err.mean(),tail,rms_gap))
    old,new = metrics(err_a,norm_a),metrics(err_b,norm_b)
    finite = torch.isfinite(old).all() & torch.isfinite(new).all()
    return (finite & (new[0]<.99*old[0]) & (new[1]<=old[1]) &
            (new[2]<=1.02*old[2]) & (new[3]<=old[3]))


def _valid_metrics(student, reference, baseline, candidate):
    def score(w):
        y = student.float() @ w.bfloat16().float().T
        return (y-reference).square().mean(1), y.square().mean(1)
    a,na = score(baseline)
    b,nb = score(candidate)
    return a,b,na,nb,reference.square().mean(1)


def validation_votes(student, reference, baseline, candidate, prob):
    """No local MSE win can override a worse routed RMS gap."""
    return _votes(*_valid_metrics(student,reference,baseline,candidate), prob)


def _probe_votes(aq, teacher_activation, down_rows, old, new, p, val):
    # Reduce each validation tile immediately. Only five scalars per token
    # survive to the global top-decile and RMS calculations.
    tiles = []
    for sl in _chunks(len(val)):
        ids = val[sl]
        if isinstance(teacher_activation, tuple):
            gf, uf = teacher_activation
            a = gf.index_select(0,ids)*uf.index_select(0,ids)
        else:
            a = teacher_activation.index_select(0,ids)
        target = a.float() @ down_rows.T
        tiles.append(_valid_metrics(aq.index_select(0,ids),target,old,new))
    return _votes(*(torch.cat(v) for v in zip(*tiles)),p[val])


def _select_stats(eng, fmt, w, x, aq, af, prob, token_ids, gate, up, teacher, scale,
                  baseline, beta, opts, sweeps, original_moments, regularize,
                  teacher_activation, down_original):
    method = opts.get("down_method","reference")
    if method == "reference" or af is None or beta<=0 or len(aq)<64:
        return baseline
    if method not in ("hermite","guarded","matched"):
        raise ValueError(f"Unsupported down method {method}")
    if fmt not in {"IQ2_XXS","IQ2_XS","IQ2_S","IQ3_XXS","IQ3_S"}:
        return baseline
    p = prob.to(aq.device,dtype=torch.float32)
    # Keep experimental controls separate from the production router and ridge.
    knobs = dict(gamma=opts.get("down_gamma",1.), ridge=opts.get("down_ridge",.10),
                 clip=opts.get("down_clip",4.))
    if method == "matched":
        return matched_stats(aq,af,p,beta,opts,regularize,original=original_moments,**knobs)
    gf, uf = teacher.chunk(2,0)

    def candidate(indices=None):
        return statistics(x,aq,af,p,gate,up,gf,uf,scale,beta,baseline=baseline,indices=indices,
                          prior_beta=opts.get("down_prior_beta"),
                          dewiener=opts.get("down_dewiener",True),**knobs)

    def valid(stat):
        return stat is not baseline and bool(torch.stack([torch.isfinite(t).all() for t in stat]).all())

    if method=="guarded":
        idx = token_ids.to(aq.device).argsort()
        n = max(16,len(idx)//5)
        train, val = idx[:-n],idx[-n:]
        if not bool((p[train].sum()>0) & (p[val].sum()>0)):
            return baseline
        old = matched_stats(aq,af,p,beta,opts,regularize,indices=train,original=original_moments,
                            gamma=opts["router_gamma"],ridge=opts["percdamp_dn"],clip=0.)
        new = candidate(train)
        if not valid(new):
            return baseline
        stride = max(1,len(w)//64)
        rows = slice(stride//2,None,stride)
        z = w[rows].float().contiguous()
        def probe(stat):
            h,d,t = stat
            _,dec = eng.quantize_cd_vp(fmt,z,h,d,sweeps=sweeps,HW_target=z@t,
                                       h_cache=eng.prepare_projection_cache(h,(fmt,)))
            return dec
        if not bool(_probe_votes(aq,teacher_activation,down_original[rows].float(),
                                 probe(old),probe(new),p,val)):
            return baseline
        del old, new
    final = candidate()
    return final if valid(final) else baseline


@torch.no_grad()
def select_stats(eng, fmt, w, x, aq, af, prob, token_ids, gate, up, teacher, scale,
                 baseline, beta, opts, sweeps, original_moments, regularize,
                 teacher_activation, down_original):
    """All optional work, including the probe fits, can fall back to the incumbent."""
    try:
        return _select_stats(eng,fmt,w,x,aq,af,prob,token_ids,gate,up,teacher,scale,
                             baseline,beta,opts,sweeps,original_moments,regularize,
                             teacher_activation,down_original)
    except torch.cuda.OutOfMemoryError:
        pass
    return _fallback("CUDA OOM in optional down estimator or probes. Retaining reference.",baseline)
