"""Mamba-3 MIMO varlen backward on Blackwell: chunk-parallel over 32-token sub-blocks, tcgen05 kernels (bwd_tc.cu).

  prep    (Triton) per (sub-block, head): l (inclusive local cumsum of ADT), f, gamma; the sub-block total
  local   (CUDA)   Sloc = khat^T (PsiV exp(l_end - l) f), dloc = qhat^T (dO exp(l))                 (bf16 N x P)
  scan    (Triton) h_b (state entering b) and D_b (gradient of the state leaving b), bf16: a two-level scan
                   (groups of 32 sub-blocks), segmented at the sequence boundaries, in both directions
  main    (CUDA)   per sub-block, the heads in turn, both sides on the same operands: dq / dk (summed over the
                   heads), dv, dz, the phase gradient, decay row sums, dgamma, dfactor, and the
                   per-head bias / mimo / D gradients
  finish  (Triton) dADT = local reverse cumsum + <h_{b+1}, D_b> (from the main kernel: no sequence-long cumsum);
                   and the dt / trap gradients (the math of bwd_dtrap_ddt_kernel_varlen, fused).
See bwd_tc.cu for the math. States are stored per 32-token sub-block in bf16 (TileLang: per 16-token chunk).
"""

import os

import torch
import triton
import triton.language as tl

from mamba_ssm.ops.cuda.mamba3.sm100.common import N, NQ, P, R, build, chunk_layout
from mamba_ssm.ops.cuda.mamba3.sm100.fwd_tc import _snake

C = 32  # tokens per sub-block


@triton.jit
def _prep_kernel(ADT, DT, TRAP, CH_START, CH_LEN, CH_SEND, ELL, FF, GAM, TOT, S, H, C: tl.constexpr):
    c = tl.program_id(0)
    h = tl.program_id(1)
    cs = tl.load(CH_START + c)
    cl = tl.load(CH_LEN + c)
    send = tl.load(CH_SEND + c)
    i = tl.arange(0, C)
    tm = i < cl
    t = cs + i
    off = h * S + t
    adt = tl.load(ADT + off, mask=tm, other=0.0)
    dtv = tl.load(DT + off, mask=tm, other=0.0)
    trv = tl.load(TRAP + off, mask=tm, other=0.0).to(tl.float32)
    nm = tm & (t + 1 < send)
    dtn = tl.load(DT + off + 1, mask=nm, other=0.0)
    trn = tl.load(TRAP + off + 1, mask=nm, other=0.0).to(tl.float32)
    gam = dtv * tl.sigmoid(trv)
    tl.store(ELL + off, tl.cumsum(adt, axis=0), mask=tm)
    tl.store(FF + off, gam + dtn * tl.sigmoid(-trn), mask=tm)
    tl.store(GAM + off, gam, mask=tm)
    tl.store(TOT + c * H + h, tl.sum(adt, axis=0))


GS = 32  # sub-blocks per group of the two-level state scan (16: the sequential group pass is twice longer)


@triton.jit
def _scan_coef(TOT, FIRST, LAST, H, NB, h, j, REV: tl.constexpr):
    """Recurrence x_j = m_j x_{j-1} + u_j along the scan order (forward: j = sub-block, x = state entering it;
    reverse: j = NB - 1 - sub-block, x = gradient of the state leaving it). Returns (m_j, source sub-block of u_j or
    -1): a sequence boundary resets the state (m = 0, no source)."""
    if REV:
        b = NB - 1 - j
        cut = tl.load(LAST + b) != 0
        m = tl.where(cut, 0.0, tl.exp(tl.load(TOT + (b + 1) * H + h, mask=~cut, other=0.0)))
        return m, tl.where(cut, -1, b + 1)
    else:
        b = j
        cut = tl.load(FIRST + b) != 0
        m = tl.where(cut, 0.0, tl.exp(tl.load(TOT + (b - 1) * H + h, mask=~cut, other=0.0)))
        return m, tl.where(cut, -1, b - 1)


@triton.jit
def _scan_a(LOC, TOT, FIRST, LAST, GT, GA, H, NB, NG, N: tl.constexpr, P: tl.constexpr, NBR: tl.constexpr,
            GS: tl.constexpr, REV: tl.constexpr):
    """Per group: the affine map x_out = A x_in + T over its GS steps (T from a local scan starting at zero)."""
    h = tl.program_id(0)
    g = tl.program_id(1)
    nb = tl.program_id(2)
    o = (nb * NBR + tl.arange(0, NBR))[:, None] * P + tl.arange(0, P)[None, :]
    x = tl.zeros([NBR, P], dtype=tl.float32)
    A = 1.0
    for i in tl.range(0, GS, num_stages=3):
        j = g * GS + i
        if j < NB:
            m, src = _scan_coef(TOT, FIRST, LAST, H, NB, h, j, REV)
            u = tl.load(LOC + (tl.maximum(src, 0) * H + h).to(tl.int64) * N * P + o, mask=(src >= 0) & (o >= 0), other=0.0).to(tl.float32)
            x = m * x + u
            A = A * m
    tl.store(GT + ((g * H + h) * N * P + o).to(tl.int64), x)
    if nb == 0:
        tl.store(GA + g * H + h, A)


@triton.jit
def _scan_b(GT, GA, CIN, H, NG, N: tl.constexpr, P: tl.constexpr, NBR: tl.constexpr):
    """Sequential over the groups: CIN[g] = x entering group g."""
    h = tl.program_id(0)
    nb = tl.program_id(1)
    o = (nb * NBR + tl.arange(0, NBR))[:, None] * P + tl.arange(0, P)[None, :]
    c = tl.zeros([NBR, P], dtype=tl.float32)
    for g in tl.range(0, NG, num_stages=4):
        off = ((g * H + h) * N * P + o).to(tl.int64)
        tl.store(CIN + off, c)
        c = tl.load(GA + g * H + h) * c + tl.load(GT + off)


@triton.jit
def _scan_c(LOC, TOT, FIRST, LAST, CIN, OUT, H, NB, N: tl.constexpr, P: tl.constexpr, NBR: tl.constexpr,
            GS: tl.constexpr, REV: tl.constexpr):
    """Within each group from its entering value: OUT[sub-block] (bf16) = x."""
    h = tl.program_id(0)
    g = tl.program_id(1)
    nb = tl.program_id(2)
    o = (nb * NBR + tl.arange(0, NBR))[:, None] * P + tl.arange(0, P)[None, :]
    x = tl.load(CIN + ((g * H + h) * N * P + o).to(tl.int64))
    for i in tl.range(0, GS, num_stages=3):
        j = g * GS + i
        if j < NB:
            m, src = _scan_coef(TOT, FIRST, LAST, H, NB, h, j, REV)
            u = tl.load(LOC + (tl.maximum(src, 0) * H + h).to(tl.int64) * N * P + o, mask=(src >= 0) & (o >= 0), other=0.0).to(tl.float32)
            x = m * x + u
            b = (NB - 1 - j) if REV else j
            tl.store(OUT + (b * H + h).to(tl.int64) * N * P + o, x.to(tl.bfloat16))


@triton.jit
def _scan_fused(LOC, TOT, FIRST, LAST, OUT, INC, FLAG, H, NB, NG, NBLK, N: tl.constexpr, P: tl.constexpr,
                NBR: tl.constexpr, GS: tl.constexpr, REV: tl.constexpr):
    """One pass of the two-level scan (chained, deterministic): program (chain c = (h, row block), group g) scans its
    GS sub-blocks from zero (affine map A, T), waits for the value leaving group g - 1 of its chain (INC, published
    with a release flag), publishes its own (A x_in + T: same arithmetic, same order as _scan_b) and re-scans its
    sub-blocks from x_in (their rows are still in L2), writing OUT. The groups are the slow grid dimension, so a
    program only waits for programs dispatched before it (forward progress) and the chains advance together."""
    c = tl.program_id(0)
    g = tl.program_id(1)
    h = c % H
    nb = c // H
    o = (nb * NBR + tl.arange(0, NBR))[:, None] * P + tl.arange(0, P)[None, :]
    x = tl.zeros([NBR, P], dtype=tl.float32)
    A = 1.0
    for i in tl.range(0, GS, num_stages=3):
        j = g * GS + i
        if j < NB:
            m, src = _scan_coef(TOT, FIRST, LAST, H, NB, h, j, REV)
            u = tl.load(LOC + (tl.maximum(src, 0) * H + h).to(tl.int64) * N * P + o, mask=(src >= 0) & (o >= 0), other=0.0).to(tl.float32)
            x = m * x + u
            A = A * m
    cin = tl.zeros([NBR, P], dtype=tl.float32)
    if g > 0:
        fprev = FLAG + (g - 1) * (H * NBLK) + c
        while tl.atomic_add(fprev, 0, sem="acquire") == 0:
            pass
        cin = tl.load(INC + ((g - 1) * (H * NBLK) + c).to(tl.int64) * NBR * P + o - nb * NBR * P, volatile=True)
    if g + 1 < NG:
        tl.store(INC + (g * (H * NBLK) + c).to(tl.int64) * NBR * P + o - nb * NBR * P, A * cin + x)
        tl.debug_barrier()
        tl.atomic_xchg(FLAG + g * (H * NBLK) + c, 1, sem="release")
    x = cin
    for i in tl.range(0, GS, num_stages=3):
        j = g * GS + i
        if j < NB:
            m, src = _scan_coef(TOT, FIRST, LAST, H, NB, h, j, REV)
            u = tl.load(LOC + (tl.maximum(src, 0) * H + h).to(tl.int64) * N * P + o, mask=(src >= 0) & (o >= 0), other=0.0).to(tl.float32)
            x = m * x + u
            b = (NB - 1 - j) if REV else j
            tl.store(OUT + (b * H + h).to(tl.int64) * N * P + o, x.to(tl.bfloat16))


_FUSED_SCAN = os.environ.get("M3_FUSED_SCAN", "1") != "0"
# M3_BWD_V2=1: the FUSED kernel of bwd_tc2.cu (masked tiles in shared memory, no kv-side GT / dPT products)
_BWD_V2 = os.environ.get("M3_BWD_V2", "0") == "1"
# M3_BWD_SS: the LOCAL kernel and the two HBM state scans replaced by the Split Sequence state sweeps (bwd_ss.cu):
# "1" always, "0" never, "auto" when the cost model says the sweeps are faster for the packing (few long sequences make
# them latency bound: every segment is walked sub-block by sub-block)
_BWD_SS = os.environ.get("M3_BWD_SS", "auto")
# M3_BWD_SS_SEG: segment length of the sweeps in sub-blocks ("auto": cost model; "0": whole sequences)
_SS_SEG = os.environ.get("M3_BWD_SS_SEG", "auto")
# M3_BWD_SS_SEED=1: the states sweep starts from the Split Sequence forward's segment-entering states (no summaries
# and no segment pass for that direction), when the forward's segments balance the sweep at least as well
_SS_SEED = os.environ.get("M3_BWD_SS_SEED", "1") == "1"
# cost model, GB300 (us / ms): sweep step of the busiest CTA (one sub-block of one item, two CTAs per SM), the fixed
# cost of a direction's summaries + segment pass, LOCAL + scans per 1000 sub-block-heads, prologue steps per item
_SS_STEP_US, _SS_PASS_MS, _OLD_MS_PER_KSBH, _SS_ITEM_STEPS = 2.9, 0.15, 4.21 / 98.928, 3
_SS_PLAN: dict = {}
_SEED_ITEMS: dict = {}


def _ss_grid(dev):
    return build("mamba3_bwd_ss", "bwd_ss.cu").ctas() * torch.cuda.get_device_properties(dev).multi_processor_count


@triton.jit
def _ss_pass_kernel(SUMM, DEC, STIN, SEQ_K0, SEQ_J, H, N: tl.constexpr, P: tl.constexpr, PB: tl.constexpr,
                    REV: tl.constexpr):
    """Segment state pass of the sweeps (one program per split sequence, head and P slice, serial over the
    sequence's segments k0 .. k0 + J - 1): H: in[k + 1] = exp(dec[k]) in[k] + summ[k]; D (REV): in[k - 1] =
    exp(dec[k]) in[k] + summ[k]; the first (H) / last (D) segment starts from zero."""
    h = tl.program_id(0)
    sq = tl.program_id(1)
    p0 = tl.program_id(2) * PB
    k0 = tl.load(SEQ_K0 + sq)
    J = tl.load(SEQ_J + sq)
    o = tl.arange(0, N)[:, None] * P + p0 + tl.arange(0, PB)[None, :]
    x = tl.zeros([N, PB], dtype=tl.float32)
    for i in range(0, J - 1):
        k = (k0 + J - 1 - i) if REV else (k0 + i)
        kn = (k - 1) if REV else (k + 1)
        x = tl.exp(tl.load(DEC + k * H + h)) * x + tl.load(SUMM + (k * H + h).to(tl.int64) * N * P + o)
        tl.store(STIN + (kn * H + h).to(tl.int64) * N * P + o, x)


def _ss_plan(meta, cu_list, H, dev):
    """Split Sequence plan of the state sweeps (cached per layout): every sequence cut into J equal segments of
    sub-blocks, the segment length from a cost model (stage-3 CTA load + stage-1 summary work, in sub-block units).
    Returns dict with the int32 item tables (stage 1 / 3, directions H / D), the segment tables of the pass, the
    busiest CTA's steps per direction (c_dir) and the modelled times of the sweeps (t_ss) and of LOCAL + scans."""
    import numpy as np
    key = (tuple(cu_list), H, str(dev), _SS_SEG)
    hit = _SS_PLAN.get(key)
    if hit is not None:
        return hit
    lens = np.diff(np.asarray(cu_list, dtype=np.int64))  # host layout (as chunk_layout's): no device sync
    nc = -(-lens // C)
    c0 = np.cumsum(nc) - nc
    G = _ss_grid(dev)

    def split(L):
        J = np.maximum(-(-nc // L), 1)
        lc = -(-nc // J)
        seq = np.repeat(np.arange(len(nc)), J)
        j = np.arange(len(seq)) - np.repeat(np.cumsum(J) - J, J)
        lo = c0[seq] + j * lc[seq]
        ln = np.minimum(lc[seq], c0[seq] + nc[seq] - lo)
        return seq, j, J[seq], lo, ln

    def maxload(sizes):
        if len(sizes) == 0:
            return 0.0
        grid = min(len(sizes), G)
        order, cta = _snake(sizes, grid)
        return np.bincount(cta, weights=sizes[order], minlength=grid).max()

    def cost(L):  # sub-block steps of the busiest CTA, stage 3 + stage 1 (summaries), plus a prologue per item
        seq, j, J, lo, ln = split(L)
        return maxload(np.repeat(ln + _SS_ITEM_STEPS, H)) + maxload(np.repeat(ln[j < J - 1] + _SS_ITEM_STEPS, H))

    if _SS_SEG == "auto":
        cands = [1 << i for i in range(4, int(nc.max()).bit_length() + 1)] + [int(nc.max())]
        L = min(cands, key=cost)
    elif _SS_SEG == "0":
        L = int(nc.max())
    else:
        L = max(1, int(_SS_SEG))
    seq, j, J, lo, ln = split(L)
    K = len(seq)
    hh = np.tile(np.arange(H), K)
    kk = np.repeat(np.arange(K), H)

    def table(sel, in_rows, out_rows, wr):
        k_, h_ = kk[sel], hh[sel]
        sizes = ln[k_]
        if len(sizes) == 0:
            return torch.zeros(0, 6, dtype=torch.int32, device=dev)
        order, _ = _snake(sizes, min(len(sizes), G))
        t = np.stack([lo[k_], ln[k_], h_, in_rows[k_], out_rows[k_], np.full(len(k_), wr)], axis=1)[order]
        return torch.from_numpy(t.astype(np.int32)).contiguous().to(dev)

    allk = np.ones(K * H, dtype=bool)
    nolast = (j < J - 1)[kk]
    nofirst = (j > 0)[kk]
    rows = np.arange(K)
    neg = np.full(K, -1)
    c_dir = cost(L)  # one direction (both have the same segment sizes)
    plan = dict(
        K=K, split=bool((J > 1).any()), c_dir=c_dir,
        t_ss=2 * (c_dir * _SS_STEP_US / 1000.0 + _SS_PASS_MS), t_old=int(nc.sum()) * H / 1000.0 * _OLD_MS_PER_KSBH,
        h1=table(nolast, neg, rows, 0), h3=table(allk, np.where(j > 0, rows, -1), neg, 1),
        d1=table(nofirst, neg, rows, 0), d3=table(allk, np.where(j < J - 1, rows, -1), neg, 1),
        # split sequences for the pass kernel: first segment row and segment count
        pk0=torch.from_numpy(rows[(j == 0) & (J > 1)].astype(np.int32)).to(dev),
        pJ=torch.from_numpy(J[(j == 0) & (J > 1)].astype(np.int32)).to(dev),
    )
    if len(_SS_PLAN) > 64:
        _SS_PLAN.clear()
    _SS_PLAN[key] = plan
    return plan


def _h_seed_plan(h_seed, cu_list, H, dev, c_dir=float("inf")):
    """States-sweep items from the forward's segments: (first sub-block, sub-block count, head, entering-state row or
    -1, -1, 1) snake-ordered, the entering states transposed to [K, H, N, P] and the busiest CTA's steps; None if
    that load exceeds c_dir (the sweeps' own plan, summaries included)."""
    import numpy as np
    host, st = h_seed
    key = (tuple(cu_list), H, str(dev), id(host))
    hit = _SEED_ITEMS.get(key)
    if hit is None:
        cu = np.asarray(cu_list, dtype=np.int64)
        nsb_seq = -(-np.diff(cu) // C)
        sb0 = np.cumsum(nsb_seq) - nsb_seq
        lo, hi = host["tok_lo"].astype(np.int64), host["tok_hi"].astype(np.int64)
        seq = np.searchsorted(cu, lo, side="right") - 1
        b_lo = sb0[seq] + (lo - cu[seq]) // C
        nsb = -(-(hi - cu[seq]) // C) - (lo - cu[seq]) // C
        in_row = np.where(host["first"], -1, np.cumsum(~host["first"]) - 1)
        K = len(lo)
        hh = np.tile(np.arange(H), K)
        kk = np.repeat(np.arange(K), H)
        sizes = nsb[kk]
        G = _ss_grid(dev)
        order, cta = _snake(sizes, min(len(sizes), G))
        t = np.stack([b_lo[kk], nsb[kk], hh, in_row[kk], np.full(K * H, -1), np.ones(K * H, np.int64)], 1)[order]
        cost = np.bincount(cta, weights=(sizes[order] + _SS_ITEM_STEPS), minlength=min(len(sizes), G)).max()
        hit = (torch.from_numpy(t.astype(np.int32)).contiguous().to(dev), cost)
        if len(_SEED_ITEMS) > 64:
            _SEED_ITEMS.clear()
        _SEED_ITEMS[key] = hit
    if hit[1] > c_dir:
        return None
    if st is None:
        st_t = torch.zeros(1, H, N, P, device=dev, dtype=torch.float32)
    else:
        st_t = st.transpose(-1, -2).contiguous()
    return hit[0], st_t, hit[1]


def _ss_states(ext_ss, plan, sw, xb, c1, c2, tail, tot, NB, H, out, rev):
    """One direction of the Split Sequence sweeps: stage 1 (segment summaries from zero, all segments but the last
    (H) / first (D) of a sequence), stage 2 (the segment pass, fp32), stage 3 (the sweep writing every sub-block's
    state, entering states loaded)."""
    dev = out.device
    run = ext_ss.sweep_d if rev else ext_ss.sweep_h
    K = plan["K"]
    st_in = torch.zeros(K if plan["split"] else 1, H, N, P, device=dev, dtype=torch.float32)
    if plan["split"]:
        summ = torch.empty(K, H, N, P, device=dev, dtype=torch.float32)
        dec = torch.empty(K, H, device=dev, dtype=torch.float32)  # segment log-decays, summed in the kernel
        run(*sw, xb, c1, c2, *tail, plan["d1" if rev else "h1"], st_in, summ, dec, out)
        ns = int(plan["pk0"].numel())
        PB = 16
        _ss_pass_kernel[(H, ns, P // PB)](summ, dec, st_in, plan["pk0"], plan["pJ"], H, N=N, P=P, PB=PB, REV=rev,
                                          num_warps=4)
    run(*sw, xb, c1, c2, *tail, plan["d3" if rev else "h3"], st_in, st_in, st_in, out)


_SCAN_NBR = int(os.environ.get("M3_SCAN_NBR", "32"))
_SCAN_NW = int(os.environ.get("M3_SCAN_NW", "4"))
_SCAN_GS = int(os.environ.get("M3_SCAN_GS", str(GS)))


def _state_scan(loc, tot, first, last, out, NB, H, rev):
    if _FUSED_SCAN:
        NG = triton.cdiv(NB, _SCAN_GS)
        NBR = _SCAN_NBR
        nblk = N // NBR
        inc = torch.empty(max(NG - 1, 1), H * nblk, NBR, P, device=loc.device, dtype=torch.float32)
        flag = torch.zeros(NG, H * nblk, device=loc.device, dtype=torch.int32)
        _scan_fused[(H * nblk, NG)](loc, tot, first, last, out, inc, flag, H, NB, NG, nblk, N=N, P=P, NBR=NBR,
                                    GS=_SCAN_GS, REV=rev, num_warps=_SCAN_NW)
        return
    _state_scan_2l(loc, tot, first, last, out, NB, H, rev)


def _state_scan_2l(loc, tot, first, last, out, NB, H, rev):
    NG = triton.cdiv(NB, GS)
    NBR = 16
    nblk = N // NBR
    dev = loc.device
    gt = torch.empty(NG, H, N, P, device=dev, dtype=torch.float32)
    ga = torch.empty(NG, H, device=dev, dtype=torch.float32)
    cin = torch.empty_like(gt)
    _scan_a[(H, NG, nblk)](loc, tot, first, last, gt, ga, H, NB, NG, N=N, P=P, NBR=NBR, GS=GS, REV=rev, num_warps=4)
    _scan_b[(H, nblk)](gt, ga, cin, H, NG, N=N, P=P, NBR=NBR, num_warps=4)
    _scan_c[(H, NG, nblk)](loc, tot, first, last, cin, out, H, NB, N=N, P=P, NBR=NBR, GS=GS, REV=rev, num_warps=4)


@triton.jit
def _finish_kernel(DLROW, DFAC, DGAM, FF, CROSS, NXT, FIRST, DT, TRAP, CH_START, CH_LEN, DADT, DDT, DTRAP, S, H,
                   C: tl.constexpr):
    """dADT = local reverse cumsum of dl + <h_{b+1}, D_b> (every pair of tokens straddling the sub-block end);
    ddt / dtrap from the trapezoid gradients (f_t = gamma_t + DT_{t+1} sigmoid(-trap_{t+1}), gamma = DT sigmoid(trap)):
    the math of bwd_dtrap_ddt_kernel_varlen."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    t0 = tl.load(CH_START + b)
    nv = tl.load(CH_LEN + b)
    nx = tl.load(NXT + b)
    i = tl.arange(0, C)
    tm = i < nv
    so = h * S + t0 + i
    dl = tl.load(DLROW + so, mask=tm, other=0.0) - tl.load(FF + so, mask=tm, other=0.0) * tl.load(DFAC + so, mask=tm, other=0.0)
    cross = tl.where(nx >= 0, tl.load(CROSS + b * H + h), 0.0)  # <h_{b+1}, D_b> from the main kernel
    tl.store(DADT + so, tl.cumsum(dl, axis=0, reverse=True) + cross, mask=tm)
    pm = tm & ((i > 0) | (tl.load(FIRST + b) == 0))  # token t - 1 in the same sequence
    dfp = tl.load(DFAC + so - 1, mask=pm, other=0.0)
    dg = tl.load(DFAC + so, mask=tm, other=0.0) + tl.load(DGAM + so, mask=tm, other=0.0)
    dtv = tl.load(DT + so, mask=tm, other=0.0)
    trv = tl.load(TRAP + so, mask=tm, other=0.0).to(tl.float32)
    sp, sm = tl.sigmoid(trv), tl.sigmoid(-trv)
    tl.store(DDT + so, sp * dg + sm * dfp, mask=tm)
    tl.store(DTRAP + so, ((dg - dfp) * dtv * sp * sm).to(DTRAP.dtype.element_ty), mask=tm)


_NEXT: dict = {}
_FLAGS: dict = {}


def _seq_flags(meta, NB, cu_list, dev):
    """int32 [NB] flags: first / last sub-block of its sequence."""
    key = (tuple(cu_list), str(dev))
    fl = _FLAGS.get(key)
    if fl is None:
        if len(_FLAGS) > 64:
            _FLAGS.clear()
        first = torch.zeros(NB, device=dev, dtype=torch.int32)
        last = torch.zeros(NB, device=dev, dtype=torch.int32)
        first[meta["seq_c0"].long()] = 1
        last[(meta["seq_c0"] + meta["seq_nc"] - 1).long()] = 1
        fl = _FLAGS[key] = (first, last)
    return fl


def _next_sb(meta, NB, cu_list, dev):
    key = (tuple(cu_list), str(dev))
    nxt = _NEXT.get(key)
    if nxt is None:
        if len(_NEXT) > 64:
            _NEXT.clear()
        nxt = torch.arange(1, NB + 1, device=dev, dtype=torch.int32)
        nxt[(meta["seq_c0"] + meta["seq_nc"] - 1).long()] = -1
        _NEXT[key] = nxt
    return nxt


def _sb_chunk(cu_list, ls, dev):
    """int32 [NB]: the ``ls``-token forward chunk of every sub-block (both layouts restart at the sequences)."""
    key = (tuple(cu_list), ls, str(dev))
    hit = _SBC.get(key)
    if hit is None:
        out, c0 = [], 0
        for a, b in zip(cu_list[:-1], cu_list[1:]):
            out += [c0 + (x - a) // ls for x in range(a, b, C)]
            c0 += -(-(b - a) // ls)
        if len(_SBC) > 64:
            _SBC.clear()
        hit = _SBC[key] = torch.tensor(out or [0], dtype=torch.int32).to(dev, non_blocking=True)
    return hit


_SBC: dict = {}


def bwd(dout, q, k, v, q_bias, k_bias, mimo_v, mimo_o, z, mimo_z, angles, adt, dt, trap, D, cu_list, cu_seqlens,
        ain=None, ain_chunk=256, h_seed=None, q16=None):
    """The TileLang backward's 15 outputs (dq, dk, dv, dADT, ddt, dtrap, dq_bias, dk_bias, dmimo_v, dmimo_z,
    dmimo_o, dangles_cumsum, dD, dz, None) for the reduceO + Z + D configuration. ``angles``: the angle cumsum
    [.., S, H, NQ], or with ``ain`` the phases relative to the ``ain_chunk``-token forward chunks (fwd_tc.fwd's thl,
    ain). ``h_seed`` = (segments, entering states) of the Split Sequence forward (fwd_tc._LAST_SEED): the states sweep
    can start from them. ``q16`` = (codes, scales): the forward's Q16 chunk states (M3_STATE_Q16, q16.py); the states
    are then recomputed from them at every forward chunk (straight-through estimator around the quantizer), on the
    LOCAL + scans path (the Split Sequence sweeps are not used with Q16)."""
    ext = build("mamba3_bwd_tc", "bwd_tc.cu")
    S, H = v.shape[1], v.shape[2]
    dev = v.device
    NB, meta = chunk_layout(cu_list, C, dev)
    f32 = dict(device=dev, dtype=torch.float32)
    fl = lambda t: t.float().contiguous()  # noqa: E731
    mv, mo, mz, Dp = map(fl, (mimo_v, mimo_o, mimo_z, D))
    qb, kb = q_bias.to(torch.bfloat16).contiguous(), k_bias.to(torch.bfloat16).contiguous()
    adt_, dt_ = adt.reshape(H, S).float().contiguous(), dt.reshape(H, S).float().contiguous()
    trap_ = trap.reshape(H, S).contiguous()
    ang = angles.contiguous().view(S, H, NQ)
    Q, K, V = q.contiguous().view(S, R, N), k.contiguous().view(S, R, N), v.view(S, H, P)
    Z, DO = z.contiguous().view(S, H, P), dout.contiguous().view(S, H, P)
    ell, ff, gam = (torch.empty(H, S, **f32) for _ in range(3))
    tot = torch.empty(NB, H, **f32)
    _prep_kernel[(NB, H)](adt_, dt_, trap_, meta["start"], meta["len"], meta["send"], ell, ff, gam, tot, S, H,
                          C=C, num_warps=1)
    if ain is None:
        ain_t, sbc = torch.zeros(1, H, NQ, **f32), torch.zeros(max(NB, 1), device=dev, dtype=torch.int32)
    else:
        ain_t, sbc = ain.contiguous(), _sb_chunk(cu_list, ain_chunk, dev)
    common = (Q, K, V, DO, Z, ang, qb, kb, mv, mo, mz, Dp, ell, ff, gam, tot, meta["start"], meta["len"], ain_t, sbc)
    first, last = _seq_flags(meta, NB, cu_list, dev)
    plan = _ss_plan(meta, cu_list, H, dev) if (_BWD_SS != "0" and q16 is None) else None
    hp = None
    use_ss = False
    if plan is not None:
        if h_seed is not None and _SS_SEED:
            hp = _h_seed_plan(h_seed, cu_list, H, dev, plan["c_dir"])
        # seeded: the states direction needs no summaries / segment pass
        t_ss = plan["t_ss"] if hp is None else (plan["c_dir"] + hp[2]) * _SS_STEP_US / 1000.0 + _SS_PASS_MS
        use_ss = _BWD_SS == "1" or t_ss < 0.95 * plan["t_old"]
    if use_ss:
        # Split Sequence state sweeps (bwd_ss.cu): per (segment, head), the running state in tensor memory
        ext_ss = build("mamba3_bwd_ss", "bwd_ss.cu")
        hs = torch.empty(NB, H, N, P, device=dev, dtype=torch.bfloat16)
        ds = torch.empty_like(hs)
        sw = (Q, K, V, DO, Z, ang)
        tail = (ell, ff, tot, meta["start"], meta["len"], ain_t, sbc)
        if hp is not None:  # the forward's segments and entering states: no summaries, no pass for the states
            items, st, _ = hp
            ext_ss.sweep_h(*sw, kb, mv, mv, *tail, items, st, st, st[:1, 0, 0], hs)
        else:
            _ss_states(ext_ss, plan, sw, kb, mv, mv, tail, tot, NB, H, hs, rev=False)
        _ss_states(ext_ss, plan, sw, qb, mo, mz, tail, tot, NB, H, ds, rev=True)
    else:
        sloc = torch.empty(NB, H, N, P, device=dev, dtype=torch.bfloat16)
        dloc = torch.empty_like(sloc)
        ext.local(*common, sloc, dloc, NB)
        hs = torch.empty(NB, H, N, P, device=dev, dtype=torch.bfloat16)
        ds = torch.empty_like(hs)
        if q16 is not None:
            from mamba_ssm.ops.cuda.mamba3.sm100 import q16 as _q16
            _q16.bwd_states(q16[0], q16[1], sloc, tot, cu_list, ain_chunk, C, hs, H)
        else:
            _state_scan(sloc, tot, first, last, hs, NB, H, rev=False)
        _state_scan(dloc, tot, first, last, ds, NB, H, rev=True)
        del sloc, dloc
    grid = ext.grid(NB)
    nacc = ext.nacc()
    acc_q = torch.zeros(grid, H, nacc, **f32)
    acc_kv = torch.zeros(grid, H, nacc, **f32)
    dq = torch.empty(1, S, R, 1, N, device=dev, dtype=q.dtype)
    dk = torch.empty(1, S, R, 1, N, device=dev, dtype=k.dtype)
    dz, dv = torch.empty_like(v), torch.empty_like(v)
    dang = torch.empty(1, S, H, NQ, **f32)  # phase gradient, written by the main kernel
    dlrow, dgam, dfac = (torch.empty(1, H, S, **f32) for _ in range(3))
    cross = torch.empty(NB, H, **f32)
    ext_main = (build("mamba3_bwd_tc2", "bwd_tc2.cu") or ext) if _BWD_V2 else ext  # V2 build failure: V1 kernel
    ext_main.main(*common, hs, ds, dq, dk, dz.view(S, H, P), dv.view(S, H, P), dang, dlrow, dgam, dfac, acc_q, acc_kv,
                  cross, NB)
    del hs, ds
    dadt = torch.empty(1, H, S, **f32)
    ddt = torch.empty(1, H, S, device=dev, dtype=dt.dtype)
    dtrap = torch.empty(1, H, S, device=dev, dtype=trap.dtype)
    _finish_kernel[(NB, H)](dlrow, dfac, dgam, ff, cross, _next_sb(meta, NB, cu_list, dev), first, dt_, trap_,
                            meta["start"], meta["len"], dadt, ddt, dtrap, S, H, C=C, num_warps=1)
    aq, akv = acc_q.sum(0), acc_kv.sum(0)
    RN, RP = R * N, R * P
    dqb, dkb = aq[:, :RN].view(H, R, N), akv[:, :RN].view(H, R, N)
    dmo, dmz = aq[:, RN:RN + RP].view(H, R, P), aq[:, RN + RP:RN + 2 * RP].view(H, R, P)
    dmv, dD = akv[:, RN:RN + RP].view(H, R, P), akv[:, RN + 2 * RP]
    return (dq, dk, dv, dadt, ddt, dtrap, dqb, dkb, dmv, dmz, dmo, dang, dD, dz, None)
