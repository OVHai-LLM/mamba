"""Mamba-3 MIMO varlen forward on Blackwell: the tcgen05 prefill kernels of the vLLM Olala engine (scan_tc.cu).

Pipeline over 256-token chunks (a chunk never straddles a sequence):
  prep        (Triton) per (chunk, head): dacs = chunk-local cumsum of ADT and its total, the trapezoid scales
              gam = DT sigmoid(trap), ts = gam + DT_next sigmoid(-trap_next), the 32-token group cumsums of ADT
              (da_cs / da_cs_rev, clipped <= 0) used for the token masks, and the rotary phases relative to the
              chunk start (thl, from the raw angles: cumsum of tanh(angle) pi DT, 32-token groups wrapped mod 2 pi)
              with the chunk's total (asum): fp32 phases stay small, no sequence-long angle cumsum.
  chunk_state (tcgen05) the state every chunk produces from zero, in its local rotary frame.
  state_pass  (Triton) the state entering every chunk and the chunk's entering phase ain (mod 2 pi), one
              sequential walk per sequence and head.
  scan        (tcgen05) the outputs, 32-token sub-blocks carrying the state in tensor memory.
Same math as the TileLang kernel; the differences are fp32 roundings (states in fp32, chunk-local phases).
"""

import math
import os

import numpy as np
import torch
import triton
import triton.language as tl

from mamba_ssm.ops.cuda.mamba3.sm100.common import N, NQ, P, R, build, chunk_layout, config_ok
from mamba_ssm.ops.cuda.mamba3.sm100.q16 import _q16_half

LS = 256  # tokens per chunk of the tcgen05 kernels
G32 = 32  # tokens per sub-block (the token-mask cumsums are 32-token group sums)
TWO_PI = 2.0 * math.pi


@triton.jit
def _wrap(x):
    return x - 6.283185307179586 * tl.floor(x * 0.15915494309189535)


@triton.jit
def _prep_kernel(ADT, DT, TRAP, ANG, CH_START, CH_LEN, CH_SEND,
                 DACS, TS, GAM, DTOT, DCS32, DCSR32, THL, ASUM, S, H, s_ang_t, s_ang_h,
                 LS: tl.constexpr, G: tl.constexpr, NQ: tl.constexpr):
    c = tl.program_id(0)
    h = tl.program_id(1)
    cs = tl.load(CH_START + c)
    cl = tl.load(CH_LEN + c)
    send = tl.load(CH_SEND + c)
    i = tl.arange(0, LS)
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
    tl.store(DACS + off, tl.cumsum(adt, axis=0), mask=tm)
    a2 = tl.reshape(adt, (LS // G, G))
    cs2 = tl.cumsum(a2, axis=1)
    rev2 = tl.cumsum(a2, axis=1, reverse=True) - a2
    tl.store(DCS32 + off, tl.reshape(tl.minimum(cs2, 0.0), (LS,)), mask=tm)
    tl.store(DCSR32 + off, tl.reshape(tl.minimum(rev2, 0.0), (LS,)), mask=tm)
    tl.store(TS + off, gam + dtn * tl.sigmoid(-trn), mask=tm)
    tl.store(GAM + off, gam, mask=tm)
    tl.store(DTOT + c * H + h, tl.sum(adt, axis=0))
    # phases: cumsum of tanh(angle) pi DT (as angle_dt) over 32-token groups, the carry wrapped mod 2 pi
    nq = tl.arange(0, NQ)
    ig = tl.arange(0, G)
    carry = tl.zeros([NQ], dtype=tl.float32)
    for g in tl.static_range(LS // G):
        tg = cs + g * G + ig
        mg = (g * G + ig) < cl
        a = tl.load(ANG + tg[:, None].to(tl.int64) * s_ang_t + h * s_ang_h + nq[None, :], mask=mg[:, None], other=0.0)
        dg = tl.load(DT + h * S + tg, mask=mg, other=0.0)
        inc = (tl.sigmoid(2.0 * a) * 2.0 - 1.0) * 3.141592653589793 * dg[:, None]
        tl.store(THL + (tg[:, None] * H + h) * NQ + nq[None, :], _wrap(tl.cumsum(inc, axis=0) + carry[None, :]),
                 mask=mg[:, None])
        carry = _wrap(carry + tl.sum(inc, axis=0))
    tl.store(ASUM + (c * H + h) * NQ + nq, carry)


@triton.jit
def _state_pass_kernel(SLOC, DTOT, ASUM, AIN, SEQ_C0, SEQ_NC, SINT, H,
                       N: tl.constexpr, P: tl.constexpr, NQ: tl.constexpr, PB: tl.constexpr):
    """SinT[c] (P x N, fp32) = state entering chunk c; Sloc[c] (N x P) in the chunk's local rotary frame;
    AIN[c] = phase entering chunk c (mod 2 pi, carried from the chunk totals ASUM)."""
    h = tl.program_id(0)
    s = tl.program_id(1)
    p0 = tl.program_id(2) * PB
    c0 = tl.load(SEQ_C0 + s)
    nc = tl.load(SEQ_NC + s)
    nq = tl.arange(0, NQ)
    p = p0 + tl.arange(0, PB)
    st0 = tl.zeros([NQ, PB], dtype=tl.float32)
    st1 = tl.zeros([NQ, PB], dtype=tl.float32)
    st2 = tl.zeros([NQ, PB], dtype=tl.float32)
    st3 = tl.zeros([NQ, PB], dtype=tl.float32)
    th = tl.zeros([NQ], dtype=tl.float32)
    for j in tl.range(0, nc, num_stages=4):
        c = c0 + j
        ob = SINT + (c * H + h).to(tl.int64) * N * P
        tl.store(ob + p[None, :] * N + nq[:, None], st0)
        tl.store(ob + p[None, :] * N + NQ + nq[:, None], st1)
        tl.store(ob + p[None, :] * N + 2 * NQ + nq[:, None], st2)
        tl.store(ob + p[None, :] * N + 3 * NQ + nq[:, None], st3)
        lb = SLOC + (c * H + h).to(tl.int64) * N * P
        l0 = tl.load(lb + nq[:, None] * P + p[None, :])
        l1 = tl.load(lb + (NQ + nq[:, None]) * P + p[None, :])
        l2 = tl.load(lb + (2 * NQ + nq[:, None]) * P + p[None, :])
        l3 = tl.load(lb + (3 * NQ + nq[:, None]) * P + p[None, :])
        if p0 == 0:
            tl.store(AIN + (c * H + h) * NQ + nq, th)
        cr = tl.cos(th)[:, None]
        sr = tl.sin(th)[:, None]
        dec = tl.exp(tl.load(DTOT + c * H + h))
        st0 = dec * st0 + (cr * l0 - sr * l2)
        st2 = dec * st2 + (sr * l0 + cr * l2)
        st1 = dec * st1 + l1
        st3 = dec * st3 + l3
        th = _wrap(th + tl.load(ASUM + (c * H + h) * NQ + nq))


@triton.jit
def _state_pass_q16_kernel(SLOC, DTOT, ASUM, AIN, SEQ_C0, SEQ_NC, SINT, CODES, SCALES, PRE, H,
                           N: tl.constexpr, P: tl.constexpr, NQ: tl.constexpr, PB: tl.constexpr,
                           SAVE_PRE: tl.constexpr):
    """_state_pass_kernel with the carried state Q16-encoded at every chunk entrance (q16.py): CODES / SCALES get the
    Q16 state entering chunk c, SINT[c] its decoded value, which is also what the recurrence carries on.
    SAVE_PRE (tests): PRE[c] = the state before quantization."""
    h = tl.program_id(0)
    s = tl.program_id(1)
    p0 = tl.program_id(2) * PB
    c0 = tl.load(SEQ_C0 + s)
    nc = tl.load(SEQ_NC + s)
    nq = tl.arange(0, NQ)
    p = p0 + tl.arange(0, PB)
    st0 = tl.zeros([NQ, PB], dtype=tl.float32)
    st1 = tl.zeros([NQ, PB], dtype=tl.float32)
    st2 = tl.zeros([NQ, PB], dtype=tl.float32)
    st3 = tl.zeros([NQ, PB], dtype=tl.float32)
    th = tl.zeros([NQ], dtype=tl.float32)
    for j in tl.range(0, nc, num_stages=4):
        c = c0 + j
        cb = (c * H + h).to(tl.int64)
        ob = SINT + cb * N * P
        if SAVE_PRE:
            pb = PRE + cb * N * P
            tl.store(pb + p[None, :] * N + nq[:, None], st0)
            tl.store(pb + p[None, :] * N + NQ + nq[:, None], st1)
            tl.store(pb + p[None, :] * N + 2 * NQ + nq[:, None], st2)
            tl.store(pb + p[None, :] * N + 3 * NQ + nq[:, None], st3)
        st0, st1, u0, u1, sc0 = _q16_half(st0, st1, PB)
        st2, st3, u2, u3, sc1 = _q16_half(st2, st3, PB)
        qb = CODES + cb * N * P
        tl.store(qb + p[None, :] * N + nq[:, None], u0)
        tl.store(qb + p[None, :] * N + NQ + nq[:, None], u1)
        tl.store(qb + p[None, :] * N + 2 * NQ + nq[:, None], u2)
        tl.store(qb + p[None, :] * N + 3 * NQ + nq[:, None], u3)
        tl.store(SCALES + (cb * P + p) * 2, sc0)
        tl.store(SCALES + (cb * P + p) * 2 + 1, sc1)
        tl.store(ob + p[None, :] * N + nq[:, None], st0)
        tl.store(ob + p[None, :] * N + NQ + nq[:, None], st1)
        tl.store(ob + p[None, :] * N + 2 * NQ + nq[:, None], st2)
        tl.store(ob + p[None, :] * N + 3 * NQ + nq[:, None], st3)
        lb = SLOC + cb * N * P
        l0 = tl.load(lb + nq[:, None] * P + p[None, :])
        l1 = tl.load(lb + (NQ + nq[:, None]) * P + p[None, :])
        l2 = tl.load(lb + (2 * NQ + nq[:, None]) * P + p[None, :])
        l3 = tl.load(lb + (3 * NQ + nq[:, None]) * P + p[None, :])
        if p0 == 0:
            tl.store(AIN + (c * H + h) * NQ + nq, th)
        cr = tl.cos(th)[:, None]
        sr = tl.sin(th)[:, None]
        dec = tl.exp(tl.load(DTOT + c * H + h))
        st0 = dec * st0 + (cr * l0 - sr * l2)
        st2 = dec * st2 + (sr * l0 + cr * l2)
        st1 = dec * st1 + l1
        st3 = dec * st3 + l3
        th = _wrap(th + tl.load(ASUM + (c * H + h) * NQ + nq))


def prep(adt, dt, trap, angles, NC, meta, S, H, ls=LS):
    """The per-chunk prep tensors (see the module docstring); ``angles`` are the raw angles [.., S, H, NQ] (unit
    stride over NQ; any token / head strides, e.g. 0 for angles broadcast over the heads)."""
    assert angles.stride(-1) == 1 and angles.shape[-3:] == (S, H, NQ)
    dev = adt.device
    f32 = dict(device=dev, dtype=torch.float32)
    x = dict(dacs=torch.empty(H, S, **f32), ts=torch.empty(H, S, **f32), gam=torch.empty(H, S, **f32),
             dtot=torch.empty(NC, H, **f32), dcs32=torch.empty(H, S, **f32), dcsr32=torch.empty(H, S, **f32),
             thl=torch.empty(S, H, NQ, **f32), asum=torch.empty(NC, H, NQ, **f32), ain=torch.empty(NC, H, NQ, **f32))
    _prep_kernel[(NC, H)](adt, dt, trap, angles, meta["start"], meta["len"], meta["send"],
                          x["dacs"], x["ts"], x["gam"], x["dtot"], x["dcs32"], x["dcsr32"], x["thl"], x["asum"], S, H,
                          angles.stride(-3), angles.stride(-2), LS=ls, G=G32, NQ=NQ, num_warps=2)
    return x


def entering_states(ext, k, v, k_bias, mimo_v, x, NC, meta, S, H, q16=False, save_pre=False):
    """SinT [NC, H, P, N] fp32: the state entering every chunk. With ``q16``: (SinT, codes, scales[, pre]), the
    carried state Q16-quantized at every chunk entrance (SinT = decoded codes; pre: the states before quantization)."""
    dev = v.device
    sloc = torch.empty(NC, H, N, P, device=dev, dtype=torch.float32)
    ext.chunk_state(k.view(S, R, N), v.view(S, H, P), k_bias, mimo_v, x["thl"], x["dacs"], x["ts"], x["dtot"],
                    meta["start"], meta["len"], sloc, NC)
    sint = torch.empty(NC, H, P, N, device=dev, dtype=torch.float32)
    # serial over a sequence's chunks: for long sequences, the widest P slices that still give ~2k programs (narrow
    # slices: more programs, shorter steps; wide: fewer, better-pipelined steps). GB300, H=48, 64k packed tokens
    # (longest sequence 60 chunks): PB 4 -> 32, 0.46 -> 0.18 ms.
    long_seq = meta["max_nc"] >= 32
    if long_seq:
        PB = 4
        while PB < 32 and H * meta["NS"] * (P // (2 * PB)) >= 2048:
            PB *= 2
        nw = {4: 1, 8: 2}.get(PB, 4)
    else:
        PB, nw = 16, 2
    if q16:
        codes = torch.empty(NC, H, P, N, device=dev, dtype=torch.int16)
        scales = torch.empty(NC, H, P, 2, device=dev, dtype=torch.float32)
        pre = torch.empty_like(sint) if save_pre else sint
        _state_pass_q16_kernel[(H, meta["NS"], P // PB)](sloc, x["dtot"], x["asum"], x["ain"], meta["seq_c0"],
                                                         meta["seq_nc"], sint, codes, scales, pre, H,
                                                         N=N, P=P, NQ=NQ, PB=PB, SAVE_PRE=save_pre, num_warps=nw)
        return (sint, codes, scales, pre) if save_pre else (sint, codes, scales)
    _state_pass_kernel[(H, meta["NS"], P // PB)](sloc, x["dtot"], x["asum"], x["ain"], meta["seq_c0"], meta["seq_nc"],
                                                sint, H,
                                                N=N, P=P, NQ=NQ, PB=PB, num_warps=nw)
    return sint


# ---------------------------------------------------------------------------------------------------- Split Sequence
# (Chen et al., "GPU Hierarchy Meets Structured Matrices"; port of the vLLM Olala engine's segment
# path): an output-pass work item walks a segment of consecutive chunks of one sequence with the state kept in tensor
# memory, so chunk-local states and the state pass only cover the chunks before each sequence's last segment.
# M3_FWD_SEG: "auto" (cost model), "0" (one chunk per item, as before) or a segment length in chunks.
_FWD_SEG = os.environ.get("M3_FWD_SEG", "auto")
# M3_FWD_PREP_CUDA=1: CUDA prep (angles broadcast over the heads only) instead of the Triton _prep_kernel
_PREP_CUDA = os.environ.get("M3_FWD_PREP_CUDA", "1") == "1"
# cost model, GB300 at H = 48 (us): output pass per 32-token sub-block and head, chunk-local state per sub-block and
# head, fixed cost per output-pass item (the vLLM engine's constants, same kernels)
_SEG_SB_US, _SEG_CS_US, _SEG_ITEM_US = 4.46, 1.85, 4.3
_SEG_CACHE: dict = {}
# segment plan and entering states of the last forward call (read by mamba3_mimo to save them for the backward)
_LAST_SEED: dict = {}


def _snake(sizes, grid):
    """Item order for the persistent CTAs (CTA b takes items b, b + grid, ...): largest first, alternating direction
    per wave, so the per-CTA totals stay close. Returns (order, cta)."""
    n = len(sizes)
    order = np.argsort(-sizes, kind="stable")
    pos = np.arange(n)
    w, j = pos // grid, pos % grid
    wlen = np.minimum(grid, n - w * grid)
    cta = np.where(w % 2 == 0, j, wlen - 1 - j)
    out = np.empty(n, dtype=np.int64)
    out[w * grid + cta] = order
    return out, cta


def _split(c0, nc, csb, L):
    """Sequences (first chunk c0, nc chunks) cut into equal segments of at most L chunks. csb: prefix sums of the
    chunks' 32-token sub-blocks. Per sequence: segment length (chunks), first chunk of the last segment (relative);
    per segment: first chunk, chunk count, sub-block count."""
    J = -(-nc // L)
    lc = -(-nc // J)
    seq = np.repeat(np.arange(len(nc)), J)
    k = np.arange(len(seq)) - np.repeat(np.cumsum(J) - J, J)
    a = c0[seq] + k * lc[seq]
    m = np.minimum(lc[seq], c0[seq] + nc[seq] - a)
    return lc, (J - 1) * lc, a, m, csb[a + m] - csb[a]


def seg_plan(cu_list, H, nsm, dev):
    """(NSEG, NG, meta) for the segment path, cached per layout: meta = item order (NSEG * H values g * H + h), per
    segment first chunk and sub-block count, per sequence the Sloc row offset, segment length and first chunk of the
    last segment (relative), then the chunks before each sequence's last segment (they need chunk-local states)."""
    key = (tuple(cu_list), H, nsm, str(dev), _FWD_SEG)
    hit = _SEG_CACHE.get(key)
    if hit is not None:
        return hit
    starts, lens, c0, nc = [], [], [], []
    for a_, b_ in zip(cu_list[:-1], cu_list[1:]):
        c0.append(len(starts))
        for x_ in range(a_, b_, LS):
            starts.append(x_)
            lens.append(min(LS, b_ - x_))
        nc.append(len(starts) - c0[-1])
    starts, lens = np.asarray(starts, np.int64), np.asarray(lens, np.int64)
    c0, nc = np.asarray(c0, np.int64), np.asarray(nc, np.int64)
    csb = np.concatenate([[0], np.cumsum(-(-lens // G32))])

    def cost(L):
        lc, jt, _, _, nsb = _split(c0, nc, csb, L)
        sizes = np.sort(np.repeat(nsb, H))[::-1]
        grid = min(len(sizes), nsm)
        _, cta = _snake(sizes, grid)
        busy = np.bincount(cta, weights=sizes * _SEG_SB_US + _SEG_ITEM_US, minlength=grid)
        return busy.max() + _SEG_CS_US * (csb[c0 + jt] - csb[c0]).sum() * H / nsm

    if _FWD_SEG == "auto":
        L = min((1 << i for i in range(int(nc.max()).bit_length() + 1)), key=cost)
    else:
        L = max(1, int(_FWD_SEG))
    lc, jt, a, m, nsb = _split(c0, nc, csb, L)
    sl0 = np.cumsum(jt) - jt
    gseq = np.repeat(np.arange(len(nc)), jt)
    g_idx = c0[gseq] + np.arange(len(gseq)) - np.repeat(sl0, jt)
    NSEG, NG = len(a), len(g_idx)
    order, _ = _snake(np.repeat(nsb, H), min(NSEG * H, nsm))
    meta = np.concatenate([order, a, nsb, sl0, lc, jt, starts[g_idx], lens[g_idx], g_idx])
    meta = torch.from_numpy(meta.astype(np.int32)).to(dev, non_blocking=True)
    if len(_SEG_CACHE) > 64:
        _SEG_CACHE.clear()
    # host description of the segments for the backward (its states sweep starts from the same segment states):
    # token range, first-of-sequence flag
    first = np.zeros(NSEG, dtype=bool)
    first[np.searchsorted(a, c0[nc > 0])] = True
    tok_lo = starts[a]
    tok_hi = starts[a + m - 1] + lens[a + m - 1]
    _SEG_CACHE[key] = (NSEG, NG, meta, L, dict(a=a, tok_lo=tok_lo, tok_hi=tok_hi, first=first))
    return _SEG_CACHE[key]


@triton.jit
def _seg_chunk(j, c0, sl0, h, p, nq, ls, st0, st1, st2, st3, th, SLOC, DTOT, ASUM, SINT, AIN, H,
               N: tl.constexpr, P: tl.constexpr, NQ: tl.constexpr):
    """One chunk of the segment state pass: the entering state into SinT on segment starts, the entering phase, then
    both advanced through the chunk."""
    c = c0 + j
    sm = (j % ls == 0) & (p[None, :] >= 0)
    ob = SINT + (c * H + h).to(tl.int64) * N * P
    tl.store(ob + p[None, :] * N + nq[:, None], st0, mask=sm)
    tl.store(ob + p[None, :] * N + NQ + nq[:, None], st1, mask=sm)
    tl.store(ob + p[None, :] * N + 2 * NQ + nq[:, None], st2, mask=sm)
    tl.store(ob + p[None, :] * N + 3 * NQ + nq[:, None], st3, mask=sm)
    tl.store(AIN + (c * H + h) * NQ + nq, th)
    lb = SLOC + ((sl0 + j) * H + h).to(tl.int64) * N * P
    l0 = tl.load(lb + nq[:, None] * P + p[None, :])
    l1 = tl.load(lb + (NQ + nq[:, None]) * P + p[None, :])
    l2 = tl.load(lb + (2 * NQ + nq[:, None]) * P + p[None, :])
    l3 = tl.load(lb + (3 * NQ + nq[:, None]) * P + p[None, :])
    cr = tl.cos(th)[:, None]
    sr = tl.sin(th)[:, None]
    dec = tl.exp(tl.load(DTOT + c * H + h))
    st0 = dec * st0 + (cr * l0 - sr * l2)
    st2 = dec * st2 + (sr * l0 + cr * l2)
    st1 = dec * st1 + l1
    st3 = dec * st3 + l3
    th = _wrap(th + tl.load(ASUM + (c * H + h) * NQ + nq))
    return st0, st1, st2, st3, th


@triton.jit
def _state_pass_seg_kernel(SLOC, DTOT, ASUM, SEQ_C0, SEQ_NC, SEQ_SL0, SEQ_LS, SEQ_JT, SINT, AIN, H,
                           N: tl.constexpr, P: tl.constexpr, NQ: tl.constexpr, PB: tl.constexpr):
    """Segment state pass (no initial states): the state entering every segment into SinT, every chunk's entering
    phase into AIN. Only the chunks before the last segment (jt) have chunk-local states (Sloc rows from sl0)."""
    h = tl.program_id(0)
    s = tl.program_id(1)
    p0 = tl.program_id(2) * PB
    c0 = tl.load(SEQ_C0 + s)
    nc = tl.load(SEQ_NC + s)
    sl0 = tl.load(SEQ_SL0 + s)
    ls = tl.load(SEQ_LS + s)
    jt = tl.load(SEQ_JT + s)
    nq = tl.arange(0, NQ)
    p = p0 + tl.arange(0, PB)
    st0 = tl.zeros([NQ, PB], dtype=tl.float32)
    st1 = tl.zeros([NQ, PB], dtype=tl.float32)
    st2 = tl.zeros([NQ, PB], dtype=tl.float32)
    st3 = tl.zeros([NQ, PB], dtype=tl.float32)
    th = tl.zeros([NQ], dtype=tl.float32)
    for j in tl.range(0, jt, num_stages=4):
        st0, st1, st2, st3, th = _seg_chunk(j, c0, sl0, h, p, nq, ls, st0, st1, st2, st3, th, SLOC, DTOT, ASUM,
                                            SINT, AIN, H, N=N, P=P, NQ=NQ)
    ob = SINT + ((c0 + jt) * H + h).to(tl.int64) * N * P
    tl.store(ob + p[None, :] * N + nq[:, None], st0)
    tl.store(ob + p[None, :] * N + NQ + nq[:, None], st1)
    tl.store(ob + p[None, :] * N + 2 * NQ + nq[:, None], st2)
    tl.store(ob + p[None, :] * N + 3 * NQ + nq[:, None], st3)
    for j in range(jt, nc):
        c = c0 + j
        if p0 == 0:
            tl.store(AIN + (c * H + h) * NQ + nq, th)
        th = _wrap(th + tl.load(ASUM + (c * H + h) * NQ + nq))


def _fwd_seg(ext, q, k, v, z, q_bias, k_bias, mimo_v, mimo_o, mimo_z, D, x, NC, meta, cu_list, S, H, out):
    """Segment-path output pass (after the prep): chunk-local states only for the chunks before each sequence's last
    segment, the segment state pass, the output pass walking whole segments."""
    dev = v.device
    NSEG, NG, sm, _, host = seg_plan(cu_list, H, torch.cuda.get_device_properties(dev).multi_processor_count, dev)
    o = 0

    def take(n):
        nonlocal o
        r_ = sm[o:o + n]
        o += n
        return r_

    NS = meta["NS"]
    seg_gh, seg_c0, seg_nsb = take(NSEG * H), take(NSEG), take(NSEG)
    q_sl0, q_ls, q_jt = take(NS), take(NS), take(NS)
    g_start, g_len, g_idx = take(NG), take(NG), take(NG)
    f32 = dict(device=dev, dtype=torch.float32)
    sloc = torch.empty(max(NG, 1), H, N, P, **f32)
    if NG:
        ext.chunk_state(k.view(S, R, N), v.view(S, H, P), k_bias, mimo_v, x["thl"], x["dacs"], x["ts"],
                        x["dtot"].index_select(0, g_idx.long()), g_start, g_len, sloc, NG)
    sint = torch.empty(NC, H, P, N, **f32)
    long_seq = meta["max_nc"] >= 32
    if long_seq:
        PB = 4
        while PB < 32 and H * NS * (P // (2 * PB)) >= 2048:
            PB *= 2
        nw = {4: 1, 8: 2}.get(PB, 4)
    else:
        PB, nw = 16, 2
    _state_pass_seg_kernel[(H, NS, P // PB)](sloc, x["dtot"], x["asum"], meta["seq_c0"], meta["seq_nc"], q_sl0, q_ls,
                                             q_jt, sint, x["ain"], H, N=N, P=P, NQ=NQ, PB=PB, num_warps=nw)
    k_fin = torch.empty(1, R, H, N, device=dev, dtype=q.dtype)  # unused (no sequence ends a "last" item here)
    seg_seq = torch.full((NSEG,), -1, device=dev, dtype=torch.int32)
    st_dummy = torch.empty(1, H, P, N, **f32)
    ext.scan(q.view(S, R, N), k.view(S, R, N), v.view(S, H, P), z.view(S, H, P), q_bias, k_bias, mimo_v, mimo_o, mimo_z,
             D, x["thl"], x["ain"], x["dcs32"], x["dcsr32"], x["ts"], x["gam"], meta["start"], meta["len"],
             meta["last"], sint, out.view(S, H, P), k_fin, NC, seg_gh=seg_gh, seg_c0=seg_c0, seg_nsb=seg_nsb,
             seg_seq=seg_seq, st_slots=seg_seq, st_out=st_dummy)
    # the states entering the non-first segments (fp32 [K, H, P, N]) for the backward's states sweep
    rows = host.get("rows_dev")
    if rows is None:  # cached with the plan: no pageable host copy (a stream sync) per call
        r = host["a"][~host["first"]]
        rows = host["rows_dev"] = torch.from_numpy(r.astype("int64")).to(dev) if len(r) else False
    seed = sint.index_select(0, rows) if rows is not False else None
    return dict(seg=host, st=seed)


def fwd(q, k, v, q_bias, k_bias, mimo_v, mimo_o, z, D, mimo_z, angles, adt, dt, trap, cu_list, q16_ls=0):
    """(out [1, S, H, P], thl [S, H, NQ], ain [NC, H, NQ]) of the reduceO + Z-gated forward (no states returned),
    from the raw angles [1, S, H, NQ]. thl / ain (the phases relative to each 256-token chunk and the chunk's
    entering phase) replace the sequence-long angle cumsum in the backward.
    q16_ls > 0 (Q16 state simulation, q16.py): chunks of q16_ls tokens, the carried state Q16-quantized at every
    chunk entrance; returns (out, thl, ain, (codes, scales)), the Q16 chunk states for the backward."""
    ext = build("mamba3_scan_tc", "scan_tc.cu")
    _LAST_SEED.clear()
    S, H = v.shape[1], v.shape[2]
    ls = q16_ls or LS
    NC, meta = chunk_layout(cu_list, ls, v.device)
    out = torch.empty_like(v)
    if NC == 0:
        res = (out, torch.zeros(S, H, NQ, device=v.device), torch.zeros(1, H, NQ, device=v.device))
        if q16_ls:
            res += ((torch.empty(0, H, P, N, device=v.device, dtype=torch.int16),
                     torch.empty(0, H, P, 2, device=v.device)),)
        return res
    adt, dt = adt.reshape(H, S).float().contiguous(), dt.reshape(H, S).float().contiguous()
    trap = trap.reshape(H, S).contiguous()
    f32 = lambda t: t.float().contiguous()  # noqa: E731
    q_bias, k_bias, mimo_v, mimo_o, mimo_z, D = map(f32, (q_bias, k_bias, mimo_v, mimo_o, mimo_z, D))
    if angles.dtype != torch.float32 or angles.stride(-1) != 1:
        angles = angles.float().contiguous()
    if q16_ls:
        # Q16 state simulation: the chunk-per-item path, the carried state quantized at every q16_ls-token chunk
        x = prep(adt, dt, trap, angles, NC, meta, S, H, ls=ls)
        sint, codes, scales = entering_states(ext, k, v, k_bias, mimo_v, x, NC, meta, S, H, q16=True)
    else:
        if _PREP_CUDA and H % 4 == 0 and angles.stride(-2) == 0 and trap.dtype == torch.bfloat16:
            # CUDA prep (angles broadcast over the heads): the same tensors as the Triton prep, phases not wrapped
            f32_ = dict(device=v.device, dtype=torch.float32)
            x = dict(dacs=torch.empty(H, S, **f32_), ts=torch.empty(H, S, **f32_), gam=torch.empty(H, S, **f32_),
                     dtot=torch.empty(NC, H, **f32_), dcs32=torch.empty(H, S, **f32_),
                     dcsr32=torch.empty(H, S, **f32_), thl=torch.empty(S, H, NQ, **f32_),
                     asum=torch.empty(NC, H, NQ, **f32_), ain=torch.empty(NC, H, NQ, **f32_))
            ang2 = angles.reshape(-1, angles.shape[-2], NQ)[:, 0]  # [S, NQ] view of the broadcast angles
            ext.ssd_prep(ang2.contiguous(), dt, adt, trap, meta["start"], meta["len"], meta["send"], x["dacs"],
                         x["ts"], x["gam"], x["thl"], x["dtot"], x["asum"], x["dcs32"], x["dcsr32"], NC)
        else:
            x = prep(adt, dt, trap, angles, NC, meta, S, H)
        if _FWD_SEG != "0":
            seed = _fwd_seg(ext, q, k, v, z, q_bias, k_bias, mimo_v, mimo_o, mimo_z, D, x, NC, meta, cu_list, S, H,
                            out)
            _LAST_SEED.update(seed)
            return out, x["thl"], x["ain"]
        sint = entering_states(ext, k, v, k_bias, mimo_v, x, NC, meta, S, H)
    k_fin = torch.empty(NC, R, H, N, device=v.device, dtype=q.dtype)
    ext.scan(q.view(S, R, N), k.view(S, R, N), v.view(S, H, P), z.view(S, H, P), q_bias, k_bias, mimo_v, mimo_o, mimo_z,
             D, x["thl"], x["ain"], x["dcs32"], x["dcsr32"], x["ts"], x["gam"], meta["start"], meta["len"],
             meta["last"], sint, out.view(S, H, P), k_fin, NC)
    if q16_ls:
        return out, x["thl"], x["ain"], (codes, scales)
    return out, x["thl"], x["ain"]


def available() -> bool:
    return build("mamba3_scan_tc", "scan_tc.cu") is not None


__all__ = ["fwd", "prep", "entering_states", "config_ok", "available", "LS"]
