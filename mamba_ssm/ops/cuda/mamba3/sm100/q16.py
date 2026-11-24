"""Q16 SSM-state simulation (quantization-aware training of the Mamba-3 state), M3_STATE_Q16=1.

The Olala vLLM engine can store the fp32 SSM state as Q16 (OLALA_SSM_Q16=1, vllm-lowlat 86c5d3ce): per head the
[P=64][N=128] state as int16 mantissas in offset binary (u = q + 32768) plus one fp32 scale per half row (the 64
values of one p row with n < 64, resp. n >= 64), h = q * scale: 16.5 bits per value, ~2.4e-5 relative error. The
arithmetic stays fp32; only the stored state is rounded.

Encoder (exactly vLLM's prefill encoder, mimo_ssd._q16_store_final, IEEE divisions):
    m = max |h| over the half row;  scale = m / 32767 (fp32, round to nearest)
    scale = 1 if not (scale >= FLT_MIN)            (zero or sub-FLT_MIN half row: q = 0)
    q = rint(h * (1 / scale))                      (fp32 product, round half to even; |q| <= 32767)
Decoder (every vLLM decoder): h = float(u - 32768) * scale.
vLLM's decode-step encoders (mamba3_step_split.cu / mamba3_step_hc.cu) use scale = m * fl(1 / 32767), an approximate
reciprocal (rcp.approx.ftz) and q = rint of the exact product (one FFMA): a valid encoding of the same format that can
differ from the prefill encoder by one unit of q on a small fraction of values (decoded identically by all decoders).

What the training forward simulates (the state is quantized where it is carried from one chunk to the next):
  * the state entering every forward chunk (M3_STATE_Q16_CHUNK tokens, default 256, the kernels' chunk) is
    Q16-encoded and decoded, and the decoded state is what the chunk's outputs use AND what is carried on (the
    quantization sits inside the recurrence, as at inference where every stored state is reloaded);
  * the backward (straight-through estimator: the gradient passes the quantizer unchanged) recomputes its per
    32-token states from the forward's decoded chunk states (saved as Q16: 16.5 bits per value), so the states the
    backward differentiates at are the ones the forward used (up to the backward's usual bf16 state rounding).
Not simulated: vLLM re-quantizes after every decode token (and at every prefill end); a chunked scan has no
per-token state. Within a prefill vLLM does NOT quantize at chunk boundaries (only the final state), so training
quantizes more often than a single-prefill prompt and less often than decode. The state representation also differs
slightly: the kernels' state already contains the boundary token's next-step trapezoid term beta_{t+1} B_t x_t,
which vLLM adds after loading (from its k / v pools); the rounding noise is statistically the same.
"""

import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # older Triton
    from triton.language.extra.cuda import libdevice

from mamba_ssm.ops.cuda.mamba3.sm100.common import N, P

FLT_MIN = 1.1754943508222875e-38
QMAX = 32767.0


def chunk_tokens() -> int:
    """0 if M3_STATE_Q16 is off, else the forward chunk (tokens between two state quantizations)."""
    if os.environ.get("M3_STATE_Q16", "0").strip().lower() in ("", "0", "off", "false", "no"):
        return 0
    ls = int(os.environ.get("M3_STATE_Q16_CHUNK", "256"))
    if ls not in (32, 64, 128, 256):
        raise ValueError(f"M3_STATE_Q16_CHUNK must be 32, 64, 128 or 256, got {ls}")
    return ls


# ---------------------------------------------------------------------------------------------- torch reference
def encode_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 state (..., 128) -> (int16 offset-binary mantissas (..., 128), fp32 scales (..., 2)): bitwise the vLLM
    prefill encoder (_q16_store_final)."""
    assert x.dtype == torch.float32 and x.shape[-1] == N
    xs = x.reshape(*x.shape[:-1], 2, N // 2)
    sc = xs.abs().amax(-1) / torch.tensor(QMAX, dtype=torch.float32, device=x.device)
    sc = torch.where(sc >= FLT_MIN, sc, torch.ones_like(sc))
    inv = torch.tensor(1.0, dtype=torch.float32, device=x.device) / sc
    q = torch.round(xs * inv[..., None])  # fp32 product, round half to even
    u = (q.to(torch.int32) ^ 0x8000).to(torch.int16)
    return u.reshape(x.shape), sc


def decode_ref(u: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """h = (u - 32768) * scale (every vLLM decoder)."""
    qi = (u.to(torch.int32) ^ -32768).to(torch.float32)
    return (qi.reshape(*u.shape[:-1], 2, N // 2) * sc[..., None]).reshape(u.shape)


def fake_quant_ref(x: torch.Tensor) -> torch.Tensor:
    return decode_ref(*encode_ref(x))


# ---------------------------------------------------------------------------------------------- Triton pieces
@triton.jit
def _q16_half(a, b, PB: tl.constexpr):
    """One half row per column of the two [32, PB] blocks (a: n 0..31 of the half, b: n 32..63): returns
    (decoded a, decoded b, u a, u b, scale [PB]) with the prefill encoder."""
    m = tl.maximum(tl.max(tl.abs(a), axis=0), tl.max(tl.abs(b), axis=0))
    sc = tl.math.div_rn(m, tl.full([PB], 32767.0, tl.float32))
    sc = tl.where(sc >= 1.1754943508222875e-38, sc, 1.0)
    inv = tl.math.div_rn(tl.full([PB], 1.0, tl.float32), sc)
    qa = libdevice.rint(a * inv[None, :])
    qb = libdevice.rint(b * inv[None, :])
    ua = (qa.to(tl.int32) ^ 32768).to(tl.int16)
    ub = (qb.to(tl.int32) ^ 32768).to(tl.int16)
    return qa * sc[None, :], qb * sc[None, :], ua, ub, sc


@triton.jit
def _bwd_states_kernel(CODES, SCALES, LOC, TOT, SB0, NSB, OUT, H, N: tl.constexpr, P: tl.constexpr,
                       NBR: tl.constexpr):
    """hs (bf16 [NB, H, N, P], state entering every 32-token sub-block) restarted at every forward chunk from the
    forward's decoded Q16 state: x = decode(chunk c); per sub-block b of c: OUT[b] = x, x = exp(tot[b]) x + loc[b]
    (the arithmetic of bwd_cuda._scan_c). Chunk-parallel: no sequence-long scan."""
    c = tl.program_id(0)
    h = tl.program_id(1)
    nb = tl.program_id(2)
    n = nb * NBR + tl.arange(0, NBR)
    p = tl.arange(0, P)
    base = (c * H + h).to(tl.int64)
    u = tl.load(CODES + base * P * N + p[None, :] * N + n[:, None])
    sc = tl.load(SCALES + base * P * 2 + p * 2 + (nb * NBR) // (N // 2))
    x = (u.to(tl.int32) ^ -32768).to(tl.float32) * sc[None, :]
    b0 = tl.load(SB0 + c)
    ns = tl.load(NSB + c)
    o = n[:, None] * P + p[None, :]
    for i in tl.range(0, ns, num_stages=3):
        b = b0 + i
        tl.store(OUT + (b * H + h).to(tl.int64) * N * P + o, x.to(tl.bfloat16))
        m = tl.exp(tl.load(TOT + b * H + h))
        u_ = tl.load(LOC + (b * H + h).to(tl.int64) * N * P + o).to(tl.float32)
        x = m * x + u_


_SB: dict = {}


def chunk_subblocks(cu_list, ls: int, sb: int, dev):
    """Per forward chunk of ``ls`` tokens: its first ``sb``-token sub-block and their count (int32 [NC])."""
    key = (tuple(cu_list), ls, sb, str(dev))
    hit = _SB.get(key)
    if hit is None:
        b0, cnt, nb = [], [], 0
        for a, e in zip(cu_list[:-1], cu_list[1:]):
            for x in range(a, e, ls):
                k = -(-(min(ls, e - x)) // sb)
                b0.append(nb)
                cnt.append(k)
                nb += k
        if len(_SB) > 64:
            _SB.clear()
        t = lambda v: torch.tensor(v or [0], dtype=torch.int32).to(dev, non_blocking=True)  # noqa: E731
        hit = _SB[key] = (t(b0), t(cnt))
    return hit


def bwd_states(codes, scales, loc, tot, cu_list, ls, sb, out, H):
    NC = codes.shape[0]
    if NC == 0:
        return
    b0, cnt = chunk_subblocks(cu_list, ls, sb, codes.device)
    NBR = 32
    _bwd_states_kernel[(NC, H, N // NBR)](codes, scales, loc, tot, b0, cnt, out, H, N=N, P=P, NBR=NBR, num_warps=4)


__all__ = ["chunk_tokens", "encode_ref", "decode_ref", "fake_quant_ref", "bwd_states", "chunk_subblocks"]
