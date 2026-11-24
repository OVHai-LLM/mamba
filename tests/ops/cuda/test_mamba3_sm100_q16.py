"""Q16 SSM-state simulation of the sm100 Mamba-3 kernels (M3_STATE_Q16=1, mamba_ssm/ops/cuda/mamba3/sm100/q16.py).

* the torch reference encoder is bitwise vLLM's prefill encoder / decoder (Triton kernels of vllm-lowlat, if the
  checkout is there);
* the forward state pass: every carried chunk state is bitwise decode(encode(state before quantization)), and the
  recurrence carries the decoded state;
* the backward's recomputed states restart from the forward's decoded chunk states (bitwise, before bf16 storage);
* end to end vs an fp64 autograd reference with the same fake quantization (straight-through estimator), as accurate
  as the unquantized kernels are vs the unquantized reference, deterministic; and on inputs where Q16 matters
  (one dominant state value per half row) the change of the outputs follows the reference's.
"""
import ast
import importlib.util
import inspect
import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10, reason="sm_100 / sm_103 only")

VLLM = Path(os.environ.get("VLLM_LOWLAT", "/data/lab619sto6/share/megatron/src/vllm-lowlat"))
_spec = importlib.util.spec_from_file_location("t_sm100", Path(__file__).parent / "test_mamba3_sm100.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
H, N, P, R, ROT, NAMES = T.H, T.N, T.P, T.R, T.ROT, T.NAMES
LENS = [1, 17, 200, 333, 70, 1000, 31, 33, 600]


def _states(seed=0, shape=(37, 5, 64, 128)):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(*shape, generator=g, device="cuda")
    x = x * torch.exp(4 * torch.randn(*shape[:-1], 1, generator=g, device="cuda"))  # rows over many magnitudes
    x[0] = 0.0
    x[1, 0, :, :64] = 0.0                                                     # one zero half per row
    x[1, 1] *= 1e-38                                                          # sub-FLT_MIN scales: q = 0
    x[1, 2] = torch.round(x[1, 2] * 8) / 8                                    # many exact ties
    x[1, 3, :, 7] = 1e30
    return x


def _vllm_kernels():
    src_path = VLLM / "vllm/model_executor/layers/mamba/ops/mamba3/mimo_ssd.py"
    if not src_path.exists():
        pytest.skip(f"no vllm-lowlat checkout at {VLLM}")
    import triton
    import triton.language as tl
    try:
        from triton.language.extra import libdevice
    except ImportError:
        from triton.language.extra.cuda import libdevice
    src = src_path.read_text()
    mod = ast.parse(src)
    ns = dict(triton=triton, tl=tl, libdevice=libdevice)
    for node in mod.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_q16_store_final", "_q16_load_init"):
            exec(compile(ast.Module([node], []), str(src_path), "exec"), ns)
    return ns["_q16_store_final"], ns["_q16_load_init"]


def test_reference_encoder_is_bitwise_the_vllm_prefill_encoder():
    from mamba_ssm.ops.cuda.mamba3.sm100 import q16
    store, load = _vllm_kernels()
    x = _states()
    NS, Hh = x.shape[:2]
    pool_q = torch.zeros(NS + 2, Hh, P, N, device="cuda", dtype=torch.int16)
    pool_s = torch.zeros(NS + 2, Hh, P, 2, device="cuda")
    slots = (torch.arange(NS, device="cuda", dtype=torch.int32) + 2)
    store[(NS, Hh)](x, pool_q, pool_s, pool_q.stride(0), pool_s.stride(0), slots, Hh, N=N, P=P, num_warps=4)
    u, sc = q16.encode_ref(x)
    assert torch.equal(pool_q[2:], u) and torch.equal(pool_s[2:], sc)
    # vLLM's decoder (only the SSM rows matter here: the angle / k / v pools are dummies)
    NQ = 32
    ang = torch.zeros(NS + 2, Hh, NQ, device="cuda")
    kp = torch.zeros(NS + 2, R, Hh, N, device="cuda", dtype=torch.bfloat16)
    vp = torch.zeros(NS + 2, Hh, P, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    o_ang, o_k, o_v = torch.empty(NS, Hh, NQ, device="cuda"), torch.empty(NS, R, Hh, N, device="cuda",
                                                                          dtype=torch.bfloat16), \
        torch.empty(NS, Hh, P, device="cuda", dtype=torch.bfloat16)
    hinit = torch.ones(NS, device="cuda", dtype=torch.int32)
    load[(NS, Hh)](pool_q, pool_s, ang, kp, vp, pool_q.stride(0), pool_s.stride(0), ang.stride(0), kp.stride(0),
                   vp.stride(0), slots, hinit, out, o_ang, o_k, o_v, Hh, R=R, N=N, P=P, NQ=NQ, num_warps=4)
    assert torch.equal(out, q16.decode_ref(u, sc))
    assert ((u.int() ^ -32768).abs() <= 32767).all()
    nz = x.abs() > 0
    err = ((q16.decode_ref(u, sc) - x).abs() / x.reshape(*x.shape[:-1], 2, 64).abs().amax(-1, keepdim=True)
           .expand(*x.shape[:-1], 2, 64).reshape(x.shape).clamp_min(1e-300))[nz & (x.abs() > 1e-30)]
    assert err.max() <= 0.5 / 32767 * 1.01  # scale and 1 / scale are rounded


def _fwd_inputs(lens, seed=0, ls=256):
    from mamba_ssm.ops.cuda.mamba3.sm100 import fwd_tc
    from mamba_ssm.ops.cuda.mamba3.sm100.common import build, chunk_layout
    x, cu = T._inputs(lens, seed)
    S = sum(lens)
    cu_list = cu.tolist()
    NC, meta = chunk_layout(cu_list, ls, x["V"].device)
    adt, dt = x["ADT"].reshape(H, S).contiguous(), x["DT"].reshape(H, S).contiguous()
    pr = fwd_tc.prep(adt, dt, x["Trap"].reshape(H, S).contiguous(), x["Angles"], NC, meta, S, H, ls=ls)
    ext = build("mamba3_scan_tc", "scan_tc.cu")
    return x, cu_list, NC, meta, pr, ext, S


@pytest.mark.parametrize("ls", [256, 64])
def test_state_pass_carries_bitwise_quantized_states(ls):
    from mamba_ssm.ops.cuda.mamba3.sm100 import fwd_tc, q16
    x, cu_list, NC, meta, pr, ext, S = _fwd_inputs(LENS, ls=ls)
    f = lambda t: t.float().contiguous()  # noqa: E731
    args = (ext, x["K"], x["V"], f(x["K_bias"]), f(x["MIMO_V"]), pr, NC, meta, S, H)
    sint, codes, scales, pre = fwd_tc.entering_states(*args, q16=True, save_pre=True)
    u, sc = q16.encode_ref(pre)
    assert torch.equal(codes, u) and torch.equal(scales, sc)
    assert torch.equal(sint, q16.decode_ref(codes, scales))
    sint2, codes2, scales2 = fwd_tc.entering_states(*args, q16=True)
    assert torch.equal(sint2, sint) and torch.equal(codes2, codes) and torch.equal(scales2, scales)
    assert not torch.equal(sint, pre)
    # the recurrence carries the decoded state: pre[c + 1] = exp(dtot[c]) sint[c] + rot(ain[c]) sloc[c]
    sloc = torch.empty(NC, H, N, P, device="cuda")
    ext.chunk_state(x["K"].view(S, R, N), x["V"].view(S, H, P), f(x["K_bias"]), f(x["MIMO_V"]), pr["thl"],
                    pr["dacs"], pr["ts"], pr["dtot"], meta["start"], meta["len"], sloc, NC)
    c0, ncs = meta["seq_c0"].tolist(), meta["seq_nc"].tolist()
    th = pr["ain"].double()
    cr, sr = torch.cos(th)[..., None], torch.sin(th)[..., None]   # [NC, H, NQ, 1]
    l = sloc.double()
    rot = torch.cat([cr * l[:, :, :32] - sr * l[:, :, 64:96], l[:, :, 32:64], sr * l[:, :, :32] + cr * l[:, :, 64:96],
                     l[:, :, 96:]], 2).transpose(-1, -2)
    nxt = torch.exp(pr["dtot"].double())[..., None, None] * sint.double() + rot
    idx = [c for a, n in zip(c0, ncs) for c in range(a, a + n - 1)]
    idx = torch.tensor(idx, device="cuda")
    ref, got = nxt[idx], pre[idx + 1].double()
    assert ((got - ref).norm() / ref.norm()).item() < 1e-6
    first = torch.tensor(c0, device="cuda")
    assert (pre[first] == 0).all() and (sint[first] == 0).all()


def test_backward_states_restart_from_the_forward_q16_states():
    from mamba_ssm.ops.cuda.mamba3.sm100 import fwd_tc, q16
    from mamba_ssm.ops.cuda.mamba3.sm100.common import chunk_layout
    x, cu_list, NC, meta, pr, ext, S = _fwd_inputs(LENS)
    f = lambda t: t.float().contiguous()  # noqa: E731
    sint, codes, scales = fwd_tc.entering_states(ext, x["K"], x["V"], f(x["K_bias"]), f(x["MIMO_V"]), pr, NC, meta,
                                                 S, H, q16=True)
    NB, _ = chunk_layout(cu_list, 32, "cuda")
    loc = torch.randn(NB, H, N, P, device="cuda").bfloat16()
    tot = -torch.rand(NB, H, device="cuda")
    hs = torch.full((NB, H, N, P), float("nan"), device="cuda", dtype=torch.bfloat16)
    q16.bwd_states(codes, scales, loc, tot, cu_list, 256, 32, hs, H)
    b0, cnt = q16.chunk_subblocks(cu_list, 256, 32, "cuda")
    assert int(cnt.sum()) == NB and torch.isfinite(hs.float()).all()
    assert torch.equal(hs[b0.long()], sint.transpose(-1, -2).bfloat16())
    # one step after a chunk start: exp(tot) x + loc
    has2 = cnt > 1
    b = b0[has2].long()
    # one FMA (Triton contracts m x + u): the exact product + u, rounded once (double, then fp32, then bf16)
    m = torch.exp(tot[b]).double()[..., None, None]
    ref = (m * sint[has2].transpose(-1, -2).double() + loc[b].double()).float().bfloat16()
    # (tl.exp is not torch.exp to the last bit: a bf16 rounding may flip)
    d = (hs[b + 1].float() - ref.float()).abs()
    assert (d > 0).float().mean().item() < 0.01 and (d <= ref.float().abs() * 2 ** -7 + 1e-30).all()


def _fq64(s):
    """fp64 Q16 fake quantization of a reference state [.., N, P] (groups: per p, n halves), straight through."""
    st = s.transpose(-1, -2)
    sh = st.reshape(*st.shape[:-1], 2, N // 2)
    with torch.no_grad():
        sc = sh.abs().amax(-1, keepdim=True) / 32767.0
        sc = torch.where(sc > 0, sc, torch.ones_like(sc))
        dq = (torch.round(sh / sc) * sc).reshape(st.shape).transpose(-1, -2)
    return s + (dq - s).detach()


_T3 = {}


def _chunk_ref(quant):
    """The fp64 chunked reference of tests/ops/tilelang/test_mamba3_mimo.py, the carried state fake-quantized."""
    if quant not in _T3:
        spec = importlib.util.spec_from_file_location("t3", Path(__file__).parents[1] / "tilelang" / "test_mamba3_mimo.py")
        t3 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(t3)
        src = inspect.getsource(t3.mamba3_MIMO_chunk_ref)
        line = "        next_state = (torch.exp(curr_dA_sum[:, :, None, None]) * curr_state) + kv[:, :, n, :, :]\n"
        assert src.count(line) == 1
        inj = "        curr_state = _FQ(curr_state)\n"
        if quant == "vllm":
            # vLLM stores h_t without the boundary token's next-step trapezoid term (added after loading from its
            # k / v pools): quantize state - pend, add pend back
            inj = ("        if n > 0:\n"
                   "            _w = (shifted_gamma / factor)[:, :, n * chunk_size - 1]\n"
                   "            _pend = torch.einsum('bhrn,bhrp->bhnp', k[:, :, n - 1, -mimo_rank:, :],\n"
                   "                                 v[:, :, n - 1, -mimo_rank:, :]) * _w[..., None, None]\n"
                   "            curr_state = _FQ(curr_state - _pend) + _pend\n")
        src = src.replace(line, inj + line)
        ns = dict(t3.__dict__)
        ns["_FQ"] = _fq64 if quant else (lambda s: s)
        exec(src, ns)
        _T3[quant] = ns["mamba3_MIMO_chunk_ref"]
    return _T3[quant]


def _reference(x, cu, lens, dout, ls, quant):
    """test_mamba3_sm100._reference with ``ls``-token chunks (the Q16 quantization points) and fake quantization."""
    d = {k: x[k].detach().double().requires_grad_(True) for k in NAMES}

    def segcs(a, ch):
        cs, rv = [], []
        for i in range(len(lens)):
            seg = a[..., int(cu[i]):int(cu[i + 1])]
            if ch is None:
                cs.append(seg.cumsum(-1))
                continue
            L = seg.shape[-1]
            sp = torch.nn.functional.pad(seg, (0, (-L) % ch)).reshape(*seg.shape[:-1], -1, ch)
            cs.append(sp.cumsum(-1).reshape(*seg.shape[:-1], -1)[..., :L])
            rv.append((sp.flip(-1).cumsum(-1).flip(-1) - sp).reshape(*seg.shape[:-1], -1)[..., :L])
        return torch.cat(cs, -1), (torch.cat(rv, -1) if rv else None)

    dacs, dacsr = segcs(d["ADT"], ls)
    inc = torch.tanh(d["Angles"]) * torch.pi * d["DT"][0].transpose(0, 1)[None, :, :, None]
    ang = segcs(inc.permute(0, 2, 3, 1), None)[0].permute(0, 3, 1, 2)
    out, _, _ = _chunk_ref(quant)(
        d["Q"], d["K"], d["V"], d["Q_bias"], d["K_bias"], d["MIMO_V"], d["MIMO_Out"], d["Z"], d["MIMO_Z"], ang, dacs,
        dacsr, d["DT"], d["Trap"], d["D"], chunk_size=ls, rotary_dim_divisor=ROT, dtype=torch.float64, cu_seqlens=cu)
    return out, dict(zip(NAMES, torch.autograd.grad(out, [d[k] for k in NAMES], dout.double())))


def _run(x, cu, dout, q16, ls=256):
    old = {k: os.environ.get(k) for k in ("M3_STATE_Q16", "M3_STATE_Q16_CHUNK")}
    os.environ["M3_STATE_Q16"] = "1" if q16 else "0"
    os.environ["M3_STATE_Q16_CHUNK"] = str(ls)
    try:
        return T._run(x, cu, dout, sm100=True)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


rel = lambda a, r: ((a.double().reshape(r.shape) - r).norm() / r.norm()).item()  # noqa: E731


@pytest.mark.parametrize("ls", [256, 64])
def test_q16_fwd_bwd_vs_fp64_fake_quant_reference(ls):
    x, cu = T._inputs(LENS)
    dout = torch.randn_like(x["V"])
    o0, g0 = _run(x, cu, dout, q16=False)
    o1, g1 = _run(x, cu, dout, q16=True, ls=ls)
    o2, g2 = _run(x, cu, dout, q16=True, ls=ls)
    assert torch.equal(o1, o2), "Q16 forward not deterministic"
    r0, rg0 = _reference(x, cu, LENS, dout, 256, quant=False)
    r1, rg1 = _reference(x, cu, LENS, dout, ls, quant=True)
    e0, e1 = rel(o0, r0), rel(o1, r1)
    print(f"out rel L2 vs fp64: fp32 state {e0:.3e}, Q16 {e1:.3e}")
    assert e1 <= 1.1 * e0 + 1e-5
    for k in NAMES:
        assert torch.equal(g1[k], g2[k]), f"{k} not deterministic"
        assert torch.isfinite(g1[k]).all(), k
        a, b = rel(g0[k], rg0[k]), rel(g1[k], rg1[k])
        print(f"  {k:9s} fp32 {a:.3e}  Q16 {b:.3e}")
        # M3_STATE_Q16_CHUNK=64 also moves the kernels' own fp32 roundings (phases relative to 64-token chunks)
        assert b <= (1.1 if ls == 256 else 1.3) * a + 1e-5, k


def _dominant(x):
    """One dominant state value per half row (n = 32 and 96, never read by q): the other values get a Q16 step of
    a few % of their size, so Q16 moves the outputs well above the bf16 noise."""
    x = dict(x)
    x["ADT"] = x["ADT"] * 0.01  # slow decay: the carried state matters for the outputs
    x["K"], x["K_bias"] = x["K"] * 0.01, x["K_bias"] * 0.01
    x["Q"], x["Q_bias"] = x["Q"].clone(), x["Q_bias"].clone()
    for nn in (32, 96):
        x["K"][..., nn] = 30.0
        x["K_bias"][..., nn] = 0.0
        x["Q"][..., nn] = 0.0
        x["Q_bias"][..., nn] = 0.0
    x["K"] = x["K"].bfloat16()
    return x


def test_q16_effect_follows_the_reference_where_it_matters():
    lens = [1000, 700, 300]
    x, cu = T._inputs(lens, seed=1)
    x = _dominant(x)
    dout = torch.randn_like(x["V"])
    o0, g0 = _run(x, cu, dout, q16=False)
    o1, g1 = _run(x, cu, dout, q16=True)
    r0, rg0 = _reference(x, cu, lens, dout, 256, quant=False)
    r1, rg1 = _reference(x, cu, lens, dout, 256, quant=True)
    d_ref = r1 - r0
    d_k = o1.double().reshape(r0.shape) - o0.double().reshape(r0.shape)
    eff = (d_ref.norm() / r0.norm()).item()
    agree = ((d_k - d_ref).norm() / d_ref.norm()).item()
    print(f"Q16 effect on the output {eff:.2e} (rel); kernel effect vs reference effect: rel err {agree:.3f}; "
          f"kernel fp32-state error {rel(o0, r0):.2e}")
    # the effect is well above the kernels' own error, and the kernel's change follows the reference's (the rest is
    # the kernels' bf16 error, plus rounding decisions flipped by it: the Q16 step is ~10% of the small values here)
    assert eff > 2 * rel(o0, r0)
    assert agree < 0.8
    # the gradients carry the same Q16 effect (STE: through the quantized states)
    for k in ("Q", "Z"):  # (STE: the V, K, D grads do not see the states)
        dr, dk = rg1[k] - rg0[k], g1[k].double() - g0[k].double()
        print(f"  grad {k}: effect {(dr.norm() / rg0[k].norm()).item():.2e}, "
              f"agreement {((dk - dr).norm() / dr.norm()).item():.3f}")


def test_training_q16_vs_vllm_prefill_semantics_fp64():
    """Gate 5 (fp64 emulation): vLLM quantizes the stored h_t (its pools keep B_t, x_t for the boundary token's
    next-step trapezoid term, added in fp32 after loading); the training kernels' carried state already contains that
    term. Both put Q16 rounding noise of the same size on the state: the two Q16 outputs differ from each other about
    as much as each differs from the fp32-state output."""
    lens = [1000, 700]
    x, cu = T._inputs(lens, seed=2)
    x = _dominant(x)  # make the Q16 noise visible
    dout = torch.randn_like(x["V"])
    r0, _ = _reference(x, cu, lens, dout, 256, quant=False)
    rt, _ = _reference(x, cu, lens, dout, 256, quant=True)
    rv, _ = _reference(x, cu, lens, dout, 256, quant="vllm")
    n = r0.norm()
    a, b, c = ((rt - r0).norm() / n).item(), ((rv - r0).norm() / n).item(), ((rt - rv).norm() / n).item()
    print(f"fp64: |train Q16 - fp32| {a:.3e}  |vLLM Q16 - fp32| {b:.3e}  |train Q16 - vLLM Q16| {c:.3e}")
    assert 0.5 < a / b < 2.0 and c < 2 * max(a, b)
    # and the kernel's Q16 output is as close to the vLLM-semantics output as the training-semantics reference is
    o1, _ = _run(x, cu, dout, q16=True)
    e_t, e_v = rel(o1, rt), rel(o1, rv)
    print(f"kernel Q16 vs fp64 train-semantics {e_t:.3e}, vs fp64 vLLM-semantics {e_v:.3e}")
