"""Optional inference kernels for the remaining projections, image filter and GDN."""

import torch
import triton
import triton.language as tl

from .pointwise import _check, _rounded


@triton.jit
def _mm(X, W, Y, M, N, K, xs, ws, ys, ym, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        a = tl.load(X + i[:, None] * xs + k[None, :], (i[:, None] < M) & (k[None, :] < K), 0.0)
        b = tl.load(W + j[:, None] * ws + k[None, :], (j[:, None] < N) & (k[None, :] < K), 0.0)
        acc = tl.dot(a.to(tl.float32), tl.trans(b.to(tl.float32)), acc, input_precision="ieee")
    tl.store(
        Y + i[:, None] * ys + j[None, :] * ym,
        _rounded(acc, tl.full((BM, BN), 0.0, X.dtype.element_ty)),
        (i[:, None] < M) & (j[None, :] < N),
    )


def fixed_mm(x, w, out):
    if not out.numel():
        return out
    if not x.size(1):
        return out.zero_()
    if x.stride(1) != 1:
        x = x.contiguous()
    if w.stride(1) != 1:
        w = w.contiguous()
    _check(x, 2, w)
    _mm[(triton.cdiv(len(x), 16), triton.cdiv(len(w), 32))](
        x, w, out, len(x), len(w), x.size(1), x.stride(0), w.stride(0), *out.stride(), 16, 32, 32
    )
    return out


@triton.jit
def _quant(X, Y, S, sx, N: tl.constexpr, B: tl.constexpr, SWIGLU: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    raw = tl.load(X + i * sx + j, j < N, 0.0)
    x = raw.to(tl.float32)
    if SWIGLU:
        up = tl.load(X + i * sx + N + j, j < N, 0.0).to(tl.float32)
        # Match the activation storage rounding before computing the scale.
        x = _rounded(x * tl.sigmoid(x) * up, raw)
    scale = tl.maximum(1.0e-12, tl.max(tl.abs(x), 0)) * (1.0 / 448.0)
    has_nan = tl.max(tl.abs(x).to(tl.int32, bitcast=True), 0) > 2139095040
    scale = tl.where(has_nan, float("nan"), scale)
    tl.store(S + i, scale)
    # Encode E4M3FN into bytes. Round subnormals and normals to nearest even.
    finite = tl.abs(x) < float("inf")
    y = tl.minimum(tl.where(finite, tl.abs(x), 0.0) / tl.where(has_nan, 1.0, scale), 448.0)
    exponent = tl.maximum((y.to(tl.int32, bitcast=True) >> 23) - 127, -6)
    factor = ((130 - exponent) << 23).to(tl.float32, bitcast=True)
    scaled = y * factor
    base = scaled.to(tl.int32)
    rem = scaled - base.to(tl.float32)
    inc = (rem > 0.5) | ((rem == 0.5) & ((base & 1) != 0))
    code = ((exponent + 6) << 3) + base + inc.to(tl.int32)
    sign = (x.to(tl.uint32, bitcast=True) >> 24) & 128
    bits = tl.where(tl.abs(x) < float("inf"), code, 127)
    bits = tl.where(has_nan, 127, bits)
    tl.store(Y + i * N + j, (bits | sign).to(tl.uint8), j < N)


def fp8_rows(x):
    if x.stride(-1) != 1:
        x = x.contiguous()
    _check(x, 2)
    return _quantize(x, x.size(1), False)


def swiglu_quantize(gu, width):
    _check(gu, 2)
    if not 0 < width <= 4096 or gu.size(1) != 2 * width:
        raise ValueError("expected two packed projections of width up to 4096")
    return _quantize(gu, width, True)


def _quantize(x, d, swiglu):
    n = len(x)
    y = torch.empty((n, d), dtype=torch.uint8, device=x.device)
    scale = torch.empty((n, 1), device=x.device, dtype=torch.float32)
    if n:
        _quant[(n,)](x, y, scale, x.stride(0), d, triton.next_power_of_2(d), swiglu)
    return y.view(torch.float8_e4m3fn), scale


@triton.jit(do_not_specialize=["K"])
def _resample(X, I, W, Y, s0, s1, s2, n, t, K, SHIFT: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1) * B + tl.arange(0, B)
    acc = tl.zeros((B,), tl.int32)
    for k in range(K):
        pos = j * K + k
        idx = tl.load(I + pos, j < t, 0)
        weight = tl.load(W + pos, j < t, 0)
        v = tl.load(X + (i // n) * s0 + (i % n) * s1 + idx * s2, j < t, 0)
        acc += v.to(tl.int32) * weight
    val = (acc + (1 << (SHIFT - 1))) >> SHIFT
    tl.store(Y + i * t + j, tl.minimum(255, tl.maximum(0, val)), j < t)


def resample(x, idx, w, shift):
    c, n, _ = x.shape
    t, k = idx.shape
    out = x.new_empty(c, n, t)
    _resample[(c * n, triton.cdiv(t, 128))](x, idx, w, out, *x.stride(), n, t, k, shift, 128)
    return out


@triton.jit
def _gates(A, B, L, D, G, Y, T, H: tl.constexpr, N: tl.constexpr):
    j = tl.program_id(0) * N + tl.arange(0, N)
    valid = j < T
    a = tl.load(A + j, valid, 0.0).to(tl.float32)
    b = tl.load(B + j, valid, 0.0)
    z = a + tl.load(D + j % H).to(tl.float32)
    e = tl.exp(-tl.abs(z))
    sp = tl.maximum(z, 0.0) + tl.where(e < 0.0003, e, tl.log(1.0 + e))
    g = -tl.exp(tl.load(L + j % H).to(tl.float32)) * sp
    tl.store(G + j, g, valid)
    tl.store(Y + j, tl.sigmoid(b.to(tl.float32)), valid)


def decay_beta(a, b, log, dt):
    _check(a, 3, b, log, dt)
    if a.shape != b.shape or log.shape != dt.shape or log.shape != (a.shape[-1],):
        raise ValueError("invalid decay projection")
    g = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    y = torch.empty_like(g)
    if a.numel():
        _gates[(triton.cdiv(a.numel(), 256),)](
            a.contiguous(), b.contiguous(), log, dt, g, y, a.numel(), a.size(-1), 256
        )
    return g, y


@triton.jit
def _solve(L, R, Y, T, D, BS: tl.constexpr, BD: tl.constexpr):
    h = tl.program_id(0)
    j = tl.program_id(1) * BD + tl.arange(0, BD)
    i = tl.arange(0, BS)
    mask = (i[:, None] < T) & (j[None, :] < D)
    offset = (h * T + i[:, None]) * D + j[None, :]
    # Eliminate a column at a time in registers. No inverse or matrix powers.
    z = tl.load(R + offset, mask, 0.0).to(tl.float32)
    for row in range(T):
        x = tl.sum(tl.where(i[:, None] == row, z, 0.0), 0)
        col = tl.load(L + (h * T + i) * T + row, (i > row) & (i < T), 0.0)
        z = z - col[:, None] * x[None, :]
    tl.store(Y + offset, z, mask)


def solve(lower, rhs):
    _check(rhs, 4, lower)
    b, h, t, d = rhs.shape
    if lower.shape != (b, h, t, t) or rhs.dtype != torch.float32 or lower.dtype != rhs.dtype:
        raise ValueError("expected FP32 triangular system")
    out = torch.empty_like(rhs, memory_format=torch.contiguous_format)
    # Short branches can keep more output columns in one program.
    cols = 128 if t <= 8 else 16
    if not b:
        return out
    _solve[(b * h, triton.cdiv(d, cols))](
        lower.contiguous(), rhs.contiguous(), out, t, d, triton.next_power_of_2(t), cols
    )
    return out


@triton.jit
def _state(K, G, U, S, Y, T, D, V, BT: tl.constexpr, BD: tl.constexpr, BV: tl.constexpr):
    h = tl.program_id(0)
    i = tl.program_id(1) * BD + tl.arange(0, BD)
    j = tl.program_id(2) * BV + tl.arange(0, BV)
    t = tl.arange(0, BT)
    pos = (h * D + i[:, None]) * V + j[None, :]
    mask = (i[:, None] < D) & (j[None, :] < V)
    last = tl.load(G + h * T + T - 1)
    decay = tl.exp(last - tl.load(G + h * T + t, t < T, last))
    key = tl.load(K + (h * T + t[:, None]) * D + i[None, :], (t[:, None] < T) & (i[None, :] < D), 0.0)
    update = tl.load(U + (h * T + t[:, None]) * V + j[None, :], (t[:, None] < T) & (j[None, :] < V), 0.0)
    prev = tl.load(S + pos, mask, 0.0)
    delta = tl.dot(tl.trans(key * decay[:, None]), update, input_precision="ieee")
    tl.store(Y + pos, prev * tl.exp(last) + delta, mask)


def update_state(k, g, u, state):
    b, h, t, d = k.shape
    v = u.size(-1)
    if min(h, t, d, v) < 1 or g.shape != (b, h, t) or u.shape != (b, h, t, v) or state.shape != (b, h, d, v):
        raise ValueError("invalid state layout")
    if any(x.device != k.device or x.dtype != torch.float32 for x in (k, g, u, state)):
        raise ValueError("expected FP32 state operands on one device")
    out = state.new_empty(state.shape)
    bd, bv = (64, 64) if t <= 16 else (16, 32)
    if not b:
        return out
    _state[(b * h, triton.cdiv(d, bd), triton.cdiv(v, bv))](
        k.contiguous(),
        g.contiguous(),
        u.contiguous(),
        state.contiguous(),
        out,
        t,
        d,
        v,
        max(16, triton.next_power_of_2(t)),
        bd,
        bv,
    )
    return out


@triton.jit
def _slots(
    Q,
    K,
    V,
    G,
    B,
    CU,
    Parents,
    Initial,
    S,
    Y,
    first,
    root_count,
    scale,
    H: tl.constexpr,
    KH: tl.constexpr,
    D: tl.constexpr,
    VW: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    INIT: tl.constexpr,
    SAVE: tl.constexpr,
):
    slot = first + tl.program_id(0)
    h = tl.program_id(1)
    j = tl.program_id(2) * BV + tl.arange(0, BV)
    i = tl.arange(0, BD)
    mask = (i[:, None] < D) & (j[None, :] < VW)
    pos = (h * D + i[:, None]) * VW + j[None, :]
    if INIT:
        parent = tl.load(Parents + slot - root_count)
        state = tl.load(Initial + parent * H * D * VW + pos, mask, 0.0).to(tl.float32)
    else:
        state = tl.zeros((BD, BV), tl.float32)
    lo = tl.load(CU + slot)
    hi = tl.load(CU + slot + 1)
    for t in range(lo, hi):
        off = (t * KH + h // (H // KH)) * D + i
        q = tl.load(Q + off, i < D, 0.0).to(tl.float32)
        k = tl.load(K + off, i < D, 0.0).to(tl.float32)
        v = tl.load(V + (t * H + h) * VW + j, j < VW, 0.0)
        state = state * tl.exp(tl.load(G + t * H + h).to(tl.float32))
        delta = (v.to(tl.float32) - tl.sum(state * k[:, None], 0)) * tl.load(B + t * H + h).to(tl.float32)
        state = state + k[:, None] * delta[None, :]
        y = tl.sum(state * q[:, None], 0) * scale
        tl.store(Y + (t * H + h) * VW + j, _rounded(y, v), j < VW)
    if SAVE:
        tl.store(S + slot * H * D * VW + pos, state, mask)


def slot_scan(q, k, v, g, beta, cu, levels, parents, resume, resume_idx):
    _, t, h, width = v.shape
    kh, d = q.shape[-2:]
    if (
        not kh
        or not h
        or h % kh
        or q.shape != k.shape
        or q.shape != (1, t, kh, d)
        or beta.shape != (1, t, h)
        or g.shape != beta.shape
        or min(d, width) < 1
        or any(x.device != v.device for x in (q, k, g, beta))
    ):
        raise ValueError("invalid slot operands")
    shape = (h, d, width)
    if resume is not None:
        if (
            resume.shape[1:] != shape
            or resume.ndim != 4
            or resume.device != v.device
            or resume_idx.shape != (levels[0],)
            or any(not 0 <= i < len(resume) for i in resume_idx.tolist())
        ):
            raise ValueError("invalid resume bank")
        resume = resume.contiguous()
        resume_idx = resume_idx.to(device=v.device, dtype=torch.int32).contiguous()
    states = torch.empty((sum(levels), *shape), device=v.device, dtype=torch.float32)
    out = v.new_empty(v.shape)
    if cu.ndim != 1 or cu.dtype not in (torch.int32, torch.int64):
        raise ValueError("integer slot offsets required")
    args = [x.contiguous() for x in (q, k, v, g, beta)]
    cu = cu.to(device=v.device, dtype=torch.int32).contiguous()
    ids = torch.tensor(parents, device=v.device, dtype=torch.int32)
    first = 0
    # Kernels within a level share read-only parents. Launch order separates levels.
    for depth, count in enumerate([*levels, len(cu) - 1 - sum(levels)]):
        if not count:
            continue
        if depth and any(not 0 <= i < first for i in parents[first - levels[0] : first - levels[0] + count]):
            raise ValueError("GDN parent must be from an earlier level")
        initial = states if depth else resume
        _slots[(count, h, triton.cdiv(width, 16))](
            *args,
            cu,
            ids if depth else resume_idx,
            initial,
            states,
            out,
            first,
            levels[0] if depth else 0,
            d**-0.5,
            h,
            kh,
            d,
            width,
            triton.next_power_of_2(d),
            16,
            initial is not None,
            depth < len(levels),
        )
        first += count
    return out, states


@triton.jit
def _split(P, A, B, s, T, H: tl.constexpr):
    j = tl.program_id(0) * 256 + tl.arange(0, 256)
    m = j < T
    off = (j // H) * s + j % H
    a = tl.load(P + off + H, m, 0.0)
    z = tl.load(P + off, m, 0.0).to(tl.float32)
    tl.store(A + j, a, m)
    tl.store(B + j, tl.sigmoid(z), m)


def split_gates(p, nv):
    p = p[:, -2 * nv :].contiguous()
    a = p.new_empty(1, len(p), nv)
    beta = torch.empty_like(a, dtype=torch.float32)
    if len(p):
        _split[(triton.cdiv(a.numel(), 256),)](p, a, beta, p.stride(0), a.numel(), nv)
    return a, beta


@triton.jit
def _history(X, F, I, Old, Y, T, S, sx, K: tl.constexpr, D: tl.constexpr, W: tl.constexpr, HAS: tl.constexpr):
    t = tl.program_id(0)
    start = tl.program_id(1) * D
    j = tl.arange(0, W)
    c = start + j
    mask = (j < D) & (c < K)
    raw = tl.load(X + t * sx + c, mask, 0.0)
    z = raw.to(tl.float32) * tl.load(F + c * 4 + 3, mask, 0.0).to(tl.float32)
    for a in tl.static_range(3):
        r = tl.load(I + a * T + t + tl.zeros((W,), tl.int32))
        x = tl.load(X + r * sx + c, mask & (r >= 0) & (r < T), 0.0).to(tl.float32)
        if HAS:
            x = x + tl.load(Old + (r - T) * K + c, mask & (r >= T) & (r < T + S), 0.0).to(tl.float32)
        z = z + x * tl.load(F + c * 4 + 2 - a, mask, 0.0).to(tl.float32)
    tl.store(Y + t * K + c, _rounded(z * tl.sigmoid(z), raw), mask)


def history_conv(x, w, src, kd, vd, saved):
    width = 2 * kd + vd
    if (
        x.ndim != 2
        or w.device != x.device
        or src.shape != (3, len(x))
        or src.dtype not in (torch.int32, torch.int64)
        or (saved is not None and (saved.ndim != 2 or saved.shape[1] != width or saved.device != x.device))
    ):
        raise ValueError("invalid saved convolution bank")
    out = x.new_empty(len(x), width)
    n = 0 if saved is None else len(saved)
    if len(x):
        _history[(len(x), triton.cdiv(width, 128))](
            x.contiguous(),
            w.contiguous(),
            src.to(x.device).contiguous(),
            None if saved is None else saved.contiguous(),
            out,
            len(x),
            n,
            x.size(1),
            width,
            128,
            128,
            saved is not None,
        )
    return out


@triton.jit
def _chunk(
    A, K, V, S, G, B, L, O, T, D, W, BT: tl.constexpr, BD: tl.constexpr, BV: tl.constexpr, PRE: tl.constexpr
):
    # A is the key in the triangular system and the scaled query in readout.
    h = tl.program_id(0)
    tile = tl.program_id(1)
    i = tl.arange(0, BT)
    j = tile * BV + tl.arange(0, BV)
    d = tl.arange(0, BD)
    active = i < T
    dst = (h * T + i[:, None]) * W + j[None, :]
    mask = active[:, None] & (j[None, :] < W)
    off = (h * T + i[:, None]) * D + d[None, :]
    valid = active[:, None] & (d[None, :] < D)
    x = tl.load(A + off, valid, 0.0)
    if PRE:
        beta = tl.load(B + h * T + i, active, 0.0)
        x = x * beta[:, None]
    state = tl.load(S + (h * D + d[:, None]) * W + j[None, :], (d[:, None] < D) & (j[None, :] < W), 0.0)
    log = tl.load(G + h * T + i, active, 0.0)
    init = tl.dot(x, state, input_precision="ieee") * tl.exp(log)[:, None]
    v = tl.load(V + dst, mask, 0.0).to(tl.float32)
    if PRE:
        z = beta[:, None] * v - init
    if (tile == 0) | (not PRE):
        k = tl.load(K + off, valid, 0.0)
        causal = (i[:, None] >= i[None, :]) & active[:, None] & active[None, :]
        bias = tl.where(causal, log[:, None] - log[None, :], -float("inf"))
        lower = tl.dot(x, tl.trans(k), input_precision="ieee") * tl.exp(bias)
        if PRE:
            tl.store(L + (h * T + i[:, None]) * T + i[None, :], lower, active[:, None] & active[None, :])
        else:
            result = init + tl.dot(lower, v, input_precision="ieee")
            tl.store(O + dst, result, mask)
    if PRE:
        tl.store(O + dst, z, mask)


def chunk_output(query, key, value, state, decay_log, beta):
    b, h, t, d = key.shape
    v = value.size(-1)
    if (
        not 1 <= t <= 64
        or query.shape != key.shape
        or value.shape != (b, h, t, v)
        or state.shape != (b, h, d, v)
        or decay_log.shape != (b, h, t)
        or beta.shape != (b, h, t, 1)
        or not min(h, d, v)
        or any(
            x.device != key.device or x.dtype != torch.float32
            for x in (query, key, value, state, decay_log, beta)
        )
    ):
        raise ValueError("invalid FP32 chunk operands")
    if not b:
        return value.new_empty(value.shape), value.new_empty(value.shape)
    key = key.contiguous()
    state = state.contiguous()
    beta = beta.contiguous()
    decay_log = decay_log.contiguous()
    lower = key.new_empty(b, h, t, t)
    rhs = key.new_empty(b, h, t, v)
    y = torch.empty_like(rhs)
    cols = 64 if t <= 16 else 32
    dims = (t, d, v, max(16, triton.next_power_of_2(t)), max(16, triton.next_power_of_2(d)), cols)
    grid = (b * h, triton.cdiv(v, cols))
    _chunk[grid](key, key, value.contiguous(), state, decay_log, beta, lower, rhs, *dims, True)
    update = solve(lower, rhs)
    _chunk[grid](query.contiguous(), key, update, state, decay_log, beta, lower, y, *dims, False)
    return y, update
