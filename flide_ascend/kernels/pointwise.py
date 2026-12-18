"""Optional inference-only Triton kernels for Ascend. Loaded on demand."""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _rounded(x, like):
    if like.dtype == tl.bfloat16:
        # Round to nearest, ties to even, including on interpreters that truncate.
        # Ascend 910B cannot lower a vector unsigned comparison via uint64.
        # Strip the sign for the NaN test and canonicalize before the rounding
        # add. Arithmetic right shift preserves the low bit used for ties.
        bits = x.to(tl.int32, bitcast=True)
        bits = tl.where((bits & 0x7fffffff) > 0x7f800000, 0x7fc00000, bits)
        rounded = (bits + 32767 + ((bits >> 16) & 1)) & -65536
        return rounded.to(tl.float32, bitcast=True)
    else:
        return x.to(like.dtype).to(tl.float32)


def _check(x, rank, *others):
    if x.ndim != rank or any(n == 0 for n in x.shape[1:]):
        raise ValueError("invalid row shape")
    if x.device.type != "npu" and not (x.device.type == "cpu" and os.getenv("TRITON_INTERPRET") == "1"):
        raise ValueError("requires Ascend or the CPU interpreter")
    for a in (x, *others):
        if a is not None and (a.device != x.device or a.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                              or (a.numel() and a.ndim and a.stride(-1) != 1)):
            raise ValueError("expected floating tensors on one device with contiguous last dimension")


def _weight(w, n):
    if w.shape != (n,):
        raise ValueError("expected a vector matching the row width")


@triton.jit
def _row(X, D, W, S, V, H, Y, sx, sd, eps, N: tl.constexpr, B: tl.constexpr,
         ADD: tl.constexpr, OFFSET: tl.constexpr, POST: tl.constexpr,
         SCALE: tl.constexpr, NEXT: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, B)
    m = j < N
    pos = i * N + j
    raw = tl.load(X + i * sx + j, m, 0.)
    x = raw.to(tl.float32)
    if ADD:
        x = _rounded(x + tl.load(D + i * sd + j, m, 0.).to(tl.float32), raw)
        tl.store(H + pos, x, m)
    w = tl.load(W + j, m, 0.).to(tl.float32)
    if OFFSET:
        w = w + 1.
    y = x * tl.rsqrt(tl.sum(x * x, 0) / N + eps) * w
    if POST:
        residual = tl.load(D + i * sd + j, m, 0.)
        y = y + residual.to(tl.float32)
        if SCALE:
            y = y * tl.load(S).to(tl.float32)
        h = _rounded(y, residual)
        tl.store(H + pos, h, m)
        if NEXT:
            v = tl.load(V + j, m, 0.).to(tl.float32)
            tl.store(Y + pos, _rounded(h * tl.rsqrt(tl.sum(h * h, 0) / N + eps) * v, residual), m)
    else:
        tl.store(Y + pos, _rounded(y, raw), m)


def rms_norm(x, w, eps, residual=None, offset=True):
    _check(x, 2, w, residual)
    t, n = x.shape
    _weight(w, n)
    add = residual is not None
    d = residual if add else x
    if d.shape != x.shape:
        raise ValueError("invalid residual")
    y = x.new_empty(x.shape)
    h = x.new_empty(x.shape) if add else y
    if t:
        _row[(t,)](x, d, w, w, w, h, y, x.stride(0), d.stride(0), eps, n,
                   triton.next_power_of_2(n), add, offset, False, False, False)
    return (h, y) if add else y


def sandwich(d, h, w1, eps, scale=None, w2=None):
    _check(d, 2, h, w1, scale, w2)
    t, n = d.shape
    _weight(w1, n)
    if h.shape != d.shape or (scale is not None and scale.numel() != 1):
        raise ValueError("invalid residual or layer scalar")
    if w2 is not None:
        _weight(w2, n)
    out = h.new_empty(h.shape)
    y = torch.empty_like(out) if w2 is not None else None
    if t:
        _row[(t,)](d, h, w1, scale if scale is not None else w1, w2 if w2 is not None else w1,
                   out, y if y is not None else out, d.stride(0), h.stride(0), eps, n,
                   triton.next_power_of_2(n), False, False, True, scale is not None, w2 is not None)
    return out, y


@triton.jit
def _glu(A, U, Y, sa, su, N: tl.constexpr, GELU: tl.constexpr, B: tl.constexpr):
    p = tl.program_id(0)
    row = p // tl.cdiv(N, B)
    col = (p % tl.cdiv(N, B)) * B + tl.arange(0, B)
    m = col < N
    raw = tl.load(A + row * sa + col, m, 0.)
    a = raw.to(tl.float32)
    u = tl.load(U + row * su + col, m, 0.).to(tl.float32)
    if GELU:
        z = 1.5957691216057308 * a * (1. + 0.044715 * a * a)
        # Avoid overflowing exp(-z) for large negative activations.
        g = a * tl.where(z < -88., 0., tl.sigmoid(tl.maximum(z, -88.)))
    else:
        g = a * tl.sigmoid(a)
    tl.store(Y + row * N + col, _rounded(g * u, raw), m)


def _apply_glu(a, u, gelu):
    _check(a, 2, u)
    if a.shape != u.shape:
        raise ValueError("invalid gate shape")
    t, n = a.shape
    y = a.new_empty(a.shape)
    if t:
        _glu[(t * triton.cdiv(n, 1024),)](a, u, y, a.stride(0), u.stride(0), n, gelu, 1024)
    return y


def swiglu(gu, n):
    if gu.shape[-1] != 2 * n:
        raise ValueError("expected packed gate and up projection")
    return _apply_glu(gu[:, :n], gu[:, n:], False)


def geglu(a, b):
    return _apply_glu(a, b, True)


@triton.jit
def _head(X, W, G, C, S, Y, sx, sh, sg, sgh, sc, ss, eps, T, BT: tl.constexpr,
          H: tl.constexpr, N: tl.constexpr, B: tl.constexpr, R: tl.constexpr,
          WEIGHT: tl.constexpr, OFFSET: tl.constexpr, GATE: tl.constexpr, SILU: tl.constexpr):
    p = (tl.program_id(0) * BT + tl.arange(0, BT))[:, None]
    row, head = p // H, p % H
    j = tl.arange(0, B)[None, :]
    m = (row < T) & (j < N)
    base = X + row * sx + head * sh
    raw = tl.load(base + j, m, 0.)
    x = raw.to(tl.float32)
    if GATE or SILU:
        gate_raw = tl.load(G + row * sg + head * sgh + j, m, 0.)
        g = gate_raw.to(tl.float32)
    if GATE:
        y = _rounded(x * tl.sigmoid(g), gate_raw)
    else:
        inv = tl.rsqrt(tl.sum(x * x, 1) / N + eps)[:, None]
        y = x * inv
        if WEIGHT:
            w = tl.load(W + j, j < N, 0.).to(tl.float32)
            if OFFSET:
                w = w + 1.
            y = y * w
        if SILU:
            y = y * (g * tl.sigmoid(g))
        if R > 0:
            first = j < R // 2
            k = tl.where(first, j + R // 2, j - R // 2)
            rot = (row < T) & (j < R)
            z = tl.load(base + k, rot, 0.).to(tl.float32) * inv
            if WEIGHT:
                wk = tl.load(W + k, j < R, 0.).to(tl.float32)
                if OFFSET:
                    wk = wk + 1.
                z = z * wk
            c = tl.load(C + row * sc + j, rot, 1.).to(tl.float32)
            s = tl.load(S + row * ss + j, rot, 0.).to(tl.float32)
            y = tl.where(rot, y * c + tl.where(first, -z, z) * s, y)
        y = _rounded(y, raw)
    tl.store(Y + p * N + j, y, m)


def _heads(x, eps, w=None, cos=None, sin=None, offset=False, g=None, silu=False):
    _check(x, 3, w, cos, sin, g)
    t, h, n = x.shape
    if w is not None:
        _weight(w, n)
    if (cos is None) != (sin is None):
        raise ValueError("expected paired rotary tables")
    r = 0
    if cos is not None:
        if cos.ndim != 2 or cos.shape != sin.shape or cos.shape[0] != t:
            raise ValueError("invalid rotary tables")
        r = cos.size(-1)
        if r % 2 or r > n or (not offset and r != n):
            raise ValueError("invalid rotary width")
    if g is not None and g.shape != x.shape:
        raise ValueError("invalid head gate")
    gate_only = g is not None and not silu
    out = (g if gate_only else x).new_empty(x.shape)
    if t:
        z = x if g is None else g
        c, s = (x, x) if cos is None else (cos, sin)
        block = triton.next_power_of_2(n)
        rows = max(1, min(32, 2048 // block))
        _head[(triton.cdiv(t * h, rows),)](x, x if w is None else w, z, c, s, out, x.stride(0), x.stride(1),
                        z.stride(0), z.stride(1), c.stride(0), s.stride(0), eps, t, rows, h, n,
                        block, r, w is not None, offset, gate_only, silu)
    return out if g is None else out.flatten(1)


def gated_rms(o, z, w, eps):
    t, h, n = o.shape
    if z.shape != (t, h * n):
        raise ValueError("invalid packed gate")
    return _heads(o, eps, w, g=z.view(t, h, n), silu=True)


def gate(o, g):
    return _heads(o, 0., g=g)


def norm_rope(x, cos, sin, w, eps):
    return _heads(x, eps, w, cos, sin, offset=True)


def qk_norm_rope(q, k, cos, sin, wq, wk, eps):
    return norm_rope(q, cos, sin, wq, eps), norm_rope(k, cos, sin, wk, eps)


def gemma_norm_rope(x, cos, sin, w, eps):
    return _heads(x, eps, w, cos, sin)
