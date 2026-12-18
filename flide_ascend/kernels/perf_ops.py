"""Opt-in inference kernels. Import only when a performance flag is enabled."""

import torch
import triton
import triton.language as tl

from . import attention_math
from .pointwise import _check, _rounded


@triton.jit(do_not_specialize=["T"])
def _fork(
    Q,
    K,
    V,
    PK,
    PV,
    Mask,
    Out,
    sq0,
    sq1,
    sq2,
    sk0,
    sk1,
    sk2,
    sv0,
    sv1,
    sv2,
    sp1,
    sp2,
    su1,
    su2,
    sm0,
    sm1,
    sm2,
    sm3,
    scale,
    P,
    T,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    W: tl.constexpr,
    MODE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    # A 512-wide score needs the full key, but each program can accumulate
    # only half the value channels to fit the 910B2 unified buffer.
    PARTS: tl.constexpr = 2 if W > 256 else 1
    r = (tl.program_id(2) // PARTS) * M + tl.arange(0, M)
    vd = (tl.program_id(2) % PARTS) * (W // PARTS) + tl.arange(0, W // PARTS)
    d = tl.arange(0, W // PARTS)
    head = h * G + r // T
    t = r % T
    q_base = Q + b * sq0 + head[:, None] * sq1 + t[:, None] * sq2
    peak = tl.full((M,), -float("inf"), tl.float32)
    total = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, W // PARTS), tl.float32)
    for bank in tl.static_range(2):
        if bank == 0:
            keys = PK + h * sp1
            vals = PV + h * su1
            ks = sp2
            vs = su2
            size = P
            base = 0
        else:
            keys = K + b * sk0 + h * sk1
            vals = V + b * sv0 + h * sv1
            ks = sk2
            vs = sv2
            size = T
            base = P
        for start in range(0, size, N):
            j = start + tl.arange(0, N)
            scores = tl.zeros((M, N), tl.float32)
            bad_key = tl.full((N,), False, tl.int1)
            for group in tl.static_range(PARTS):
                col = group * (W // PARTS) + d
                q = tl.load(
                    q_base + col[None, :],
                    (r[:, None] < G * T) & (col[None, :] < D),
                    0.0,
                )
                k = tl.load(
                    keys + j[:, None] * ks + col[None, :],
                    (j[:, None] < size) & (col[None, :] < D),
                    0.0,
                )
                clean, invalid = attention_math.clean_keys(k.to(tl.float32))
                bad_key = bad_key | invalid
                scores += tl.dot(
                    q.to(tl.float32), tl.trans(clean), input_precision="ieee"
                )
            scores *= scale
            value = tl.load(
                vals + j[:, None] * vs + vd[None, :],
                (j[:, None] < size) & (vd[None, :] < D),
                0.0,
            )
            allowed = (r[:, None] < G * T) & (j[None, :] < size)
            if MODE == 0:
                allowed = allowed & (j[None, :] + base <= P + t[:, None])
            else:
                m = tl.load(
                    Mask
                    + b * sm0
                    + head[:, None] * sm1
                    + t[:, None] * sm2
                    + (j[None, :] + base) * sm3,
                    allowed,
                    0,
                )
                scores, allowed = attention_math.apply_mask(scores, allowed, m, MODE)
            peak, total, acc = attention_math.online_step(
                scores, allowed, value.to(tl.float32), bad_key, peak, total, acc
            )
    out = acc / tl.maximum(total, 1.0)[:, None]
    tl.store(
        Out + ((b * H + head[:, None]) * T + t[:, None]) * D + vd[None, :],
        _rounded(out, tl.full((M, W // PARTS), 0.0, Q.dtype.element_ty)),
        (r[:, None] < G * T) & (vd[None, :] < D),
    )


def fork_attention(q, k, v, mask, scale, prefix):
    pk, pv = prefix
    _check(q, 4, k, v, pk, pv)
    b, h, t, d = q.shape
    if (
        k.ndim != 4
        or pk.ndim != 4
        or not k.size(1)
        or h % k.size(1)
        or k.shape != (b, k.size(1), t, d)
        or k.shape != v.shape
        or pk.shape != pv.shape
        or pk.shape != (1, k.size(1), pk.size(2), d)
        or d > 512
        or any(a.dtype != q.dtype for a in (k, v, pk, pv))
    ):
        raise ValueError("invalid terminal fork layout")
    mode = 0
    if mask is not None:
        if mask.device != q.device or not (
            mask.dtype == torch.bool or mask.is_floating_point()
        ):
            raise ValueError("invalid fork mask")
        mode = 1 if mask.dtype == torch.bool else 2
        mask = mask.expand(b, h, t, pk.size(2) + t)
    g = h // k.size(1)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if b:
        _fork[(b, k.size(1), triton.cdiv(g * t, 16) * (2 if d > 256 else 1))](
            q,
            k,
            v,
            pk,
            pv,
            mask,
            out,
            *q.stride()[:3],
            *k.stride()[:3],
            *v.stride()[:3],
            *pk.stride()[1:3],
            *pv.stride()[1:3],
            *(mask.stride() if mode else (0,) * 4),
            float(scale),
            pk.size(2),
            t,
            h,
            g,
            d,
            16,
            16
            if d > 128
            else 32,  # Bound key and value tiles for wide attention heads.
            max(16, triton.next_power_of_2(d)),
            mode,
        )
    return out


@triton.jit
def _prepare(
    X,
    F,
    Y,
    sb,
    sc,
    st,
    L,
    T,
    KH: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    TIME_MAJOR: tl.constexpr,
    FULL: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = tl.program_id(2) * R + tl.arange(0, R)
    d = tl.arange(0, W)
    # Each input head is filtered once. Group expansion only touches stores.
    c = h * D + d
    valid = (t[:, None] < T) & (d[None, :] < D)
    z = tl.zeros((R, W), tl.float32)
    # Read all four adjacent taps in one contiguous tile, not four strided gathers.
    taps = tl.arange(0, W * 4)
    if D == W:
        filt = tl.load(F + h * D * 4 + taps)
    else:
        filt = tl.load(F + h * D * 4 + taps, taps < D * 4, 0.0)
    even, odd = tl.split(tl.reshape(filt, (W, 2, 2)))
    f0, f2 = tl.split(even)
    f1, f3 = tl.split(odd)
    weights = (f0, f1, f2, f3)
    for i in tl.static_range(4):
        pos = L - T + t - i
        # Tile the contiguous dimension of the original layout. Cache updates
        # may supply B,C,T instead of the projection's B,T,C storage.
        if TIME_MAJOR:
            ptr = X + b * sb + c[None, :] * sc + pos[:, None] * st
            if FULL and i == 0:
                raw = tl.load(ptr)
            else:
                raw = tl.load(ptr, valid & (pos[:, None] >= 0), 0.0)
        else:
            ptr = X + b * sb + c[:, None] * sc + pos[None, :] * st
            raw = tl.trans(
                tl.load(
                    ptr, (d[:, None] < D) & (t[None, :] < T) & (pos[None, :] >= 0), 0.0
                )
            )
        weight = weights[3 - i]
        z = z + raw.to(tl.float32) * weight[None, :].to(tl.float32)
    # Flide applies SiLU to the FP32 sum, then rounds before Q/K normalization.
    z = _rounded(z * tl.sigmoid(z), raw)
    if h < 2 * KH:
        z = _rounded(z * tl.rsqrt(tl.sum(z * z, 1) + 1e-6)[:, None], raw)
        for j in tl.static_range(H // KH):
            dst = (
                (h // KH * tl.num_programs(0) * T + b * T + t) * H
                + (h % KH) * (H // KH)
                + j
            )
            if FULL:
                tl.store(Y + dst[:, None] * D + d[None, :], z)
            else:
                tl.store(Y + dst[:, None] * D + d[None, :], z, valid)
    else:
        dst = (2 * tl.num_programs(0) * T + b * T + t) * H + h - 2 * KH
        if FULL:
            tl.store(Y + dst[:, None] * D + d[None, :], z)
        else:
            tl.store(Y + dst[:, None] * D + d[None, :], z, valid)


def gdn_prepare(x, weight, length, key_heads, heads, dim):
    if (
        x.ndim != 3
        or x.device != weight.device
        or x.dtype != weight.dtype
        or not weight.is_contiguous()
    ):
        raise ValueError("invalid convolution tensors")
    _check(weight, 3)
    b, c, l = x.shape
    if (
        not 0 < length <= l
        or min(b, key_heads, heads, dim) < 1
        or heads % key_heads
        or c != (2 * key_heads + heads) * dim
        or weight.shape != (c, 1, 4)
    ):
        raise ValueError("invalid GDN layout")
    # Only irregular layouts require packing; both usual strides run directly.
    if x.stride(1) != 1 and x.stride(2) != 1:
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
    width = triton.next_power_of_2(dim)
    y = x.new_empty(3, b * length, heads, dim)
    # Reuse filters across two 16-token tiles on contiguous, full prefill.
    rows = 32 if x.stride(1) == 1 and width <= 128 and length % 32 == 0 else 16
    _prepare[(b, 2 * key_heads + heads, triton.cdiv(length, rows))](
        x,
        weight,
        y,
        *x.stride(),
        l,
        length,
        key_heads,
        heads,
        dim,
        width,
        rows,
        x.stride(1) == 1,
        dim == width and length % rows == 0,
    )
    return y.unbind()


@triton.jit
def _norm(
    X,
    R,
    A,
    B,
    H,
    Y,
    sx,
    sr,
    eps,
    N,
    D: tl.constexpr,
    W: tl.constexpr,
    ADD: tl.constexpr,
    ROWS: tl.constexpr,
    FULL: tl.constexpr,
    NATIVE_BF16: tl.constexpr = False,
):
    i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    j = tl.arange(0, W)
    valid = (i[:, None] < N) & (j[None, :] < D)
    ptr = X + i[:, None] * sx + j[None, :]
    if FULL:
        raw = tl.load(ptr)
    else:
        raw = tl.load(ptr, valid, 0.0)
    x = raw.to(tl.float32)
    dst = i[:, None] * D + j[None, :]
    if ADD:
        residual = R + i[:, None] * sr + j[None, :]
        if FULL:
            r = tl.load(residual)
        else:
            r = tl.load(residual, valid, 0.0)
        merged = x + r.to(tl.float32)
        if NATIVE_BF16:
            # Keep the residual rounding boundary before computing the mean.
            saved = merged.to(tl.bfloat16, fp_downcast_rounding="rtne")
            x = saved.to(tl.float32)
        else:
            x = _rounded(merged, raw)
            saved = x
        if FULL:
            tl.store(H + dst, saved)
        else:
            tl.store(H + dst, saved, valid)
    diff = x - (tl.sum(x, 1) / D)[:, None]
    if D != W:
        diff = tl.where(valid, diff, 0.0)
    z = diff * tl.rsqrt(tl.sum(diff * diff, 1) / D + eps)[:, None]
    w = tl.load(A + j, j < D, 0.0).to(tl.float32)
    bias = tl.load(B + j, j < D, 0.0).to(tl.float32)
    affine = z * w[None, :] + bias[None, :]
    if NATIVE_BF16:
        out = affine.to(tl.bfloat16, fp_downcast_rounding="rtne")
    else:
        out = _rounded(affine, raw)
    if FULL:
        tl.store(Y + dst, out)
    else:
        tl.store(Y + dst, out, valid)


def vision_layer_norm(x, w, b, eps, residual=None):
    _check(x, 2, w, b, residual)
    n, d = x.shape
    if (
        w.shape != (d,)
        or b.shape != (d,)
        or (residual is not None and residual.shape != x.shape)
    ):
        raise ValueError("invalid vision norm layout")
    y = x.new_empty(x.shape)
    h = None if residual is None else x.new_empty(x.shape)
    if n:
        # Share the affine parameters within a tile, limiting live FP32 elements.
        width = triton.next_power_of_2(d)
        rows = min(4, max(1, 4096 // width))
        _norm[(triton.cdiv(n, rows),)](
            x,
            residual,
            w,
            b,
            h,
            y,
            x.stride(0),
            0 if h is None else residual.stride(0),
            eps,
            n,
            d,
            width,
            h is not None,
            rows,
            n % rows == 0 and d == width,
            x.device.type == "npu" and x.dtype == torch.bfloat16,
        )
    return y if h is None else (h, y)


@triton.jit
def _rotate(
    X,
    C,
    S,
    Y,
    sc,
    ss,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    GROUP: tl.constexpr,
    ROWS: tl.constexpr,
):
    # ROWS divides the token count. Each angle is loaded once per head group.
    t = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    head = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    j = tl.arange(0, W)
    m = j < D // 2
    live = (head[None, :, None] < H) & m[None, None, :]
    cos = C + t[:, None] * sc + j[None, :]
    sin = S + t[:, None] * ss + j[None, :]
    c0 = tl.load(cos, m[None, :], 0.0).to(tl.float32)
    s0 = tl.load(sin, m[None, :], 0.0).to(tl.float32)
    c1 = tl.load(cos + D // 2, m[None, :], 0.0).to(tl.float32)
    s1 = tl.load(sin + D // 2, m[None, :], 0.0).to(tl.float32)
    off = head[None, :, None] * D + j[None, None, :]
    for a in tl.static_range(2):
        ptr = X + (t[:, None, None] * 3 + a) * H * D + off
        dst = Y + (a * tl.num_programs(0) * ROWS + t[:, None, None]) * H * D + off
        if H % GROUP == 0 and D == W * 2:
            left = tl.load(ptr)
            right = tl.load(ptr + D // 2)
        else:
            left = tl.load(ptr, live, 0.0)
            right = tl.load(ptr + D // 2, live, 0.0)
        x = left.to(tl.float32)
        y = right.to(tl.float32)
        lo = _rounded(x * c0[:, None, :] - y * s0[:, None, :], left)
        hi = _rounded(y * c1[:, None, :] + x * s1[:, None, :], right)
        if H % GROUP == 0 and D == W * 2:
            tl.store(dst, lo)
            tl.store(dst + D // 2, hi)
        else:
            tl.store(dst, lo, live)
            tl.store(dst + D // 2, hi, live)


def vision_rope(qkv, cos, sin):
    _check(qkv, 4, cos, sin)
    t, p, h, d = qkv.shape
    if (
        not qkv.is_contiguous()
        or p != 3
        or d % 2
        or cos.shape != (t, d)
        or sin.shape != cos.shape
    ):
        raise ValueError("invalid rotary layout")
    y = qkv.new_empty(2, t, h, d)
    if t:
        width = triton.next_power_of_2(d // 2)
        group = min(triton.next_power_of_2(h), max(1, 512 // width))
        rows = 2 if t % 2 == 0 and group * width <= 512 else 1
        _rotate[(t // rows, triton.cdiv(h, group))](
            qkv, cos, sin, y, cos.stride(0), sin.stride(0), h, d, width, group, rows
        )
    return y.unbind()
