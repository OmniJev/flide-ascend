"""Device tile construction and two-bank packed attention."""

import torch
import triton
import triton.language as tl

from . import attention_math
from .pointwise import _rounded


@triton.jit
def _starts(A, B, C, D, S, T, BRANCH: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    mask = i < T
    prev = tl.maximum(i - 1, 0)
    a = tl.load(A + i, mask, 0)
    b = tl.load(B + i, mask, 0)
    c = tl.load(C + i, mask, 0)
    d = tl.load(D + i, mask, 0)
    p = tl.load(A + prev, mask, 0)
    q = tl.load(B + prev, mask, 0)
    r = tl.load(C + prev, mask, 0)
    s = tl.load(D + prev, mask, 0)
    split = (a != p) | ((c < d) != (r < s))
    if BRANCH:
        split = split | ((c != r) & (c < d))
    start = ((a < b) != (p < q)) | (split & (a < b))
    tl.store(S + i, tl.where(start, i, 0), mask)


@triton.jit
def _tiles(A, B, C, D, Ids, Out, T, M: tl.constexpr, N: tl.constexpr, W: tl.constexpr, GROUP: tl.constexpr):
    tile = tl.program_id(0)
    if GROUP:
        left = 0
        right = T
        while left < right:
            mid = (left + right) // 2
            below = tl.load(Ids + mid) < tile
            left = tl.where(below, mid + 1, left)
            right = tl.where(below, right, mid)
        begin = left
    else:
        begin = tile * M
    j = tl.arange(0, W)
    idx = begin + j
    mask = (idx < T) & (j < M)
    if GROUP:
        mask = mask & (tl.load(Ids + idx, mask, -1) == tile)
    length = tl.sum(mask.to(tl.int32), 0)
    tl.store(Out + tile * 10, tl.where(length > 0, begin, 0))
    tl.store(Out + tile * 10 + 1, tl.where(length > 0, begin + length, 0))
    for bank in tl.static_range(2):
        if bank == 0:
            lo = tl.load(A + idx, mask, 0)
            hi = tl.load(B + idx, mask, 0)
        else:
            lo = tl.load(C + idx, mask, 0)
            hi = tl.load(D + idx, mask, 0)
        low = tl.min(tl.where(lo < hi, lo, 2147483647), 0)
        high = tl.max(tl.where(lo < hi, hi, 0), 0)
        low = tl.where(low < high, low, 0)
        first = high
        last = high
        if N > 0:
            common = tl.max(lo, 0)
            end = tl.min(tl.where(mask, tl.where(lo < hi, hi, 0), 2147483647), 0)
            start = low + ((common - low + N - 1) // N) * N
            stop = start + (tl.maximum(0, end - start) // N) * N
            use = (stop > start) & (high > 0)
            first = tl.where(use, start, high)
            last = tl.where(use, stop, high)
        ptr = Out + tile * 10 + 2 + bank * 4
        tl.store(ptr, low)
        tl.store(ptr + 1, first)
        tl.store(ptr + 2, last)
        tl.store(ptr + 3, high)


def tiles(bounds, m, n, groups, source, branch):
    t = bounds[0].numel()
    count = triton.cdiv(t, m) + groups
    device = bounds[0].device

    def normalized(items):
        if len(items) != 4 or any(
            x.device != device or x.shape != (t,) or x.dtype not in (torch.int32, torch.int64) for x in items
        ):
            raise ValueError("invalid packed bounds")
        return tuple(x.int().contiguous() for x in items)

    data = normalized(bounds)
    if not t:
        return torch.zeros((count, 10), device=device, dtype=torch.int32)
    ids = None
    if groups:
        starts = torch.empty(t, device=device, dtype=torch.int32)
        _starts[(triton.cdiv(t, 256),)](*(data if source is None else normalized(source)), starts, t, branch)
        dist = torch.arange(t, device=device, dtype=torch.int32) - starts.cummax(0).values
        ids = (dist % m == 0).cumsum(0, dtype=torch.int32) - 1
        if ids[-1].item() >= count:
            raise ValueError("insufficient tile groups")
    out = torch.empty(count, 10, device=device, dtype=torch.int32)
    _tiles[(count,)](*data, ids, out, t, m, n, triton.next_power_of_2(m), bool(groups))
    return out


@triton.jit
def _packed(
    Q,
    K,
    V,
    P,
    U,
    QR,
    QM,
    KM,
    PM,
    Bounds,
    Y,
    T,
    L,
    R,
    scale,
    window,
    Bias,
    sbh,
    sbi,
    sbj,
    MODE: tl.constexpr,
    H: tl.constexpr,
    H1: tl.constexpr,
    H2: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    EXACT: tl.constexpr,
    HAS_BOUNDS: tl.constexpr,
    BLOCK: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    i = tl.program_id(0) * M + tl.arange(0, M)
    h = tl.program_id(1)
    d = tl.arange(0, W)
    row = i < T
    valid = row[:, None] & (d[None, :] < D)
    offset = (i[:, None] * H + h) * D + d[None, :]
    raw = tl.load(Q + offset, valid, 0.0)
    q = raw.to(tl.float32)
    if not EXACT:
        job = tl.load(QM + i, row, 0)
        branch = tl.load(QM + T + i, row, 0)
        pos = tl.load(QM + 2 * T + i, row, 0)
        if BLOCK:
            block = tl.load(QM + 3 * T + i, row, 0)
    peak = tl.full((M,), -float("inf"), tl.float32)
    total = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, W), tl.float32)
    for bank in tl.static_range(2):
        if bank == 0:
            keys = K
            vals = V
            meta = KM
            size = L
            heads = H1
        else:
            keys = P
            vals = U
            meta = PM
            size = R
            heads = H2
        # Gemma already supplies exact disjoint intervals. Other callers
        # may additionally restrict each query to a coarse tile.
        if HAS_BOUNDS:
            lo = tl.load(Bounds + i * 10 + 2 + bank * 4, row, 0)
            hi = tl.load(Bounds + i * 10 + 5 + bank * 4, row, 0)
            if EXACT:
                lo = tl.maximum(lo, tl.load(QR + 2 * bank * T + i, row, 0))
                hi = tl.minimum(hi, tl.load(QR + (2 * bank + 1) * T + i, row, 0))
        else:
            lo = tl.load(QR + 2 * bank * T + i, row, 0)
            hi = tl.load(QR + (2 * bank + 1) * T + i, row, 0)
        start = tl.maximum(0, tl.min(tl.where(lo < hi, lo, size), 0))
        stop = tl.minimum(size, tl.max(hi, 0))
        for col in range(start, stop, N):
            j = col + tl.arange(0, N)
            live = j < stop
            allowed = row[:, None] & live[None, :] & (j[None, :] >= lo[:, None]) & (j[None, :] < hi[:, None])
            if not EXACT:
                kj = tl.load(meta + j, live, 0)
                kb = tl.load(meta + size + j, live, 0)
                kp = tl.load(meta + 2 * size + j, live, 0)
                causal = kp[None, :] <= pos[:, None]
                if BLOCK:
                    bid = tl.load(meta + 3 * size + j, live, 0)
                    causal = causal | ((block[:, None] >= 0) & (block[:, None] == bid[None, :]))
                allowed = (
                    allowed
                    & causal
                    & (job[:, None] == kj[None, :])
                    & ((kb[None, :] == -1) | (kb[None, :] == branch[:, None]))
                )
                allowed = allowed & ((window == 0) | (kp[None, :] > pos[:, None] - window))
            idx = (j[:, None] * heads + h // (H // heads)) * D + d[None, :]
            keep = live[:, None] & (d[None, :] < D)
            k = tl.load(keys + idx, keep, 0.0).to(tl.float32)
            v = tl.load(vals + idx, keep, 0.0).to(tl.float32)
            k, bad_key = attention_math.clean_keys(k.to(tl.float32))
            scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            if MODE != 0:
                bias = tl.load(Bias + h * sbh + i[:, None] * sbi + j[None, :] * sbj, allowed, 0)
                scores, allowed = attention_math.apply_mask(scores, allowed, bias, MODE)
            peak, total, acc = attention_math.online_step(scores, allowed, v, bad_key, peak, total, acc)
    tl.store(Y + offset, _rounded(acc / tl.maximum(total, 1.0)[:, None], raw), valid)


def packed(q, k, v, p, u, qm, km, pm, bounds, scale, window, out, qr, bias=None):
    t, h, d = q.shape
    if not h or not 0 < d <= 512 or q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("unsupported packed query layout")
    if out.numel() and any(
        x.numel() and out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        for x in (q, k, v, p, u)
    ):
        raise ValueError("output aliases an attention operand")
    if qr is None and (qm is None or len(qm) not in (3, 4)):
        raise ValueError("packed attention needs metadata or query ranges")
    block = qr is None and len(qm) == 4

    def metadata(meta, n):
        if qr is not None:
            return None
        if not n:
            return torch.empty(0, dtype=torch.int32, device=q.device)
        if (
            meta is None
            or len(meta) != (4 if block else 3)
            or any(a.shape != (n,) or a.device != q.device for a in meta)
        ):
            raise ValueError("invalid packed metadata")
        return torch.stack(tuple(meta)).contiguous()

    for x, y in ((k, v), (p, u)):
        if (
            x.ndim != 3
            or x.shape != y.shape
            or x.size(2) != d
            or not x.size(1)
            or h % x.size(1)
            or x.device != q.device
            or y.device != q.device
            or x.dtype != q.dtype
            or y.dtype != q.dtype
        ):
            raise ValueError("invalid packed bank")
    if bounds is None and qr is None:
        raise ValueError("missing packed query ranges")
    if bounds is not None and (bounds.shape != (t, 10) or bounds.device != q.device):
        raise ValueError("invalid packed tile bounds")
    if qr is not None and (qr.shape != (4, t) or qr.device != q.device or qr.dtype not in (torch.int32, torch.int64)):
        raise ValueError("invalid packed query ranges")
    target = out if out.is_contiguous() else q.new_empty(q.shape)
    mode = 0
    if bias is not None:
        if bias.device != q.device or not (bias.dtype == torch.bool or bias.is_floating_point()) or len(p):
            raise ValueError("invalid packed prefill mask")
        bias = bias.expand(1, h, t, len(k))[0]
        mode = 1 if bias.dtype == torch.bool else 2
    _packed[(triton.cdiv(t, 16), h)](
        *(a.contiguous() for a in (q, k, v, p, u)),
        None if qr is None else qr.int().contiguous(),
        metadata(qm, t),
        metadata(km, len(k)),
        metadata(pm, len(p)),
        None if bounds is None else bounds.int().contiguous(),
        target,
        t,
        len(k),
        len(p),
        float(scale),
        int(window),
        bias,
        *(bias.stride() if mode else (0, 0, 0)),
        mode,
        h,
        k.size(1),
        p.size(1),
        d,
        max(16, triton.next_power_of_2(d)),
        qr is not None,
        bounds is not None,
        block,
        16,
        16 if d > 256 else 32,  # Keep 512-wide global heads within 910B2 UB.
    )
    if target is not out:
        out.copy_(target)
    return out
