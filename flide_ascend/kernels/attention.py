"""Two-source packed attention and read-only terminal cache attention."""

import os

import torch
from torch.nn import functional as F


class PackedRanges:
    """Flide's two exact key intervals per query, reused by all layers of one type."""

    def __init__(self, ranges, positions, window=0):
        if ranges.shape != (positions.numel(), 4) or ranges.device != positions.device:
            raise ValueError("invalid Gemma packed key ranges")
        lo, hi, start, end = ranges.int().unbind(1)
        if window:
            index = torch.arange(len(lo), device=lo.device, dtype=lo.dtype)
            # Prefix positions start at zero for each job. The suffix range
            # starts at the branch's physical offset in the packed stream.
            lo = torch.maximum(lo, torch.minimum(hi, lo + positions.int() - (window - 1)))
            start = torch.maximum(start, torch.minimum(end, index - (window - 1)))
        self.ranges = torch.stack((lo, hi, start, end))

    def __getitem__(self, key):
        # Transformers 5.26 slices masks at the first KV-sharing layer even
        # with logits_to_keep=0. Packed readout requires every query.
        if key not in ((slice(None),) * 4, (slice(None), slice(None), slice(0, None), slice(None))):
            raise ValueError("packed Gemma requires all queries")
        return self

    def additive(self, length, dtype):
        """Materialize only the two causal intervals for a short Gemma stream."""
        if length != self.ranges.size(1):
            raise ValueError("inconsistent packed token count")
        key = torch.arange(length, device=self.ranges.device, dtype=self.ranges.dtype)
        lo, hi, start, end = self.ranges[:, :, None]
        visible = ((lo <= key) & (key < hi)) | ((start <= key) & (key < end))
        mask = torch.zeros((length, length), device=key.device, dtype=dtype)
        return mask.masked_fill_(~visible, torch.finfo(dtype).min)[None, None]

    def attend(self, q, k, v, scale):
        from .packed_ops import packed

        if len(q) != self.ranges.size(1):
            raise ValueError("inconsistent packed token count")
        # Both banks address the same packed KV stream. The intervals are
        # disjoint; their upper bounds already enforce causality.
        k, v = k.contiguous(), v.contiguous()
        return packed(q, k, v, k, v, None, None, None, None, scale, 0,
                      torch.empty_like(q), self.ranges)


def block_ranges(
    lo1,
    hi1,
    lo2,
    hi2,
    block_m,
    block_n=0,
    exact=False,
    groups=0,
    tiles_from=None,
    branch_tiles=False,
    *,
    use_triton=None,
):
    """Form Flide's 10-column tile table using device reductions."""
    if block_m < 1 or block_n < 0 or groups < 0:
        raise ValueError("invalid tile dimensions")
    if use_triton is None:
        use_triton = os.getenv("FLIDE_ASCEND_PACKED_TRITON") == "1"
    if use_triton:
        from .packed_ops import tiles

        return tiles((lo1, hi1, lo2, hi2), block_m, block_n if exact else 0, groups, tiles_from, branch_tiles)
    size = lo1.numel()
    rows = torch.arange(size, device=lo1.device)
    count = (size + block_m - 1) // block_m + groups
    if groups and size:
        a, b, c, d = tiles_from if tiles_from is not None else (lo1, hi1, lo2, hi2)
        boundary = (a[1:] != a[:-1]) | ((c < d)[1:] != (c < d)[:-1])
        if branch_tiles:
            boundary |= (c[1:] != c[:-1]) & (c < d)[1:]
        live = a < b
        start = torch.ones_like(live)
        start[1:] = (live[1:] != live[:-1]) | (boundary & live[1:])
        distance = rows - torch.where(start, rows, 0).cummax(0).values
        tile = (distance % block_m == 0).long().cumsum(0) - 1
        if tile[-1].item() >= count:
            raise ValueError("insufficient tile groups")
    else:
        tile = rows // block_m

    def reduce(x, op, fill):
        return x.new_full((count,), fill).scatter_reduce_(0, tile, x, reduce=op)

    end = reduce(rows + 1, "amax", 0)
    begin = torch.where(end > 0, reduce(rows, "amin", size), 0)
    limit = torch.iinfo(torch.int32).max

    def bounds(lo, hi):
        valid = lo < hi
        left = reduce(torch.where(valid, lo, limit), "amin", limit)
        right = reduce(torch.where(valid, hi, 0), "amax", 0)
        left = torch.where(left < right, left, 0)
        if not exact or not block_n:
            return left, right, right, right
        common_start = reduce(lo, "amax", 0)
        common_end = reduce(torch.where(valid, hi, 0), "amin", limit)
        first = left + ((common_start - left + block_n - 1) // block_n) * block_n
        last = first + ((common_end - first).clamp_min(0) // block_n) * block_n
        ok = (last > first) & (right > 0)
        return left, torch.where(ok, first, right), torch.where(ok, last, right), right

    return torch.stack((begin, end, *bounds(lo1, hi1), *bounds(lo2, hi2)), 1).int().contiguous()


def _visible(query, key, window):
    job, branch, pos = (v[:, None] for v in query[:3])
    kj, kb, kp = key[:3]
    causal = kp <= pos
    if len(query) == 4:
        block = query[3][:, None]
        causal |= (block >= 0) & (block == key[3])
    if window:
        causal &= kp > pos - window
    return (job == kj) & ((kb == -1) | (branch == kb)) & causal


def attention(
    q,
    k1,
    v1,
    k2,
    v2,
    q_meta,
    k1_meta,
    k2_meta,
    ranges,
    scale,
    window=0,
    cfg=None,
    out=None,
    qranges=None,
    *,
    _bias=None,
    use_triton=None,
):
    """Packed [T,H,D] streams. Online FP32 softmax never concatenates the two KV banks."""
    cfg = cfg or {}
    m, n = cfg.get("BLOCK_M", 64), cfg.get("BLOCK_N", 256)
    t, heads, dim = q.shape
    if min(m, n) <= 0 or window < 0 or ranges.ndim != 2 or ranges.shape[1] != 10:
        raise ValueError("invalid attention tiles")
    if qranges is not None and qranges.shape != (4, t):
        raise ValueError("invalid per-query bounds")
    supplied_out = out is not None
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
        raise ValueError("invalid attention output")
    if not t:
        return out
    # A later tile may still need keys or values overwritten by an earlier one.
    if supplied_out and any(
        x.numel() and out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
        for x in (q, k1, v1, k2, v2)
    ):
        raise ValueError("output aliases an attention operand")
    # Each row inherits the union of its tile. Padding tiles have zero length.
    if not len(ranges) or ranges.device != q.device or ranges.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected a nonempty integer tile table on the query device")
    lengths = ranges[:, 1].long() - ranges[:, 0]
    ends = lengths.cumsum(0)
    # A gap and an overlap can cancel in the sum. Every nonempty tile must
    # finish at its cumulative length. Ignore unused zero-length padding.
    aligned = (lengths == 0) | (ranges[:, 1] == ends)
    valid = ((lengths >= 0) & aligned).all() & (ends[-1] == t)
    if not valid.item():
        raise ValueError("invalid tile lengths or query coverage")
    indices = torch.searchsorted(ends, torch.arange(t, device=q.device), right=True)
    limits = ranges.index_select(0, indices)
    if use_triton is None:
        use_triton = os.getenv("FLIDE_ASCEND_PACKED_TRITON") == "1"
    if use_triton:
        from .packed_ops import packed

        return packed(q, k1, v1, k2, v2, q_meta, k1_meta, k2_meta, limits, scale, window, out, qranges, _bias)
    if _bias is not None:
        raise ValueError("explicit prefill mask requires packed Triton")
    for i in range(0, t, m):
        sl = slice(i, min(i + m, t))
        query = q[sl].float().transpose(0, 1)
        acc = torch.zeros_like(query)
        denom = torch.zeros_like(query[..., :1])
        peak = torch.full_like(denom, -torch.inf)
        for bank, (keys, values, meta) in enumerate(((k1, v1, k1_meta), (k2, v2, k2_meta))):
            if not len(keys):
                continue
            if values.shape != keys.shape or keys.size(2) != dim or heads % keys.size(1):
                raise ValueError("incompatible KV bank")
            repeat = heads // keys.size(1)
            col = 2 + 4 * bank
            lo, hi = limits[sl, col : col + 1], limits[sl, col + 3 : col + 4]
            for j in range(0, len(keys), n):
                ks = slice(j, min(j + n, len(keys)))
                index = torch.arange(j, ks.stop, device=q.device)
                visible = (index >= lo) & (index < hi)
                if qranges is None:
                    visible &= _visible([a[sl] for a in q_meta], [a[ks] for a in meta], window)
                else:
                    a, b = qranges[2 * bank : 2 * bank + 2, sl]
                    visible &= (index >= a[:, None]) & (index < b[:, None])
                key = keys[ks].transpose(0, 1).repeat_interleave(repeat, 0).float()
                value = values[ks].transpose(0, 1).repeat_interleave(repeat, 0).float()
                invalid_key = ~torch.isfinite(key)
                key = key.masked_fill(invalid_key, 0.0)
                scores = (query @ key.transpose(1, 2) * scale).masked_fill(~visible, -torch.inf)
                new = torch.maximum(peak, scores.amax(-1, keepdim=True))
                safe = torch.where(torch.isfinite(new), new, 0.0)
                factor = (peak - safe).exp()
                prob = (scores - safe).exp()
                # Unused cache rows can contain NaNs. A zero attention weight alone
                # does not isolate them in a matrix product (0 * NaN is NaN).
                invalid = invalid_key.any(-1, keepdim=True) | ~torch.isfinite(value)
                contribution = prob @ value.masked_fill(invalid, 0.0)
                contaminated = (visible.float() @ invalid.float()) > 0
                acc = acc * factor + contribution.masked_fill(contaminated, torch.nan)
                denom = denom * factor + prob.sum(-1, keepdim=True)
                peak = new
        out[sl] = (acc / denom.clamp_min(1.0)).transpose(0, 1)
    return out


def packed_prefill(q, k, v, bounds, scale, mask=None, *, exact_only=False):
    """Single-bank prefill with fixed tiles, including multi-image segments."""
    from .packed_ops import packed

    t = len(q)
    if bounds.shape != (4, t) or bounds.device != q.device:
        raise ValueError("invalid prefill bounds")
    out = torch.empty_like(q)
    if not t:
        return out
    if exact_only:
        return packed(q, k, v, k[:0], v[:0], None, None, None, None, scale, 0, out, bounds, mask)
    # Tiles are constructed here with a fixed stride. Row ownership is known
    # without inspecting device data. Per-query bounds isolate image segments.
    width = 16
    table = block_ranges(*bounds, width, use_triton=True)
    ids = torch.arange(t, device=q.device) // width
    limits = table.index_select(0, ids)
    return packed(q, k, v, k[:0], v[:0], None, None, None, limits, scale, 0, out, bounds, mask)


def _shared_product(rows, bank):
    # Fold branches into rows, keeping one physical copy of the shared bank.
    batch, _, length, _ = rows.shape
    packed = rows.transpose(0, 1).flatten(1, 2)
    product = torch.bmm(packed, bank)
    return product.unflatten(1, (batch, length)).transpose(0, 1)


def _guard_cache(k, v, visible, groups, length, *, shared=False):
    """Remove nonfinite operands before matmul and flag only queries that see them."""
    if not k.numel():
        return k, v, None
    bad_keys = ~torch.isfinite(k)
    bad_values = ~torch.isfinite(v)
    # A bad key affects the whole softmax. A bad value affects only its column.
    bad = bad_keys.any(-1, keepdim=True) | bad_values
    # CPU can short-circuit without synchronizing an accelerator. Never branch
    # on a device tensor during graph capture or NPU execution.
    if k.device.type == "cpu" and not bad.any():
        return k, v, None
    if visible is None:
        if shared or length == 1:
            hits = bad.any(-2, keepdim=True)
        else:
            # Right-aligned causal continuation, without a quadratic mask.
            hits = bad.int().cumsum(-2, dtype=torch.int32)[..., -length:, :] > 0
        hits = hits.repeat_interleave(groups, dim=1)
    else:
        batch, heads, _, size = visible.shape
        # A head-independent mask needs one product per KV head, not per query head.
        if heads == 1:
            rows = visible.to(v.dtype).expand(batch, k.size(1), length, size)
        else:
            rows = visible.reshape(batch, k.size(1), groups * length, size).to(v.dtype)
        flags = bad.to(v.dtype)
        counts = _shared_product(rows, flags[0]) if shared else rows @ flags
        hits = counts.reshape(batch, -1, length, v.size(-1)) > 0
        if heads == 1 and groups > 1:
            hits = hits.repeat_interleave(groups, dim=1)
    return k.masked_fill(bad_keys, 0), v.masked_fill(bad_values, 0), hits


def decoder_attention(q, k, v, mask, scale, prefix=None, *, use_triton=None):
    """[B,H,T,D] decoder attention. A terminal fork only reads its shared prefix."""
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("invalid decoder QKV layout")
    batch, heads, length, dim = q.shape
    kv = k.size(1)
    if (not heads or not kv or heads % kv or not dim
            or k.size(0) != batch or k.size(-1) != dim):
        raise ValueError("invalid decoder head layout")
    if prefix is not None:
        pk, pv = prefix
        if (pk.ndim != 4 or pk.shape != pv.shape or pk.shape != (1, kv, pk.size(2), dim)
                or k.size(2) != length):
            raise ValueError("invalid terminal fork layout")
    groups = heads // kv
    if use_triton is None:
        use_triton = os.getenv("FLIDE_ASCEND_PACKED_TRITON") == "1"
    if prefix is None and batch == 1 and length and use_triton:
        qs, ks, vs = (x[0].transpose(0, 1) for x in (q, k, v))
        lo = torch.zeros(length, dtype=torch.int32, device=q.device)
        hi = (
            torch.arange(length, dtype=torch.int32, device=q.device) + len(ks) - length + 1
            if mask is None
            else torch.full_like(lo, len(ks))
        )
        bounds = torch.stack((lo, hi, lo, lo))
        y = packed_prefill(qs, ks, vs, bounds, scale, mask)
        return y.transpose(0, 1).unsqueeze(0)
    if mask is not None and mask.is_floating_point():
        # Match the kernel mask convention before any cast. Otherwise an all-min
        # row becomes uniform after softmax subtracts the row maximum.
        cutoff = -65504.0 if mask.dtype == torch.float16 else -1.0e30
        mask = mask.masked_fill(mask <= cutoff, -torch.inf)
    visible = None
    if mask is not None and (prefix is not None or length != k.size(2)):
        size = k.size(2) + (prefix[0].size(2) if prefix is not None else 0)
        visible = mask if mask.dtype == torch.bool else mask != -torch.inf
        mask_heads = 1 if mask.ndim < 3 or mask.size(-3) == 1 else heads
        visible = visible.expand(batch, mask_heads, length, size)
    if prefix is None:
        # Ordinary square prefill has no cached bank. Preserve its SDPA fast path.
        hits = None
        if length != k.size(2):
            k, v, hits = _guard_cache(k, v, visible, groups, length)
        if mask is None and length > 1 and length != k.size(2):
            # Right-aligned causal mask for a multi-token continuation.
            mask = torch.ones(length, k.size(2), device=q.device, dtype=torch.bool).tril(k.size(2) - length)
        # The model supplies the causal/sliding mask on the eager path.
        if mask is not None and mask.is_floating_point() and mask.dtype != q.dtype:
            mask = mask.to(q.dtype)
        result = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(groups, 1),
            v.repeat_interleave(groups, 1),
            attn_mask=mask,
            scale=scale,
            is_causal=mask is None and length > 1 and length == k.size(2),
        )
        # Torch-NPU SDPA can return an average for an all-false single-query
        # boolean mask. A query with no visible keys must read zero.
        if mask is not None and mask.dtype == torch.bool and length == 1:
            result = result.masked_fill(~mask.any(-1, keepdim=True), 0)
        return result if hits is None else result.masked_fill(hits, torch.nan)
    # Fold branches and query groups into the rows of each KV head's product.
    # Broadcasting the prefix across B and G in matmul can make a full copy.
    grouped = q.reshape(batch, kv, groups * length, dim)

    prefix_mask, suffix_mask = (None, None) if visible is None else visible.split((pk.size(2), length), -1)
    pk, pv, prefix_hits = _guard_cache(pk, pv, prefix_mask, groups, length, shared=True)
    k, v, suffix_hits = _guard_cache(k, v, suffix_mask, groups, length)
    prefix_scores = _shared_product(grouped, pk[0].transpose(-1, -2))
    suffix_scores = grouped @ k.transpose(-1, -2)
    logits = torch.cat((prefix_scores, suffix_scores), -1).view(batch, heads, length, -1).float() * scale
    if mask is not None:
        logits = logits.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else logits + mask
    elif length > 1:
        invalid = torch.ones(length, length, device=q.device, dtype=torch.bool).triu(1)
        logits[..., -length:].masked_fill_(invalid, -torch.inf)
    probs = logits.softmax(-1).nan_to_num().to(q.dtype).reshape(batch, kv, groups * length, -1)
    first, second = probs.split((pk.size(2), length), dim=-1)
    result = (_shared_product(first, pv[0]) + second @ v).reshape(batch, heads, length, dim)
    for hits in (prefix_hits, suffix_hits):
        if hits is not None:
            result.masked_fill_(hits, torch.nan)
    return result
