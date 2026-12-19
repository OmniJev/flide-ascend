"""Batch causal roots and sibling-isolated leaf tiles across documents."""

import torch
from torch.nn import functional as F


def attend(layout, q, k, v, scale, window):
    docs, width, tails, _, tile, _ = layout.capacity
    cut = docs * width

    def rows(t, length):
        return t[0].reshape(t.size(1), docs, length, t.size(-1)).transpose(0, 1)

    if q.device.type == "npu" and q.size(1) != k.size(1):
        factor = q.size(1) // k.size(1)
        k, v = (t.repeat_interleave(factor, dim=1) for t in (k, v))
    qr, kr, vr = (rows(t[:, :, :cut], width) for t in (q, k, v))
    qt = rows(q[:, :, cut:].index_select(2, layout.gather), tails)

    def sdpa(a, b, c, mask=None):
        return F.scaled_dot_product_attention(
            a,
            b,
            c,
            attn_mask=mask,
            scale=scale,
            is_causal=mask is None,
            enable_gqa=a.size(1) != b.size(1),
        )

    def flat(parts):
        return torch.cat(parts, 2).transpose(1, 2).flatten(0, 1)

    roots = []
    if not window or width <= window:
        roots.append(sdpa(qr, kr, vr))
    else:
        for lo in range(0, width, 1024):
            hi = min(width, lo + 1024)
            start = max(0, lo - window + 1)
            key = ("root", lo, window)
            if key not in layout.masks:
                pos = torch.arange(start, hi, device=q.device)
                delta = pos[lo - start :, None] - pos[None, :]
                layout.masks[key] = (delta >= 0) & (delta < window)
            roots.append(
                sdpa(
                    qr[:, :, lo:hi],
                    kr[:, :, start:hi],
                    vr[:, :, start:hi],
                    layout.masks[key],
                )
            )

    # The first leaf token sees at most window-1 prefix keys. All later
    # leaf tokens see subsets of those keys. Keep the whole sibling tile.
    prefix_width = min(width, window - 1) if window else width
    bank = prefix_width + tile
    query_key = ("queries",)
    if query_key not in layout.masks:
        layout.masks[query_key] = tuple(
            t[cut:].index_select(0, layout.gather).view(docs, tails)
            for t in (layout.ids, layout.positions[0])
        )
    ids, pos = layout.masks[query_key]
    index_key = ("indices", prefix_width)
    if index_key not in layout.masks:
        if prefix_width < width:
            lengths = layout.sizes[: layout.roots : 2].long()
            start = (lengths - prefix_width).clamp_min(0)
            columns = start[:, None] + torch.arange(bank, device=q.device)
            indices = layout.kv.gather(2, columns[None].expand(tails // tile, -1, -1))
        else:
            indices = layout.kv
        layout.masks[index_key] = indices.flatten(1)
    indices = layout.masks[index_key]
    leaves = []
    for step in range(tails // tile):
        lo = step * tile
        hi = lo + tile
        index = indices[step]
        key = ("leaf", step, window)
        if key not in layout.masks:
            key_ids = layout.ids.index_select(0, index).view(docs, 1, -1)
            key_pos = layout.positions[0].index_select(0, index).view(docs, 1, -1)
            delta = pos[:, lo:hi, None] - key_pos
            own = ids[:, lo:hi, None] == key_ids
            prefix = key_ids < layout.roots
            mask = (own | prefix) & (delta >= 0)
            if window:
                mask &= delta < window
            layout.masks[key] = mask[:, None]
        keys, values = (rows(t.index_select(2, index), bank) for t in (k, v))
        leaves.append(sdpa(qt[:, :, lo:hi], keys, values, layout.masks[key]))
    return torch.cat(
        (flat(roots), flat(leaves).index_select(0, layout.restore)), 0
    ).unsqueeze(0)
