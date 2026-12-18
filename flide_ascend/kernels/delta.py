"""Gated DeltaNet primitives. State layout [batch, value heads, key width, value width]."""

import os

import torch
from torch.nn import functional as F


def log_decay(a, A_log, dt_bias):
    return -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())


def decay(a, A_log, dt_bias):
    if os.getenv("FLIDE_ASCEND_DELTA_TRITON") == "1" and a.ndim == 3:
        from .extra_ops import decay_beta

        return decay_beta(a, a, A_log, dt_bias)[0].exp().flatten(0, 1)
    return log_decay(a, A_log, dt_bias).exp().flatten(0, 1)


def gates(p, nv):
    if p.ndim != 2 or nv < 1 or p.size(-1) < 2 * nv:
        raise ValueError("invalid GDN projection")
    if os.getenv("FLIDE_ASCEND_DELTA_TRITON") == "1":
        from .extra_ops import split_gates

        return split_gates(p, nv)
    beta, a = p[:, -2 * nv :].chunk(2, -1)
    return a.contiguous()[None], beta.float().sigmoid()[None]


def normalize(x):
    y = x.float()
    return (y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


def conv(x, weight, src, kd, vd, saved=None, l2norm_heads=0):
    """Width-four causal convolution, including predecessor rows from resumed slots."""
    width = 2 * kd + vd
    if (
        weight.shape != (width, 4)
        or src.shape != (3, len(x))
        or x.size(1) < width
        or (l2norm_heads and kd % l2norm_heads)
    ):
        raise ValueError("invalid GDN convolution layout")
    if os.getenv("FLIDE_ASCEND_DELTA_TRITON") == "1":
        from .extra_ops import history_conv

        filtered = history_conv(x, weight, src, kd, vd, saved)
    else:
        stream = x[:, :width]
        bank = stream if saved is None else torch.cat((stream, saved))
        out = stream.float() * weight[:, 3].float()
        for i, idx in enumerate(src.long()):
            past = bank.index_select(0, idx.clamp_min(0))
            out += past.float().masked_fill((idx < 0)[:, None], 0.0) * weight[:, 2 - i].float()
        filtered = F.silu(out).to(x.dtype)
    q, k, v = (a.contiguous() for a in filtered.split((kd, kd, vd), -1))
    if l2norm_heads:
        q, k = (normalize(a.unflatten(-1, (-1, l2norm_heads))).flatten(1) for a in (q, k))
    return q, k, v


def _forward_substitution(lower, rhs):
    """Unit lower triangular solve using only device matmuls and row updates."""
    solution = rhs.clone()
    for i in range(1, rhs.size(-2)):
        solution[..., i : i + 1, :] -= lower[..., i : i + 1, :i] @ solution[..., :i, :]
    return solution


def chunk_rule(q, k, v, g, beta, state, chunk_size=64, *, use_triton=None):
    """Solve each unit lower triangular system before propagating the state."""
    if chunk_size < 1 or v.size(2) % q.size(2) or q.shape != k.shape:
        raise ValueError("invalid delta heads or chunk size")
    groups = v.size(2) // q.size(2)
    q, k = (a.transpose(1, 2).float().repeat_interleave(groups, 1) for a in (q, k))
    q = q * q.size(-1) ** -0.5
    state = state.float()
    output = v.new_empty(v.shape)
    if use_triton is None:
        use_triton = os.getenv("FLIDE_ASCEND_DELTA_TRITON") == "1"
    use_triton = use_triton and chunk_size <= 64
    if use_triton:
        from .extra_ops import chunk_output, update_state
    for start in range(0, q.size(2), chunk_size):
        sl = slice(start, start + chunk_size)
        key, query = k[:, :, sl], q[:, :, sl]
        b = beta[:, sl].transpose(1, 2).float().unsqueeze(-1)
        decay_log = g[:, sl].transpose(1, 2).float().cumsum(-1)
        if use_triton:
            y, update = chunk_output(query, key, v[:, sl].transpose(1, 2).float(), state, decay_log, b)
            output[:, sl] = y.transpose(1, 2)
            state = update_state(key, decay_log, update, state)
            continue
        diff = decay_log[..., None] - decay_log[..., None, :]
        causal = diff.tril().exp().tril()
        weighted = key * b
        lower = (weighted @ key.transpose(-1, -2)) * causal
        initial = decay_log.exp().unsqueeze(-1)
        update = b * v[:, sl].transpose(1, 2).float() - initial * (weighted @ state)
        # Matrix powers of the strictly lower part can explode for correlated keys,
        # even when the exact solution is bounded. Use forward substitution instead.
        if lower.device.type == "npu":
            update = _forward_substitution(lower, update)
        else:
            update = torch.linalg.solve_triangular(lower, update, upper=False, unitriangular=True)
        y = (query @ state) * initial + ((query @ key.transpose(-1, -2)) * causal) @ update
        output[:, sl] = y.transpose(1, 2)
        tail = causal[..., -1:, :]
        state = initial[..., -1:, :] * state + (key.transpose(-1, -2) * tail) @ update
    return output, state


def flat(
    q,
    k,
    v,
    a,
    beta,
    A_log,
    dt_bias,
    cu,
    chunks,
    offsets,
    levels,
    h0_idx,
    resume=None,
    resume_idx=None,
    chunk_size=64,
    prepared=False,
    fused=True,
    xo=None,
    bchunks=None,
):
    """Packed inference outside graph capture. Rebuild chunks from CPU slot lengths.

    CUDA launch hints (chunks, offsets, fused, xo, bchunks) do not affect this layout.
    Slots at the same depth and length share one batched solve.
    """
    bounds = cu.tolist()
    parents = h0_idx.tolist()
    levels = list(levels)
    slots = len(bounds) - 1
    if (
        not levels
        or min(levels) < 0
        or sum(levels) > slots
        or len(parents) != slots - levels[0]
        or bounds[0] != 0
        or bounds[-1] != v.size(1)
        or bounds != sorted(bounds)
        or v.size(0) != 1
    ):
        raise ValueError("invalid slot layout")
    if (resume is None) != (resume_idx is None):
        raise ValueError("resume requires slot indices")
    if os.getenv("FLIDE_ASCEND_DELTA_TRITON") == "1":
        from .extra_ops import decay_beta, slot_scan

        g, gate = decay_beta(a, beta, A_log, dt_bias)
        if not prepared:
            q, k, beta = normalize(q), normalize(k), gate
        return slot_scan(q, k, v, g, beta, cu, levels, parents, resume, resume_idx)
    if not prepared:
        q, k, beta = normalize(q), normalize(k), beta.float().sigmoid()
    g = log_decay(a, A_log, dt_bias)
    shape = (sum(levels), v.size(2), k.size(-1), v.size(-1))
    states = torch.empty(shape, dtype=torch.float32, device=v.device)
    out = torch.empty_like(v)
    first = 0
    for depth, count in enumerate([*levels, slots - sum(levels)]):
        groups = {}
        for slot in range(first, first + count):
            groups.setdefault(bounds[slot + 1] - bounds[slot], []).append(slot)
        for rows in groups.values():
            if depth:
                indices = [parents[r - levels[0]] for r in rows]
                if min(indices) < 0 or max(indices) >= first:
                    raise ValueError("GDN parent must be from an earlier level")
                initial = states[indices]
            elif resume is not None:
                initial = resume.index_select(0, resume_idx[rows].long())
            else:
                initial = states.new_zeros(len(rows), *shape[1:])

            def gather(x, rows=rows):
                return torch.cat([x[:, bounds[r] : bounds[r + 1]] for r in rows])

            y, final = chunk_rule(*(gather(x) for x in (q, k, v, g, beta)), initial, chunk_size)
            if depth < len(levels):
                states[rows] = final
            for i, r in enumerate(rows):
                out[0, bounds[r] : bounds[r + 1]] = y[i]
        first += count
    return out, states
