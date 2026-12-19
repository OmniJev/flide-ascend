"""Packed Qwen3.5 inference. Only the recurrence needs a second depth."""

import numpy as np
import torch

from ..kernels.attention import packed_prefill
from .gdn import ChunkGatedDelta, segmented_delta
from .projections import feed_forward, project
from .segments import Segments


def attention(layer, x, rope, segments, *, use_triton=False):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    layer = getattr(layer, "layer", layer)
    d = layer.head_dim
    q, k, v = project(layer, x, "q_proj", "k_proj", "v_proj")
    q, gate = q.reshape(1, x.size(1), -1, 2 * d).chunk(2, -1)
    k = k.reshape(1, x.size(1), -1, d)
    v = v.reshape_as(k).transpose(1, 2)
    q, k = apply_rotary_pos_emb(
        layer.q_norm(q).transpose(1, 2), layer.k_norm(k).transpose(1, 2), *rope
    )
    if use_triton and not segments.parents and x.device.type == "npu":
        out = packed_prefill(
            *(t[0].transpose(0, 1).contiguous() for t in (q, k, v)),
            segments.bounds,
            layer.scaling,
        )
    else:
        out = segments.attend(q, k, v, layer.scaling)
    return layer.o_proj((out.reshape_as(gate) * gate.sigmoid()).flatten(2))


def fits_flat(batch, max_length):
    total = 0
    for job in batch.jobs:
        if not job.suffixes:
            return False
        for tail in job.suffixes:
            length = len(job.prefix) + len(tail)
            total += length
            if not 0 < length <= max_length or total > 32768:
                return False
    return total > 0


def _expanded(layout, embeddings, reads):
    # Short requests can use a single GDN call. Map physical reads onto the
    # first copy of each prefix and the unique copy of each suffix.
    # Build one contiguous host index buffer. Slice assignment avoids
    # creating two Python integers per physical token.
    lengths = [
        sum(hi - lo for lo, hi in spans) + len(s)
        for spans, job in zip(layout.prefix, layout.batch.jobs, strict=True)
        for s in job.suffixes
    ]
    total = sum(lengths)
    table = np.empty(total + layout.batch.n_tokens, dtype=np.int64)
    source, reverse = table[:total], table[total:]
    positions = np.arange(max(total, layout.batch.n_tokens), dtype=np.int64)
    cursor = layout.batch.n_prefix_tokens
    dst = 0
    for spans, job in zip(layout.prefix, layout.batch.jobs, strict=True):
        start = dst
        for lo, hi in spans:
            end = dst + hi - lo
            source[dst:end] = positions[lo:hi]
            reverse[lo:hi] = positions[dst:end]
            dst = end
        size = dst - start
        for i, suffix in enumerate(job.suffixes):
            if i:
                source[dst : dst + size] = source[start : start + size]
                dst += size
            n = len(suffix)
            reverse[cursor : cursor + n] = positions[dst : dst + n]
            source[dst : dst + n] = positions[cursor : cursor + n]
            dst += n
            cursor += n
    if cursor != layout.batch.n_tokens or dst != total:
        raise ValueError("incomplete expanded stream")
    device_table = torch.from_numpy(table).to(embeddings.device)
    indices = device_table[:total]
    mapped = device_table[total:].index_select(0, reads)
    return (
        embeddings.index_select(0, indices),
        Segments(lengths, embeddings.device),
        mapped,
    )


def flat_forward(
    decoder, layout, embeddings, *, tree=False, use_triton=False, graph=None
):
    batch = layout.batch
    reads = next(iter(batch.reads.values())).long()
    if tree:
        segments = Segments.tree(batch)
    else:
        embeddings, segments, reads = _expanded(layout, embeddings, reads)
        segments.batch_short = getattr(decoder, "_ascend_batch_short", False)

    def run(values, layout, indices):
        return decode(decoder, values, layout, indices, use_triton=use_triton)

    if graph is not None:
        return graph(run, embeddings, segments, reads)
    return run(embeddings, segments, reads)


def decode(decoder, embeddings, segments, reads, *, use_triton=False):
    x = embeddings[None]
    rope = decoder.rotary_emb(x, segments.positions)
    if getattr(decoder, "_ascend_fp32_residuals", False):
        x = x.float()
    for i, block in enumerate(decoder.layers):
        y = block.input_layernorm(x)
        mixer = getattr(block, "linear_attn", None)
        if mixer is None:
            value = attention(block.self_attn, y, rope, segments, use_triton=use_triton)
        elif (
            isinstance(mixer, ChunkGatedDelta)
            and not mixer.portable
            and y.device.type == "npu"
        ):
            value = mixer(y, segments=segments)
        elif y.device.type == "cpu":
            value = segmented_delta(getattr(mixer, "layer", mixer), y, segments)
        else:
            raise ValueError("flat NPU requires the native BF16 GDN path")
        x = x + value
        if i == len(decoder.layers) - 1:
            x = x.index_select(1, reads)
        x = x + feed_forward(block.mlp, block.post_attention_layernorm(x))
    return decoder.norm(x)[0]
