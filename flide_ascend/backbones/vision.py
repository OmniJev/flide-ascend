"""Lazy Qwen3.5 image tower and shared image-prefix embeddings."""

import math
import os
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def layer_norm(x, w, b, eps, residual=None):
    # An add of two equal low-precision inputs rounds once to their dtype.
    # Avoid two FP32 inputs and the full-size FP32 sum in the residual path.
    if residual is None:
        h = x
    elif x.dtype == residual.dtype and x.dtype in (torch.bfloat16, torch.float16):
        h = x + residual
    else:
        h = (x.float() + residual.float()).to(x.dtype)
    y = F.layer_norm(h.float(), (h.size(-1),), w.float(), b.float(), eps).to(h.dtype)
    return y if residual is None else (h, y)


def rope(qkv, cos, sin):
    n, projections, _, d = qkv.shape
    if projections != 3 or d % 2 or cos.shape != (n, d) or sin.shape != cos.shape:
        raise ValueError("invalid vision rotary layout")

    def rotate(x):
        a, b = x.float().chunk(2, -1)
        return (
            (x.float() * cos[:, None].float() + torch.cat((-b, a), -1) * sin[:, None].float())
            .to(x.dtype)
            .contiguous()
        )

    return rotate(qkv[:, 0]), rotate(qkv[:, 1])


@lru_cache(maxsize=32)
def _coefficients(n, target):
    # Keys cubic with antialiasing. Quantize each axis as in the uint8 CPU processor.
    ratio = n / target
    spread = max(1.0, ratio)
    centers = ratio * (np.arange(target) + 0.5)
    begin = np.trunc(centers - 2 * spread + 0.5).astype(np.int64).clip(0)
    end = np.trunc(centers + 2 * spread + 0.5).astype(np.int64).clip(max=n)
    idx = begin[:, None] + np.arange(min(n, 2 * math.ceil(2 * spread) + 1))
    x = np.abs((idx - centers[:, None] + 0.5) * (1 / spread))
    cubic = np.where(
        x < 1, (1.5 * x - 2.5) * x * x + 1, np.where(x < 2, -0.5 * (((x - 5) * x + 8) * x - 4), 0.0)
    )
    cubic[idx >= end[:, None]] = 0.0
    cubic /= np.cumsum(cubic, axis=1)[:, -1:]
    precision = 0
    while precision < 22 and int(0.5 + cubic.max() * (1 << (precision + 1))) < 32768:
        precision += 1
    scaled = cubic * (1 << precision)
    weights = np.trunc(scaled + np.sign(scaled) * 0.5).astype(np.int32)
    return torch.from_numpy(idx.clip(max=n - 1)), torch.from_numpy(weights), precision


def resize_u8(img, height, width, *, use_triton=None):
    if img.ndim != 3 or img.dtype != torch.uint8 or min(*img.shape, height, width) < 1:
        raise ValueError("expected nonempty CHW uint8 pixels and positive output size")
    if use_triton is None:
        use_triton = os.getenv("FLIDE_ASCEND_RESAMPLE_TRITON") == "1"
    x = img
    for axis, target in ((2, width), (1, height)):
        if x.size(axis) == target:
            continue
        idx, weights, shift = _coefficients(x.size(axis), target)
        idx, weights = idx.to(x.device), weights.to(x.device)
        rows = x.movedim(axis, -1)
        if use_triton:
            from ..kernels.extra_ops import resample

            x = resample(rows, idx, weights, shift).movedim(-1, axis)
            continue
        # Limit temporary storage for large decoded photographs.
        out = x.new_empty((*rows.shape[:-1], target))
        step = max(1, 4194304 // (rows.size(0) * rows.size(1) * idx.size(1)))
        for i in range(0, target, step):
            sl = slice(i, i + step)
            sampled = rows.index_select(-1, idx[sl].flatten()).unflatten(-1, idx[sl].shape)
            total = (sampled.int() * weights[sl]).sum(-1, dtype=torch.int32)
            out[..., sl] = ((total + (1 << (shift - 1))) >> shift).clamp(0, 255).byte()
        x = out.movedim(-1, axis)
    return x.contiguous()


def pixels(data, device, *, use_triton=None):
    if use_triton is None:
        use_triton = os.getenv("FLIDE_ASCEND_RESAMPLE_TRITON") == "1"
    if "pixel_values" in data:
        return data["pixel_values"].to(device)
    if "pixel_images_u8" in data:
        patch, merge, temporal = data["pixel_patch"]
        images = data["pixel_images_u8"]
        sizes = data.get("pixel_resize") or [None] * len(images)
        parts = []
        for image, size in zip(images, sizes, strict=True):
            if size is not None:
                if use_triton:
                    image = image.to(device)
                image = resize_u8(image, *size, use_triton=use_triton)
            c, h, w = image.shape
            gh, gw = h // patch, w // patch
            blocks = image.reshape(c, gh // merge, merge, patch, gw // merge, merge, patch)
            blocks = blocks.permute(1, 4, 2, 5, 0, 3, 6).reshape(gh * gw, c, 1, patch, patch)
            parts.append(blocks.expand(-1, -1, temporal, -1, -1).flatten(1))
        u8 = torch.cat(parts)
    else:
        u8 = data["pixel_values_u8"]
    mean, std = data["pixel_scale"]
    return (u8.to(device).float() - mean.to(device)) / std.to(device)


def _segment_bounds(starts, count):
    ids = torch.arange(count, device=starts.device, dtype=torch.int32)
    segments = torch.searchsorted(starts[1:], ids, right=True)
    lo, hi = starts[segments], starts[segments + 1]
    zero = torch.zeros_like(lo)
    return torch.stack((lo, hi, zero, zero))


class VisionBlock(nn.Module):
    def __init__(self, block, *, packed=None, vision=None, norm_triton=None):
        super().__init__()
        self.block = block
        self.norm, self.rotate = layer_norm, rope
        self.packed = os.getenv("FLIDE_ASCEND_PACKED_TRITON") == "1" if packed is None else packed
        if vision is None:
            vision = os.getenv("FLIDE_ASCEND_VISION_TRITON") == "1"
        if norm_triton is None:
            norm_triton = os.getenv("FLIDE_ASCEND_VISION_NORM_TRITON") == "1"
        if vision:
            from ..kernels.perf_ops import vision_rope

            self.rotate = vision_rope
        if norm_triton:
            from ..kernels.perf_ops import vision_layer_norm

            self.norm = vision_layer_norm

    def forward(self, hidden_states, cu_seqlens, position_embeddings=None, **kwargs):
        block = self.block
        a = block.attn
        norm = block.norm1
        x = self.norm(hidden_states, norm.weight, norm.bias, norm.eps)
        qkv = a.qkv(x).view(len(x), 3, a.num_heads, -1)
        q, k = self.rotate(qkv, *position_embeddings)
        if self.packed:
            from ..kernels.attention import packed_prefill

            bounds = kwargs.get("ascend_bounds")
            if bounds is None:
                bounds = _segment_bounds(cu_seqlens.to(device=q.device, dtype=torch.int32), len(q))
            y = packed_prefill(q, k, qkv[:, 2], bounds, a.scaling, exact_only=True)
            out = y.transpose(0, 1)[None]
        else:
            lengths = kwargs.get("ascend_segments")
            if lengths is None:
                lengths = cu_seqlens.diff().tolist()
            banks = (x.transpose(0, 1).unsqueeze(0).split(lengths, 2) for x in (q, k, qkv[:, 2]))
            out = torch.cat(
                [
                    F.scaled_dot_product_attention(*triple, scale=a.scaling)
                    for triple in zip(*banks, strict=True)
                ],
                dim=2,
            )
        delta = a.proj(out[0].transpose(0, 1).reshape_as(x))
        norm = block.norm2
        h, x = self.norm(delta, norm.weight, norm.bias, norm.eps, hidden_states)
        return h + block.mlp(x)


def positions(ids, data, merge, image_id):
    if data.get("video_grid_thw") is not None:
        raise ValueError("video inputs are not supported by the Ascend image tower")
    grid = data["image_grid_thw"].tolist()
    types = data.get("mm_token_type_ids")
    if types is not None and types.flatten().tolist() != [int(i == image_id) for i in ids]:
        raise ValueError("image token types disagree with placeholders")
    result = torch.empty(3, len(ids), dtype=torch.long)
    cursor = pos = 0
    for t, h, w in grid:
        if t != 1 or min(h, w) < 1 or h % merge or w % merge:
            raise ValueError("invalid image grid")
        h, w = h // merge, w // merge
        try:
            start = ids.index(image_id, cursor)
        except ValueError as exc:
            raise ValueError("missing image placeholders") from exc
        if ids[start : start + h * w] != [image_id] * (h * w):
            raise ValueError("image grid does not match placeholder count")
        result[:, cursor:start] = torch.arange(pos, pos + start - cursor)
        pos += start - cursor
        row = torch.arange(h * w)
        result[:, start : start + h * w] = torch.stack((torch.zeros_like(row), row // w, row % w)) + pos
        pos += max(h, w)
        cursor = start + h * w
    if image_id in ids[cursor:]:
        raise ValueError("unmatched image placeholder")
    result[:, cursor:] = torch.arange(pos, pos + len(ids) - cursor)
    return result, pos - cursor


class ImageTower:
    def __init__(self, model_dir, config, device, dtype):
        self.model_dir, self.cfg = model_dir, config.vision_config
        self.device, self.dtype = device, dtype
        self.image_id = config.image_token_id
        self.tower = None
        self.packed = os.getenv("FLIDE_ASCEND_PACKED_TRITON") == "1"
        self.norm_triton = os.getenv("FLIDE_ASCEND_VISION_NORM_TRITON") == "1"
        self.vision = os.getenv("FLIDE_ASCEND_VISION_TRITON") == "1"
        self.resample = os.getenv("FLIDE_ASCEND_RESAMPLE_TRITON") == "1"

    def load(self):
        from flide.backbones.load import build, checkpoint_files
        from safetensors import safe_open
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        model = build(Qwen3_5VisionModel, self.cfg, torch.device("cpu"), self.dtype)
        state = {}
        for file in checkpoint_files(self.model_dir):
            with safe_open(file, framework="pt", device="cpu") as shard:
                for key in shard.keys():  # noqa: SIM118 - safetensors handle, not a dict
                    if key.startswith(("model.visual.", "visual.")):
                        state[key.split("visual.", 1)[1]] = shard.get_tensor(key)
        if not state:
            raise ValueError("checkpoint has no Qwen3.5 vision weights")
        model.load_state_dict(state, strict=True)
        # Affine values are reused by every image. Convert after checkpoint
        # loading to preserve the original checkpoint-to-model rounding.
        if not self.norm_triton:
            for block in model.blocks:
                block.norm1.float()
                block.norm2.float()
        model.blocks = nn.ModuleList(
            VisionBlock(block, packed=self.packed, vision=self.vision, norm_triton=self.norm_triton)
            for block in model.blocks
        )
        self.tower = model.to(self.device).eval()

    def encode(self, data):
        if self.tower is None:
            self.load()
        grid = data["image_grid_thw"]
        lengths = [h * w for _, h, w in grid.tolist()]
        patches = pixels(data, self.device, use_triton=self.resample).to(self.dtype)
        if sum(lengths) != len(patches):
            raise ValueError("pixel patch count differs from grid")
        # All blocks use identical image boundaries. Build them once per forward.
        options = {"ascend_segments": lengths}
        if self.packed:
            starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
            options["ascend_bounds"] = _segment_bounds(starts.to(self.device), len(patches))
        return self.tower(patches, grid_thw=grid.to(self.device), **options).pooler_output


def forward_images(engine, batch, layout):
    if (
        batch.ctx is not None
        or batch.media
        or batch.embeds is not None
        or any(j.blocks or j.prefix_two_way or j.segments or j.start or j.marks for j in batch.jobs)
    ):
        raise ValueError("expected causal image prefixes without session state")
    output_rows, memo = layout.readout(), {}
    for j, job in enumerate(batch.jobs):
        ids = list(job.prefix)
        data = job.vision
        pos, offset = (
            engine.vision_positions(ids, data)
            if data is not None
            else (torch.arange(len(ids)).expand(3, -1), 0)
        )
        # A mixed batch can carry custom rotary positions even on text-only jobs.
        # Keep the image grid validation above, but honor the scheduler's coordinates.
        ((lo, hi),) = layout.prefix[j]
        if job.positions is not None:
            pos = batch.pos3[:, lo:hi]
        else:
            pos = pos.to(engine.device)
        if job.positions is not None or job.offset:
            offset = job.offset
        embed = engine.lm.embed_tokens(batch.input_ids[lo:hi])
        if data is not None:
            if id(data) not in memo:
                memo[id(data)] = engine.images.encode(data)
            features = memo[id(data)]
            rows = [i for i, v in enumerate(ids) if v == engine.images.image_id]
            if len(rows) != len(features):
                raise ValueError("unexpected number of image features")
            embed.index_copy_(0, torch.tensor(rows, device=engine.device), features.to(embed.dtype))
        if len(job.suffixes) > 1 and ids and engine._multi_token and all(len(s) for s in job.suffixes):
            rope = torch.cat((torch.arange(len(ids), device=engine.device)[None], pos))[:, None]
            result = engine.lm(inputs_embeds=embed[None], position_ids=rope, use_cache=True)
            output_rows.prefix(result.last_hidden_state[0])
            cache = result.get("cache", result.get("past_key_values"))
            del result
            width = max(map(len, job.suffixes))
            group = max(1, min(8, 2**20 // (width * (width + len(ids)))))
            for start in range(0, len(job.suffixes), group):
                rows = job.suffixes[start : start + group]
                inputs = [torch.tensor(row, device=engine.device, dtype=torch.long) for row in rows]
                tails = nn.utils.rnn.pad_sequence(inputs, batch_first=True)
                text = torch.arange(len(ids), len(ids) + tails.size(1), device=engine.device)
                positions4 = torch.stack((text, *((text + offset,) * 3)))[:, None].expand(-1, len(rows), -1)
                branch = engine.branch_cache(cache, len(rows), start + len(rows) == len(job.suffixes))
                states = engine.lm(
                    input_ids=tails, position_ids=positions4, use_cache=True, **{engine._cache_arg: branch}
                ).last_hidden_state
                output_rows.suffixes(state[: len(row)] for state, row in zip(states, rows, strict=True))
                del states, branch
            del cache
            continue
        for i, tail in enumerate(job.suffixes):
            tail_ids = torch.tensor(tail, device=engine.device, dtype=torch.long)
            seq = torch.cat((embed, engine.lm.embed_tokens(tail_ids)))
            end = torch.arange(len(ids) + offset, len(seq) + offset, device=engine.device).expand(3, -1)
            rope_ids = torch.cat((pos, end), 1)
            positions4 = torch.cat((torch.arange(len(seq), device=engine.device)[None], rope_ids))[:, None]
            h = engine.lm(
                inputs_embeds=seq[None], position_ids=positions4, use_cache=False
            ).last_hidden_state[0]
            if i == 0:
                output_rows.prefix(h[: len(ids)])
            output_rows.suffix(h[len(ids) :])
            del h
    return output_rows.finish()
