"""Length-aware Tiny windows. Only independent single-window clips enter here."""

import os
from itertools import groupby
from threading import Lock

import torch
from torch.nn import functional as F

from .replay import discard_on_error


def _packed_encoder(encoder, hidden, sizes):
    """Share all dense projections, slicing only attention at real frame boundaries."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    # Sizes come from host clip metadata. No device readback or graph capture.
    positions = torch.arange(max(sizes), device=hidden.device)
    groups = []
    for size, rows in groupby(sizes):
        count = sum(1 for _ in rows)
        block = positions[:size] // encoder.block_size
        groups.append((count, size, block[:, None] >= block[None, :]))
    # Keep conv2’s channel-major strides through residuals and RMS reductions.
    x = torch.cat([row[:n].T for row, n in zip(hidden, sizes, strict=True)], dim=1).T[None]
    ids = torch.cat([positions[:n] for n in sizes])[None]
    rotary = encoder.rotary_emb(x, ids)
    for layer in encoder.layers:
        attn = layer.self_attn
        y = layer.input_layernorm(x)
        shape = (1, x.size(1), -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(y).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(y).view(shape)).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *rotary)
        v = attn.v_proj(y).view(shape).transpose(1, 2)
        outputs = []
        start = 0
        for count, size, mask in groups:
            stop = start + count * size
            inputs = [
                t[0, :, start:stop].unflatten(1, (count, size)).transpose(0, 1)
                for t in (q, k, v)
            ]
            out, _ = sdpa_attention_forward(
                attn, *inputs, attention_mask=mask[None, None], scaling=attn.scaling
            )
            outputs.append(out.reshape(count * size, -1))
            start = stop
        x = x + attn.o_proj(torch.cat(outputs)[None])
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    rows = encoder.norm(x)[0].split(sizes)
    return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)


class AudioWindows:
    def __init__(self, audio, *, graph=False, capacity=None, fixed=False, packed=False):
        self.a = audio
        self.packed = packed
        if packed and (fixed or graph):
            raise ValueError("packed audio windows require dynamic eager shapes")
        if capacity is None:
            capacity = (
                int(os.getenv("FLIDE_ASCEND_ENCODER_GRAPH_CAPACITY", "4"))
                if graph
                else 4
            )
        if not 1 <= capacity <= 32:
            raise ValueError("encoder graph capacity must be between 1 and 32")
        self.enabled = graph
        self.fixed = fixed
        self.capacity = capacity
        self.graphs = {}
        self.lock = Lock()
        self.replays = self.fallbacks = 0

    def _compute(self, mel, lengths, sizes=None):
        # A short clip must see zero beyond conv1 even when its neighbour is
        # longer. The adaptor also expects zeros in the final partial group.
        encoder = self.a.audio_encoder
        first = F.gelu(encoder.conv1(mel.transpose(1, 2)))
        end = (lengths + 1) // 2
        outside = torch.arange(first.size(-1), device=mel.device) >= end[:, None]
        first = first.masked_fill(outside[:, None], 0)
        hidden = F.gelu(encoder.conv2(first)).transpose(1, 2)
        frames = (end + 1) // 2
        if sizes is not None:
            hidden = _packed_encoder(encoder, hidden, sizes)
            return self.a.audio_adaptor(hidden, frames)[0]
        pos = torch.arange(hidden.size(1), device=mel.device)
        valid = pos < frames[:, None]
        block = pos // encoder.block_size
        causal = block[:, None] >= block[None, :]
        mask = causal & valid[:, None, None, :]
        rotary = encoder.rotary_emb(hidden, pos[None])
        for layer in encoder.layers:
            hidden = layer(hidden, attention_mask=mask, position_embeddings=rotary)
        hidden = encoder.norm(hidden).masked_fill(~valid[..., None], 0)
        return self.a.audio_adaptor(hidden, frames)[0]

    def _inputs(self, clips, width, rows):
        weight = self.a.audio_encoder.conv1.conv.weight
        mel = weight.new_zeros(rows, width, self.a.c["input_size"])
        for row, clip in zip(mel, clips, strict=False):
            row[: len(clip)].copy_(clip)
        # Filler rows have one valid silent frame to avoid all-masked attention.
        lengths = [len(c) for c in clips] + [1] * (rows - len(clips))
        return mel, torch.tensor(lengths, device=weight.device)

    def run(self, clips):
        p = self.a.audio_encoder.conv1.conv.weight
        step = 4 * self.a.audio_adaptor.k
        length = max(map(len, clips))
        real = len(clips)
        if self.packed:
            sizes = [(len(c) + 3) // 4 for c in clips]
            return self._compute(*self._inputs(clips, length, real), sizes=sizes)
        active = (
            self.enabled
            and real > 1
            and p.device.type == "npu"
            and torch.is_inference_mode_enabled()
        )
        block = 128 if self.fixed else step
        width = ((length + block - 1) // block) * block
        if not active:
            return self._compute(*self._inputs(clips, width, real))
        return self._graph(torch.npu, clips, width, p)

    def _graph(self, api, clips, width, p):
        real = len(clips)
        rows = 1 << (real - 1).bit_length()
        bucket = ((width + 127) // 128) * 128
        with self.lock, api.device(p.device):
            stream = api.current_stream(p.device)
            key = (stream.npu_stream, rows, bucket, p.dtype)
            if key not in self.graphs and len(self.graphs) >= self.capacity:
                self.fallbacks += 1
                return self._compute(*self._inputs(clips, width, real))
            mel, sizes = self._inputs(clips, bucket, rows)
            if key not in self.graphs:
                side = api.Stream(device=p.device)
                side.wait_stream(stream)
                with api.stream(side):
                    for _ in range(2):
                        self._compute(mel, sizes)
                side.synchronize()
                graph = api.NPUGraph()
                with api.graph(graph, stream=side):
                    output = self._compute(mel, sizes)
                self.graphs[key] = graph, mel, sizes, output
            else:
                _, static, n, _ = self.graphs[key]
                static.copy_(mel)
                n.copy_(sizes)
            graph, _, _, output = self.graphs[key]
            with discard_on_error(self.graphs, key):
                graph.replay()
                result = output[:real].clone()
            self.replays += 1
            return result

    def encode(self, unique, dtype):
        from flide_qwen_audio_jev.audio import token_count

        c = self.a.c
        window = c["window_size"]
        rate = self.a.audio_adaptor.k * 4
        limit = min(32, c["max_windows_per_batch"])
        tolerance = min(200, c["bin_threshold"])
        outputs = {}
        candidates = []
        for key, (speech, counts) in unique.items():
            if (
                isinstance(speech, (tuple, list))
                and len(speech) == 1
                and 0 < len(speech[0]) <= min(window, 3000)
            ):
                n = len(speech[0])
                if counts != (token_count(n, rate, window),):
                    raise ValueError("audio frame count differs from planned spans")
                candidates.append((n, key))
            else:
                out = self.a.encode(speech).to(dtype)
                if len(out) != sum(counts):
                    raise ValueError("audio frame count differs from planned spans")
                outputs[key] = out
        candidates.sort(key=lambda x: x[0])
        start = 0
        while start < len(candidates):
            stop = start + 1
            while stop < min(start + limit, len(candidates)):
                if (
                    self.fixed
                    and (candidates[stop][0] - 1) // 128
                    != (candidates[start][0] - 1) // 128
                ):
                    break
                if candidates[stop][0] - candidates[start][0] > tolerance:
                    break
                stop += 1
            group = candidates[start:stop]
            clips = [unique[k][0][0] for _, k in group]
            encoded = self.run(clips).to(dtype)
            for (_, key), hidden in zip(group, encoded, strict=True):
                count = unique[key][1][0]
                if count > len(hidden):
                    raise ValueError("short encoded clip")
                outputs[key] = hidden[:count]
            start = stop
        return outputs
