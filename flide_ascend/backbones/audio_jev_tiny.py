"""Audio-conditioned Qwen3.5 inference for Qwen-Audio-Jev Tiny."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from flide.backbones.base import Backbone
from flide.formats.base import FINAL

from ..runtime.audio_windows import AudioWindows
from ..runtime.execution import Execution
from ..runtime.flat_graph import FlatGraph
from ..runtime.prefill import Prefill
from .flat import fits_flat, flat_forward
from .fused import install as install_fused
from .gdn import enable_prefill, native_flat
from .projections import prepare


def audio_groups(prefix, lengths, *, width=4, owners=None):
    """Bound padded causal attention for long recordings without changing question order."""
    if width not in (4, 8, 16, 32, 64) or (owners is not None and len(owners) != len(lengths)):
        raise ValueError("invalid decoder grouping")
    budget = 4096 if width <= 8 else min(32768, max(16384, 512 * width))
    start = 0
    while start < len(lengths):
        stop = start + 1
        shortest = longest = prefix + lengths[start]
        while stop < min(len(lengths), start + width):
            if owners is not None and owners[stop] is not owners[start]:
                break
            length = prefix + lengths[stop]
            longest = max(longest, length)
            shortest = min(shortest, length)
            if longest > 1024 or longest > 2 * shortest or longest * (stop - start + 1) > budget:
                break
            stop += 1
        yield start, stop
        start = stop


def _encode_unique(audio, unique, dtype, combine):
    """Group only ordinary, single-window clips. Split by validated frame counts."""
    outputs = {}
    buckets = {}
    if combine:
        from flide_qwen_audio_jev.audio import token_count

        config = audio.c
        window = config["window_size"]
        rate = 4 * config["adaptor_downsample_rate"]
    for key, (speech, counts) in unique.items():
        if combine and isinstance(speech, (tuple, list)) and len(speech) == 1:
            frames = len(speech[0])
            if 0 < frames <= min(window, 3000):
                if token_count(frames, rate, window) != counts[0]:
                    raise ValueError("audio frame count differs from planned spans")
                buckets.setdefault(frames, []).append(key)
                continue
        output = audio.encode(speech).to(dtype)
        if len(output) != sum(counts):
            raise ValueError("audio frame count differs from planned spans")
        outputs[key] = output
    # Equal durations avoid extra padding. The upstream encoder still enforces
    # its own window limit and returns clips in input order.
    for keys in buckets.values():
        for start in range(0, len(keys), 8):
            group = keys[start:start + 8]
            clips = [unique[k][0][0] for k in group]
            size = unique[group[0]][1][0]
            output = audio.encode(clips).to(dtype)
            if len(output) != len(group) * size:
                raise ValueError("audio frame count differs from planned spans")
            outputs.update(zip(group, output.split(size), strict=True))
    return outputs


class _AudioGatedNorm(torch.nn.Module):
    """Tiny rounds only after the FP32 scale and SiLU gate."""

    def __init__(self, weight, eps):
        super().__init__()
        self.weight = weight
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate):
        value = hidden_states.float()
        value = value * torch.rsqrt(
            value.square().mean(-1, keepdim=True) + self.variance_epsilon
        )
        return (value * self.weight.float() * torch.nn.functional.silu(gate.float())).to(
            hidden_states.dtype
        )


class QwenAudioJevTiny(Backbone):
    """Use the shared audio encoder and run each audio-conditioned question through Qwen3.5."""

    branch_media = True
    session_states = False

    def __init__(self, decoder, audio):
        self.decoder, self.audio = decoder, audio
        self.batch_audio = os.getenv("FLIDE_ASCEND_AUDIO_BATCH", "0") == "1"
        self.audio_profile = os.getenv("FLIDE_ASCEND_AUDIO_PROFILE", "default")
        if self.audio_profile not in ("default", "isolated", "encoder", "decoder", "combined", "scale", "flat", "flat_packed", "flat_exact", "wide"):
            raise ValueError("unknown FLIDE_ASCEND_AUDIO_PROFILE")
        enable_prefill(decoder, audio=True)
        if ("FLIDE_ASCEND_AUDIO_PROFILE" not in os.environ and native_flat(decoder)
                and os.getenv("FLIDE_ASCEND_POINTWISE") != "1"
                and os.getenv("FLIDE_ASCEND_ENCODER_GRAPH") != "1"
                and os.getenv("FLIDE_ASCEND_AUDIO_FIXED") != "1"):
            self.audio_profile = "flat_packed"
        if self.audio_profile == "isolated":
            self.batch_audio = False
        self.flat_calls = 0
        self.windows = None
        self.width = 4
        if self.audio_profile in ("scale", "flat", "flat_packed", "flat_exact", "wide"):
            self.batch_audio = True
            self.width = int(os.getenv("FLIDE_ASCEND_AUDIO_WIDTH", "32"))
            if self.width not in (16, 32, 64):
                raise ValueError("expected 16, 32 or 64 decoder rows")
            if self.audio_profile in ("scale", "flat", "flat_packed"):
                self.windows = AudioWindows(
                    audio, packed=self.audio_profile == "flat_packed",
                    graph=os.getenv("FLIDE_ASCEND_ENCODER_GRAPH") == "1",
                    fixed=os.getenv("FLIDE_ASCEND_AUDIO_FIXED") == "1",
                )
        install_fused(decoder)
        if self.audio_profile in ("flat", "flat_packed", "flat_exact"):
            prepare(decoder)
        self.flat_triton = os.getenv("FLIDE_ASCEND_PACKED_TRITON") == "1"
        self.flat_graph = FlatGraph(decoder)
        self.prefill = Prefill(decoder, embeds=True)
        first = next(decoder.parameters())
        self.device, self.dtype = first.device, first.dtype
        self.num_layers = decoder.config.num_hidden_layers

    @classmethod
    def load(cls, model_dir, device, dtype="bfloat16"):
        from flide.backbones.load import build, load_into
        from flide_qwen_audio_jev.encoder import Audio
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        raw = json.loads((Path(model_dir) / "config.json").read_text())
        if raw.get("variant") != "tiny":
            raise ValueError("Ascend supports the Tiny variant of Qwen-Audio-Jev")
        config = Qwen3_5TextConfig(**raw["text_config"])
        config._attn_implementation = "sdpa" if os.getenv("FLIDE_ASCEND_AUDIO_SDPA") == "1" else "eager"
        cpu = torch.device("cpu")
        decoder = build(Qwen3_5TextModel, config, cpu, getattr(torch, dtype))
        load_into(decoder, model_dir, cpu, key_map=[(r"^language_model\.", "")],
                  skip=("audio_encoder.", "audio_adaptor.", "jev_decision_head."))
        # Transformers rounds the normalized values before applying the gate.
        # Use the checkpoint's audio convention on both flat and eager paths.
        for block in decoder.layers:
            mixer = getattr(block, "linear_attn", None)
            if mixer is not None:
                mixer.norm = _AudioGatedNorm(mixer.norm.weight, config.rms_norm_eps)
        if dtype == "bfloat16":
            audio = Audio.load(model_dir, raw, device)
        else:
            # The upstream Audio.load builds BF16 unconditionally. Load directly
            # from the checkpoint for FP32 so no intermediate rounding occurs.
            from flide.backbones.load import checkpoint_files
            from safetensors import safe_open
            from transformers.initialization import no_init_weights

            # Construct weights at the requested precision, preserving explicit FP32 rotary buffers.
            previous = torch.get_default_dtype()
            try:
                torch.set_default_dtype(getattr(torch, dtype))
                with no_init_weights():
                    audio = Audio(raw["audio_config"], raw["hidden_size"], raw["variant"])
            finally:
                torch.set_default_dtype(previous)
            state = {}
            for shard in checkpoint_files(str(model_dir)):
                with safe_open(shard, framework="pt", device="cpu") as source:
                    for key in source.keys():  # noqa: SIM118 - safe_open exposes keys, not iteration
                        if key.startswith(("audio_encoder.", "audio_adaptor.")):
                            state[key] = source.get_tensor(key)
            audio.load_state_dict(state, strict=True)
            audio = audio.eval().requires_grad_(False).to(device)
        if os.getenv("FLIDE_ASCEND_AUDIO_ENCODER_FP32") == "1":
            audio.float()
        return cls(decoder.to(device).eval(), audio)

    def _encode_media(self, batch, dtype):
        # Each reference retains its own span even when two roles or requests
        # share a clip. The encoder concatenates its outputs in clip order.
        unique, order = {}, []
        # pack() emits ALL prefixes before any branch, including across jobs.
        items = [getattr(job, "prefix_media", None) for job in batch.jobs]
        items.extend(item for job in batch.jobs for item in job.media or ())
        for item in items:
            if item is None:
                continue
            spans, value = item
            end = 0
            if not spans:
                raise ValueError("missing audio spans")
            for start, size in sorted(spans):
                if start < end or size < 1:
                    raise ValueError("invalid or overlapping audio spans")
                end = start + size
            speech = value['speech']
            # Preserve window grouping: changing the encoder batch shape
            # can change BF16 results even for two identical input clips.
            if isinstance(speech, (list, tuple)):
                if len(spans) != len(speech):
                    raise ValueError('expected one token span per clip')
                key = tuple(map(id, speech))
            else:
                key = id(speech)
            counts = tuple(n for _, n in spans)
            _, expected = unique.setdefault(key, (speech, counts))
            if counts != expected:
                raise ValueError("shared clip spans disagree")
            order.append(key)
        if not order:
            raise ValueError("missing audio clips for planned media")
        # Equal-frame groups avoid changing the encoder attention width.
        # This still allows the entire decoder batch to share one Flat call.
        combine = getattr(self, "audio_profile", "default") in ("encoder", "combined", "flat_exact")
        windows = getattr(self, "windows", None)
        outputs = windows.encode(unique, dtype) if windows else _encode_unique(self.audio, unique, dtype, combine)
        return torch.cat([outputs[key] for key in order])

    @torch.inference_mode()
    def forward(self, batch, pad_to=None):
        if not batch.reads:
            return {}
        if (set(batch.reads) != {FINAL} or batch.pos3 is not None or batch.resumes or batch.marks
                or batch.ctx is not None or batch.vision or batch.embeds is not None
                or any(job.offset or job.blocks or job.prefix_two_way or job.segments for job in batch.jobs)):
            raise ValueError("Qwen-Audio-Jev Tiny reads final decoder states from causal audio requests")

        layout = Execution(batch)
        embeds = self.decoder.get_input_embeddings()(batch.input_ids)
        if batch.media:
            media = self._encode_media(batch, embeds.dtype)
            if len(media) != len(batch.media_rows):
                raise ValueError("Qwen-Audio-Jev Tiny audio frames do not match the planned token spans")
            embeds.index_copy_(0, batch.media_rows, media)

        if self.audio_profile in ("flat", "flat_packed", "flat_exact") and fits_flat(batch, 1024):
            self.flat_calls += 1
            return {FINAL: flat_forward(self.decoder, layout, embeds, use_triton=self.flat_triton, graph=self.flat_graph)}
        output_rows = layout.readout()
        # Keep each branch independent. Right padding is invisible to causal reads.
        # Store only views until the bounded group is materialized.
        pending = []
        # Flide merges plans with equal text prefixes before calling forward.
        # All questions of one plan share a media dictionary. The feature
        # tensor itself may be shared across requests, so it cannot identify one.
        owners = [] if self.audio_profile == "isolated" else None
        width = 8 if self.audio_profile in ("decoder", "combined") else self.width
        for j in range(batch.n_jobs):
            (lo, hi), = layout.prefix[j]
            for i, tail in enumerate(layout.branches(j, embeds)):
                pending.append((embeds[lo:hi], tail, j if i == 0 else None))
                if owners is not None:
                    media = batch.jobs[j].media
                    owners.append(media[i][1] if media and media[i] else batch.jobs[j])
            if self.batch_audio and j + 1 < batch.n_jobs:
                continue
            lengths = [len(pre) + len(tail) for pre, tail, _ in pending]
            if width >= 8 and len(lengths) > 4:
                order = sorted(range(len(lengths)), key=lengths.__getitem__)
                if self.batch_audio:
                    output_rows.reorder_prefixes([pending[i][2] for i in order if pending[i][2] is not None])
                output_rows.reorder_suffixes(order)
                pending = [pending[i] for i in order]
                lengths = [lengths[i] for i in order]
            for start, stop in audio_groups(0, lengths, width=width, owners=owners):
                group = pending[start:stop]
                sequences = [torch.cat((pre, tail)) for pre, tail, _ in group]
                inputs = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
                hidden = self.prefill(inputs)
                for index, (pre, tail, first) in enumerate(group):
                    if first is not None:
                        output_rows.prefix(hidden[index, :len(pre)])
                    output_rows.suffix(hidden[index, len(pre):len(pre) + len(tail)])
                del hidden, inputs, sequences
            pending.clear()
            if owners is not None:
                owners.clear()
        return {FINAL: output_rows.finish()}
