"""Audio-conditioned Qwen3.5 inference for Qwen-Audio-Jev Tiny."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from flide.backbones.base import Backbone
from flide.formats.base import FINAL

from ..runtime.execution import Execution
from .fused import install as install_fused

from .gdn import enable_prefill
from ..runtime.prefill import Prefill


def audio_groups(prefix, lengths):
    """Bound padded causal attention for long recordings without changing question order."""
    start = 0
    while start < len(lengths):
        stop = start + 1
        first = longest = prefix + lengths[start]
        while stop < min(len(lengths), start + 4):
            length = prefix + lengths[stop]
            longest = max(longest, length)
            if longest > 1024 or longest > 2 * min(first, length):
                break
            stop += 1
        yield start, stop
        start = stop


class QwenAudioJevTiny(Backbone):
    """Use the shared audio encoder and run each audio-conditioned question through Qwen3.5."""

    branch_media = True
    session_states = False

    def __init__(self, decoder, audio):
        self.decoder, self.audio = decoder, audio
        enable_prefill(decoder, audio=True)
        install_fused(decoder)
        self.prefill = Prefill(decoder, embeds=True)
        first = next(decoder.parameters())
        self.device, self.dtype = first.device, first.dtype
        self.num_layers = decoder.config.num_hidden_layers

    @classmethod
    def load(cls, model_dir, device, dtype="bfloat16"):
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        from flide.backbones.load import build, load_into
        from flide_qwen_audio_jev.encoder import Audio

        raw = json.loads((Path(model_dir) / "config.json").read_text())
        if raw.get("variant") != "tiny":
            raise ValueError("Ascend supports the Tiny variant of Qwen-Audio-Jev")
        config = Qwen3_5TextConfig(**raw["text_config"])
        config._attn_implementation = "eager"
        cpu = torch.device("cpu")
        decoder = build(Qwen3_5TextModel, config, cpu, getattr(torch, dtype))
        load_into(decoder, model_dir, cpu, key_map=[(r"^language_model\.", "")],
                  skip=("audio_encoder.", "audio_adaptor.", "jev_decision_head."))
        if dtype == "bfloat16":
            audio = Audio.load(model_dir, raw, device)
        else:
            # The upstream Audio.load builds BF16 unconditionally. Load directly
            # from the checkpoint for FP32 so no intermediate rounding occurs.
            from safetensors import safe_open
            from flide.backbones.load import checkpoint_files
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
                    for key in source.keys():
                        if key.startswith(("audio_encoder.", "audio_adaptor.")):
                            state[key] = source.get_tensor(key)
            audio.load_state_dict(state, strict=True)
            audio = audio.eval().requires_grad_(False).to(device)
        return cls(decoder.to(device).eval(), audio)

    def _encode_media(self, batch, dtype):
        # Each reference retains its own span even when two roles or requests
        # share a clip. The encoder concatenates its outputs in clip order.
        encoded, chunks = {}, []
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
            if key not in encoded:
                output = self.audio.encode(speech).to(dtype)
                if len(output) != sum(counts):
                    raise ValueError('audio frame count differs from planned spans')
                encoded[key] = counts, output
            expected, output = encoded[key]
            if counts != expected:
                raise ValueError('shared clip spans disagree')
            chunks.append(output)
        if not chunks:
            raise ValueError("missing audio clips for planned media")
        return torch.cat(chunks)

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

        output_rows = layout.readout()
        for j in range(batch.n_jobs):
            (lo, hi), = layout.prefix[j]
            branches = layout.branches(j, embeds)
            for start, stop in audio_groups(hi - lo, list(map(len, branches))):
                sequences = [torch.cat((embeds[lo:hi], tail)) for tail in branches[start:stop]]
                inputs = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
                hidden = self.prefill(inputs)
                if start == 0:
                    output_rows.prefix(hidden[0, :hi - lo])
                output_rows.suffixes(row[hi - lo:len(seq)] for row, seq in zip(hidden, sequences))
                del hidden, inputs, sequences
        return {FINAL: output_rows.finish()}
