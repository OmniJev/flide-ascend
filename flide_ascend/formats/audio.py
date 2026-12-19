"""Optional audio format with instance-local reuse of in-flight mel features."""
import os
from concurrent.futures import Future
from hashlib import sha256
from threading import Lock
from weakref import WeakValueDictionary

import torch
from flide.formats import register
from flide.formats.base import media_bytes
from flide_qwen_audio_jev import QwenAudioJev, audio


class ClipFeatures:
    """Deduplicate concurrent requests without retaining audio after plan release."""

    def __init__(self):
        self.lock = Lock()
        self.live = WeakValueDictionary()
        self.active = {}

    def get(self, data, filters):
        key = sha256(data).digest()
        with self.lock:
            feature = self.live.get(key)
            if feature is not None:
                return feature
            pending = self.active.get(key)
            if pending is None:
                self.active[key] = Future()
        if pending is not None:
            return pending.result()
        try:
            feature = audio.log_mel(audio.samples(data), filters)
        except BaseException as error:
            with self.lock:
                self.active.pop(key).set_exception(error)
            raise
        with self.lock:
            self.live[key] = feature
            self.active.pop(key).set_result(feature)
        return feature


@register('ascend_audio')
class AscendAudio(QwenAudioJev):
    @classmethod
    def detect(cls, *args, **kwargs):
        # Only explicit selection may change another platform's format.
        return False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.features = ClipFeatures()

    def load_heads(self, backbone):
        # Flide's default format preserves the checkpoint BF16 head dtype
        # even for FP32 validation. Keep the entire explicit plugin path aligned.
        heads = super().load_heads(backbone)
        for head in heads.values():
            head.w = [(w.to(backbone.dtype), b.to(backbone.dtype)) for w, b in head.w]
        auto = (getattr(backbone, "audio_profile", None) == "flat_packed"
                and backbone.device.type == "npu" and backbone.dtype == torch.bfloat16
                and os.getenv("FLIDE_ASCEND_DISABLE_HF32", "1") == "1"
                and not backbone.prefill.enabled and not backbone.flat_graph.enabled)
        precision = os.getenv("FLIDE_ASCEND_AUDIO_PRECISION", "encoder" if auto else "bf16")
        if precision not in ("encoder", "bf16", "mlp"):
            raise ValueError("expected encoder, bf16 or mlp for FLIDE_ASCEND_AUDIO_PRECISION")
        if precision != "bf16":
            from types import SimpleNamespace

            from ..precision import audio_precision

            audio_precision(SimpleNamespace(backbone=backbone, heads=heads), precision)
        return heads

    def _clips(self, request):
        clips = request.audio
        if isinstance(clips, str):
            clips = [clips]
        if not isinstance(clips, list) or not 1 <= len(clips) <= 2 or not all(isinstance(c, str) for c in clips):
            raise ValueError('audio requires one or two base64 clips')
        roles = getattr(request, 'audio_roles', None)
        if roles is None:
            roles = ['input'] * len(clips)
        if not isinstance(roles, list) or len(roles) != len(clips):
            raise ValueError('audio_roles requires one role per clip')
        unique = {c: self.features.get(media_bytes(c, 'audio'), self.filters) for c in dict.fromkeys(clips)}
        return [unique[c] for c in clips], roles
