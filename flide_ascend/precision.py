"""Opt-in, eager precision experiments for dedicated offline engines."""

from collections.abc import Mapping
from numbers import Real

import torch

from .backbones.gdn import ChunkGatedDelta, keep_float_residuals


def _eager(backbone):
    if getattr(backbone, "_ascend_precision_profile", None):
        raise ValueError("precision experiments require fresh engines")
    if backbone.dtype != torch.bfloat16:
        raise ValueError("expected BF16 weights")
    if (backbone.prefill.enabled
            or getattr(getattr(backbone, "flat_graph", None), "enabled", False)
            or getattr(getattr(backbone, "windows", None), "enabled", False)):
        raise ValueError("disable graph replay before precision experiments")
    if backbone.device.type == "npu" and torch.npu.matmul.allow_hf32:
        raise ValueError("disable NPU HF32 matmul before running this experiment")


def _float_embeddings(module, args, output):
    # Convert only the selected rows. The vocabulary table stays in BF16.
    return output.float()


def audio_precision(engine, profile):
    """Promote one part of Audio Tiny and the small decision heads to FP32."""
    backbone = engine.backbone
    _eager(backbone)
    if not hasattr(backbone, "audio") or not engine.heads:
        raise ValueError("expected a fresh ascend_audio engine")
    if profile == "encoder":
        backbone.audio.float()
    elif profile == "residual":
        keep_float_residuals(backbone.decoder, force=True)
    elif profile in ("attention", "frontend", "all-attention", "mlp"):
        if profile in ("frontend", "all-attention", "mlp"):
            # Audio features are inserted into the embedding buffer before
            # the first norm. Preserve them through the initial residual add.
            backbone.audio.float()
            backbone.decoder.get_input_embeddings().register_forward_hook(
                _float_embeddings
            )
            backbone.dtype = torch.float32
        # The norm hook sends each attention block inputs in its weight
        # dtype. The mlp profile retains the BF16 linear attention path.
        keep_float_residuals(backbone.decoder, force=True)
        for block in backbone.decoder.layers:
            if profile == "mlp":
                block.post_attention_layernorm.float()
                block.mlp.float()
            if getattr(block, "self_attn", None) is not None:
                block.input_layernorm.float()
                block.self_attn.float()
            elif profile == "all-attention":
                # Float inputs also bypass the BF16-only Ascend GDN kernel.
                block.input_layernorm.float()
                block.linear_attn.float()
    elif profile in ("decoder", "full"):
        if profile == "full":
            backbone.audio.float()
        backbone.decoder.float()
    else:
        raise ValueError("unknown audio profile")
    for head in engine.heads.values():
        head.w = [(w.float(), b.float()) for w, b in head.w]
    if profile in ("decoder", "full"):
        backbone.dtype = torch.float32
    backbone._ascend_precision_profile = profile
    return engine


def _float_input(module, args):
    return (args[0].float(), *args[1:])


def average_noul(first, second):
    """Combine two complete probability maps without consulting labels or the referee."""
    if (
        not isinstance(first, Mapping)
        or not isinstance(second, Mapping)
        or not first
        or first.keys() != second.keys()
    ):
        raise ValueError("expected matching nonempty question sets")
    out = {}
    for key, a in first.items():
        b = second[key]
        if any(
            not isinstance(v, Mapping)
            or v.get("type") != "noul"
            or not isinstance(v.get("noul"), Real)
            or isinstance(v["noul"], bool)
            or not 0 <= v["noul"] <= 1
            for v in (a, b)
        ):
            raise ValueError("only valid noul answers can be averaged")
        out[key] = {"type": "noul", "noul": (a["noul"] + b["noul"]) / 2}
    return out


def _projections(decoder):
    for name, layer in decoder.named_modules():
        if name.split(".")[-1] in ("o_proj", "out_proj") and isinstance(
            layer, torch.nn.Linear
        ):
            yield layer


class DualNoul:
    """Two independent OneJev engines, with FP32 attention outputs on the second."""

    @classmethod
    def shared(cls, first):
        """Dedicated offline OneJev pair. Share read-only weights, never decoder hooks."""
        from copy import copy

        base = first.backbone
        if (
            not hasattr(base, "shared_decoder")
            or first.format.name != "onejev"
            or first.sessions is not None
            or first._slots is not None
            or base.model.training
        ):
            raise ValueError(
                "expected an offline OneJev engine without sessions or adapters"
            )
        _eager(base)
        private = {id(p) for layer in _projections(base.lm) for p in layer.parameters()}
        second = copy(first)
        second.backbone = base.shared_decoder(private)
        return cls(first, second)

    def __init__(self, first, second):
        if first.backbone.lm is second.backbone.lm:
            raise ValueError("independent decoders required")
        if (
            first.backbone.device != second.backbone.device
            or first.model_dir != second.model_dir
        ):
            raise ValueError("both decoders must use the same checkpoint and device")
        for engine in (first, second):
            _eager(engine.backbone)
        projections = list(_projections(second.backbone.lm))
        if not projections:
            raise ValueError("no attention output projections")
        for engine in (first, second):
            keep_float_residuals(engine.backbone.lm, force=True)
        for layer in projections:
            layer.float()
            layer.register_forward_pre_hook(_float_input)
        first.backbone._ascend_precision_profile = "residual"
        second.backbone._ascend_precision_profile = "projection"
        self.engines = first, second

    def decide(self, request):
        if not request.questions or any(
            q.type != "noul" for q in request.questions.values()
        ):
            raise ValueError("DualNoul requires all-noul requests")
        (first, a), (second, b) = [engine.decide(request) for engine in self.engines]
        values = average_noul(
            first.model_dump()["answers"], second.model_dump()["answers"]
        )
        if values.keys() != request.questions.keys():
            raise ValueError("missing answers")
        answers = {k: first.answers[k].model_copy(update=v) for k, v in values.items()}
        return first.model_copy(update={"answers": answers}), {"passes": [a, b]}


class _TokenProjection:
    """Use the decoder's rounding at the output projection before the FP32 softmax."""

    def __init__(self, head, dtype):
        self.weight = head.weight.to(dtype)
        self.bias = None if head.bias is None else head.bias.to(dtype)
        self.softcap = head.softcap

    def __call__(self, hidden):
        scores = torch.nn.functional.linear(
            hidden.to(self.weight.dtype), self.weight, self.bias
        )
        if self.softcap:
            scores = (scores / self.softcap).tanh() * self.softcap
        return scores.float()


def token_precision(engine, profile):
    """Isolate projection rounding and the single-request cache boundary."""
    from flide.formats.next_token import NextToken, TokenRows

    if profile not in ("token-head", "direct-prefill", "token-dtype"):
        raise ValueError("unknown token precision profile")
    backbone = engine.backbone
    _eager(backbone)
    if (
        not isinstance(engine.format, NextToken)
        or not engine.heads
        or not all(isinstance(h, TokenRows) for h in engine.heads.values())
    ):
        raise ValueError("expected next_token projections")
    direct = profile != "token-head"
    if direct and (
        not hasattr(backbone, "direct_single_limit")
        or backbone.chunk_prefill
        or getattr(engine, "sessions", None) is not None
    ):
        raise ValueError("expected unchunked Qwen3.5 prefill without sessions")
    if profile != "direct-prefill":
        engine.heads = {
            name: _TokenProjection(head, backbone.dtype)
            for name, head in engine.heads.items()
        }
    if direct:
        backbone.direct_single_limit = 4096
    backbone._ascend_precision_profile = profile
    return engine


def match_token_dtype(engine):
    """Use model-dtype projection and direct prefill on a fresh Qwen3.5 engine."""
    return token_precision(engine, "token-dtype")


class ConfirmForks:
    """Re-evaluate uncertain text decisions individually without changing the model or prompt."""

    def __init__(self, engine, margin):
        from flide.formats.next_token import NextToken

        if not isinstance(engine.format, NextToken) or engine.sessions is not None:
            raise ValueError("expected a session-free next_token engine")
        if (
            isinstance(margin, bool)
            or not isinstance(margin, Real)
            or not 0 < margin <= 1
        ):
            raise ValueError("expected a probability margin in (0, 1]")
        self.engine = engine
        self.margin = margin
        self.min_prefix = self._configure(engine)

    def _configure(self, engine):
        backbone = engine.backbone
        if getattr(backbone, "gemma", False):
            return backbone.min_prefix
        if getattr(backbone, "_ascend_precision_profile", None) == "token-dtype":
            return 0
        raise ValueError("expected Gemma or a token-dtype engine")

    def _single(self, single, target):
        return self.engine.decide(single)[0]

    @staticmethod
    def gap(answer):
        import math

        if answer.type == "noul":
            values = [answer.noul, 1 - answer.noul]
        elif answer.type in ("choice", "score"):
            values = sorted(answer.probabilities.values(), reverse=True)
        else:
            raise ValueError("unsupported decision type")
        if (
            len(values) < 2
            or not math.isclose(sum(values), 1, abs_tol=1e-4)
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
        ):
            raise ValueError("invalid decision probabilities")
        return abs(values[0] - values[1])

    def confirm(self, request, response):
        if response.answers.keys() != request.questions.keys():
            raise ValueError("incomplete shared response")
        if len(response.answers) < 2:
            return response, []
        keys = [
            k
            for k, answer in response.answers.items()
            if self.gap(answer) <= self.margin
        ]
        if not keys:
            return response, []
        plan = self.engine.format.plan(request)
        if plan.vision is not None or len(plan.prefix) < self.min_prefix:
            return response, []
        positions = {data[0]: i for i, data in enumerate(plan.data)}
        if positions.keys() != request.questions.keys() or len(positions) != len(
            plan.suffixes
        ):
            raise ValueError("invalid branch mapping")
        answers = dict(response.answers)
        for key in keys:
            single = request.model_copy(
                update={"questions": {key: request.questions[key]}}
            )
            target = self.engine.format.plan(single)
            if (
                len(target.suffixes) != 1
                or target.prefix + target.suffixes[0]
                != plan.prefix + plan.suffixes[positions[key]]
            ):
                raise ValueError("different tokens for confirmation")
            result = self._single(single, target)
            if (
                result.answers.keys() != {key}
                or result.answers[key].type != answers[key].type
            ):
                raise ValueError("invalid single response")
            self.gap(result.answers[key])
            answers[key] = result.answers[key]
        return response.model_copy(update={"answers": answers}), keys

    def decide(self, request):
        from time import perf_counter

        start = perf_counter()
        response, stats = self.engine.decide(request)
        result, keys = self.confirm(request, response)
        return result, {"shared": stats, "confirmed": keys, "total_s": perf_counter() - start}


class VerifyBranches(ConfirmForks):
    """Recompute uncertain text branches without cache, padding or fused GDN.

    Use an isolated decoder for Qwen, sharing only the read-only parameters.
    Preserve the primary engine's head, cache policy and residual precision.
    """

    def _configure(self, engine):
        from flide.formats.next_token import TokenRows

        backbone = engine.backbone
        _eager(backbone)
        if (
            backbone.model.training
            or backbone.fused
            or getattr(engine, "_slots", None) is not None
            or not engine.heads
            or not all(isinstance(h, TokenRows) for h in engine.heads.values())
        ):
            raise ValueError("expected an offline unfused next_token engine")
        if getattr(backbone, "gemma", False):
            decoder = backbone.model.model
            if backbone.gemma_triton:
                raise ValueError("requires the original Gemma 4 decoder")
        elif (
            hasattr(backbone, "shared_decoder")
            and backbone.lm.config.model_type == "qwen3_5_text"
        ):
            decoder = backbone.shared_decoder(set()).lm
            if getattr(decoder, "_ascend_fp32_residuals", False):
                for handle in decoder._ascend_residual_hooks:
                    handle.remove()
                decoder._ascend_residual_hooks = []
                decoder._ascend_fp32_residuals = False
            for layer in decoder.layers:
                if isinstance(getattr(layer, "linear_attn", None), ChunkGatedDelta):
                    layer.linear_attn = layer.linear_attn.layer
        else:
            raise ValueError("expected Gemma 4 or Qwen3.5 text")
        if decoder.config._attn_implementation != "eager":
            raise ValueError("verification requires eager attention")
        self.decoder = decoder
        self.heads = {
            k: _TokenProjection(v, backbone.dtype) for k, v in engine.heads.items()
        }
        return 0

    @torch.inference_mode()
    def _single(self, single, target):
        from flide.formats.base import Read

        reads = target.branch_reads(0)
        if (
            target.attention != "causal"
            or target.vision is not None
            or target.offset
            or target.positions is not None
            or target.segments is not None
            or target.branch_media is not None
            or getattr(target, "stream", None) is not None
            or len(reads) != 1
            or reads[0].head not in self.heads
            or reads[0] != Read(reads[0].head)
        ):
            raise ValueError("expected one final causal text read")
        ids = torch.tensor(
            [target.prefix + target.suffixes[0]],
            dtype=torch.long,
            device=self.engine.backbone.device,
        )
        last = self.decoder(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        logits = self.heads[reads[0].head](last)
        return self.engine.format.finish(
            single, target, logits[:, None, None].tolist()
        )[0]
