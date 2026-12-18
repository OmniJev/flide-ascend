"""Opt-in dense decoder adapters. All changes are local to the loaded model."""

import os
from functools import partial

import torch
from torch import nn

from ..kernels.attention import PackedRanges, decoder_attention


def gemma_masks(batch, window):
    if batch.key_ranges is None:
        raise ValueError("missing packed key ranges")
    return {
        "full_attention": PackedRanges(batch.key_ranges, batch.positions),
        "sliding_attention": PackedRanges(batch.key_ranges, batch.positions, window),
    }


def _gemma_rotary_input(module, args, kwargs):
    # Gemma4TextRotaryEmbedding uses x only for device and output dtype.
    # As in Flide Gemma4.tables, keep cos/sin in FP32 through the fused
    # norm and rotation. Do not cast the full sequence of hidden states.
    x = args[0] if args else kwargs["x"]
    if x.dtype == torch.float32:
        return
    dummy = x.new_empty(0, dtype=torch.float32)
    if args:
        return (dummy, *args[1:]), kwargs
    return args, dict(kwargs, x=dummy)


def _eps(norm):
    return norm.eps if hasattr(norm, "eps") else norm.variance_epsilon


def _rows(x):
    return x.reshape(-1, x.size(-1))


class Norm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.eps = _eps(norm)

    def forward(self, x):
        from ..kernels.pointwise import rms_norm

        return rms_norm(_rows(x), self.weight, self.eps).reshape_as(x)


class SwiGLU(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.down_proj = mlp.down_proj
        self.n = mlp.gate_proj.out_features
        self.gu = nn.Linear(mlp.gate_proj.in_features, 2 * self.n, bias=False, device="meta")
        self.gu.weight = nn.Parameter(
            torch.cat((mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach())), requires_grad=False
        )

    def forward(self, x):
        from ..kernels.pointwise import swiglu

        gu = self.gu(_rows(x))
        if getattr(self.down_proj, "fuse_swiglu", False) and gu.stride(-1) == 1:
            return self.down_proj(gu, swiglu=True).reshape_as(x)
        return self.down_proj(swiglu(gu, self.n)).reshape_as(x)


class DecoderAttention(nn.Module):
    def __init__(self, layer, gemma):
        super().__init__()
        self.layer = layer
        self.gemma = gemma
        self.prefill = partial(decoder_attention, use_triton=os.getenv("FLIDE_ASCEND_PACKED_TRITON") == "1")
        self.fork = self.prefill
        if os.getenv("FLIDE_ASCEND_FORK_TRITON") == "1":
            from ..kernels.perf_ops import fork_attention

            self.fork = fork_attention
        self.is_kv_shared_layer = getattr(layer, "is_kv_shared_layer", False)

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        shared_kv_states=None,
        past_key_values=None,
        cache=None,
        **kwargs,
    ):
        from ..kernels.pointwise import gate, gemma_norm_rope, qk_norm_rope

        cache = cache if cache is not None else past_key_values
        layer = self.layer
        b, t, _ = hidden_states.shape
        d = layer.head_dim
        cos, sin = (table.expand(b, t, -1).reshape(b * t, -1).contiguous() for table in position_embeddings)

        def heads(x):
            return x.reshape(b * t, -1, d)

        def batched(x):
            return x.reshape(b, t, -1, d).transpose(1, 2)

        def rotary(x, norm):
            return gemma_norm_rope(heads(x), cos, sin, norm.weight, _eps(norm))

        proj = layer.q_proj(hidden_states)
        prefix = None
        if self.gemma:
            q = rotary(proj, layer.q_norm)
            if self.is_kv_shared_layer:
                k, v = shared_kv_states[layer.layer_type]
                prefix = getattr(cache, "_ascend_terminal", {}).get(layer.layer_type)
            else:
                raw = layer.k_proj(hidden_states)
                raw_v = raw if layer.v_proj is None else layer.v_proj(hidden_states)
                k = batched(rotary(raw, layer.k_norm))
                v = batched(
                    gemma_norm_rope(
                        heads(raw_v), None, None, getattr(layer.v_norm, "weight", None), _eps(layer.v_norm)
                    )
                )
        else:
            raw, g = proj.view(b * t, -1, 2 * d).chunk(2, -1)
            q, k = qk_norm_rope(
                raw,
                heads(layer.k_proj(hidden_states)),
                cos,
                sin,
                layer.q_norm.weight,
                layer.k_norm.weight,
                _eps(layer.q_norm),
            )
            k, v = batched(k), batched(heads(layer.v_proj(hidden_states)))

        if cache is not None and not self.is_kv_shared_layer:
            if hasattr(cache, "_ascend_terminal"):
                # These suffix caches are discarded after the call. Never append to the prefix.
                old = cache.layers[layer.layer_idx]
                prefix = old.keys[:1], old.values[:1]
            elif hasattr(cache, "update"):
                if past_key_values is not None:
                    k, v = cache.update(k, v, layer.layer_idx)
                else:
                    k, v = cache.update(k, v, layer.layer_idx, kwargs=kwargs)
        if self.gemma and layer.store_full_length_kv:
            shared_kv_states[layer.layer_type] = k, v
            if prefix is not None:
                cache._ascend_terminal[layer.layer_type] = prefix
        if isinstance(attention_mask, PackedRanges):
            if not self.gemma or cache is not None or b != 1:
                raise ValueError("packed Gemma requires one cache-free token stream")
            result = attention_mask.attend(q, k[0].transpose(0, 1), v[0].transpose(0, 1), layer.scaling)
            return layer.o_proj(result.reshape(1, t, -1)), None
        attend = self.fork if prefix is not None else self.prefill
        result = attend(batched(q), k, v, attention_mask, layer.scaling, prefix)
        result = result.transpose(1, 2).reshape(b * t, -1, d)
        if not self.gemma:
            result = gate(result, g)
        return layer.o_proj(result.reshape(b, t, -1)), None


class GemmaLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    @property
    def self_attn(self):
        return self.layer.self_attn

    def forward(self, hidden_states, per_layer_input=None, **kwargs):
        from ..kernels.pointwise import geglu, sandwich

        layer = self.layer
        shape = hidden_states.shape
        x, _ = self.self_attn(hidden_states=layer.input_layernorm(hidden_states), **kwargs)
        norm, pre = layer.post_attention_layernorm, layer.pre_feedforward_layernorm
        h, x = sandwich(_rows(x), _rows(hidden_states), norm.weight, _eps(norm), w2=pre.weight)
        mlp = layer.mlp
        x = mlp.down_proj(geglu(mlp.gate_proj(x), mlp.up_proj(x)))
        norm = layer.post_feedforward_layernorm
        if layer.hidden_size_per_layer_input:
            h, _ = sandwich(x, h, norm.weight, _eps(norm))
            x = layer.per_layer_projection(geglu(layer.per_layer_input_gate(h), _rows(per_layer_input)))
            norm = layer.post_per_layer_input_norm
        return sandwich(x, h, norm.weight, _eps(norm), scale=layer.layer_scalar)[0].reshape(shape)


def install(decoder, *, gemma=False):
    if os.getenv("FLIDE_ASCEND_POINTWISE") != "1":
        return False
    if decoder.training or (
        next(decoder.parameters()).device.type != "npu" and os.getenv("TRITON_INTERPRET") != "1"
    ):
        raise ValueError("pointwise kernels require an inference decoder on Ascend or the interpreter")
    cfg = decoder.config
    if cfg._attn_implementation != "eager":
        raise ValueError("the fused decoder requires explicit eager masks")
    if gemma:
        if (
            cfg.hidden_activation != "gelu_pytorch_tanh"
            or any(x.enable_moe_block for x in decoder.layers)
            or os.getenv("FLIDE_ASCEND_GEMMA_TRITON") == "1"
        ):
            raise ValueError("expected dense Gemma 4 without the alternative Gemma kernels")
    elif cfg.hidden_act != "silu" or any(
        x.mlp.gate_proj.bias is not None or x.mlp.up_proj.bias is not None for x in decoder.layers
    ):
        raise ValueError("expected bias-free Qwen3.5 SwiGLU")
    from ..kernels.pointwise import rms_norm  # noqa: F401 - fail at model load if optional Triton is missing

    if gemma:
        decoder.rotary_emb.register_forward_pre_hook(_gemma_rotary_input, with_kwargs=True)
    for i, layer in enumerate(decoder.layers):
        if hasattr(layer, "self_attn"):
            layer.self_attn = DecoderAttention(layer.self_attn, gemma).eval()
        if gemma:
            decoder.layers[i] = GemmaLayer(layer).eval()
        else:
            layer.input_layernorm = Norm(layer.input_layernorm).eval()
            layer.post_attention_layernorm = Norm(layer.post_attention_layernorm).eval()
            layer.mlp = SwiGLU(layer.mlp).eval()
    return True
