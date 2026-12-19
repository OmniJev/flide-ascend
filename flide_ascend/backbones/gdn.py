"""Ascend 910B2 prefill for the Qwen3.5 linear attention layers."""

from __future__ import annotations

import os

import torch
from packaging.version import Version
from torch import nn
from torch.nn import functional as F
from transformers import __version__ as transformers_version

from ..kernels.delta import chunk_rule, log_decay
from ..kernels.delta import normalize as l2norm
from .projections import project


def causal_silu(projected, weight, length):
    """Depthwise four-tap convolution in Flide order, including cached history."""
    if (
        projected.ndim != 3
        or weight.shape != (projected.size(1), 1, 4)
        or not 0 < length <= projected.size(2)
    ):
        raise ValueError("invalid causal convolution layout")
    # Only three predecessors can contribute to the first new token.
    x = projected[..., -(length + 3) :].transpose(1, 2).float()
    if x.size(1) < length + 3:
        x = F.pad(x, (0, 0, length + 3 - x.size(1), 0))
    taps = weight[:, 0].float()
    acc = x[:, 3:] * taps[:, 3]
    for j in (2, 1, 0):
        acc.addcmul_(x[:, j : j + length], taps[:, j])
    return F.silu(acc).to(projected.dtype)


def _native(q, k, v, gate, decay, state, sizes):
    return torch.ops.npu.npu_chunk_gated_delta_rule(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        beta=gate.contiguous(),
        initial_state=state,
        actual_seq_lengths=sizes,
        scale=q.size(-1) ** -0.5,
        g=decay.contiguous(),
    )


def native_segments(q, k, v, gate, decay, segments, *, run=_native):
    # CANN consumes [stream, head, V, K]. Keep this orientation across both calls.
    n = segments.roots
    cut = segments.cut
    args = (q, k, v, gate, decay)
    initial = v.new_zeros((n, v.size(1), v.size(2), q.size(2)))
    first, state = run(*(a[:cut] for a in args), initial, segments.sizes[:n])
    if not segments.parents:
        return first
    inherited = (
        state.to(initial.dtype).index_select(0, segments.parent_index).contiguous()
    )
    leaves, _ = run(*(a[cut:] for a in args), inherited, segments.sizes[n:])
    return torch.cat((first, leaves), 0)


def _reference(q, k, v, gate, decay, segments):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_chunk_gated_delta_rule,
    )

    states, outputs = [], []
    streams = [t.split(segments.lengths) for t in (q, k, v, gate, decay)]
    for i, (a, b, c, beta, g) in enumerate(zip(*streams, strict=True)):
        root = i < segments.roots
        parent = None if root else states[segments.parents[i - segments.roots]]
        out, final = torch_chunk_gated_delta_rule(
            a[None],
            b[None],
            c[None],
            g=g[None],
            beta=beta[None],
            initial_state=parent,
            output_final_state=root and bool(segments.parents),
            use_qk_l2norm_in_kernel=True,
        )
        if root:
            states.append(final)
        outputs.append(out[0])
    return torch.cat(outputs)


def segmented_delta(layer, x, segments):
    projected, z, a, b = project(
        layer, x, "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"
    )
    conv = segments.convolve(layer.conv1d, projected.transpose(1, 2))
    mixed = F.silu(conv.transpose(1, 2))[0]
    q, k, v = mixed.split((layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
    heads = layer.num_v_heads
    q, k = (t.reshape(len(t), layer.num_k_heads, layer.head_k_dim) for t in (q, k))
    if heads != layer.num_k_heads:
        q, k = (t.repeat_interleave(heads // layer.num_k_heads, dim=1) for t in (q, k))
    v = v.reshape(len(v), heads, layer.head_v_dim)
    decay = log_decay(a[0], layer.A_log, layer.dt_bias)
    gate = b[0].sigmoid()
    if x.device.type == "npu":
        out = native_segments(l2norm(q), l2norm(k), v, gate, decay, segments)
    else:
        out = _reference(q, k, v, gate, decay, segments)
    values = layer.norm(
        out.reshape(-1, layer.head_v_dim), z.reshape(-1, layer.head_v_dim)
    )
    return layer.out_proj(values.reshape(1, x.size(1), -1))


class ChunkGatedDelta(nn.Module):
    """Use the fused BF16 kernel for dense prefill and cached branches."""

    def __init__(self, layer, *, audio=False):
        super().__init__()
        self.layer = layer
        self.portable = not audio and os.getenv("FLIDE_ASCEND_GDN_PORTABLE") == "1"
        self.decay_kernel = None
        if not audio and os.getenv("FLIDE_ASCEND_DELTA_TRITON") == "1":
            from ..kernels.extra_ops import decay_beta

            self.decay_kernel = decay_beta
        self.prepare_kernel = None
        conv = getattr(layer, "conv1d", None)
        eligible = (
            not audio
            and conv is not None
            and conv.kernel_size == (4,)
            and conv.padding == (3,)
            and conv.stride == (1,)
            and conv.dilation == (1,)
            and conv.bias is None
            and conv.groups == conv.in_channels == conv.out_channels
            and conv.weight.is_contiguous()
        )
        # Keep the vendor convolution for the measured NPU default. The
        # portable and Triton implementations follow Flide's rounding order.
        self.four_tap = eligible and self.portable
        if eligible and os.getenv("FLIDE_ASCEND_GDN_PREP_TRITON") == "1":
            from ..kernels.perf_ops import gdn_prepare

            self.prepare_kernel = gdn_prepare
        self.gated_kernel = None
        if (
            not audio
            and os.getenv(
                "FLIDE_ASCEND_GDN_TRITON", os.getenv("FLIDE_ASCEND_POINTWISE")
            )
            == "1"
        ):
            from ..kernels.pointwise import gated_rms

            self.gated_kernel = gated_rms
        self.cache_supported = Version(transformers_version) >= Version("5.20.2")

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        cache_params = kwargs.pop("cache", cache_params)
        x, layer = hidden_states, self.layer
        batch, length, _ = x.shape
        segments = kwargs.pop("segments", None)
        if segments is not None and (
            batch != 1
            or cache_params is not None
            or attention_mask is not None
            or self.portable
            or x.device.type != "npu"
            or kwargs.get("cu_seq_lens_q") is not None
            or x.dtype != torch.bfloat16
            or sum(segments.lengths) != length
        ):
            raise ValueError("invalid flat GDN request")
        if segments is not None:
            return segmented_delta(layer, x, segments)
        if (
            (cache_params is not None and not self.cache_supported)
            or attention_mask is not None
            or kwargs.get("cu_seq_lens_q") is not None
            or (
                not self.portable
                and (x.dtype != torch.bfloat16 or x.device.type != "npu")
            )
            or not 1 <= length <= 1024
        ):
            return layer(
                x, cache_params=cache_params, attention_mask=attention_mask, **kwargs
            )

        # The NPU state layout is [B, H, V, K]. Transformers stores [B, H, K, V].
        # The forked cache owns the branch state, never the original prefix.
        heads, dim = layer.num_v_heads, layer.head_v_dim
        shape = (batch * length, heads, dim)
        projected = layer.in_proj_qkv(x).transpose(1, 2)
        state = None
        if cache_params is not None:
            index = layer.layer_idx
            previous = None
            if hasattr(cache_params, "get_recurrent_state"):
                previous = cache_params.get_recurrent_state(index, state_idx=0)
            elif cache_params.has_previous_state(index, state_idx=0):
                previous = cache_params.layers[index].recurrent_states[0]
            if previous is not None:
                state = (
                    previous.transpose(-1, -2)
                    .to(torch.float32 if self.portable else x.dtype)
                    .contiguous()
                )
            projected = cache_params.update_conv_state(
                projected, index, conv_kernel_size=layer.conv_kernel_size
            )
        if state is None:
            streams = batch
            state = x.new_zeros((streams, heads, dim, dim))
        if self.prepare_kernel is not None:
            q, k, v = self.prepare_kernel(
                projected, layer.conv1d.weight, length, layer.num_k_heads, heads, dim
            )
        else:
            if self.four_tap:
                mixed = causal_silu(projected, layer.conv1d.weight, length)
            else:
                mixed = layer.conv1d(projected)[:, :, : projected.shape[-1]]
                mixed = F.silu(mixed[:, :, -length:].transpose(1, 2))
            key_width = layer.num_k_heads * dim
            q, k, v = mixed.split((key_width, key_width, heads * dim), dim=-1)

            def normalize(y):
                y = y.reshape(batch * length, layer.num_k_heads, dim)
                if heads != layer.num_k_heads:
                    y = y.repeat_interleave(heads // layer.num_k_heads, dim=1)
                return l2norm(y)

            q, k, v = normalize(q), normalize(k), v.reshape(shape)

        a, beta = layer.in_proj_a(x), layer.in_proj_b(x)
        if self.decay_kernel is not None:
            decay, gate = self.decay_kernel(a, beta, layer.A_log, layer.dt_bias)
            if not self.portable:
                gate = gate.to(beta.dtype)
        else:
            decay = log_decay(a, layer.A_log, layer.dt_bias)
            gate = beta.float().sigmoid() if self.portable else beta.sigmoid()
        if self.portable:
            layout = (batch, length, heads, dim)
            output, final = chunk_rule(
                q.view(layout),
                k.view(layout),
                v.reshape(layout),
                decay,
                gate,
                state.transpose(-1, -2),
                use_triton=self.decay_kernel is not None,
            )
            final = final.transpose(-1, -2)
        else:
            output, final = _native(
                q,
                k,
                v,
                gate.flatten(0, 1),
                decay.flatten(0, 1),
                state,
                torch.full((batch,), length, device=x.device, dtype=torch.int32),
            )
        if cache_params is not None:
            cache_params.update_recurrent_state(
                final.transpose(-1, -2).contiguous(), index
            )
        h = self._gated_output(
            output.reshape(shape),
            layer.in_proj_z(x).reshape(batch * length, heads * dim),
        )
        return layer.out_proj(h.reshape(batch, length, -1).to(x.dtype))

    def _gated_output(self, output, z):
        layer = self.layer
        if self.gated_kernel is not None:
            return self.gated_kernel(
                output, z, layer.norm.weight, layer.layer_norm_epsilon
            )
        h = output.float()
        h = h * torch.rsqrt(
            h.square().mean(-1, keepdim=True) + layer.layer_norm_epsilon
        )
        gate = F.silu(z.reshape_as(output).float())
        return (h * layer.norm.weight.float() * gate).flatten(1)


def enable_prefill(decoder, *, audio=False):
    # Audio Tiny flips its tone decision with the experimental portable recurrence.
    # Keep the existing vendor/Transformers recurrence and gate for this family.
    if not audio and os.getenv("FLIDE_ASCEND_GDN_PORTABLE") == "1":
        for block in decoder.layers:
            layer = getattr(block, "linear_attn", None)
            if layer is not None:
                if (
                    layer.head_k_dim != layer.head_v_dim
                    or layer.num_v_heads % layer.num_k_heads
                    or layer.activation != "silu"
                ):
                    raise ValueError("unsupported portable GDN layout")
                block.linear_attn = ChunkGatedDelta(layer).eval()
        return
    weight = next(decoder.parameters())
    if (
        weight.device.type != "npu"
        or weight.dtype != torch.bfloat16
        or os.getenv("FLIDE_ASCEND_FUSED", "1") == "0"
        or not hasattr(torch.ops.npu, "npu_chunk_gated_delta_rule")
        or not torch.npu.get_device_name(weight.device.index).startswith("Ascend910B")
    ):
        return
    for block in decoder.layers:
        layer = getattr(block, "linear_attn", None)
        if (
            layer is not None
            and getattr(layer, "num_k_heads", None) == 16
            and (
                layer.num_v_heads == 16
                or (
                    layer.num_v_heads == 32
                    and os.getenv("FLIDE_ASCEND_GROUPED_GDN") == "1"
                )
            )
            and layer.head_k_dim == layer.head_v_dim == 128
            and layer.activation == "silu"
            and hasattr(layer, "in_proj_qkv")
            and hasattr(layer, "layer_norm_epsilon")
        ):
            block.linear_attn = ChunkGatedDelta(layer, audio=audio)


def native_flat(decoder):
    """Automatic routing requires native variable-length recurrence in every GDN block."""
    mixers = [block.linear_attn for block in decoder.layers
              if getattr(block, "linear_attn", None) is not None]
    return bool(mixers) and all(
        isinstance(layer, ChunkGatedDelta) and not layer.portable for layer in mixers
    ) and Version(transformers_version) >= Version("5.20.2")


def _start_fp32(module, args, kwargs):
    if args:
        return (args[0].float(), *args[1:]), kwargs
    kwargs["hidden_states"] = kwargs["hidden_states"].float()
    return args, kwargs


def _projection_dtype(module, args, output):
    return output.to(module.weight.dtype)


def keep_float_residuals(decoder, *, force=False):
    """Accumulate OneJev's residual stream in FP32 but keep projections in BF16."""
    mode = os.getenv("FLIDE_ASCEND_FP32_RESIDUAL", "1")
    if mode not in ("0", "1"):
        raise ValueError("FLIDE_ASCEND_FP32_RESIDUAL must be 0 or 1")
    if getattr(decoder, "_ascend_fp32_residuals", False):
        return
    if mode == "0" and not force:
        return
    if not force and not any(
        isinstance(getattr(block, "linear_attn", None), ChunkGatedDelta)
        for block in decoder.layers
    ):
        return
    handles = [
        decoder.layers[0].register_forward_pre_hook(_start_fp32, with_kwargs=True)
    ]
    for block in decoder.layers:
        handles.append(block.input_layernorm.register_forward_hook(_projection_dtype))
        handles.append(
            block.post_attention_layernorm.register_forward_hook(_projection_dtype)
        )
    decoder._ascend_residual_hooks = handles
    decoder._ascend_fp32_residuals = True
