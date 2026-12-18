"""Experimental Gemma 4 inference kernels. Import only on explicit opt-in."""
import os

import torch
import triton
import triton.language as tl


from .pointwise import _rounded


@triton.jit
def _norm_add(X, W, R, Y, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    pos = tl.program_id(0) * N + col
    valid = col < N
    x = tl.load(X + pos, valid, 0.).to(tl.float32)
    w = tl.load(W + col, valid, 0.).to(tl.float32)
    residual = tl.load(R + pos, valid, 0.)
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    normalized = _rounded(x * scale * w, residual)
    tl.store(Y + pos, _rounded(residual.to(tl.float32) + normalized, residual), valid)


@triton.jit
def _gelu_mul(X, U, Y, size, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < size
    x = tl.load(X + pos, valid, 0.).to(tl.float32)
    up = tl.load(U + pos, valid, 0.)
    # GELU(tanh approximation), written with sigmoid to avoid vendor libdevice.
    z = 1.5957691216057308 * x * (1.0 + 0.044715 * x * x)
    gate = x * tl.where(z < -88., 0., tl.sigmoid(tl.maximum(z, -88.)))
    tl.store(Y + pos, _rounded(_rounded(gate, up) * up.to(tl.float32), up), valid)


def norm_add(x, norm, residual):
    if x.ndim == 0 or x.shape != residual.shape or x.size(-1) != norm.weight.numel():
        raise ValueError('incompatible Gemma normalization shapes')
    if not x.numel():
        return torch.empty_like(x)
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.size(-1)
    _norm_add[(x.numel() // n,)](x, norm.weight.contiguous(), residual.contiguous(), y,
                                norm.eps if hasattr(norm, "eps") else norm.variance_epsilon, n, triton.next_power_of_2(n))
    return y


def gelu_mul(x, up):
    if x.shape != up.shape:
        raise ValueError('incompatible Gemma gate shapes')
    if not x.numel():
        return torch.empty_like(x)
    x = x.contiguous()
    y = torch.empty_like(x)
    _gelu_mul[(triton.cdiv(x.numel(), 1024),)](x, up.contiguous(), y, x.numel(), 1024)
    return y


class FusedLayer(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    @property
    def self_attn(self):
        return self.layer.self_attn

    def forward(self, hidden_states, per_layer_input=None, **kwargs):
        layer = self.layer
        x, _ = layer.self_attn(hidden_states=layer.input_layernorm(hidden_states), **kwargs)
        hidden = norm_add(x, layer.post_attention_layernorm, hidden_states)
        x = layer.pre_feedforward_layernorm(hidden)
        mlp = layer.mlp
        x = mlp.down_proj(gelu_mul(mlp.gate_proj(x), mlp.up_proj(x)))
        hidden = norm_add(x, layer.post_feedforward_layernorm, hidden)
        if layer.hidden_size_per_layer_input:
            x = gelu_mul(layer.per_layer_input_gate(hidden), per_layer_input)
            hidden = norm_add(layer.per_layer_projection(x), layer.post_per_layer_input_norm, hidden)
        return hidden * layer.layer_scalar


def install(decoder):
    if next(decoder.parameters()).device.type != 'npu' and os.getenv('TRITON_INTERPRET') != '1':
        raise ValueError('Gemma Triton requires Ascend or the CPU interpreter')
    if (decoder.config.hidden_activation != 'gelu_pytorch_tanh' or decoder.training
            or any(layer.enable_moe_block for layer in decoder.layers)):
        raise ValueError('expected dense inference-only Gemma 4 with tanh GELU')
    for i, layer in enumerate(decoder.layers):
        decoder.layers[i] = FusedLayer(layer).eval()
