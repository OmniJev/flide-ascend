"""Coalesce ordinary linear weights once for the opt-in packed decoder."""

import os

import torch
from torch import nn
from torch.nn import functional as F


def _pack(owner, names):
    modules = [getattr(owner, name, None) for name in names]
    if any(type(m) is not nn.Linear or m.bias is not None for m in modules):
        return
    weights = [m.weight for m in modules]
    if len({(w.device, w.dtype, w.size(1)) for w in weights}) != 1:
        return
    if weights[0].is_meta or hasattr(owner, "_ascend_joint"):
        return
    sizes = tuple(w.size(0) for w in weights)
    joint = torch.cat(weights)
    # The ordinary forward and state_dict still see the original parameters.
    # Their storage is shared with the nonpersistent joint matrix.
    for weight, view in zip(weights, joint.split(sizes), strict=True):
        weight.set_(view)
    owner.register_buffer("_ascend_joint", joint, persistent=False)
    owner._ascend_parts = names, sizes


@torch.inference_mode()
def prepare(decoder):
    decoder._ascend_batch_short = os.getenv("FLIDE_ASCEND_SDPA_BUCKETS", "1") == "1"
    for block in decoder.layers:
        mixer = getattr(block, "linear_attn", None)
        if mixer is not None:
            _pack(
                getattr(mixer, "layer", mixer),
                ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"),
            )
        else:
            attn = getattr(block.self_attn, "layer", block.self_attn)
            _pack(attn, ("q_proj", "k_proj", "v_proj"))
        _pack(block.mlp, ("gate_proj", "up_proj"))


def project(owner, x, *names):
    layers = [getattr(owner, name) for name in names]
    joint = getattr(owner, "_ascend_joint", None)
    # Precision conversion, quantization or adapters can replace a component.
    if (
        joint is not None
        and owner._ascend_parts[0] == names
        and all(
            type(m) is nn.Linear
            and m.bias is None
            and not m._forward_hooks
            and not m._forward_pre_hooks
            and m.weight.untyped_storage().data_ptr()
            == joint.untyped_storage().data_ptr()
            for m in layers
        )
    ):
        return F.linear(x, joint).split(owner._ascend_parts[1], dim=-1)
    return tuple(layer(x) for layer in layers)


def feed_forward(mlp, x):
    if not hasattr(mlp, "_ascend_joint"):
        return mlp(x)
    gate, up = project(mlp, x, "gate_proj", "up_proj")
    return mlp.down_proj(mlp.act_fn(gate) * up)
