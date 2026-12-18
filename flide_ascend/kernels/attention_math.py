"""Shared mask semantics and online softmax for packed and forked attention."""

import triton
import triton.language as tl


@triton.jit
def apply_mask(scores, allowed, bias, MODE: tl.constexpr):
    if MODE == 1:
        allowed = allowed & (bias != 0)
    else:
        # Mask sentinels must exclude bad values from the poison check too.
        if bias.dtype == tl.float16:
            allowed = allowed & ~(bias.to(tl.float32) <= -65504.0)
        else:
            allowed = allowed & ~(bias.to(tl.float32) <= -1.0e30)
        scores = scores + bias.to(tl.float32)
    return scores, allowed


@triton.jit
def clean_keys(k):
    invalid = ~(tl.abs(k) < float("inf"))
    return tl.where(invalid, 0.0, k), tl.max(invalid.to(tl.int32), 1) != 0


@triton.jit
def online_step(scores, allowed, v, bad_key, peak, total, acc):
    scores = tl.where(allowed, scores, -float("inf"))
    new = tl.maximum(peak, tl.max(scores, 1))
    safe = tl.where(new == -float("inf"), 0.0, new)
    alpha = tl.exp(peak - safe)
    prob = tl.exp(scores - safe[:, None])
    # Invalid cache slots must not contaminate unrelated queries.
    bad = bad_key[:, None] | ~(tl.abs(v) < float("inf"))
    clean = tl.where(bad, 0.0, v)
    poison = tl.dot(allowed.to(tl.float32), bad.to(tl.float32), input_precision="ieee")
    update = tl.dot(prob, clean, input_precision="ieee")
    acc = acc * alpha[:, None] + tl.where(poison > 0, float("nan"), update)
    total = total * alpha + tl.sum(prob, 1)
    return new, total, acc
