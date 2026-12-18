"""Optional decoder products. Never import a CUDA kernel or change Flide global settings."""

import os

import torch
from torch import nn


def invariant_mm(x, weight, out=None, *, rows=32, use_triton=None):
    """Fixed-shape GEMMs. Zero pad the last row tile so M never selects a different GEMM."""
    if (
        x.ndim != 2
        or weight.ndim != 2
        or weight.size(1) != x.size(1)
        or rows < 1
        or x.device != weight.device
        or x.dtype != weight.dtype
    ):
        raise ValueError("invalid matrix layout")
    shape = (len(x), len(weight))
    if out is None:
        out = x.new_empty(shape)
    elif out.shape != shape or out.device != x.device or out.dtype != x.dtype:
        raise ValueError("invalid output buffer")
    if out.numel() and any(
        out.untyped_storage().data_ptr() == a.untyped_storage().data_ptr() for a in (x, weight)
    ):
        raise ValueError("output aliases a matrix operand")
    if use_triton is None:
        use_triton = os.getenv("FLIDE_ASCEND_INVARIANT_TRITON") == "1"
    if use_triton:
        from .extra_ops import fixed_mm

        return fixed_mm(x, weight, out)
    for start in range(0, len(x), rows):
        block = x[start : start + rows].contiguous()
        n = len(block)
        if n != rows:
            block = nn.functional.pad(block, (0, 0, 0, rows - n))
        out[start : start + n] = torch.mm(block, weight.T)[:n]
    return out


def quantize_rows(x, *, use_triton=None):
    if x.ndim != 2 or x.size(1) == 0 or not x.is_floating_point():
        raise ValueError("expected a matrix of floating point rows")
    if use_triton is None:
        use_triton = os.getenv("FLIDE_ASCEND_FP8_TRITON") == "1"
    if use_triton:
        from .extra_ops import fp8_rows

        return fp8_rows(x)
    x = x.float()
    scale = x.abs().amax(1, keepdim=True).clamp_min(1e-12) * (1.0 / 448.0)
    return (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


quantize_tokens = quantize_rows


def simulate_e4m3(x):
    """Round per-token values to E4M3FN, representing the result in FP32."""
    x = x.float()
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) * (1.0 / 448.0)
    values = (x / scale).clamp(-448, 448)
    # Three fraction bits. Below 2^-6, adjacent subnormals are spaced 2^-9 apart.
    exponent = values.abs().clamp_min(2.0**-6).log2().floor()
    unit = torch.exp2(exponent - 3)
    return (values / unit).round() * unit, scale


class EmulatedFp8(nn.Module):
    """Numerical validation on devices with no FP8 GEMM. No memory or speed claim."""

    def __init__(self, weight):
        super().__init__()
        q, scale = simulate_e4m3(weight.detach())
        self.register_buffer("values", q.to(weight.dtype))
        self.register_buffer("scale", scale.T.contiguous())

    def forward(self, x):
        q, scale = simulate_e4m3(x)
        product = nn.functional.linear(q, self.values.float())
        return (product * scale * self.scale).to(x.dtype)


def _scaled(q, w, sx, sw, dtype):
    return torch._scaled_mm(q, w.T, scale_a=sx, scale_b=sw, out_dtype=dtype)


def native_fp8(device, dtype):
    """Probe an actual per-row scaled product, including a zero row. Do not infer from a card name."""
    if torch.device(device).type != "npu" or dtype not in (torch.bfloat16, torch.float16):
        return False
    try:
        x = torch.arange(1, 33, device=device, dtype=torch.float32)[:, None].expand(32, 32).contiguous()
        x[0] = 0
        q, s = quantize_rows(x)
        actual = _scaled(q, q, s, s.T.contiguous(), dtype)
        return actual.dtype == dtype and torch.allclose(actual.float(), x @ x.T, atol=0.01, rtol=0.01)
    except (RuntimeError, NotImplementedError, TypeError, AttributeError):
        return False


class Fp8Weight(nn.Module):
    """Row-scaled E4M3 weights. CPU reference is only enabled by explicit request."""

    def __init__(self, q, scale, tail, out_dtype, *, reference=False, use_triton=None):
        super().__init__()
        if reference and q.device.type != "cpu":
            raise ValueError("FP8 reference is CPU-only")
        if q.dtype != torch.float8_e4m3fn or q.ndim != 2 or scale.numel() != len(q):
            raise ValueError("invalid FP8 matrix")
        self.register_buffer("q", q)
        self.register_buffer("scale", scale.view(1, -1).contiguous())
        self.register_buffer("tail", tail)
        self.out_dtype = out_dtype
        self.reference = reference
        self.use_triton = os.getenv("FLIDE_ASCEND_FP8_TRITON") == "1" if use_triton is None else use_triton
        self.shape = (len(q) + (0 if tail is None else len(tail)), q.size(1))

    @classmethod
    def from_weight(cls, w, tail_rows=0, *, reference=False):
        if not 0 <= tail_rows < len(w):
            raise ValueError("invalid unquantized tail length")
        n = len(w) - tail_rows
        use_triton = os.getenv("FLIDE_ASCEND_FP8_TRITON") == "1"
        q, s = quantize_rows(w[:n], use_triton=use_triton)
        return cls(
            q, s, w[n:].clone() if tail_rows else None, w.dtype, reference=reference, use_triton=use_triton
        )

    def split(self, n):
        if self.tail is not None or not 0 < n < len(self.q):
            raise ValueError("expected an interior split without a tail")
        return tuple(
            Fp8Weight(
                self.q[sl],
                self.scale[:, sl],
                None,
                self.out_dtype,
                reference=self.reference,
                use_triton=self.use_triton,
            )
            for sl in (slice(n), slice(n, None))
        )

    def scaled(self, q, s):
        if self.reference:
            return ((q.float() @ self.q.float().T) * s * self.scale).to(self.out_dtype)
        return _scaled(q, self.q, s, self.scale, self.out_dtype)

    def forward(self, x):
        if x.size(-1) != self.shape[1]:
            raise ValueError("input width differs from FP8 weight")
        if not x.numel():
            return x.new_empty((*x.shape[:-1], self.shape[0]), dtype=self.out_dtype)
        rows = x.reshape(-1, self.shape[1]).contiguous()
        q, s = quantize_tokens(rows, use_triton=self.use_triton)
        y = self.scaled(q, s)
        if self.tail is not None:
            y = torch.cat((y, (rows.to(self.tail.dtype) @ self.tail.T).to(self.out_dtype)), -1)
        return y.reshape(*x.shape[:-1], self.shape[0])


class Projection(nn.Module):
    def __init__(self, layer, mode):
        super().__init__()
        self.bias = layer.bias
        self.in_features, self.out_features = layer.in_features, layer.out_features
        if mode == "invariant":
            self.use_triton = os.getenv("FLIDE_ASCEND_INVARIANT_TRITON") == "1"
            self.weight = layer.weight
            self.fp8 = None
        elif mode == "fp8-emulated":
            self.fp8 = EmulatedFp8(layer.weight)
        else:
            self.fp8 = Fp8Weight.from_weight(layer.weight.detach(), reference=mode == "fp8-reference")

    @property
    def fuse_swiglu(self):
        return (isinstance(self.fp8, Fp8Weight) and self.fp8.use_triton
                and self.fp8.tail is None and self.in_features <= 4096)

    def forward(self, x, *, swiglu=False):
        if swiglu:
            if not self.fuse_swiglu or x.ndim != 2:
                raise ValueError("incompatible fused SwiGLU projection")
            from .extra_ops import swiglu_quantize

            if not len(x):
                return x.new_empty((0, self.out_features), dtype=self.fp8.out_dtype)
            y = self.fp8.scaled(*swiglu_quantize(x, self.in_features))
        elif self.fp8 is not None:
            y = self.fp8(x)
        else:
            y = invariant_mm(x.reshape(-1, self.in_features), self.weight, use_triton=self.use_triton)
            y = y.view(*x.shape[:-1], self.out_features)
        return y if self.bias is None else y + self.bias


def install_products(decoder, quantize=None):
    """Only replace decoder projections. Embeddings, small gates and standalone scoring heads stay intact."""
    mode = os.getenv("FLIDE_ASCEND_PRODUCTS", "default")
    if quantize is not None:
        if quantize != "fp8" or mode not in ("default", "fp8"):
            raise ValueError("incompatible Ascend quantization options")
        mode = quantize
    if mode == "default":
        return
    if mode not in ("invariant", "fp8", "fp8-reference", "fp8-emulated"):
        raise ValueError("unknown Ascend projection mode")
    sample = next(decoder.parameters())
    if mode == "fp8" and not native_fp8(sample.device, sample.dtype):
        raise ValueError("native per-row FP8 failed the device probe; use unquantized weights")
    if mode == "fp8-reference" and sample.device.type != "cpu":
        raise ValueError("FP8 reference is CPU-only")
    targets = []
    for module in decoder.layers.modules():
        for name, layer in module.named_children():
            if type(layer) is not nn.Linear:
                continue
            if mode != "invariant" and (
                name in ("in_proj_a", "in_proj_b") or layer.in_features % 16 or layer.out_features % 16
            ):
                continue
            targets.append((module, name, layer))
    if not targets:
        raise ValueError("no eligible decoder projections")
    for parent, name, layer in targets:
        setattr(parent, name, Projection(layer, mode).eval())
