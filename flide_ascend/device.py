"""Register and select an Ascend device for the calling thread."""


def _torch_with_device():
    try:
        import torch
        import torch_npu  # noqa: F401
    except (ImportError, OSError) as exc:
        raise RuntimeError("Ascend needs compatible CANN, PyTorch and torch-npu") from exc
    return torch


def _index(torch, device):
    try:
        parsed = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise RuntimeError(f"invalid Ascend device {device!r}; use npu:0") from exc
    if parsed.type != "npu":
        raise RuntimeError(f"invalid Ascend device {device!r}; use npu:0")
    return parsed.index


def check_device(device):
    torch = _torch_with_device()
    index = _index(torch, device)
    if not torch.npu.is_available() or (index is not None and index >= torch.npu.device_count()):
        raise RuntimeError(f"{device} is unavailable; check the visible cards with npu-smi info")


def set_device(device):
    torch = _torch_with_device()
    index = _index(torch, device)
    torch.npu.set_device(0 if index is None else index)
    import os
    if os.getenv("FLIDE_ASCEND_DISABLE_HF32", "1") == "1":
        torch.npu.matmul.allow_hf32 = torch.npu.conv.allow_hf32 = False
