"""Flide entry point for single-card eager inference."""

from .device import check_device, set_device

__all__ = ["check_device", "load_backbone", "set_device", "validate_runtime"]


def validate_runtime(*, batch_invariant, adapters, prefill_chunk, session_cache_gb, share):
    if session_cache_gb == 'auto':
        raise ValueError('Ascend session cache needs an explicit size in GiB')
    if batch_invariant or adapters is not None or prefill_chunk or share is not None:
        raise ValueError("Ascend uses eager single-card inference without batch-invariant products, "
                         "adapter serving or chunked prefill")


def load_backbone(model_dir, *, config, family, device, dtype, tp_size, options):
    if options.get("quantize") not in (None,"fp8") or tp_size != 1 or options.get("merge_lora"):
        raise ValueError("Ascend requires one card and supports only unquantized or device-probed FP8 projections")
    from .kernels.products import install_products
    if family.name in ("qwen_audio_jev", "ascend_audio") and config.model_type == "qwen_audio_jev":
        from .backbones.audio_jev_tiny import QwenAudioJevTiny

        backend = QwenAudioJevTiny.load(model_dir, device=device, dtype=dtype)
        install_products(backend.decoder, options.get("quantize"))
        return backend
    if family.name in ("onejev", "open_jev", "next_token", "template") and config.model_type in ("qwen3_5", "qwen3_5_text"):
        from .backbones.onejev import Qwen35

        backend = Qwen35.load(model_dir, device=device, dtype=dtype)
        install_products(backend.lm, options.get("quantize"))
        return backend
    if family.name in ("next_token", "template"):
        from .backbones.dense import DenseText

        if config.model_type in DenseText.architectures:
            backend = DenseText.load(model_dir, device=device, dtype=dtype)
            install_products(backend.model.model, options.get("quantize"))
            return backend
    raise ValueError(f"Unsupported Ascend format and backbone: {family.name} / {config.model_type}")
