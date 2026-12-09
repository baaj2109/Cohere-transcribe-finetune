"""Model, LoRA, and QLoRA construction."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, BitsAndBytesConfig

from .config import ExperimentConfig, LoraSettings, ModelSettings, QuantizationSettings


def resolve_dtype(value: str) -> str | torch.dtype:
    """Translate YAML dtype names to Transformers/PyTorch values."""

    if value == "auto":
        return "auto"
    try:
        return {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "uint8": torch.uint8,
        }[value]
    except KeyError as error:
        raise ValueError(f"Unsupported dtype: {value}") from error


def build_lora_config(settings: LoraSettings) -> LoraConfig:
    """Build a PEFT config without imposing a causal-LM task wrapper.

    Cohere ASR v2 already implements the encoder-decoder loss. The generic
    PeftModel forwards audio features and labels directly to that implementation.
    Source: https://huggingface.co/docs/peft/main/en/developer_guides/lora#usage
    """

    target_modules = settings.target_modules
    if isinstance(target_modules, list):
        target_modules = target_modules.copy()
    return LoraConfig(
        r=settings.r,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        target_modules=target_modules,
        bias=settings.bias,
        use_rslora=settings.use_rslora,
        use_dora=settings.use_dora,
        init_lora_weights=settings.init_lora_weights,
        modules_to_save=settings.modules_to_save,
        rank_pattern=settings.rank_pattern.copy(),
        alpha_pattern=settings.alpha_pattern.copy(),
    )


def build_quantization_config(settings: QuantizationSettings) -> BitsAndBytesConfig:
    """Build the official 4-bit QLoRA quantization configuration.

    Source: https://huggingface.co/docs/peft/main/en/developer_guides/quantization
    """

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=settings.quant_type,
        bnb_4bit_use_double_quant=settings.use_double_quant,
        bnb_4bit_compute_dtype=resolve_dtype(settings.compute_dtype),
        bnb_4bit_quant_storage=resolve_dtype(settings.quant_storage),
    )


def _hub_kwargs(settings: ModelSettings) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if settings.cache_dir:
        kwargs["cache_dir"] = settings.cache_dir
    return kwargs


def load_processor(settings: ModelSettings) -> Any:
    return AutoProcessor.from_pretrained(
        settings.name,
        revision=settings.revision,
        **_hub_kwargs(settings),
    )


def get_qlora_device_map() -> dict[str, int] | None:
    """Pin each quantized training process to its own CUDA device for DDP."""

    if not torch.cuda.is_available():
        return None
    return {"": int(os.environ.get("LOCAL_RANK", "0"))}


def load_base_model(
    settings: ModelSettings,
    quantization_config: BitsAndBytesConfig | None = None,
    device_map: dict[str, int] | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        "dtype": resolve_dtype(settings.dtype),
        "low_cpu_mem_usage": True,
        **_hub_kwargs(settings),
    }
    if settings.attn_implementation:
        kwargs["attn_implementation"] = settings.attn_implementation
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    if device_map is not None:
        # Inference can use "auto"; single-device-per-process training must not.
        kwargs["device_map"] = device_map
    return AutoModelForSpeechSeq2Seq.from_pretrained(
        settings.name,
        revision=settings.revision,
        **kwargs,
    )


def attach_lora(model: Any, settings: LoraSettings) -> Any:
    """Attach trainable adapters and freeze the remaining base parameters."""

    return get_peft_model(model, build_lora_config(settings))


def create_training_model(config: ExperimentConfig) -> Any:
    """Load Cohere ASR v2 and prepare it for LoRA or QLoRA training."""

    quantization_config = None
    if config.method == "qlora":
        if importlib.util.find_spec("bitsandbytes") is None:
            raise RuntimeError(
                "QLoRA requires bitsandbytes. Install it with `make setup-qlora` or "
                "`uv pip install -e '.[qlora]'`."
            )
        quantization_config = build_quantization_config(config.quantization)

    model = load_base_model(
        config.model,
        quantization_config=quantization_config,
        device_map=get_qlora_device_map() if config.method == "qlora" else None,
    )
    if config.method == "qlora":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.training.activation_checkpointing,
            activation_checkpointing_kwargs=config.training.activation_checkpointing_kwargs,
        )

    # KV caching is useful for generation but wastes memory during teacher-forced training.
    model.config.use_cache = False
    if hasattr(model.config, "decoder_config"):
        model.config.decoder_config.use_cache = False
    return attach_lora(model, config.lora)


def merge_adapter(
    model_settings: ModelSettings,
    adapter_path: str | Path,
    output_dir: str | Path,
    safe_merge: bool = False,
) -> None:
    """Merge an adapter into an unquantized base model and save a standalone checkpoint."""

    output_path = Path(output_dir).expanduser().resolve()
    local_adapter = Path(adapter_path).expanduser()
    if local_adapter.exists() and local_adapter.resolve() == output_path:
        raise ValueError("merge output_dir must be different from the adapter directory.")

    base_model = load_base_model(model_settings)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=False)
    merged_model = peft_model.merge_and_unload(safe_merge=safe_merge)
    output_path.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(output_path, safe_serialization=True)
    load_processor(model_settings).save_pretrained(output_path)
