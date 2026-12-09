"""Inference with a base Cohere Transcribe checkpoint and an optional adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from .config import DEFAULT_MODEL_REVISION
from .model import resolve_dtype


def transcribe_audio(
    audio: Sequence[str],
    base_model: str = "CohereLabs/cohere-transcribe-2.0",
    adapter_path: str | None = None,
    language: str | None = "en",
    transcript_mode: str = "verbatim",
    dtype: str = "auto",
    device: str = "auto",
    revision: str | None = DEFAULT_MODEL_REVISION,
    max_new_tokens: int = 448,
    num_beams: int = 1,
) -> list[str]:
    """Transcribe local files or URLs using Cohere's required decoder prompt."""

    if not audio:
        raise ValueError("At least one audio path or URL is required.")
    if language == "auto":
        language = None
    model_kwargs: dict[str, Any] = {
        "dtype": resolve_dtype(dtype),
        "low_cpu_mem_usage": True,
    }
    if device == "auto":
        model_kwargs["device_map"] = "auto"

    processor = AutoProcessor.from_pretrained(base_model, revision=revision)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        base_model,
        revision=revision,
        **model_kwargs,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    if device != "auto":
        model = model.to(device)
    model.eval()

    inputs = processor.apply_transcription_request(
        list(audio),
        language=language,
        transcript_mode=transcript_mode,
    ).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
        )
    return processor.decode(
        outputs,
        skip_special_tokens=True,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
