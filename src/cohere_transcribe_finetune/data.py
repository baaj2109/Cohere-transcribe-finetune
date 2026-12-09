"""JSONL speech datasets and Cohere ASR v2 training collation."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

from .config import SUPPORTED_LANGUAGES, TRANSCRIPT_MODES, DataSettings


@dataclass(frozen=True, slots=True)
class SpeechExample:
    audio_path: Path
    text: str
    language: str | None
    transcript_mode: str
    manifest_path: Path
    line_number: int


class JsonlSpeechDataset(Sequence[SpeechExample]):
    """A manifest of local audio paths and reference transcripts."""

    def __init__(self, path: str | Path, settings: DataSettings, max_samples: int | None = None) -> None:
        self.path = Path(path).expanduser().resolve()
        self.settings = settings
        if not self.path.is_file():
            raise ValueError(f"Manifest does not exist: {self.path}")
        self.examples = self._read_examples()
        if max_samples is not None:
            self.examples = self.examples[:max_samples]
        if not self.examples:
            raise ValueError(f"Manifest must contain at least one example: {self.path}")

    def _read_examples(self) -> list[SpeechExample]:
        examples = []
        with self.path.open(encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{self.path}:{line_number}: invalid JSON: {error.msg}") from error
                examples.append(self._parse_record(record, line_number))
        return examples

    def _parse_record(self, record: Any, line_number: int) -> SpeechExample:
        location = f"{self.path}:{line_number}"
        if not isinstance(record, dict):
            raise ValueError(f"{location}: each JSONL row must be an object.")
        audio = record.get(self.settings.audio_key)
        text = record.get(self.settings.text_key)
        if not isinstance(audio, str) or not audio.strip():
            raise ValueError(f"{location}: {self.settings.audio_key!r} must be a non-empty string.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{location}: {self.settings.text_key!r} must be a non-empty string.")

        language = record.get(self.settings.language_key, self.settings.default_language)
        if language is not None and not isinstance(language, str):
            raise ValueError(f"{location}: language must be a supported language code string or null.")
        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"{location}: unsupported language {language!r}; use a supported code or null.")
        transcript_mode = record.get(self.settings.transcript_mode_key, self.settings.default_transcript_mode)
        if not isinstance(transcript_mode, str) or transcript_mode not in TRANSCRIPT_MODES:
            raise ValueError(f"{location}: transcript_mode must be verbatim or clean.")

        audio_path = Path(audio).expanduser()
        if not audio_path.is_absolute():
            audio_path = self.path.parent / audio_path
        audio_path = audio_path.resolve()
        if not audio_path.is_file():
            raise ValueError(f"{location}: audio file does not exist: {audio_path}")
        return SpeechExample(
            audio_path=audio_path,
            text=text.strip(),
            language=language,
            transcript_mode=transcript_mode,
            manifest_path=self.path,
            line_number=line_number,
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> SpeechExample:
        return self.examples[index]

    def __iter__(self) -> Iterator[SpeechExample]:
        return iter(self.examples)


def validate_audio_duration(example: SpeechExample, settings: DataSettings) -> float:
    """Reject empty and chunked training clips before feature extraction."""

    try:
        duration = sf.info(str(example.audio_path)).duration
    except (RuntimeError, OSError) as error:
        raise ValueError(f"Cannot read audio metadata for {example.audio_path}: {error}") from error
    location = f"{example.manifest_path}:{example.line_number}"
    if duration < settings.min_audio_seconds:
        raise ValueError(
            f"{location}: {example.audio_path} is {duration:.3f}s, shorter than the configured "
            f"minimum {settings.min_audio_seconds:.3f}s."
        )
    if duration > settings.max_audio_seconds:
        raise ValueError(
            f"{location}: {example.audio_path} is {duration:.3f}s, longer than the configured "
            f"maximum {settings.max_audio_seconds:.3f}s. Split the audio and align each transcript "
            "to its clip."
        )
    return duration


class CohereAsrDataCollator:
    """Build official Cohere ASR v2 training conversations and transcript labels.

    The processor masks prompt/padding tokens and labels only the transcript plus
    its end-of-text token when ``output_labels=True``.
    Source: https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/cohere_asr_v2#training
    """

    def __init__(self, processor: Any, settings: DataSettings) -> None:
        self.processor = processor
        self.settings = settings

    def __call__(self, examples: Sequence[SpeechExample]) -> dict[str, Any]:
        if not examples:
            raise ValueError("Cannot collate an empty batch.")
        for example in examples:
            validate_audio_duration(example, self.settings)
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "path": str(example.audio_path)},
                        {
                            "type": "text",
                            "language": example.language,
                            "transcript_mode": example.transcript_mode,
                        },
                    ],
                },
                {"role": "assistant", "content": example.text},
            ]
            for example in examples
        ]
        batch = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            processor_kwargs={"output_labels": True},
        )
        # Chunk indices are inference metadata, not model.forward training inputs.
        batch.pop("audio_chunk_index", None)
        if "labels" not in batch:
            raise RuntimeError("Cohere processor did not return labels; check output_labels=True support.")
        return dict(batch)


def load_datasets(settings: DataSettings) -> tuple[JsonlSpeechDataset, JsonlSpeechDataset | None]:
    train_dataset = JsonlSpeechDataset(
        settings.train_file,
        settings,
        max_samples=settings.max_train_samples,
    )
    eval_dataset = None
    if settings.eval_file:
        eval_dataset = JsonlSpeechDataset(
            settings.eval_file,
            settings,
            max_samples=settings.max_eval_samples,
        )
    return train_dataset, eval_dataset


def validate_dataset(dataset: JsonlSpeechDataset) -> dict[str, float | int]:
    """Validate every audio header and return a small manifest summary."""

    durations = [validate_audio_duration(example, dataset.settings) for example in dataset]
    return {
        "examples": len(durations),
        "seconds": round(sum(durations), 3),
        "min_seconds": round(min(durations), 3),
        "max_seconds": round(max(durations), 3),
    }
