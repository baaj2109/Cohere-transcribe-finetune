import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from cohere_transcribe_finetune.config import DataSettings
from cohere_transcribe_finetune.data import (
    CohereAsrDataCollator,
    JsonlSpeechDataset,
    validate_audio_duration,
)


def make_wav(path: Path, seconds: float = 0.2, sample_rate: int = 16_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.zeros((int(seconds * sample_rate), 2), dtype=np.float32)
    sf.write(path, samples, sample_rate)
    return path


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8"
    )
    return path


def test_dataset_resolves_audio_relative_to_jsonl_and_supports_chinese(tmp_path: Path) -> None:
    audio = make_wav(tmp_path / "audio" / "zh.wav")
    manifest = write_jsonl(
        tmp_path / "manifests" / "train.jsonl",
        [{"audio": "../audio/zh.wav", "text": "你好，世界。", "language": "zh"}],
    )

    dataset = JsonlSpeechDataset(manifest, DataSettings())
    example = dataset[0]

    assert len(dataset) == 1
    assert example.audio_path == audio
    assert example.text == "你好，世界。"
    assert example.language == "zh"
    assert example.transcript_mode == "verbatim"


def test_missing_language_uses_default_but_null_means_automatic_detection(tmp_path: Path) -> None:
    make_wav(tmp_path / "one.wav")
    make_wav(tmp_path / "two.wav")
    manifest = write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"audio": "one.wav", "text": "hello"},
            {"audio": "two.wav", "text": "auto", "language": None},
        ],
    )

    dataset = JsonlSpeechDataset(manifest, DataSettings(default_language="en"))

    assert dataset[0].language == "en"
    assert dataset[1].language is None


def test_invalid_record_reports_manifest_line(tmp_path: Path) -> None:
    manifest = tmp_path / "train.jsonl"
    manifest.write_text('{"audio": "missing.wav"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"train.jsonl:1.*text"):
        JsonlSpeechDataset(manifest, DataSettings())


@pytest.mark.parametrize("field,value", [("language", []), ("transcript_mode", [])])
def test_non_string_prompt_fields_report_manifest_line(tmp_path: Path, field: str, value) -> None:
    make_wav(tmp_path / "audio.wav")
    manifest = write_jsonl(
        tmp_path / "train.jsonl",
        [{"audio": "audio.wav", "text": "valid", field: value}],
    )

    with pytest.raises(ValueError, match=rf"train.jsonl:1.*{field}"):
        JsonlSpeechDataset(manifest, DataSettings())


def test_empty_manifest_is_rejected(tmp_path: Path) -> None:
    manifest = write_jsonl(tmp_path / "train.jsonl", [])

    with pytest.raises(ValueError, match="at least one"):
        JsonlSpeechDataset(manifest, DataSettings())


def test_max_samples_limits_dataset_without_changing_order(tmp_path: Path) -> None:
    for index in range(3):
        make_wav(tmp_path / f"{index}.wav")
    manifest = write_jsonl(
        tmp_path / "train.jsonl",
        [{"audio": f"{index}.wav", "text": str(index)} for index in range(3)],
    )

    dataset = JsonlSpeechDataset(manifest, DataSettings(), max_samples=2)

    assert [example.text for example in dataset] == ["0", "1"]


def test_duration_validation_has_actionable_error(tmp_path: Path) -> None:
    make_wav(tmp_path / "long.wav", seconds=0.3)
    manifest = write_jsonl(tmp_path / "train.jsonl", [{"audio": "long.wav", "text": "too long"}])
    example = JsonlSpeechDataset(manifest, DataSettings())[0]

    with pytest.raises(ValueError, match=r"long.wav.*0\.3.*0\.2"):
        validate_audio_duration(example, DataSettings(max_audio_seconds=0.2))


class FakeProcessor:
    def __init__(self) -> None:
        self.conversations = None
        self.kwargs = None

    def apply_chat_template(self, conversations, **kwargs):
        self.conversations = conversations
        self.kwargs = kwargs
        return {
            "input_features": "features",
            "attention_mask": "mask",
            "decoder_input_ids": "decoder",
            "labels": "labels",
            "audio_chunk_index": [(0, None)],
        }


def test_collator_builds_official_training_conversations_and_labels(tmp_path: Path) -> None:
    make_wav(tmp_path / "audio.wav")
    manifest = write_jsonl(
        tmp_path / "train.jsonl",
        [{"audio": "audio.wav", "text": "Hello world", "language": "en", "transcript_mode": "clean"}],
    )
    examples = list(JsonlSpeechDataset(manifest, DataSettings()))
    processor = FakeProcessor()
    collator = CohereAsrDataCollator(processor, DataSettings())

    batch = collator(examples)

    assert batch == {
        "input_features": "features",
        "attention_mask": "mask",
        "decoder_input_ids": "decoder",
        "labels": "labels",
    }
    assert processor.kwargs == {
        "tokenize": True,
        "return_dict": True,
        "processor_kwargs": {"output_labels": True},
    }
    conversation = processor.conversations[0]
    assert conversation[0]["role"] == "user"
    assert conversation[0]["content"][0] == {"type": "audio", "path": str(examples[0].audio_path)}
    assert conversation[0]["content"][1] == {
        "type": "text",
        "language": "en",
        "transcript_mode": "clean",
    }
    assert conversation[1] == {"role": "assistant", "content": "Hello world"}
