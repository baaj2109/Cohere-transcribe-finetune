from pathlib import Path

import pytest
import yaml

from cohere_transcribe_finetune.config import (
    DEFAULT_TARGET_MODULES,
    ConfigError,
    load_config,
)


def write_config(path: Path, values: dict) -> Path:
    path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    return path


def test_loads_qlora_config_and_preserves_peft_parameters(tmp_path: Path) -> None:
    path = write_config(
        tmp_path / "qlora.yaml",
        {
            "method": "qlora",
            "model": {"name": "CohereLabs/cohere-transcribe-2.0", "dtype": "bfloat16"},
            "data": {"train_file": "data/train.jsonl", "default_language": "zh"},
            "lora": {
                "r": 64,
                "lora_alpha": 128,
                "lora_dropout": 0.1,
                "target_modules": "all-linear",
                "use_rslora": True,
                "rank_pattern": {"q_proj": 32},
            },
            "quantization": {
                "quant_type": "nf4",
                "use_double_quant": True,
                "compute_dtype": "bfloat16",
            },
            "training": {"output_dir": "outputs/test", "learning_rate": 0.0002},
        },
    )

    config = load_config(path)

    assert config.method == "qlora"
    assert config.data.default_language == "zh"
    assert config.lora.r == 64
    assert config.lora.lora_alpha == 128
    assert config.lora.target_modules == "all-linear"
    assert config.lora.use_rslora is True
    assert config.lora.rank_pattern == {"q_proj": 32}
    assert config.quantization.quant_type == "nf4"
    assert config.quantization.use_double_quant is True
    assert config.training.learning_rate == pytest.approx(0.0002)


def test_defaults_match_cohere_asr_v2_linear_layer_names(tmp_path: Path) -> None:
    path = write_config(tmp_path / "lora.yaml", {"data": {"train_file": "data/train.jsonl"}})

    config = load_config(path)

    assert config.method == "lora"
    assert config.lora.target_modules == DEFAULT_TARGET_MODULES
    assert set(config.lora.target_modules) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    assert config.data.max_audio_seconds == 30.0
    assert config.lora.freeze_batch_norm is True
    assert config.model.revision == "48365bd792a8542f8a833ee468c261106a9dc80d"


def test_config_round_trip_contains_all_sections(tmp_path: Path) -> None:
    path = write_config(tmp_path / "lora.yaml", {"data": {"train_file": "data/train.jsonl"}})

    values = load_config(path).to_dict()

    assert set(values) == {"method", "model", "data", "lora", "quantization", "wandb", "training"}
    assert values["model"]["name"] == "CohereLabs/cohere-transcribe-2.0"
    assert values["wandb"]["enabled"] is False


def test_unknown_option_fails_with_section_name(tmp_path: Path) -> None:
    path = write_config(
        tmp_path / "bad.yaml",
        {"data": {"train_file": "data/train.jsonl"}, "lora": {"rank": 16}},
    )

    with pytest.raises(ConfigError, match=r"lora.*rank"):
        load_config(path)


def test_rejects_audio_that_would_enter_processor_chunking_path(tmp_path: Path) -> None:
    path = write_config(
        tmp_path / "bad.yaml",
        {"data": {"train_file": "data/train.jsonl", "max_audio_seconds": 35}},
    )

    with pytest.raises(ConfigError, match="30 seconds"):
        load_config(path)


def test_rejects_incompatible_mixed_precision_flags(tmp_path: Path) -> None:
    path = write_config(
        tmp_path / "bad.yaml",
        {
            "data": {"train_file": "data/train.jsonl"},
            "training": {"bf16": True, "fp16": True},
        },
    )

    with pytest.raises(ConfigError, match="bf16.*fp16|fp16.*bf16"):
        load_config(path)


def test_evaluation_during_training_requires_validation_file(tmp_path: Path) -> None:
    path = write_config(
        tmp_path / "bad.yaml",
        {
            "data": {"train_file": "data/train.jsonl", "eval_file": None},
            "training": {"eval_strategy": "epoch"},
        },
    )

    with pytest.raises(ConfigError, match="eval_file"):
        load_config(path)


def test_wandb_options_are_loaded_but_disabled_by_default(tmp_path: Path) -> None:
    disabled_path = write_config(tmp_path / "disabled.yaml", {"data": {"train_file": "data/train.jsonl"}})
    enabled_path = write_config(
        tmp_path / "enabled.yaml",
        {
            "data": {"train_file": "data/train.jsonl"},
            "wandb": {
                "enabled": True,
                "project": "asr-experiments",
                "entity": "my-team",
                "name": "zh-lora-r16",
                "group": "cohere-lora",
                "tags": ["zh", "lora"],
                "mode": "offline",
                "watch": "gradients",
                "log_model": "checkpoint",
            },
        },
    )

    assert load_config(disabled_path).wandb.enabled is False
    wandb = load_config(enabled_path).wandb
    assert wandb.enabled is True
    assert wandb.project == "asr-experiments"
    assert wandb.entity == "my-team"
    assert wandb.name == "zh-lora-r16"
    assert wandb.group == "cohere-lora"
    assert wandb.tags == ["zh", "lora"]
    assert wandb.mode == "offline"
    assert wandb.watch == "gradients"
    assert wandb.log_model == "checkpoint"


def test_wandb_report_target_requires_explicit_opt_in(tmp_path: Path) -> None:
    path = write_config(
        tmp_path / "bad.yaml",
        {
            "data": {"train_file": "data/train.jsonl"},
            "training": {"report_to": "wandb"},
            "wandb": {"enabled": False},
        },
    )

    with pytest.raises(ConfigError, match=r"wandb.enabled.*true"):
        load_config(path)


def test_rejects_unsupported_language(tmp_path: Path) -> None:
    path = write_config(
        tmp_path / "bad.yaml",
        {"data": {"train_file": "data/train.jsonl", "default_language": "zh-TW"}},
    )

    with pytest.raises(ConfigError, match="language"):
        load_config(path)
