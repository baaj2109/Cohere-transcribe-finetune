import os

import pytest

from cohere_transcribe_finetune.config import TrainingSettings, WandbSettings
from cohere_transcribe_finetune.training import build_training_arguments, configure_wandb


def test_wandb_is_disabled_by_default_without_changing_trainer_or_environment(monkeypatch) -> None:
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    settings = WandbSettings()

    configure_wandb(settings)
    args = build_training_arguments(TrainingSettings(report_to="none"), settings)

    assert settings.enabled is False
    assert args.report_to == []
    assert "WANDB_PROJECT" not in os.environ
    assert "WANDB_MODE" not in os.environ


def test_enabled_wandb_adds_trainer_target_and_prefers_wandb_run_name() -> None:
    args = build_training_arguments(
        TrainingSettings(report_to=["tensorboard"], run_name="trainer-name"),
        WandbSettings(enabled=True, name="wandb-run-name"),
    )

    assert args.report_to == ["tensorboard", "wandb"]
    assert args.run_name == "wandb-run-name"


def test_enabled_wandb_does_not_duplicate_existing_target() -> None:
    args = build_training_arguments(
        TrainingSettings(report_to="wandb"),
        WandbSettings(enabled=True),
    )

    assert args.report_to == ["wandb"]


def test_configure_wandb_sets_official_environment_variables(monkeypatch) -> None:
    monkeypatch.setattr("cohere_transcribe_finetune.training.find_spec", lambda name: object())
    settings = WandbSettings(
        enabled=True,
        project="asr-project",
        entity="asr-team",
        group="multilingual",
        tags=["lora", "zh"],
        notes="English and Mandarin run",
        mode="offline",
        watch="gradients",
        log_model="checkpoint",
    )

    configure_wandb(settings)

    assert os.environ["WANDB_PROJECT"] == "asr-project"
    assert os.environ["WANDB_ENTITY"] == "asr-team"
    assert os.environ["WANDB_RUN_GROUP"] == "multilingual"
    assert os.environ["WANDB_TAGS"] == "lora,zh"
    assert os.environ["WANDB_NOTES"] == "English and Mandarin run"
    assert os.environ["WANDB_MODE"] == "offline"
    assert os.environ["WANDB_WATCH"] == "gradients"
    assert os.environ["WANDB_LOG_MODEL"] == "checkpoint"


def test_enabled_wandb_requires_optional_dependency(monkeypatch) -> None:
    monkeypatch.setattr("cohere_transcribe_finetune.training.find_spec", lambda name: None)

    with pytest.raises(RuntimeError, match=r"make setup-wandb.*make setup-all"):
        configure_wandb(WandbSettings(enabled=True))
