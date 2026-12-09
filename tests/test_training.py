from types import SimpleNamespace

import cohere_transcribe_finetune.training as training_module
from cohere_transcribe_finetune.config import ExperimentConfig, TrainingSettings
from cohere_transcribe_finetune.training import build_training_arguments, parse_resume, run_training


def test_training_settings_map_to_modern_transformers_arguments() -> None:
    settings = TrainingSettings(
        output_dir="outputs/custom",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=0.0003,
        warmup_steps=0.05,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        report_to=["tensorboard"],
        eval_strategy="steps",
        eval_steps=25,
        save_steps=50,
        seed=123,
        ddp_find_unused_parameters=True,
    )

    args = build_training_arguments(settings)

    assert args.output_dir == "outputs/custom"
    assert args.per_device_train_batch_size == 2
    assert args.gradient_accumulation_steps == 4
    assert args.learning_rate == 0.0003
    assert args.warmup_steps == 0.05
    assert args.activation_checkpointing is True
    assert args.activation_checkpointing_kwargs == {"use_reentrant": False}
    assert args.report_to == ["tensorboard"]
    assert args.eval_strategy == "steps"
    assert args.eval_steps == 25
    assert args.save_steps == 50
    assert args.seed == 123
    assert args.ddp_find_unused_parameters is True
    assert args.remove_unused_columns is False


def test_non_main_rank_does_not_write_processor_files(monkeypatch, tmp_path) -> None:
    class Processor:
        def __init__(self) -> None:
            self.save_calls = []

        def save_pretrained(self, output_dir) -> None:
            self.save_calls.append(output_dir)

    class Model:
        def print_trainable_parameters(self) -> None:
            pass

        def print_healthcheck(self) -> None:
            pass

    class NonMainTrainer:
        def __init__(self) -> None:
            self.save_model_calls = []

        def is_world_process_zero(self) -> bool:
            return False

        def train(self, resume_from_checkpoint=None):
            return SimpleNamespace(metrics={"train_loss": 1.0})

        def save_model(self, output_dir) -> None:
            self.save_model_calls.append(output_dir)

        def save_state(self) -> None:
            pass

        def log_metrics(self, split, metrics) -> None:
            pass

        def save_metrics(self, split, metrics) -> None:
            pass

    processor = Processor()
    trainer = NonMainTrainer()
    monkeypatch.setattr(training_module, "load_processor", lambda settings: processor)
    monkeypatch.setattr(training_module, "load_datasets", lambda settings: (["example"], None))
    monkeypatch.setattr(training_module, "create_training_model", lambda config: Model())
    monkeypatch.setattr(training_module, "CohereAsrTrainer", lambda **kwargs: trainer)
    config = ExperimentConfig()
    config.training.output_dir = str(tmp_path)

    run_training(config)

    assert trainer.save_model_calls == [str(tmp_path)]
    assert processor.save_calls == []


def test_parse_resume_supports_latest_checkpoint_explicit_path_and_fresh_run() -> None:
    assert parse_resume(None) is None
    assert parse_resume("auto") is True
    assert parse_resume("outputs/lora/checkpoint-100") == "outputs/lora/checkpoint-100"
