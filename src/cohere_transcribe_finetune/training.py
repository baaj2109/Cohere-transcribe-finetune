"""Training orchestration built on Hugging Face Trainer."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import yaml
from torch.nn.modules.batchnorm import _BatchNorm
from transformers import Trainer, TrainingArguments, set_seed

from .config import ExperimentConfig, TrainingSettings, WandbSettings
from .data import CohereAsrDataCollator, load_datasets
from .model import create_training_model, load_processor


class CohereAsrTrainer(Trainer):
    """Trainer that keeps pretrained BatchNorm statistics adapter-consistent.

    Cohere ASR v2's Conformer uses BatchNorm1d. PEFT adapter checkpoints do not
    include running statistics changed during training, so the default behavior
    keeps those statistics fixed before every loss forward pass.
    Source: https://huggingface.co/docs/peft/main/en/developer_guides/troubleshooting#models-using-batch-norm
    """

    def __init__(self, *args, freeze_batch_norm: bool = True, **kwargs) -> None:
        self.freeze_batch_norm = freeze_batch_norm
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.freeze_batch_norm:
            # Trainer.training_step calls model.train() before compute_loss on every
            # micro-batch, so freezing only once at initialization is insufficient.
            for module in model.modules():
                if isinstance(module, _BatchNorm):
                    module.eval()
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


def configure_wandb(settings: WandbSettings) -> None:
    """Configure W&B through its official environment variables only when opted in.

    Authentication intentionally stays outside YAML: use `wandb login` or
    WANDB_API_KEY. Trainer's WandbCallback logs only from world process zero.
    Source: https://huggingface.co/docs/transformers/main/en/main_classes/callback#transformers.integrations.WandbCallback
    """

    if not settings.enabled:
        return
    if find_spec("wandb") is None:
        raise RuntimeError(
            "W&B is enabled but the wandb package is not installed. "
            "Run `make setup-wandb`, or `make setup-all` for QLoRA + W&B."
        )

    os.environ["WANDB_PROJECT"] = settings.project
    os.environ["WANDB_MODE"] = settings.mode
    os.environ["WANDB_WATCH"] = settings.watch
    os.environ["WANDB_LOG_MODEL"] = settings.log_model
    optional_values = {
        "WANDB_ENTITY": settings.entity,
        "WANDB_RUN_GROUP": settings.group,
        "WANDB_TAGS": ",".join(settings.tags) if settings.tags else None,
        "WANDB_NOTES": settings.notes,
    }
    for name, value in optional_values.items():
        if value is not None:
            os.environ[name] = value


def build_training_arguments(
    settings: TrainingSettings,
    wandb_settings: WandbSettings | None = None,
) -> TrainingArguments:
    """Map typed YAML to TrainingArguments, adding W&B only after explicit opt-in."""

    values = asdict(settings)
    if wandb_settings is not None and wandb_settings.enabled:
        report_to = values["report_to"]
        if report_to == "none":
            values["report_to"] = "wandb"
        elif isinstance(report_to, list):
            values["report_to"] = list(dict.fromkeys([*report_to, "wandb"]))
        elif report_to != "all" and "wandb" not in report_to:
            values["report_to"] = [report_to, "wandb"]
        if wandb_settings.name is not None:
            values["run_name"] = wandb_settings.name
    return TrainingArguments(**values)


def parse_resume(value: str | None) -> str | bool | None:
    if value is None or not value.strip():
        return None
    if value == "auto":
        return True
    return value


def run_training(
    config: ExperimentConfig,
    resume_from_checkpoint: str | bool | None = None,
) -> dict[str, Any]:
    """Train and save a standard PEFT adapter, processor, and run metadata."""

    set_seed(config.training.seed)
    output_dir = Path(config.training.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_wandb(config.wandb)

    processor = load_processor(config.model)
    train_dataset, eval_dataset = load_datasets(config.data)
    collator = CohereAsrDataCollator(processor, config.data)
    model = create_training_model(config)
    model.print_trainable_parameters()
    model.print_healthcheck()

    trainer = CohereAsrTrainer(
        model=model,
        args=build_training_arguments(config.training, config.wandb),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=processor,
        freeze_batch_norm=config.lora.freeze_batch_norm,
    )
    if trainer.is_world_process_zero():
        with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config.to_dict(), handle, sort_keys=False, allow_unicode=True)
        summary = {
            "method": config.method,
            "base_model": config.model.name,
            "train_examples": len(train_dataset),
            "eval_examples": len(eval_dataset) if eval_dataset is not None else 0,
            "wandb_enabled": config.wandb.enabled,
        }
        (output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    # Trainer.save_model also saves processing_class on the designated saving rank.
    # Avoid a second processor save here, which would race across DDP ranks.
    trainer.save_model(str(output_dir))
    trainer.save_state()

    metrics = dict(train_result.metrics)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    if eval_dataset is not None:
        eval_metrics = trainer.evaluate(eval_dataset=eval_dataset)
        metrics.update(eval_metrics)
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)
    return metrics
