"""Typed YAML configuration with strict validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import yaml

SUPPORTED_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)
TRANSCRIPT_MODES = frozenset({"verbatim", "clean"})
DEFAULT_MODEL_REVISION = "48365bd792a8542f8a833ee468c261106a9dc80d"
DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class ConfigError(ValueError):
    """Raised when a YAML option is unknown or internally inconsistent."""


@dataclass(slots=True)
class ModelSettings:
    name: str = "CohereLabs/cohere-transcribe-2.0"
    revision: str | None = DEFAULT_MODEL_REVISION
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    attn_implementation: Literal["eager", "sdpa", "flash_attention_2"] | None = None
    cache_dir: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigError("model.name must not be empty.")
        if self.dtype not in {"auto", "float32", "float16", "bfloat16"}:
            raise ConfigError("model.dtype must be auto, float32, float16, or bfloat16.")
        if self.attn_implementation not in {None, "eager", "sdpa", "flash_attention_2"}:
            raise ConfigError("model.attn_implementation must be eager, sdpa, flash_attention_2, or null.")


@dataclass(slots=True)
class DataSettings:
    train_file: str = "data/train.jsonl"
    eval_file: str | None = None
    audio_key: str = "audio"
    text_key: str = "text"
    language_key: str = "language"
    transcript_mode_key: str = "transcript_mode"
    default_language: str | None = "en"
    default_transcript_mode: Literal["verbatim", "clean"] = "verbatim"
    min_audio_seconds: float = 0.1
    max_audio_seconds: float = 30.0
    max_train_samples: int | None = None
    max_eval_samples: int | None = None

    def __post_init__(self) -> None:
        if not self.train_file:
            raise ConfigError("data.train_file must not be empty.")
        if self.default_language is not None and self.default_language not in SUPPORTED_LANGUAGES:
            raise ConfigError(
                f"data.default_language has unsupported language {self.default_language!r}; "
                f"choose one of {sorted(SUPPORTED_LANGUAGES)} or null."
            )
        if self.default_transcript_mode not in TRANSCRIPT_MODES:
            raise ConfigError("data.default_transcript_mode must be verbatim or clean.")
        if self.min_audio_seconds <= 0:
            raise ConfigError("data.min_audio_seconds must be greater than zero.")
        if self.max_audio_seconds > 30.0:
            raise ConfigError(
                "data.max_audio_seconds must not exceed 30 seconds with Cohere ASR v2's default feature "
                "extractor; longer audio enters a chunking path that is incompatible with output_labels=True."
            )
        if self.max_audio_seconds < self.min_audio_seconds:
            raise ConfigError("data.max_audio_seconds must be greater than or equal to min_audio_seconds.")
        for name, value in (
            ("max_train_samples", self.max_train_samples),
            ("max_eval_samples", self.max_eval_samples),
        ):
            if value is not None and value <= 0:
                raise ConfigError(f"data.{name} must be a positive integer or null.")


@dataclass(slots=True)
class LoraSettings:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] | str = field(default_factory=lambda: DEFAULT_TARGET_MODULES.copy())
    bias: Literal["none", "all", "lora_only"] = "none"
    use_rslora: bool = False
    use_dora: bool = False
    freeze_batch_norm: bool = True
    init_lora_weights: bool | Literal["gaussian"] = True
    modules_to_save: list[str] | None = None
    rank_pattern: dict[str, int] = field(default_factory=dict)
    alpha_pattern: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.r <= 0 or self.lora_alpha <= 0:
            raise ConfigError("lora.r and lora.lora_alpha must be positive integers.")
        if not 0 <= self.lora_dropout < 1:
            raise ConfigError("lora.lora_dropout must be in [0, 1).")
        if isinstance(self.target_modules, str):
            if not self.target_modules.strip():
                raise ConfigError("lora.target_modules must not be empty.")
        elif not self.target_modules or not all(
            isinstance(name, str) and name for name in self.target_modules
        ):
            raise ConfigError(
                "lora.target_modules must be a non-empty list, 'all-linear', or a regex string."
            )
        if self.bias not in {"none", "all", "lora_only"}:
            raise ConfigError("lora.bias must be none, all, or lora_only.")
        if self.init_lora_weights not in {True, False, "gaussian"}:
            raise ConfigError("lora.init_lora_weights supports true, false, or gaussian in this module.")
        for name, pattern, minimum in (
            ("rank_pattern", self.rank_pattern, 1),
            ("alpha_pattern", self.alpha_pattern, 1),
        ):
            if any(value < minimum for value in pattern.values()):
                raise ConfigError(f"All lora.{name} values must be positive integers.")


@dataclass(slots=True)
class QuantizationSettings:
    quant_type: Literal["nf4", "fp4"] = "nf4"
    use_double_quant: bool = True
    compute_dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    quant_storage: Literal["uint8", "float16", "bfloat16", "float32"] = "uint8"

    def __post_init__(self) -> None:
        if self.quant_type not in {"nf4", "fp4"}:
            raise ConfigError("quantization.quant_type must be nf4 or fp4.")
        if self.compute_dtype not in {"float32", "float16", "bfloat16"}:
            raise ConfigError("quantization.compute_dtype must be float32, float16, or bfloat16.")
        if self.quant_storage not in {"uint8", "float16", "bfloat16", "float32"}:
            raise ConfigError("quantization.quant_storage must be uint8, float16, bfloat16, or float32.")


@dataclass(slots=True)
class WandbSettings:
    enabled: bool = False
    project: str = "cohere-transcribe-finetune"
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    tags: list[str] = field(default_factory=list)
    notes: str | None = None
    mode: Literal["online", "offline"] = "online"
    watch: Literal["false", "gradients", "parameters", "all"] = "false"
    log_model: Literal["false", "checkpoint", "end"] = "false"

    def __post_init__(self) -> None:
        if not self.project.strip():
            raise ConfigError("wandb.project must not be empty.")
        if self.mode not in {"online", "offline"}:
            raise ConfigError("wandb.mode must be online or offline.")
        if self.watch not in {"false", "gradients", "parameters", "all"}:
            raise ConfigError("wandb.watch must be false, gradients, parameters, or all.")
        if self.log_model not in {"false", "checkpoint", "end"}:
            raise ConfigError("wandb.log_model must be false, checkpoint, or end.")
        if not all(isinstance(tag, str) and tag.strip() for tag in self.tags):
            raise ConfigError("wandb.tags must contain non-empty strings.")


@dataclass(slots=True)
class TrainingSettings:
    output_dir: str = "outputs/lora"
    num_train_epochs: float = 3.0
    max_steps: int = -1
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    lr_scheduler_type: str = "cosine"
    warmup_steps: float = 0.03
    optim: str = "adamw_torch"
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    bf16: bool = True
    fp16: bool = False
    tf32: bool | None = None
    activation_checkpointing: bool = True
    activation_checkpointing_kwargs: dict[str, Any] | None = field(
        default_factory=lambda: {"use_reentrant": False}
    )
    logging_strategy: str = "steps"
    logging_steps: float = 10
    logging_first_step: bool = True
    report_to: str | list[str] = "none"
    run_name: str | None = None
    eval_strategy: str = "no"
    eval_steps: float | None = None
    eval_accumulation_steps: int | None = None
    save_strategy: str = "steps"
    save_steps: float = 100
    save_total_limit: int | None = 3
    save_only_model: bool = False
    load_best_model_at_end: bool = False
    metric_for_best_model: str | None = "loss"
    greater_is_better: bool | None = False
    seed: int = 42
    data_seed: int | None = None
    full_determinism: bool = False
    use_cpu: bool = False
    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = True
    dataloader_persistent_workers: bool = False
    remove_unused_columns: bool = False
    ddp_find_unused_parameters: bool | None = None
    push_to_hub: bool = False
    hub_model_id: str | None = None
    hub_private_repo: bool | None = None

    def __post_init__(self) -> None:
        if not self.output_dir:
            raise ConfigError("training.output_dir must not be empty.")
        if self.num_train_epochs <= 0:
            raise ConfigError("training.num_train_epochs must be greater than zero.")
        if self.max_steps == 0 or self.max_steps < -1:
            raise ConfigError("training.max_steps must be -1 or a positive integer.")
        for name in (
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
        ):
            if getattr(self, name) <= 0:
                raise ConfigError(f"training.{name} must be a positive integer.")
        if self.learning_rate <= 0:
            raise ConfigError("training.learning_rate must be greater than zero.")
        if self.weight_decay < 0 or self.max_grad_norm < 0:
            raise ConfigError("training.weight_decay and max_grad_norm must not be negative.")
        if self.warmup_steps < 0:
            raise ConfigError("training.warmup_steps must not be negative.")
        if self.bf16 and self.fp16:
            raise ConfigError("training.bf16 and training.fp16 cannot both be true.")
        if self.logging_steps <= 0 or self.save_steps <= 0:
            raise ConfigError("training.logging_steps and training.save_steps must be greater than zero.")
        if self.eval_steps is not None and self.eval_steps <= 0:
            raise ConfigError("training.eval_steps must be greater than zero or null.")
        if self.dataloader_num_workers < 0:
            raise ConfigError("training.dataloader_num_workers must not be negative.")
        if self.dataloader_persistent_workers and self.dataloader_num_workers == 0:
            raise ConfigError("training.dataloader_persistent_workers requires dataloader_num_workers > 0.")


@dataclass(slots=True)
class ExperimentConfig:
    method: Literal["lora", "qlora"] = "lora"
    model: ModelSettings = field(default_factory=ModelSettings)
    data: DataSettings = field(default_factory=DataSettings)
    lora: LoraSettings = field(default_factory=LoraSettings)
    quantization: QuantizationSettings = field(default_factory=QuantizationSettings)
    wandb: WandbSettings = field(default_factory=WandbSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)

    def __post_init__(self) -> None:
        if self.method not in {"lora", "qlora"}:
            raise ConfigError("method must be lora or qlora.")
        if self.training.eval_strategy != "no" and self.data.eval_file is None:
            raise ConfigError("data.eval_file is required when training.eval_strategy is not 'no'.")
        if self.training.load_best_model_at_end and self.data.eval_file is None:
            raise ConfigError("data.eval_file is required when training.load_best_model_at_end is true.")
        if self.training.push_to_hub and not self.training.hub_model_id:
            raise ConfigError("training.hub_model_id is required when push_to_hub is true.")
        report_targets = (
            [self.training.report_to] if isinstance(self.training.report_to, str) else self.training.report_to
        )
        if not self.wandb.enabled and ({"wandb", "all"} & set(report_targets)):
            raise ConfigError("Set wandb.enabled=true to enable Weights & Biases reporting.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Config file does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            values = yaml.safe_load(handle)
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML in {path}: {error}") from error
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ConfigError(f"Config root must be a mapping, got {type(values).__name__}.")
    return values


def _build_section(name: str, values: Any, section_type: type) -> Any:
    if values is None:
        values = {}
    if not isinstance(values, dict):
        raise ConfigError(f"{name} must be a mapping.")
    valid_names = {item.name for item in fields(section_type)}
    unknown = sorted(set(values) - valid_names)
    if unknown:
        raise ConfigError(f"Unknown {name} option(s): {', '.join(unknown)}.")
    try:
        return section_type(**values)
    except TypeError as error:
        raise ConfigError(f"Invalid value in {name}: {error}") from error


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment YAML file."""

    config_path = Path(path).expanduser()
    values = _read_yaml(config_path)
    valid_names = {item.name for item in fields(ExperimentConfig)}
    unknown = sorted(set(values) - valid_names)
    if unknown:
        raise ConfigError(f"Unknown top-level option(s): {', '.join(unknown)}.")
    return ExperimentConfig(
        method=values.get("method", "lora"),
        model=_build_section("model", values.get("model"), ModelSettings),
        data=_build_section("data", values.get("data"), DataSettings),
        lora=_build_section("lora", values.get("lora"), LoraSettings),
        quantization=_build_section("quantization", values.get("quantization"), QuantizationSettings),
        wandb=_build_section("wandb", values.get("wandb"), WandbSettings),
        training=_build_section("training", values.get("training"), TrainingSettings),
    )
