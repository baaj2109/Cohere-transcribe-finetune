import pytest
import torch
from transformers import (
    BitsAndBytesConfig,
    CohereAsrV2Config,
    CohereAsrV2ForConditionalGeneration,
    TrainingArguments,
)

from cohere_transcribe_finetune.config import LoraSettings, QuantizationSettings
from cohere_transcribe_finetune.model import (
    attach_lora,
    build_lora_config,
    build_quantization_config,
    get_qlora_device_map,
    resolve_dtype,
)
from cohere_transcribe_finetune.training import CohereAsrTrainer


def test_resolve_dtype() -> None:
    assert resolve_dtype("auto") == "auto"
    assert resolve_dtype("bfloat16") == torch.bfloat16
    assert resolve_dtype("float16") == torch.float16
    assert resolve_dtype("float32") == torch.float32


def test_build_lora_config_exposes_regular_and_advanced_options() -> None:
    settings = LoraSettings(
        r=32,
        lora_alpha=64,
        lora_dropout=0.15,
        target_modules=["q_proj", "v_proj"],
        bias="lora_only",
        use_rslora=True,
        use_dora=True,
        init_lora_weights="gaussian",
        modules_to_save=["proj_out"],
        rank_pattern={"q_proj": 16},
        alpha_pattern={"v_proj": 32},
    )

    config = build_lora_config(settings)

    assert config.r == 32
    assert config.lora_alpha == 64
    assert config.lora_dropout == pytest.approx(0.15)
    assert config.target_modules == {"q_proj", "v_proj"}
    assert config.bias == "lora_only"
    assert config.use_rslora is True
    assert config.use_dora is True
    assert config.init_lora_weights == "gaussian"
    assert config.modules_to_save == ["proj_out"]
    assert config.rank_pattern == {"q_proj": 16}
    assert config.alpha_pattern == {"v_proj": 32}


def test_qlora_device_map_uses_the_distributed_local_rank(monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert get_qlora_device_map() == {"": 3}


def test_qlora_device_map_leaves_non_cuda_placement_to_transformers(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert get_qlora_device_map() is None


def test_build_quantization_config_is_nf4_double_quantized_qlora() -> None:
    config = build_quantization_config(
        QuantizationSettings(
            quant_type="nf4",
            use_double_quant=True,
            compute_dtype="bfloat16",
            quant_storage="uint8",
        )
    )

    assert isinstance(config, BitsAndBytesConfig)
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_use_double_quant is True
    assert config.bnb_4bit_compute_dtype == torch.bfloat16
    assert config.bnb_4bit_quant_storage == torch.uint8


def tiny_cohere_model() -> CohereAsrV2ForConditionalGeneration:
    config = CohereAsrV2Config(
        encoder_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "conv_kernel_size": 3,
            "subsampling_factor": 4,
            "subsampling_conv_channels": 8,
            "num_mel_bins": 8,
            "max_position_embeddings": 64,
        },
        decoder_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        vocab_size=32,
        decoder_start_token_id=3,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        alignment_head_config={
            "word_timestamp_layer": 0,
            "vocab_size": 11,
            "word_boundary_layer": 0,
            "hidden_size": 8,
            "word_boundary_dilations": [1],
        },
    )
    return CohereAsrV2ForConditionalGeneration(config)


def test_lora_forward_and_backward_with_tiny_cohere_asr_v2() -> None:
    base_model = tiny_cohere_model()
    model = attach_lora(base_model, LoraSettings(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    inputs = {
        "input_features": torch.randn(2, 32, 8),
        "attention_mask": torch.ones(2, 32, dtype=torch.long),
        "labels": torch.randint(4, 32, (2, 5)),
    }

    outputs = model(**inputs)
    outputs.loss.backward()

    assert outputs.loss.ndim == 0
    assert torch.isfinite(outputs.loss)
    adapter_gradients = [
        parameter.grad
        for name, parameter in model.named_parameters()
        if "lora_" in name and parameter.requires_grad
    ]
    assert adapter_gradients
    assert any(gradient is not None for gradient in adapter_gradients)
    assert all(
        not parameter.requires_grad
        for name, parameter in base_model.named_parameters()
        if "lora_" not in name
    )


def trainer_example() -> dict[str, torch.Tensor]:
    return {
        "input_features": torch.randn(32, 8),
        "attention_mask": torch.ones(32, dtype=torch.long),
        "labels": torch.randint(4, 32, (5,)),
    }


def trainer_arguments(output_dir, max_steps: int):
    return TrainingArguments(
        output_dir=str(output_dir),
        max_steps=max_steps,
        per_device_train_batch_size=1,
        use_cpu=True,
        bf16=False,
        activation_checkpointing=False,
        logging_strategy="no",
        save_strategy="steps",
        save_steps=1,
        report_to="none",
        disable_tqdm=True,
    )


def test_trainer_freezes_batch_norm_statistics_during_real_training(tmp_path) -> None:
    model = attach_lora(tiny_cohere_model(), LoraSettings(r=2, target_modules=["q_proj", "v_proj"]))
    batch_norm = next(module for module in model.modules() if isinstance(module, torch.nn.BatchNorm1d))
    initial_mean = batch_norm.running_mean.clone()
    trainer = CohereAsrTrainer(
        model=model,
        args=trainer_arguments(tmp_path, max_steps=1),
        train_dataset=[trainer_example(), trainer_example()],
        freeze_batch_norm=True,
    )

    trainer.train()

    assert model.training is True
    assert batch_norm.training is False
    assert torch.equal(batch_norm.running_mean, initial_mean)


def test_adapter_checkpoint_saves_and_resumes_without_base_weights(tmp_path) -> None:
    model = attach_lora(tiny_cohere_model(), LoraSettings(r=2, target_modules=["q_proj", "v_proj"]))
    trainer = CohereAsrTrainer(
        model=model,
        args=trainer_arguments(tmp_path, max_steps=1),
        train_dataset=[trainer_example(), trainer_example()],
    )
    trainer.train()
    trained_adapter_weights = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters() if "lora_" in name
    }
    trainer.save_model()
    checkpoint = tmp_path / "checkpoint-1"

    assert (tmp_path / "adapter_model.safetensors").is_file()
    assert (tmp_path / "adapter_config.json").is_file()
    assert not (tmp_path / "model.safetensors").exists()
    assert (checkpoint / "adapter_model.safetensors").is_file()
    assert (checkpoint / "optimizer.pt").is_file()

    resumed_model = attach_lora(tiny_cohere_model(), LoraSettings(r=2, target_modules=["q_proj", "v_proj"]))
    assert any(
        not torch.equal(parameter, trained_adapter_weights[name])
        for name, parameter in resumed_model.named_parameters()
        if "lora_" in name
    )

    from transformers import TrainerCallback

    class CaptureRestoredAdapter(TrainerCallback):
        weights = None

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            self.weights = {
                name: parameter.detach().clone()
                for name, parameter in model.named_parameters()
                if "lora_" in name
            }

    capture = CaptureRestoredAdapter()
    resumed_trainer = CohereAsrTrainer(
        model=resumed_model,
        args=trainer_arguments(tmp_path, max_steps=2),
        train_dataset=[trainer_example(), trainer_example()],
        callbacks=[capture],
    )
    resumed_trainer.train(resume_from_checkpoint=str(checkpoint))

    assert resumed_trainer.state.global_step == 2
    assert capture.weights is not None
    assert all(
        torch.equal(parameter, trained_adapter_weights[name]) for name, parameter in capture.weights.items()
    )
