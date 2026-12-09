# Cohere Transcribe 2.0 — LoRA / QLoRA Fine-tuning

**[繁體中文說明](README.zh-TW.md)**

A YAML-driven Python module for parameter-efficient fine-tuning of
[`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0). It supports English, Mandarin Chinese, and the other languages supported by the base model.


## Features

- LoRA with full-precision/BF16/FP16 base weights.
- 4-bit QLoRA with NF4/FP4, double quantization, and paged optimizers.
- Strict, typed YAML validation with actionable errors.
- JSONL manifests with per-example language and `verbatim`/`clean` mode.
- Official Cohere chat-template processing and transcript-only labels.
- Dynamic audio/text batching, evaluation loss, checkpoint resume, and Hub upload options.
- Optional Weights & Biases tracking with online/offline modes; disabled by default.
- Standard PEFT adapter output, adapter inference, and optional weight merging.
- Makefile commands for setup, validation, training, multi-GPU launch, and inference.
- Unit tests plus a tiny real Cohere ASR v2 LoRA forward/backward test.

## Important model constraints

1. **Training audio must be at most 30 seconds with the default feature extractor.** Longer audio enters Cohere's chunking path, which is incompatible with `output_labels=True`. Split long recordings and align each transcript to its clip first.
2. **The training loss covers only the transcript and its end-of-text token.** Word-timestamp and word-boundary alignment losses are not currently supported by the official training API. Adapters on the shared encoder can still indirectly change timestamp behavior, so evaluate timestamps separately if you use them.
3. **Do not use the generic ASR pipeline for this model.** Its decoder prompt is built with `apply_transcription_request()` for inference or `apply_chat_template(..., output_labels=True)` for training.
4. Pass `language: "en"` or `language: "zh"` when known. `language: null` enables automatic detection, which can be less accurate on short clips.
5. Cohere's Conformer contains BatchNorm, whose changed running statistics are not included in standard PEFT adapter checkpoints. This module freezes those statistics by default (`lora.freeze_batch_norm: true`) to keep training and reloaded inference consistent.

Official reference: [Cohere ASR v2 training documentation](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/cohere_asr_v2#training).

## Project layout

```text
.
├── configs/
│   ├── lora.yaml                 # Full-precision/BF16/FP16 LoRA
│   └── qlora.yaml                # 4-bit NF4 QLoRA
├── data/
│   ├── train.example.jsonl
│   └── validation.example.jsonl
├── src/cohere_transcribe_finetune/
│   ├── cli.py                    # Command-line entry point
│   ├── config.py                 # Typed YAML schemas and validation
│   ├── data.py                   # JSONL dataset and Cohere data collator
│   ├── inference.py              # Base/adapter transcription
│   ├── model.py                  # Model, PEFT, quantization, merge helpers
│   └── training.py               # Hugging Face Trainer workflow
├── tests/
├── Makefile
└── pyproject.toml
```

## Requirements

- Python **3.11+**.
- `uv` for the Makefile workflow ([installation](https://docs.astral.sh/uv/getting-started/installation/)).
- A CUDA GPU is recommended for the 2B model. QLoRA additionally requires a platform supported by `bitsandbytes`; Linux with an NVIDIA GPU is the primary target. Apple Silicon/MPS QLoRA is not a supported target of this project.
- Sufficient RAM/VRAM for activations. Four-bit weights reduce base-model memory, but they do not guarantee that every GPU can train a 2B ASR model. Start with batch size 1 and activation checkpointing, or use `CohereLabs/cohere-transcribe-2.0-nano` for a smaller experiment.

The package requires `transformers>=5.27.0,<6`, the first tested PyPI release line containing native Cohere ASR v2 support.

## Quick start

### 1. Install

For LoRA:

```bash
make setup
```

For QLoRA (installs the `bitsandbytes` extra as well):

```bash
make setup-qlora
```

This creates `.venv` with Python 3.11 and installs the module in editable mode. If you need a specific PyTorch/CUDA build, install the appropriate PyTorch wheel first, then rerun the relevant setup target.

Optional W&B installation:

```bash
make setup-wandb  # LoRA + W&B
make setup-all    # QLoRA + W&B
```

W&B is disabled in both supplied YAML files, regardless of whether the package is installed.

### 2. Prepare JSONL data

Create `data/train.jsonl`:

```jsonl
{"audio":"audio/en_001.wav","text":"Hello, this is an English example.","language":"en","transcript_mode":"verbatim"}
{"audio":"audio/zh_001.wav","text":"這是一個中文訓練範例。","language":"zh","transcript_mode":"verbatim"}
{"audio":"audio/auto_001.wav","text":"Language is detected automatically for this row.","language":null}
```

Each row supports:

| Field | Required | Description |
|---|---:|---|
| `audio` | yes | Local audio path. Relative paths are resolved from the JSONL file's directory. |
| `text` | yes | Reference transcript; must be non-empty. |
| `language` | no | `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`, or `null`. Missing values use `data.default_language`. |
| `transcript_mode` | no | `verbatim` or `clean`; missing values use `data.default_transcript_mode`. Match this to the reference style. |

The key names are configurable through `data.audio_key`, `text_key`, `language_key`, and `transcript_mode_key`.

WAV or FLAC at 16 kHz mono is recommended. The processor handles decoding, channel averaging, and resampling; `soundfile` is used for upfront duration checks. To normalize a file yourself:

```bash
ffmpeg -i input.mov -ac 1 -ar 16000 data/audio/example.wav
```

Validate the manifests and every audio header before downloading model weights:

```bash
make validate-data CONFIG=configs/lora.yaml
```

### 3. Train

LoRA:

```bash
make train-lora
```

QLoRA:

```bash
make train-qlora
```

Or select another YAML file:

```bash
make train CONFIG=configs/my_experiment.yaml
```

The default manifests are `data/train.jsonl` and no validation file. Edit the YAML before launching a real run. For a small pipeline smoke run, set `data.max_train_samples` and `training.max_steps`, but still expect to download the base checkpoint.

## Configuration

`configs/lora.yaml` and `configs/qlora.yaml` are complete, commented examples. Unknown keys fail validation instead of being silently ignored.

### Model and data

| YAML option | Purpose |
|---|---|
| `method` | `lora` or `qlora`. |
| `model.name` | Base model ID or local checkpoint. Use the Nano checkpoint for a smaller model. |
| `model.revision` | Immutable upstream commit. Defaults to the tested Cohere checkpoint; changing it also requires updating the bandit allow-list. |
| `model.dtype` | `auto`, `float32`, `float16`, or `bfloat16`. |
| `model.attn_implementation` | `sdpa`, `eager`, `flash_attention_2`, or `null`. |
| `data.eval_file` | Optional validation JSONL. Validation reports loss; language-specific WER/CER normalization is not imposed. |
| `data.min/max_audio_seconds` | Per-clip duration gate; maximum must not exceed 30 seconds. |
| `data.max_train_samples` / `max_eval_samples` | Optional deterministic subset sizes for debugging. |

### LoRA / PEFT

| YAML option | Purpose |
|---|---|
| `lora.r` | Low-rank dimension. |
| `lora.lora_alpha` | LoRA scaling numerator. |
| `lora.lora_dropout` | Adapter dropout in `[0, 1)`. |
| `lora.target_modules` | Module suffix list, `all-linear`, or a PEFT-compatible regex. |
| `lora.bias` | `none`, `all`, or `lora_only`. |
| `lora.use_rslora` | Rank-stabilized LoRA scaling. |
| `lora.use_dora` | Weight-decomposed LoRA. |
| `lora.freeze_batch_norm` | Keep pretrained BatchNorm statistics fixed (default `true`). Disable only with an explicit norm-checkpointing strategy. |
| `lora.init_lora_weights` | `true`, `gaussian`, or `false` for debugging only. |
| `lora.modules_to_save` | Optional fully trained modules saved with the adapter; advanced option. |
| `lora.rank_pattern` / `alpha_pattern` | Per-module overrides keyed by module name/regex. |

The default target list is `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. These names are present in both the Conformer encoder and Transformer decoder. The QLoRA example uses `all-linear`, following PEFT's QLoRA-style guidance; this can adapt additional projections and produce a larger adapter.

### QLoRA quantization

| YAML option | Purpose |
|---|---|
| `quantization.quant_type` | `nf4` (recommended) or `fp4`. |
| `quantization.use_double_quant` | Nested quantization of quantization constants. |
| `quantization.compute_dtype` | Computation dtype: normally `bfloat16` or `float16`. |
| `quantization.quant_storage` | Packed-weight storage dtype; default `uint8`. |

### Training

The `training` section maps directly to Transformers `TrainingArguments`. It includes epochs/steps, per-device batches, gradient accumulation, learning rate and scheduler, warmup, optimizer, Adam parameters, clipping, BF16/FP16/TF32, activation checkpointing, logging, evaluation, checkpoint retention, reproducibility, CPU/data loaders, and Hub upload.

Useful precision combinations:

| Hardware/method | `model.dtype` | `quantization.compute_dtype` | `training.bf16` | `training.fp16` |
|---|---|---|---:|---:|
| BF16 GPU, LoRA | `auto` or `bfloat16` | ignored | `true` | `false` |
| BF16 GPU, QLoRA | `bfloat16` | `bfloat16` | `true` | `false` |
| FP16-only GPU | `float16` | `float16` | `false` | `true` |
| CPU, small LoRA debug only | `float32` | ignored | `false` | `false` |

For CPU debugging also set `training.use_cpu: true`; full 2B CPU training is expected to be very slow.

`training.warmup_steps` follows Transformers 5.x semantics: an integer means exact steps, while a float in `[0, 1)` means a ratio of total steps. `training.remove_unused_columns` must remain `false` for the custom collator.

## Validation, resume, and multi-GPU

Print the fully resolved configuration:

```bash
make validate-config CONFIG=configs/qlora.yaml
```

Resume from the latest checkpoint in `output_dir`, or from a specific checkpoint:

```bash
make train-lora RESUME=auto
make train CONFIG=configs/my.yaml RESUME=outputs/lora/checkpoint-500
```

Keep `training.save_only_model: false` for complete optimizer/scheduler/RNG resume state.

Launch data-parallel training with Accelerate:

```bash
make train-multi CONFIG=configs/qlora.yaml NUM_PROCESSES=2 MIXED_PRECISION=bf16
```

Set `CUDA_VISIBLE_DEVICES` as needed. The launcher and YAML precision settings should agree. The QLoRA example sets `ddp_find_unused_parameters: true` because `all-linear` includes an alignment projector that is not used by the transcript loss. Validate your distributed/quantized setup on a small subset before a long run.

## Weights & Biases (optional, disabled by default)

Install the extra, then enable W&B explicitly in your YAML:

```bash
make setup-wandb  # or make setup-all for QLoRA + W&B
.venv/bin/wandb login
```

You can use `WANDB_API_KEY` instead of interactive login. **Never put the API key in YAML.** Then set:

```yaml
wandb:
  enabled: true
  project: cohere-transcribe-finetune
  entity: null                    # W&B user/team; null uses the account default
  name: lora-en-zh-r16           # Falls back to training.run_name when null
  group: multilingual-lora
  tags: [lora, en, zh]
  notes: English and Mandarin experiment
  mode: online                    # online or offline
  watch: "false"                 # false, gradients, parameters, all
  log_model: "false"             # false, checkpoint, end
```

For a local test without authentication or cloud upload:

```yaml
wandb:
  enabled: true
  mode: offline
```

Offline files are written under `wandb/` (ignored by git). Sync a run later with:

```bash
.venv/bin/wandb sync wandb/offline-run-*
```

Trainer's official `WandbCallback` reports train/eval loss, learning rate, epoch/global step, throughput/runtime metrics, and model/PEFT configuration. Use `training.logging_steps` to control metric frequency and configure `data.eval_file` plus `training.eval_strategy` for validation curves. Distributed training logs only from world process zero.

`watch` enables parameter/gradient tracking and can add overhead. `log_model` controls model artifact uploads and is off by default; use `checkpoint` or `end` only when you intentionally want those artifacts. The `wandb.enabled` flag adds `wandb` to Trainer's integrations automatically. Setting `training.report_to: wandb` or `all` while the flag is false is rejected so tracking cannot be enabled accidentally.

## Inference

Use an adapter on top of the original base model:

```bash
make infer \
  ADAPTER=outputs/lora \
  AUDIO=data/audio/example.wav \
  LANGUAGE=en
```

Chinese example:

```bash
make infer \
  ADAPTER=outputs/qlora \
  BASE_MODEL=CohereLabs/cohere-transcribe-2.0 \
  AUDIO=data/audio/chinese.wav \
  LANGUAGE=zh \
  TRANSCRIPT_MODE=verbatim
```

Run the base model without an adapter:

```bash
make infer-base AUDIO=data/audio/chinese.wav LANGUAGE=zh
```

Use `LANGUAGE=auto` for automatic detection. For multiple files, URLs, beam search, or a specific device, use the Python CLI directly:

```bash
.venv/bin/python -m cohere_transcribe_finetune.cli transcribe \
  --adapter outputs/lora \
  --audio data/audio/first.wav data/audio/second.wav \
  --language en --num-beams 4 --device cuda
```

## Merge an adapter (optional)

Inference can load the lightweight adapter directly; merging is not required. To create a standalone checkpoint:

```bash
make merge \
  ADAPTER=outputs/lora \
  MERGED_DIR=outputs/merged \
  DTYPE=bfloat16
```

Merging loads an **unquantized** base model, including for a QLoRA-trained adapter. Ensure enough system RAM and disk space. The output directory must differ from the adapter directory.

## Output artifacts

A successful run writes to `training.output_dir`:

- `adapter_config.json` and `adapter_model.safetensors` — the standard PEFT adapter.
- Processor/tokenizer/chat-template files required for inference.
- `resolved_config.yaml` — the complete validated configuration.
- `run_summary.json` — base model and dataset sizes.
- `checkpoint-*` directories — according to the save strategy.
- Trainer logs and metric JSON files.

## Python module usage

```python
from cohere_transcribe_finetune.config import load_config
from cohere_transcribe_finetune.training import run_training

config = load_config("configs/lora.yaml")
config.data.train_file = "data/train.jsonl"
config.lora.r = 32
config.lora.lora_alpha = 64
config.training.output_dir = "outputs/my_lora"

metrics = run_training(config, resume_from_checkpoint=None)
print(metrics)
```

Programmatic transcription:

```python
from cohere_transcribe_finetune.inference import transcribe_audio

texts = transcribe_audio(
    ["data/audio/chinese.wav"],
    adapter_path="outputs/my_lora",
    language="zh",
)
print(texts[0])
```

## Development and verification

```bash
make test       # Unit tests, including tiny real-model LoRA backward
make lint       # Ruff lint and formatting checks
make check      # Lint + tests + default YAML validation
make coverage   # Terminal and HTML coverage reports
make format     # Apply safe Ruff fixes and formatting
```

The test suite does not download the 2B weights. The official processor integration was also verified separately with a real WAV: the collator produced log-Mel features and non-empty transcript labels.

## Troubleshooting

- **Audio enters the chunking path / `output_labels=True` error:** the clip is over the allowed training duration. Split it and its transcript; do not enable automatic chunking for supervised training.
- **CUDA out of memory:** reduce per-device batch size, keep activation checkpointing enabled, use QLoRA or Nano, reduce adapter targets/rank, and increase gradient accumulation rather than micro-batch size.
- **No matching target modules:** restore the default suffix list or `all-linear`. Custom regexes must match the actual module names in the selected checkpoint architecture.
- **`bitsandbytes` is missing:** run `make setup-qlora`. If your platform is unsupported, use LoRA on a supported GPU instead.
- **BF16 error on an older GPU:** switch model/compute dtype to `float16`, set `bf16: false`, and set `fp16: true`.
- **Audio metadata cannot be read:** convert to WAV/FLAC and verify the local path. Training manifests use local files; inference additionally accepts URLs.
- **Best-model/save strategy error:** provide `data.eval_file`, make evaluation and save strategies compatible, and ensure save steps align with evaluation steps.

## Official sources

- [Cohere Transcribe 2.0 model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- [Cohere ASR v2 usage and training](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/cohere_asr_v2#training)
- [PEFT LoRA guide](https://huggingface.co/docs/peft/main/en/developer_guides/lora)
- [PEFT quantized training / QLoRA guide](https://huggingface.co/docs/peft/main/en/developer_guides/quantization)
- [Transformers bitsandbytes integration](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- [Transformers Trainer](https://huggingface.co/docs/transformers/main/en/main_classes/trainer)
- [Accelerate launcher](https://huggingface.co/docs/accelerate/main/en/basic_tutorials/launch)
- [Transformers WandbCallback](https://huggingface.co/docs/transformers/main/en/main_classes/callback#transformers.integrations.WandbCallback)
- [W&B environment variables](https://docs.wandb.ai/guides/track/environment-variables/)

## License

This project is licensed under [Apache License 2.0](LICENSE).

The base checkpoint is also Apache-2.0 licensed; review the model card and your dataset licenses before distributing adapted weights.
