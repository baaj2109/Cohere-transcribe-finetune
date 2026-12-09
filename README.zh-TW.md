# Cohere Transcribe 2.0 — LoRA / QLoRA 微調模組

**[English README（完整版）](README.md)**

這是一個以 YAML 設定的 Python module，用來對
[`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 做 LoRA／QLoRA 微調，支援英文、中文（`zh`）及底座模型支援的其他語言。


## 功能

- LoRA：full precision、BF16、FP16。
- QLoRA：4-bit NF4／FP4、double quantization、paged optimizer。
- 嚴格 YAML 參數驗證，拼錯設定會直接報錯。
- JSONL 資料格式，每筆可指定語言與 `verbatim`／`clean`。
- 使用官方 chat template，只對 transcript 與 end-of-text 計算 supervised loss。
- 支援 validation loss、checkpoint、斷點續訓、多 GPU Accelerate、Hub 上傳。
- 可選 Weights & Biases（W&B）追蹤，支援 online／offline，預設關閉。
- 輸出標準 PEFT adapter，可直接推論或合併到底座模型。
- 提供 Makefile、英文／中文文件及自動化測試。

## 先注意官方限制

1. **使用預設 feature extractor 時，訓練音訊每段必須 ≤30 秒。** 超過會進入 chunking path，與 `output_labels=True` 不相容。請先切音訊，並讓每段音訊對應正確逐字稿。
2. **目前官方訓練 loss 只包含逐字稿，不包含 word timestamp／boundary heads 的 alignment loss。** 如果微調後要使用時間戳，請另外評估，因為共享 encoder 的 adapter 仍可能間接影響時間戳表現。
3. 推論必須用 `apply_transcription_request()` 建立 decoder prompt；訓練則用 `apply_chat_template(..., output_labels=True)`，不要直接套通用 ASR pipeline。
4. 已知語言時，英文請設 `language: "en"`、中文請設 `language: "zh"`。設成 `null` 才使用自動語言偵測；短音訊的自動偵測通常較不穩定。
5. Cohere Conformer 含有 BatchNorm，而標準 PEFT adapter 不保存訓練中改變的 running statistics。本 module 預設凍結這些統計量（`lora.freeze_batch_norm: true`），避免訓練與重新載入推論時不一致。

官方說明：[Cohere ASR v2 Training](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/cohere_asr_v2#training)。

## 環境需求

- Python **3.11+**。
- [uv](https://docs.astral.sh/uv/getting-started/installation/)。
- 2B 模型建議使用 CUDA GPU。QLoRA 還需要 `bitsandbytes` 支援的平台，主要以 Linux + NVIDIA GPU 為目標；本專案不把 Apple Silicon／MPS QLoRA 列為支援目標。
- 4-bit 只降低底座權重記憶體，activation 仍可能很大。請從 batch size 1、activation checkpointing 開始；或改用 `CohereLabs/cohere-transcribe-2.0-nano` 做較小實驗。
- 使用 `transformers>=5.27.0,<6`。

## 快速開始

### 1. 安裝

LoRA：

```bash
make setup
```

QLoRA（額外安裝 `bitsandbytes`）：

```bash
make setup-qlora
```

指令會建立 Python 3.11 的 `.venv`，並以 editable mode 安裝 module。若需要特定 CUDA 版 PyTorch，請先安裝對應 wheel，再重新執行 setup。

如需 W&B，可選擇：

```bash
make setup-wandb  # LoRA + W&B
make setup-all    # QLoRA + W&B
```

即使安裝了 W&B，兩套內建 YAML 仍預設 `enabled: false`，不會自動上傳任何資料。

### 2. 準備 JSONL

建立 `data/train.jsonl`：

```jsonl
{"audio":"audio/en_001.wav","text":"Hello, this is an English example.","language":"en","transcript_mode":"verbatim"}
{"audio":"audio/zh_001.wav","text":"這是一個中文訓練範例。","language":"zh","transcript_mode":"verbatim"}
{"audio":"audio/auto_001.wav","text":"This row uses automatic language detection.","language":null}
```

| 欄位 | 必填 | 說明 |
|---|---:|---|
| `audio` | 是 | 本機音訊路徑；相對路徑以「該 JSONL 所在目錄」為基準。 |
| `text` | 是 | 不可為空的參考逐字稿。 |
| `language` | 否 | 例如 `en`、`zh`；`null` 表示自動偵測。省略時使用 YAML 的 `default_language`。 |
| `transcript_mode` | 否 | `verbatim` 或 `clean`，省略時使用 YAML 預設值。應與逐字稿風格一致。 |

欄位名稱可透過 `data.audio_key`、`text_key`、`language_key`、`transcript_mode_key` 修改。

建議使用 16 kHz mono WAV／FLAC。processor 會處理解碼、聲道平均與 resample，而 `soundfile` 用來提前檢查秒數。需要自行轉檔時：

```bash
ffmpeg -i input.mov -ac 1 -ar 16000 data/audio/example.wav
```

先驗證 JSONL 和每個音訊 header（不需要下載 2B 權重）：

```bash
make validate-data CONFIG=configs/lora.yaml
```

### 3. 開始微調

```bash
# LoRA
make train-lora

# QLoRA
make train-qlora

# 自訂配置
make train CONFIG=configs/my_experiment.yaml
```

預設只讀取 `data/train.jsonl`，不啟用 validation。正式訓練前請先修改 YAML。若要小量 smoke run，可設定 `data.max_train_samples` 與 `training.max_steps`。

## 設定重點

完整註解請直接看：

- [`configs/lora.yaml`](configs/lora.yaml)
- [`configs/qlora.yaml`](configs/qlora.yaml)

### LoRA 參數

| 設定 | 說明 |
|---|---|
| `lora.r` | LoRA rank。 |
| `lora.lora_alpha` | LoRA scaling alpha。 |
| `lora.lora_dropout` | Adapter dropout。 |
| `lora.target_modules` | 模組名稱 suffix list、`all-linear` 或 PEFT regex。 |
| `lora.bias` | `none`、`all`、`lora_only`。 |
| `lora.use_rslora` | 是否使用 rank-stabilized LoRA。 |
| `lora.use_dora` | 是否使用 DoRA。 |
| `lora.freeze_batch_norm` | 預設 `true`，固定預訓練 BatchNorm statistics；關閉前需另外規劃 norm checkpoint。 |
| `lora.init_lora_weights` | `true`、`gaussian`；`false` 僅建議 debug。 |
| `lora.modules_to_save` | 額外完整訓練並保存的 modules，屬進階選項。 |
| `lora.rank_pattern` / `alpha_pattern` | 對指定 module 覆寫 rank／alpha。 |

預設 target 為 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`，這些名稱同時存在於 Conformer encoder 與 Transformer decoder。QLoRA 範例依 PEFT 建議使用 `all-linear`，但會產生較大的 adapter。

### QLoRA 參數

- `quantization.quant_type`：建議 `nf4`，也可選 `fp4`。
- `quantization.use_double_quant`：預設 `true`。
- `quantization.compute_dtype`：通常為 `bfloat16` 或 `float16`。
- `quantization.quant_storage`：預設 `uint8`。

### Training 參數

`training` 會直接對應 Transformers `TrainingArguments`，包含：

- epochs／max steps、batch size、gradient accumulation。
- learning rate、scheduler、warmup、optimizer、Adam 參數、gradient clipping。
- BF16／FP16／TF32、activation checkpointing。
- logging、evaluation、checkpoint 數量與最佳模型。
- seed、CPU／DataLoader、Hub 上傳。

常見 precision 組合：

| 情況 | `model.dtype` | `quantization.compute_dtype` | `bf16` | `fp16` |
|---|---|---|---:|---:|
| BF16 GPU + LoRA | `auto` 或 `bfloat16` | 忽略 | `true` | `false` |
| BF16 GPU + QLoRA | `bfloat16` | `bfloat16` | `true` | `false` |
| 僅支援 FP16 的 GPU | `float16` | `float16` | `false` | `true` |
| CPU 小模型 LoRA debug | `float32` | 忽略 | `false` | `false` |

CPU debug 還要設定 `training.use_cpu: true`；不建議用 CPU 正式訓練 2B。

若啟用 `training.eval_strategy`，必須同時設定 `data.eval_file`。Validation 預設提供 loss，不強制套用某一種英文 WER／中文 CER 正規化方式。`training.remove_unused_columns` 請維持 `false`。

## 驗證、續訓與多 GPU

查看完整解析後配置：

```bash
make validate-config CONFIG=configs/qlora.yaml
```

從最新或指定 checkpoint 續訓：

```bash
make train-lora RESUME=auto
make train CONFIG=configs/my.yaml RESUME=outputs/lora/checkpoint-500
```

若要完整恢復 optimizer／scheduler／RNG，`save_only_model` 必須保持 `false`。

多 GPU：

```bash
make train-multi CONFIG=configs/qlora.yaml NUM_PROCESSES=2 MIXED_PRECISION=bf16
```

請確保 launcher 與 YAML 的 precision 一致。QLoRA 範例另設定 `ddp_find_unused_parameters: true`，因為 `all-linear` 包含不參與 transcript loss 的 alignment projector。請先用小資料集驗證分散式／量化環境。

## W&B 訓練追蹤（可選，預設關閉）

先安裝並登入：

```bash
make setup-wandb  # QLoRA + W&B 則用 make setup-all
.venv/bin/wandb login
```

也可以使用 `WANDB_API_KEY` 環境變數。**請不要把 API key 寫進 YAML。** 接著在配置中明確啟用：

```yaml
wandb:
  enabled: true
  project: cohere-transcribe-finetune
  entity: null                    # W&B 使用者／團隊；null 使用帳號預設
  name: lora-en-zh-r16           # null 時改用 training.run_name
  group: multilingual-lora
  tags: [lora, en, zh]
  notes: English and Mandarin experiment
  mode: online                    # online 或 offline
  watch: "false"                 # false、gradients、parameters、all
  log_model: "false"             # false、checkpoint、end
```

如果只想在本機測試，不需要登入，也不會上傳雲端：

```yaml
wandb:
  enabled: true
  mode: offline
```

Offline logs 會放在已被 git 忽略的 `wandb/`，之後可同步：

```bash
.venv/bin/wandb sync wandb/offline-run-*
```

Trainer 官方的 `WandbCallback` 會記錄 train／eval loss、learning rate、epoch／global step、吞吐量／執行時間與模型／PEFT 配置。指標頻率由 `training.logging_steps` 控制；驗證曲線需要設定 `data.eval_file` 與 `training.eval_strategy`。多 GPU 時只由 world process zero 寫入 W&B。

`watch` 可追蹤參數／梯度，但會增加 overhead。`log_model` 控制模型 artifact 上傳，預設關閉；需要時才設成 `checkpoint` 或 `end`。`wandb.enabled` 會自動把 W&B 加入 Trainer integrations。若在 flag 為 false 時設定 `training.report_to: wandb` 或 `all`，配置驗證會直接拒絕，避免誤開追蹤。

## 推論

載入訓練後的 adapter：

```bash
make infer \
  ADAPTER=outputs/lora \
  AUDIO=data/audio/example.wav \
  LANGUAGE=en
```

中文範例：

```bash
make infer \
  ADAPTER=outputs/qlora \
  AUDIO=data/audio/chinese.wav \
  LANGUAGE=zh \
  TRANSCRIPT_MODE=verbatim
```

不使用 adapter：

```bash
make infer-base AUDIO=data/audio/chinese.wav LANGUAGE=zh
```

自動語言偵測使用 `LANGUAGE=auto`。多音訊、URL、beam search 可直接使用 CLI：

```bash
.venv/bin/python -m cohere_transcribe_finetune.cli transcribe \
  --adapter outputs/lora \
  --audio data/audio/first.wav data/audio/second.wav \
  --language en --num-beams 4 --device cuda
```

## 合併 adapter（可選）

推論不需要先合併。若需要獨立完整模型：

```bash
make merge \
  ADAPTER=outputs/lora \
  MERGED_DIR=outputs/merged \
  DTYPE=bfloat16
```

即使是 QLoRA adapter，合併時也會載入**未量化底座**，請準備足夠 RAM 與磁碟空間。輸出目錄不可與 adapter 目錄相同。

## 輸出內容

`training.output_dir` 會包含：

- `adapter_config.json`、`adapter_model.safetensors`。
- 推論需要的 processor／tokenizer／chat template。
- `resolved_config.yaml`：完整解析後配置。
- `run_summary.json`：底座與資料筆數。
- `checkpoint-*` 與 Trainer log／metrics。

## Python module 用法

```python
from cohere_transcribe_finetune.config import load_config
from cohere_transcribe_finetune.training import run_training

config = load_config("configs/lora.yaml")
config.lora.r = 32
config.lora.lora_alpha = 64
config.training.output_dir = "outputs/my_lora"

metrics = run_training(config)
print(metrics)
```

推論：

```python
from cohere_transcribe_finetune.inference import transcribe_audio

text = transcribe_audio(
    ["data/audio/chinese.wav"],
    adapter_path="outputs/my_lora",
    language="zh",
)[0]
print(text)
```

## 測試與常見問題

```bash
make test       # 包含 tiny Cohere ASR v2 的真實 LoRA backward
make lint
make check      # lint + tests + 預設 YAML 驗證
make coverage
make format
```

- **音訊超過 chunking 限制：**請切段並對齊逐字稿，不要在 supervised training 中依賴自動 chunking。
- **CUDA OOM：**降低 micro-batch、使用 QLoRA／Nano、減少 target modules 或 rank，以 gradient accumulation 維持有效 batch。
- **找不到 target modules：**恢復預設 list 或 `all-linear`。
- **缺少 bitsandbytes：**執行 `make setup-qlora`；平台不支援時請改用受支援 GPU 的 LoRA。
- **舊 GPU 不支援 BF16：**改用 `float16`，並設定 `bf16: false`、`fp16: true`。
- **音訊無法讀取：**確認路徑，或先轉成 WAV／FLAC。訓練只接受本機音訊；推論另支援 URL。

## 官方資料來源

- [Cohere Transcribe 2.0 model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
- [Cohere ASR v2 使用與訓練](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/cohere_asr_v2#training)
- [PEFT LoRA](https://huggingface.co/docs/peft/main/en/developer_guides/lora)
- [PEFT QLoRA／量化訓練](https://huggingface.co/docs/peft/main/en/developer_guides/quantization)
- [Transformers bitsandbytes](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- [Transformers Trainer](https://huggingface.co/docs/transformers/main/en/main_classes/trainer)
- [Accelerate launcher](https://huggingface.co/docs/accelerate/main/en/basic_tutorials/launch)
- [Transformers WandbCallback](https://huggingface.co/docs/transformers/main/en/main_classes/callback#transformers.integrations.WandbCallback)
- [W&B environment variables](https://docs.wandb.ai/guides/track/environment-variables/)

## 授權

本專案採用 [Apache License 2.0](LICENSE)。

底座模型同樣採 Apache-2.0；發布微調權重前，請一併確認模型卡與資料集授權。
