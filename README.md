# QLoRA Fine-Tuning of Qwen2-1.5B on Alpaca Instructions

Fine-tuning a large language model from scratch using QLoRA: 4-bit quantization combined with Low-Rank Adaptation to make the training of a 1.5B-parameter model feasible on a single consumer-grade GPU. The result is an instruction-following model capable of generating structured, multilingual responses.

---

## Project Summary

| Item | Detail |
|---|---|
| Base model | Qwen/Qwen2-1.5B-Instruct |
| Fine-tuning method | QLoRA (4-bit NF4 + LoRA) |
| Dataset | yahma/alpaca-cleaned (10,000 samples) |
| Training platform | Google Colab (T4 GPU) |
| Final training loss | 1.140 (down from 1.556) |
| Training steps | 850 steps over 3 epochs |
| LoRA rank | r=16, alpha=32 |

---

## What This Project Does

1. Loads `Qwen2-1.5B-Instruct` in 4-bit NF4 quantization to reduce GPU memory usage from ~6 GB to ~2 GB.
2. Applies LoRA adapters on all attention and MLP projection layers, adding only ~0.5% trainable parameters on top of the frozen base model.
3. Fine-tunes on 9,000 instruction-response pairs from the Alpaca-Cleaned dataset using `SFTTrainer` with gradient accumulation.
4. Merges the trained LoRA adapters back into the base model weights to produce a self-contained deployable model.
5. Runs multilingual inference to validate that the model follows structured formatting instructions in Arabic, English, Turkish, Chinese, and French.

---

## File Structure

```
AI_LLM_Project/
├── config.py          # All hyperparameters, paths, and constants
├── data.py            # Dataset loading, formatting, and train/eval split
├── model_utils.py     # Base model loading (quantized) and merged model loading
├── train.py           # LoRA config, TrainingArguments, SFTTrainer, save adapters
├── merge.py           # Merge LoRA adapters into the base model
├── inference.py       # Load merged model and generate responses
├── visualize.py       # Plot and save the training loss curve
├── requirements.txt   # Python dependencies
└── README.md
```

---

## Training Loss Curve

The model was trained for 850 steps. Loss dropped from **1.556** at step 25 to **1.140** at the final step — a reduction of approximately 27%.

![Training Loss](qwen2_lora_loss_plot.png)

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train

```bash
python train.py
```

This loads the base model, formats the dataset, runs training, and saves LoRA adapters to Google Drive.

### 3. Merge adapters into the base model

```bash
python merge.py
```

Produces a full standalone model saved at `FINAL_MERGED_PATH` in `config.py`.

### 4. Run inference

```bash
python inference.py
```

Loads the merged model and generates a response to the built-in multilingual prompt.

### 5. Plot the training loss

```bash
python visualize.py
```

Saves `qwen2_lora_loss_plot.png` to the current directory.

---

## Key Technical Decisions

**Why QLoRA instead of full fine-tuning?**
Full fine-tuning of a 1.5B-parameter model in float16 requires roughly 12 GB of GPU memory for weights alone, plus optimizer states. 4-bit NF4 quantization reduces weight memory to ~2 GB. LoRA then adds a small set of trainable rank-decomposition matrices, keeping peak memory under 6 GB — within the free Colab T4 limit.

**Why gradient accumulation of 16?**
With `batch_size=1` (forced by memory constraints), the effective batch size without accumulation would be 1, causing noisy gradient estimates. Accumulating over 16 steps gives an effective batch size of 16 before each optimizer step.

**Why `paged_adamw_8bit`?**
Standard AdamW stores two full-precision momentum buffers per parameter. The paged 8-bit variant quantizes these buffers and pages them to CPU RAM when GPU memory is under pressure, recovering several GB during training.

**LoRA target modules**
Adapters are applied to `q_proj`, `k_proj`, `v_proj`, `o_proj`, `down_proj`, and `up_proj` — covering all attention heads and the feed-forward sublayer in each transformer block. This gives the model sufficient capacity to adapt its behavior without touching the embedding or normalization layers.

---

## Inference Sample Output

Prompt: generate a motivational message in five languages.

```
Arabic:  لا تتردد في التحلي بالثقة والصبر، لأن كل ما تحتاجه هو الوقت لحل المشكلات.
English: Do not hesitate to build confidence and patience; what you need is time.
Turkish: Durumu hedefteden uzak tutamamam gerekecektir.
Chinese: 不要放弃，相信自己一定可以做到。
French:  Ne vous découragez pas, crois en toi et tu réussiras.
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `transformers` | Model loading, tokenization, TrainingArguments |
| `peft` | LoRA configuration and adapter management |
| `trl` | SFTTrainer for supervised fine-tuning |
| `bitsandbytes` | 4-bit NF4 quantization and 8-bit optimizer |
| `datasets` | Alpaca dataset loading and preprocessing |
| `accelerate` | Multi-device and mixed-precision training backend |
| `matplotlib` | Training loss visualization |
