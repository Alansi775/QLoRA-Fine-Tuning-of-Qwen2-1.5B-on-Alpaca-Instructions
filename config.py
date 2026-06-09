import torch

# Model
MODEL_ID = "Qwen/Qwen2-1.5B-Instruct"

# Google Drive paths
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/Qwen2_LoRA_Instruct_Checkpoints"
LORA_ADAPTERS_PATH = f"{DRIVE_OUTPUT_DIR}/qwen2_lora_adapters_final"
CHECKPOINT_PATH = f"{DRIVE_OUTPUT_DIR}/checkpoint-1500"
FINAL_MERGED_PATH = f"{DRIVE_OUTPUT_DIR}/Qwen2_Alpaca_Merged_Final"

# Dataset
DATASET_ID = "yahma/alpaca-cleaned"
DATASET_SAMPLES = 10000
EVAL_SPLIT_RATIO = 0.1
DATASET_SEED = 42

# 4-bit quantization
BNB_CONFIG = dict(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# LoRA
LORA_R = 16
LORA_ALPHA = 32
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj", "up_proj"]
LORA_DROPOUT = 0.05

# Training
NUM_EPOCHS = 3
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
LEARNING_RATE = 1e-4
WARMUP_STEPS = 150
WEIGHT_DECAY = 0.01
SAVE_STEPS = 500
LOGGING_STEPS = 25

# Inference
INFERENCE_MAX_NEW_TOKENS = 700
INFERENCE_TEMPERATURE = 0.6
