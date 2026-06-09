from transformers import TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer

from config import (
    DRIVE_OUTPUT_DIR, LORA_ADAPTERS_PATH,
    LORA_R, LORA_ALPHA, LORA_TARGET_MODULES, LORA_DROPOUT,
    NUM_EPOCHS, BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE, WARMUP_STEPS, WEIGHT_DECAY,
    SAVE_STEPS, LOGGING_STEPS,
)
from data import load_and_split
from model_utils import load_base_model


def build_lora_config():
    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )


def build_training_args():
    return TrainingArguments(
        output_dir=DRIVE_OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        optim="paged_adamw_8bit",
        logging_steps=LOGGING_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="no",
        fp16=True,
        load_best_model_at_end=False,
        report_to="none",
    )


def run_training():
    print("Loading model...")
    model, tokenizer = load_base_model()

    print("Loading dataset...")
    train_dataset, _ = load_and_split()

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=build_lora_config(),
        args=build_training_args(),
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving LoRA adapters to {LORA_ADAPTERS_PATH}...")
    trainer.model.save_pretrained(LORA_ADAPTERS_PATH)
    tokenizer.save_pretrained(LORA_ADAPTERS_PATH)
    print("Training complete.")


if __name__ == "__main__":
    run_training()
