import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from config import MODEL_ID, BNB_CONFIG, CHECKPOINT_PATH, FINAL_MERGED_PATH


def merge_and_save(checkpoint_path=CHECKPOINT_PATH, output_path=FINAL_MERGED_PATH):
    """Load base model + LoRA checkpoint, merge weights, and save the full model."""
    print("Loading base model in 4-bit...")
    bnb_config = BitsAndBytesConfig(**BNB_CONFIG)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Applying LoRA checkpoint: {checkpoint_path}")
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model = model.merge_and_unload()
    print("Merge complete.")

    print(f"Saving merged model to: {output_path}")
    model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    print("Saved successfully.")


if __name__ == "__main__":
    merge_and_save()
