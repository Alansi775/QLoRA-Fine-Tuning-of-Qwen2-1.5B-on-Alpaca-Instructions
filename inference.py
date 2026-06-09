import torch
from config import FINAL_MERGED_PATH, INFERENCE_MAX_NEW_TOKENS, INFERENCE_TEMPERATURE
from model_utils import load_merged_model

_model = None
_tokenizer = None
_device = None


def _load_if_needed():
    global _model, _tokenizer, _device
    if _model is None:
        print(f"Loading model from {FINAL_MERGED_PATH}...")
        _model, _tokenizer = load_merged_model(FINAL_MERGED_PATH)
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Model ready.")


def generate(prompt: str, max_new_tokens: int = INFERENCE_MAX_NEW_TOKENS) -> str:
    _load_if_needed()

    messages = [{"role": "user", "content": prompt}]
    text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tokenizer([text], return_tensors="pt").to(_device)

    output_ids = _model.generate(
        inputs.input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=INFERENCE_TEMPERATURE,
        pad_token_id=_tokenizer.eos_token_id,
    )

    raw = _tokenizer.decode(output_ids[0], skip_special_tokens=True)

    marker = "<|im_start|>assistant"
    response = raw.split(marker)[-1].strip() if marker in raw else raw.strip()

    for noise in ["system\nYou are a helpful assistant.", "user", "assistant"]:
        response = response.replace(noise, "").strip()
    for line in prompt.split("\n"):
        response = response.replace(line.strip(), "").strip()

    return response


if __name__ == "__main__":
    prompt = (
        "As a large language model under continuous development, write a single motivational message. "
        "Output it in five languages: Arabic, English, Turkish, Chinese, and French. "
        "One line per language. No numbering, no extra text."
    )
    print(generate(prompt))
