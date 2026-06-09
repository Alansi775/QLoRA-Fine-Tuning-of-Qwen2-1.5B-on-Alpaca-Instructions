from datasets import load_dataset
from config import DATASET_ID, DATASET_SAMPLES, EVAL_SPLIT_RATIO, DATASET_SEED


def _format_example(example):
    """Convert an Alpaca record to the ### Instruction / ### Response format."""
    if example["input"]:
        text = (
            f"### Instruction: {example['instruction']}\n"
            f"### Input: {example['input']}\n"
            f"### Response: {example['output']}"
        )
    else:
        text = (
            f"### Instruction: {example['instruction']}\n"
            f"### Response: {example['output']}"
        )
    return {"text": text}


def load_and_split():
    """Load the Alpaca dataset, format it, and return train/eval splits."""
    raw = load_dataset(DATASET_ID, split=f"train[:{DATASET_SAMPLES}]")
    splits = raw.train_test_split(test_size=EVAL_SPLIT_RATIO, seed=DATASET_SEED)

    remove_cols = ["instruction", "input", "output"]
    train_dataset = splits["train"].map(_format_example, remove_columns=remove_cols)
    eval_dataset = splits["test"].map(_format_example, remove_columns=remove_cols)

    print(f"Train samples : {len(train_dataset)}")
    print(f"Eval  samples : {len(eval_dataset)}")
    print(f"\nSample:\n{train_dataset[0]['text']}")
    return train_dataset, eval_dataset
