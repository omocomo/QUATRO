import os
import json
import random
import argparse
from datasets import load_dataset, Dataset


def build_prompt(question: str, starter_code: str = None):
    question = question.strip()
    starter_code = (starter_code or "").strip()

    if starter_code:
        content = (
            "You are given a programming problem.\n"
            "Write a correct Python solution.\n"
            "Return ONLY a single Python code block.\n\n"
            "Format:\n"
            "```python\n"
            "# your code here\n"
            "```\n\n"
            f"Problem:\n{question}\n\n"
            f"Starter Code:\n{starter_code}\n"
        )
    else:
        content = (
            "You are given a programming problem.\n"
            "Write a correct Python solution.\n"
            "Return ONLY a single Python code block.\n\n"
            "Format:\n"
            "```python\n"
            "# your code here\n"
            "```\n\n"
            f"Problem:\n{question}\n"
        )

    return [{"role": "user", "content": content}]


def convert_example(example, split_name: str, idx: int):
    input_output = example.get("input_output", None)

    # 테스트케이스가 없으면 RL reward 계산이 불가능하므로 제외
    if input_output is None or input_output == "":
        return None

    return {
        "data_source": "codeparrot/apps",
        "prompt": build_prompt(
            question=example["question"],
            starter_code=example.get("starter_code", None),
        ),
        "ability": "code",
        "reward_model": {
            "style": "rule",
            # APPS에서는 ground_truth 자리에 test_cases 문자열을 넣어서 재활용
            "ground_truth": input_output,
        },
        "extra_info": {
            "split": split_name,
            "index": idx,
            "difficulty": example.get("difficulty", None),
            "starter_code": example.get("starter_code", None),
            "url": example.get("url", None),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dev_size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading APPS dataset from Hugging Face...")
    train_ds = load_dataset("codeparrot/apps", split="train")
    test_ds = load_dataset("codeparrot/apps", split="test")

    print(f"Raw train size: {len(train_ds)}")
    print(f"Raw test size:  {len(test_ds)}")

    indices = list(range(len(train_ds)))
    random.seed(args.seed)
    random.shuffle(indices)
    dev_indices = set(indices[: args.dev_size])

    train_rows = []
    dev_rows = []

    for i, ex in enumerate(train_ds):
        row = convert_example(ex, "train", i)
        if row is None:
            continue
        if i in dev_indices:
            dev_rows.append(row)
        else:
            train_rows.append(row)

    test_rows = []
    for i, ex in enumerate(test_ds):
        row = convert_example(ex, "test", i)
        if row is None:
            continue
        test_rows.append(row)

    train_path = os.path.join(args.output_dir, "train.parquet")
    dev_path = os.path.join(args.output_dir, "dev.parquet")
    test_path = os.path.join(args.output_dir, "test.parquet")

    Dataset.from_list(train_rows).to_parquet(train_path)
    Dataset.from_list(dev_rows).to_parquet(dev_path)
    Dataset.from_list(test_rows).to_parquet(test_path)

    print(f"Saved train: {train_path} ({len(train_rows)})")
    print(f"Saved dev:   {dev_path} ({len(dev_rows)})")
    print(f"Saved test:  {test_path} ({len(test_rows)})")


if __name__ == "__main__":
    main()