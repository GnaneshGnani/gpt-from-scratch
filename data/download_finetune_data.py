import argparse
import json
from pathlib import Path

import tqdm
from datasets import load_dataset


PROJECT_DIR = Path(__file__).resolve().parent.parent


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def write_dolly(output_path, max_rows = None):
    output_path = project_path(output_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    dataset = load_dataset("databricks/databricks-dolly-15k", split = "train")
    total = len(dataset) if max_rows is None else min(len(dataset), max_rows)
    with output_path.open("w", encoding = "utf-8") as handle:
        for index, row in enumerate(tqdm.tqdm(dataset, total = total, desc = "Writing fine-tune rows", unit = "row")):
            if max_rows is not None and index >= max_rows:
                break
            payload = {
                "id": "dolly-%05d" % index,
                "instruction": row.get("instruction", ""),
                "input": row.get("context", ""),
                "response": row.get("response", ""),
                "category": row.get("category", ""),
            }
            handle.write(json.dumps(payload, ensure_ascii = False) + "\n")
    print("Wrote %s" % output_path)


def parse_args():
    parser = argparse.ArgumentParser(description = "Download a small instruction fine-tuning JSONL source.")
    parser.add_argument("--output-path", type = str, default = "data/finetune_sources/dolly_15k.jsonl")
    parser.add_argument("--max-rows", type = int, default = None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    write_dolly(args.output_path, max_rows = args.max_rows)
