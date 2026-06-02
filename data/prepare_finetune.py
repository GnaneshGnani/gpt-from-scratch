import argparse
import gzip
import json
from pathlib import Path
import sys

import tqdm


PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


from data.text_processing import normalize_text, text_hash
from data.preprocess import split_for_doc


PROMPT_FIELDS = ["prompt", "instruction", "question", "input"]
RESPONSE_FIELDS = ["response", "output", "answer", "completion"]


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def open_text(path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding = "utf-8")
    return path.open("r", encoding = "utf-8")


def read_jsonl(path):
    with open_text(path) as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def first_text(row, fields):
    for field in fields:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def format_finetune_text(row):
    if isinstance(row.get("text"), str) and row["text"].strip():
        return row["text"]

    prompt = first_text(row, PROMPT_FIELDS)
    response = first_text(row, RESPONSE_FIELDS)
    instruction = row.get("instruction", "").strip() if isinstance(row.get("instruction"), str) else ""
    extra_input = row.get("input", "").strip() if isinstance(row.get("input"), str) else ""

    if instruction and extra_input and response:
        return "Instruction:\n%s\n\nInput:\n%s\n\nResponse:\n%s" % (instruction, extra_input, response)
    if prompt and response:
        return "Prompt:\n%s\n\nResponse:\n%s" % (prompt, response)
    return ""


def prepare_finetune_data(
    input_path,
    output_dir = "data/finetune",
    val_percent = 5,
    min_chars = 20,
    max_rows = None,
    report_path = "artifacts/finetune_prepare_report.json",
):
    input_path = project_path(input_path)
    output_dir = project_path(output_dir)
    report_path = project_path(report_path)
    output_dir.mkdir(parents = True, exist_ok = True)
    report_path.parent.mkdir(parents = True, exist_ok = True)

    stats = {
        "input_rows": 0,
        "filtered": 0,
        "deduped": 0,
        "train": 0,
        "validation": 0,
    }
    seen_hashes = set()

    train_path = output_dir / "train.jsonl.gz"
    validation_path = output_dir / "validation.jsonl.gz"
    train_out = gzip.open(train_path, "wt", encoding = "utf-8")
    validation_out = gzip.open(validation_path, "wt", encoding = "utf-8")

    try:
        for index, row in enumerate(tqdm.tqdm(read_jsonl(input_path), desc = "Preparing finetune rows", unit = "row")):
            if max_rows is not None and index >= max_rows:
                break
            stats["input_rows"] += 1
            text = normalize_text(format_finetune_text(row), remove_urls = False, remove_emails = False)
            if len(text) < min_chars:
                stats["filtered"] += 1
                continue

            digest = text_hash(text)
            if digest in seen_hashes:
                stats["deduped"] += 1
                continue
            seen_hashes.add(digest)

            row_id = str(row.get("id", digest))
            split = split_for_doc(row_id, val_percent = val_percent)
            payload = {"id": row_id, "text": text}
            target = validation_out if split == "validation" else train_out
            target.write(json.dumps(payload, ensure_ascii = False) + "\n")
            stats[split] += 1
    finally:
        train_out.close()
        validation_out.close()

    report = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "train_path": str(train_path),
        "validation_path": str(validation_path),
        "val_percent": val_percent,
        "min_chars": min_chars,
        "max_rows": max_rows,
        "stats": stats,
    }
    report_path.write_text(json.dumps(report, indent = 2, sort_keys = True) + "\n", encoding = "utf-8")
    print(json.dumps(report, indent = 2, sort_keys = True))


def parse_args():
    parser = argparse.ArgumentParser(description = "Format a local instruction/text JSONL file for GPT fine-tuning.")
    parser.add_argument("--input-path", type = str, required = True, help = "Local .jsonl or .jsonl.gz source with text or prompt/response fields.")
    parser.add_argument("--output-dir", type = str, default = "data/finetune")
    parser.add_argument("--val-percent", type = int, default = 5)
    parser.add_argument("--min-chars", type = int, default = 20)
    parser.add_argument("--max-rows", type = int, default = None)
    parser.add_argument("--report-path", type = str, default = "artifacts/finetune_prepare_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_finetune_data(
        input_path = args.input_path,
        output_dir = args.output_dir,
        val_percent = args.val_percent,
        min_chars = args.min_chars,
        max_rows = args.max_rows,
        report_path = args.report_path,
    )
