import argparse
import json
from pathlib import Path
import sys

import numpy as np
import tqdm

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


from data.jsonl_io import read_jsonl_gz
from data_tokens import token_dtype, write_token_metadata
from tokenizer.bpe import ByteLevelBPETokenizer


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def iter_token_ids(path, tokenizer):
    for row in read_jsonl_gz(path):
        ids = tokenizer.encode(row["text"], add_special_tokens = True)
        for token_id in ids:
            yield token_id


def write_tokens(input_jsonl, output_bin, tokenizer, max_tokens, desc):
    dtype = token_dtype(tokenizer.vocab_size)
    input_jsonl = project_path(input_jsonl)
    output_bin = project_path(output_bin)
    output_bin.parent.mkdir(parents = True, exist_ok = True)

    output = np.memmap(output_bin, dtype = dtype, mode = "w+", shape = (max_tokens,))
    count = 0
    progress_chunk = 8192
    pending_progress = 0
    with tqdm.tqdm(total = max_tokens, desc = desc, unit = "tok") as progress:
        for token_id in iter_token_ids(input_jsonl, tokenizer):
            if count >= max_tokens:
                break
            output[count] = token_id
            count += 1
            pending_progress += 1
            if pending_progress >= progress_chunk:
                progress.update(pending_progress)
                pending_progress = 0
        if pending_progress:
            progress.update(pending_progress)

    output.flush()
    del output
    with output_bin.open("ab") as handle:
        handle.truncate(count * np.dtype(dtype).itemsize)
    write_token_metadata(output_bin, count, dtype, tokenizer.vocab_size)
    return count


def save_tokenization_report(report_path, args, train_tokens, val_tokens):
    report_path = project_path(report_path)
    report_path.parent.mkdir(parents = True, exist_ok = True)
    report = {
        "tokenizer_path": str(project_path(args.tokenizer_path)),
        "train_input": str(project_path(args.train_input)),
        "validation_input": str(project_path(args.val_input)),
        "train_output": str(project_path(args.train_output)),
        "validation_output": str(project_path(args.val_output)),
        "train_tokens": train_tokens,
        "validation_tokens": val_tokens,
        "max_train_tokens": args.max_train_tokens,
        "max_val_tokens": args.max_val_tokens,
    }
    report_path.write_text(json.dumps(report, indent = 2, sort_keys = True), encoding = "utf-8")
    print("Wrote report: %s" % report_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Tokenize processed JSONL data into binary token arrays.")
    parser.add_argument("--tokenizer-path", type = str, default = "artifacts/tokenizers/fineweb_edu_bpe_32k/tokenizer.json")
    parser.add_argument("--train-input", type = str, default = "data/processed/fineweb_edu/train.jsonl.gz")
    parser.add_argument("--val-input", type = str, default = "data/processed/fineweb_edu/validation.jsonl.gz")
    parser.add_argument("--train-output", type = str, default = "data/tokens/fineweb_edu_train.bin")
    parser.add_argument("--val-output", type = str, default = "data/tokens/fineweb_edu_val.bin")
    parser.add_argument("--max-train-tokens", type = int, default = 1_000_000_000)
    parser.add_argument("--max-val-tokens", type = int, default = 20_000_000)
    parser.add_argument("--report-path", type = str, default = "artifacts/tokenization_report.json")
    args = parser.parse_args()

    tokenizer = ByteLevelBPETokenizer.from_file(project_path(args.tokenizer_path))

    train_tokens = write_tokens(
        args.train_input,
        args.train_output,
        tokenizer,
        max_tokens = args.max_train_tokens,
        desc = "Tokenizing train",
    )
    val_tokens = write_tokens(
        args.val_input,
        args.val_output,
        tokenizer,
        max_tokens = args.max_val_tokens,
        desc = "Tokenizing validation",
    )

    print(f"Train tokens written: {train_tokens}")
    print(f"Validation tokens written: {val_tokens}")
    save_tokenization_report(args.report_path, args, train_tokens, val_tokens)
