import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


from data.jsonl_io import read_jsonl_gz
from data.text_processing import blocking_quality_flags, hamming_distance, quality_flags, simhash, simhash_bands, text_hash


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def build_validation_index(validation_path):
    exact_hashes = set()
    simhash_index = defaultdict(list)
    rows = 0
    for row in tqdm(read_jsonl_gz(validation_path), desc = "Indexing validation", unit = "doc"):
        rows += 1
        text = row["text"]
        exact_hashes.add(text_hash(text))
        fingerprint = simhash(text)
        for band in simhash_bands(fingerprint):
            simhash_index[band].append(fingerprint)
    return {
        "exact_hashes": exact_hashes,
        "rows": rows,
        "simhash_index": simhash_index,
    }


def near_validation_match(fingerprint, simhash_index, near_hamming_threshold):
    candidates = set()
    for band in simhash_bands(fingerprint):
        candidates.update(simhash_index.get(band, []))
    return any(hamming_distance(fingerprint, candidate) <= near_hamming_threshold for candidate in candidates)


def write_filtered_train(args):
    train_path = project_path(args.train_path)
    validation_path = project_path(args.validation_path)
    output_path = project_path(args.output_train_path)
    report_path = project_path(args.report_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    report_path.parent.mkdir(parents = True, exist_ok = True)

    validation_index = build_validation_index(validation_path)
    seen_hashes = set()
    counters = Counter()
    reason_counters = Counter()
    duplicate_examples = []
    with gzip.open(output_path, "wt", encoding = "utf-8") as output_handle:
        for row in tqdm(read_jsonl_gz(train_path), total = args.total_train_rows, desc = "Filtering train", unit = "doc"):
            counters["rows_seen"] += 1
            text = row["text"]
            digest = text_hash(text)
            fingerprint = simhash(text)
            reasons = []
            flags, _ = quality_flags(text)
            reasons.extend("quality:%s" % flag for flag in blocking_quality_flags(flags))
            if digest in seen_hashes:
                reasons.append("exact_train_duplicate")
                if len(duplicate_examples) < 5:
                    duplicate_examples.append({"id": row.get("id"), "text_prefix": text[:240]})
            if digest in validation_index["exact_hashes"]:
                reasons.append("exact_validation_match")
            if near_validation_match(fingerprint, validation_index["simhash_index"], args.near_hamming_threshold):
                reasons.append("near_validation_match")
            seen_hashes.add(digest)
            if reasons:
                counters["rows_skipped"] += 1
                reason_counters.update(reasons)
                continue
            counters["rows_written"] += 1
            output_handle.write(json.dumps(row, ensure_ascii = False) + "\n")
    report = {
        "duplicate_examples": duplicate_examples,
        "near_hamming_threshold": args.near_hamming_threshold,
        "output_train_path": str(output_path),
        "reason_counters": dict(sorted(reason_counters.items())),
        "train_path": str(train_path),
        "validation_path": str(validation_path),
        "validation_rows": validation_index["rows"],
        **dict(counters),
    }
    report_path.write_text(json.dumps(report, indent = 2, sort_keys = True) + "\n", encoding = "utf-8")
    print(json.dumps(report, indent = 2, sort_keys = True))


def build_arg_parser():
    parser = argparse.ArgumentParser(description = "Create a stricter FineWeb-Edu training split for quality ablation.")
    parser.add_argument("--train-path", default = "data/processed/fineweb_edu/train.jsonl.gz")
    parser.add_argument("--validation-path", default = "data/processed/fineweb_edu/validation.jsonl.gz")
    parser.add_argument("--output-train-path", default = "data/processed/fineweb_edu_quality/train.jsonl.gz")
    parser.add_argument("--report-path", default = "artifacts/quality_filter_report.json")
    parser.add_argument("--near-hamming-threshold", type = int, default = 3)
    parser.add_argument("--total-train-rows", type = int, default = 1964883)
    return parser


def main():
    args = build_arg_parser().parse_args()
    write_filtered_train(args)


if __name__ == "__main__":
    main()
