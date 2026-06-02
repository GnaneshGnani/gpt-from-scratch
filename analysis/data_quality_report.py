import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


from data.jsonl_io import read_jsonl_gz
from data.text_processing import hamming_distance, quality_flags, simhash, simhash_bands, text_hash


def update_numeric_stats(stats, values):
    stats["count"] += 1
    for key, value in values.items():
        stats["sum_%s" % key] += value
        stats["min_%s" % key] = min(stats["min_%s" % key], value)
        stats["max_%s" % key] = max(stats["max_%s" % key], value)


def finalize_numeric_stats(stats):
    result = {"count": stats["count"]}
    count = max(stats["count"], 1)
    for key, value in stats.items():
        if key.startswith("sum_"):
            name = key[4:]
            result["mean_%s" % name] = value / count
        if key.startswith("min_") or key.startswith("max_"):
            result[key] = value
    return result


def empty_numeric_stats():
    keys = ["chars", "words", "alpha_ratio", "digit_ratio", "symbol_ratio", "most_common_word_ratio", "unique_line_ratio"]
    stats = {"count": 0}
    for key in keys:
        stats["sum_%s" % key] = 0.0
        stats["min_%s" % key] = float("inf")
        stats["max_%s" % key] = 0.0
    return stats


def build_validation_indexes(validation_path):
    exact_hashes = set()
    simhash_index = defaultdict(list)
    simhash_values = set()
    quality_counter = Counter()
    numeric_stats = empty_numeric_stats()
    rows = 0
    for row in tqdm(read_jsonl_gz(validation_path), desc = "Indexing validation", unit = "doc"):
        rows += 1
        text = row["text"]
        exact_hashes.add(text_hash(text))
        flags, values = quality_flags(text)
        quality_counter.update(flags)
        update_numeric_stats(numeric_stats, values)
        fingerprint = simhash(text)
        simhash_values.add(fingerprint)
        for band in simhash_bands(fingerprint):
            simhash_index[band].append(fingerprint)
    return {
        "rows": rows,
        "exact_hashes": exact_hashes,
        "simhash_index": simhash_index,
        "simhash_values": simhash_values,
        "quality_counter": quality_counter,
        "numeric_stats": finalize_numeric_stats(numeric_stats),
    }


def scan_train(train_path, validation_indexes, near_hamming_threshold = 3):
    seen_hashes = set()
    seen_simhashes = set()
    duplicate_examples = []
    quality_counter = Counter()
    numeric_stats = empty_numeric_stats()
    exact_train_duplicates = 0
    simhash_exact_duplicates = 0
    exact_validation_contamination = 0
    near_validation_contamination = 0
    rows = 0
    for row in tqdm(read_jsonl_gz(train_path), desc = "Scanning train", unit = "doc"):
        rows += 1
        text = row["text"]
        digest = text_hash(text)
        if digest in seen_hashes:
            exact_train_duplicates += 1
            if len(duplicate_examples) < 5:
                duplicate_examples.append({"id": row.get("id"), "text_prefix": text[:240]})
        seen_hashes.add(digest)
        if digest in validation_indexes["exact_hashes"]:
            exact_validation_contamination += 1
        flags, values = quality_flags(text)
        quality_counter.update(flags)
        update_numeric_stats(numeric_stats, values)
        fingerprint = simhash(text)
        if fingerprint in seen_simhashes:
            simhash_exact_duplicates += 1
        seen_simhashes.add(fingerprint)
        candidates = set()
        for band in simhash_bands(fingerprint):
            candidates.update(validation_indexes["simhash_index"].get(band, []))
        if any(hamming_distance(fingerprint, candidate) <= near_hamming_threshold for candidate in candidates):
            near_validation_contamination += 1
    return {
        "rows": rows,
        "exact_train_duplicates": exact_train_duplicates,
        "simhash_exact_train_duplicates": simhash_exact_duplicates,
        "exact_validation_contamination": exact_validation_contamination,
        "near_validation_contamination": near_validation_contamination,
        "near_hamming_threshold": near_hamming_threshold,
        "quality_counter": quality_counter,
        "numeric_stats": finalize_numeric_stats(numeric_stats),
        "duplicate_examples": duplicate_examples,
    }


def counter_to_dict(counter):
    return {key: counter[key] for key in sorted(counter)}


def percent(count, total):
    if total == 0:
        return 0.0
    return count / total


def write_report(output_dir, report):
    output_dir.mkdir(parents = True, exist_ok = True)
    json_report = dict(report)
    json_report["train"]["quality_counter"] = counter_to_dict(report["train"]["quality_counter"])
    json_report["validation"]["quality_counter"] = counter_to_dict(report["validation"]["quality_counter"])
    with (output_dir / "data_quality_summary.json").open("w", encoding = "utf-8") as handle:
        json.dump(json_report, handle, indent = 2, sort_keys = True)
        handle.write("\n")
    train_rows = report["train"]["rows"]
    val_rows = report["validation"]["rows"]
    lines = [
        "# GPT Data Quality Report",
        "",
        "This report scans the full processed FineWeb-Edu train and validation gzip files.",
        "",
        "## Split Counts",
        "",
        "| split | rows | mean chars | mean words |",
        "| --- | --- | --- | --- |",
        "| train | %d | %.1f | %.1f |" % (train_rows, report["train"]["numeric_stats"]["mean_chars"], report["train"]["numeric_stats"]["mean_words"]),
        "| validation | %d | %.1f | %.1f |" % (val_rows, report["validation"]["numeric_stats"]["mean_chars"], report["validation"]["numeric_stats"]["mean_words"]),
        "",
        "## Duplicate And Contamination Signals",
        "",
        "| signal | count | rate |",
        "| --- | --- | --- |",
        "| exact train duplicates after preprocessing | %d | %.4f%% |" % (report["train"]["exact_train_duplicates"], 100.0 * percent(report["train"]["exact_train_duplicates"], train_rows)),
        "| exact train-validation contamination | %d | %.4f%% |" % (report["train"]["exact_validation_contamination"], 100.0 * percent(report["train"]["exact_validation_contamination"], train_rows)),
        "| approximate SimHash train-validation near matches | %d | %.4f%% |" % (report["train"]["near_validation_contamination"], 100.0 * percent(report["train"]["near_validation_contamination"], train_rows)),
        "| exact SimHash train duplicates | %d | %.4f%% |" % (report["train"]["simhash_exact_train_duplicates"], 100.0 * percent(report["train"]["simhash_exact_train_duplicates"], train_rows)),
        "",
        "## Quality Flags",
        "",
        "| flag | train count | validation count |",
        "| --- | --- | --- |",
    ]
    flags = sorted(set(report["train"]["quality_counter"]) | set(report["validation"]["quality_counter"]))
    for flag in flags:
        train_count = report["train"]["quality_counter"].get(flag, 0)
        validation_count = report["validation"]["quality_counter"].get(flag, 0)
        lines.append("| %s | %d | %d |" % (flag, train_count, validation_count))
    lines.extend([
        "",
        "## Read",
        "",
        "- The preprocessing output is already length-filtered and exact-deduplicated; exact duplicate counts here verify the final files.",
        "- SimHash near-match counts are approximate contamination signals, not proof of semantic duplicates.",
        "- The next expensive ablation would be to train the same small GPT config on a stricter filtered output and compare validation loss.",
    ])
    (output_dir / "data_quality_report.md").write_text("\n".join(lines) + "\n", encoding = "utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-path", default = "/fs/nexus-scratch/gnanesh/gpt/data/processed/fineweb_edu/train.jsonl.gz")
    parser.add_argument("--validation-path", default = "/fs/nexus-scratch/gnanesh/gpt/data/processed/fineweb_edu/validation.jsonl.gz")
    parser.add_argument("--output-dir", default = "/fs/nexus-scratch/gnanesh/gpt/reports/data_quality")
    parser.add_argument("--near-hamming-threshold", type = int, default = 3)
    args = parser.parse_args()
    validation_indexes = build_validation_indexes(Path(args.validation_path))
    train_report = scan_train(Path(args.train_path), validation_indexes, near_hamming_threshold = args.near_hamming_threshold)
    report = {
        "train_path": args.train_path,
        "validation_path": args.validation_path,
        "simhash_max_words": 512,
        "validation": {
            "rows": validation_indexes["rows"],
            "quality_counter": validation_indexes["quality_counter"],
            "numeric_stats": validation_indexes["numeric_stats"],
        },
        "train": train_report,
    }
    write_report(Path(args.output_dir), report)


if __name__ == "__main__":
    main()
