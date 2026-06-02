import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import tqdm


PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


from data.jsonl_io import read_jsonl_gz
from data.text_processing import blocking_quality_flags, normalize_text, quality_flags, text_hash


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def split_for_doc(doc_id, val_percent = 1):
    digest = hashlib.md5(doc_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    return "validation" if bucket < val_percent else "train"


def preprocess_data(
    raw_dir = "data/fineweb_edu_sample_10bt",
    processed_dir = "data/processed/fineweb_edu",
    min_chars = 200,
    max_chars = None,
    val_percent = 1,
    remove_urls = True,
    remove_emails = True,
    apply_quality_filters = True,
    report_path = "artifacts/preprocess_report.json",
):
    raw_dir = project_path(raw_dir)
    processed_dir = project_path(processed_dir)
    processed_dir.mkdir(parents = True, exist_ok = True)
    report_path = project_path(report_path)
    report_path.parent.mkdir(parents = True, exist_ok = True)

    seen_hashes = set()
    stats = {
        "train": 0,
        "validation": 0,
        "deduped": 0,
        "filtered": 0,
        "filtered_reasons": {},
        "input_docs": 0,
        "input_shards": 0,
    }
    shards = sorted(raw_dir.glob("*.jsonl.gz"))
    stats["input_shards"] = len(shards)

    train_out = gzip.open(processed_dir / "train.jsonl.gz", "wt", encoding = "utf-8")
    val_out = gzip.open(processed_dir / "validation.jsonl.gz", "wt", encoding = "utf-8")

    try:
        for shard in tqdm.tqdm(shards, desc = "Processing shards", unit = "shard"):
            rows = read_jsonl_gz(shard)
            for row in tqdm.tqdm(rows, desc = shard.name, unit = "doc", leave = False):
                stats["input_docs"] += 1
                text = normalize_text(row["text"], remove_urls = remove_urls, remove_emails = remove_emails)
                filter_reasons = []
                if len(text) < min_chars:
                    filter_reasons.append("short_lt_min_chars")
                if max_chars is not None and len(text) > max_chars:
                    text = text[:max_chars].strip()
                if apply_quality_filters:
                    flags, _ = quality_flags(text, min_chars = min_chars)
                    filter_reasons.extend(blocking_quality_flags(flags))
                filter_reasons = sorted(set(filter_reasons))
                if filter_reasons:
                    stats["filtered"] += 1
                    for reason in filter_reasons:
                        stats["filtered_reasons"][reason] = stats["filtered_reasons"].get(reason, 0) + 1
                    continue

                digest = text_hash(text)
                if digest in seen_hashes:
                    stats["deduped"] += 1
                    continue
                seen_hashes.add(digest)

                split = split_for_doc(str(row["id"]), val_percent = val_percent)
                payload = {"id": row["id"], "text": text}
                target = val_out if split == "validation" else train_out
                target.write(json.dumps(payload, ensure_ascii = False) + "\n")
                stats[split] += 1
    finally:
        train_out.close()
        val_out.close()

    print("Processing complete. Stats:")
    print(json.dumps(stats, indent = 2))
    report = {
        "raw_dir": str(raw_dir),
        "processed_dir": str(processed_dir),
        "apply_quality_filters": apply_quality_filters,
        "max_chars": max_chars,
        "remove_emails": remove_emails,
        "remove_urls": remove_urls,
        "train_path": str(processed_dir / "train.jsonl.gz"),
        "validation_path": str(processed_dir / "validation.jsonl.gz"),
        "min_chars": min_chars,
        "val_percent": val_percent,
        "stats": stats,
    }
    report_path.write_text(json.dumps(report, indent = 2, sort_keys = True), encoding = "utf-8")
    print("Wrote report: %s" % report_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Preprocess downloaded FineWeb-Edu JSONL shards.")
    parser.add_argument("--raw-dir", type = str, default = "data/fineweb_edu_sample_10bt", help = "Directory containing raw .jsonl.gz shards.")
    parser.add_argument("--processed-dir", type = str, default = "data/processed/fineweb_edu", help = "Directory for train/validation outputs.")
    parser.add_argument("--min-chars", type = int, default = 200, help = "Minimum normalized document length in characters.")
    parser.add_argument("--max-chars", type = int, default = None, help = "Optional maximum normalized document length in characters.")
    parser.add_argument("--val-percent", type = int, default = 1, help = "Percent of documents assigned to validation.")
    parser.add_argument("--keep-urls", action = "store_true", help = "Keep URLs instead of removing them during normalization.")
    parser.add_argument("--keep-emails", action = "store_true", help = "Keep emails instead of removing them during normalization.")
    parser.add_argument("--disable-quality-filters", action = "store_true", help = "Only apply length filtering and exact deduplication.")
    parser.add_argument("--report-path", type = str, default = "artifacts/preprocess_report.json", help = "Path for preprocess report JSON.")
    args = parser.parse_args()

    preprocess_data(
        raw_dir = args.raw_dir,
        processed_dir = args.processed_dir,
        min_chars = args.min_chars,
        max_chars = args.max_chars,
        val_percent = args.val_percent,
        remove_urls = not args.keep_urls,
        remove_emails = not args.keep_emails,
        apply_quality_filters = not args.disable_quality_filters,
        report_path = args.report_path,
    )
