import argparse
import gzip
import json
from pathlib import Path

import tqdm
from datasets import load_dataset


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parent.parent / path


def download_data(
    dataset_name = "HuggingFaceFW/fineweb-edu",
    config = "sample-10BT",
    split = "train",
    max_docs = 2_000_000,
    docs_per_shard = 100_000,
    output_dir = "data/fineweb_edu_sample_10bt",
    manifest_path = "artifacts/data_download_manifest.json",
):
    dataset = load_dataset(
        dataset_name,
        name = config,
        split = split,
        streaming = True,
    )

    output_dir = project_path(output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)
    manifest_path = project_path(manifest_path)
    manifest_path.parent.mkdir(parents = True, exist_ok = True)

    shard_id = 0
    written = 0
    shard_paths = []
    handle = gzip.open(
        output_dir / f"shard_{shard_id:05d}.jsonl.gz",
        "wt",
        encoding = "utf-8",
    )
    shard_paths.append(str(output_dir / f"shard_{shard_id:05d}.jsonl.gz"))

    try:
        with tqdm.tqdm(total = max_docs, desc = "Downloading docs", unit = "doc") as progress:
            for row in dataset:
                text = (row.get("text") or "").strip()
                if not text:
                    continue

                payload = {
                    "id": row.get("id") or f"fineweb-edu-{written}",
                    "text": text,
                    "source": dataset_name,
                    "config": config,
                }

                handle.write(json.dumps(payload, ensure_ascii = False) + "\n")
                written += 1
                progress.update(1)

                if written >= max_docs:
                    break

                if written % docs_per_shard == 0:
                    handle.close()
                    shard_id += 1
                    handle = gzip.open(
                        output_dir / f"shard_{shard_id:05d}.jsonl.gz",
                        "wt",
                        encoding = "utf-8",
                    )
                    shard_paths.append(str(output_dir / f"shard_{shard_id:05d}.jsonl.gz"))
    finally:
        handle.close()

    manifest = {
        "dataset": dataset_name,
        "config": config,
        "split": split,
        "documents_written": written,
        "docs_per_shard": docs_per_shard,
        "output_dir": str(output_dir),
        "shards": shard_paths,
    }
    manifest_path.write_text(json.dumps(manifest, indent = 2, sort_keys = True), encoding = "utf-8")
    print("Wrote manifest: %s" % manifest_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Download the HuggingFaceFW/fineweb-edu dataset.")
    parser.add_argument("--dataset", type = str, default = "HuggingFaceFW/fineweb-edu", help = "Hugging Face dataset name.")
    parser.add_argument("--config", type = str, default = "sample-10BT", help = "Configuration for the dataset.")
    parser.add_argument("--split", type = str, default = "train", help = "Dataset split.")
    parser.add_argument("--max-docs", type = int, default = 2_000_000, help = "Maximum number of documents to process.")
    parser.add_argument("--docs-per-shard", type = int, default = 100_000, help = "Number of documents per output shard.")
    parser.add_argument("--output-dir", type = str, default = "data/fineweb_edu_sample_10bt", help = "Output directory for the downloaded shards.")
    parser.add_argument("--manifest-path", type = str, default = "artifacts/data_download_manifest.json", help = "Path for download manifest JSON.")
    args = parser.parse_args()

    download_data(
        dataset_name = args.dataset,
        config = args.config,
        split = args.split,
        max_docs = args.max_docs,
        docs_per_shard = args.docs_per_shard,
        output_dir = args.output_dir,
        manifest_path = args.manifest_path,
    )
