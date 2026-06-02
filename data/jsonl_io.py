import gzip
import json


def read_jsonl_gz(path):
    with gzip.open(path, "rt", encoding = "utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
