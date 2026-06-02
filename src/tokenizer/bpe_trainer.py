import argparse
import json
import pickle
from collections import Counter
from pathlib import Path
import sys

import tqdm


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
PROJECT_DIR = SRC_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


from data.jsonl_io import read_jsonl_gz
from tokenizer.byte_tokenizer import pretokenize
from tokenizer.bpe_utils import SPECIAL_TOKENS, ensure_special_tokens, merge_pair_in_word


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return Path(__file__).resolve().parents[2] / path


def iter_text(input_path):
    for row in read_jsonl_gz(input_path):
        yield row["text"]


def build_word_counts(texts, max_docs = None):
    word_counts = Counter()
    docs_seen = 0
    with tqdm.tqdm(total = max_docs, desc = "Counting documents", unit = "doc") as progress:
        for i, text in enumerate(texts):
            if max_docs is not None and i >= max_docs:
                break

            for piece in pretokenize(text):
                word_counts[piece] += 1
            docs_seen += 1
            progress.update(1)

    return word_counts, docs_seen


def checkpoint_default_path(output_path):
    output_path = project_path(output_path)
    return output_path.with_suffix(".checkpoint.pkl")


def save_bpe_checkpoint(checkpoint_path, stage, word_counts, docs_seen, vocab = None, merges = None, config = None):
    checkpoint_path = project_path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents = True, exist_ok = True)
    payload = {
        "stage": stage,
        "word_counts": word_counts,
        "docs_seen": docs_seen,
        "vocab": vocab,
        "merges": merges or [],
        "config": config or {},
    }
    with checkpoint_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol = pickle.HIGHEST_PROTOCOL)


def load_bpe_checkpoint(checkpoint_path):
    checkpoint_path = project_path(checkpoint_path)
    with checkpoint_path.open("rb") as handle:
        return pickle.load(handle)


def build_word_counts_resumable(texts, max_docs = None, checkpoint_path = None, checkpoint_interval_docs = 10000, resume_state = None, config = None):
    word_counts = Counter()
    docs_seen = 0
    if resume_state is not None and resume_state.get("stage") == "counting":
        word_counts = resume_state["word_counts"]
        docs_seen = int(resume_state.get("docs_seen", 0))

    total = max_docs
    with tqdm.tqdm(total = total, initial = docs_seen, desc = "Counting documents", unit = "doc") as progress:
        for i, text in enumerate(texts):
            if max_docs is not None and i >= max_docs:
                break
            if i < docs_seen:
                continue

            for piece in pretokenize(text):
                word_counts[piece] += 1
            docs_seen += 1
            progress.update(1)

            if checkpoint_path is not None and checkpoint_interval_docs > 0 and docs_seen % checkpoint_interval_docs == 0:
                save_bpe_checkpoint(
                    checkpoint_path,
                    "counting",
                    word_counts,
                    docs_seen,
                    config = config,
                )

    return word_counts, docs_seen


def get_pair_counts(word_counts):
    pair_counts = Counter()
    for word, count in word_counts.items():
        for left, right in zip(word, word[1:]):
            pair_counts[(left, right)] += count
    return pair_counts


def merge_pair(word_counts, pair):
    new_counts = Counter()
    for word, count in word_counts.items():
        new_counts[merge_pair_in_word(word, pair)] += count

    return new_counts


def train_bpe(word_counts, vocab_size, min_frequency = 2, initial_vocab = None, initial_merges = None, checkpoint_path = None, checkpoint_interval_merges = 50, docs_seen = 0, config = None):
    if vocab_size < len(SPECIAL_TOKENS):
        raise ValueError("vocab_size must be at least %d to include special tokens" % len(SPECIAL_TOKENS))

    if initial_vocab is None:
        vocab = set(SPECIAL_TOKENS)
        for word in word_counts:
            vocab.update(word)
    else:
        vocab = ensure_special_tokens(initial_vocab)

    merges = list(initial_merges or [])
    target_merges = max(0, vocab_size - len(vocab))
    with tqdm.tqdm(total = target_merges, desc = "Learning BPE merges", unit = "merge") as progress:
        while len(vocab) < vocab_size:
            pair_counts = get_pair_counts(word_counts)
            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < min_frequency:
                break

            word_counts = merge_pair(word_counts, best_pair)
            merges.append(best_pair)
            vocab.add(best_pair[0] + best_pair[1])
            progress.set_postfix(best_count = best_count, vocab = len(vocab))
            progress.update(1)

            if checkpoint_path is not None and checkpoint_interval_merges > 0 and len(merges) % checkpoint_interval_merges == 0:
                save_bpe_checkpoint(
                    checkpoint_path,
                    "merging",
                    word_counts,
                    docs_seen,
                    vocab = vocab,
                    merges = merges,
                    config = config,
                )

    ordered_vocab = list(SPECIAL_TOKENS)
    ordered_vocab.extend(sorted(token for token in vocab if token not in SPECIAL_TOKENS))
    return ordered_vocab, merges, word_counts


def save_tokenizer(vocab, merges, output_path):
    output_path = project_path(output_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)

    payload = {
        "type": "byte_level_bpe",
        "vocab": {token: idx for idx, token in enumerate(vocab)},
        "merges": [list(pair) for pair in merges],
        "special_tokens": {
            "pad": "<pad>",
            "bos": "<bos>",
            "eos": "<eos>",
            "unk": "<unk>",
        },
    }

    output_path.write_text(json.dumps(payload, ensure_ascii = False), encoding = "utf-8")


def save_tokenizer_report(report_path, input_path, output_path, vocab, merges, docs_seen, min_frequency):
    report_path = project_path(report_path)
    report_path.parent.mkdir(parents = True, exist_ok = True)
    report = {
        "input_path": str(input_path),
        "output_path": str(project_path(output_path)),
        "documents_seen": docs_seen,
        "vocab_size": len(vocab),
        "num_merges": len(merges),
        "min_frequency": min_frequency,
        "special_tokens": SPECIAL_TOKENS,
    }
    report_path.write_text(json.dumps(report, indent = 2, sort_keys = True), encoding = "utf-8")
    print("Wrote report: %s" % report_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Train a BPE tokenizer on the processed dataset.")
    parser.add_argument("--input-path", type = str, default = "data/processed/fineweb_edu/train.jsonl.gz", help = "Path to the processed training data.")
    parser.add_argument("--output-path", type = str, default = "artifacts/tokenizers/fineweb_edu_bpe_32k/tokenizer.json", help = "Path to write the trained tokenizer JSON.")
    parser.add_argument("--vocab-size", type = int, default = 30_000, help = "Target vocabulary size (including special tokens).")
    parser.add_argument("--min-frequency", type = int, default = 2, help = "Minimum frequency for a pair to be merged.")
    parser.add_argument("--max-docs", type = int, default = None, help = "Optional maximum number of training documents.")
    parser.add_argument("--report-path", type = str, default = "artifacts/tokenizer_report.json", help = "Path for tokenizer report JSON.")
    parser.add_argument("--checkpoint-path", type = str, default = None, help = "Path for resumable tokenizer training state.")
    parser.add_argument("--checkpoint-interval-docs", type = int, default = 10000, help = "Save counting checkpoint every N documents.")
    parser.add_argument("--checkpoint-interval-merges", type = int, default = 50, help = "Save merge checkpoint every N merges.")
    parser.add_argument("--resume", action = "store_true", help = "Resume tokenizer training from checkpoint-path if it exists.")
    args = parser.parse_args()

    input_path = project_path(args.input_path)
    checkpoint_path = project_path(args.checkpoint_path) if args.checkpoint_path is not None else checkpoint_default_path(args.output_path)
    config = {
        "input_path": str(input_path),
        "output_path": str(project_path(args.output_path)),
        "vocab_size": args.vocab_size,
        "min_frequency": args.min_frequency,
        "max_docs": args.max_docs,
    }
    resume_state = None
    if args.resume and checkpoint_path.exists():
        resume_state = load_bpe_checkpoint(checkpoint_path)
        print("Resuming tokenizer training from %s at stage %s" % (checkpoint_path, resume_state.get("stage")))

    if resume_state is not None and resume_state.get("stage") == "complete":
        word_counts = resume_state["word_counts"]
        docs_seen = int(resume_state.get("docs_seen", 0))
        vocab = resume_state["vocab"]
        merges = [tuple(pair) for pair in resume_state.get("merges", [])]
        final_counts = word_counts
        initial_vocab = None
        initial_merges = None
    elif resume_state is not None and resume_state.get("stage") == "merging":
        word_counts = resume_state["word_counts"]
        docs_seen = int(resume_state.get("docs_seen", 0))
        initial_vocab = resume_state.get("vocab")
        initial_merges = [tuple(pair) for pair in resume_state.get("merges", [])]
    else:
        word_counts, docs_seen = build_word_counts_resumable(
            iter_text(input_path),
            max_docs = args.max_docs,
            checkpoint_path = checkpoint_path,
            checkpoint_interval_docs = args.checkpoint_interval_docs,
            resume_state = resume_state,
            config = config,
        )
        save_bpe_checkpoint(checkpoint_path, "merging", word_counts, docs_seen, config = config)
        initial_vocab = None
        initial_merges = None

    if resume_state is None or resume_state.get("stage") != "complete":
        vocab, merges, final_counts = train_bpe(
            word_counts,
            vocab_size = args.vocab_size,
            min_frequency = args.min_frequency,
            initial_vocab = initial_vocab,
            initial_merges = initial_merges,
            checkpoint_path = checkpoint_path,
            checkpoint_interval_merges = args.checkpoint_interval_merges,
            docs_seen = docs_seen,
            config = config,
        )
    save_tokenizer(vocab, merges, args.output_path)
    save_bpe_checkpoint(
        checkpoint_path,
        "complete",
        final_counts,
        docs_seen,
        vocab = vocab,
        merges = merges,
        config = config,
    )
    save_tokenizer_report(
        args.report_path,
        input_path,
        args.output_path,
        vocab,
        merges,
        docs_seen,
        args.min_frequency,
    )

    print(f"Final vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print(f"Tokenizer written to: {project_path(args.output_path)}")
