import json
from pathlib import Path

import numpy as np
import torch


def token_dtype(vocab_size):
    return np.uint16 if int(vocab_size) < 65536 else np.uint32


def metadata_path(path):
    path = Path(path)
    return path.with_suffix(path.suffix + ".meta.json")


def write_token_metadata(path, num_tokens, dtype, tokenizer_vocab_size):
    meta = {
        "num_tokens": int(num_tokens),
        "dtype": dtype.__name__,
        "tokenizer_vocab_size": int(tokenizer_vocab_size),
    }
    metadata_path(path).write_text(json.dumps(meta, indent = 2), encoding = "utf-8")


def read_token_metadata(path):
    meta_path = metadata_path(path)
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding = "utf-8"))


def load_token_memmap(path, vocab_size):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("Token file not found: %s" % path)

    dtype = token_dtype(vocab_size)
    meta = read_token_metadata(path)
    if meta is not None and "num_tokens" in meta:
        return np.memmap(path, dtype = dtype, mode = "r", shape = (int(meta["num_tokens"]),))
    return np.memmap(path, dtype = dtype, mode = "r")


def get_batch(token_array, batch_size, block_size, device, generator = None):
    if len(token_array) <= block_size + 1:
        raise ValueError("Token array has %d tokens, needs more than block_size + 1 (%d)" % (len(token_array), block_size + 1))

    ix = torch.randint(len(token_array) - block_size - 1, (batch_size,), generator = generator)
    x = torch.stack([
        torch.from_numpy(token_array[i : i + block_size].astype(np.int64))
        for i in ix
    ])
    y = torch.stack([
        torch.from_numpy(token_array[i + 1 : i + 1 + block_size].astype(np.int64))
        for i in ix
    ])
    return x.to(device), y.to(device)


def get_packed_batch(token_array, batch_size, block_size, device, generator = None):
    return get_batch(token_array, batch_size, block_size, device, generator = generator)


def packed_data_report(path, vocab_size, block_size):
    token_array = load_token_memmap(path, vocab_size)
    num_tokens = len(token_array)
    return {
        "path": str(path),
        "num_tokens": int(num_tokens),
        "block_size": int(block_size),
        "num_full_blocks": int(num_tokens // int(block_size)),
        "unused_tokens_after_full_blocks": int(num_tokens % int(block_size)),
        "dtype": str(token_array.dtype),
    }
