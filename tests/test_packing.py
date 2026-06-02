import json

import numpy as np

from data_tokens import get_batch, load_token_memmap, write_token_metadata


def test_token_memmap_metadata_and_batch(tmp_path):
    path = tmp_path / "tokens.bin"
    tokens = np.arange(128, dtype = np.uint16)
    tokens.tofile(path)
    write_token_metadata(path, len(tokens), np.uint16, 100)

    loaded = load_token_memmap(path, vocab_size = 100)
    x, y = get_batch(loaded, batch_size = 4, block_size = 8, device = "cpu")

    assert len(loaded) == 128
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)
    assert json.loads((tmp_path / "tokens.bin.meta.json").read_text(encoding = "utf-8"))["num_tokens"] == 128
