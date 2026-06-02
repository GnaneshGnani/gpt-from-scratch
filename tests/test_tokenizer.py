from tokenizer.bpe import ByteLevelBPETokenizer
from tokenizer.bpe_trainer import build_word_counts, save_tokenizer, train_bpe


def test_bpe_encode_decode_round_trip(tmp_path):
    text = "hello world hello"
    word_counts, docs_seen = build_word_counts([text, text], max_docs = None)
    vocab, merges, final_counts = train_bpe(word_counts, vocab_size = 300, min_frequency = 2)
    tokenizer_path = tmp_path / "tokenizer.json"
    save_tokenizer(vocab, merges, tokenizer_path)

    tokenizer = ByteLevelBPETokenizer.from_file(tokenizer_path)
    ids = tokenizer.encode(text)

    assert docs_seen == 2
    assert tokenizer.decode(ids) == text
    assert tokenizer.bos_token_id is not None
    assert tokenizer.eos_token_id is not None


def test_bpe_initial_vocab_keeps_special_tokens():
    word_counts, _ = build_word_counts(["abc abc"], max_docs = None)
    vocab, merges, final_counts = train_bpe(
        word_counts,
        vocab_size = 12,
        min_frequency = 2,
        initial_vocab = ["a", "b", "c"],
    )

    assert vocab[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"]
    assert "<pad>" in vocab
    assert final_counts
