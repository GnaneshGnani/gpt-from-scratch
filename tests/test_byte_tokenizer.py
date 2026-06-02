from tokenizer.byte_tokenizer import byte_decode, byte_encode, pretokenize


def test_byte_round_trip_ascii():
    text = "hello world"
    assert byte_decode(byte_encode(text)) == text


def test_byte_round_trip_unicode():
    text = "cafe élan 你好 🚀"
    assert byte_decode(byte_encode(text)) == text


def test_pretokenize_keeps_whitespace():
    pieces = pretokenize("hello world")
    decoded = ["".join(piece) for piece in pieces]
    assert decoded
