import regex as re


def bytes_to_unicode():
    # GPT-2 style reversible byte-to-unicode mapping.
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}


def byte_encode(text):
    raw_bytes = text.encode("utf-8")
    return [BYTE_ENCODER[byte] for byte in raw_bytes]


def byte_decode(tokens):
    raw_bytes = bytes(BYTE_DECODER[token] for token in tokens)
    return raw_bytes.decode("utf-8", errors = "replace")


PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def pretokenize(text):
    pieces = PATTERN.findall(text)
    return [tuple(byte_encode(piece)) for piece in pieces if piece]
