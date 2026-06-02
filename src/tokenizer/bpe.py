import json
from pathlib import Path


from tokenizer.byte_tokenizer import byte_decode, pretokenize
from tokenizer.bpe_utils import SPECIAL_TOKENS, merge_pair_in_word


class ByteLevelBPETokenizer:
    def __init__(self, vocab, merges, special_tokens = None):
        self.vocab = vocab
        self.id_to_token = {idx: token for token, idx in vocab.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
        if special_tokens is None:
            special_tokens = SPECIAL_TOKENS
        elif isinstance(special_tokens, dict):
            special_tokens = special_tokens.values()
        self.special_tokens = set(special_tokens)

    @property
    def vocab_size(self):
        return len(self.vocab)

    @property
    def pad_token_id(self):
        return self.vocab["<pad>"]

    @property
    def bos_token_id(self):
        return self.vocab["<bos>"]

    @property
    def eos_token_id(self):
        return self.vocab["<eos>"]

    @property
    def unk_token_id(self):
        return self.vocab["<unk>"]

    @classmethod
    def from_file(cls, path):
        payload = json.loads(Path(path).read_text(encoding = "utf-8"))
        merges = [tuple(pair) for pair in payload["merges"]]
        return cls(
            vocab = payload["vocab"],
            merges = merges,
            special_tokens = payload.get("special_tokens"),
        )

    def encode_piece(self, piece):
        tokens = list(piece)
        while len(tokens) >= 2:
            pairs = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
            ranked = [(self.merge_ranks.get(pair, float("inf")), pair) for pair in pairs]
            best_rank, best_pair = min(ranked, key = lambda x: x[0])
            if best_rank == float("inf"):
                break
            tokens = list(merge_pair_in_word(tuple(tokens), best_pair))
        return tokens

    def encode(self, text, add_special_tokens = True):
        ids = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
        for piece in pretokenize(text):
            for token in self.encode_piece(piece):
                ids.append(self.vocab.get(token, self.unk_token_id))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids, skip_special_tokens = True):
        tokens = []
        for idx in ids:
            token = self.id_to_token[int(idx)]
            if skip_special_tokens and token in self.special_tokens:
                continue
            tokens.extend(list(token))
        return byte_decode(tokens)
