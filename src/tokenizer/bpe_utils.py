SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def ensure_special_tokens(vocab):
    tokens = set(SPECIAL_TOKENS)
    tokens.update(vocab)
    return tokens


def merge_pair_in_word(word, pair):
    i = 0
    merged = []

    while i < len(word):
        if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
            merged.append(word[i] + word[i + 1])
            i += 2
        else:
            merged.append(word[i])
            i += 1

    return tuple(merged)
