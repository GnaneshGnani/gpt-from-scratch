import hashlib
import html
import re
import unicodedata
from collections import Counter


WORD_PATTERN = re.compile(r"[A-Za-z0-9]+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
CONTROL_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_PATTERN = re.compile(r"[ \t]+")
MANY_NEWLINES_PATTERN = re.compile(r"\n{4,}")

BOILERPLATE_TERMS = [
    "all rights reserved",
    "cookie policy",
    "cookie settings",
    "privacy policy",
    "sign up for our newsletter",
    "subscribe to our newsletter",
    "terms of service",
]

BLOCKING_QUALITY_FLAGS = {
    "duplicate_line_ratio",
    "high_digit_ratio",
    "high_repetition",
    "high_symbol_ratio",
    "low_alpha_ratio",
    "short_lt_min_chars",
}


def normalize_text(text, remove_urls = True, remove_emails = True):
    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = CONTROL_PATTERN.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if remove_urls:
        text = URL_PATTERN.sub(" ", text)
    if remove_emails:
        text = EMAIL_PATTERN.sub(" ", text)

    lines = []
    for line in text.split("\n"):
        line = SPACE_PATTERN.sub(" ", line).strip()
        if is_boilerplate_line(line):
            continue
        if not line:
            lines.append("")
            continue
        lines.append(line)

    text = "\n".join(lines)
    text = MANY_NEWLINES_PATTERN.sub("\n\n\n", text)
    text = SPACE_PATTERN.sub(" ", text)
    return text.strip()


def is_boilerplate_line(line):
    if not line:
        return False
    lower_line = line.lower()
    if len(line) > 220:
        return False
    return any(term in lower_line for term in BOILERPLATE_TERMS)


def normalize_for_hash(text):
    return " ".join(text.lower().split())


def text_hash(text):
    return hashlib.sha1(normalize_for_hash(text).encode("utf-8")).hexdigest()


def stable_u64(value):
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size = 8).digest()
    return int.from_bytes(digest, byteorder = "big", signed = False)


def simhash(text, max_words = 512):
    words = WORD_PATTERN.findall(text.lower())[:max_words]
    if not words:
        return 0
    weights = [0] * 64
    for word in words:
        value = stable_u64(word)
        for bit in range(64):
            if value & (1 << bit):
                weights[bit] += 1
            else:
                weights[bit] -= 1
    result = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            result |= 1 << bit
    return result


def hamming_distance(left, right):
    value = left ^ right
    try:
        return value.bit_count()
    except AttributeError:
        return bin(value).count("1")


def simhash_bands(value):
    return [
        (0, value & 0xffff),
        (1, (value >> 16) & 0xffff),
        (2, (value >> 32) & 0xffff),
        (3, (value >> 48) & 0xffff),
    ]


def quality_flags(text, min_chars = 200):
    length = len(text)
    nonspace = [char for char in text if not char.isspace()]
    nonspace_count = max(len(nonspace), 1)
    alpha_ratio = sum(char.isalpha() for char in nonspace) / nonspace_count
    digit_ratio = sum(char.isdigit() for char in nonspace) / nonspace_count
    symbol_ratio = sum((not char.isalnum()) for char in nonspace) / nonspace_count
    words = WORD_PATTERN.findall(text.lower())
    word_count = len(words)
    most_common_ratio = 0.0
    if words:
        most_common_ratio = Counter(words).most_common(1)[0][1] / len(words)

    lines = [line.strip().lower() for line in text.splitlines() if line.strip()]
    unique_line_ratio = 1.0
    if lines:
        unique_line_ratio = len(set(lines)) / len(lines)

    lower_text = text.lower()
    flags = []
    if length < min_chars:
        flags.append("short_lt_min_chars")
    if alpha_ratio < 0.5:
        flags.append("low_alpha_ratio")
    if digit_ratio > 0.3:
        flags.append("high_digit_ratio")
    if symbol_ratio > 0.35:
        flags.append("high_symbol_ratio")
    if word_count >= 50 and most_common_ratio > 0.18:
        flags.append("high_repetition")
    if len(lines) >= 8 and unique_line_ratio < 0.5:
        flags.append("duplicate_line_ratio")
    if any(term in lower_text for term in BOILERPLATE_TERMS):
        flags.append("boilerplate_signal")

    return flags, {
        "alpha_ratio": alpha_ratio,
        "chars": length,
        "digit_ratio": digit_ratio,
        "most_common_word_ratio": most_common_ratio,
        "symbol_ratio": symbol_ratio,
        "unique_line_ratio": unique_line_ratio,
        "words": word_count,
    }


def blocking_quality_flags(flags):
    return [flag for flag in flags if flag in BLOCKING_QUALITY_FLAGS]
