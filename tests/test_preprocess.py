from data.preprocess import normalize_text, split_for_doc
from data.text_processing import blocking_quality_flags, quality_flags


def test_normalize_text_collapses_spaces_and_newlines():
    text = " hello\t\tworld\r\n\r\n\r\n\r\nagain "
    assert normalize_text(text) == "hello world\n\n\nagain"


def test_split_is_stable():
    assert split_for_doc("doc-1") == split_for_doc("doc-1")


def test_quality_flags_block_repeated_low_quality_text():
    text = "spam " * 80
    flags, values = quality_flags(text, min_chars = 20)

    assert "high_repetition" in blocking_quality_flags(flags)
    assert values["words"] == 80
