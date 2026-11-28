import pytest

from researchmate.config import corpus_dir


def test_valid_corpus():
    assert corpus_dir("public", "raw").name == "raw"


def test_invalid_corpus():
    with pytest.raises(ValueError):
        corpus_dir("oops")


def test_invalid_sub():
    with pytest.raises(ValueError):
        corpus_dir("public", "nope")
