"""Unit tests for src.preprocess."""

from src.preprocess import clean_text, preprocess, tokenize


def test_clean_lowercases_and_strips_noise():
    assert clean_text("  Python! Developer,   with AWS.  ") == "python developer with aws"


def test_clean_removes_urls():
    assert "http://" not in clean_text("visit http://example.com now")


def test_clean_keeps_plus_and_hash():
    # Skill names like C++ and C# must survive cleaning
    assert clean_text("knows C++ and C#") == "knows c++ and c#"


def test_tokenize_removes_stopwords():
    tokens = tokenize("i am a python developer with experience")
    assert "python" in tokens
    assert "developer" in tokens
    assert not ({"i", "am", "a", "with"} & set(tokens))


def test_preprocess_is_case_insensitive():
    assert "python" in preprocess("PYTHON Developer")


def test_tokenize_empty():
    assert tokenize("") == []
