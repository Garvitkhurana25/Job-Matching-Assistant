"""Unit tests for src.extract."""

from src.extract import extract_skills

# A minimal dictionary for testing (canonical name -> aliases)
DICT = {
    "Python": ["python", "python3"],
    "Machine Learning": ["machine learning", "ml", "deep learning"],
    "C#": ["c#", "csharp"],
    "C++": ["c++", "cpp"],
    "Docker": ["docker"],
    "Java": ["java", "core java"],
}


def test_direct_match():
    assert "Python" in extract_skills("Proficient in Python", DICT)


def test_alias_match():
    assert "Python" in extract_skills("using python3 daily", DICT)
    assert "Machine Learning" in extract_skills("ml engineer", DICT)


def test_synonym_alias_match():
    assert "Machine Learning" in extract_skills("deep learning and neural networks", DICT)


def test_case_insensitive():
    assert "Python" in extract_skills("PYTHON and DOCKER", DICT)


def test_no_false_positive_ml_in_html():
    # "ml" must not match inside "html" (word boundaries)
    assert "Machine Learning" not in extract_skills("i build html pages", DICT)


def test_no_false_positive_c_in_csharp():
    # bare "c" must not match inside "c#" or "c++"
    assert "C" not in extract_skills("write c# and c++ code", {"C": ["c"]})


def test_no_false_positive_prefix():
    # alias must not match as a prefix of a longer word
    assert "Machine Learning" not in extract_skills("mlmodel training", DICT)


def test_empty_text():
    assert extract_skills("", DICT) == set()


def test_spelling_variants_same_skill():
    """T8: 'Python', 'python', 'PYTHON' all map to the same canonical skill."""
    assert extract_skills("python", DICT) == extract_skills("PYTHON", DICT) == {"Python"}
