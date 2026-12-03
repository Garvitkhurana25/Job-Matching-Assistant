from src.experience import experience_status, extract_years, skill_gap


def test_extract_years_basic():
    assert extract_years("Requires 5+ years of experience in Python") == 5


def test_extract_years_range_uses_lower_bound():
    assert extract_years("3-5 years experience with Django") == 3


def test_extract_years_takes_max_and_ignores_unrelated():
    assert extract_years("2 years experience at A, 6 years experience at B") == 6
    assert extract_years("Our company is 10 years old and sells shoes") is None


def test_extract_years_empty():
    assert extract_years("") is None


def test_experience_status():
    assert experience_status(3, 5) == "meets"
    assert experience_status(5, 2) == "below"
    assert experience_status(None, 2) == "unknown"


def test_skill_gap_orders_by_frequency():
    gap = skill_gap([{"a", "b"}, {"b"}, {"b", "c"}], top=2)
    assert gap == [("b", 3), ("a", 1)]
