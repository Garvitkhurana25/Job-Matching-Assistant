"""Unit tests for src.ranker."""

from src.models import MatchResult
from src.ranker import build_explanation, percentile_rank, rank


def _r(cid, overall):
    return MatchResult(candidate_id=cid, job_id="j", overall=overall)


def test_rank_orders_descending():
    results = [_r("a", 0.2), _r("b", 0.9), _r("c", 0.5)]
    ordered = rank(results)
    assert [r.candidate_id for r in ordered] == ["b", "c", "a"]
    assert [r.rank for r in ordered] == [1, 2, 3]


def test_top_k_cuts_results():
    results = [_r(str(i), i / 10) for i in range(10)]
    assert len(rank(results, top_k=3)) == 3


def test_top_k_none_returns_all():
    results = [_r(str(i), i / 10) for i in range(10)]
    assert len(rank(results, top_k=None)) == 10


def test_explanation_contains_skills():
    r = MatchResult(
        candidate_id="c", job_id="j", overall=0.6,
        matched_skills={"python"}, missing_skills={"docker"},
    )
    out = rank([r])[0]
    assert "python" in out.explanation
    assert "docker" in out.explanation


def test_explanation_no_skills():
    out = rank([MatchResult(candidate_id="c", job_id="j", overall=0.1)])[0]
    assert "none" in out.explanation


def test_percentile_rank_best_is_100():
    scores = [0.2, 0.9, 0.5]
    p = percentile_rank(scores)
    assert p == [0.0, 100.0, 50.0]


def test_percentile_rank_empty():
    assert percentile_rank([]) == []
