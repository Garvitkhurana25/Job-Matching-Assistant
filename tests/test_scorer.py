"""Unit tests for src.scorer."""

import pytest

from src.models import Candidate, Job
from src.scorer import match_job, skill_coverage


def _job(required, description=""):
    return Job(id="j1", title="Test job", description=description, required_skills=set(required))


def _candidate(cid, skills, text=""):
    return Candidate(id=cid, name=cid, resume_text=text, skills=set(skills))


def test_skill_coverage_full():
    assert skill_coverage({"a", "b", "c"}, {"a", "b", "c"}) == pytest.approx(1.0)


def test_skill_coverage_partial():
    assert skill_coverage({"a", "b", "c"}, {"a", "b"}) == pytest.approx(2 / 3)


def test_skill_coverage_empty_required():
    assert skill_coverage(set(), {"a"}) == 0.0


def test_skill_coverage_none():
    assert skill_coverage({"a", "b"}, {"z"}) == 0.0


def test_perfect_match_ranks_first():
    """T1: a candidate with exactly the required skills outranks an unrelated one."""
    job = _job(["python", "docker", "sql"])
    good = _candidate("good", ["python", "docker", "sql"], "python docker sql developer")
    bad = _candidate("bad", [], "i cook food and bake bread in the kitchen")
    results = match_job(job, [good, bad], top_k=None, use_semantic=False)
    assert results[0].candidate_id == "good"
    assert results[1].candidate_id == "bad"


def test_missing_skill_lowers_score():
    """T2: missing one required skill lowers the match score."""
    job = _job(["python", "docker", "sql", "aws", "git"])
    full = _candidate("full", ["python", "docker", "sql", "aws", "git"], "python docker sql aws git")
    partial = _candidate("part", ["python", "docker", "sql", "aws"], "python docker sql aws")
    results = match_job(job, [full, partial], top_k=None, use_semantic=False)
    assert results[0].candidate_id == "full"
    assert results[1].candidate_id == "part"
    assert results[0].skill > results[1].skill


def test_irrelevant_candidate_last():
    """T6: an irrelevant candidate (chef) scores near zero and ranks last."""
    job = _job(["python", "machine learning"], "python machine learning engineer")
    dev = _candidate("dev", ["python", "machine learning"], "python machine learning tensorflow")
    chef = _candidate("chef", [], "gourmet cooking pastry kitchen baking")
    results = match_job(job, [dev, chef], top_k=None, use_semantic=False)
    assert results[-1].candidate_id == "chef"
    assert results[-1].overall < results[0].overall
    assert results[-1].overall < 0.1


def test_weight_combination():
    """overall = 0.5*keyword + 0.5*skill when only those weights are set."""
    job = _job(["python"], "python developer")
    cand = _candidate("c1", ["python"], "python developer")
    results = match_job(job, [cand], top_k=None, use_semantic=False,
                        weights={"keyword": 0.5, "semantic": 0.0, "skill": 0.5})
    expected = 0.5 * results[0].keyword + 0.5 * results[0].skill
    assert results[0].overall == pytest.approx(expected)


def test_empty_inputs_no_crash():
    """T4: empty JD and resume must not crash."""
    job = Job(id="e", title="Empty", description="", required_skills=set())
    cand = Candidate(id="c1", name="x", resume_text="", skills=set())
    results = match_job(job, [cand], top_k=None, use_semantic=False)
    assert len(results) == 1
    assert results[0].overall == 0.0
