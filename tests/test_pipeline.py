"""Integration tests running the full pipeline on the bundled sample data."""

import pytest

from src.config import SAMPLE_JOBS_DIR, SAMPLE_RESUMES_DIR
from src.input_loader import load_jobs, load_resumes
from src.models import Candidate, Job
from src.preprocess import get_nlp
from src.scorer import match_job


def test_sample_data_loaded():
    jobs = load_jobs(SAMPLE_JOBS_DIR)
    resumes = load_resumes(SAMPLE_RESUMES_DIR)
    assert len(jobs) >= 8
    assert len(resumes) >= 10


def test_data_scientist_job_ranks_relevant_candidates_high():
    """End-to-end: the dedicated data scientist ranks near the top of the
    data-scientist JD, and the chef/accountant rank near the bottom."""
    jobs = load_jobs(SAMPLE_JOBS_DIR)
    resumes = load_resumes(SAMPLE_RESUMES_DIR)
    ds_job = next(j for j in jobs if j.id == "data_scientist")

    results = match_job(ds_job, resumes, top_k=None, use_semantic=False)
    ranked_ids = [r.candidate_id for r in results]

    assert ranked_ids.index("amit_data_scientist") <= 3
    assert ranked_ids.index("chef_michael_cuisine") >= len(ranked_ids) - 2
    assert ranked_ids.index("accountant_susan_finance") >= len(ranked_ids) - 3


def test_every_result_has_explanation():
    jobs = load_jobs(SAMPLE_JOBS_DIR)
    resumes = load_resumes(SAMPLE_RESUMES_DIR)
    results = match_job(jobs[0], resumes, top_k=None)
    assert all(r.explanation for r in results)


def test_empty_input_does_not_crash():
    job = Job(id="e", title="Empty", description="", required_skills=set())
    cand = Candidate(id="c1", name="x", resume_text="", skills=set())
    results = match_job(job, [cand], top_k=None)
    assert len(results) == 1


@pytest.mark.skipif(
    get_nlp() is None or get_nlp().vocab.vectors_length == 0,
    reason="spaCy word vectors not available",
)
def test_synonym_phrasing_captured_by_semantic():
    """T3: JD says 'machine learning', resume says 'deep learning' & 'ML'.
    The semantic component should still detect the match."""
    job = Job(id="j", title="t", description="machine learning engineer", required_skills=set())
    cand = Candidate(
        id="c1", name="x", resume_text="deep learning and ml experience", skills=set()
    )
    on = match_job(job, [cand], top_k=None, use_semantic=True)[0]
    off = match_job(job, [cand], top_k=None, use_semantic=False)[0]
    assert on.semantic > 0.5
    assert on.semantic > off.semantic
