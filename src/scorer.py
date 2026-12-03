"""Stages 4-5: Matching and scoring candidates against a job description.

The final score combines three explainable components:
    overall = w1 * keyword + w2 * semantic + w3 * skill
with default weights 0.3 / 0.3 / 0.4 (see config.DEFAULT_WEIGHTS).
"""

from .config import DEFAULT_WEIGHTS
from .embed import cosine_dense, cosine_tfidf, doc_vectors_spacy, vectorize
from .extract import extract_skills, load_dictionary
from .models import Candidate, Job, MatchResult
from .preprocess import clean_text, preprocess_joined
from .ranker import rank


def skill_coverage(required: set, candidate_skills: set) -> float:
    """Fraction of required skills the candidate possesses (0.0 - 1.0)."""
    if not required:
        return 0.0
    return len(required & candidate_skills) / len(required)


def renormalize(weights: dict, active: list) -> dict:
    """Renormalize weights over the *active* scoring components.

    E.g. if semantic is unavailable, its weight is redistributed over the
    remaining components so the total stays 1.
    """
    total = sum(weights.get(c, 0.0) for c in active)
    if total <= 0:
        return {c: 1.0 / len(active) for c in active}
    return {c: weights.get(c, 0.0) / total for c in active}


def match_job(
    job: Job,
    candidates: list,
    weights: dict = None,
    top_k: int = None,
    use_semantic: bool = True,
    dictionary: dict = None,
) -> list:
    """Rank *candidates* against one job description.

    Skills are extracted from the job/resume text when they have not already
    been set on the object. ``top_k=None`` returns every result (no cutoff).

    Preprocessing and word-vector computation are memoized per document
    (see preprocess_joined and embed.doc_vector), so matching the same pool
    against many jobs only processes each resume once.

    Returns ``MatchResult`` objects sorted best-first.
    """
    weights = dict(weights) if weights else dict(DEFAULT_WEIGHTS)
    dictionary = dictionary or load_dictionary()

    # 1. Extract skills where not already provided
    if not job.required_skills:
        job.required_skills = extract_skills(job.description, dictionary)
    for cand in candidates:
        if not cand.skills:
            cand.skills = extract_skills(cand.resume_text, dictionary)

    # 2. Keyword representation — TF-IDF over the whole comparison set
    joined_docs = [preprocess_joined(job.description)] + [
        preprocess_joined(c.resume_text) for c in candidates
    ]
    try:
        matrix, _ = vectorize(joined_docs)
    except ValueError:  # empty vocabulary (all documents empty)
        matrix = None

    # 3. Semantic representation (optional). Each document's vector is
    #    memoized (embed.doc_vector), so this is free on repeat matches.
    sem_vecs = None
    if use_semantic:
        sem_docs = [clean_text(job.description)] + [
            clean_text(c.resume_text) for c in candidates
        ]
        sem_vecs = doc_vectors_spacy(sem_docs)

    active = ["keyword", "skill"] + (["semantic"] if sem_vecs is not None else [])
    w = renormalize(weights, active)

    # 4. Score each candidate
    results = []
    for i, cand in enumerate(candidates):
        kw = 0.0
        if matrix is not None:
            kw = cosine_tfidf(matrix, 0, i + 1)

        sk = skill_coverage(job.required_skills, cand.skills)

        se = 0.0
        if sem_vecs is not None:
            se = cosine_dense(sem_vecs[0], sem_vecs[i + 1])

        overall = w["keyword"] * kw + w["skill"] * sk
        if sem_vecs is not None:
            overall += w["semantic"] * se

        results.append(
            MatchResult(
                candidate_id=cand.id,
                job_id=job.id,
                overall=round(float(overall), 4),
                keyword=round(float(kw), 4),
                semantic=round(float(se), 4),
                skill=round(float(sk), 4),
                matched_skills=set(job.required_skills & cand.skills),
                missing_skills=set(job.required_skills - cand.skills),
            )
        )

    return rank(results, top_k)
