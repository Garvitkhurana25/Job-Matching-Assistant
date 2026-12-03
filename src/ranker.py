"""Stage 6: Ranking results and building human-readable explanations."""

import numpy as np

from .models import MatchResult


def build_explanation(r: MatchResult) -> str:
    """A one-line, human-readable explanation of a match result."""
    matched = ", ".join(sorted(r.matched_skills)) or "none"
    missing = ", ".join(sorted(r.missing_skills)) or "none"
    return (
        f"Matched skills: {matched}. Missing required skills: {missing}. "
        f"Scores - keyword {r.keyword:.2f}, semantic {r.semantic:.2f}, "
        f"skill {r.skill:.2f}."
    )


def rank(results: list, top_k: int = None) -> list:
    """Sort results by overall score (best first) and assign ranks."""
    ordered = sorted(results, key=lambda r: r.overall, reverse=True)
    for idx, r in enumerate(ordered, start=1):
        r.rank = idx
        r.explanation = build_explanation(r)
    return ordered[:top_k] if top_k else ordered


def percentile_rank(scores) -> list:
    """Percentile rank (0-100) of each score within the list."""
    arr = np.asarray(list(scores), dtype=float)
    if arr.size == 0:
        return []
    less = (arr[:, None] > arr[None, :]).sum(axis=1).astype(float)
    denom = max(len(arr) - 1, 1)
    return [round(float(x / denom * 100.0), 1) for x in less]
