"""Experience-level extraction and gap analysis.

Pulls "N years" style statements out of free text so the UI can flag whether
a candidate meets a job's experience requirement, and aggregates missing
skills across jobs for a "what should I learn next" view.
"""

import re
from collections import Counter

_YEARS = re.compile(
    r"(\d{1,2})\s*(?:\+|plus)?\s*(?:(?:-|to)\s*(\d{1,2})\s*)?(?:\+\s*)?(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_EXP_CTX = re.compile(r"experience|exp\b|worked|working|industry|developer|engineer", re.IGNORECASE)


def extract_years(text: str):
    """Return the largest 'N years' figure that appears near experience wording.

    For a range like "3-5 years" the lower bound is used (the minimum asked
    for / demonstrated). Returns ``None`` when nothing is found.
    """
    if not text:
        return None
    best = None
    for m in _YEARS.finditer(text):
        window = text[max(0, m.start() - 60): m.end() + 60]
        if not _EXP_CTX.search(window):
            continue
        years = int(m.group(1))
        if years > 50:
            continue
        best = years if best is None else max(best, years)
    return best


def experience_status(required, actual) -> str:
    """Classify a candidate against a job: 'meets', 'below', or 'unknown'."""
    if required is None or actual is None:
        return "unknown"
    return "meets" if actual >= required else "below"


def skill_gap(missing_sets, top: int = 10) -> list:
    """Most frequently missing skills across jobs: ``[(skill, count), ...]``."""
    counts = Counter(s for ms in missing_sets for s in ms)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
