"""Stage 2: Skill extraction using a canonical skill dictionary.

Each skill has a canonical name plus aliases. Text is searched
case-insensitively with word boundaries, so "ml" does not match inside
"html" and "c" does not match inside "c#".
"""

import json
import re
from pathlib import Path

from .config import SKILLS_PATH
from .preprocess import clean_text


def normalize_skill(name: str) -> str:
    """Lowercase and collapse whitespace in a skill name or alias."""
    return re.sub(r"\s+", " ", name.strip().lower())


def load_dictionary(path=None) -> dict:
    """Load ``{canonical_skill: [aliases, ...]}`` from a JSON file."""
    path = Path(path) if path else SKILLS_PATH
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_skills(text: str, dictionary: dict) -> set:
    """Return the canonical skill names found in *text*.

    Matching is case-insensitive and uses word boundaries (``+`` and ``#``
    count as word characters so "C++"/"C#" behave correctly).
    """
    if not text:
        return set()
    cleaned = clean_text(text)
    found = set()
    for canonical, aliases in dictionary.items():
        for candidate in [canonical] + list(aliases):
            alias = normalize_skill(candidate)
            if not alias:
                continue
            pattern = r"(?<![a-z0-9+#])" + re.escape(alias) + r"(?![a-z0-9+#])"
            if re.search(pattern, cleaned):
                found.add(canonical)
                break
    return found
