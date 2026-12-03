"""Stage 1: Text preprocessing (cleaning, tokenization, lemmatization).

Uses spaCy when the language model is available, and falls back to a
lightweight regex tokenizer otherwise so the app never crashes.
"""

import re
from functools import lru_cache

from .config import SPACY_MODEL

# Fallback stop words — only used if the spaCy model is unavailable.
_FALLBACK_STOPWORDS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "his", "she", "her",
    "it", "its", "they", "them", "a", "an", "the", "and", "or", "but", "if",
    "then", "else", "for", "with", "without", "on", "in", "at", "to", "from",
    "of", "by", "as", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "can",
    "could", "should", "may", "might", "must", "shall", "this", "that",
    "these", "those", "not", "no", "so", "too", "very", "just", "also",
}

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+#]*")


@lru_cache(maxsize=1)
def get_nlp():
    """Load the spaCy English pipeline once (cached).

    Returns ``None`` if spaCy or the model is unavailable — callers then use
    the built-in regex tokenizer and semantic scores of 0.
    """
    try:
        import spacy
    except ImportError:
        return None
    try:
        return spacy.load(SPACY_MODEL)
    except Exception:
        return None


def clean_text(text: str) -> str:
    """Lowercase text and strip URLs, punctuation and extra whitespace.

    Letters, digits and the characters ``+`` / ``#`` are kept so that skill
    names such as "C++" or "C#" survive cleaning.
    """
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # remove URLs
    text = re.sub(r"[^a-z0-9+#\s]", " ", text)      # drop punctuation
    text = re.sub(r"\s+", " ", text)                # collapse whitespace
    return text.strip()


def tokenize(cleaned: str) -> list:
    """Tokenize + lemmatize + remove stop words from *already cleaned* text."""
    if not cleaned:
        return []
    nlp = get_nlp()
    if nlp is not None:
        doc = nlp(cleaned)
        return [
            tok.lemma_.lower()
            for tok in doc
            if not tok.is_stop and not tok.is_punct and not tok.is_space
        ]
    # Fallback: simple regex tokenizer
    tokens = _TOKEN_RE.findall(cleaned)
    return [t for t in tokens if t not in _FALLBACK_STOPWORDS]


def preprocess(text: str) -> list:
    """Full pipeline: clean -> tokenize. Returns a list of tokens."""
    return tokenize(clean_text(text))


@lru_cache(maxsize=4096)
def preprocess_joined(text: str) -> str:
    """Full pipeline -> a single space-joined string (ready for TF-IDF).

    Memoized by input text, so processing the same resume twice is free.
    Matching a large pool against many jobs therefore tokenizes each resume
    only once, regardless of how many jobs it is matched against.
    """
    return " ".join(preprocess(text))
