"""Stage 3: Numeric document representations.

TF-IDF vectors (keyword representation) plus optional dense word-vector
representations (semantic representation) computed from spaCy's
pre-trained vectors — no torch / sentence-transformers required.
"""

from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import get_nlp


def vectorize(joined_docs):
    """Fit a TF-IDF vectorizer on the collection.

    Returns ``(matrix, vectorizer)``. The matrix has one row per document.
    """
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=False)
    matrix = vectorizer.fit_transform(joined_docs)
    return matrix, vectorizer


def cosine_tfidf(matrix, i: int, j: int) -> float:
    """Cosine similarity between rows *i* and *j* of a TF-IDF matrix."""
    if matrix[i].nnz == 0 or matrix[j].nnz == 0:
        return 0.0
    return float(cosine_similarity(matrix[i : i + 1], matrix[j : j + 1])[0, 0])


@lru_cache(maxsize=4096)
def doc_vector(text):
    """Averaged content-word vector for a single document, or ``None``.

    Average the vectors of *content* words only. Including stop words would
    pull every document's vector toward the same common-English centroid and
    make all documents look similar. Memoized by input text so each resume's
    vector is computed only once per process.
    """
    nlp = get_nlp()
    if nlp is None or nlp.vocab.vectors_length == 0:
        return None
    vecs = [
        tok.vector
        for tok in nlp(text)
        if tok.has_vector and not tok.is_stop and not tok.is_punct and not tok.is_space
    ]
    if not vecs:
        return None
    return np.mean(vecs, axis=0)


def doc_vectors_spacy(texts):
    """Return an averaged token-vector per document, or ``None``.

    Uses spaCy's pre-trained word vectors. If spaCy or the model's vectors
    are unavailable, returns ``None`` and callers fall back to a 0 score.
    """
    nlp = get_nlp()
    if nlp is None or nlp.vocab.vectors_length == 0:
        return None
    dim = nlp.vocab.vectors_length
    out = np.zeros((len(texts), dim))
    for idx, text in enumerate(texts):
        vec = doc_vector(text)
        if vec is not None:
            out[idx] = vec
    return out


def cosine_dense(a, b) -> float:
    """Cosine similarity between two dense vectors (0 if None / zero)."""
    if a is None or b is None:
        return 0.0
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
