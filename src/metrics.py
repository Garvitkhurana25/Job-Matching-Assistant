"""Shared evaluation metrics (see docs/Evaluation_Plan.md).

All functions operate on a ranked list of binary relevance values,
e.g. ``rel[i] == 1`` means the item ranked at position *i* is relevant.
"""

import csv
import math


def load_ground_truth(path) -> dict:
    """Read ``{job_id: {resume_id: label(0/1/2)}}`` from a CSV file."""
    truth = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            truth.setdefault(row["job_id"], {})[row["resume_id"]] = int(row["label"])
    return truth


def is_relevant(label: int) -> int:
    """Binary relevance: labels 1 (partial) and 2 (strong) count as relevant."""
    return 1 if label >= 1 else 0


def precision_at_k(rel: list, k: int) -> float:
    k = min(k, len(rel))
    return sum(rel[:k]) / k if k else 0.0


def recall_at_k(rel: list, k: int, total_rel: int) -> float:
    k = min(k, len(rel))
    return sum(rel[:k]) / total_rel if total_rel else 0.0


def ndcg_at_k(rel: list, k: int) -> float:
    k = min(k, len(rel))
    if not k:
        return 0.0
    dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rel[:k]))
    ideal = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(sorted(rel[:k], reverse=True)))
    return dcg / ideal if ideal > 0 else 0.0


def mrr(rel: list) -> float:
    """Mean reciprocal rank: 1 / position of the first relevant result."""
    for i, r in enumerate(rel):
        if r == 1:
            return 1.0 / (i + 1)
    return 0.0


def shortlist_f1(rel: list, total_rel: int) -> float:
    """Binary F1 when we shortlist the top half of the ranked pool."""
    half = max(1, len(rel) // 2)
    tp = sum(rel[:half])
    prec = tp / half
    rec = tp / total_rel if total_rel else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
