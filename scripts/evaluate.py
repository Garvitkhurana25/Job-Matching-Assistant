"""Evaluation on the bundled sample data (hand-labelled ground truth).

Computes Precision@k, Recall@k, NDCG@k, MRR and shortlist-F1 per job, plus
averages. See docs/Evaluation_Plan.md.

Usage:
    python scripts/evaluate.py            # default k=5
    python scripts/evaluate.py --k 3
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import GROUND_TRUTH_PATH
from src.input_loader import load_jobs, load_resumes
from src.metrics import (
    is_relevant,
    load_ground_truth,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    shortlist_f1,
)
from src.scorer import match_job


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate matching quality on the labelled set.")
    parser.add_argument("--k", type=int, default=5, help="cutoff k for @k metrics")
    args = parser.parse_args()

    jobs = {j.id: j for j in load_jobs()}
    resumes = {c.id: c for c in load_resumes()}
    truth = load_ground_truth(GROUND_TRUTH_PATH)

    header = f"{'Job':<26}{'P@' + str(args.k):>7}{'R@' + str(args.k):>7}{'NDCG@' + str(args.k):>8}{'MRR':>7}{'Shortlist-F1':>14}{'relevant':>10}"
    print(header)
    print("-" * len(header))

    agg_p, agg_r, agg_n, agg_m, agg_f1, top1_ok, n_jobs = [], [], [], [], [], 0, 0

    for job_id, pool in sorted(truth.items()):
        if job_id not in jobs:
            continue
        job = jobs[job_id]
        pool_candidates = [resumes[cid] for cid in pool if cid in resumes]
        results = match_job(job, pool_candidates, top_k=None)
        rel = [is_relevant(pool[r.candidate_id]) for r in results]
        total_rel = sum(rel)

        p = precision_at_k(rel, args.k)
        r = recall_at_k(rel, args.k, total_rel)
        n = ndcg_at_k(rel, args.k)
        m = mrr(rel)
        f1 = shortlist_f1(rel, total_rel)

        top1_ok += 1 if rel and rel[0] == 1 else 0
        agg_p.append(p); agg_r.append(r); agg_n.append(n); agg_m.append(m); agg_f1.append(f1)
        n_jobs += 1

        print(f"{job_id:<26}{p:>7.3f}{r:>7.3f}{n:>8.3f}{m:>7.3f}{f1:>14.3f}{total_rel:>10d}")

    if n_jobs:
        n = n_jobs
        print("-" * len(header))
        print(
            f"{'Mean':<26}"
            f"{sum(agg_p)/n:>7.3f}{sum(agg_r)/n:>7.3f}{sum(agg_n)/n:>8.3f}"
            f"{sum(agg_m)/n:>7.3f}{sum(agg_f1)/n:>14.3f}"
        )
        print(f"\nTop-1 relevant accuracy: {top1_ok}/{n_jobs} ({top1_ok/n_jobs:.1%})")


if __name__ == "__main__":
    main()
