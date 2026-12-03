"""Evaluation on the real resume dataset (data/real/resumes).

Ground truth here is a **category-based proxy**: each job is labelled as
relevant to resumes whose category (the filename prefix, e.g. ``Data_Science``)
is listed in ``JOB_CATEGORIES``. This is a weak label used for a sanity check —
real relevance would require human judgement, as described in
docs/Evaluation_Plan.md.

Preprocessing and word-vector computation are memoized (see preprocess.py and
embed.py), so the first job's run does all the heavy NLP (~30s for 175 resumes)
and subsequent jobs are fast.

Usage:
    python scripts/evaluate_real.py                # k=5, semantic on
    python scripts/evaluate_real.py --k 3 --no-semantic
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import REAL_RESUMES_DIR
from src.input_loader import load_jobs, load_resumes
from src.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k, shortlist_f1
from src.scorer import match_job

# job_id -> categories treated as relevant (proxy ground truth)
# Category names match the resume filename prefixes (underscores, not spaces).
JOB_CATEGORIES = {
    "data_scientist": {"Data_Science"},
    "ml_engineer": {"Data_Science"},
    "backend_python_engineer": {"Python_Developer", "Database"},
    "java_software_engineer": {"Java_Developer"},
    "frontend_developer": {"Web_Designing"},
    "devops_engineer": {"DevOps_Engineer", "Network_Security_Engineer"},
    "data_analyst": {"Data_Science", "Business_Analyst"},
    "web_developer": {"Web_Designing", "Python_Developer"},
}


def category_of(candidate_id: str) -> str:
    """Extract the category from a resume id like ``Data_Science__0000``."""
    return candidate_id.split("__")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate matching on real resumes (category proxy).")
    parser.add_argument("--k", type=int, default=5, help="cutoff k for @k metrics")
    parser.add_argument("--no-semantic", action="store_true",
                        help="disable semantic similarity (faster, no caching)")
    args = parser.parse_args()

    jobs = {j.id: j for j in load_jobs()}
    resumes = load_resumes(REAL_RESUMES_DIR)
    print(f"Real resume pool: {len(resumes)}")
    print(f"Ground truth: category-based proxy (see JOB_CATEGORIES)")

    header = f"{'Job':<26}{'P@' + str(args.k):>7}{'R@' + str(args.k):>7}{'NDCG@' + str(args.k):>8}{'MRR':>7}{'Shortlist-F1':>14}{'time':>8}"
    print(header)
    print("-" * len(header))

    agg_p, agg_r, agg_n, agg_m, agg_f1, top1_ok, n_jobs = [], [], [], [], [], 0, 0

    for job_id, cats in sorted(JOB_CATEGORIES.items()):
        job = jobs[job_id]
        t0 = time.time()
        results = match_job(
            job, resumes, top_k=None,
            use_semantic=not args.no_semantic,
        )
        rel = [1 if category_of(r.candidate_id) in cats else 0 for r in results]
        total_rel = sum(rel)

        p = precision_at_k(rel, args.k)
        r = recall_at_k(rel, args.k, total_rel)
        n = ndcg_at_k(rel, args.k)
        m = mrr(rel)
        f1 = shortlist_f1(rel, total_rel)
        elapsed = time.time() - t0

        top1_ok += 1 if rel and rel[0] == 1 else 0
        agg_p.append(p); agg_r.append(r); agg_n.append(n); agg_m.append(m); agg_f1.append(f1)
        n_jobs += 1

        print(f"{job_id:<26}{p:>7.3f}{r:>7.3f}{n:>8.3f}{m:>7.3f}{f1:>14.3f}{elapsed:>7.1f}s")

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
