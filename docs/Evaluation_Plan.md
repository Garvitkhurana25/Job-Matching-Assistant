 # Evaluation Plan

## Job Description Matching Assistant

| Field | Value |
|-------|-------|
| **Version** | 1.0 |
| **Date** | 2026-08-07 |
| **Status** | Draft — for university evaluation |
| **Related docs** | [PRD.md](PRD.md) · [Technical_Design.md](Technical_Design.md) · [User_Guide.md](User_Guide.md) |

---

## Table of Contents

1. [Purpose](#1-purpose)
2. [Datasets](#2-datasets)
3. [Ground-Truth Labelling](#3-ground-truth-labelling)
4. [Metrics](#4-metrics)
5. [Baselines and Comparisons](#5-baselines-and-comparisons)
6. [Test Scenarios](#6-test-scenarios)
7. [Acceptance Criteria](#7-acceptance-criteria)
8. [Interpretation and Analysis](#8-interpretation-and-analysis)

---

## 1. Purpose

This document defines **how we prove the system works**. An NLP project is only as good as its evaluation — this is where you demonstrate (and defend in your evaluation) that the matching assistant actually ranks candidates correctly, not just that it runs.

We evaluate three things:

1. **Extraction quality** — did the system find the right skills?
2. **Matching/ranking quality** — did the system rank good candidates above bad ones?
3. **Robustness** — does it handle messy input without crashing?

---

## 2. Datasets

### 2.1 Resume data

| Source | Description | Why it's used |
|--------|-------------|----------------|
| **Kaggle "Resume Dataset"** (public) | ~2,400+ resumes in text form with category labels | Large, realistic, varied skill sets |
| **Synthetic resumes** (we generate) | Hand-written resumes with known skill sets | Ground-truth skills are known exactly — ideal for extraction tests |

### 2.2 Job description data

| Source | Description | Why it's used |
|--------|-------------|----------------|
| Public job-posting datasets (Kaggle / scraping practice datasets) | Real JDs for software roles | Realistic requirements text |
| **Synthetic JDs** (we generate) | JDs we write ourselves with explicit required-skill lists | Perfect ground truth for skill coverage |

### 2.3 Size targets

| Item | Target size |
|------|-------------|
| Resumes (labelled subset) | 100–150 |
| Job descriptions | 40–60 |
| Ground-truth (job, resume) pairs | 50–100 |

> Data files live in `data/raw/` (originals) and `data/processed/` (cleaned). Sources are cited in a `data/SOURCES.md` so nothing is misrepresented.

---

## 3. Ground-Truth Labelling

Matching quality can only be measured against **correct answers**. We build these by hand.

### 3.1 Labelling scheme

Each (job, resume) pair gets a label:

| Label | Meaning |
|-------|---------|
| **0 — Not a match** | Candidate clearly not qualified (unrelated skills) |
| **1 — Partial match** | Some required skills, missing key ones |
| **2 — Strong match** | Candidate has most/all required skills |

For ranking metrics we also support a **graded relevance 0–4** scale if needed.

### 3.2 Labelling procedure

1. For each of ~10–15 jobs, pick ~6–8 resumes from the pool.
2. Two people label each pair independently (or one person labels with a written rule sheet).
3. Disagreements are resolved by discussion → final label.
4. Store as `data/processed/ground_truth.csv` with columns:
   `job_id, resume_id, label (0/1/2), notes`.

> Even a modest labelled set is enough to show meaningful evaluation. A small, clean, hand-checked set beats a large, noisy one.

---

## 4. Metrics

### 4.1 Extraction metrics

| Metric | Definition | Used for |
|--------|------------|----------|
| **Skill precision** | Correctly extracted skills / all extracted skills | How much noise the extractor adds |
| **Skill recall** | Correctly extracted skills / all gold-standard skills | How much the extractor misses |
| **Skill F1** | Harmonic mean of the two | Overall extraction quality |

### 4.2 Matching/ranking metrics

| Metric | Definition | Target |
|--------|------------|--------|
| **Precision@k** | Relevant in top-k / k | ≥ 0.80 |
| **Recall@k** | Relevant in top-k / total relevant | ≥ 0.60 |
| **F1 (binary)** | Treat label 0 as non-relevant, 1–2 as relevant | ≥ 0.75 |
| **NDCG@k** | Ranking quality with graded relevance | ≥ 0.85 |
| **MRR** | 1 / rank of first relevant result, averaged | Higher = better |
| **Accuracy** | Correctly labelled pairs / all pairs (for binary decision) | ≥ 0.80 |

> **Why these?** Precision@k answers "are the top recommendations trustworthy?" Recall@k answers "did we surface all the good candidates?" NDCG answers "is the *order* good, not just the set?" Together they give a complete picture.

---

## 5. Baselines and Comparisons

To show the system adds value, compare at least **three** configurations:

| Configuration | Description | What it tests |
|---------------|-------------|----------------|
| **A — Random** | Random ranking | Baseline floor |
| **B — Keyword only** | TF-IDF cosine only (no skill coverage) | Value of skill-aware scoring |
| **C — Hybrid (recommended final)** | TF-IDF + skill coverage (+ optional embeddings) | The full system |

Expected insight: **C ≥ B >> A**. If C barely beats B, the skill component isn't working — that's a signal to improve the extractor.

Optional **D — Semantic** (sentence-embedding cosine) to show the semantic module's independent contribution.

### Experimental procedure

1. Split ground-truth pairs into 70% train / 30% test (used for weight tuning + final reporting).
2. For each configuration, compute all metrics on the same test set.
3. Record everything in a results table in `notebooks/evaluation.ipynb`.
4. Run with a fixed random seed for reproducibility.

---

## 6. Test Scenarios

| # | Scenario | Input | Expected result |
|---|----------|-------|-----------------|
| T1 | Perfect match | JD + resume with exactly the required skills | Rank #1, high score, matched skills listed |
| T2 | Missing a required skill | Resume lacks one of 5 required skills | Lower score than T1; missing skill highlighted |
| T3 | Synonym phrasing | JD says "machine learning", resume says "deep learning" & "ML" | Semantic/embedding component should still capture a match |
| T4 | Empty JD / empty resume | Blank text | Graceful error, no crash |
| T5 | 100 resumes vs 1 JD | Batch run | Completes in < 30s, ranked list returned |
| T6 | Irrelevant candidate | Resume for a chef vs a software JD | Ranked last (near-zero score) |
| T7 | Different file formats | `.txt`, `.pdf`, `.docx` | All ingested |
| T8 | Spelling variants | "Python", "python", "PYTHON" | Treated as the same skill |

Each scenario is encoded as a unit/integration test in `tests/`.

---

## 7. Acceptance Criteria

The project is considered successful when **all** of these hold on the final test set:

- [ ] Precision@5 ≥ 0.80
- [ ] F1 (binary relevant/not-relevant) ≥ 0.75
- [ ] NDCG@5 ≥ 0.85
- [ ] Skill-extraction F1 ≥ 0.70
- [ ] Hybrid configuration beats both random and keyword-only baselines
- [ ] All 8 test scenarios in Section 6 pass
- [ ] Every match result includes an explanation (matched + missing skills)

> If some targets are not met, the evaluation **must still be reported honestly** — partial results with an analysis of *why* is more convincing in an evaluation than tuned numbers.

---

## 8. Interpretation and Analysis

For your evaluation report, answer these questions with the collected results:

1. **Which configuration performed best, and by how much?** (table + short paragraph)
2. **Which types of errors occurred?** (e.g., missed synonyms → semantic component helped; missed rare skills → dictionary too small)
3. **Which component contributed most?** (compare B vs C)
4. **What are the known limitations?** (e.g., no experience-aware scoring, dictionary coverage, English-only)
5. **What would improve it next?** (fine-tuning, larger dictionary, experience-aware scoring)

> **Tip for viva/evaluation:** be ready to explain *any* number in the results table — "why did precision drop at k=5 vs k=3?" An honest limitation discussion scores higher than a perfect-looking but unexamined result.

---

*End of Evaluation Plan.*
