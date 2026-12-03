# Product Requirements Document (PRD)

## Job Description Matching Assistant

| Field | Value |
|-------|-------|
| **Document Title** | Product Requirements Document — Job Description Matching Assistant |
| **Version** | 1.0 |
| **Date** | 2026-08-07 |
| **Author** | [Your Name] |
| **Status** | Draft — for university evaluation |
| **Subject** | Natural Language Processing (NLP) |

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [Goals and Objectives](#3-goals-and-objectives)
4. [Target Users](#4-target-users)
5. [Use Cases and User Stories](#5-use-cases-and-user-stories)
6. [Project Scope](#6-project-scope)
7. [Functional Requirements](#7-functional-requirements)
8. [Non-Functional Requirements](#8-non-functional-requirements)
9. [Data Requirements](#9-data-requirements)
10. [Success Metrics](#10-success-metrics)
11. [Assumptions and Constraints](#11-assumptions-and-constraints)
12. [Milestones and Timeline](#12-milestones-and-timeline)
13. [Risks and Mitigations](#13-risks-and-mitigations)
14. [Glossary](#14-glossary)

---

## 1. Executive Summary

The **Job Description Matching Assistant** is an NLP-based application that automatically matches job descriptions with candidate resumes. It reads free-text documents, extracts meaningful information (especially **skills**), compares the two sides using both keyword-based and semantic similarity techniques, and produces a **match score with an explanation** for why a candidate is (or is not) a good fit for a job.

The system serves two audiences:

- **Recruiters / HR** — who want to shortlist the best candidates for an open role without reading every resume manually.
- **Job seekers** — who want to know which open positions they are genuinely qualified for.

The core value of the project is its **NLP pipeline**: converting unstructured text into structured, comparable representations and ranking documents by relevance. Because it produces an *explainable* score (matched skills, missing skills), it is more useful than a simple "percentage match" tool.

---

## 2. Problem Statement

Recruiting is dominated by unstructured text. Every job description and every resume is written differently:

- The same skill can be written as *"Java"*, *"Core Java"*, or *"Java programming"*.
- Responsibilities and qualifications are phrased with different words and sentence structures.
- Resumes are inconsistent in format, length, and section naming.

Manually comparing a single job description against hundreds of resumes is slow, subjective, and error-prone. A simple keyword search fails because it misses **synonyms**, **semantic equivalents**, and **skills expressed in different words** (e.g., a JD asks for "NLP" but the resume says "text classification" and "named entity recognition").

> **Core problem:** How can we automatically, accurately, and transparently measure how well a candidate matches a job, using only the free-text content of a resume and a job description?

The **Job Description Matching Assistant** answers this problem using Natural Language Processing.

---

## 3. Goals and Objectives

### Primary Goal
Build an NLP system that **accurately ranks candidates against job descriptions** and **explains the ranking**.

### Objectives (measurable)

| # | Objective | Success measure |
|---|-----------|-----------------|
| O1 | Extract skills and key entities from resumes and JDs | ≥ 85% of labelled skills correctly extracted in the test set |
| O2 | Compute a match score using a hybrid of keyword + semantic similarity | Correctly ranks a hand-labelled test set of 50 matches better than a random / keyword-only baseline |
| O3 | Provide an explanation for every score | Every match result lists matched skills, missing skills, and similarity contribution |
| O4 | Support both recruiter and job-seeker flows | Both flows are available in the UI |
| O5 | Keep the system simple enough to explain and defend in evaluation | Each module in the NLP pipeline is documented and individually testable |

---

## 4. Target Users

### Primary Persona: Recruiter (Riya)

- HR professional at a mid-size company, reviewing 50–200 resumes per role.
- Pain: too much manual reading, inconsistent shortlisting, cannot defend why a candidate was rejected.
- Wants: a ranked shortlist, a match score, and a reason per candidate.

### Secondary Persona: Job Seeker (Arjun)

- Final-year student / early-career professional applying to multiple roles.
- Pain: does not know which jobs he is qualified for; wastes time on rejections.
- Wants: to paste his resume and see which JDs he matches, and what skills he should add.

### Non-target users

- AI researchers (out of scope) — the system uses existing NLP techniques, it does not invent new ones.
- Internal HR analytics dashboards (out of scope for v1).

---

## 5. Use Cases and User Stories

### Use Case 1 — Rank candidates for a job (Recruiter flow)

1. Recruiter pastes or uploads a job description.
2. Recruiter selects a folder/upload of candidate resumes.
3. System extracts skills from the JD and each resume.
4. System computes a match score for every resume.
5. System displays a ranked list: score, rank, matched skills, missing skills.
6. Recruiter clicks a candidate to see the full score breakdown.

### Use Case 2 — Find suitable jobs (Job-seeker flow)

1. Job seeker uploads their resume.
2. System extracts their skill profile.
3. System compares against a repository of job descriptions.
4. System displays the top matching jobs with scores and missing-skill notes.

### Use Case 3 — Score explanation

1. User selects any Job–Candidate pair.
2. System shows: overall score, keyword similarity score, semantic similarity score, list of matched skills, list of required-but-missing skills.

### User stories

- As a **recruiter**, I want candidates ranked by fit, so I can shortlist the top 10 quickly.
- As a **recruiter**, I want to see *why* a candidate ranked high/low, so I can justify shortlisting decisions.
- As a **job seeker**, I want to know which jobs I match, so I can target my applications.
- As a **job seeker**, I want to see missing skills, so I know what to learn.
- As a **developer**, I want every module of the NLP pipeline to be testable in isolation, so I can debug and improve it.

---

## 6. Project Scope

### In-scope (v1)

- Text preprocessing of resumes and JDs (cleaning, tokenization, lemmatization).
- Skill and key-entity extraction using Named Entity Recognition (NER) + a skill dictionary.
- Matching using **TF-IDF + cosine similarity** as the primary method.
- Optional **semantic embeddings** (Sentence-Transformers) as an enhancement.
- Match scoring with an explainable breakdown.
- Ranking for both flows.
- A simple web UI (Streamlit) for demo and evaluation.
- Evaluation script that reports Precision / Recall / F1 / NDCG on a test set.

### Out-of-scope (v1)

- Resume **parsing from PDF/Word layouts** beyond basic text extraction (assumes text can be extracted).
- Matching based on candidate behaviour (no scraping of LinkedIn/GitHub).
- Salary prediction, interview scheduling, or ATS workflow integration.
- Real-time bulk processing at enterprise scale.
- Fully automated end-to-end hiring decisions (system is an **assistant**, the human decides).

### What the system explicitly is **not**

- Not a black box. Every score is explainable.
- Not a substitute for human judgement. It *assists* shortlisting.
- Not a recommender that personalizes over time (no learning from recruiter feedback in v1).

---

## 7. Functional Requirements

Priorities use MoSCoW: **M**ust, **S**hould, **C**ould.

### FR1 — Text ingestion

| ID | Requirement | Priority |
|----|-------------|----------|
| FR1.1 | System shall accept a job description as pasted text or an uploaded `.txt` / `.pdf` / `.docx` file | **M** |
| FR1.2 | System shall accept one or many resumes (batch upload / folder) | **M** |
| FR1.3 | System shall store the raw text of every ingested document | **M** |

### FR2 — Preprocessing

| ID | Requirement | Priority |
|----|-------------|----------|
| FR2.1 | System shall clean text (lowercase, remove special characters / excess whitespace) | **M** |
| FR2.2 | System shall tokenize and remove stop words | **M** |
| FR2.3 | System shall lemmatize words | **M** |
| FR2.4 | System shall keep preprocessing configurable (which steps on/off) for experiments | **S** |

### FR3 — Information extraction

| ID | Requirement | Priority |
|----|-------------|----------|
| FR3.1 | System shall extract **skills** from a JD and a resume using NER + a skill dictionary | **M** |
| FR3.2 | System shall extract the **role/job title** and **experience** level from a JD | **S** |
| FR3.3 | System shall normalize skills (e.g., "Java", "Core Java" → "Java") using the dictionary | **S** |
| FR3.4 | System shall expose extracted skills for manual review in the UI | **S** |

### FR4 — Matching and scoring

| ID | Requirement | Priority |
|----|-------------|----------|
| FR4.1 | System shall represent documents as TF-IDF vectors | **M** |
| FR4.2 | System shall compute cosine similarity between a JD and each resume | **M** |
| FR4.3 | System shall compute a **skill-overlap score** from extracted skills | **M** |
| FR4.4 | System shall combine similarity and skill-overlap into a single **overall score** using configurable weights | **M** |
| FR4.5 | System shall optionally use sentence embeddings for semantic similarity | **C** |
| FR4.6 | System shall return the top-K ranked results (K configurable) | **M** |

### FR5 — Explanation

| ID | Requirement | Priority |
|----|-------------|----------|
| FR5.1 | System shall display **matched skills** for every job–candidate pair | **M** |
| FR5.2 | System shall display **missing required skills** | **M** |
| FR5.3 | System shall display the contribution of keyword score and semantic score | **M** |

### FR6 — UI and API

| ID | Requirement | Priority |
|----|-------------|----------|
| FR6.1 | System shall provide a web UI for both flows (recruiter + job seeker) | **M** |
| FR6.2 | System shall provide a health-check endpoint | **S** |
| FR6.3 | System shall expose matching as a JSON API (optional, FastAPI) | **C** |
| FR6.4 | System shall show input validation errors clearly (empty JD, no resumes) | **S** |

### FR7 — Evaluation

| ID | Requirement | Priority |
|----|-------------|----------|
| FR7.1 | System shall include an evaluation script that computes Precision@k, Recall@k, F1, Accuracy, NDCG@k, MRR on a labelled test set | **M** |
| FR7.2 | System shall support comparing at least two baselines (keyword-only vs hybrid) | **M** |

---

## 8. Non-Functional Requirements

| Category | Requirement | Measure / Target |
|----------|-------------|------------------|
| **Performance** | Match 100 resumes against 1 JD | < 30 seconds on a standard laptop |
| **Accuracy** | Retrieval quality on the labelled test set | Precision@5 ≥ 0.80; binary-match F1 ≥ 0.75 |
| **Usability** | A user with no training can run the recruiter flow | ≤ 5 clicks from homepage to ranked list |
| **Reliability** | System handles empty / malformed documents without crashing | Graceful error message; tested |
| **Privacy** | Resumes contain personal data | Data processed locally, no external calls required; note in UI |
| **Portability** | Runs on Windows / Linux / macOS | Python 3.11 + pip install |
| **Maintainability** | Code organized into the module structure in the README | Each module has a single responsibility |
| **Documentation** | All modules documented | Every pipeline step documented in `Technical_Design.md` |

---

## 9. Data Requirements

| Data item | Description | Source |
|-----------|-------------|--------|
| Job descriptions | Collection of real/synthetic JDs (title, responsibilities, requirements) | Public datasets (e.g., Kaggle), scraped public listings, or manually written |
| Resumes | Candidate resumes in text form | Public resume datasets (e.g., Kaggle "Resume Dataset"), synthetic generation |
| Skill dictionary | Canonical skill names + aliases (Java, core java, java se) | Curated manually + expanded from data |
| Ground-truth labels | (job, candidate) pairs labelled as match / no-match (or graded 0–4) | Human-labelled subset, documented in `Evaluation_Plan.md` |

> Full dataset strategy, size targets, and labelling procedure are in [`Evaluation_Plan.md`](Evaluation_Plan.md).

---

## 10. Success Metrics

| Metric | Definition | Target |
|--------|------------|--------|
| **Precision@5** | Fraction of top-5 recommended candidates that are actually relevant | ≥ 0.80 |
| **Recall@5** | Fraction of all relevant candidates captured in the top-5 | ≥ 0.60 |
| **F1 (binary match)** | Harmonic mean of precision & recall for relevant/not-relevant classification | ≥ 0.75 |
| **NDCG@5** | Ranking quality with graded relevance | ≥ 0.85 |
| **Skill extraction accuracy** | Correctly extracted labelled skills / all labelled skills | ≥ 0.85 |
| **Explanation coverage** | % of match results that show matched + missing skills | 100% |

---

## 11. Assumptions and Constraints

### Assumptions
- Resume text can be extracted to plain text (the app will accept text directly; PDF/DOCX extraction is best-effort).
- The skill dictionary covers the majority of skills in the target domain (software/tech roles).
- Ground truth can be produced by the project team for a limited evaluation set (≈ 50–100 pairs).
- English-language documents (out of scope for multilingual support).

### Constraints
- Academic project — must run on a standard student laptop without paid APIs.
- Time-boxed — the v1 scope is deliberately limited (see [Section 6](#6-project-scope)).
- All processing should be reproducible — random seeds fixed, pipeline deterministic.

---

## 12. Milestones and Timeline

| Milestone | Deliverable | Suggested time |
|-----------|-------------|----------------|
| M1 — Data collection & cleaning | Raw datasets + skill dictionary v1 | Week 1 |
| M2 — Preprocessing module | `preprocess.py` + unit tests | Week 2 |
| M3 — Extraction module | `extract.py` (NER + skill dictionary) | Week 3 |
| M4 — Matching & scoring | `embed.py` + `scorer.py` + `ranker.py` | Week 4 |
| M5 — Ground truth & evaluation | Labelled set + `Evaluation_Plan` metrics run | Week 5 |
| M6 — UI | Streamlit app for both flows | Week 6 |
| M7 — Documentation & polish | Final docs, demo video, README | Week 7 |

---

## 13. Risks and Mitigations

| Risk | Impact | Likelihood | Mitigation |
|------|--------|------------|------------|
| Real resume data is messy / hard to get | Low | Medium | Use public Kaggle datasets + synthetically generated resumes |
| Skill extraction accuracy is poor on unseen skills | Medium | Medium | Hybrid approach: NER + dictionary + fuzzy matching; keep extraction reviewable |
| Matching quality looks "weak" (low scores everywhere) | High | Medium | Use relative ranking (percentile) rather than absolute scores in the UI |
| PDF parsing fails for some resumes | Medium | Medium | Accept plain text as primary input; PDF extraction is best-effort; error messaging |
| Semantic embeddings library too heavy to install | Medium | Low | Keep TF-IDF as the default; embeddings optional with a fallback |

---

## 14. Glossary

| Term | Definition |
|------|------------|
| **JD** | Job Description — the posting describing a role, its responsibilities and requirements |
| **Resume / CV** | A candidate's document describing their skills, experience, and education |
| **NLP** | Natural Language Processing — using computers to understand and process human language |
| **Tokenization** | Splitting text into words (tokens) |
| **Lemmatization** | Reducing words to their base form (e.g., "running" → "run") |
| **Stop words** | Common words with little meaning for matching (e.g., "the", "and") |
| **NER** | Named Entity Recognition — extracting named entities (people, companies, *skills*) from text |
| **TF-IDF** | Term Frequency–Inverse Document Frequency — a numeric representation of how important a word is in a document relative to a collection |
| **Cosine similarity** | A measure of similarity between two vectors (0 = unrelated, 1 = identical direction) |
| **Embedding** | A dense numeric vector representing the *meaning* of a word/sentence |
| **Precision@k** | Of the top-k returned items, how many are relevant |
| **Recall@k** | Of all relevant items, how many appear in the top-k |
| **NDCG** | Normalized Discounted Cumulative Gain — ranking quality metric |
| **MRR** | Mean Reciprocal Rank — position of the first correct result |
| **ATS** | Applicant Tracking System — the software HR teams use to manage applications |

---

*End of PRD. Supporting documents: [Technical_Design.md](Technical_Design.md), [Evaluation_Plan.md](Evaluation_Plan.md), [User_Guide.md](User_Guide.md).*
