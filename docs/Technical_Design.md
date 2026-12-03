# Technical Design Document

## Job Description Matching Assistant

| Field | Value |
|-------|-------|
| **Version** | 1.0 |
| **Date** | 2026-08-07 |
| **Status** | Draft — for university evaluation |
| **Related docs** | [PRD.md](PRD.md) · [Evaluation_Plan.md](Evaluation_Plan.md) · [User_Guide.md](User_Guide.md) |

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [System Components](#2-system-components)
3. [The NLP Pipeline (step by step)](#3-the-nlp-pipeline-step-by-step)
4. [Data Model](#4-data-model)
5. [Matching and Scoring Algorithm](#5-matching-and-scoring-algorithm)
6. [Technology Stack and Rationale](#6-technology-stack-and-rationale)
7. [API Design](#7-api-design)
8. [Project Structure](#8-project-structure)
9. [Future Enhancements](#9-future-enhancements)

---

## 1. Architecture Overview

The system is a simple **pipeline architecture** with five stages. Each stage is a module, which keeps the system testable and explainable.

```mermaid
flowchart TD
    subgraph Input
        JD["Job Description (text/file)"]
        RES["Resumes (batch of text/files)"]
    end

    JD --> P1["Stage 1: Preprocessing"]
    RES --> P2["Stage 1: Preprocessing"]

    P1 --> E1["Stage 2: Extraction (skills, entities)"]
    P2 --> E2["Stage 2: Extraction (skills, entities)"]

    E1 --> V["Stage 3: Representation (TF-IDF / embeddings)"]
    E2 --> V

    V --> S["Stage 4: Matching & Scoring"]
    S --> R["Stage 5: Ranking + Explanation"]
    R --> UI["UI (Streamlit) / API (FastAPI)"]
```

**Data flow summary:**

1. **Input** — a job description and N resumes (text or files).
2. **Preprocessing** — clean, tokenize, lemmatize.
3. **Extraction** — pull out skills and other key entities.
4. **Representation** — convert documents into numeric vectors.
5. **Scoring** — compute per-pair similarity + skill overlap → overall score.
6. **Ranking + explanation** — sort results and attach matched/missing skills.

---

## 2. System Components

| Component | Responsibility | Key functions |
|-----------|----------------|----------------|
| **Input handler** | Read text or files (`.txt`, `.pdf`, `.docx`) | `load_job()`, `load_resumes()` |
| **Preprocessor** | Clean and normalize text | `clean()`, `tokenize()`, `lemmatize()` |
| **Skill extractor** | Extract skills from text | `extract_skills()` |
| **Representer** | Build numeric vectors | `tfidf_vectorize()`, `embed_sentences()` |
| **Scorer** | Compute match scores | `skill_overlap()`, `cosine_similarity()`, `overall_score()` |
| **Ranker** | Sort results | `rank()`, `top_k()` |
| **Explainer** | Build human-readable output | `explain(score, skills)` |
| **UI / API** | Interact with the system | Streamlit pages / FastAPI routes |

---

## 3. The NLP Pipeline (step by step)

This is the heart of the project — **the part your evaluator will ask about**. Each step below uses a standard, well-known NLP technique, and each is independently testable.

### Step 1 — Preprocessing

Converts raw text into clean tokens.

| Sub-step | Technique | Example |
|----------|-----------|---------|
| Lowercasing | Simple | `"Java Developer"` → `"java developer"` |
| Noise removal | Regex | Remove URLs, special characters, extra whitespace |
| Tokenization | spaCy / `word_tokenize` | `"java developer"` → `["java", "developer"]` |
| Stop-word removal | Stop-word list | Removes `the`, `and`, `of`, … |
| Lemmatization | spaCy lemmas | `"developing"` → `"develop"`, `"skills"` → `"skill"` |

### Step 2 — Information Extraction (mainly skills)

We need to know **which skills** a JD requires and a resume provides. Two complementary techniques are combined:

1. **Dictionary lookup** — a curated skill dictionary where each skill has aliases:
   - `Java` → aliases: `java`, `core java`, `java se`, `j2se`
   - `ML` → aliases: `machine learning`, `ml`, `deep learning`
2. **Named Entity Recognition (NER)** — spaCy's NER is trained to find entities like people, organizations, dates. We build a **custom skill matcher** (spaCy `EntityRuler`) that tags skill phrases that are not in the base dictionary, using patterns (e.g., capitalised word followed by programming keywords, or a word matching a list of tech terms).

The union of (dictionary matches + NER matches) forms the document's **skill set**.

> Why not NER alone? Pre-trained NER does not know technology skills. Why not dictionary alone? New or rare skills are missed. The **hybrid** approach covers both.

### Step 3 — Representation (making text comparable)

Two representations are used:

| Method | What it does | Why it matters |
|--------|--------------|----------------|
| **TF-IDF vectors** | Counts words, weighted by how distinctive they are across the collection | Captures **keyword overlap** (exact terms in both documents) |
| **Sentence embeddings** *(optional)* | Maps the whole document to a dense vector that encodes **meaning** | Captures **semantic similarity** (different words, same meaning) |

- TF-IDF is implemented with `TfidfVectorizer` (scikit-learn).
- Sentence embeddings use `SentenceTransformer('all-MiniLM-L6-v2')` — a small, fast model.
- Default mode: **TF-IDF only** (no extra download needed). Embeddings are an optional upgrade for the evaluation comparison.

### Step 4 — Similarity computation

- **Semantic similarity score** = `cosine_similarity(tfidf_jd, tfidf_resume)` for the TF-IDF route, or `cosine_similarity(embedding_jd, embedding_resume)` for the embedding route. Both lie in `[0, 1]`.
- **Skill-overlap score** is computed from the extracted skill sets (see Section 5).

### Step 5 — Overall scoring

A weighted combination of the above scores produces the final match score (Section 5).

### Step 6 — Ranking and explanation

- Results are sorted descending by overall score → **ranked list**.
- For each pair, the system records:
  - matched skills: `required ∩ candidate_skills`
  - missing skills: `required − candidate_skills`
  - contribution of keyword vs semantic score

---

## 4. Data Model

| Entity | Fields |
|--------|--------|
| **Job** | `id`, `title`, `description_text`, `required_skills[]`, `experience_level` |
| **Candidate** | `id`, `name`, `resume_text`, `skills[]`, `years_experience` (optional) |
| **Skill** | `name`, `aliases[]`, `category` (optional) |
| **MatchResult** | `job_id`, `candidate_id`, `overall_score`, `keyword_score`, `semantic_score`, `skill_score`, `matched_skills[]`, `missing_skills[]`, `rank` |

### Storage (in-memory for v1)

Since this is a demo/academic system, v1 keeps everything in memory (Python dicts / Pandas DataFrames). Persistence to CSV/SQLite is a `Could` item.

---

## 5. Matching and Scoring Algorithm

### 5.1 Skill-overlap score

For a job with required skills `R` and a candidate with skills `C`:

```
matched      = R ∩ C
coverage     = |matched| / |R|          (0.0 – 1.0)
skill_score  = coverage
```

A bonus can be added for extra (non-required) skills, but v1 keeps it simple and explainable: **the score is driven by how much of the requirement is covered**.

### 5.2 Overall score

```
overall = w1 * keyword_score
        + w2 * semantic_score
        + w3 * skill_score
```

with default weights (configurable):

```
w1 = 0.3   (keyword / TF-IDF cosine)
w2 = 0.3   (semantic similarity)
w3 = 0.4   (skill coverage)
```

- All component scores are normalised to `[0, 1]`.
- Weights can be tuned in experiments (see Evaluation Plan).
- **Relative ranking:** when scores cluster, the UI shows percentile rank rather than raw score, so results are intuitive.

### 5.3 Example calculation

| Component | Value | Weight | Weighted |
|-----------|-------|--------|----------|
| Keyword (TF-IDF cosine) | 0.55 | 0.3 | 0.165 |
| Semantic (embedding cosine) | 0.61 | 0.3 | 0.183 |
| Skill coverage (4 of 5 required) | 0.80 | 0.4 | 0.320 |
| **Overall** | | | **0.668** |

Explanation shown to the user: *Matched skills: Python, pandas, scikit-learn, Git. Missing: Docker. Overall match 67% — strong fit, missing Docker.*

---

## 6. Technology Stack and Rationale

| Layer | Choice | Rationale |
|-------|--------|-----------|
| Language | **Python 3.11** | Standard for NLP; huge ecosystem; easy for evaluators to run |
| NLP library | **spaCy** | Fast tokenization, lemmatization, NER, EntityRuler for skills |
| Vectorization | **scikit-learn** | `TfidfVectorizer`, cosine similarity, evaluation metrics |
| Semantic embeddings (optional) | **Sentence-Transformers** (`all-MiniLM-L6-v2`) | Small model (~90 MB), good quality, runs offline |
| Data handling | **Pandas** | Clean, familiar tabular processing |
| UI | **Streamlit** | Zero-config web UI — good for demo during evaluation |
| API (optional) | **FastAPI** | Simple JSON endpoints, automatic docs |
| Experiments | **Jupyter Notebooks** | Interactive evaluation runs |

> **Why no restriction chosen?** The project brief has no tech restriction, so we pick the **simplest stack that demonstrates real NLP** — everything is open source and runs on a student laptop without paid services.

---

## 7. API Design

Optional REST API (FastAPI), mirroring the UI flows.

| Method | Endpoint | Request body | Response |
|--------|----------|--------------|----------|
| `GET` | `/health` | — | `{"status": "ok"}` |
| `POST` | `/api/match/job` | `{"job": "<text>", "resumes": ["<text>", ...]}` | Ranked candidates with scores + explanation |
| `POST` | `/api/match/candidate` | `{"resume": "<text>", "jobs": ["<text>", ...]}` | Ranked jobs with scores + explanation |
| `GET` | `/api/jobs/{id}` | — | Job record + required skills |

Each `MatchResult` is returned as JSON:

```json
{
  "candidate_id": "c7",
  "overall_score": 0.668,
  "keyword_score": 0.55,
  "semantic_score": 0.61,
  "skill_score": 0.80,
  "matched_skills": ["python", "pandas", "scikit-learn", "git"],
  "missing_skills": ["docker"],
  "rank": 1
}
```

---

## 8. Project Structure

```
Job-Matching-Assistant/
├── README.md
├── docs/
│   ├── PRD.md
│   ├── Technical_Design.md
│   ├── Evaluation_Plan.md
│   └── User_Guide.md
├── data/
│   ├── raw/                       ← original datasets
│   └── processed/                 ← cleaned data + skill profiles
├── src/
│   ├── __init__.py
│   ├── input_loader.py            ← Stage 1: read text/files
│   ├── preprocess.py              ← Stage 1: clean/tokenize/lemmatize
│   ├── extract.py                 ← Stage 2: skill extraction
│   ├── embed.py                   ← Stage 3: TF-IDF + embeddings
│   ├── scorer.py                  ← Stage 4-5: scoring
│   ├── ranker.py                  ← Stage 6: ranking + explanation
│   └── api.py                     ← FastAPI routes (optional)
├── app.py                         ← Streamlit demo UI
├── notebooks/
│   └── evaluation.ipynb           ← runs Evaluation_Plan experiments
├── tests/                         ← unit tests per module
└── requirements.txt
```

---

## 9. Future Enhancements

- Resume parsing from rich PDF/DOCX layouts (section-aware parsing).
- Fine-tuning a transformer model on a labelled match dataset.
- Experience/education-aware scoring (beyond skills).
- Feedback loop: recruiters mark matches, the system learns weights.
- Integration with an ATS via API.
- Multilingual support.
