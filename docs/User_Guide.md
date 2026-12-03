# User Guide

## Job Description Matching Assistant

| Field | Value |
|-------|-------|
| **Version** | 1.0 |
| **Date** | 2026-08-07 |
| **Audience** | Users (recruiters, job seekers) and evaluators running the demo |
| **Related docs** | [PRD.md](PRD.md) · [Technical_Design.md](Technical_Design.md) · [Evaluation_Plan.md](Evaluation_Plan.md) |

---

## Table of Contents

1. [What you can do with this app](#1-what-you-can-do-with-this-app)
2. [Prerequisites](#2-prerequisites)
3. [Installation](#3-installation)
4. [Running the app](#4-running-the-app)
5. [Usage — Recruiter flow](#5-usage--recruiter-flow)
6. [Usage — Job-seeker flow](#6-usage--job-seeker-flow)
7. [Reading the results](#7-reading-the-results)
8. [Configuration](#8-configuration)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. What you can do with this app

- **Recruiters:** paste a job description, upload a batch of resumes, and get a **ranked list of best-fit candidates** with a match score and explanation for each.
- **Job seekers:** upload your resume, compare it against a set of job descriptions, and see **which roles you fit best** and which skills you are missing.

Everything runs locally — no data leaves your machine.

---

## 2. Prerequisites

- **Python 3.11** installed (download from python.org if needed).
- An internet connection is needed only for the **first** install (to download packages and spaCy model).

---

## 3. Installation

Open a terminal in the project folder and run:

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv

# 2. Activate it
#    Windows (Command Prompt):
venv\Scripts\activate
#    Windows (PowerShell):
venv\Scripts\Activate.ps1
#    macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the spaCy English model
python -m spacy download en_core_web_sm
```

`requirements.txt` includes (at minimum):

```
spacy
pandas
scikit-learn
streamlit
```

Optional (add only if using semantic embeddings):

```
sentence-transformers
fastapi
uvicorn
```

---

## 4. Running the app

### Web UI (recommended for demo)

```bash
streamlit run app.py
```

Your browser opens at `http://localhost:8501`. You will see the two flows in the sidebar.

### Optional API

```bash
uvicorn src.api:app --reload
```

API docs available at `http://localhost:8000/docs`.

### Evaluation scripts

```bash
# Run all unit/integration tests
pytest tests/

# Run the evaluation notebook
jupyter notebook notebooks/evaluation.ipynb
```

---

## 5. Usage — Recruiter flow

1. Open the app and choose **"Job → Candidates"** from the sidebar.
2. **Enter the job description** — paste the text or upload a `.txt` / `.pdf` / `.docx` file. The app shows the extracted **required skills** for you to verify.
3. **Upload resumes** — add one or many resumes (text or files). The app shows the skills extracted from each.
4. Click **"Match"**.
5. A **ranked table** appears:

   | Rank | Candidate | Overall score | Matched skills | Missing skills |
   |------|-----------|---------------|----------------|----------------|
   | 1 | `resume_04.pdf` | 0.85 | python, pandas, git | Docker |
   | 2 | `resume_11.pdf` | 0.71 | python, scikit-learn | Docker, SQL |
   | … | … | … | … | … |

6. Click any candidate to expand the **score breakdown** (keyword score, semantic score, skill score).

> If you see many similar scores, use the **percentile rank** column — the top 10% is a better shortlist than a raw-score cutoff.

---

## 6. Usage — Job-seeker flow

1. Choose **"Candidate → Jobs"** from the sidebar.
2. **Upload your resume** — paste text or upload a file.
3. Review the **skills the app detected** on you. If something is wrong, edit the skill list before matching (or note it and improve the extractor).
4. Provide the **job descriptions** to compare against (a folder of files, or a text list).
5. Click **"Match"**.
6. See **ranked jobs**: best-fit first, each with your matched skills and the skills you are missing for that role.

---

## 7. Reading the results

Each match result has four parts:

| Component | Meaning |
|-----------|---------|
| **Keyword score** (0–1) | How much the *exact words* overlap (TF-IDF cosine) |
| **Semantic score** (0–1) | How much the *meaning* overlaps (embeddings, if enabled) |
| **Skill score** (0–1) | What fraction of required skills the candidate has |
| **Overall score** (0–1) | Weighted combination of the above (default weights 0.3 / 0.3 / 0.4) |

**Matched skills** are the intersection of the JD's required skills and the candidate's skills.
**Missing skills** are required skills the candidate does not have.

> Rule of thumb: overall ≥ 0.7 = strong fit; 0.4–0.7 = partial; < 0.4 = weak.

---

## 8. Configuration

| Setting | Where | Default |
|---------|-------|---------|
| Weights (w1, w2, w3) | `src/scorer.py` or app sidebar | 0.3 / 0.3 / 0.4 |
| Top-K results | App sidebar | 10 |
| Semantic embeddings on/off | App sidebar | Off (TF-IDF only) |
| Skill dictionary | `data/processed/skills.json` | Ships with seed data |
| Preprocessing steps | `src/preprocess.py` | All on |

---

## 9. Troubleshooting

| Problem | Likely cause | Fix |
|---------|--------------|-----|
| `spacy` import error | Model not downloaded | `python -m spacy download en_core_web_sm` |
| PDF text comes out empty | Scanned/image PDF | Use text PDFs, or paste the text directly |
| All scores are ~0 | Texts too different, or wrong file read | Check the extracted skills are correct |
| Very slow with 100s of resumes | Embeddings enabled on a small laptop | Turn embeddings off; TF-IDF is much faster |
| Port 8501 in use | Another Streamlit running | `streamlit run app.py --server.port 8502` |
| Skill "Python" not detected | Not in dictionary, no NER pattern | Add it to `data/processed/skills.json` |

---

*End of User Guide.*
