# Job Description Matching Assistant

An **NLP-based system** that automatically matches **job descriptions (JDs)** with **candidate profiles (resumes)** and returns a transparent, explainable match score — so recruiters can shortlist candidates faster, and job seekers can find roles they actually fit.

> Academic NLP project. No restriction on technology. Built with classic + modern NLP techniques.

---

## What this project does (in simple words)

1. **Reads** a job description — its title, responsibilities, required skills, and experience level.
2. **Reads** candidate resumes — skills, experience, education.
3. **Extracts and normalizes** the important information (especially *skills*) from both documents.
4. **Compares** them using text similarity (TF-IDF) and semantic similarity (word/paragraph embeddings).
5. **Scores and ranks** candidates for a job — or jobs for a candidate.
6. **Explains** every score — which skills matched, which are missing, why the rank is what it is.

### Two supported flows

| Flow | Who uses it | Input | Output |
|------|-------------|-------|--------|
| **Job → Candidates** | Recruiter / HR | One job description + many resumes | Ranked list of best-fit candidates |
| **Candidate → Jobs** | Job seeker | One resume + many job descriptions | Ranked list of best-fit jobs |

---

## Documentation set

| Document | What it contains |
|----------|------------------|
| [`docs/PRD.md`](docs/PRD.md) | Product Requirements Document — problem, users, features, scope, requirements, success metrics |
| [`docs/Technical_Design.md`](docs/Technical_Design.md) | Architecture, NLP pipeline, data model, scoring algorithm, tech stack, API design |
| [`docs/Evaluation_Plan.md`](docs/Evaluation_Plan.md) | Datasets, ground-truth labelling, metrics (Precision / Recall / F1 / NDCG), baselines, acceptance criteria |
| [`docs/User_Guide.md`](docs/User_Guide.md) | Installation, running the app, and a full usage walkthrough |

---

## Build status ✅

**v1 is implemented and verified.** The full NLP pipeline (`src/`), a Streamlit demo UI (`app.py`), a bundled skill dictionary + sample data (`data/`), an evaluation script (`scripts/evaluate.py`) and a test suite (`tests/`) are all in place.

| Check | Result |
|-------|--------|
| Unit + integration tests | **36 passed** |
| Evaluation (sample labelled set, k=5) | Precision@5 **0.85**, Recall@5 **0.93**, NDCG@5 **0.998**, shortlist-F1 **0.89**, top-1 accuracy **8/8** |
| Evaluation (real resumes, category proxy, k=5) | Precision@5 **0.60**, NDCG@5 **0.85**, MRR **0.76**, top-1 accuracy **5/8** |
| Streamlit UI | Launches, both flows verified end-to-end (sample + real data) |

> **Real resumes:** a balanced subset of the Kaggle "Resume Dataset" (175 resumes,
> 7 per category) is bundled in `data/real/resumes/` (source cited in
> `data/SOURCES.md`). `scripts/evaluate_real.py` evaluates on it using a
> **category-based proxy** for relevance — real relevance would need human labels,
> so treat these numbers as a robustness check, not the headline metric.
> `scripts/download_real_data.py` re-downloads / resizes the subset.

### Quick start

```bash
python -m venv venv
# Windows:  venv\Scripts\activate   |  macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_md

streamlit run app.py          # open http://localhost:8501
pytest tests/ -q              # run the test suite
python scripts/evaluate.py    # sample-data evaluation (hand-labelled)
python scripts/evaluate_real.py   # real-resume evaluation (category proxy)
```

> Full install + usage details are in [`docs/User_Guide.md`](docs/User_Guide.md).

---

## Technology stack (recommended)

- **Language:** Python 3.11
- **Text processing:** spaCy (tokenization, lemmatization, Named Entity Recognition)
- **Similarity / features:** scikit-learn (TF-IDF, cosine similarity, ML models)
- **Semantic embeddings (optional upgrade):** Sentence-Transformers (e.g., `all-MiniLM-L6-v2`)
- **Data handling:** Pandas
- **Demo UI:** Streamlit (quick, zero-config web interface)
- **API layer (optional):** FastAPI
- **Experiments:** Jupyter Notebooks

---

## Repository layout (proposed)

```
Job-Matching-Assistant/
├── README.md                      ← you are here
├── docs/
│   ├── PRD.md
│   ├── Technical_Design.md
│   ├── Evaluation_Plan.md
│   └── User_Guide.md
├── data/
│   ├── raw/                       ← original resume + JD datasets
│   └── processed/                 ← cleaned / extracted data
├── src/
│   ├── preprocess.py              ← text cleaning, tokenization, lemmatization
│   ├── extract.py                 ← skill / entity extraction
│   ├── embed.py                   ← TF-IDF vectors + sentence embeddings
│   ├── scorer.py                  ← matching & scoring logic
│   ├── ranker.py                  ← ranking / retrieval
│   └── api.py                     ← optional FastAPI endpoints
├── app.py                         ← Streamlit demo UI
├── notebooks/
│   └── experiments.ipynb          ← evaluation experiments
└── requirements.txt
```

---

## A one-line summary for your evaluation

> The Job Description Matching Assistant is an NLP application that converts unstructured job postings and resumes into structured skill profiles, then ranks candidates against jobs using a hybrid of keyword-based (TF-IDF) and semantic (embedding-based) similarity, producing explainable match scores.
