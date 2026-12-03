"""Streamlit demo UI for the Job Description Matching Assistant.

Run with:  streamlit run app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the project root importable when launched via `streamlit run app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import DEFAULT_WEIGHTS, REAL_RESUMES_DIR, SAMPLE_JOBS_DIR, SAMPLE_RESUMES_DIR, TOP_K
from src.extract import extract_skills, load_dictionary
from src.input_loader import load_jobs, load_resumes, read_upload
from src.models import Candidate, Job
from src.scorer import match_job
from src.ranker import percentile_rank

st.set_page_config(page_title="Job Description Matching Assistant", layout="wide")

dictionary = load_dictionary()

st.title("Job Description Matching Assistant")
st.caption(
    "An NLP-based system that ranks candidates against job descriptions with "
    "explainable match scores."
)

# ---------------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    use_semantic = st.toggle("Semantic similarity (word vectors)", value=True)
    top_k = st.slider("Top-K results", 3, 20, TOP_K)

    st.divider()
    st.caption("Score weights (renormalized to sum to 1)")
    w_keyword = st.slider("Keyword weight", 0.0, 1.0, DEFAULT_WEIGHTS["keyword"], 0.05)
    w_semantic = st.slider("Semantic weight", 0.0, 1.0, DEFAULT_WEIGHTS["semantic"], 0.05)
    w_skill = st.slider("Skill weight", 0.0, 1.0, DEFAULT_WEIGHTS["skill"], 0.05)

weights = {"keyword": w_keyword, "semantic": w_semantic, "skill": w_skill}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalize_skills(text: str) -> set:
    """Parse a comma-separated skill list back into canonical skill names."""
    return extract_skills(text, dictionary)


def result_table(results, label_lookup, scores_as_pct=True):
    """Build a display DataFrame from MatchResults."""
    rows = []
    for r in results:
        matched = ", ".join(sorted(r.matched_skills)) or "—"
        missing = ", ".join(sorted(r.missing_skills)) or "—"
        rows.append(
            {
                "Rank": r.rank,
                label_lookup["item"]: label_lookup["get"](r),
                "Overall": f"{r.overall:.0%}",
                "Keyword": f"{r.keyword:.0%}",
                "Semantic": f"{r.semantic:.0%}",
                "Skill": f"{r.skill:.0%}",
                "Matched skills": matched,
                "Missing skills": missing,
                "_explanation": r.explanation,
            }
        )
    df = pd.DataFrame(rows)
    # Rank percentile so ties in raw scores are still intuitive
    df["Percentile"] = percentile_rank(df["Overall"].map(lambda s: float(s.rstrip("%")) / 100))
    return df


def show_results(df, key_prefix):
    display = df.drop(columns=["_explanation"])
    st.dataframe(display, width="stretch", hide_index=True)
    with st.expander("Show score explanations"):
        for _, row in df.iterrows():
            st.markdown(f"**{row[df.columns[1]]}** — {row['_explanation']}")
    top = df.iloc[0]
    st.success(f"**Top recommendation:** {top[df.columns[1]]} "
               f"({top['Overall']}) — percentile {top['Percentile']:.0f}")


# ---------------------------------------------------------------------------
# Flow selection
# ---------------------------------------------------------------------------
flow = st.radio(
    "Which flow do you need?",
    ["Job → Candidates (recruiter)", "Candidate → Jobs (job seeker)"],
    horizontal=True,
)

# ---------------------------------------------------------------------------
# Recruiter flow: one JD -> ranked candidates
# ---------------------------------------------------------------------------
if flow.startswith("Job"):

    st.subheader("1. Job description")
    use_sample_job = st.checkbox("Use a sample job description", value=True)
    if use_sample_job:
        sample_jobs = load_jobs(SAMPLE_JOBS_DIR)
        job_by_title = {j.title: j for j in sample_jobs}
        chosen = st.selectbox("Pick a sample job", list(job_by_title))
        job_text = job_by_title[chosen].description
        st.caption("Loaded from data/sample/jobs")
    else:
        job_text = st.text_area("Paste the job description", height=200)
        uploaded = st.file_uploader("or upload a JD file", type=["txt", "pdf", "docx"])
        if uploaded:
            job_text = read_upload(uploaded)

    if job_text and job_text.strip():
        detected = normalize_skills(job_text)
        edited = st.text_input(
            "Required skills detected — edit if needed (comma-separated)",
            value=", ".join(sorted(detected)),
        )
        required_skills = normalize_skills(edited)
        st.caption(f"**{len(required_skills)} required skills** will be used for matching.")

        st.subheader("2. Candidate resumes")
        res_source = st.radio(
            "Resume data source",
            ["Sample (synthetic)", "Real (Kaggle mirror)", "Upload your own files"],
            horizontal=True,
        )
        if res_source == "Real (Kaggle mirror)":
            candidates = load_resumes(REAL_RESUMES_DIR)
            st.caption(f"Loaded {len(candidates)} real resumes from data/real/resumes")
        elif res_source == "Upload your own files":
            uploads = st.file_uploader(
                "Upload candidate resumes",
                type=["txt", "pdf", "docx"],
                accept_multiple_files=True,
            )
            candidates = []
            if uploads:
                for u in uploads:
                    candidates.append(
                        Candidate(id=u.name, name=Path(u.name).stem, resume_text=read_upload(u))
                    )
                st.caption(f"Loaded {len(candidates)} uploaded resumes")
        else:
            candidates = load_resumes(SAMPLE_RESUMES_DIR)
            st.caption(f"Loaded {len(candidates)} sample resumes from data/sample/resumes")

        if use_semantic and len(candidates) > 50:
            st.info(
                "First match computes word vectors for every resume — this can take "
                "~30s for a large pool. Later matches reuse the vectors and are instant."
            )

        if st.button("Match candidates", type="primary"):
            if not candidates:
                st.warning("Add at least one resume before matching.")
            else:
                job = Job(
                    id=job_by_title[chosen].id if use_sample_job else "custom_job",
                    title=chosen if use_sample_job else "Custom job",
                    description=job_text,
                    required_skills=required_skills,
                )
                with st.spinner("Matching..."):
                    results = match_job(
                        job, candidates, weights=weights, top_k=top_k,
                        use_semantic=use_semantic,
                    )
                name_lookup = {c.id: c.name for c in candidates}
                df = result_table(
                    results,
                    {"item": "Candidate", "get": lambda r: name_lookup.get(r.candidate_id, r.candidate_id)},
                )
                show_results(df, "recruiter")

                with st.expander("Show extracted candidate skills"):
                    for c in candidates:
                        st.markdown(f"- **{c.name}**: {', '.join(sorted(c.skills)) or '—'}")

# ---------------------------------------------------------------------------
# Job-seeker flow: one resume -> ranked jobs
# ---------------------------------------------------------------------------
else:

    st.subheader("1. Your resume")
    use_sample_resume = st.checkbox("Use a sample resume", value=True)
    if use_sample_resume:
        sample_resumes = load_resumes(SAMPLE_RESUMES_DIR)
        by_name = {c.name: c for c in sample_resumes}
        chosen = st.selectbox("Pick a sample resume", list(by_name))
        resume_text = by_name[chosen].resume_text
        st.caption("Loaded from data/sample/resumes")
    else:
        resume_text = st.text_area("Paste your resume", height=200)
        uploaded = st.file_uploader("or upload your resume", type=["txt", "pdf", "docx"])
        if uploaded:
            resume_text = read_upload(uploaded)

    if resume_text and resume_text.strip():
        detected = normalize_skills(resume_text)
        edited = st.text_input(
            "Your skills detected — edit if needed (comma-separated)",
            value=", ".join(sorted(detected)),
        )
        candidate_skills = normalize_skills(edited)
        st.caption(f"**{len(candidate_skills)} skills** will be used for matching.")

        st.subheader("2. Jobs to compare against")
        use_sample_jobs = st.checkbox("Use all sample jobs", value=True)
        if use_sample_jobs:
            jobs = load_jobs(SAMPLE_JOBS_DIR)
            st.caption(f"Comparing against {len(jobs)} sample jobs")
        else:
            uploads = st.file_uploader(
                "Upload job descriptions", type=["txt", "pdf", "docx"], accept_multiple_files=True
            )
            jobs = []
            if uploads:
                for i, u in enumerate(uploads):
                    jobs.append(Job(id=u.name, title=Path(u.name).stem, description=read_upload(u)))

        if st.button("Find matching jobs", type="primary"):
            if not jobs:
                st.warning("Add at least one job description before matching.")
            else:
                candidate = Candidate(
                    id="me", name="You", resume_text=resume_text, skills=candidate_skills
                )
                scored = []
                with st.spinner("Matching..."):
                    for job in jobs:
                        res = match_job(
                            job, [candidate], weights=weights, top_k=None,
                            use_semantic=use_semantic,
                        )[0]
                        scored.append((job, res))
                scored.sort(key=lambda pair: pair[1].overall, reverse=True)
                scored = scored[:top_k]
                # re-rank after sorting across jobs
                for idx, (_, res) in enumerate(scored, start=1):
                    res.rank = idx
                df = result_table(
                    [res for _, res in scored],
                    {"item": "Job", "get": lambda r: next(
                        (j.title for j, jr in scored if jr is r), r.job_id
                    )},
                )
                show_results(df, "seeker")
