"""Streamlit UI for the Job Description Matching Assistant.

Run with:  streamlit run app.py
"""

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the project root importable when launched via `streamlit run app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import DEFAULT_WEIGHTS, REAL_RESUMES_DIR, SAMPLE_JOBS_DIR, SAMPLE_RESUMES_DIR, TOP_K
from src.experience import experience_status, extract_years, skill_gap
from src.extract import extract_skills, load_dictionary
from src.input_loader import load_jobs, load_resumes, read_upload
from src.models import Candidate, Job
from src.ranker import percentile_rank
from src.scorer import match_job

st.set_page_config(
    page_title="Job Matching Assistant", page_icon="🎯", layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
:root { --accent:#4f46e5; --good:#16a34a; --mid:#d97706; --low:#dc2626;
        --card:rgba(127,127,127,.08); --line:rgba(127,127,127,.22); --muted:rgba(127,127,127,.95); }
.block-container { padding-top: 2rem; max-width: 1200px; }
.hero { padding: 28px 32px; border-radius: 18px; color:#fff; margin-bottom: 18px;
        background: linear-gradient(120deg,#4f46e5 0%,#7c3aed 55%,#db2777 100%); }
.hero h1 { margin:0; font-size: 2rem; font-weight:700; color:#fff; padding:0; }
.hero p { margin:6px 0 0; opacity:.92; font-size:1.02rem; color:#fff; }
.pills { margin-top:14px; display:flex; gap:8px; flex-wrap:wrap; }
.pill { background:rgba(255,255,255,.18); padding:4px 12px; border-radius:999px; font-size:.8rem; color:#fff; }
.step { display:flex; align-items:center; gap:10px; margin:14px 0 8px; font-weight:650; font-size:1.1rem; }
.step .n { background:var(--accent); color:#fff; width:26px; height:26px; border-radius:50%;
           display:inline-flex; align-items:center; justify-content:center; font-size:.85rem; }
.chip { display:inline-block; padding:2px 10px; margin:2px 4px 2px 0; border-radius:999px;
        font-size:.78rem; border:1px solid var(--line); }
.chip.ok { background:rgba(22,163,74,.14); color:var(--good); border-color:rgba(22,163,74,.35); }
.chip.miss { background:rgba(220,38,38,.12); color:var(--low); border-color:rgba(220,38,38,.3); }
.chip.neutral { background:rgba(79,70,229,.12); color:var(--accent); border-color:rgba(79,70,229,.3); }
.card { border:1px solid var(--line); background:var(--card); border-radius:14px;
        padding:16px 18px; margin:10px 0; }
.card.top { border-color:var(--accent); box-shadow:0 0 0 1px var(--accent) inset; }
.card-head { display:flex; align-items:center; gap:14px; }
.rank { font-weight:700; width:38px; height:38px; border-radius:10px; flex:none; color:#fff;
        display:flex; align-items:center; justify-content:center; background:#64748b; }
.rank.r1 { background:linear-gradient(135deg,#f59e0b,#d97706); }
.rank.r2 { background:linear-gradient(135deg,#94a3b8,#64748b); }
.rank.r3 { background:linear-gradient(135deg,#c2845b,#92573a); }
.title { font-weight:650; font-size:1.05rem; flex:1; min-width:0; overflow-wrap:anywhere; }
.sub { color:var(--muted); font-size:.8rem; font-weight:400; }
.score { font-size:1.7rem; font-weight:750; }
.bars { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:14px 0 8px; }
.bar-label { display:flex; justify-content:space-between; font-size:.78rem; color:var(--muted); }
.bar { height:7px; border-radius:99px; background:var(--line); overflow:hidden; margin-top:3px; }
.bar > div { height:100%; border-radius:99px; }
.sk-title { font-size:.75rem; text-transform:uppercase; letter-spacing:.05em; color:var(--muted);
            margin:10px 0 2px; }
.expl { font-size:.88rem; color:var(--muted); margin-top:10px; border-top:1px dashed var(--line); padding-top:8px; }
.metric { border:1px solid var(--line); background:var(--card); border-radius:14px; padding:14px 18px; }
.metric .v { font-size:1.6rem; font-weight:700; }
.metric .v.sm { font-size:1.15rem; }
.metric .l { font-size:.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }
.chip.warn { background:rgba(217,119,6,.14); color:var(--mid); border-color:rgba(217,119,6,.35); }
.empty { text-align:center; padding:34px; border:1px dashed var(--line); border-radius:14px; color:var(--muted); }
@media (max-width: 700px) { .bars { grid-template-columns:1fr; } .hero h1 { font-size:1.5rem; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

dictionary = load_dictionary()
esc = html.escape


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalize_skills(text: str) -> set:
    """Parse a comma-separated skill list back into canonical skill names."""
    return extract_skills(text, dictionary)


def colour(score: float) -> str:
    return "var(--good)" if score >= 0.6 else "var(--mid)" if score >= 0.35 else "var(--low)"


def chips(skills, kind) -> str:
    if not skills:
        return '<span class="sub">none</span>'
    return "".join(f'<span class="chip {kind}">{esc(s)}</span>' for s in sorted(skills))


def bar(label, value) -> str:
    return (
        f'<div><div class="bar-label"><span>{label}</span><span>{value:.0%}</span></div>'
        f'<div class="bar"><div style="width:{value * 100:.0f}%;background:{colour(value)}"></div></div></div>'
    )


def metric(label, value, small=False) -> str:
    return (f'<div class="metric"><div class="l">{label}</div>'
            f'<div class="v{" sm" if small else ""}">{value}</div></div>')


def step(n, text):
    st.markdown(f'<div class="step"><span class="n">{n}</span>{text}</div>', unsafe_allow_html=True)


def exp_badge(required, actual) -> str:
    """Badge comparing years of experience asked for vs. found."""
    status = experience_status(required, actual)
    if status == "unknown":
        return ""
    kind, icon = ("ok", "✓") if status == "meets" else ("warn", "▲")
    return (f'<div class="sk-title">Experience</div><span class="chip {kind}">{icon} '
            f'{actual} yrs found · {required} yrs required</span>')


def result_card(r, name, percentile, extra="") -> str:
    rk = f"r{r.rank}" if r.rank <= 3 else ""
    return f"""
<div class="card {'top' if r.rank == 1 else ''}">
  <div class="card-head">
    <div class="rank {rk}">{r.rank}</div>
    <div class="title">{esc(str(name))}<div class="sub">Percentile {percentile:.0f} · {len(r.matched_skills)} matched / {len(r.missing_skills)} missing skills</div></div>
    <div class="score" style="color:{colour(r.overall)}">{r.overall:.0%}</div>
  </div>
  <div class="bars">{bar('Keyword', r.keyword)}{bar('Semantic', r.semantic)}{bar('Skill fit', r.skill)}</div>
  <div class="sk-title">Matched skills</div>{chips(r.matched_skills, 'ok')}
  <div class="sk-title">Missing skills</div>{chips(r.missing_skills, 'miss')}
  {extra}
  <div class="expl">💡 {esc(r.explanation)}</div>
</div>"""


def show_results(results, names, item_label, extras=None):
    """Render summary metrics, ranked cards and a downloadable table."""
    extras = extras or [""] * len(results)
    pct = percentile_rank([r.overall for r in results])
    avg = sum(r.overall for r in results) / len(results)

    c1, c2, c3 = st.columns(3)
    c1.markdown(metric(f"Top {item_label.lower()}", esc(str(names[0])), small=True), unsafe_allow_html=True)
    c2.markdown(metric("Best score", f"{results[0].overall:.0%}"), unsafe_allow_html=True)
    c3.markdown(metric("Average score", f"{avg:.0%}"), unsafe_allow_html=True)

    tab_cards, tab_table = st.tabs(["🏆 Ranked results", "📋 Table / export"])
    with tab_cards:
        for r, n, p, x in zip(results, names, pct, extras):
            st.markdown(result_card(r, n, p, x), unsafe_allow_html=True)
    with tab_table:
        df = pd.DataFrame({
            "Rank": [r.rank for r in results], item_label: names,
            "Overall %": [round(r.overall * 100, 1) for r in results],
            "Keyword %": [round(r.keyword * 100, 1) for r in results],
            "Semantic %": [round(r.semantic * 100, 1) for r in results],
            "Skill %": [round(r.skill * 100, 1) for r in results],
            "Percentile": pct,
            "Matched skills": [", ".join(sorted(r.matched_skills)) for r in results],
            "Missing skills": [", ".join(sorted(r.missing_skills)) for r in results],
        })
        st.dataframe(
            df, hide_index=True, width="stretch",
            column_config={c: st.column_config.ProgressColumn(c, min_value=0, max_value=100, format="%.0f%%")
                           for c in ["Overall %", "Keyword %", "Semantic %", "Skill %"]},
        )
        st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode(), "matches.csv", "text/csv", key=f"dl_{item_label}")


def skills_editor(text, label, key):
    detected = normalize_skills(text)
    st.markdown(f"**{label}**")
    st.markdown(chips(detected, "neutral") if detected else '<span class="sub">No known skills detected</span>',
                unsafe_allow_html=True)
    edited = st.text_input("Edit skills (comma-separated)", value=", ".join(sorted(detected)),
                           key=f"{key}_{hash(text)}")
    skills = normalize_skills(edited)
    st.caption(f"{len(skills)} skills will be used for matching.")
    return skills


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    use_semantic = st.toggle("Semantic similarity (word vectors)", value=True,
                             help="Adds meaning-based matching on top of keywords. Slower on large pools.")
    top_k = st.slider("Results to show", 3, 20, TOP_K)

    with st.expander("Score weights"):
        st.caption("Automatically renormalized to sum to 1.")
        w_keyword = st.slider("Keyword (TF-IDF)", 0.0, 1.0, DEFAULT_WEIGHTS["keyword"], 0.05)
        w_semantic = st.slider("Semantic", 0.0, 1.0, DEFAULT_WEIGHTS["semantic"], 0.05)
        w_skill = st.slider("Skill overlap", 0.0, 1.0, DEFAULT_WEIGHTS["skill"], 0.05)
    st.divider()
    st.caption("🟢 ≥ 60% strong · 🟠 35–60% partial · 🔴 < 35% weak")

weights = {"keyword": w_keyword, "semantic": w_semantic, "skill": w_skill}

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """<div class="hero"><h1>🎯 Job Matching Assistant</h1>
<p>Explainable NLP matching between job descriptions and resumes — see exactly why each score is what it is.</p>
<div class="pills"><span class="pill">TF-IDF keywords</span><span class="pill">Semantic vectors</span>
<span class="pill">Skill extraction</span><span class="pill">Transparent scoring</span></div></div>""",
    unsafe_allow_html=True,
)

tab_rec, tab_seek = st.tabs(["🧑‍💼 Recruiter: Job → Candidates", "🙋 Job seeker: Candidate → Jobs"])

# ---------------------------------------------------------------------------
# Recruiter flow
# ---------------------------------------------------------------------------
with tab_rec:
    left, right = st.columns(2, gap="large")
    with left:
        step(1, "Job description")
        src = st.segmented_control("Source", ["Sample", "Paste / upload"], default="Sample",
                                   key="rec_job_src") or "Sample"
        job_id, job_title = "custom_job", "Custom job"
        if src == "Sample":
            job_by_title = {j.title: j for j in load_jobs(SAMPLE_JOBS_DIR)}
            chosen = st.selectbox("Pick a sample job", list(job_by_title))
            job_text = job_by_title[chosen].description
            job_id, job_title = job_by_title[chosen].id, chosen
            with st.expander("Preview job description"):
                st.text(job_text)
        else:
            job_text = st.text_area("Paste the job description", height=200)
            up = st.file_uploader("…or upload a JD file", type=["txt", "pdf", "docx"], key="rec_jd_up")
            if up:
                job_text = read_upload(up)
    with right:
        step(2, "Candidate resumes")
        res_source = st.segmented_control("Source", ["Sample", "Real (Kaggle)", "Upload"], default="Sample",
                                          key="rec_res_src") or "Sample"
        if res_source == "Real (Kaggle)":
            candidates = load_resumes(REAL_RESUMES_DIR)
        elif res_source == "Upload":
            uploads = st.file_uploader("Upload candidate resumes", type=["txt", "pdf", "docx"],
                                       accept_multiple_files=True, key="rec_res_up")
            candidates = [Candidate(id=u.name, name=Path(u.name).stem, resume_text=read_upload(u))
                          for u in (uploads or [])]
        else:
            candidates = load_resumes(SAMPLE_RESUMES_DIR)
        st.markdown(metric("Resumes loaded", len(candidates)), unsafe_allow_html=True)
        if use_semantic and len(candidates) > 50:
            st.info("First semantic match computes vectors for every resume (~30s). Later matches are instant.")

    if job_text and job_text.strip():
        step(3, "Required skills")
        required_skills = skills_editor(job_text, "Detected in job description", "rec_sk")

        if st.button("🔍 Match candidates", type="primary", key="rec_go"):
            if not candidates:
                st.warning("Add at least one resume before matching.")
            else:
                job = Job(id=job_id, title=job_title, description=job_text, required_skills=required_skills)
                with st.spinner("Matching candidates…"):
                    results = match_job(job, candidates, weights=weights, top_k=top_k, use_semantic=use_semantic)
                lookup = {c.id: c.name for c in candidates}
                st.session_state["rec_out"] = (
                    results, [lookup.get(r.candidate_id, r.candidate_id) for r in results],
                    [(c.name, c.skills) for c in candidates],
                    {c.id: extract_years(c.resume_text) for c in candidates},
                    extract_years(job_text),
                )
        if "rec_out" in st.session_state:
            results, names, cand_skills, years, req_years = st.session_state["rec_out"]
            st.divider()
            st.markdown("## Results")
            show_results(results, names, "Candidate",
                         [exp_badge(req_years, years.get(r.candidate_id)) for r in results])
            with st.expander("Extracted skills for every candidate"):
                for n, sk in cand_skills:
                    st.markdown(f"**{esc(n)}** " + chips(sk, "neutral"), unsafe_allow_html=True)
    else:
        st.markdown('<div class="empty">Select or paste a job description to get started.</div>',
                    unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Job-seeker flow
# ---------------------------------------------------------------------------
with tab_seek:
    left, right = st.columns(2, gap="large")
    with left:
        step(1, "Your resume")
        src = st.segmented_control("Source", ["Sample", "Paste / upload"], default="Sample",
                                   key="seek_res_src") or "Sample"
        if src == "Sample":
            by_name = {c.name: c for c in load_resumes(SAMPLE_RESUMES_DIR)}
            chosen_r = st.selectbox("Pick a sample resume", list(by_name))
            resume_text = by_name[chosen_r].resume_text
            with st.expander("Preview resume"):
                st.text(resume_text)
        else:
            resume_text = st.text_area("Paste your resume", height=200)
            up = st.file_uploader("…or upload your resume", type=["txt", "pdf", "docx"], key="seek_res_up")
            if up:
                resume_text = read_upload(up)
    with right:
        step(2, "Jobs to compare against")
        jsrc = st.segmented_control("Source", ["Sample jobs", "Upload"], default="Sample jobs",
                                    key="seek_job_src") or "Sample jobs"
        if jsrc == "Sample jobs":
            jobs = load_jobs(SAMPLE_JOBS_DIR)
        else:
            uploads = st.file_uploader("Upload job descriptions", type=["txt", "pdf", "docx"],
                                       accept_multiple_files=True, key="seek_job_up")
            jobs = [Job(id=u.name, title=Path(u.name).stem, description=read_upload(u)) for u in (uploads or [])]
        st.markdown(metric("Jobs loaded", len(jobs)), unsafe_allow_html=True)

    if resume_text and resume_text.strip():
        step(3, "Your skills")
        candidate_skills = skills_editor(resume_text, "Detected in your resume", "seek_sk")

        if st.button("🔍 Find matching jobs", type="primary", key="seek_go"):
            if not jobs:
                st.warning("Add at least one job description before matching.")
            else:
                me = Candidate(id="me", name="You", resume_text=resume_text, skills=candidate_skills)
                scored = []
                with st.spinner("Comparing against jobs…"):
                    for job in jobs:
                        res = match_job(job, [me], weights=weights, top_k=None, use_semantic=use_semantic)[0]
                        scored.append((job, res))
                scored.sort(key=lambda p: p[1].overall, reverse=True)
                scored = scored[:top_k]
                for i, (_, res) in enumerate(scored, start=1):
                    res.rank = i
                my_years = extract_years(resume_text)
                st.session_state["seek_out"] = (
                    [r for _, r in scored], [j.title for j, _ in scored],
                    [exp_badge(extract_years(j.description), my_years) for j, _ in scored],
                    skill_gap([r.missing_skills for _, r in scored]),
                )
        if "seek_out" in st.session_state:
            results, names, extras, gap = st.session_state["seek_out"]
            st.divider()
            st.markdown("## Results")
            if gap:
                st.markdown("### 📚 Skills to learn next")
                st.caption("Most frequently missing skills across your top matching jobs.")
                st.markdown("".join(f'<span class="chip miss">{esc(sk)} · {n} job{"s" if n > 1 else ""}</span>'
                                    for sk, n in gap), unsafe_allow_html=True)
            else:
                st.success("You cover every required skill in your top matches. 🎉")
            show_results(results, names, "Job", extras)
    else:
        st.markdown('<div class="empty">Select or paste your resume to get started.</div>',
                    unsafe_allow_html=True)
