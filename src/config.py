"""Central configuration: paths, scoring defaults, model name."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Paths -------------------------------------------------------------
SKILLS_PATH = PROJECT_ROOT / "data" / "processed" / "skills.json"
SAMPLE_JOBS_DIR = PROJECT_ROOT / "data" / "sample" / "jobs"
SAMPLE_RESUMES_DIR = PROJECT_ROOT / "data" / "sample" / "resumes"
REAL_RESUMES_DIR = PROJECT_ROOT / "data" / "real" / "resumes"
GROUND_TRUTH_PATH = PROJECT_ROOT / "data" / "processed" / "ground_truth.csv"
RAW_RESUME_CSV = PROJECT_ROOT / "data" / "raw" / "resume_dataset.csv"

# --- Scoring defaults ---------------------------------------------------
# overall = w.keyword * keyword + w.semantic * semantic + w.skill * skill
DEFAULT_WEIGHTS = {"keyword": 0.3, "semantic": 0.3, "skill": 0.4}
TOP_K = 10

# --- spaCy --------------------------------------------------------------
SPACY_MODEL = "en_core_web_md"
