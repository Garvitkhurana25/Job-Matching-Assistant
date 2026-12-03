# Data Sources

Everything is **openly available and free to use for academic/educational purposes**. Sources are cited so nothing is misrepresented in the evaluation.

| Data | Source | Notes |
|------|--------|-------|
| **Real resumes** (`data/raw/resume_dataset.csv`, processed into `data/real/resumes/`) | The "Resume Dataset" (962 text resumes + category labels), fetched from Hugging Face: `Sachinkelenjaguri/Resume_dataset` — a mirror of the well-known **Kaggle "Resume Dataset"** | Download script: `scripts/download_real_data.py`. Reproducible, no authentication required. |
| **Synthetic job descriptions** (`data/sample/jobs/`) | Hand-written by the project team | 8 software/data roles, each with explicit required-skill lists (perfect ground truth for skill coverage). |
| **Synthetic resumes** (`data/sample/resumes/`) | Hand-written by the project team | Small demo set; includes deliberately irrelevant profiles (chef, accountant) to test ranking behaviour. |
| **Skill dictionary** (`data/processed/skills.json`) | Curated manually from common tech skill terms + aliases | ~78 canonical skills used for extraction. |

> The Kaggle "Resume Dataset" is commonly used for resume classification / NLP research and is distributed for academic use. If you download it directly from Kaggle in future, cite it as: *"Resume Dataset", Kaggle (snehasanock/resume-dataset).*
