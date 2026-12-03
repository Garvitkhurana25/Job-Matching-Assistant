"""Input ingestion: read job descriptions and resumes from text/files.

Supported file types: ``.txt``, ``.pdf``, ``.docx``. PDF/DOCX support is
best-effort and requires ``pypdf`` / ``python-docx``.
"""

from pathlib import Path

from .config import SAMPLE_JOBS_DIR, SAMPLE_RESUMES_DIR
from .models import Candidate, Job


# ---------------------------------------------------------------------------
# File readers
# ---------------------------------------------------------------------------
def _read_txt(path: Path) -> str:
    for enc in ("utf-8", "latin-1"):
        try:
            return Path(path).read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return Path(path).read_text(encoding="latin-1", errors="replace")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to read PDF files. Install with: pip install pypdf"
        ) from exc
    reader = PdfReader(str(path))
    pages = [page.extract_text() for page in reader.pages]
    return "\n".join(p for p in pages if p)


def _read_docx(path: Path) -> str:
    try:
        import docx
    except ImportError as exc:
        raise ImportError(
            "python-docx is required to read DOCX files. "
            "Install with: pip install python-docx"
        ) from exc
    document = docx.Document(str(path))
    return "\n".join(p.text for p in document.paragraphs)


def read_text_file(path) -> str:
    """Read a ``.txt`` / ``.pdf`` / ``.docx`` file into plain text."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return _read_txt(path)
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    raise ValueError(f"Unsupported file type '{suffix}' (supported: .txt, .pdf, .docx)")


def read_upload(uploaded_file) -> str:
    """Read a Streamlit ``UploadedFile`` into plain text."""
    from io import BytesIO

    suffix = Path(uploaded_file.name).suffix.lower()
    data = uploaded_file.getvalue()

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("pypdf is required to read PDF files.") from exc
        reader = PdfReader(BytesIO(data))
        return "\n".join(p for p in (page.extract_text() for page in reader.pages) if p)

    if suffix == ".docx":
        try:
            import docx
        except ImportError as exc:
            raise ImportError("python-docx is required to read DOCX files.") from exc
        document = docx.Document(BytesIO(data))
        return "\n".join(p.text for p in document.paragraphs)

    # .txt (and anything else) → decode as text
    return data.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Loaders for the bundled sample data
# ---------------------------------------------------------------------------
def load_jobs(directory=None) -> list:
    """Load every ``.txt`` file in *directory* as a Job."""
    directory = Path(directory) if directory else SAMPLE_JOBS_DIR
    jobs = []
    for path in sorted(directory.glob("*.txt")):
        title = path.stem.replace("_", " ").title()
        jobs.append(
            Job(
                id=path.stem,
                title=title,
                description=path.read_text(encoding="utf-8", errors="replace"),
            )
        )
    return jobs


def load_resumes(directory=None) -> list:
    """Load every ``.txt`` file in *directory* as a Candidate."""
    directory = Path(directory) if directory else SAMPLE_RESUMES_DIR
    candidates = []
    for path in sorted(directory.glob("*.txt")):
        candidates.append(
            Candidate(
                id=path.stem,
                name=path.stem.replace("_", " ").title(),
                resume_text=path.read_text(encoding="utf-8", errors="replace"),
            )
        )
    return candidates
