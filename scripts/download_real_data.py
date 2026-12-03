"""Download a real resume dataset and convert it to the pipeline's .txt format.

Source: the "Resume Dataset" (962 text resumes + category labels), mirrored on
Hugging Face at `Sachinkelenjaguri/Resume_dataset`. This is the same data as
the well-known Kaggle dataset. No authentication required.

What it does:
  1. Fetches every row from the Hugging Face datasets-server API.
  2. Saves the raw data to `data/raw/resume_dataset.csv` (source of truth).
  3. Converts a balanced subset into per-resume `.txt` files under
     `data/real/resumes/`, named `<Category>__<index>.txt`.

Usage:
    python scripts/download_real_data.py --per-category 12
    python scripts/download_real_data.py --categories "Data Science,DevOps" --per-category 25
"""

import argparse
import csv
import html
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASET = "Sachinkelenjaguri/Resume_dataset"
CONFIG = "default"
SPLIT = "train"
PAGE_SIZE = 100  # datasets-server max rows per request


def fetch_rows():
    """Fetch all rows from the HF datasets-server API."""
    rows = []
    offset = 0
    while True:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={DATASET}&config={CONFIG}&split={SPLIT}"
            f"&offset={offset}&length={PAGE_SIZE}"
        )
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = json.load(resp)
        batch = data.get("rows", [])
        rows.extend(r["row"] for r in batch)
        total = data.get("num_rows_total", 0)
        offset += len(batch)
        if offset >= total or not batch:
            break
    return rows


def clean_text(text):
    """Light cleanup: unescape HTML, normalise whitespace, keep it readable."""
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def safe_name(category):
    return re.sub(r"[^\w\-]+", "_", category.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-category", type=int, default=12,
                        help="max resumes to keep per category")
    parser.add_argument("--categories", default=None,
                        help="optional comma-separated whitelist of categories")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "real")
    args = parser.parse_args()

    raw_csv = ROOT / "data" / "raw" / "resume_dataset.csv"
    out_dir = args.out / "resumes"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {DATASET} ...")
    rows = fetch_rows()
    print(f"Fetched {len(rows)} resumes total.")

    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Category", "Resume"])
        for r in rows:
            writer.writerow([r.get("Category", ""), r.get("Resume", "")])
    print(f"Raw data saved to {raw_csv}")

    # Count categories
    counts = {}
    for r in rows:
        cat = r.get("Category") or "Unknown"
        counts[cat] = counts.get(cat, 0) + 1
    print("\nCategory counts:")
    for cat in sorted(counts):
        print(f"  {cat:<28} {counts[cat]:>4}")

    # Optional category whitelist
    whitelist = None
    if args.categories:
        whitelist = {c.strip() for c in args.categories.split(",") if c.strip()}

    # Balanced subsample: keep up to `per-category` per category
    kept = {}
    selected = []
    for r in rows:
        cat = r.get("Category") or "Unknown"
        if whitelist is not None and cat not in whitelist:
            continue
        if kept.get(cat, 0) >= args.per_category:
            continue
        kept[cat] = kept.get(cat, 0) + 1
        selected.append(r)

    # Convert to per-resume .txt files (clear the output dir first)
    for old in out_dir.glob("*.txt"):
        old.unlink()
    for i, r in enumerate(selected):
        cat = r.get("Category") or "Unknown"
        text = clean_text(r.get("Resume") or "")
        filename = out_dir / f"{safe_name(cat)}__{i:04d}.txt"
        filename.write_text(text, encoding="utf-8")

    print(f"\nWrote {len(selected)} resumes to {out_dir}")
    print(f"  categories: {len(kept)} | per-category budget: {args.per_category}")


if __name__ == "__main__":
    main()
