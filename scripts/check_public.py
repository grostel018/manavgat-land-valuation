"""Check a folder (and its git history) before it is published: no private listing data may be in it.

    .venv\\Scripts\\python scripts/check_public.py PATH [--history] [--listings data/listings]

The brief: "Don't publish the raw listing data ... Keep the URLs and İlan No in the private report appendix,
not on GitHub", and "Do not record seller names or phone numbers". Run it on the public copy (and with
--history on the rewritten history) before pushing; it must report nothing.

It looks for
  * every real İlan No of our listings (read from the private listing CSVs) and listing URLs with a real number,
  * Turkish mobile numbers (0 (5xx) xxx xx xx) other than the made-up test numbers,
  * private files or folders (cleaning corrections, private index, local settings, assistant files, and any file in
    data/listings/ except its README and listing CSVs already cut down to the public columns),
  * CSV files whose header has a private column (ilan_no, url, block_no, parcel_no, notes, collector),
  * real İlan Nos stored inside binary files (model bundles, parquet, GeoPackage) and the text of PDFs
    (with pdftotext, which comes with Git for Windows; a PDF is reported as unchecked without it).
Exit code 1 if anything is found.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PRIVATE_PATHS = ["data/listings/", "data/cleaning/", "private/", "settings.toml", "private_point_index.csv", "private_build_report.json",
                 "regression_dataset_private.csv", "regression_dataset_public.csv", "CLAUDE.md", "AGENTS.md", "GEMINI.md", "docs/agents/", ".scratch/",
                 ".claude/", ".cursor/", "graphify-out/", ".aider", ".impeccable/",  # assistant / tool files: not part of the project
                 # team working notes, the report draft (handed in separately) and the team-only Testing page
                 "docs/PLAN.md", "docs/STATUS.md", "docs/TEAM_GUIDE.md", "docs/COLLECTOR_GUIDE.md", "docs/test_notes_benicha.md",
                 "docs/REPORT.md", "docs/REPORT.html", "docs/REPORT.pdf", "scripts/build_report.py", "app/app_pages/testing.py",
                 # the listing entry form and its sync / quick-fill code and tests: team tools, not published
                 "collector/", "valuation/sync.py", "tests/test_collector_app.py", "tests/test_sync.py", "tests/test_quick_fill.py"]
PRIVATE_COLUMNS = {"ilan_no", "url", "block_no", "parcel_no", "notes", "collector"}
# A listing CSV may be published once it is cut down to these columns (brief: coordinates, price, m², imar, dates);
# scripts/make_public_copy.py cuts every version of them. Any other file under data/listings/ stays private.
PUBLIC_LISTING_COLUMNS = {"listing_date", "source", "price_tl", "area_m2", "unit_tl_m2", "zoning_site", "far",
                          "max_height_m", "title_deed_site", "shared_title", "listed_by_site", "neighbourhood",
                          "latitude", "longitude", "location_precision", "collected_on"}
LISTINGS_FOLDER = "data/listings/"
SKIP_BINARY = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2", ".ttf"}
# Not inside a longer number: "0.05377625255" (a model score) or a coordinate is not a phone number
PHONE = re.compile(r"(?<![\d.,])0\s?\(?5\d{2}\)?\s?\d{3}\s?\d{2}\s?\d{2}(?!\d)")
FAKE_PHONES = {"0 (511) 010 20 30", "0 (511) 040 50 60"}  # made-up numbers in the quick-fill tests
LISTING_URL = re.compile(r"sahibinden\.com/ilan/[^\s\"')]*?(\d{9,10})")
TEXT_SUFFIXES = {".py", ".md", ".csv", ".json", ".toml", ".txt", ".geojson", ".cfg", ".ini", ".yml", ".yaml",
                 ".ipynb", ".html", ".js", ".css", ".cpg", ".prj"}


def real_listing_numbers(listings_dir: Path) -> set[str]:
    numbers = set()
    for path in Path(listings_dir).glob("*.csv"):
        with open(path, encoding="utf-8-sig", newline="") as f:
            numbers |= {str(r.get("ilan_no") or "").strip() for r in csv.DictReader(f)}
    return {n for n in numbers if len(n) >= 6}


def scan_text(name: str, text: str, ilan_numbers: set[str]) -> list[str]:
    """Problems found in one file's text."""
    found = []
    hits = sorted({n for n in ilan_numbers if n in text})
    if hits:
        found.append(f"{name}: real İlan No {', '.join(hits[:5])}{' ...' if len(hits) > 5 else ''}")
    for m in LISTING_URL.finditer(text):
        if m.group(1) in ilan_numbers:
            found.append(f"{name}: listing URL with a real number ({m.group(1)})")
    phones = {p for p in PHONE.findall(text) if p not in FAKE_PHONES}
    if phones:
        found.append(f"{name}: phone number(s) {', '.join(sorted(phones)[:3])}")
    if name.endswith(".csv") and text:
        header = {c.strip().lstrip("﻿").lower() for c in text.splitlines()[0].split(",")}
        private = sorted(header & PRIVATE_COLUMNS)
        if private:
            found.append(f"{name}: private column(s) {', '.join(private)}")
    return found


def private_path(rel: str) -> str | None:
    rel = rel.replace("\\", "/")
    for p in PRIVATE_PATHS:
        if rel == p.rstrip("/") or rel.startswith(p) or rel.split("/")[-1] == p:
            return p
    return None


def public_listing_file(rel: str, text: str) -> bool:
    """A file under data/listings/ that may be published: its README, or a listing CSV with public columns only."""
    rel = rel.replace("\\", "/")
    if rel == LISTINGS_FOLDER + "README.md":
        return True
    if not (rel.startswith(LISTINGS_FOLDER + "listings_") and rel.endswith(".csv")):
        return False
    first = text.splitlines()[0] if text else ""
    header = {c.strip().lstrip("﻿").strip('"').lower() for c in first.split(",") if c.strip()}
    return bool(header) and header <= PUBLIC_LISTING_COLUMNS


def scan_binary(name: str, data: bytes, ilan_numbers: set[str]) -> list[str]:
    """Real İlan Nos stored as plain digits inside a binary file (model bundle, parquet, GeoPackage, ...)."""
    hits = sorted(n for n in ilan_numbers if n.encode() in data)
    return [f"{name}: real İlan No {', '.join(hits[:5])}{' ...' if len(hits) > 5 else ''} (binary file)"] if hits else []


def pdf_text(path: Path) -> str | None:
    """Text of a PDF with pdftotext (Poppler; it comes with Git for Windows), or None if it is not installed."""
    exe = shutil.which("pdftotext")
    if exe is None:
        return None
    out = subprocess.run([exe, "-q", str(path), "-"], capture_output=True)
    return out.stdout.decode("utf-8", errors="ignore")


def scan_tree(folder: Path, ilan_numbers: set[str]) -> list[str]:
    problems = []
    for path in sorted(Path(folder).rglob("*")):
        rel = path.relative_to(folder).as_posix()
        if rel.startswith((".git/", ".venv/")) or "__pycache__" in rel or not path.is_file():
            continue
        suffix, size = path.suffix.lower(), path.stat().st_size
        text = path.read_text(encoding="utf-8", errors="ignore") if suffix in TEXT_SUFFIXES and size < 50_000_000 else ""
        if rel.startswith(LISTINGS_FOLDER):
            if not public_listing_file(rel, text):
                problems.append(f"{rel}: private file ({LISTINGS_FOLDER})")
                continue
        elif (p := private_path(rel)) is not None:
            problems.append(f"{rel}: private file ({p})")
            continue
        if text:
            problems += scan_text(rel, text, ilan_numbers)
        elif suffix == ".pdf":
            content = pdf_text(path)
            if content is None:
                problems.append(f"{rel}: PDF not checked (install pdftotext, or check it by hand)")
            else:
                problems += scan_text(rel, content, ilan_numbers)
        elif suffix not in SKIP_BINARY and suffix not in TEXT_SUFFIXES and size < 300_000_000 and ilan_numbers:
            problems += scan_binary(rel, path.read_bytes(), ilan_numbers)
    return problems


def scan_history(folder: Path, ilan_numbers: set[str]) -> list[str]:
    """Every file version ever committed (all branches), plus commit messages."""
    def git(*args) -> str:
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True,
                              encoding="utf-8", errors="ignore", check=True).stdout

    problems = []
    for line in git("rev-list", "--all", "--objects").splitlines():
        sha, _, rel = line.partition(" ")
        if not rel:
            continue
        is_blob = git("cat-file", "-t", sha).strip() == "blob"
        if rel.startswith(LISTINGS_FOLDER) or rel == LISTINGS_FOLDER.rstrip("/"):
            text = git("cat-file", "-p", sha) if is_blob else ""
            if not is_blob or not public_listing_file(rel, text):
                if is_blob:
                    problems.append(f"history {rel}: private file ({LISTINGS_FOLDER})")
                continue
        elif (p := private_path(rel)) is not None:
            problems.append(f"history {rel}: private file ({p})")
            continue
        if Path(rel).suffix.lower() in TEXT_SUFFIXES and is_blob:
            problems += [f"history {x}" for x in scan_text(rel, git("cat-file", "-p", sha), ilan_numbers)]
    problems += [f"commit message: {x}" for x in scan_text("log", git("log", "--all", "--format=%B"), ilan_numbers)]
    return sorted(set(problems))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="folder to check (the public copy)")
    ap.add_argument("--history", action="store_true", help="also check every committed version and message")
    ap.add_argument("--listings", type=Path, default=ROOT / "data" / "listings",
                    help="private listing CSVs, to know the real İlan Nos (default data/listings)")
    args = ap.parse_args()

    numbers = real_listing_numbers(args.listings)
    if not numbers:
        print(f"Warning: no listing numbers read from {args.listings}; only patterns are checked.")
    problems = scan_tree(args.path, numbers)
    if args.history:
        problems += scan_history(args.path, numbers)
    if problems:
        print(f"{len(problems)} problem(s): do NOT publish this folder yet.")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print(f"OK: nothing private found in {args.path}{' or its history' if args.history else ''} "
          f"(checked {len(numbers)} listing numbers).")


if __name__ == "__main__":
    main()
