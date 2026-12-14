"""Make the public copy of the repository: the private history rewritten without private data, plus the data files.

    .venv\\Scripts\\python scripts/make_public_copy.py ..\\cme434-public
    .venv\\Scripts\\python scripts/make_public_copy.py ..\\cme434-public --replace     (make it again from scratch)
    .venv\\Scripts\\python scripts/make_public_copy.py ..\\cme434-public --no-data     (code and history only)

Needs: git, and git-filter-repo (`.venv\\Scripts\\python -m pip install git-filter-repo`). This repository and its
files are only read, never changed. The steps follow the team plan, "Publishing":

1. Clone this repository (committed history of the current branch) into DEST. DEST must not exist yet; with
   --replace, a DEST made earlier by this script is deleted first (only if it has the marker file this script
   writes, so no other folder can be deleted by mistake).
2. Rewrite every commit with git filter-repo:
   * delete the private paths of scripts/check_public.py (cleaning corrections, private index, local settings,
     assistant / tool files such as CLAUDE.md and .claude/) from every commit;
   * cut every version of the listing CSVs down to the public columns (check_public.PUBLIC_LISTING_COLUMNS:
     coordinates, price, area, zoning, dates; no İlan No, URL, block / parcel, notes, collector);
   * replace every real İlan No (read from data/listings/) and real phone number left in old file versions and in
     commit messages, and drop the Co-Authored-By lines of commit messages.
   Authors and dates stay, so every member's commits show. The copy has no remote, so it cannot be pushed by mistake.
3. Put the current files of this folder on top (including changes not committed yet and new files that git does not
   ignore), without the private ones, so the copy matches this folder.
4. Add the data the app needs, which this repository does not track: data/processed/ (without the private
   regression_dataset_private.csv), models/, and the 20 satellite layers of data/raw/gee/ as losslessly compressed copies
   (scripts/compress_rasters.py). Write the public .gitignore and data/listings/README.md.
5. Commit, then run scripts/check_public.py on the copy and its whole history. It must report nothing.

Takes about 10 minutes (the raster compression is most of it). Nothing is uploaded: pushing to GitHub and Hugging
Face are separate steps (docs/REPO_GUIDE.md).
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import check_public  # noqa: E402
from compress_rasters import compress_copy  # noqa: E402

MARKER = ".made-by-make_public_copy"  # git-ignored in the copy; lets --replace know the folder is ours
NOT_COPIED = (".impeccable/",)  # local tool caches that git does not ignore here
REMOVED = "REMOVED"
NO_PHONE = "[phone removed]"
CO_AUTHOR = re.compile(rb"(?im)^[ \t]*co-authored-by:.*(?:\r?\n|$)")
DATA_FOLDERS = ("data/processed", "models")
RASTERS = "data/raw/gee"
GITHUB_WARN_MB, GITHUB_LIMIT_MB = 50, 100

PUBLIC_GITIGNORE_CHANGES = [
    ("# Local settings. Listing CSVs (data/listings/) ARE committed while the repository is private;\n"
     "# the public release is a clean copy without them and without history (team plan, \"Publishing\").\n",
     "# Local settings. The listing CSVs in data/listings/ hold only the public columns in this repository.\n"),
    ("# Large local rasters/caches (published via download instructions instead)\ndata/raw/\n",
     "# Raw downloads: only the compressed feature layers in data/raw/gee/ are published\n"
     "data/raw/*\n!data/raw/gee/\n"),
    ("# Derived from listings: publish only after deciding at the GitHub step (brief: no raw listing data)\n"
     "data/processed/\n",
     "# Derived data are published, except the private regression table (it has the listing numbers)\n"
     "data/processed/regression_dataset_private.csv\n"),
    ("# Trained model is derived from listing prices: same publish decision as data/processed/\nmodels/\n", ""),
]
LISTINGS_README = """# Listing CSVs (public columns only)

One `listings_<collector>.csv` per collector, written by the team's entry form (kept in the private repository). In this public
repository every version of these files, in every commit, holds only the columns the brief allows to publish:
location, price, area, zoning and dates. The listing number (İlan No), URL, block / parcel number, notes and
collector name were removed from the whole history. They are kept only in the report's private appendix.

The cleaned dataset the model was trained on is `data/processed/regression_dataset.csv`; one point per
listing with all attributes is in `data/processed/value_points.*`.
"""


# ----------------------------------------------------------------------------- helpers
def run(*args, cwd=None, check=True) -> str:
    out = subprocess.run(list(args), cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and out.returncode != 0:
        sys.exit(f"Command failed: {' '.join(map(str, args))}\n{out.stdout}{out.stderr}")
    return out.stdout


def remove_tree(path: Path) -> None:
    """Delete a folder, also its read-only files (git makes its objects read-only on Windows)."""
    def on_error(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(path, onexc=on_error)


def number_pattern(numbers: set[str]) -> re.Pattern | None:
    if not numbers:
        return None
    alternatives = "|".join(re.escape(n) for n in sorted(numbers, key=len, reverse=True))
    return re.compile(rf"(?<!\d)(?:{alternatives})(?!\d)")


def cut_listing_csv(text: str) -> str:
    """Keep only the public columns of a listing CSV (same order, same line endings, BOM kept)."""
    bom = text.startswith("﻿")
    newline = "\r\n" if "\r\n" in text[:5000] else "\n"
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿"), newline="")))
    if not rows:
        return text
    keep = [i for i, name in enumerate(rows[0]) if name.strip().lower() in check_public.PUBLIC_LISTING_COLUMNS]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator=newline)
    for row in rows:
        writer.writerow([row[i] if i < len(row) else "" for i in keep])
    return ("﻿" if bom else "") + out.getvalue()


def looks_like_listing_csv(text: str) -> bool:
    header = text.lstrip("﻿").split("\n", 1)[0].lower()
    columns = {c.strip().strip('"') for c in header.split(",")}
    return "ilan_no" in columns and bool({"listing_date", "price_tl", "url"} & columns)


class Cleaner:
    """The text changes applied to every file version, every commit message and the current files."""

    def __init__(self, ilan_numbers: set[str]):
        self.numbers = number_pattern(ilan_numbers)

    def text(self, text: str) -> str:
        if self.numbers is not None:
            text = self.numbers.sub(REMOVED, text)
        return check_public.PHONE.sub(lambda m: m.group(0) if m.group(0) in check_public.FAKE_PHONES else NO_PHONE,
                                      text)

    def blob(self, data: bytes, listing: bool | None = None) -> bytes:
        """`listing`: True / False when the path is known, None to decide from the content (history)."""
        if b"\0" in data[:8000]:
            return data  # binary file
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return data
        new = text
        if listing or (listing is None and looks_like_listing_csv(text)):
            new = cut_listing_csv(new)
        new = self.text(new)
        return data if new == text else new.encode("utf-8")

    def message(self, message: bytes) -> bytes:
        message = CO_AUTHOR.sub(b"", message)
        text = self.text(message.decode("utf-8", errors="surrogateescape")).rstrip() + "\n"
        return text.encode("utf-8", errors="surrogateescape")


def deleted_path_args() -> list[str]:
    """git filter-repo arguments that delete every private path except the listing CSVs (those are cut instead)."""
    args = []
    for p in check_public.PRIVATE_PATHS:
        if p == check_public.LISTINGS_FOLDER:
            continue
        if p.endswith("/"):
            args += ["--path", p, "--path-glob", f"*/{p}*"]
        else:
            args += ["--path", p, "--path-glob", f"{p}*", "--path-glob", f"*/{p}"]
    return args


# ----------------------------------------------------------------------------- steps
def clone(dest: Path) -> None:
    run("git", "clone", "--quiet", "--no-local", "--no-hardlinks", str(ROOT), str(dest))
    run("git", "remote", "remove", "origin", cwd=dest, check=False)


def rewrite_history(dest: Path, cleaner: Cleaner) -> None:
    try:
        import git_filter_repo as fr
    except ImportError:
        sys.exit("git-filter-repo is not installed: .venv\\Scripts\\python -m pip install git-filter-repo")
    args = fr.FilteringOptions.parse_args(["--force", "--quiet", "--invert-paths", *deleted_path_args()])
    here = os.getcwd()
    os.chdir(dest)
    try:
        fr.RepoFilter(args, blob_callback=lambda blob, _meta: setattr(blob, "data", cleaner.blob(blob.data)),
                      message_callback=cleaner.message).run()
    finally:
        os.chdir(here)


def current_files() -> list[str]:
    """Tracked files that still exist plus new files git does not ignore, in this folder, minus private ones."""
    names = run("git", "ls-files", "-z", cwd=ROOT).split("\0")
    names += run("git", "ls-files", "-z", "--others", "--exclude-standard", cwd=ROOT).split("\0")
    keep = []
    for rel in sorted(set(n for n in names if n)):
        if rel.startswith(NOT_COPIED) or not (ROOT / rel).is_file():
            continue
        if rel.startswith(check_public.LISTINGS_FOLDER):
            if rel == check_public.LISTINGS_FOLDER + "README.md" or (
                    rel.startswith(check_public.LISTINGS_FOLDER + "listings_") and rel.endswith(".csv")):
                keep.append(rel)
            continue
        if check_public.private_path(rel) is None:
            keep.append(rel)
    return keep


def overlay_current_files(dest: Path, cleaner: Cleaner) -> int:
    for item in dest.iterdir():
        if item.name != ".git":
            remove_tree(item) if item.is_dir() else item.unlink()
    files = current_files()
    for rel in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel == check_public.LISTINGS_FOLDER + "README.md":
            target.write_text(LISTINGS_README, encoding="utf-8")
            continue
        listing = rel.startswith(check_public.LISTINGS_FOLDER)
        target.write_bytes(cleaner.blob((ROOT / rel).read_bytes(), listing=listing))
        shutil.copystat(ROOT / rel, target)
    return len(files)


def public_gitignore(dest: Path) -> None:
    path = dest / ".gitignore"
    text = path.read_text(encoding="utf-8")
    for old, new in PUBLIC_GITIGNORE_CHANGES:
        if old not in text:
            sys.exit(f".gitignore changed and no longer has the block:\n{old}\nUpdate PUBLIC_GITIGNORE_CHANGES.")
        text = text.replace(old, new)
    path.write_text(text + f"# Marker of scripts/make_public_copy.py\n{MARKER}\n", encoding="utf-8")


def add_data(dest: Path) -> None:
    public_table = ROOT / "data" / "processed" / "regression_dataset.csv"
    if not public_table.is_file():
        sys.exit("data/processed/regression_dataset.csv is missing: run scripts/build_dataset.py first.")
    header = public_table.read_text(encoding="utf-8-sig").split("\n", 1)[0].lower().split(",")
    if "ilan_no" in header:  # a data/processed/ built before 14 Dec: the brief's name then held the İlan No
        sys.exit("data/processed/regression_dataset.csv has the İlan No (old layout): run scripts/build_dataset.py.")
    for folder in DATA_FOLDERS:
        src = ROOT / folder
        if not src.is_dir():
            sys.exit(f"{folder}/ is missing here: get the data files first (team guide, section 3).")
        for path in sorted(src.rglob("*")):
            rel = path.relative_to(ROOT).as_posix()
            if path.is_file() and "__pycache__" not in rel and check_public.private_path(rel) is None:
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest / rel)
    tifs = sorted((ROOT / RASTERS).glob("*.tif"))
    if len(tifs) < 20:
        sys.exit(f"Only {len(tifs)} GeoTIFFs in {RASTERS}/; the app needs all 20 (team guide, section 3).")
    total = 0.0
    for tif in tifs:
        target = dest / RASTERS / tif.name
        before, after = compress_copy(tif, target)
        if after >= before:  # already well compressed: keep the original file as it is
            shutil.copy2(tif, target)
            after = before
            print(f"   {tif.name:18s} {before:6.1f} MB (original kept: no smaller when recompressed)")
        else:
            print(f"   {tif.name:18s} {before:6.1f} MB -> {after:5.1f} MB (identical pixels)")
        total += after
    print(f"   satellite layers: {total:.0f} MB")


def size_report(dest: Path) -> list[str]:
    errors = []
    for path in sorted(dest.rglob("*")):
        if ".git" in path.relative_to(dest).parts or not path.is_file():
            continue
        mb = path.stat().st_size / 1e6
        rel = path.relative_to(dest).as_posix()
        if mb > GITHUB_LIMIT_MB:
            errors.append(f"{rel}: {mb:.0f} MB is over GitHub's {GITHUB_LIMIT_MB} MB file limit")
        elif mb > GITHUB_WARN_MB:
            print(f"   note: {rel} is {mb:.0f} MB (GitHub warns above {GITHUB_WARN_MB} MB, accepts up to "
                  f"{GITHUB_LIMIT_MB} MB)")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dest", type=Path, help="new folder for the public copy, outside this repository")
    ap.add_argument("--replace", action="store_true", help="delete a copy made earlier by this script first")
    ap.add_argument("--no-data", action="store_true", help="leave out data/processed, models and the rasters")
    args = ap.parse_args()

    dest = args.dest.resolve()
    if dest == ROOT or ROOT in dest.parents:
        sys.exit("The copy must be outside this repository, e.g. ..\\cme434-public")
    if dest.exists() and any(dest.iterdir()):  # an empty folder (e.g. one left open in Explorer) is reused
        if not args.replace:
            sys.exit(f"{dest} already exists. Use --replace to make it again (only a copy made by this script).")
        if not (dest / MARKER).exists():
            sys.exit(f"{dest} was not made by this script (no {MARKER} file): delete or rename it yourself.")
        print(f"Deleting the old copy {dest}")
        for item in dest.iterdir():  # the folder itself stays: Windows locks a folder open in Explorer
            remove_tree(item) if item.is_dir() else item.unlink()

    numbers = check_public.real_listing_numbers(ROOT / "data" / "listings")
    if not numbers:
        sys.exit("No listing numbers read from data/listings/: run this in the private repository.")
    cleaner = Cleaner(numbers)
    branch = run("git", "rev-parse", "--abbrev-ref", "HEAD", cwd=ROOT).strip()

    print(f"1/5 Cloning the committed history of '{branch}'")
    clone(dest)
    (dest / MARKER).write_text("made by scripts/make_public_copy.py; safe to delete with the folder\n")
    print("2/5 Rewriting the history (private paths, listing columns, numbers, Co-Authored-By lines)")
    rewrite_history(dest, cleaner)
    print("3/5 Copying the current files of this folder")
    n = overlay_current_files(dest, cleaner)
    (dest / MARKER).write_text("made by scripts/make_public_copy.py; safe to delete with the folder\n")
    public_gitignore(dest)
    print(f"   {n} files")
    if args.no_data:
        print("4/5 Data left out (--no-data)")
    else:
        print("4/5 Adding data/processed, models and the compressed satellite layers")
        add_data(dest)
    errors = size_report(dest)
    if errors:
        sys.exit("\n".join(errors))

    run("git", "add", "-A", cwd=dest)
    if run("git", "status", "--porcelain", cwd=dest).strip():
        run("git", "commit", "--quiet", "-m", "Public release: data, models and hosting files\n\n"
            "Adds the processed data, the trained models and the compressed satellite layers the app needs,\n"
            "and brings the files up to date with the team repository.", cwd=dest)
    run("git", "branch", "-M", "main", cwd=dest)

    print("5/5 Privacy check of the copy and its whole history")
    check = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_public.py"), str(dest), "--history"],
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if check.returncode != 0:
        sys.exit("The privacy check found problems (listed above): do NOT publish this copy.")
    commits = run("git", "rev-list", "--count", "HEAD", cwd=dest).strip()
    print(f"\nDone: {dest}\n   {commits} commits, no remote. Next: docs/REPO_GUIDE.md, 'Publish on GitHub'.")


if __name__ == "__main__":
    main()
