"""Reading settings/project identity and the private per-collector listing CSVs."""

from __future__ import annotations

import csv
import re
import tomllib
from pathlib import Path

from valuation.listings import COLUMNS

REPO_ROOT = Path(__file__).resolve().parent.parent
ENCODING = "utf-8-sig"
# Listings are committed to the PRIVATE repository during the project. Before the repository is made public,
# publish a clean copy without this folder and without git history (docs/PLAN.md, "Publishing").
LISTINGS_DIR = (REPO_ROOT / "data" / "listings").resolve()  # Excel opens Turkish characters correctly with the BOM


def load_project() -> dict:
    with open(REPO_ROOT / "project.toml", "rb") as f:
        return tomllib.load(f)


def load_settings() -> dict:
    path = REPO_ROOT / "settings.toml"
    if not path.exists():
        raise FileNotFoundError(
            "settings.toml not found. Copy settings.example.toml to settings.toml and edit it."
        )
    with open(path, "rb") as f:
        settings = tomllib.load(f)
    collector = str(settings.get("collector", "")).strip()
    allowed = collector_names()
    if collector not in allowed:
        raise ValueError(f"settings.toml: collector = \"{collector}\" is not one of the group's collector names "
                         f"({', '.join(allowed)}, from project.toml). Each person uses their own name, so two "
                         "laptops never write the same file.")
    data_dir = resolve_data_dir(settings.get("data_dir"))
    inside_repo = data_dir == REPO_ROOT or REPO_ROOT in data_dir.parents
    if inside_repo and data_dir != LISTINGS_DIR:
        raise ValueError(f"settings.toml: inside the project, data_dir can only be {LISTINGS_DIR.relative_to(REPO_ROOT)}.")
    return {"collector": collector, "data_dir": data_dir}


def collector_names() -> list[str]:
    """The collector names listed in project.toml: the only names the form accepts."""
    return [str(m["collector"]) for m in load_project().get("members", []) if m.get("collector")]


def resolve_data_dir(value) -> Path:
    """data_dir from settings: blank -> data/listings; relative paths are relative to the project folder."""
    if not value:
        return LISTINGS_DIR
    path = Path(value)
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def load_settings_optional() -> dict:
    """Raw settings.toml contents, or {} if the file is missing (for scripts that need only some keys)."""
    path = REPO_ROOT / "settings.toml"
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def collector_file(data_dir: Path, collector: str) -> Path:
    return Path(data_dir) / f"listings_{collector}.csv"


# Only exact "listings_<collector>.csv" names. Cloud-sync conflict copies such as
# "listings_member1 (1).csv" would otherwise count every listing twice.
_COLLECTOR_FILE = re.compile(r"listings_[A-Za-z0-9_-]+\.csv")


def stray_files(data_dir: Path) -> list[str]:
    """listings_*.csv files that are NOT read (e.g. sync conflict copies), so the app can warn."""
    return sorted(p.name for p in Path(data_dir).glob("listings_*.csv") if not _COLLECTOR_FILE.fullmatch(p.name))


def read_all(data_dir: Path) -> list[dict]:
    """All saved listings from every collector's CSV in the shared folder."""
    rows: list[dict] = []
    for path in sorted(Path(data_dir).glob("listings_*.csv")):
        if not _COLLECTOR_FILE.fullmatch(path.name):
            continue
        with open(path, newline="", encoding=ENCODING) as f:
            rows.extend(csv.DictReader(f))
    return rows


def _upgrade_header(path: Path) -> None:
    """If a CSV was written with an older column list, rewrite it with the current COLUMNS (no data lost)."""
    if not path.exists():
        return
    with open(path, newline="", encoding=ENCODING) as f:
        reader = csv.DictReader(f)
        rows, header = list(reader), reader.fieldnames
    if header == COLUMNS:
        return
    with open(path, "w", newline="", encoding=ENCODING) as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append(data_dir: Path, collector: str, record: dict) -> Path:
    """Append one record to this collector's CSV, writing the header if the file is new."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = collector_file(data_dir, collector)
    _upgrade_header(path)
    is_new = not path.exists() or path.stat().st_size == 0
    if not is_new:  # a file last saved by another program may end without a line break: never glue two rows
        with open(path, "rb") as f:
            f.seek(-1, 2)
            missing_newline = f.read(1) not in (b"\n", b"\r")
        if missing_newline:
            with open(path, "a", newline="", encoding="utf-8") as f:
                f.write("\r\n")
    with open(path, "a", newline="", encoding=ENCODING) as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow({c: ("" if record.get(c) is None else record.get(c)) for c in COLUMNS})
    return path


def _read_own(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding=ENCODING) as f:
        return list(csv.DictReader(f))


def _write_own(path: Path, rows: list[dict]) -> None:
    """Rewrite the whole file safely: write a temporary file, then replace (a crash never leaves half a file)."""
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding=ENCODING) as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({c: ("" if r.get(c) is None else r.get(c)) for c in COLUMNS} for r in rows)
    tmp.replace(path)


def update(data_dir: Path, collector: str, original_ilan_no: str, record: dict) -> bool:
    """Replace one of this collector's own rows (found by its original listing number), keeping its position."""
    path = collector_file(data_dir, collector)
    rows = _read_own(path)
    for i, r in enumerate(rows):
        if (r.get("ilan_no") or "").strip() == str(original_ilan_no).strip():
            rows[i] = record
            _write_own(path, rows)
            return True
    return False


def delete(data_dir: Path, collector: str, ilan_no: str) -> bool:
    """Remove one of this collector's own rows by İlan No. Returns True if a row was removed."""
    path = collector_file(data_dir, collector)
    rows = _read_own(path)
    kept = [r for r in rows if (r.get("ilan_no") or "").strip() != str(ilan_no).strip()]
    if len(kept) == len(rows):
        return False
    _write_own(path, kept)
    return True
