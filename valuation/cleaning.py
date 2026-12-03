"""Data cleaning without touching the collectors' files.

Collectors' CSVs stay exactly as entered (each laptop only ever writes its own file, see valuation/sync.py).
Fixes live in one reviewed file, data/cleaning/corrections.csv:

    ilan_no, column, old_value, new_value, reason

`apply_corrections` applies a fix only while the saved value still equals `old_value`; if the collector has since
fixed or changed the value in the form, the correction is reported as "stale" and skipped, so nothing is ever
overwritten blindly. `suggest_corrections` proposes fixes for the problems it can estimate safely
(scripts/check_listings.py writes them to the file after you read them).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from valuation.terms import fold, place_name

ROOT = Path(__file__).resolve().parent.parent
CORRECTIONS_PATH = ROOT / "data" / "cleaning" / "corrections.csv"
PLACES_PATH = ROOT / "data" / "boundary" / "places.csv"
CORRECTION_COLUMNS = ["ilan_no", "column", "old_value", "new_value", "reason"]
CORRECTABLE = {"listing_date", "price_tl", "area_m2", "far", "max_height_m", "zoning_site", "title_deed_site",
               "listed_by_site", "neighbourhood", "latitude", "longitude", "location_precision", "exclude"}
# location_precision for a point that is only the village / neighbourhood centre (weaker than "approximate")
NEIGHBOURHOOD_PRECISION = "neighbourhood"
OLD_DATE_DAYS = 180  # a listing date this long before its collection day is checked for a month typo
RECENT_DAYS = 60  # ... and fixed only if changing the month makes it this recent


@dataclass
class Correction:
    ilan_no: str
    column: str
    old_value: str
    new_value: str
    reason: str

    def key(self) -> tuple[str, str]:
        return self.ilan_no, self.column


def load_corrections(path: Path = CORRECTIONS_PATH) -> list[Correction]:
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        out = []
        for r in csv.DictReader(f):
            c = Correction(*(str(r.get(k) or "").strip() for k in CORRECTION_COLUMNS))
            if c.column not in CORRECTABLE:
                raise ValueError(f"{path}: column '{c.column}' cannot be corrected (allowed: {sorted(CORRECTABLE)})")
            out.append(c)
        return out


def save_corrections(corrections: list[Correction], path: Path = CORRECTIONS_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(CORRECTION_COLUMNS)
        for c in corrections:
            w.writerow([c.ilan_no, c.column, c.old_value, c.new_value, c.reason])


def apply_corrections(rows: list[dict], corrections: list[Correction]) -> tuple[list[dict], dict]:
    """Corrected copies of the rows (the input is not changed) and a report of applied / stale / excluded fixes.

    column "exclude": the listing is left out of the dataset (new_value = "true"), e.g. not a land listing.
    """
    by_id: dict[str, list[dict]] = {}
    out = [dict(r) for r in rows]
    for r in out:
        by_id.setdefault(str(r.get("ilan_no") or "").strip(), []).append(r)
    report = {"applied": 0, "stale": [], "unknown_listing": [], "excluded": []}
    exclude = set()
    for c in corrections:
        targets = by_id.get(c.ilan_no)
        if not targets:
            report["unknown_listing"].append(c.ilan_no)
            continue
        if c.column == "exclude":
            if c.new_value.lower() in {"true", "1", "yes"}:
                exclude.add(c.ilan_no)
            continue
        for r in targets:
            current = str(r.get(c.column) or "").strip()
            if current == c.new_value:
                continue  # already fixed in the form
            if current != c.old_value:
                report["stale"].append(f"{c.ilan_no}.{c.column}: saved '{current}', correction expects '{c.old_value}'")
                continue
            r[c.column] = c.new_value
            report["applied"] += 1
    report["excluded"] = sorted(exclude)
    return [r for r in out if str(r.get("ilan_no") or "").strip() not in exclude], report


def load_places(path: Path = PLACES_PATH) -> dict[str, tuple[str, float, float]]:
    """fold(name) -> (name, lat, lon) from data/boundary/places.csv."""
    if not Path(path).exists():
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out[fold(r["name"])] = (r["name"], float(r["latitude"]), float(r["longitude"]))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def find_place(name: str, places: dict) -> tuple[str, float, float] | None:
    """The OSM place for a typed neighbourhood: "Kızılot Mh." -> Kızılot, "Çavuşköy" -> Çavuş (village written
    with köy attached). A real name ending in köy (Sırtköy) is found as written first."""
    base = place_name(name)
    hit = places.get(fold(base))
    if hit:
        return hit
    for suffix in ("koyu", "koy"):  # folded "köyü" / "köy" glued to the name
        key = fold(base)
        if key.endswith(suffix) and len(key) > len(suffix) + 2:
            hit = places.get(key[: -len(suffix)].strip())
            if hit:
                return hit
    return None


def _month_typo(listing: date, collected: date) -> date | None:
    """A date entered with the wrong month (e.g. 01.01.2026 for 01.12.2026): the same day in the collection month or
    the month before, if that is on or before the collection day and recent."""
    if (collected - listing).days < OLD_DATE_DAYS:
        return None
    for back in (0, 1):
        first = collected.replace(day=1)
        month_start = first if back == 0 else (first - timedelta(days=1)).replace(day=1)
        try:
            fixed = month_start.replace(day=listing.day)
        except ValueError:
            continue
        if 0 <= (collected - fixed).days <= RECENT_DAYS:
            return fixed
    return None


def suggest_corrections(rows: list[dict], places: dict | None = None,
                        existing: list[Correction] | None = None) -> list[Correction]:
    """Fixes that can be estimated safely; problems already in `existing` are not suggested again."""
    places = load_places() if places is None else places
    done = {c.key() for c in existing or []}
    out: list[Correction] = []
    for r in rows:
        ilan = str(r.get("ilan_no") or "").strip()
        try:
            listed = date.fromisoformat(r.get("listing_date") or "")
            collected = date.fromisoformat(r.get("collected_on") or "")
        except ValueError:
            listed = collected = None
        if listed and collected and (ilan, "listing_date") not in done:
            fixed = _month_typo(listed, collected)
            if fixed:
                out.append(Correction(ilan, "listing_date", listed.isoformat(), fixed.isoformat(),
                                      f"month typo: {listed:%d.%m.%Y} is {(collected - listed).days} days before it was "
                                      f"collected ({collected:%d.%m.%Y}); the same day in {fixed:%B} fits"))
        has_location = str(r.get("latitude") or "").strip() and str(r.get("longitude") or "").strip()
        if not has_location and (ilan, "latitude") not in done:
            hit = find_place(r.get("neighbourhood") or "", places)
            if hit:
                why = f"no location saved: centre of {hit[0]} (OpenStreetMap place), village level only"
                out += [Correction(ilan, "latitude", "", f"{hit[1]:.6f}", why),
                        Correction(ilan, "longitude", "", f"{hit[2]:.6f}", why),
                        Correction(ilan, "location_precision", str(r.get("location_precision") or ""),
                                   NEIGHBOURHOOD_PRECISION, why)]
    return out
