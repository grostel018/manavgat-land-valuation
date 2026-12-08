"""Check the collected listings and propose fixes (run it after every collection day; it changes no listing file).

    .venv\\Scripts\\python scripts/check_listings.py            report + suggested fixes
    .venv\\Scripts\\python scripts/check_listings.py --write    also add the suggested fixes to
                                                               data/cleaning/corrections.csv

The report covers progress and pace, problems that block a listing (no location, saved twice), things to look at
(suspicious dates, unusual prices, same block/parcel) and the existing corrections. Fixes are applied when the
dataset is built (scripts/build_dataset.py), never written into the collectors' files.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from valuation import storage  # noqa: E402
from valuation.cleaning import (  # noqa: E402
    CORRECTIONS_PATH,
    apply_corrections,
    load_corrections,
    save_corrections,
    suggest_corrections,
)
from valuation.listings import UNIT_PRICE_SANE_RANGE, _parcel_key, parse_tr_number  # noqa: E402
from valuation.terms import SHARED_TITLE, categorize, place_name  # noqa: E402

SMALL_SHARE_M2 = 150  # shared-title plots this small are usually a share of a bigger parcel


def _unit(r: dict) -> float | None:
    p, a = parse_tr_number(r.get("price_tl")), parse_tr_number(r.get("area_m2"))
    return p / a if p and a else None


def report(rows: list[dict], corrections, today: date) -> list[str]:
    project = storage.load_project()
    target = int(project.get("collection", {}).get("target", 300))
    end = date.fromisoformat(project.get("collection", {}).get("end", "2026-12-11"))
    names = storage.collector_names()
    fixed, rep = apply_corrections(rows, corrections)
    ids = Counter(str(r.get("ilan_no") or "").strip() for r in rows)
    unique = len(ids)
    days_left = max((end - today).days + 1, 0)
    lines = [f"# Listing check, {today:%d.%m.%Y}", ""]

    lines += ["## Progress", ""]
    lines.append(f"- {unique} unique listings of {target}; collection ends {end:%d.%m.%Y} ({days_left} days left).")
    if days_left and unique < target:
        lines.append(f"- Pace needed: {-(-(target - unique) // days_left)} listings per day in total "
                     f"(about {-(-(target - unique) // (days_left * max(len(names), 1)))} per person).")
    by = Counter(r.get("collector") for r in rows)
    lines.append("- By collector: " + ", ".join(f"{n} {by.get(n, 0)}" for n in names))
    per_day = Counter(r.get("collected_on") for r in rows)
    lines.append("- By day: " + ", ".join(f"{d} {n}" for d, n in sorted(per_day.items())))
    shared = sum(1 for r in fixed if categorize("title_deed", r.get("title_deed_site")) == SHARED_TITLE)
    lines.append(f"- Shared title (Hisseli): {shared} of {len(fixed)} ({shared / max(len(fixed), 1):.0%}).")
    prec = Counter(r.get("location_precision") or "none" for r in fixed)
    lines.append("- Location precision (after corrections): " + ", ".join(f"{k} {v}" for k, v in prec.most_common()))
    lines.append("")

    lines += ["## Blocking problems (the listing is left out of the dataset)", ""]
    twice = sorted(k for k, v in ids.items() if v > 1)
    # no map location, or only a village centre (the build leaves both out: the brief wants the listing's map pin)
    no_loc = [r for r in fixed if not (str(r.get("latitude") or "").strip() and str(r.get("longitude") or "").strip())
              or str(r.get("location_precision") or "").strip() == "neighbourhood"]
    no_val = [r for r in fixed if not _unit(r)]
    for label, items in (("Saved twice (whoever saved later deletes theirs)", twice),
                         ("No map location (add the listing's pin in the form)",
                          [f"{r['ilan_no']} ({r.get('collector')}, {r.get('neighbourhood')})" for r in no_loc]),
                         ("No price or area", [f"{r['ilan_no']} ({r.get('collector')})" for r in no_val])):
        lines.append(f"- {label}: " + (", ".join(items) if items else "none"))
    lines.append("")

    lines += ["## To look at (kept in the dataset)", ""]
    old = [r for r in fixed if r.get("listing_date") and r.get("collected_on")
           and (date.fromisoformat(r["collected_on"]) - date.fromisoformat(r["listing_date"])).days > 90]
    lines.append("- Listing date more than 90 days before collection: "
                 + (", ".join(f"{r['ilan_no']} ({r['listing_date']})" for r in old) or "none"))
    low, high = UNIT_PRICE_SANE_RANGE
    odd = [r for r in fixed if (u := _unit(r)) and not low <= u <= high]
    lines.append(f"- Unit price outside {low:,.0f}-{high:,.0f} TL/m²: "
                 + (", ".join(f"{r['ilan_no']} ({_unit(r):,.0f})" for r in odd) or "none"))
    small = [r for r in fixed if categorize("title_deed", r.get("title_deed_site")) == SHARED_TITLE
             and (parse_tr_number(r.get("area_m2")) or 0) < SMALL_SHARE_M2]
    lines.append(f"- Shared-title plots under {SMALL_SHARE_M2} m² (a share's price per m² can be misleading): "
                 + (", ".join(f"{r['ilan_no']} ({float(r['area_m2']):,.0f} m², {_unit(r):,.0f} TL/m²)" for r in small)
                    or "none"))
    groups: dict[tuple, list[dict]] = {}
    for r in fixed:
        if (k := _parcel_key(r)):
            groups.setdefault(k, []).append(r)
    same = [g for g in groups.values() if len(g) > 1]
    lines.append("- Same block/parcel, different listing numbers (shares of one parcel or a repost): "
                 + ("; ".join(" & ".join(f"{r['ilan_no']} {float(r['area_m2']):,.0f} m²" for r in g) for g in same)
                    or "none"))
    twins: dict[tuple, list[dict]] = {}
    for r in fixed:
        p, a = parse_tr_number(r.get("price_tl")), parse_tr_number(r.get("area_m2"))
        if p and a:
            twins.setdefault((p, a), []).append(r)
    twin_groups = [g for g in twins.values() if len(g) > 1]
    lines.append("- Same price and same area, different listing numbers (a repost unless the ads show different land): "
                 + ("; ".join(" & ".join(f"{r['ilan_no']} ({r.get('neighbourhood')})" for r in g) for g in twin_groups)
                    or "none"))
    unmapped = {k: sorted({r.get(f"{k}_site") for r in fixed if r.get(f"{k}_site")
                           and categorize(k, r.get(f"{k}_site")) is None}) for k in ("zoning", "title_deed", "listed_by")}
    lines.append("- Wording not grouped yet (add to valuation/terms.py): "
                 + (", ".join(f"{k}: {v}" for k, v in unmapped.items() if v) or "none"))
    spellings: dict[str, set] = {}
    for r in rows:
        if r.get("neighbourhood"):
            spellings.setdefault(place_name(r["neighbourhood"]).casefold(), set()).add(r["neighbourhood"])
    multi = [sorted(v) for v in spellings.values() if len(v) > 1]
    lines.append("- Neighbourhood written in several ways (merged at build): "
                 + ("; ".join(" / ".join(v) for v in multi) or "none"))
    lines.append("")

    lines += ["## Corrections file", ""]
    lines.append(f"- {len(corrections)} corrections, {rep['applied']} applied, {len(rep['excluded'])} listings excluded.")
    if rep["stale"]:
        lines.append("- Stale (the listing was changed since; check and remove the line): " + "; ".join(rep["stale"]))
    if rep["unknown_listing"]:
        lines.append("- For listings that no longer exist: " + ", ".join(sorted(set(rep["unknown_listing"]))))
    lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, help="folder with listings_*.csv (default: data_dir in settings.toml)")
    ap.add_argument("--write", action="store_true", help=f"add the suggested fixes to {CORRECTIONS_PATH.name}")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Turkish letters crash the Windows console's default code page

    data_dir =args.data_dir or storage.load_settings()["data_dir"]
    rows = storage.read_all(data_dir)
    if not rows:
        sys.exit(f"No listings found in {data_dir}.")
    corrections = load_corrections()
    suggested = suggest_corrections(rows, existing=corrections)
    lines = report(rows, corrections, date.today())
    lines += ["## Suggested fixes", ""]
    if suggested:
        lines += [f"- {c.ilan_no} {c.column}: '{c.old_value}' -> '{c.new_value}' ({c.reason})" for c in suggested]
        if args.write:
            save_corrections(corrections + suggested)
            lines += ["", f"Added {len(suggested)} fixes to {CORRECTIONS_PATH.relative_to(ROOT).as_posix()}."]
        else:
            lines += ["", "Run again with --write to add them to the corrections file."]
    else:
        lines.append("- none")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
