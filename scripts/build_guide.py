"""docs/guide/guide.src.html -> docs/GUIDE.pdf, the plain-language report.

    .venv\\Scripts\\python scripts/guide_analysis.py
    .venv\\Scripts\\python scripts/guide_figures.py
    .venv\\Scripts\\python scripts/build_guide.py

In the source, {{diagram:name}} is replaced by a scheme from guide_diagrams.py and {{table:features}} by the table of
all 40 features with their SHAP value and rank correlation, taken from the analysis results.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import guide_diagrams as dg  # noqa: E402
from build_report import BROWSERS  # noqa: E402
from guide_figures import NAMES  # noqa: E402

SRC = ROOT / "docs" / "guide" / "guide.src.html"
OUT_HTML, OUT_PDF = ROOT / "docs" / "guide" / "guide.html", ROOT / "docs" / "GUIDE.pdf"

# column -> (what it is, why it could matter for the price)
FEATURES = {
    "Parcel details, typed from the ad": [
        ("area_m2", "size of the plot in m²", "buyers pay less per m² for a big plot"),
        ("log_area_m2", "natural logarithm of the area", "the same fact on a stretched scale"),
        ("far", "floor area allowed ÷ plot area", "more floor area, more to sell later"),
        ("max_height_m", "tallest building allowed, m", "same reason"),
        ("listing_age_days", "days since the ad was posted", "asking prices drift over time"),
        ("zoning", "legal use: field, housing, tourism …", "decides what may be built"),
        ("title_deed", "separate, shared (hisseli) …", "a shared deed is harder to use"),
        ("listed_by", "agency, owner, builder, bank", "sellers price differently"),
    ],
    "Distances, from OpenStreetMap": [
        ("dist_city_centre_m", "to Manavgat town centre", "jobs, shops, offices"),
        ("dist_main_road_m", "to a main road", "access"),
        ("dist_public_transport_m", "to a bus stop", "access; stops follow settlements"),
        ("dist_school_m", "to a school", "daily life"),
        ("dist_hospital_m", "to a hospital or clinic", "daily life"),
        ("dist_park_m", "to a park or playground", "parks mark built-up quarters"),
        ("dist_coast_m", "to the sea", "tourism and view"),
        ("dist_river_m", "to a river", "water, view, flood risk"),
        ("dist_hotel_m", "to a hotel or resort", "marks the tourism zone"),
    ],
    "Surroundings seen from space (mean within 250 m)": [
        ("night_lights", "light given off at night", "how developed and busy the area is"),
        ("elevation_m", "height above sea level", "coastal plain against mountains"),
        ("slope_deg", "steepness in degrees", "steep ground is costly to build on"),
        ("northness", "1 faces north, −1 south", "sun exposure"),
        ("eastness", "1 faces east, −1 west", "sun exposure"),
        ("tpi_m", "above (+) or below (−) the land around", "ridge top or valley floor"),
        ("roughness_m", "how uneven the ground is", "cost of preparing the plot"),
        ("built_share", "share covered by buildings, 2020", "urban or rural"),
        ("built_change", "growth of that share, 2000–2020", "where the town is expanding"),
        ("land_cover", "class under the point (10 m)", "what is there now"),
        ("lc_built_share", "share classed built-up", "urban or rural"),
        ("lc_vegetation_share", "share of trees, shrubs, grass", "undeveloped land"),
        ("lc_cropland_share", "share classed cropland", "farming area"),
        ("ndvi", "greenness index", "vegetation"),
        ("ndbi", "built-surface index", "buildings and bare ground"),
        ("mndwi", "open-water index", "sea, river, lake nearby"),
        ("ndmi", "moisture index", "irrigated or dry"),
        ("savi", "greenness corrected for soil", "thin vegetation"),
        ("evi", "greenness for dense vegetation", "forest and orchards"),
        ("bsi", "bare-soil index", "empty or ploughed land"),
        ("s1_vv_db", "radar echo, same polarisation (dB)", "rough surfaces and walls"),
        ("s1_vh_db", "radar echo, crossed polarisation (dB)", "plant volume"),
        ("s1_vv_vh_ratio_db", "difference of the two echoes (dB)", "surface type"),
    ],
}


def feature_table(res) -> str:
    rows = []
    for group, items in FEATURES.items():
        rows.append(f'<tr class="group"><td colspan="5">{group}</td></tr>')
        for col, what, why in items:
            rho = res["spearman_price"].get(col)
            rho_text = "category" if rho is None or rho != rho else f"{rho:+.2f}".replace("-", "−")
            rows.append(f"<tr><td><b>{NAMES[col]}</b><br><code>{col}</code></td><td>{what}</td><td>{why}</td>"
                        f"<td class='n'>{rho_text}</td><td class='n'>{res['shap'][col]:.3f}</td></tr>")
    assert sum(len(v) for v in FEATURES.values()) == len(res["shap"]) == 40
    return ("<table class='features'><thead><tr><th>Feature</th><th>What it measures</th><th>Why it could matter</th>"
            "<th class='n'>ρ with price</th><th class='n'>Mean |SHAP|</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def main() -> None:
    res = json.loads((ROOT / "data" / "processed" / "guide_analysis.json").read_text(encoding="utf-8"))
    extra = json.loads((ROOT / "data" / "processed" / "guide_extra.json").read_text(encoding="utf-8"))
    page = SRC.read_text(encoding="utf-8")

    def sub(m):
        kind, name = m.group(1), m.group(2)
        if kind == "table":
            return feature_table(res)
        if name == "tree":
            return dg.tree(extra["tree"], NAMES)
        return getattr(dg, name)()

    page = re.sub(r"\{\{(diagram|table):(\w+)\}\}", sub, page)
    missing = [src for src in re.findall(r'<img src="([^"]+)"', page) if not (SRC.parent / src).exists()]
    assert not missing, f"missing figures: {missing}"
    OUT_HTML.write_text(page, encoding="utf-8")
    browser = next((b for b in BROWSERS if b.exists()), None)
    if browser is None:
        sys.exit(f"Wrote {OUT_HTML}. No Edge / Chrome found: print it to PDF by hand.")
    OUT_PDF.unlink(missing_ok=True)
    subprocess.run([str(browser), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()], check=True, timeout=180,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # the command can return before the browser has finished: wait for a file that has stopped growing
    size, deadline = -1, time.time() + 180
    while time.time() < deadline:
        time.sleep(3)
        now = OUT_PDF.stat().st_size if OUT_PDF.exists() else -1
        if now > 0 and now == size:
            break
        size = now
    else:
        sys.exit(f"The browser did not write {OUT_PDF}.")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
