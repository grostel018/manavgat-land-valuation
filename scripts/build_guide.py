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
from valuation.explain import FEATURES  # noqa: E402  (shared with the app's help page)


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
        drawing = dg.tree(extra["tree"], NAMES) if name == "tree" else getattr(dg, name)()
        # the app's Help page shows the same schemes
        (SRC.parent / "figures" / f"scheme_{name}.svg").write_text(drawing, encoding="utf-8")
        return drawing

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
