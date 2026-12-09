"""The pre-publication privacy check (scripts/check_public.py) on a made-up folder."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import check_public  # noqa: E402

REAL = {"1357924680"}  # stands in for a real İlan No read from the private listing CSVs
PHONE = "0 (5" + "32) 111 22 33"  # built at run time, so this test file itself stays clean


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_clean_folder_passes(tmp_path):
    _write(tmp_path / "app.py", "print('hello')\n")
    _write(tmp_path / "regression_dataset_public.csv", "point_id,latitude,longitude,unit_tl_m2\nP0001,36.7,31.4,1000\n")
    _write(tmp_path / "tests" / "t.py", 'PAGE = "İlan No 1000000001, 0 (511) 010 20 30"\n')  # made-up test values
    assert check_public.scan_tree(tmp_path, REAL) == []


def test_private_data_is_found(tmp_path):
    _write(tmp_path / "data" / "listings" / "listings_x.csv", "ilan_no\n1357924680\n")
    _write(tmp_path / "notes.md", f"see https://www.sahibinden.com/ilan/arsa-1357924680/detay, call {PHONE}\n")
    _write(tmp_path / "points.csv", "point_id,url,price_tl\nP1,u,1\n")
    found = " | ".join(check_public.scan_tree(tmp_path, REAL))
    assert "data/listings/listings_x.csv: private file" in found
    assert "real İlan No 1357924680" in found and "listing URL" in found and "phone number" in found
    assert "points.csv: private column(s) url" in found


def test_the_current_code_and_docs_are_clean():
    root = Path(__file__).resolve().parent.parent
    numbers = check_public.real_listing_numbers(root / "data" / "listings")
    problems = []
    for folder in ("app", "valuation", "scripts", "tests", "collector", "notebooks"):
        problems += check_public.scan_tree(root / folder, numbers)
    for doc in ("README.md", "docs/PLAN.md", "docs/STATUS.md", "docs/COLLECTOR_GUIDE.md", "docs/data_dictionary.md",
                "docs/model_results.md"):
        path = root / doc
        if path.exists():
            problems += check_public.scan_text(doc, path.read_text(encoding="utf-8"), numbers)
    assert problems == []


def test_phone_pattern_ignores_long_decimals_but_finds_phones():
    assert check_public.PHONE.findall("r2,0.05377625255,x,36.0501428214") == []
    spaced, packed = "0" + "511 999 88 77", "0" + "5119998877"  # made up, assembled so this file stays clean
    assert check_public.PHONE.findall(f"ara {spaced} veya {packed}") == [spaced, packed]
