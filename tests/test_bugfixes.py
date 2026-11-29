"""Regression tests for the logic bugs fixed in the bug sweep (one test per behaviour)."""

import subprocess
from datetime import date

import numpy as np
import pandas as pd
import pytest

from valuation import storage, sync
from valuation.dataset import clean_listings
from valuation.listings import parse_latlon, parse_listing_text, parse_tr_number, validate
from valuation.modelling import outer_folds, reference_parcel
from valuation.terms import categorize


def _record(**kw):
    r = {"ilan_no": "1234567890", "url": "https://www.sahibinden.com/ilan/x-1234567890/detay",
         "source": "sahibinden", "listing_date": date(2026, 11, 20), "price_tl": 1_000_000.0, "area_m2": 500.0,
         "zoning_site": "Konut", "title_deed_site": "Müstakil Tapulu", "listed_by_site": "Sahibinden",
         "latitude": 36.78, "longitude": 31.44, "location_precision": "exact", "collector": "rostel"}
    r.update(kw)
    return r


# ----------------------------------------------------------------------------- number / coordinate parsing
@pytest.mark.parametrize("value", [True, False, float("inf"), float("-inf"), float("nan")])
def test_bools_and_non_finite_numbers_are_not_numbers(value):
    assert parse_tr_number(value) is None


@pytest.mark.parametrize("text", ["136.78, 31.44", "36.78, 31.441.5", "136,78 31,44"])
def test_coordinates_are_not_read_from_inside_longer_numbers(text):
    assert parse_latlon(text) is None


def test_coordinates_still_read_normally():
    assert parse_latlon("36.7861 : 31.4120") == (36.7861, 31.412)
    assert parse_latlon("36,78 31,44") == (36.78, 31.44)


# ----------------------------------------------------------------------------- quick fill
def test_space_grouped_price_is_not_read_as_zero():
    f = parse_listing_text("İlan No\n1234567890\n26 725 000 TL\n")["fields"]
    assert f["price_tl"] == 26_725_000


def test_zero_price_is_skipped_for_the_real_one():
    f = parse_listing_text("0 TL kapora\n3.150.000 TL\nİlan No\n1234567890")["fields"]
    assert f["price_tl"] == 3_150_000


def test_upper_case_month_names():
    f = parse_listing_text("İlan Tarihi\n26 KASIM 2026\nİlan No\n1234567890")["fields"]
    assert f["listing_date"] == date(2026, 11, 26)
    f = parse_listing_text("İlan Tarihi\n3 AĞUSTOS 2026\nİlan No\n1234567890")["fields"]
    assert f["listing_date"] == date(2026, 8, 3)


def test_description_pair_does_not_mix_with_the_table_block():
    text = "İlan No\n1234567890\nAda No\n530\nParsel No\nBelirtilmemiş\nKomşu parsel 612 Ada 9 Parsel"
    f = parse_listing_text(text)["fields"]
    assert f["block_no"] == "530" and "parcel_no" not in f  # 9 belongs to block 612, not 530


# ----------------------------------------------------------------------------- wording groups
@pytest.mark.parametrize("kind, wording", [("zoning", "Depolama"), ("listed_by", "Otherwise"),
                                           ("zoning", "Villaköy")])
def test_prefix_needs_a_whole_word(kind, wording):
    assert categorize(kind, wording) is None


def test_prefix_with_extra_words_still_groups():
    assert categorize("zoning", "Konut Alanı") == "Residential"


# ----------------------------------------------------------------------------- validation
def test_half_a_location_is_an_error():
    res = validate(_record(longitude=None), [], boundary=None, today=date(2026, 11, 29))
    assert any("only one coordinate" in e for e in res.errors)


def test_far_and_height_out_of_range_warn():
    res = validate(_record(far=5.0, max_height_m=750.0), [], boundary=None, today=date(2026, 11, 29))
    assert any("Floor area ratio" in w for w in res.warnings)
    assert any("Max height" in w for w in res.warnings)


def test_url_must_be_a_web_address():
    res = validate(_record(url="httpwhatever"), [], boundary=None, today=date(2026, 11, 29))
    assert any("URL is required" in e for e in res.errors)


def test_point_on_the_boundary_line_is_inside():
    from shapely.geometry import box

    res = validate(_record(latitude=36.7, longitude=31.4), [], boundary=box(31.4, 36.6, 31.5, 36.7),
                   today=date(2026, 11, 29))
    assert not any("outside" in e for e in res.errors)


def test_editing_own_entry_still_reports_partners_copy():
    partner = {**_record(), "collector": "benicha", "latitude": "36.78", "longitude": "31.44", "area_m2": "500"}
    mine = {**partner, "collector": "rostel"}
    res = validate(_record(), [partner, mine], boundary=None, today=date(2026, 11, 29),
                   editing="1234567890", collector="rostel")
    assert any("already saved (by benicha)" in e for e in res.errors)


# ----------------------------------------------------------------------------- storage
def test_append_after_a_file_without_final_newline(tmp_path):
    storage.append(tmp_path, "rostel", {"ilan_no": "1"})
    path = storage.collector_file(tmp_path, "rostel")
    path.write_bytes(path.read_bytes().rstrip(b"\r\n"))  # as saved by another program
    storage.append(tmp_path, "rostel", {"ilan_no": "2"})
    assert [r["ilan_no"] for r in storage.read_all(tmp_path)] == ["1", "2"]


# ----------------------------------------------------------------------------- sync
def test_git_failure_modes_never_raise(monkeypatch, tmp_path):
    def missing(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", missing)
    res = sync.sync(tmp_path, "rostel")
    assert not res.ok

    def slow(*a, **k):
        raise subprocess.TimeoutExpired("git", 1)

    monkeypatch.setattr(subprocess, "run", slow)
    assert sync._git(tmp_path, "push").returncode != 0


def test_rows_counted_by_csv_not_by_lines(tmp_path):
    storage.append(tmp_path, "rostel", {"ilan_no": "1", "notes": "line one\nline two\nline three"})
    assert sync._count_rows(storage.collector_file(tmp_path, "rostel")) == 1


# ----------------------------------------------------------------------------- dataset / modelling
def _row(ilan, collected_on, lat="36.78"):
    return {"ilan_no": ilan, "listing_date": "2026-11-20", "url": "https://x", "source": "sahibinden",
            "price_tl": "1000000", "area_m2": "500", "zoning_site": "Konut", "title_deed_site": "Müstakil Tapulu",
            "listed_by_site": "Sahibinden", "latitude": lat, "longitude": "31.44" if lat else "",
            "location_precision": "exact", "collector": "m1", "collected_on": collected_on}


def test_duplicate_keeps_the_located_copy():
    df, rep = clean_listings([_row("1", "2026-11-01", lat=""), _row("1", "2026-11-05")])
    assert len(df) == 1 and rep["dropped_duplicate_ilan_no"] == 1 and rep["dropped_needs_location"] == 0


def test_out_of_range_coordinates_are_not_a_location():
    df, rep = clean_listings([_row("1", "2026-11-01", lat="361.0")])
    assert len(df) == 0 and rep["dropped_needs_location"] == 1


def test_reference_parcel_log_area_matches_area():
    df = pd.DataFrame({"area_m2": [100.0, 400.0], "log_area_m2": np.log([100.0, 400.0])})
    ref = reference_parcel(df, ["area_m2", "log_area_m2"], [])
    assert ref["log_area_m2"] == pytest.approx(np.log(ref["area_m2"]))


def test_one_spatial_block_gives_a_clear_error():
    with pytest.raises(ValueError, match="at least 2 blocks"):
        outer_folds(np.zeros(10))
