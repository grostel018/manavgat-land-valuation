"""Regression tests for the logic bugs fixed in the bug sweep (one test per behaviour)."""

import subprocess
from datetime import date

import numpy as np
import pandas as pd
import pytest

from valuation import storage

try:
    from valuation import sync
except ImportError:  # the public copy has no collection form and no sync
    sync = None
needs_sync = pytest.mark.skipif(sync is None, reason="team-only collection form sync: not in the public copy")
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
@needs_sync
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


@needs_sync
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


# ----------------------------------------------------------------------------- clean-up of names and wording
@pytest.mark.parametrize("raw, expected", [("Gündoğdu mevkii", "Gündoğdu"), ("Kızılot Mh.", "Kızılot"),
                                          ("Side Mahallesi", "Side"), ("Hocalar Köyü", "Hocalar"),
                                          ("Side", "Side")])
def test_place_name_drops_suffixes(raw, expected):
    from valuation.terms import place_name

    assert place_name(raw) == expected


def test_neighbourhood_variants_are_merged_at_build():
    rows = [_row("1", "2026-11-01"), _row("2", "2026-11-01"), _row("3", "2026-11-01")]
    rows[0]["neighbourhood"], rows[1]["neighbourhood"], rows[2]["neighbourhood"] = (
        "Gündoğdu", "Gündoğdu", "Gündoğdu mevkii")
    df, rep = clean_listings(rows)
    assert set(df["neighbourhood"]) == {"Gündoğdu"}
    assert rep["merged_neighbourhood_names"] == {"Gündoğdu mevkii": "Gündoğdu"}


def test_arsa_zoning_is_grouped():
    assert categorize("zoning", "ARSA") == "Other"


# ----------------------------------------------------------------------------- corrections layer
def test_month_typo_is_suggested_and_applied_but_a_missing_location_is_not_guessed():
    from valuation.cleaning import apply_corrections, suggest_corrections

    rows = [{"ilan_no": "1", "listing_date": "2026-01-02", "collected_on": "2026-12-02", "neighbourhood": "Çavuşköy",
             "latitude": "", "longitude": "", "location_precision": ""},
            {"ilan_no": "2", "listing_date": "2026-10-15", "collected_on": "2026-12-02", "neighbourhood": "Side",
             "latitude": "36.7", "longitude": "31.4", "location_precision": "exact"}]
    places = {"cavus": ("Çavuş", 36.71, 31.61)}
    fixes = suggest_corrections(rows, places)
    # a real October date is left alone; the location must come from the listing's map, not the village centre
    assert {(c.ilan_no, c.column, c.new_value) for c in fixes} == {("1", "listing_date", "2026-12-02")}
    fixed, rep = apply_corrections(rows, fixes)
    assert fixed[0]["listing_date"] == "2026-12-02" and rep["applied"] == 1
    assert rows[0]["listing_date"] == "2026-01-02"  # the collector's data itself is not changed
    assert suggest_corrections(rows, places, existing=fixes) == []  # not suggested twice


def test_correction_is_skipped_when_the_listing_changed_since():
    from valuation.cleaning import Correction, apply_corrections

    rows = [{"ilan_no": "1", "listing_date": "2026-11-20"}]  # the collector fixed it differently in the form
    fixed, rep = apply_corrections(rows, [Correction("1", "listing_date", "2026-01-02", "2026-12-02", "typo"),
                                          Correction("1", "exclude", "", "true", "not land")])
    assert rep["applied"] == 0 and rep["stale"] and fixed == [] and rep["excluded"] == ["1"]


def test_form_warns_about_an_old_listing_date():
    res = validate(_record(listing_date=date(2026, 1, 1)), [], boundary=None, today=date(2026, 12, 2))
    assert any("Check the month" in w for w in res.warnings)


# ----------------------------------------------------------------------------- GEE layer checks
def test_tpi_is_elevation_minus_the_local_mean():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("gee_export", Path(__file__).parent.parent / "scripts" / "gee_export.py")
    gee = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gee)
    dem = np.full((41, 41), 100.0)
    dem[20, 20] = 150.0  # a peak on flat land
    tpi = gee.tpi_from_elevation(dem, np.ones_like(dem, bool), radius_px=10)
    assert tpi[20, 20] > 45 and abs(tpi[0, 0]) < 1e-6  # the peak stands out; far away it is flat


def test_index_values_outside_minus_one_to_one_are_no_data():
    from affine import Affine

    from valuation.rasters import Raster

    data = np.array([[0.3, -228.0], [0.5, 0.1]])
    r = Raster(data, Affine(20, 0, 0, 0, -20, 40), nodata=-9999.0, valid_range=(-1, 1))
    assert r.valid.tolist() == [[True, False], [True, True]]


def test_an_empty_layer_file_counts_as_missing(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    from valuation.rasters import RasterLayers

    with rasterio.open(tmp_path / "tpi.tif", "w", driver="GTiff", height=3, width=3, count=1, dtype="float32",
                       crs="EPSG:32636", transform=from_origin(0, 60, 20, 20), nodata=-9999.0) as dst:
        dst.write(np.full((1, 3, 3), -9999.0, dtype="float32"))
    assert "tpi" in RasterLayers.load(tmp_path).missing
