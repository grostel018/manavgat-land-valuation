"""Upload checks (valuation/upload.py) and the refit-noise helpers of valuation/retrain.py, on small made-up data."""

from datetime import date
import json

import numpy as np
import pandas as pd
import pytest

from valuation import retrain, upload

TODAY = date(2026, 12, 9)


def _check(csv: str, **kw) -> upload.Checked:
    return upload.validate_listings(upload.read_table(csv.encode("utf-8"), "new.csv"), today=TODAY, **kw)


def test_templates_read_back_and_pass():
    for data, name in [(upload.listings_template_csv(), "t.csv"), (upload.listings_template_geojson(), "t.geojson")]:
        checked = upload.validate_listings(upload.read_table(data, name), today=TODAY)
        assert checked.errors == [] and len(checked.rows) == 1
    feats = upload.validate_features(upload.features_template_geojson(), "f.geojson")
    assert feats.issues == [] and len(feats.features) == 3


def test_good_rows_accepted_with_turkish_names_and_numbers():
    checked = _check("enlem;boylam;fiyat;area_m2;imar;ilan_tarihi\n"
                     "36,79;31,44;3.000.000;1.000;Tarla;01.12.2026\n")
    assert checked.errors == []
    row = checked.rows.iloc[0]
    assert row["price_tl"] == 3_000_000 and row["area_m2"] == 1000 and row["unit_tl_m2"] == 3000
    assert row["listing_date"] == "2026-12-01"


def test_bad_rows_rejected_with_row_and_column():
    checked = _check("latitude,longitude,price_tl,area_m2,zoning,listing_date\n"
                     "36.79,31.44,3000000,1000,Tarla,2026-12-01\n"     # row 1 fine
                     "31.44,36.79,3000000,1000,Tarla,2026-12-01\n"     # row 2 swapped coordinates
                     "36.79,31.44,-5,1000,Tarla,2026-12-01\n"          # row 3 negative price
                     "36.79,31.44,3000000,1000,Moon base,2026-12-01\n"  # row 4 unknown zoning
                     "36.79,31.44,3000000,1000,Tarla,2027-01-05\n")     # row 5 future date
    assert list(checked.rows["row"]) == [1]
    assert checked.n_rejected == 4
    where = {(i.row, i.column) for i in checked.errors}
    assert {(3, "price_tl"), (4, "zoning"), (5, "listing_date")} <= where
    assert any(i.row == 2 for i in checked.errors)
    table = upload.issue_table(checked.issues)
    assert len(table) == len(checked.issues)


def test_missing_required_column_is_an_upload_error_or_issue():
    try:
        checked = _check("latitude,longitude,price_tl\n36.79,31.44,1000\n")
    except upload.UploadError:
        return
    assert len(checked.rows) == 0 and checked.errors


def test_private_columns_are_dropped():
    table = upload.read_table(b"latitude,longitude,price_tl,area_m2,zoning,listing_date,ilan_no,url\n"
                              b"36.79,31.44,3000000,1000,Tarla,2026-12-01,123,http://x\n", "a.csv")
    assert not {"ilan_no", "url"} & set(table.columns)


def test_feature_with_unknown_type_is_reported():
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"type": "Spaceport"}, "geometry": {"type": "Point", "coordinates": [31.44, 36.79]}},
        {"type": "Feature", "properties": {"type": "Park"}, "geometry": {"type": "Point", "coordinates": [31.44, 36.79]}}]}
    feats = upload.validate_features(json.dumps(fc).encode(), "f.geojson")
    assert len(feats.features) == 1 and feats.issues


def test_seed_matched_change_and_significance():
    before = [np.array([100.0, 100.0, 100.0])] * 3
    # cell 0: +10 % in every pair (real); cell 1: noise around 0; cell 2: no change
    after = [np.array([110.0, 105.0, 100.0]), np.array([110.0, 95.0, 100.0]), np.array([110.0, 101.0, 100.0])]
    change, t = retrain.seed_matched_change(before, after)
    assert change[0] == pytest.approx(10.0)
    real = retrain.real_change(change, t, np.ones(3, bool))
    assert real.tolist() == [True, False, False]
    # one pair only: no t-test, the 1 % floor decides
    change1, t1 = retrain.seed_matched_change(before[:1], after[:1])
    assert np.isnan(t1).all()
    assert retrain.real_change(change1, t1, np.array([True, True, False])).tolist() == [True, True, False]


def test_retrain_without_new_rows_keeps_numeric_types():
    """Regression: a features-only retrain concatenated an empty frame and turned the target into objects."""
    try:
        base = retrain.base_training()
    except FileNotFoundError:
        pytest.skip("no public regression dataset")
    from valuation import valuer
    if not valuer.MODEL_PATH.exists():
        pytest.skip("no trained model")
    import joblib
    v1 = joblib.load(valuer.MODEL_PATH)
    new = retrain.retrain(v1, base, pd.DataFrame(columns=base.columns), [], version_no=2)
    assert new["n_train"] == len(base) and np.isfinite(new["cv"]["r2"])
    assert new["version"].startswith("v2")


# ----------------------------------------------------------------------------- audit fixes (9 Dec)
HEADER = "latitude,longitude,price_tl,area_m2,zoning,listing_date"


def test_turkish_excel_cp1254_csv_keeps_letters():
    data = ("latitude;longitude;price_tl;area_m2;zoning;listing_date;title_deed\n"
            "36,79;31,44;3.000.000;1.000;Tarla;01.12.2026;Müstakil Tapulu\n").encode("cp1254")
    checked = upload.validate_listings(upload.read_table(data, "excel.csv"), today=TODAY)
    assert checked.errors == [] and checked.warnings == []
    assert checked.rows.iloc[0]["title_deed"] is not None


def test_tab_separated_csv_and_iso_datetime():
    data = (HEADER.replace(",", "\t") + "\n36.79\t31.44\t3000000\t1000\tTarla\t2026-12-01T00:00:00\n").encode()
    checked = upload.validate_listings(upload.read_table(data, "t.csv"), today=TODAY)
    assert checked.errors == [] and checked.rows.iloc[0]["listing_date"] == "2026-12-01"


def test_too_many_rows_or_features_is_refused():
    rows = "\n".join(["36.79,31.44,3000000,1000,Tarla,2026-12-01"] * (upload.MAX_ROWS + 1))
    with pytest.raises(upload.UploadError, match="at most"):
        upload.read_table(f"{HEADER}\n{rows}\n".encode(), "big.csv")
    pt = {"type": "Feature", "properties": {"type": "Park"}, "geometry": {"type": "Point", "coordinates": [31.44, 36.79]}}
    fc = {"type": "FeatureCollection", "features": [pt] * (upload.MAX_FEATURES + 1)}
    with pytest.raises(upload.UploadError, match="at most"):
        upload.validate_features(json.dumps(fc).encode(), "f.geojson")


def test_unusual_emsal_gabari_and_small_shares_are_warned():
    checked = _check("latitude,longitude,price_tl,area_m2,zoning,listing_date,far,max_height_m,title_deed\n"
                     "36.79,31.44,300000,100,Tarla,2026-12-01,5,80,Hisseli Tapu\n")
    assert checked.errors == [] and len(checked.rows) == 1
    assert {i.column for i in checked.warnings} >= {"far", "max_height_m", "area_m2"}


def test_feature_keys_any_case_and_multi_parts():
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"Type": "park"},
         "geometry": {"type": "MultiPoint", "coordinates": [[31.44, 36.79], [31.45, 36.80]]}},
        {"type": "Feature", "properties": {"TYPE": "Main road"},
         "geometry": {"type": "MultiLineString", "coordinates": [[[31.40, 36.80], [31.45, 36.82]],
                                                                [[31.41, 36.81], [31.42, 36.83]]]}}]}
    feats = upload.validate_features(json.dumps(fc).encode(), "f.geojson")
    assert feats.issues == [] and [f.kind for f in feats.features] == ["Park", "Park", "Main road", "Main road"]


def test_retrain_versions_are_unique_and_skip_small_shares():
    try:
        base = retrain.base_training()
    except FileNotFoundError:
        pytest.skip("no public regression dataset")
    from valuation import valuer
    if not valuer.MODEL_PATH.exists():
        pytest.skip("no trained model")
    import joblib
    from datetime import datetime
    v1 = joblib.load(valuer.MODEL_PATH)
    share = base.iloc[[0]].copy()
    share["point_id"], share["shared_title"], share["area_m2"] = "U0001", True, 90.0
    now = datetime(2026, 12, 9, 12, 0)
    a = retrain.retrain(v1, base, share, [], now=now)
    b = retrain.retrain(v1, base, share, [], now=now, parent=a)
    assert a["version"] == b["version"] and a["version_id"] != b["version_id"]
    assert a["n_new"] == 0 and a["n_uploaded"] == 1 and a["n_train"] == len(base)
    assert b["parent"] == a["version"]
