"""Unit tests of the web app's valuation logic (valuation/valuer.py): no Streamlit, no real data needed."""

import numpy as np
import pandas as pd
import pytest

from valuation import valuer


def test_fair_price_labels_use_the_tolerance_band():
    assert valuer.fair_price(1_000_000, 1000, 1000).label == "Fair"          # exactly the prediction
    assert valuer.fair_price(1_140_000, 1000, 1000).label == "Fair"          # +14 %
    assert valuer.fair_price(1_160_000, 1000, 1000).label == "Overpriced"    # +16 %
    assert valuer.fair_price(840_000, 1000, 1000).label == "Underpriced"     # -16 %
    assert valuer.fair_price(840_000, 1000, 1000, tolerance=0.20).label == "Fair"
    fp = valuer.fair_price(1_500_000, 500, 2000)
    assert fp.asking_tl_m2 == 3000 and fp.difference_pct == pytest.approx(50.0)


@pytest.mark.parametrize("asking, area, pred", [(0, 100, 1000), (1000, 0, 1000), (1000, 100, np.nan), (None, 1, 1)])
def test_fair_price_rejects_missing_inputs(asking, area, pred):
    with pytest.raises(ValueError):
        valuer.fair_price(asking, area, pred)


def test_public_listings_drop_private_fields_and_add_out_of_fold_predictions():
    vp = pd.DataFrame({"point_id": ["P0001", "P0002"], "longitude": [31.4, 31.5], "latitude": [36.8, 36.9],
                       "price_tl": [1e6, 2e6], "area_m2": [1000, 500], "unit_tl_m2": [1000, 4000],
                       "ilan_no": ["123", "456"], "url": ["u", "v"], "notes": ["x", "y"], "collector": ["a", "b"]})
    cv = pd.DataFrame({"point_id": ["P0002"], "pred_Ridge regression": [3500.0]})
    out = valuer.public_listings(vp, cv, "Ridge regression")
    assert not {"ilan_no", "url", "notes", "collector", "block_no", "parcel_no"} & set(out.columns)
    assert np.isnan(out.oof_tl_m2.iloc[0]) and out.oof_tl_m2.iloc[1] == 3500.0
    assert valuer.public_listings(vp, cv, "LightGBM").oof_tl_m2.isna().all()  # other model type: no OOF


def test_parcel_columns_fill_model_ad_features():
    cols = valuer.parcel_columns({"area_m2": 1000, "zoning": "Residential", "far": None, "title_deed": np.nan}, 3)
    assert len(cols) == 3 and cols.log_area_m2.iloc[0] == pytest.approx(np.log(1000))
    assert np.isnan(cols.far.iloc[0]) and cols.title_deed.iloc[0] is None and cols.listing_age_days.iloc[0] == 0
    assert np.isnan(valuer.parcel_columns({"area_m2": 0}, 1).log_area_m2.iloc[0])


def test_nearest_listing_only_matches_close_points():
    df = pd.DataFrame({"point_id": ["A", "B"], "longitude": [31.40, 31.50], "latitude": [36.80, 36.80]})
    assert valuer.nearest_listing(df, 31.50001, 36.80001) == "B"
    assert valuer.nearest_listing(df, 31.45, 36.80) is None
    assert valuer.nearest_listing(df.iloc[:0], 31.4, 36.8) is None


def test_inside_district_check():
    import shapely

    square = shapely.box(31.0, 36.5, 32.0, 37.5)
    assert valuer.inside(square, 31.5, 37.0) and not valuer.inside(square, 33.0, 37.0)
    assert valuer.inside(None, 0, 0)  # no boundary file: do not block


def test_model_info_reads_the_bundle():
    info = valuer.model_info({"model_name": "LightGBM", "trained_on": "2026-12-12", "n_train": 300,
                              "cv": {"r2": 0.5, "rmse_tl_m2": 1234.0}})
    assert (info.name, info.trained_on, info.n_train, info.r2) == ("LightGBM", "2026-12-12", 300, 0.5)
    assert "2026-12-12" in info.version


def test_comparables_are_nearest_first_and_can_exclude_the_subject():
    df = pd.DataFrame({"point_id": ["A", "B", "C"], "longitude": [31.40, 31.41, 31.60],
                       "latitude": [36.80, 36.80, 36.80], "unit_tl_m2": [1, 2, 3]})
    out = valuer.comparables(df, 31.40, 36.80, k=2)
    assert list(out.point_id) == ["A", "B"] and out.distance_km.iloc[1] == pytest.approx(0.89, abs=0.02)
    assert list(valuer.comparables(df, 31.40, 36.80, k=2, exclude="A").point_id) == ["B", "C"]


def test_nearest_place():
    places = pd.DataFrame({"name": ["Side", "Manavgat"], "latitude": [36.77, 36.79], "longitude": [31.39, 31.44]})
    assert valuer.nearest_place(places, 31.441, 36.791)[0] == "Manavgat"
    assert valuer.nearest_place(places.iloc[:0], 31.4, 36.8) is None


def test_class_breaks_are_quantiles():
    assert list(valuer.class_breaks(np.arange(1, 101), 4)) == pytest.approx([25.75, 50.5, 75.25])
    assert len(valuer.class_breaks([np.nan])) == 0


def test_area_profile_changes_only_the_area():
    class Model:  # predicts log price = -0.5 * log(area): halves per 4x area
        def predict(self, X):
            return -0.5 * X["log_area_m2"].to_numpy()

    bundle = {"model": Model(), "numeric": ["log_area_m2", "area_m2"], "categorical": [],
              "log_residual_q10": -0.1, "log_residual_q90": 0.1}
    valued = pd.DataFrame({"area_m2": [500.0], "log_area_m2": [np.log(500.0)], "dist_coast_m": [1000.0]})
    prof = valuer.area_profile(valued, bundle, [100, 400])
    assert prof.pred_tl_m2.iloc[0] == pytest.approx(2 * prof.pred_tl_m2.iloc[1])


def test_out_of_fold_predictions_are_not_used_after_point_ids_were_renumbered():
    vp = pd.DataFrame({"point_id": ["P0001", "P0002"], "unit_tl_m2": [1000.0, 4000.0]})
    cv = pd.DataFrame({"point_id": ["P0001", "P0002"], "observed_tl_m2": [1000.0, 2500.0],  # P0002 is now another
                       "pred_Ridge regression": [900.0, 2600.0]})                            # listing
    out = valuer.public_listings(vp, cv, "Ridge regression")
    assert out.oof_tl_m2.iloc[0] == 900.0 and np.isnan(out.oof_tl_m2.iloc[1])


def _search_frame():
    return pd.DataFrame({
        "point_id": ["A", "B", "C", "D"], "price_tl": [1e6, 3e6, 2e6, 5e5], "area_m2": [500, 1000, 400, 250],
        "unit_tl_m2": [2000.0, 3000.0, 5000.0, 2000.0], "oof_tl_m2": [2500.0, 3000.0, 4000.0, np.nan],
        "zoning": ["Residential", "Agricultural Field", "Residential", "Residential"],
        "title_deed": ["Separate Title", "Shared Title", "Separate Title", "Separate Title"]})


def test_value_classes_follow_the_fair_band():
    out = valuer.value_classes([800, 1000, 1200, 500], [1000, 1000, 1000, np.nan], 0.15)
    assert list(out) == ["Underpriced", "Fair", "Overpriced", "No prediction"]


def test_search_ranks_best_value_first_and_puts_unpredicted_last():
    out = valuer.search_listings(_search_frame())
    assert list(out.point_id) == ["A", "B", "C", "D"] and list(out["rank"]) == [1, 2, 3, 4]
    assert out.value_ratio.iloc[0] == pytest.approx(0.8) and out.difference_pct.iloc[2] == pytest.approx(25.0)
    assert list(out.value_class) == ["Underpriced", "Fair", "Overpriced", "No prediction"]


def test_search_filters_budget_area_zoning_title_and_class():
    df = _search_frame()
    assert list(valuer.search_listings(df, max_budget_tl=2e6).point_id) == ["A", "C", "D"]
    assert list(valuer.search_listings(df, area_m2=(300, 600)).point_id) == ["A", "C"]
    assert list(valuer.search_listings(df, zonings=["Agricultural Field"]).point_id) == ["B"]
    assert "B" not in set(valuer.search_listings(df, hide_shared_title=True).point_id)
    assert list(valuer.search_listings(df, classes=["Underpriced", "Fair"]).point_id) == ["A", "B"]
    assert valuer.search_listings(df, zonings=[]).empty


def test_search_marks_gaps_beyond_the_models_usual_error():
    out = valuer.search_listings(_search_frame(), log_residual_range=(np.log(0.9), np.log(1.2)))
    flags = dict(zip(out.point_id, out.outside_range))
    assert flags == {"A": True, "B": False, "C": True, "D": False}  # 0.80 < 0.9; 1.25 > 1.2; no prediction: no flag


@pytest.mark.parametrize("text", ["36.92794, 31.37642", "36.92794 31.37642", "36.92794,31.37642",
                                  "Latitude, longitude\t36.92794, 31.37642", "36,92794; 31,37642",
                                  " 36.92794 ,  31.37642 "])
def test_parse_lat_lon_reads_typed_and_pasted_positions(text):
    assert valuer.parse_lat_lon(text) == (36.92794, 31.37642, False)


def test_parse_lat_lon_swaps_a_longitude_first_pair_and_rejects_nonsense():
    assert valuer.parse_lat_lon("31.37642, 36.92794") == (36.92794, 31.37642, True)
    assert valuer.parse_lat_lon("39.9, 32.85") == (39.9, 32.85, False)  # Ankara: valid, outside, not swapped
    for bad in ["", "36.9", "1, 2, 3", "abc", "95, 31"]:
        with pytest.raises(ValueError):
            valuer.parse_lat_lon(bad)


@pytest.mark.parametrize("link", [
    "https://www.google.com/maps/place/Manavgat/@36.9,31.3,15z/data=!3m1!4b1!4m6!3m5!1s0x0:0x0!8m2!3d36.92794!4d31.37642",
    "https://www.google.com/maps?q=36.92794,31.37642",
    "https://maps.google.com/?ll=36.92794,31.37642&z=16",
    "https://www.google.com/maps/search/36.92794,+31.37642?entry=tts",
    "https://www.google.com/maps/place/36%C2%B055'40.6%22N/@36.92794,31.37642,17z",
    "https://consent.google.com/m?continue=https://www.google.com/maps/search/36.92794,%2B31.37642%3Fentry%3Dtts",
    "www.google.com/maps/@36.92794,31.37642,17z",
])
def test_parse_location_reads_google_maps_links(link):
    assert valuer.parse_location(link, resolve=lambda u: u) == (36.92794, 31.37642, False)


def test_parse_location_refuses_short_links_without_calling_google(monkeypatch):
    import urllib.request

    def no_web(*_a, **_k):
        raise AssertionError("the app must not open any address")

    monkeypatch.setattr(urllib.request, "urlopen", no_web)
    for short in ("https://maps.app.goo.gl/abc", "maps.app.goo.gl/abc", "https://goo.gl/maps/abc"):
        with pytest.raises(ValueError, match="not opened"):
            valuer.parse_location(short)
    assert valuer.parse_location("https://www.google.com/maps/place/x/@36.92794,31.37642,17z")[:2] == (36.92794, 31.37642)
    assert valuer.parse_location("36.92794, 31.37642", resolve=None)[:2] == (36.92794, 31.37642)  # no link, no web
    with pytest.raises(ValueError, match="no coordinates"):
        valuer.parse_location("https://www.google.com/maps/place/Manavgat", resolve=lambda u: u)
