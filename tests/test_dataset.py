import numpy as np
import pytest
from shapely.geometry import Point

from valuation.dataset import (
    FEATURES,
    REGRESSION_COLUMNS,
    POINT_COLUMNS,
    build,
    clean_listings,
    location_features,
    spatial_autocorrelation,
)
from valuation.features import DISTANCE_LAYERS, DistanceLayers, to_projected
from valuation.listings import PRIVATE_COLUMNS
from valuation.rasters import RasterLayers


def _row(ilan, price="1000000", area="500", lat=36.78, lon=31.44, **kw):
    r = {"ilan_no": ilan, "listing_date": "2026-11-20", "url": f"https://x/{ilan}", "source": "sahibinden",
         "price_tl": price, "area_m2": area, "unit_tl_m2": "999999", "zoning_site": "Konut", "far": "0.3",
         "max_height_m": "", "title_deed_site": "Müstakil Tapulu", "shared_title": "False", "listed_by_site": "Sahibinden",
         "neighbourhood": "", "latitude": str(lat), "longitude": str(lon), "location_precision": "exact",
         "collector": "m1", "collected_on": "2026-11-28", "notes": "secret"}
    r.update(kw)
    return r


def _layers():
    x, y = to_projected([31.44], [36.78])
    geoms = {name: np.array([], dtype=object) for name in DISTANCE_LAYERS}
    geoms["schools"] = np.array([Point(x[0] + 300, y[0])], dtype=object)
    return DistanceLayers(geoms), RasterLayers({})


def test_clean_listings_recomputes_unit_price_and_drops_bad_rows():
    rows = [_row("1"), _row("1"), _row("2", price=""), _row("3", lat=""),
            _row("4", title_deed_site="Hisseli Tapu"), _row("5", listing_date="2026-11-18")]
    df, rep = clean_listings(rows)
    assert rep["dropped_duplicate_ilan_no"] == 1 and rep["dropped_missing_price_or_area"] == 1 and rep["dropped_needs_location"] == 1
    assert list(df.point_id) == ["P0001", "P0002", "P0003"]
    assert (df.unit_tl_m2 == 2000).all()  # the CSV's 999999 is ignored
    assert df.set_index("ilan_no").shared_title.to_dict() == {"1": False, "4": True, "5": False}
    assert df.set_index("ilan_no").listing_age_days["5"] == 10


def test_price_outlier_is_flagged_not_dropped():
    rows = [_row(str(i), price=str(1_000_000 + i * 10_000)) for i in range(10)] + [_row("99", price="900000000")]
    df, rep = clean_listings(rows)
    assert len(df) == 11 and rep["price_outliers"] == 1
    assert df.set_index("ilan_no").price_outlier["99"]


def test_location_features_same_for_any_location():
    d, r = _layers()
    out = location_features([31.44], [36.78], d, r)
    assert out.dist_school_m.iloc[0] == pytest.approx(300)
    assert np.isnan(out.ndvi.iloc[0])  # no GEE rasters yet -> NaN, schema unchanged


def test_build_outputs_have_no_private_fields():
    d, r = _layers()
    points, regression, private, rep = build([_row("1"), _row("2", lat=36.79)], d, r)
    assert list(points.columns[:-1]) == POINT_COLUMNS and list(regression.columns) == REGRESSION_COLUMNS
    for frame in (points, regression):
        assert not set(PRIVATE_COLUMNS) & set(frame.columns)
        assert not frame.astype(str).apply(lambda c: c.str.contains("secret|https://")).any(axis=None)
    assert set(private.ilan_no) == {"1", "2"} and "url" in private
    assert set(FEATURES) <= set(regression.columns)
    assert "ndvi" in rep["empty_feature_columns"] and "land_cover" in rep["missing_raster_layers"]


def test_morans_i_detects_clustered_prices():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 10_000, 200), rng.uniform(0, 10_000, 200)
    clustered = np.log(1000 + x / 5) + rng.normal(0, 0.01, 200)  # east is pricier
    summary, lisa = spatial_autocorrelation(x, y, clustered, permutations=199)
    assert summary["morans_I"] > 0.5 and summary["p_sim"] < 0.01
    assert {"High-High", "Low-Low"} <= set(lisa.lisa_cluster)
    random_summary, _ = spatial_autocorrelation(x, y, rng.normal(size=200), permutations=199)
    assert abs(random_summary["morans_I"]) < 0.1


def test_site_wording_is_grouped_and_unknown_wording_reported():
    rows = [_row("1", zoning_site="Turizm + Ticari", listed_by_site="From Owner"),
            _row("2", zoning_site="Kat Karşılığı")]
    df, rep = clean_listings(rows)
    by = df.set_index("ilan_no")
    assert by.zoning["1"] == "Tourism + Commercial" and by.listed_by["1"] == "Owner"
    assert by.zoning["2"] == "Unmapped" and rep["unmapped_wording"] == {"zoning": ["Kat Karşılığı"]}
    assert by.title_deed["1"] == "Separate Title"


def test_shapefile_names_are_short_unique_and_cover_every_column():
    from valuation.dataset import POINT_COLUMNS, shapefile_names

    names = shapefile_names([*POINT_COLUMNS, "lisa_I", "lisa_p", "lisa_cluster"])
    assert all(len(n) <= 10 for n in names.values())
    assert len({n.lower() for n in names.values()}) == len(names)


def test_value_points_write_as_shapefile_with_all_attributes(tmp_path):
    import geopandas as gpd

    from valuation.dataset import shapefile_frame, shapefile_names

    d, r = _layers()
    points, regression, _, _ = build([_row("1"), _row("2", lat=36.79)], d, r)
    assert set(FEATURES) <= set(points.columns)  # "points with all attributes"
    assert {"latitude", "longitude"} <= set(regression.columns)
    path = tmp_path / "value_points.shp"
    shapefile_frame(points).to_file(path, driver="ESRI Shapefile", encoding="utf-8")
    back = gpd.read_file(path)
    names = shapefile_names(points.columns.drop("geometry"))
    assert list(back.columns.drop("geometry")) == list(names.values())
    assert back[names["listing_date"]].tolist() == ["2026-11-20", "2026-11-20"]
    assert back[names["unit_tl_m2"]].tolist() == [2000.0, 2000.0]


def test_a_village_centre_location_is_left_out_and_reported():
    from valuation.dataset import clean_listings

    base = {"listing_date": "2026-11-20", "collected_on": "2026-11-30", "price_tl": "1000000", "area_m2": "500",
            "zoning_site": "Konut", "title_deed_site": "Müstakil Tapulu", "listed_by_site": "Sahibinden",
            "neighbourhood": "Side", "source": "sahibinden"}
    rows = [{**base, "ilan_no": "1", "url": "u1", "latitude": "36.77", "longitude": "31.39",
             "location_precision": "approximate"},
            {**base, "ilan_no": "2", "url": "u2", "latitude": "36.71", "longitude": "31.61",
             "location_precision": "neighbourhood"}]
    df, report = clean_listings(rows)
    assert len(df) == 1 and report["dropped_village_centre_location"] == 1
