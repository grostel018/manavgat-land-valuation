import math

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from valuation.features import DISTANCE_COLUMNS, DISTANCE_LAYERS, PROJECTED_CRS, DistanceLayers, to_projected


def _layers(**geoms):
    return DistanceLayers({name: np.array(geoms.get(name, []), dtype=object) for name in DISTANCE_LAYERS})


def test_distances_to_points_lines_and_polygons():
    layers = _layers(
        schools=[Point(0, 0), Point(100, 0)],
        main_roads=[LineString([(0, 50), (200, 50)])],
        parks=[box(10, 10, 20, 20)],
    )
    df = layers.distances([3, 100], [4, 0])
    assert list(df.columns) == DISTANCE_COLUMNS
    assert df.dist_school_m.tolist() == [5.0, 0.0]
    assert df.dist_main_road_m.tolist() == [46.0, 50.0]
    assert df.dist_park_m.iloc[0] == pytest.approx(math.hypot(7, 6))


def test_point_inside_polygon_is_zero():
    df = _layers(parks=[box(0, 0, 10, 10)]).distances([5], [5])
    assert df.dist_park_m.iloc[0] == 0.0


def test_empty_layer_gives_nan():
    df = _layers().distances([0], [0])
    assert df.isna().all(axis=None)


def test_scenario_adding_a_park_only_lowers_that_distance():
    base = _layers(parks=[Point(1000, 0)], schools=[Point(0, 300)])
    scenario = base.with_added("parks", [Point(10, 0)])
    before, after = base.distances([0], [0]), scenario.distances([0], [0])
    assert before.dist_park_m.iloc[0] == 1000 and after.dist_park_m.iloc[0] == 10
    assert after.dist_school_m.iloc[0] == before.dist_school_m.iloc[0]
    assert base.distances([0], [0]).dist_park_m.iloc[0] == 1000  # original is unchanged


def test_unknown_scenario_layer_rejected():
    with pytest.raises(KeyError):
        _layers().with_added("metro", [Point(0, 0)])


def test_load_from_geopackage(tmp_path):
    path = tmp_path / "osm.gpkg"
    gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(0, 0)], crs=PROJECTED_CRS).to_file(
        path, layer="hospitals", driver="GPKG")
    df = DistanceLayers.load(path).distances([30], [40])
    assert df.dist_hospital_m.iloc[0] == 50.0
    assert np.isnan(df.dist_school_m.iloc[0])  # missing layer -> NaN, not a crash


def test_to_projected_manavgat_is_in_utm36():
    x, y = to_projected([31.4433], [36.7867])
    assert 300_000 < x[0] < 400_000 and 4_060_000 < y[0] < 4_090_000
