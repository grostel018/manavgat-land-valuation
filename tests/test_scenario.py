"""What-if scenarios (valuation/scenario.py) with a made-up model: price falls with distance to a park."""

import numpy as np
import pandas as pd
import pytest
import shapely

from valuation import scenario
from valuation.features import DistanceLayers, to_projected


class _Model:  # log price = log(1000) - distance to the nearest park in km
    def predict(self, X):
        return np.log(1000.0) - X["dist_park_m"].to_numpy(float) / 1000.0


BUNDLE = {"model": _Model(), "numeric": ["dist_park_m"], "categorical": [], "log_residual_q10": -0.1,
          "log_residual_q90": 0.1, "reference_parcel": {}}
LAT, LON = 36.79, 31.44  # Manavgat


def _cells():
    x, y = to_projected(np.array([LON, LON + 0.05]), np.array([LAT, LAT]))  # one cell here, one ~4.5 km east
    return pd.DataFrame({"x": x, "y": y, "dist_park_m": [3000.0, 3000.0]})


def test_a_new_park_raises_the_value_only_where_it_brings_a_park_closer():
    park = scenario.NewFeature("Park", [(LAT, LON)])
    out = scenario.cell_changes(BUNDLE, _cells(), [park])
    assert out.after_tl_m2.iloc[0] == pytest.approx(1000.0)  # park on the cell: distance 3 km -> 0
    assert out.change_pct.iloc[0] == pytest.approx((np.e ** 3 - 1) * 100)
    assert out.change_pct.iloc[1] == pytest.approx(0.0)  # 4.5 km away is further than its 3 km park
    assert list(scenario.change_class(out.change_pct)) == [6, scenario.NO_CHANGE_CLASS]


def test_a_road_needs_two_points_and_counts_as_a_main_road():
    road = scenario.NewFeature("Main road", [(LAT, LON)])
    assert road.geometry() is None and scenario.added_by_layer([road]) == {}
    road.coords.append((LAT + 0.01, LON))
    assert isinstance(road.geometry(), shapely.LineString) and road.layer == "main_roads"


def test_with_features_adds_to_the_distance_layers():
    x, y = to_projected(LON, LAT)
    far = shapely.Point(float(x) + 5000, float(y))
    layers = DistanceLayers({"parks": np.array([far], dtype=object)})
    before = layers.distances([float(x)], [float(y)])["dist_park_m"].iloc[0]
    after = scenario.with_features(layers, [scenario.NewFeature("Park", [(LAT, LON)])])
    assert before == pytest.approx(5000) and after.distances([float(x)], [float(y)])["dist_park_m"].iloc[0] < 1


def test_change_labels_match_the_colours():
    assert len(scenario.change_labels()) == len(scenario.CHANGE_COLORS)
    assert scenario.change_labels()[scenario.NO_CHANGE_CLASS] == "about 0"
