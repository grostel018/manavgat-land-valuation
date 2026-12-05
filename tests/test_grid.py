"""The stored prediction grid, the price index and mahalle summaries (valuation/grid.py)."""

import numpy as np
import pandas as pd
import pytest

from valuation import grid


class _Model:  # log price = log(1000) + 0.001 * area_m2 when zoning == "R", else log(1000)
    def predict(self, X):
        return np.log(1000.0) + np.where(X["zoning"] == "R", 0.001 * X["area_m2"].to_numpy(float), 0.0)


BUNDLE = {"model": _Model(), "numeric": ["area_m2"], "categorical": ["zoning"], "log_residual_q10": -0.1,
          "log_residual_q90": 0.1, "reference_parcel": {"area_m2": 1000.0, "zoning": "A"}}


def _cells():
    return pd.DataFrame({"row": [0, 0, 1], "col": [0, 1, 1], "x": [100.0, 300.0, 300.0], "y": [300.0, 300.0, 100.0]})


def test_save_and_load_round_trip(tmp_path):
    cells = _cells().drop(columns=["row", "col"])
    grid.save_grid(cells, [0, 0, 1], [0, 1, 1], {"cell": 200.0, "left": 0, "top": 400, "rows": 2, "cols": 2},
                   tmp_path / "g.parquet", tmp_path / "g.json")
    loaded, meta = grid.load_grid(tmp_path / "g.parquet", tmp_path / "g.json")
    assert list(loaded.row) == [0, 0, 1] and meta["rows"] == 2 and meta["crs"] == "EPSG:32636"
    assert grid.load_grid(tmp_path / "missing.parquet", tmp_path / "g.json") is None


def test_predict_cells_uses_the_reference_parcel_and_overrides():
    cells = _cells()
    assert grid.predict_cells(BUNDLE, cells).pred_tl_m2.to_numpy() == pytest.approx([1000.0] * 3)
    residential = grid.predict_cells(BUNDLE, cells, zoning="R").pred_tl_m2.iloc[0]
    assert residential == pytest.approx(1000.0 * np.e)  # exp(0.001 * 1000)
    bigger = grid.predict_cells(BUNDLE, cells, zoning="R", parcel={"area_m2": 2000.0}).pred_tl_m2.iloc[0]
    assert bigger == pytest.approx(1000.0 * np.e ** 2)


def test_to_raster_places_cells_and_leaves_the_rest_empty():
    r = grid.to_raster([1.0, 2.0, 3.0], _cells(), {"rows": 2, "cols": 2})
    assert r[0, 0] == 1 and r[0, 1] == 2 and r[1, 1] == 3 and np.isnan(r[1, 0])


def test_price_index_is_100_at_the_median_of_reliable_cells():
    index, median = grid.price_index([100.0, 200.0, 300.0, 9999.0], [False, False, False, True])
    assert median == 200.0 and list(index[:3]) == [50.0, 100.0, 150.0] and np.isnan(index[3])
    nothing, m = grid.price_index([1.0], [True])
    assert np.isnan(nothing[0]) and np.isnan(m)


def test_index_classes_and_labels():
    assert list(grid.index_class([10, 60, 90, 100, 150, 500, np.nan])) == [0, 1, 2, 3, 4, 5, -1]
    labels = grid.index_labels()
    assert len(labels) == len(grid.INDEX_COLORS) and labels[0] == "< 50" and labels[-1] == "> 200"


def test_mahalle_summary_takes_the_median_of_cells_inside_each_area():
    import geopandas as gpd
    from shapely.geometry import box

    areas = gpd.GeoDataFrame({"name": ["West", "East", "Empty"]},
                             geometry=[box(0, 0, 200, 400), box(200, 0, 400, 400), box(1000, 1000, 1100, 1100)],
                             crs="EPSG:32636")
    out = grid.mahalle_summary(_cells(), [100.0, 200.0, 400.0], [50.0, 100.0, 200.0], areas, min_cells=1)
    by = out.set_index("name")
    assert by.loc["West", "cells"] == 1 and by.loc["West", "index"] == 50.0
    assert by.loc["East", "cells"] == 2 and by.loc["East", "median_tl_m2"] == 300.0
    assert by.loc["Empty", "cells"] == 0 and np.isnan(by.loc["Empty", "index"])
