"""What-if scenarios (brief: "change emsal or add a new metro station or park, and see the change in predicted
values"), without Streamlit so they can be tested.

A scenario is a list of new features (a park, a bus / metro station, a school, a hospital, a hotel as points; a
main road as a line) plus, for one parcel, changed details (emsal, gabari, zoning, title deed). New features are
added to the OpenStreetMap distance layers (`DistanceLayers.with_added`), so the distance features of every
location near them shrink, and the model predicts again:
  * `parcel_before_after`: the chosen parcel, before and after all the changes;
  * `cell_changes`: every grid cell (the typical parcel), before and after the new features only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shapely

from valuation.features import DISTANCE_LAYERS, DistanceLayers, to_projected

# What a visitor can add -> (OSM distance layer it joins, geometry kind)
FEATURE_TYPES: dict[str, tuple[str, str]] = {
    "Park": ("parks", "point"),
    "Bus / metro station": ("public_transport", "point"),
    "School": ("schools", "point"),
    "Hospital / clinic": ("hospitals", "point"),
    "Hotel / resort": ("hotels", "point"),
    "Main road": ("main_roads", "line"),
}
CHANGE_BREAKS = [-10.0, -1.0, 1.0, 5.0, 10.0, 25.0]  # % change classes of the change map; |change| < 1 % not shown
CHANGE_COLORS = ["#2C7BB6", "#92C5DE", "#FFFFFF", "#FEE090", "#FDAE61", "#F46D43", "#A50026"]
NO_CHANGE_CLASS = 2


@dataclass
class NewFeature:
    kind: str                                   # a FEATURE_TYPES key
    coords: list[tuple[float, float]] = field(default_factory=list)  # (lat, lon) points; a road needs 2 or more

    @property
    def layer(self) -> str:
        return FEATURE_TYPES[self.kind][0]

    def geometry(self):
        """The feature in EPSG:32636 (metres), or None while a road has fewer than two points."""
        if not self.coords:
            return None
        lat = np.array([c[0] for c in self.coords], float)
        lon = np.array([c[1] for c in self.coords], float)
        x, y = to_projected(lon, lat)
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        if FEATURE_TYPES[self.kind][1] == "line":
            return shapely.LineString(np.column_stack([x, y])) if len(x) >= 2 else None
        return shapely.Point(float(x[0]), float(y[0]))


def added_by_layer(features: list[NewFeature]) -> dict[str, list]:
    out: dict[str, list] = {}
    for f in features:
        geom = f.geometry()
        if geom is not None:
            out.setdefault(f.layer, []).append(geom)
    return out


def with_features(distances: DistanceLayers, features: list[NewFeature]) -> DistanceLayers:
    """The distance layers with the scenario's new features added."""
    for layer, geoms in added_by_layer(features).items():
        distances = distances.with_added(layer, geoms)
    return distances


def updated_distances(cells: pd.DataFrame, features: list[NewFeature]) -> pd.DataFrame:
    """The cells' distance columns after the new features: the old distance or the distance to the nearest new
    feature of that layer, whichever is smaller. Only the layers that gained features change."""
    out = cells.copy()
    points = shapely.points(cells["x"].to_numpy(float), cells["y"].to_numpy(float))
    for layer, geoms in added_by_layer(features).items():
        col = DISTANCE_LAYERS[layer]["column"]
        tree = shapely.STRtree(np.asarray(geoms, dtype=object))
        (src, _), dist = tree.query_nearest(points, return_distance=True, all_matches=False)
        new = np.full(len(points), np.inf)
        new[src] = dist
        old = out[col].to_numpy(float)
        out[col] = np.where(np.isnan(old), new, np.minimum(old, new))
    return out


def cell_changes(bundle: dict, cells: pd.DataFrame, features: list[NewFeature], parcel: dict | None = None
                 ) -> pd.DataFrame:
    """Before / after TL/m² of the typical parcel in every grid cell, and the % change, for the new features."""
    from valuation.grid import predict_cells

    before = predict_cells(bundle, cells, parcel=parcel)
    after = predict_cells(bundle, updated_distances(cells, features), parcel=parcel)
    b, a = before["pred_tl_m2"].to_numpy(), after["pred_tl_m2"].to_numpy()
    return pd.DataFrame({"before_tl_m2": b, "after_tl_m2": a, "change_pct": (a / b - 1.0) * 100.0,
                         "extrapolated": before["extrapolated"].to_numpy() | after["extrapolated"].to_numpy()},
                        index=cells.index)


def change_class(change_pct) -> np.ndarray:
    """Class 0..6 of each % change (see CHANGE_BREAKS); NO_CHANGE_CLASS for |change| < 1 %."""
    return np.searchsorted(CHANGE_BREAKS, np.asarray(change_pct, float), side="right")


def change_labels() -> list[str]:
    b = [f"{v:+g} %" for v in CHANGE_BREAKS]
    return [f"< {b[0]}", f"{b[0]} to {b[1]}", "about 0", f"{b[2]} to {b[3]}", f"{b[3]} to {b[4]}",
            f"{b[4]} to {b[5]}", f"> {b[5]}"]


def parcel_before_after(lon: float, lat: float, before: dict, after: dict, features: list[NewFeature],
                        bundle: dict, distances: DistanceLayers, raster_dir=None) -> pd.DataFrame:
    """Two rows (Before, After) with the parcel's features and predicted TL/m², range and extrapolation flag."""
    from valuation.valuer import value_locations

    kw = {} if raster_dir is None else {"raster_dir": raster_dir}
    rows = [value_locations(lon, lat, before, bundle, distances, **kw),
            value_locations(lon, lat, after, bundle, with_features(distances, features), **kw)]
    return pd.concat(rows, ignore_index=True).assign(state=["Before", "After"])
