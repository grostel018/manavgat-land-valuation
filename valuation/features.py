"""Accessibility (distance) features computed locally from the stored OpenStreetMap vector layers.

The same code serves listing points, any clicked location in the app and the whole prediction grid.
Scenarios ("add a park here") work by adding geometries and recomputing; no external service is used.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely import STRtree

ROOT = Path(__file__).resolve().parent.parent
OSM_GPKG = ROOT / "data" / "osm" / "osm_layers.gpkg"
PROJECTED_CRS = "EPSG:32636"  # WGS 84 / UTM zone 36N, used for all distances and the regression x/y

# layer name -> OSM tags to download, the feature column it produces, and its meaning.
# tags=None marks the city centre, which is a single point found by name.
DISTANCE_LAYERS: dict[str, dict] = {
    "city_centre": {"tags": None, "column": "dist_city_centre_m",
                    "description": "Distance to Manavgat town centre"},
    "main_roads": {"tags": {"highway": ["motorway", "trunk", "primary", "secondary", "motorway_link",
                                        "trunk_link", "primary_link", "secondary_link"]},
                   "lines_only": True, "column": "dist_main_road_m",
                   "description": "Distance to the nearest motorway, trunk, primary or secondary road"},
    "public_transport": {"tags": {"highway": "bus_stop", "public_transport": ["platform", "stop_position", "station"],
                                  "amenity": "bus_station"},
                         "column": "dist_public_transport_m",
                         "description": "Distance to the nearest bus stop or station"},
    "schools": {"tags": {"amenity": ["school", "college", "university"]}, "column": "dist_school_m",
                "description": "Distance to the nearest school, college or university"},
    "hospitals": {"tags": {"amenity": ["hospital", "clinic"]}, "column": "dist_hospital_m",
                  "description": "Distance to the nearest hospital or clinic"},
    "parks": {"tags": {"leisure": ["park", "garden", "playground"]}, "column": "dist_park_m",
              "description": "Distance to the nearest park, public garden or playground"},
    "coast": {"tags": {"natural": "coastline"}, "lines_only": True, "column": "dist_coast_m",
              "description": "Distance to the sea coastline"},
    "rivers": {"tags": {"waterway": ["river"]}, "lines_only": True, "column": "dist_river_m",
               "description": "Distance to the nearest river (e.g. Manavgat River)"},
    "hotels": {"tags": {"tourism": ["hotel", "resort"]}, "column": "dist_hotel_m",
               "description": "Distance to the nearest hotel or resort (tourism zone proxy)"},
}
DISTANCE_COLUMNS = [spec["column"] for spec in DISTANCE_LAYERS.values()]


class DistanceLayers:
    """Nearest-feature distances (metres) for any set of points in PROJECTED_CRS."""

    def __init__(self, layers: dict[str, np.ndarray]):
        # layers: name -> array of shapely geometries in PROJECTED_CRS
        self.layers = {name: np.asarray(geoms, dtype=object) for name, geoms in layers.items()}
        self._trees = {name: STRtree(geoms) for name, geoms in self.layers.items() if len(geoms)}

    @classmethod
    def load(cls, path: Path = OSM_GPKG) -> "DistanceLayers":
        import geopandas as gpd
        import pyogrio

        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found. Run `python scripts/osm_download.py` first.")
        available = {name for name, _ in pyogrio.list_layers(path)}
        layers = {}
        for name in DISTANCE_LAYERS:
            if name in available:
                gdf = gpd.read_file(path, layer=name).to_crs(PROJECTED_CRS)
                layers[name] = gdf.geometry.values
            else:
                layers[name] = np.array([], dtype=object)
        return cls(layers)

    def with_added(self, name: str, geometries) -> "DistanceLayers":
        """Scenario helper: a copy with extra geometries (PROJECTED_CRS) added to one layer."""
        if name not in DISTANCE_LAYERS:
            raise KeyError(f"Unknown layer {name!r}. Choose one of {list(DISTANCE_LAYERS)}")
        layers = dict(self.layers)
        layers[name] = np.concatenate([layers.get(name, np.array([], dtype=object)),
                                       np.asarray(list(geometries), dtype=object)])
        return DistanceLayers(layers)

    def distances(self, x, y) -> pd.DataFrame:
        """One row per point, one `dist_*_m` column per layer. NaN where a layer has no features."""
        points = shapely.points(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        out = {}
        for name, spec in DISTANCE_LAYERS.items():
            col = np.full(len(points), np.nan)
            tree = self._trees.get(name)
            if tree is not None and len(points):
                (src, _), dist = tree.query_nearest(points, return_distance=True, all_matches=False)
                col[src] = dist
            out[spec["column"]] = col
        return pd.DataFrame(out)


def to_projected(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 lon/lat -> PROJECTED_CRS x/y (metres)."""
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", PROJECTED_CRS, always_xy=True)
    return t.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
