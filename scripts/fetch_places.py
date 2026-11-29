"""Download the neighbourhood / village points of Manavgat from OpenStreetMap (run once).

    .venv\\Scripts\\python scripts/fetch_places.py

Saves data/boundary/places.csv (name, place type, latitude, longitude). The collection form uses it to jump the
map to a listing's neighbourhood ("Kızılot Mh." -> zoom to Kızılot) and to suggest neighbourhood names.
Data © OpenStreetMap contributors (ODbL).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import geopandas as gpd
import osmnx as ox

ROOT = Path(__file__).resolve().parent.parent
BOUNDARY_PATH = ROOT / "data" / "boundary" / "manavgat.geojson"
OUT = ROOT / "data" / "boundary" / "places.csv"
PLACE_TYPES = ["town", "suburb", "neighbourhood", "quarter", "village", "hamlet"]


def main() -> None:
    if not BOUNDARY_PATH.exists():
        sys.exit("Boundary missing: run `python scripts/fetch_boundary.py` first.")
    district = gpd.read_file(BOUNDARY_PATH).to_crs(4326)
    area = district.to_crs(32636).buffer(500).to_crs(4326).union_all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gdf = ox.features_from_polygon(area, {"place": PLACE_TYPES})
    gdf = gdf[gdf["name"].notna()].copy()
    pts = gdf.to_crs(32636).geometry.representative_point().to_crs(4326)
    out = gdf.assign(latitude=pts.y.round(6), longitude=pts.x.round(6))[["name", "place", "latitude", "longitude"]]
    out = out.drop_duplicates("name").sort_values("name")
    out.to_csv(OUT, index=False, encoding="utf-8", lineterminator="\n")  # write_text doubled \r on Windows
    print(f"Saved {len(out)} places to {OUT}")
    print(out.place.value_counts().to_string())


if __name__ == "__main__":
    main()
