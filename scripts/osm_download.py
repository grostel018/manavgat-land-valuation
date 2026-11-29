"""Download the OpenStreetMap layers used for the accessibility features, once, while building the dataset.

    .venv\\Scripts\\python scripts/osm_download.py

Saves every layer into data/osm/osm_layers.gpkg (EPSG:32636) and the download metadata into
data/osm/layers.json. The app then computes distances locally from this file (valuation/features.py);
it never calls OpenStreetMap while running. Data © OpenStreetMap contributors (ODbL).
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import date
from pathlib import Path

import geopandas as gpd
import osmnx as ox
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from valuation.features import DISTANCE_LAYERS, OSM_GPKG, PROJECTED_CRS  # noqa: E402

BOUNDARY_PATH = ROOT / "data" / "boundary" / "manavgat.geojson"
METADATA_PATH = OSM_GPKG.parent / "layers.json"
# Download beyond the district edge, so the nearest school / hospital / coast just outside still counts.
DOWNLOAD_BUFFER_M = 10_000
# Used only if OSM has no place node named Manavgat (approximate town centre).
MANAVGAT_CENTRE_FALLBACK = (31.4433, 36.7867)  # lon, lat

LINE_TYPES = {"LineString", "MultiLineString"}


def download_area():
    district = gpd.read_file(BOUNDARY_PATH).to_crs(PROJECTED_CRS)
    area = district.buffer(DOWNLOAD_BUFFER_M).union_all()
    return gpd.GeoSeries([area], crs=PROJECTED_CRS).to_crs(4326).iloc[0]


def fetch(polygon, tags: dict) -> gpd.GeoDataFrame:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gdf = ox.features_from_polygon(polygon, tags)
    except ox._errors.InsufficientResponseError:
        return gpd.GeoDataFrame(geometry=[], crs=4326)
    keep = [c for c in ("name", *tags.keys()) if c in gdf.columns]
    return gdf.reset_index()[["id", *keep, "geometry"]].rename(columns={"id": "osm_id"})


def city_centre(polygon) -> gpd.GeoDataFrame:
    places = fetch(polygon, {"place": ["town", "city"]})
    has_names = len(places) and "name" in places.columns
    match = places[places["name"].astype(str).str.casefold() == "manavgat"] if has_names else places.iloc[0:0]
    if len(match):  # centroid in metres (a polygon's centroid in degrees is slightly off)
        geom = match.iloc[[0]].to_crs(PROJECTED_CRS).centroid.to_crs(4326).iloc[0]
        source = f"OSM place node {match.osm_id.iloc[0]}"
    else:
        geom, source = Point(*MANAVGAT_CENTRE_FALLBACK), "fallback coordinate (no OSM place node found)"
    print(f"  city centre: {geom.y:.5f}, {geom.x:.5f} ({source})")
    return gpd.GeoDataFrame({"name": ["Manavgat centre"], "source": [source]}, geometry=[geom], crs=4326)


def main() -> None:
    if not BOUNDARY_PATH.exists():
        sys.exit("Boundary missing: run `python scripts/fetch_boundary.py` first.")
    polygon = download_area()
    OSM_GPKG.parent.mkdir(parents=True, exist_ok=True)
    if OSM_GPKG.exists():
        OSM_GPKG.unlink()

    meta = {"downloaded_on": date.today().isoformat(), "download_buffer_m": DOWNLOAD_BUFFER_M,
            "crs": PROJECTED_CRS, "source": "OpenStreetMap contributors (ODbL), via Overpass API / osmnx",
            "layers": {}}
    for name, spec in DISTANCE_LAYERS.items():
        print(f"Downloading {name} ...")
        gdf = city_centre(polygon) if spec["tags"] is None else fetch(polygon, spec["tags"])
        if spec.get("lines_only") and len(gdf):
            gdf = gdf[gdf.geom_type.isin(LINE_TYPES)]
        if len(gdf) == 0:
            print(f"  WARNING: no features found for {name}")
            continue
        gdf = gdf.to_crs(PROJECTED_CRS)
        for col in gdf.columns.drop("geometry"):
            gdf[col] = gdf[col].astype(str)  # GeoPackage needs simple column types
        gdf.to_file(OSM_GPKG, layer=name, driver="GPKG")
        meta["layers"][name] = {"osm_tags": spec["tags"] or "place=town (Manavgat)", "features": len(gdf),
                                "column": spec["column"], "description": spec["description"]}
        print(f"  {len(gdf):>6} features")

    METADATA_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OSM_GPKG} and {METADATA_PATH}")


if __name__ == "__main__":
    main()
