"""Mahalle / village areas of Manavgat for the price index map (run once, like osm_download.py).

    .venv\\Scripts\\python scripts/fetch_mahalle.py [--min-coverage 0.9] [--offline]

The brief's price index may be per grid cell or per mahalle. Mahalle areas come from OpenStreetMap's
administrative boundaries (admin_level 8: mahalle and köy in Türkiye) if they cover the district; otherwise they
are drawn as Thiessen (Voronoi) areas around the 137 mahalle / village points in data/boundary/places.csv,
clipped to the district, and marked as approximate. The app never calls OSM: it reads the file written here.

Output: data/boundary/mahalle.geojson (name, source, geometry; WGS84).
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from valuation.features import PROJECTED_CRS  # noqa: E402

BOUNDARY_PATH = ROOT / "data" / "boundary" / "manavgat.geojson"
PLACES_PATH = ROOT / "data" / "boundary" / "places.csv"
OUT_PATH = ROOT / "data" / "boundary" / "mahalle.geojson"


def osm_mahalle(district) -> gpd.GeoDataFrame:
    """OSM admin_level 8 boundaries inside the district (WGS84 polygon), clipped to it, in PROJECTED_CRS."""
    import osmnx as ox

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gdf = ox.features_from_polygon(district, {"boundary": "administrative", "admin_level": "8"})
    except ox._errors.InsufficientResponseError:
        return gpd.GeoDataFrame({"name": []}, geometry=[], crs=PROJECTED_CRS)
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index()
    # osmnx joins tags with OR: keep only real admin_level 8 boundaries (not the province, district or region)
    if "admin_level" in gdf:
        gdf = gdf[gdf["admin_level"].astype(str) == "8"]
    if gdf.empty or "name" not in gdf:
        return gpd.GeoDataFrame({"name": []}, geometry=[], crs=PROJECTED_CRS)
    gdf = gdf[["name", "geometry"]].to_crs(PROJECTED_CRS)
    district_m = gpd.GeoSeries([district], crs=4326).to_crs(PROJECTED_CRS).iloc[0]
    gdf["geometry"] = gdf.geometry.intersection(district_m)
    gdf = gdf[~gdf.geometry.is_empty & (gdf.geometry.area > 10_000)]  # drop slivers from neighbouring districts
    return gdf.assign(source="OpenStreetMap administrative boundary")


def thiessen(district) -> gpd.GeoDataFrame:
    """Voronoi areas around the mahalle / village points, clipped to the district (PROJECTED_CRS)."""
    import shapely

    places = pd.read_csv(PLACES_PATH)
    pts = gpd.GeoDataFrame(places, geometry=gpd.points_from_xy(places.longitude, places.latitude), crs=4326)
    pts = pts.to_crs(PROJECTED_CRS)
    district_m = gpd.GeoSeries([district], crs=4326).to_crs(PROJECTED_CRS).iloc[0]
    cells = shapely.voronoi_polygons(shapely.MultiPoint(pts.geometry.to_list()), extend_to=district_m)
    polys = gpd.GeoDataFrame(geometry=list(cells.geoms), crs=PROJECTED_CRS)
    joined = gpd.sjoin(polys, pts[["name", "geometry"]], predicate="contains", how="inner")
    joined["geometry"] = joined.geometry.intersection(district_m)
    return joined[["name", "geometry"]].assign(source="Approximate: Thiessen area around the mahalle point")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-coverage", type=float, default=0.9,
                    help="share of the district OSM boundaries must cover to be used (default 0.9)")
    ap.add_argument("--offline", action="store_true", help="skip OSM, draw Thiessen areas only")
    args = ap.parse_args()

    district = gpd.read_file(BOUNDARY_PATH).to_crs(4326).union_all()
    district_area = gpd.GeoSeries([district], crs=4326).to_crs(PROJECTED_CRS).area.iloc[0]
    osm = gpd.GeoDataFrame({"name": []}, geometry=[], crs=PROJECTED_CRS) if args.offline else osm_mahalle(district)
    coverage = float(osm.union_all().area / district_area) if len(osm) else 0.0
    print(f"OSM mahalle / köy boundaries: {len(osm)} areas covering {coverage:.0%} of the district")
    if coverage >= args.min_coverage:
        areas = osm
    else:
        areas = thiessen(district)
        print(f"Coverage below {args.min_coverage:.0%}: using {len(areas)} Thiessen areas around the mahalle points "
              "(approximate)")
    areas = areas.dropna(subset=["name"]).reset_index(drop=True)
    OUT_PATH.unlink(missing_ok=True)
    areas.to_crs(4326).to_file(OUT_PATH, driver="GeoJSON")
    print(f"Saved {len(areas)} areas to {OUT_PATH.relative_to(ROOT)} ({areas['source'].iloc[0]})")


if __name__ == "__main__":
    main()
