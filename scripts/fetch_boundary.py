"""Download the Manavgat ilçe boundary from OpenStreetMap once and save it as GeoJSON.

Run once while building (not while the final app runs):
    .venv\\Scripts\\python scripts/fetch_boundary.py
Data © OpenStreetMap contributors (ODbL).
"""

from pathlib import Path

import osmnx as ox

OUT = Path(__file__).resolve().parent.parent / "data" / "boundary" / "manavgat.geojson"


def main() -> None:
    gdf = ox.geocode_to_gdf("Manavgat, Antalya, Türkiye")
    gdf = gdf[["geometry", "display_name"]].to_crs(4326)
    area_km2 = gdf.to_crs(32636).area.iloc[0] / 1e6
    print(f"{gdf.display_name.iloc[0]}: {area_km2:,.0f} km², type {gdf.geometry.iloc[0].geom_type}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(OUT, driver="GeoJSON")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
