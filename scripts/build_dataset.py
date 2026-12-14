"""Build the modelling dataset from the collected listings (run after collection is frozen, and any time before).

    .venv\\Scripts\\python scripts/build_dataset.py

Reads every listings_<collector>.csv in the private data folder (settings.toml), adds the location features
(OSM distances + GEE buffer features) and writes:

    data/processed/value_points.gpkg        layer value_points, EPSG:32636, all attributes (with LISA clusters)
    data/processed/value_points.shp         same, as ESRI Shapefile (short field names, see data_dictionary.md)
    data/processed/value_points.geojson     same points, EPSG:4326
    data/processed/value_points.csv         same, as a table with longitude/latitude
    data/processed/regression_dataset.csv   point_id, lat/lon, x/y, target, features (brief layout, public: no İlan No)
    data/processed/regression_dataset_private.csv   the same with ilan_no first (PRIVATE: report appendix only)
    data/processed/spatial_autocorrelation.json   Moran's I and LISA cluster counts
    data/processed/build_report.json        row counts, dropped rows, missing layers
    docs/figures/lisa_clusters.png          LISA cluster map for the report
    docs/data_dictionary.md                 every column with source, date and resolution
    <data_dir>/private_point_index.csv      point_id -> listing number + URL (PRIVATE, report appendix only)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from valuation import storage  # noqa: E402
from valuation.cleaning import apply_corrections, load_corrections  # noqa: E402
from valuation.dataset import (  # noqa: E402
    AD_CATEGORICAL,
    AD_NUMERIC,
    FEATURES,
    LOG_TARGET,
    TARGET,
    POINT_COLUMNS,
    build,
    shapefile_frame,
    shapefile_names,
    spatial_autocorrelation,
)
from valuation.features import DISTANCE_LAYERS, OSM_GPKG, DistanceLayers  # noqa: E402
from valuation.rasters import BUFFER_M, LAND_COVER_SHARES, RASTER_DIR, RASTER_LAYERS, RasterLayers  # noqa: E402

BOUNDARY_PATH = ROOT / "data" / "boundary" / "manavgat.geojson"
MIN_POINTS_FOR_MORAN = 10
SHAPEFILE_PARTS = {".shp", ".shx", ".dbf", ".prj", ".cpg"}
LISA_COLUMNS = ["lisa_I", "lisa_p", "lisa_cluster"]

AD_DICTIONARY = {
    "point_id": ("id", "Listing point id (P0001 ...), the public key of every output"),
    "ilan_no": ("id", "Listing number (İlan No). PRIVATE: only in regression_dataset_private.csv and the private index, "
                      "never in the public files"),
    "latitude": ("degrees", "Parcel location, WGS 84 (EPSG:4326)"),
    "longitude": ("degrees", "Parcel location, WGS 84 (EPSG:4326)"),
    "source": ("text", "Listing website"),
    "listing_date": ("date", "Listing date (İlan Tarihi)"),
    "collected_on": ("date", "Day the listing was recorded by hand"),
    "price_tl": ("TL", "Asking price (Fiyat)"),
    "neighbourhood": ("text", "Neighbourhood (mahalle) or village, suffixes such as Mh. / mevkii removed"),
    TARGET:("TL/m²", "Asking price per m² = price_tl / area_m2 (model target)"),
    LOG_TARGET: ("log TL/m²", "Natural log of unit_tl_m2 (used for Moran's I and as an alternative target)"),
    "area_m2": ("m²", "Parcel area from the listing"),
    "log_area_m2": ("log m²", "Natural log of area_m2"),
    "far": ("ratio", "Floor area ratio (emsal / KAKS) from the listing, blank if not given"),
    "max_height_m": ("m", "Maximum building height (gabari) from the listing, blank if not given"),
    "listing_age_days": ("days", "Days between the listing date and the last collection day"),
    "zoning": ("category", "Zoning status (imar durumu), grouped from the listing's exact wording (valuation/terms.py)"),
    "title_deed": ("category", "Title deed type (tapu durumu), grouped from the listing's exact wording"),
    "listed_by": ("category", "Who listed it (agency, owner, construction company, bank), grouped from the wording"),
    "shared_title": ("true/false", "Shared title deed (hisseli tapu). Flag; the model step decides on it"),
    "location_precision": ("category", "exact = on the parcel (TKGM); approximate = the listing's map pin. "
                                       "Listings with only a village centre are left out of the dataset"),
    "price_outlier": ("true/false", "Log unit price outside the Tukey fence (1.5 x IQR). Flag only"),
    "x": ("m", "Easting, EPSG:32636 (UTM 36N)"),
    "y": ("m", "Northing, EPSG:32636 (UTM 36N)"),
    "lisa_I": ("-", "Local Moran's I of log unit price (value_points only)"),
    "lisa_p": ("p-value", "Pseudo p-value of the local Moran's I (999 permutations)"),
    "lisa_cluster": ("category", "High-High, Low-Low, High-Low, Low-High (p < 0.05) or Not significant"),
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _tags_text(tags) -> str:
    if isinstance(tags, str):
        return tags
    return "; ".join(f"{k}={'/'.join(v) if isinstance(v, list) else v}" for k, v in tags.items())


def data_dictionary(report: dict, collection_period: str) -> str:
    osm = _load_json(OSM_GPKG.parent / "layers.json")
    gee = _load_json(ROOT / "data" / "gee" / "layers.json").get("layers", {})
    lines = [
        "# Data dictionary",
        "",
        f"Generated by `scripts/build_dataset.py` on {date.today().isoformat()} from {report['rows']} listings "
        f"(collected {collection_period}). All coordinates are EPSG:32636 (WGS 84 / UTM 36N) unless stated.",
        "",
        "## Target and listing details (collected by hand from public listings)",
        "",
        "| Column | Unit | Description |",
        "|---|---|---|",
    ]
    lines += [f"| `{c}` | {u} | {d} |" for c, (u, d) in AD_DICTIONARY.items()]
    lines += [
        "",
        "## Accessibility features (OpenStreetMap, exact nearest distance)",
        "",
        f"Source: {osm.get('source', 'OpenStreetMap contributors (ODbL)')}. Downloaded "
        f"{osm.get('downloaded_on', '?')} with a {osm.get('download_buffer_m', '?')} m margin. "
        "Resolution: vector data, exact distance in metres.",
        "",
        "| Column | Unit | OSM tags | Features | Description |",
        "|---|---|---|---|---|",
    ]
    for name, spec in DISTANCE_LAYERS.items():
        meta = osm.get("layers", {}).get(name, {})
        tags = _tags_text(meta.get("osm_tags", spec["tags"] or "place=town (Manavgat)"))
        lines.append(f"| `{spec['column']}` | m | {tags} | {meta.get('features', 'missing')} | "
                     f"{spec['description']} |")
    lines += [
        "",
        f"## Remote-sensing features (Google Earth Engine exports, sampled locally, buffer radius {BUFFER_M:.0f} m)",
        "",
        "| Column | Unit | Source | Date | Resolution | Description |",
        "|---|---|---|---|---|---|",
    ]
    for name, spec in RASTER_LAYERS.items():
        meta = gee.get(name, {})
        status = " **(layer not downloaded yet)**" if name in report["missing_raster_layers"] else ""
        res = f"{meta['resolution_m']} m" if "resolution_m" in meta else "?"
        lines.append(f"| `{spec['column']}` | {meta.get('unit', '?')} | {meta.get('source', '?')} | "
                     f"{meta.get('date', '?')} | {res} | {spec['description']}{status} |")
    lc = gee.get("land_cover", {})
    lc_res = f"{lc['resolution_m']} m" if "resolution_m" in lc else "?"
    for col, (classes, desc) in LAND_COVER_SHARES.items():
        lines.append(f"| `{col}` | fraction | {lc.get('source', '?')} | {lc.get('date', '?')} | {lc_res} | "
                     f"{desc} (classes {', '.join(map(str, classes))}) |")
    n_ad = len(AD_NUMERIC) + len(AD_CATEGORICAL)
    n_rs = len(FEATURES) - n_ad - len(DISTANCE_LAYERS)
    lines += ["", f"**Candidate model features: {len(FEATURES)}** ({n_ad} listing, {len(DISTANCE_LAYERS)} OSM, "
              f"{n_rs} remote sensing), plus x/y for spatial cross-validation.", ""]
    renamed = {c: n for c, n in shapefile_names([*POINT_COLUMNS, *LISA_COLUMNS]).items() if c != n}
    lines += ["## Shapefile field names (value_points.shp)", "",
              "Shapefile field names have at most 10 characters. These columns are shortened in the .shp; all "
              "other names are the same as above.", "", "| Column | .shp field |", "|---|---|"]
    lines += [f"| `{c}` | `{n}` |" for c, n in renamed.items()]
    lines.append("")
    return "\n".join(lines)


def lisa_figure(points, path: Path) -> None:
    import geopandas as gpd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "High-Low": "#fdae61", "Low-High": "#abd9e9",
              "Not significant": "#bdbdbd"}
    fig, ax = plt.subplots(figsize=(9, 9))
    if BOUNDARY_PATH.exists():
        gpd.read_file(BOUNDARY_PATH).to_crs(points.crs).boundary.plot(ax=ax, color="#333", linewidth=1)
    for label, color in colors.items():
        sub = points[points.lisa_cluster == label]
        if len(sub):
            sub.plot(ax=ax, color=color, markersize=18, label=f"{label} ({len(sub)})",
                     edgecolor="white", linewidth=0.3)
    ax.set_title("LISA clusters of log unit price (TL/m²), Manavgat")
    ax.legend(loc="lower left", frameon=True)
    ax.set_axis_off()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, help="folder with listings_*.csv (default: data_dir in settings.toml)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--docs-dir", type=Path, default=ROOT / "docs")
    ap.add_argument("--rasters", type=Path, default=RASTER_DIR, help="folder with the GEE GeoTIFFs")
    args = ap.parse_args()

    data_dir = args.data_dir or storage.load_settings()["data_dir"]
    rows = storage.read_all(data_dir)
    if not rows:
        sys.exit(f"No listings found in {data_dir}.")
    # Reviewed fixes from data/cleaning/corrections.csv (scripts/check_listings.py); the CSVs stay as entered
    rows, corrections = apply_corrections(rows, load_corrections())
    distances, rasters = DistanceLayers.load(), RasterLayers.load(args.rasters)
    points, regression, private, report = build(rows, distances, rasters)
    report["corrections"] = corrections

    if len(points) >= MIN_POINTS_FOR_MORAN:
        moran, lisa = spatial_autocorrelation(regression.x, regression.y, regression[LOG_TARGET])
        points = points.join(lisa)
        lisa_figure(points, args.docs_dir / "figures" / "lisa_clusters.png")
    else:
        moran = {"skipped": f"needs at least {MIN_POINTS_FOR_MORAN} points"}

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    gpkg = out / "value_points.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    points.to_file(gpkg, layer="value_points", driver="GPKG")
    shp = out / "value_points.shp"
    for old in out.glob("value_points.*"):  # a Shapefile is several files; remove the old set first
        if old.suffix.lower() in SHAPEFILE_PARTS:
            old.unlink()
    shapefile_frame(points).to_file(shp, driver="ESRI Shapefile", encoding="utf-8")
    points.to_crs(4326).to_file(out / "value_points.geojson", driver="GeoJSON")
    points.drop(columns="geometry").to_csv(out / "value_points.csv", index=False, encoding="utf-8")
    # Brief: regression_dataset.csv = ilan_no, latitude, longitude, x, y, unit_tl_m2, features. İlan No must not be
    # published (also the brief), so regression_dataset.csv keeps the brief's name and layout with point_id as the
    # key, and regression_dataset_private.csv (ilan_no first) stays out of every public copy, for the report.
    ilan = private.set_index("point_id")["ilan_no"]
    regression.insert(0, "ilan_no", regression["point_id"].map(ilan))
    regression.to_csv(out / "regression_dataset_private.csv", index=False, encoding="utf-8")
    regression.drop(columns="ilan_no").to_csv(out / "regression_dataset.csv", index=False, encoding="utf-8")
    (out / "regression_dataset_public.csv").unlink(missing_ok=True)  # the public file's name before 14 Dec
    private.to_csv(Path(data_dir) / "private_point_index.csv", index=False, encoding=storage.ENCODING)

    dates = points["collected_on"].dropna()
    period = f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}" if len(dates) else "?"
    report.update(collection_period=period, built_on=date.today().isoformat(), features=len(FEATURES))
    (out / "spatial_autocorrelation.json").write_text(json.dumps(moran, indent=2), encoding="utf-8")
    # The corrections part names listings by İlan No: the full report goes next to the private index, the
    # data/processed/ copy (which may be published) keeps only the counts.
    (Path(data_dir) / "private_build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    public_report = {**report, "corrections": {k: (len(v) if isinstance(v, list) else v)
                                               for k, v in (report.get("corrections") or {}).items()}}
    (out / "build_report.json").write_text(json.dumps(public_report, indent=2), encoding="utf-8")
    args.docs_dir.mkdir(parents=True, exist_ok=True)
    (args.docs_dir / "data_dictionary.md").write_text(data_dictionary(report, period), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if "morans_I" in moran:
        print(f"Moran's I = {moran['morans_I']:.3f} (p = {moran['p_sim']:.3f}), clusters: {moran['clusters']}")
    if report.get("unmapped_wording"):
        print("NOTE: wording not grouped yet (shown as 'Unmapped'); add it to CATEGORIES in valuation/terms.py "
              f"and rebuild: {report['unmapped_wording']}")
    if report["corrections"]["stale"]:
        print("NOTE: corrections not applied because the listing changed since (check data/cleaning/corrections.csv): "
              + "; ".join(report["corrections"]["stale"]))
    if report.get("dropped_needs_location"):
        print(f"NOTE: {report['dropped_needs_location']} listings have no location yet and were left out. "
              "Locate them in the form (Needs location tab), sync, and rebuild.")
    if report["missing_raster_layers"]:
        print(f"NOTE: GEE layers not found in {args.rasters}: {', '.join(report['missing_raster_layers'])}. "
              "Their columns stay empty until you run gee_export.py and download the GeoTIFFs.")
    print(f"Saved outputs to {out}; private index to {Path(data_dir) / 'private_point_index.csv'}")


if __name__ == "__main__":
    main()
