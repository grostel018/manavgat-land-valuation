"""Google Earth Engine (GEE) step, run once while building the dataset (never while the app runs).

Commands
    python scripts/gee_export.py rgb      Sentinel-2 RGB image of the study area (single date), saved as a
                                          report figure with the image date and the district boundary drawn on.
    python scripts/gee_export.py export   Submit GeoTIFF exports of every feature layer to Google Drive
                                          (folder CME434_GEE). Download them into data/raw/gee/ afterwards.
    python scripts/gee_export.py status   Show the state of the export tasks.

Every command records layer metadata (dataset, dates, resolution) in data/gee/layers.json, which feeds
data_dictionary.md. Setup: `earthengine authenticate` once, and set `gee_project` in settings.toml.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BOUNDARY_PATH = ROOT / "data" / "boundary" / "manavgat.geojson"
METADATA_PATH = ROOT / "data" / "gee" / "layers.json"
FIGURES_DIR = ROOT / "docs" / "figures"
DRIVE_FOLDER = "CME434_GEE"
EXPORT_CRS = "EPSG:32636"  # WGS 84 / UTM zone 36N, the projected CRS used for the whole project
REGION_BUFFER_M = 2000  # export a margin around the district so point buffers near the edge have data
NODATA = -9999.0  # must match valuation/rasters.py
CLOUD_SCORE_THRESHOLD = 0.60  # Cloud Score+ cs_cdf: keep pixels at least this clear


# ----------------------------------------------------------------------------- pure helpers (tested)
def rank_scene_dates(scenes: list[dict], max_cloud: float = 10.0) -> list[str]:
    """Group Sentinel-2 scenes by acquisition day and rank the days for a single-date RGB image.

    ``scenes``: [{"date": "YYYY-MM-DD", "cloud": <CLOUDY_PIXEL_PERCENTAGE>}, ...] (one per tile).
    Days whose mean cloud cover is above ``max_cloud`` are dropped; the rest are ordered by most recent
    first, then by lower cloud cover. The caller still checks that the day covers the whole district.
    """
    by_day: dict[str, list[float]] = {}
    for s in scenes:
        by_day.setdefault(s["date"], []).append(float(s["cloud"]))
    days = [(d, sum(c) / len(c)) for d, c in by_day.items() if sum(c) / len(c) <= max_cloud]
    days.sort(key=lambda dc: (dc[0], -dc[1]), reverse=True)
    return [d for d, _ in days]


def composite_window(today: date, months: int = 6) -> tuple[str, str]:
    """Most recent `months`-long window ending at the first day of the current month."""
    end = today.replace(day=1)
    start_month = end.month - months
    start_year = end.year + (start_month - 1) // 12
    start = end.replace(year=start_year, month=(start_month - 1) % 12 + 1)
    return start.isoformat(), end.isoformat()


# ----------------------------------------------------------------------------- Earth Engine
def init_ee():
    import ee

    from valuation.storage import load_settings_optional

    project = load_settings_optional().get("gee_project")
    if not project:
        sys.exit("Set gee_project = \"<your Google Cloud project id>\" in settings.toml (see settings.example.toml).")
    try:
        ee.Initialize(project=project)
    except Exception as exc:  # noqa: BLE001 - show a helpful message for the most common setup problem
        sys.exit(f"Earth Engine could not start ({exc}).\nRun `earthengine authenticate` once, then try again.")
    return ee


def district_geometry(ee):
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union

    if not BOUNDARY_PATH.exists():
        sys.exit("Boundary missing: run `python scripts/fetch_boundary.py` first.")
    gj = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]  # a single Feature works too
    geom = unary_union([shape(f["geometry"]) for f in feats]).simplify(0.0005)
    district = ee.Geometry(mapping(geom))
    export_region = district.buffer(REGION_BUFFER_M).bounds()
    return district, export_region


def s2_collection(ee, region, start: str, end: str):
    return ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(start, end)


def s2_clear_median(ee, region, start: str, end: str):
    """Cloud-masked (Cloud Score+) median surface reflectance composite."""
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = s2_collection(ee, region, start, end).linkCollection(cs, ["cs_cdf"])
    col = col.map(lambda img: img.updateMask(img.select("cs_cdf").gte(CLOUD_SCORE_THRESHOLD)))
    return col.median().select(["B2", "B3", "B4", "B8", "B11"]).divide(10_000)  # reflectance 0..1


def feature_layers(ee, region, today: date) -> list[dict]:
    """Every raster layer exported for feature extraction, with the metadata the data dictionary needs."""
    start, end = composite_window(today)
    s2 = s2_clear_median(ee, region, start, end)
    s2_meta = {
        "source": "Copernicus Sentinel-2 SR Harmonized (COPERNICUS/S2_SR_HARMONIZED), Cloud Score+ masked median",
        "date": f"{start} to {end}",
    }

    viirs_col = ee.ImageCollection("NOAA/VIIRS/DNB/ANNUAL_V22").sort("system:time_start", False)
    viirs = ee.Image(viirs_col.first())
    viirs_year = ee.Date(viirs.get("system:time_start")).format("YYYY").getInfo()

    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region).filterDate(start, end)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
          .select(["VV", "VH"]).median())
    s1_meta = {"source": "Copernicus Sentinel-1 GRD, IW mode (COPERNICUS/S1_GRD), median", "date": f"{start} to {end}"}

    dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    aspect = ee.Terrain.aspect(dem).multiply(3.141592653589793 / 180)
    tpi = dem.subtract(dem.focalMean(radius=300, kernelType="circle", units="meters"))
    roughness = dem.reduceNeighborhood(reducer=ee.Reducer.stdDev(), kernel=ee.Kernel.square(3, "pixels"))
    dem_meta = {"source": "NASADEM (NASA/NASADEM_HGT/001)", "date": "2000"}
    built_2020 = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S/2020").select("built_surface")
    built_2000 = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S/2000").select("built_surface")

    return [
        {"name": "ndvi", "image": s2.normalizedDifference(["B8", "B4"]), "scale": 20, "unit": "index (-1..1)",
         "description": "Normalized Difference Vegetation Index (B8, B4)", **s2_meta},
        {"name": "ndbi", "image": s2.normalizedDifference(["B11", "B8"]), "scale": 20, "unit": "index (-1..1)",
         "description": "Normalized Difference Built-up Index (B11, B8)", **s2_meta},
        {"name": "mndwi", "image": s2.normalizedDifference(["B3", "B11"]), "scale": 20, "unit": "index (-1..1)",
         "description": "Modified Normalized Difference Water Index (B3, B11)", **s2_meta},
        {"name": "ndmi", "image": s2.normalizedDifference(["B8", "B11"]), "scale": 20, "unit": "index (-1..1)",
         "description": "Normalized Difference Moisture Index (B8, B11)", **s2_meta},
        {"name": "savi", "image": s2.expression("1.5 * (N - R) / (N + R + 0.5)", {"N": s2.select("B8"), "R": s2.select("B4")}),
         "scale": 20, "unit": "index", "description": "Soil-Adjusted Vegetation Index (L = 0.5)", **s2_meta},
        {"name": "evi", "image": s2.expression("2.5 * (N - R) / (N + 6 * R - 7.5 * B + 1)",
                                               {"N": s2.select("B8"), "R": s2.select("B4"), "B": s2.select("B2")}),
         "scale": 20, "unit": "index", "description": "Enhanced Vegetation Index", **s2_meta},
        {"name": "bsi", "image": s2.expression("((S + R) - (N + B)) / ((S + R) + (N + B))",
                                               {"S": s2.select("B11"), "R": s2.select("B4"), "N": s2.select("B8"),
                                                "B": s2.select("B2")}),
         "scale": 20, "unit": "index (-1..1)", "description": "Bare Soil Index (B11, B4, B8, B2)", **s2_meta},
        {"name": "vv", "image": s1.select("VV"), "scale": 20, "unit": "dB",
         "description": "Sentinel-1 VV backscatter (buildings and rough surfaces are bright)", **s1_meta},
        {"name": "vh", "image": s1.select("VH"), "scale": 20, "unit": "dB",
         "description": "Sentinel-1 VH backscatter (vegetation volume)", **s1_meta},
        {"name": "vv_vh_ratio", "image": s1.select("VV").subtract(s1.select("VH")), "scale": 20, "unit": "dB",
         "description": "VV minus VH in dB (= VV/VH ratio on a log scale)", **s1_meta},
        {"name": "night_lights", "image": viirs.select("average"), "scale": 463.83, "unit": "nW/cm²/sr",
         "description": "VIIRS annual average night-time radiance",
         "source": "NOAA VIIRS DNB Annual V2.2 (NOAA/VIIRS/DNB/ANNUAL_V22)", "date": viirs_year},
        {"name": "elevation", "image": dem, "scale": 30, "unit": "m",
         "description": "Elevation above sea level", "source": "NASADEM (NASA/NASADEM_HGT/001)", "date": "2000"},
        {"name": "slope", "image": ee.Terrain.slope(dem), "scale": 30, "unit": "degrees",
         "description": "Terrain slope derived from NASADEM", "source": "NASADEM (NASA/NASADEM_HGT/001)",
         "date": "2000"},
        {"name": "northness", "image": aspect.cos(), "scale": 30, "unit": "-1..1",
         "description": "cos(aspect): 1 = north-facing, -1 = south-facing (aspect is circular, so not averaged directly)",
         **dem_meta},
        {"name": "eastness", "image": aspect.sin(), "scale": 30, "unit": "-1..1",
         "description": "sin(aspect): 1 = east-facing, -1 = west-facing", **dem_meta},
        {"name": "tpi", "image": tpi, "scale": 30, "unit": "m",
         "description": "Topographic Position Index: elevation minus mean elevation within 300 m (+ ridge, - valley)",
         **dem_meta},
        {"name": "roughness", "image": roughness, "scale": 30, "unit": "m",
         "description": "Terrain roughness: std. dev. of elevation in a 7 x 7 pixel window", **dem_meta},
        {"name": "land_cover", "image": ee.ImageCollection("ESA/WorldCover/v200").first().select("Map"),
         "scale": 10, "unit": "class code",
         "description": "Land cover class (10 tree, 20 shrub, 30 grass, 40 crop, 50 built-up, 60 bare, 80 water...)",
         "source": "ESA WorldCover v200 (ESA/WorldCover/v200)", "date": "2021"},
        {"name": "built_share", "image": built_2020.divide(10_000), "scale": 100, "unit": "fraction (0..1)",
         "description": "Share of each 100 m cell covered by buildings",
         "source": "JRC GHSL GHS-BUILT-S R2023A (JRC/GHSL/P2023A/GHS_BUILT_S)", "date": "2020"},
        {"name": "built_change", "image": built_2020.subtract(built_2000).divide(10_000), "scale": 100,
         "unit": "fraction change", "description": "Change in built-up share 2000 to 2020",
         "source": "JRC GHSL GHS-BUILT-S R2023A (JRC/GHSL/P2023A/GHS_BUILT_S)", "date": "2000 to 2020"},
    ]


def write_metadata(update: dict) -> None:
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
    meta.update(update)
    METADATA_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------- commands
def cmd_rgb(args) -> None:
    import requests
    from PIL import Image, ImageDraw, ImageFont

    ee = init_ee()
    district, region = district_geometry(ee)
    end = date.today()
    start = end - timedelta(days=args.days)
    col = s2_collection(ee, district, start.isoformat(), (end + timedelta(days=1)).isoformat())
    info = col.select([]).getInfo()["features"]
    scenes = [
        {"date": datetime.fromtimestamp(f["properties"]["system:time_start"] / 1000, timezone.utc).date().isoformat(),
         "cloud": f["properties"]["CLOUDY_PIXEL_PERCENTAGE"]}
        for f in info
    ]
    for day in rank_scene_dates(scenes, max_cloud=args.max_cloud):
        d0 = ee.Date(day)
        mosaic = col.filterDate(d0, d0.advance(1, "day")).mosaic()
        covered = (mosaic.select("B4").mask().unmask(0)
                   .reduceRegion(ee.Reducer.mean(), district, 200).get("B4").getInfo()) or 0.0
        print(f"{day}: covers {covered:.1%} of the district")
        if covered and covered >= 0.98:
            break
    else:
        sys.exit("No clear single-date scene covers the whole district. Try --days 180 or --max-cloud 20.")

    rgb = mosaic.visualize(bands=["B4", "B3", "B2"], min=0, max=3000, gamma=1.3)
    outline = ee.Image().byte().paint(ee.FeatureCollection([ee.Feature(district)]), 1, 3)
    image = rgb.blend(outline.visualize(palette=["ffd400"]))
    url = image.getThumbURL({"region": region, "dimensions": 2048, "format": "png"})
    png = Image.open(io.BytesIO(requests.get(url, timeout=300).content)).convert("RGB")

    draw = ImageDraw.Draw(png)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    label = f"Sentinel-2 L2A true colour (B4, B3, B2) | Image date: {day} | Manavgat, Antalya"
    draw.rectangle([0, png.height - 60, png.width, png.height], fill=(0, 0, 0))
    draw.text((20, png.height - 50), label, fill=(255, 255, 255), font=font)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"sentinel2_rgb_{day}.png"
    png.save(out)
    write_metadata({"sentinel2_rgb": {"image_date": day, "figure": out.relative_to(ROOT).as_posix(),
                                      "source": "COPERNICUS/S2_SR_HARMONIZED", "resolution_m": 10}})
    print(f"Saved {out}")

    if args.geotiff:
        task = ee.batch.Export.image.toDrive(
            image=rgb, description=f"s2_rgb_{day}", folder=DRIVE_FOLDER, fileNamePrefix=f"s2_rgb_{day}",
            region=region, scale=10, crs=EXPORT_CRS, maxPixels=1e10)
        task.start()
        print(f"Also exporting the 10 m RGB GeoTIFF (offline background layer) to Drive/{DRIVE_FOLDER}")


def cmd_export(args) -> None:
    ee = init_ee()
    _, region = district_geometry(ee)
    layers = feature_layers(ee, region, date.today())
    if args.only:
        unknown = sorted(set(args.only) - {lyr["name"] for lyr in layers})
        if unknown:
            sys.exit(f"Unknown layer name(s): {', '.join(unknown)}. Choose from: "
                     + ", ".join(lyr["name"] for lyr in layers))
        layers = [lyr for lyr in layers if lyr["name"] in args.only]
    # --only re-exports some layers: keep the metadata of the others
    old = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
    meta = dict(old.get("layers", {}))
    for lyr in layers:
        # Masked pixels get an explicit nodata value (-9999 float, 0 for land cover, which has no class 0),
        # so valuation/rasters.py never mistakes them for real zeros.
        is_lc = lyr["name"] == "land_cover"
        image = lyr["image"].unmask(0).toUint8() if is_lc else lyr["image"].unmask(NODATA).toFloat()
        task = ee.batch.Export.image.toDrive(
            image=image, description=f"cme434_{lyr['name']}", folder=DRIVE_FOLDER, fileNamePrefix=lyr["name"],
            region=region, scale=lyr["scale"], crs=EXPORT_CRS, maxPixels=1e10,
            formatOptions={"noData": 0 if is_lc else NODATA})
        task.start()
        meta[lyr["name"]] = {k: v for k, v in lyr.items() if k != "image"} | {
            "resolution_m": lyr["scale"], "crs": EXPORT_CRS, "file": f"data/raw/gee/{lyr['name']}.tif",
            "exported_on": date.today().isoformat()}
        print(f"Submitted {lyr['name']:<13} {lyr['scale']:>7} m  {lyr['date']}")
    write_metadata({"layers": meta})
    print(f"\nRun `python scripts/gee_export.py status` to follow progress. When done, download the files from "
          f"Google Drive/{DRIVE_FOLDER} into data/raw/gee/.")


def cmd_status(_args) -> None:
    ee = init_ee()
    tasks = [t for t in ee.batch.Task.list() if t.config.get("description", "").startswith(("cme434_", "s2_rgb_"))]
    if not tasks:
        print("No export tasks found.")
    for t in tasks[:20]:
        s = t.status()
        print(f"{s['description']:<22} {s['state']:<10} {s.get('error_message', '')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("rgb", help="Sentinel-2 RGB figure with the image date")
    p.add_argument("--days", type=int, default=90, help="look back this many days (default 90)")
    p.add_argument("--max-cloud", type=float, default=10.0, help="max mean scene cloud %% (default 10)")
    p.add_argument("--geotiff", action="store_true", help="also export a 10 m RGB GeoTIFF to Drive")
    p.set_defaults(func=cmd_rgb)
    p = sub.add_parser("export", help="export all feature layers to Google Drive")
    p.add_argument("--only", nargs="+", help="export only these layer names")
    p.set_defaults(func=cmd_export)
    sub.add_parser("status", help="show export task status").set_defaults(func=cmd_status)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
