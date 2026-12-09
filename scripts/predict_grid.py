"""Predict unit land price over the whole district on a regular grid (run after train_models.py).

    .venv\\Scripts\\python scripts/predict_grid.py [--cell 100]

Every grid cell inside the Manavgat boundary gets the location features of its centre plus the
"reference parcel" listing details stored with the model (median area / floor area ratio, most common
zoning, separate title). The map therefore shows how location alone changes the value of a typical parcel.

Cells further from the coast, town centre, roads etc. than any training listing (+10 %), e.g. far inland,
are flagged as extrapolated and drawn grey on the map.

Outputs
  data/processed/prediction_grid.tif     4 bands: predicted, low (10 %), high (90 %) TL/m², extrapolated flag
  data/processed/prediction_grid.gpkg    the same values as grid-cell polygons (for QGIS / the app)
  data/processed/prediction_grid_zoning.tif  predicted TL/m2 of the same parcel under each zoning (one band each)
  data/processed/grid_features.parquet + grid_meta.json  every cell's location features (the app re-predicts from them)
  docs/figures/prediction_map.png        map for the report
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from valuation.dataset import location_features  # noqa: E402
from valuation.features import PROJECTED_CRS, DistanceLayers  # noqa: E402
from valuation.grid import save_grid  # noqa: E402
from valuation.modelling import predict_unit_price  # noqa: E402
from valuation.rasters import RASTER_DIR, RasterLayers  # noqa: E402

BOUNDARY_PATH = ROOT / "data" / "boundary" / "manavgat.geojson"
MODEL_PATH = ROOT / "models" / "valuation_model.joblib"


def grid_cells(boundary, cell: float):
    """Centres (x, y) of cell x cell squares whose centre lies inside the boundary, plus raster geometry."""
    import shapely

    x0, y0, x1, y1 = boundary.bounds
    x0, y0 = np.floor(x0 / cell) * cell, np.floor(y0 / cell) * cell
    cols, rows = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    cx = x0 + (np.arange(cols) + 0.5) * cell
    cy = y0 + rows * cell - (np.arange(rows) + 0.5) * cell  # top row first (north-up raster)
    gx, gy = np.meshgrid(cx, cy)
    inside = shapely.contains_xy(boundary, gx, gy)
    return gx[inside], gy[inside], inside, (x0, y0 + rows * cell, rows, cols)


def main() -> None:
    import geopandas as gpd
    import joblib
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from shapely.geometry import box

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", type=float, default=100.0, help="grid cell size in metres (default 100, the final map)")
    ap.add_argument("--model-path", type=Path, default=MODEL_PATH)
    ap.add_argument("--rasters", type=Path, default=RASTER_DIR)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--docs-dir", type=Path, default=ROOT / "docs")
    args = ap.parse_args()

    if args.cell <= 0:
        sys.exit("--cell must be a positive number of metres.")
    if not args.model_path.exists():
        sys.exit(f"{args.model_path} not found. Run scripts/train_models.py first.")
    bundle = joblib.load(args.model_path)
    boundary = gpd.read_file(BOUNDARY_PATH).to_crs(PROJECTED_CRS).union_all()
    x, y, inside, (left, top, rows, cols) = grid_cells(boundary, args.cell)
    print(f"{len(x):,} grid cells of {args.cell:g} m")
    if not len(x):
        sys.exit("No grid cells inside the boundary: use a --cell smaller than the district.")

    t = time.time()
    lon, lat = Transformer.from_crs(PROJECTED_CRS, "EPSG:4326", always_xy=True).transform(x, y)
    feats = location_features(lon, lat, DistanceLayers.load(), RasterLayers.load(args.rasters))
    # Store the cells' location features once: the app re-predicts the district with any model from them
    grid_rows, grid_cols = np.nonzero(inside)  # same (row-major) order as the cell centres
    save_grid(feats.assign(longitude=lon, latitude=lat), grid_rows, grid_cols,
              {"cell": args.cell, "left": left, "top": top, "rows": rows, "cols": cols})
    for col, value in bundle["reference_parcel"].items():
        feats[col] = value
    pred = predict_unit_price(bundle, feats)
    print(f"Features and predictions in {time.time() - t:.0f}s")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bands = np.full((4, rows, cols), np.nan, dtype="float32")
    for i, col in enumerate(["pred_tl_m2", "low_tl_m2", "high_tl_m2", "extrapolated"]):
        bands[i][inside] = pred[col].to_numpy(dtype="float32")
    with rasterio.open(args.out_dir / "prediction_grid.tif", "w", driver="GTiff", height=rows, width=cols, count=4,
                       dtype="float32", crs=PROJECTED_CRS, transform=from_origin(left, top, args.cell, args.cell),
                       nodata=np.nan, compress="deflate") as dst:
        dst.write(bands)
        dst.descriptions = ("predicted TL/m2", "low (10%) TL/m2", "high (90%) TL/m2",
                            "1 = outside training feature range (extrapolated)")

    # The same reference parcel under every zoning the model knows (brief: "visualise ... predictions by imar
    # durumu"). Location features are computed once; only the zoning column changes, so this is cheap.
    zonings = list(bundle.get("categories", {}).get("zoning", []))
    if zonings:
        by_zoning = np.full((len(zonings), rows, cols), np.nan, dtype="float32")
        for i, zoning in enumerate(zonings):
            by_zoning[i][inside] = predict_unit_price(bundle, feats.assign(zoning=zoning))["pred_tl_m2"].to_numpy(
                dtype="float32")
        with rasterio.open(args.out_dir / "prediction_grid_zoning.tif", "w", driver="GTiff", height=rows,
                           width=cols, count=len(zonings), dtype="float32", crs=PROJECTED_CRS,
                           transform=from_origin(left, top, args.cell, args.cell), nodata=np.nan,
                           compress="deflate") as dst:
            dst.write(by_zoning)
            dst.descriptions = tuple(zonings)
        print(f"Saved prediction_grid_zoning.tif: the reference parcel under {len(zonings)} zonings.")

    half = args.cell / 2
    cells = gpd.GeoDataFrame(pred.round({"pred_tl_m2": 0, "low_tl_m2": 0, "high_tl_m2": 0}), geometry=[box(a - half, b - half, a + half, b + half) for a, b in zip(x, y)],
                             crs=PROJECTED_CRS)
    gpkg = args.out_dir / "prediction_grid.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    cells.to_file(gpkg, layer="prediction_grid", driver="GPKG")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, ax = plt.subplots(figsize=(9, 9))
    extent = (left, left + cols * args.cell, top - rows * args.cell, top)
    reliable = np.where(bands[3] == 0, bands[0], np.nan)
    v = reliable if np.isfinite(reliable).any() else bands[0]
    im = ax.imshow(v, extent=extent, cmap="magma_r",
                   norm=LogNorm(vmin=np.nanpercentile(v, 2), vmax=np.nanpercentile(v, 98)))
    ax.imshow(np.where(bands[3] == 1, 1.0, np.nan), extent=extent, cmap="Greys", vmin=0, vmax=3, alpha=0.6)
    share = float(np.nanmean(bands[3][inside]))
    ax.text(0.02, 0.02, f"Grey: outside the range of the training data ({share:.0%} of cells), not reliable",
            transform=ax.transAxes, fontsize=9)
    gpd.GeoSeries([boundary], crs=PROJECTED_CRS).boundary.plot(ax=ax, color="#222", linewidth=1)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Predicted unit price (TL/m², log scale)")
    ref = bundle["reference_parcel"]
    ax.set_title(f"Predicted land value, {bundle['model_name']} ({args.cell:g} m grid)\n"
                 f"reference parcel: {ref.get('area_m2', 0):,.0f} m², {ref.get('zoning', '?')}, {ref.get('title_deed', '?')}",
                 fontsize=10)
    ax.set_axis_off()
    fig.tight_layout()
    (args.docs_dir / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(args.docs_dir / "figures" / "prediction_map.png", dpi=200)
    plt.close(fig)
    which = "Reliable cells" if v is reliable else "No reliable cells; all cells"
    print(f"Saved prediction_grid.tif / .gpkg to {args.out_dir} and prediction_map.png. "
          f"{share:.0%} of cells are outside the training range (grey). {which}: median "
          f"{np.nanmedian(v):,.0f} TL/m², range {np.nanmin(v):,.0f} to {np.nanmax(v):,.0f}.")


if __name__ == "__main__":
    main()
