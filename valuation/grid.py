"""The prediction grid as data: the location features of every grid cell, stored once by scripts/predict_grid.py,
so any model (the shipped one, a visitor's retrained one, a scenario) re-predicts the whole district in under a
second without reading the GeoTIFF layers again. Also the price index (district median = 100) and mahalle
summaries used by the app.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from valuation.features import PROJECTED_CRS, ROOT
from valuation.modelling import predict_unit_price

GRID_FEATURES = ROOT / "data" / "processed" / "grid_features.parquet"
GRID_META = ROOT / "data" / "processed" / "grid_meta.json"

# Price index classes (100 = district median): a diverging scheme, blue below the median, red above
INDEX_BREAKS = [50.0, 80.0, 100.0, 125.0, 200.0]
INDEX_COLORS = ["#2C7BB6", "#92C5DE", "#E0F3F8", "#FEE090", "#F46D43", "#A50026"]  # ColorBrewer RdYlBu-like


# ----------------------------------------------------------------------------- storage
def save_grid(features: pd.DataFrame, rows_idx, cols_idx, meta: dict, path: Path = GRID_FEATURES,
              meta_path: Path = GRID_META) -> None:
    """Store the cells' location features with their raster row / column, and the raster geometry."""
    out = features.reset_index(drop=True).copy()
    out.insert(0, "row", np.asarray(rows_idx, dtype=np.int32))
    out.insert(1, "col", np.asarray(cols_idx, dtype=np.int32))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    Path(meta_path).write_text(json.dumps({**meta, "crs": PROJECTED_CRS}, indent=2), encoding="utf-8")


def load_grid(path: Path = GRID_FEATURES, meta_path: Path = GRID_META) -> tuple[pd.DataFrame, dict] | None:
    if not (Path(path).exists() and Path(meta_path).exists()):
        return None
    return pd.read_parquet(path), json.loads(Path(meta_path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- prediction
def predict_cells(bundle: dict, cells: pd.DataFrame, zoning: str | None = None, parcel: dict | None = None
                  ) -> pd.DataFrame:
    """Predicted TL/m² (+ range, extrapolated flag) of the bundle's reference parcel in every cell.

    `parcel` overrides reference-parcel fields (e.g. a scenario's emsal); `zoning` is a shortcut for one field.
    A retrained bundle's uploaded features (parks, stations, roads ...) shorten the cells' distances first.
    """
    if bundle.get("added_features"):
        from valuation.scenario import updated_distances

        cells = updated_distances(cells, bundle["added_features"])
    frame = cells.copy()
    for col, value in {**bundle.get("reference_parcel", {}), **(parcel or {})}.items():
        frame[col] = value
    if parcel and "area_m2" in parcel and "log_area_m2" in frame:
        frame["log_area_m2"] = np.log(float(parcel["area_m2"]))
    if zoning is not None:
        frame["zoning"] = zoning
    return predict_unit_price(bundle, frame)


def to_raster(values, cells: pd.DataFrame, meta: dict) -> np.ndarray:
    """Cell values -> (rows, cols) float array, NaN outside the district."""
    out = np.full((meta["rows"], meta["cols"]), np.nan, dtype=np.float32)
    out[cells["row"].to_numpy(), cells["col"].to_numpy()] = np.asarray(values, dtype=np.float32)
    return out


def geotiff(bands: dict[str, object], cells: pd.DataFrame, meta: dict) -> bytes:
    """Cell values as a GeoTIFF in memory (EPSG:32636, float32, NaN outside the district), one band per entry,
    each band described by its dict key."""
    import rasterio

    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", height=meta["rows"], width=meta["cols"], count=len(bands), dtype="float32",
                      crs=meta["crs"], transform=raster_transform(meta), nodata=np.nan, compress="deflate") as dst:
            for i, (name, values) in enumerate(bands.items(), start=1):
                dst.write(to_raster(values, cells, meta), i)
                dst.set_band_description(i, name)
        return bytes(mem.read())


def raster_transform(meta: dict):
    from rasterio.transform import from_origin

    return from_origin(meta["left"], meta["top"], meta["cell"], meta["cell"])


# ----------------------------------------------------------------------------- price index
def price_index(pred_tl_m2, extrapolated) -> tuple[np.ndarray, float]:
    """(index, district median TL/m²): value / median × 100. The median is taken over reliable cells only
    (not extrapolated), and extrapolated cells get no index (NaN): the model cannot be trusted there."""
    pred = np.asarray(pred_tl_m2, dtype=float)
    reliable = ~np.asarray(extrapolated, dtype=bool) & np.isfinite(pred)
    if not reliable.any():
        return np.full(pred.shape, np.nan), float("nan")
    median = float(np.median(pred[reliable]))
    return np.where(reliable, pred / median * 100.0, np.nan), median


def index_class(index) -> np.ndarray:
    """Class 0..5 of each index value (see INDEX_BREAKS); -1 for NaN."""
    idx = np.asarray(index, dtype=float)
    cls = np.searchsorted(INDEX_BREAKS, idx, side="right")
    return np.where(np.isfinite(idx), cls, -1)


def index_labels() -> list[str]:
    b = [f"{v:g}" for v in INDEX_BREAKS]
    return [f"< {b[0]}", *[f"{b[i]} – {b[i + 1]}" for i in range(len(b) - 1)], f"> {b[-1]}"]


# ----------------------------------------------------------------------------- mahalle summaries
def mahalle_summary(cells: pd.DataFrame, pred_tl_m2, index, mahalle_areas, min_cells: int = 3) -> pd.DataFrame:
    """Median TL/m² and index of the cells whose centre lies in each mahalle area (EPSG:32636 x / y).

    `mahalle_areas` is a GeoDataFrame with `name` (and optionally `source`) in any CRS. Mahalles with fewer
    than `min_cells` reliable cells get no index (too few to summarise)."""
    import geopandas as gpd

    areas = mahalle_areas.to_crs(PROJECTED_CRS).reset_index(drop=True)
    pts = gpd.GeoDataFrame({"pred": np.asarray(pred_tl_m2, float), "index": np.asarray(index, float)},
                           geometry=gpd.points_from_xy(cells["x"], cells["y"]), crs=PROJECTED_CRS)
    joined = gpd.sjoin(pts, areas[["geometry"]], how="inner", predicate="within")
    ok = joined[np.isfinite(joined["index"])]
    stats = ok.groupby("index_right").agg(cells=("index", "size"), median_tl_m2=("pred", "median"),
                                          index=("index", "median"))
    out = areas.drop(columns="geometry").join(stats)
    out["cells"] = out["cells"].fillna(0).astype(int)
    few = out["cells"] < min_cells
    out.loc[few, ["median_tl_m2", "index"]] = np.nan
    return out
