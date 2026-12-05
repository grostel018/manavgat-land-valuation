"""Remote-sensing features sampled locally from the GeoTIFFs exported by scripts/gee_export.py.

Each continuous layer gives the mean of the pixels within BUFFER_M of the point (a "buffer mean"),
which smooths single-pixel noise and describes the parcel's surroundings. When a layer's pixels are
larger than the buffer (night lights, ~464 m), the value of the pixel under the point is used instead.
Land cover is categorical, so it gives the class under the point plus class shares within the buffer.

The app uses the same code for clicked locations and the prediction grid; no GEE call at run time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from valuation.features import PROJECTED_CRS, ROOT

RASTER_DIR = ROOT / "data" / "raw" / "gee"
BUFFER_M = 250.0
NODATA = -9999.0  # written by gee_export.py for float layers; land cover uses 0 (not a WorldCover class)
WINDOW_MARGIN_M = 1000.0  # extra read around points in RasterLayers.around: covers coarse pixels (night lights ~464 m)
CHUNK = 2000  # points per gather step, keeps memory flat for the prediction grid
INDEX_LAYERS = {"ndvi", "ndbi", "mndwi", "ndmi", "savi", "evi", "bsi"}  # spectral indices: valid only within -1..1
INDEX_RANGE = (-1.0, 1.0)

# layer name (= file stem in RASTER_DIR) -> output column and description for the data dictionary
RASTER_LAYERS: dict[str, dict] = {
    "ndvi": {"column": "ndvi", "description": "Mean NDVI (vegetation) within 250 m"},
    "ndbi": {"column": "ndbi", "description": "Mean NDBI (built-up) within 250 m"},
    "mndwi": {"column": "mndwi", "description": "Mean MNDWI (water) within 250 m"},
    "ndmi": {"column": "ndmi", "description": "Mean NDMI (moisture) within 250 m"},
    "savi": {"column": "savi", "description": "Mean SAVI (soil-adjusted vegetation) within 250 m"},
    "evi": {"column": "evi", "description": "Mean EVI (enhanced vegetation) within 250 m"},
    "bsi": {"column": "bsi", "description": "Mean BSI (bare soil) within 250 m"},
    "vv": {"column": "s1_vv_db", "description": "Mean Sentinel-1 VV backscatter within 250 m"},
    "vh": {"column": "s1_vh_db", "description": "Mean Sentinel-1 VH backscatter within 250 m"},
    "vv_vh_ratio": {"column": "s1_vv_vh_ratio_db", "description": "Mean Sentinel-1 VV/VH ratio (dB) within 250 m"},
    "night_lights": {"column": "night_lights", "description": "VIIRS night-time radiance at the point"},
    "elevation": {"column": "elevation_m", "description": "Mean elevation within 250 m"},
    "slope": {"column": "slope_deg", "description": "Mean terrain slope within 250 m"},
    "northness": {"column": "northness", "description": "Mean northness, cos(aspect), within 250 m"},
    "eastness": {"column": "eastness", "description": "Mean eastness, sin(aspect), within 250 m"},
    "tpi": {"column": "tpi_m", "description": "Mean Topographic Position Index within 250 m"},
    "roughness": {"column": "roughness_m", "description": "Mean terrain roughness within 250 m"},
    "built_share": {"column": "built_share", "description": "Mean GHSL built-up share within 250 m"},
    "built_change": {"column": "built_change",
                     "description": "Mean GHSL built-up share change 2000-2020 within 250 m"},
    "land_cover": {"column": "land_cover", "categorical": True,
                   "description": "ESA WorldCover class under the point"},
}
# WorldCover class groups -> share of buffer pixels in that group
LAND_COVER_SHARES = {
    "lc_built_share": ([50], "Share of built-up land cover within 250 m"),
    "lc_vegetation_share": ([10, 20, 30], "Share of tree, shrub or grass cover within 250 m"),
    "lc_cropland_share": ([40], "Share of cropland within 250 m"),
}
RASTER_COLUMNS = [spec["column"] for spec in RASTER_LAYERS.values()] + list(LAND_COVER_SHARES)


def disk_offsets(radius_m: float, pixel_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Row/col offsets of all pixels whose centre lies within radius_m of the centre pixel."""
    r = int(radius_m // pixel_m)
    dr, dc = np.mgrid[-r:r + 1, -r:r + 1]
    keep = (dr * pixel_m) ** 2 + (dc * pixel_m) ** 2 <= radius_m ** 2
    return dr[keep], dc[keep]


class Raster:
    """One single-band raster held in memory with its affine transform."""

    def __init__(self, data: np.ndarray, transform, nodata=None, valid_range: tuple[float, float] | None = None):
        self.data, self.transform = data, transform
        self.pixel_m = float(abs(transform.a))
        self.valid = np.ones(data.shape, bool) if nodata is None else data != nodata
        if np.issubdtype(data.dtype, np.floating):
            self.valid &= np.isfinite(data)
        if valid_range is not None:  # e.g. EVI's +-200 over dark water: an artefact, not a value
            self.valid &= (data >= valid_range[0]) & (data <= valid_range[1])

    @classmethod
    def open(cls, path: Path, nodata=NODATA, valid_range=None, bounds=None) -> "Raster":
        """Read the whole file, or with `bounds` (minx, miny, maxx, maxy in PROJECTED_CRS) only the pixels
        that touch that box. Pixels keep their positions, so the values sampled are the same either way."""
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(path) as src:
            if src.crs is None or src.crs.to_string() != PROJECTED_CRS:
                raise ValueError(f"{Path(path).name} must be in {PROJECTED_CRS} (found {src.crs}).")
            nd = src.nodata if src.nodata is not None else nodata
            if bounds is None:
                return cls(src.read(1), src.transform, nd, valid_range)
            minx, miny, maxx, maxy = bounds
            inv = ~src.transform
            (c0, r0), (c1, r1) = inv @ (minx, maxy), inv @ (maxx, miny)
            col0, row0 = max(int(np.floor(min(c0, c1))), 0), max(int(np.floor(min(r0, r1))), 0)
            col1 = min(int(np.ceil(max(c0, c1))), src.width)
            row1 = min(int(np.ceil(max(r0, r1))), src.height)
            if col1 <= col0 or row1 <= row0:  # the box is outside this raster: one no-data pixel
                return cls(np.full((1, 1), nd, src.dtypes[0]), src.transform, nd, valid_range)
            window = Window(col0, row0, col1 - col0, row1 - row0)
            return cls(src.read(1, window=window), src.window_transform(window), nd, valid_range)

    @classmethod
    def open_tiles(cls, paths: list[Path], nodata=NODATA, valid_range=None, bounds=None) -> "Raster":
        import rasterio
        from rasterio.merge import merge

        srcs = [rasterio.open(p) for p in paths]
        try:
            if any(s.crs is None or s.crs.to_string() != PROJECTED_CRS for s in srcs):
                raise ValueError(f"{Path(paths[0]).name}: tiles must be in {PROJECTED_CRS}.")
            if bounds is not None:  # snap the box outward to the tiles' pixel grid, so pixels do not shift
                t = srcs[0].transform
                px, py = abs(t.a), abs(t.e)
                minx, miny, maxx, maxy = bounds
                bounds = (t.c + np.floor((minx - t.c) / px) * px, t.f - np.ceil((t.f - miny) / py) * py,
                          t.c + np.ceil((maxx - t.c) / px) * px, t.f - np.floor((t.f - maxy) / py) * py)
            mosaic, transform = merge(srcs, nodata=nodata, bounds=bounds)
        finally:
            for s in srcs:
                s.close()
        return cls(mosaic[0], transform, nodata, valid_range)

    def _gather(self, x, y, radius_m: float):
        """(values, valid) arrays of shape (n_points, n_pixels_in_disk)."""
        inv, x, y = ~self.transform, np.asarray(x, float), np.asarray(y, float)
        cols, rows = inv.a * x + inv.b * y + inv.c, inv.d * x + inv.e * y + inv.f
        with np.errstate(invalid="ignore"):
            rows = np.floor(np.nan_to_num(rows, nan=-1e9)).astype(np.int64)
            cols = np.floor(np.nan_to_num(cols, nan=-1e9)).astype(np.int64)
        if radius_m >= self.pixel_m:
            dr, dc = disk_offsets(radius_m, self.pixel_m)
        else:  # pixel bigger than the buffer: use the pixel under the point
            dr = dc = np.zeros(1, np.int64)
        rr, cc = rows[:, None] + dr[None, :], cols[:, None] + dc[None, :]
        h, w = self.data.shape
        inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        rr, cc = np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)
        return self.data[rr, cc], inside & self.valid[rr, cc]

    def _chunked(self, x, y, radius_m, reduce) -> np.ndarray:
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        parts = [reduce(*self._gather(x[i:i + CHUNK], y[i:i + CHUNK], radius_m)) for i in range(0, len(x), CHUNK)]
        return np.concatenate(parts) if parts else np.array([])

    def buffer_mean(self, x, y, radius_m: float = BUFFER_M) -> np.ndarray:
        def reduce(vals, ok):
            n = ok.sum(axis=1)
            s = np.where(ok, vals.astype(float), 0.0).sum(axis=1)
            return np.where(n > 0, s / np.maximum(n, 1), np.nan)
        return self._chunked(x, y, radius_m, reduce)

    def class_at(self, x, y) -> np.ndarray:
        return self._chunked(x, y, 0.0, lambda vals, ok: np.where(ok[:, 0], vals[:, 0].astype(float), np.nan))

    def class_shares(self, x, y, classes, radius_m: float = BUFFER_M) -> np.ndarray:
        def reduce(vals, ok):
            n = ok.sum(axis=1)
            hit = (np.isin(vals, classes) & ok).sum(axis=1)
            return np.where(n > 0, hit / np.maximum(n, 1), np.nan)
        return self._chunked(x, y, radius_m, reduce)


class RasterLayers:
    """All GEE layers that are present. Missing layers give NaN columns, so the schema never changes."""

    def __init__(self, rasters: dict[str, Raster]):
        self.rasters = rasters

    @property
    def missing(self) -> list[str]:
        return [name for name in RASTER_LAYERS if name not in self.rasters]

    @classmethod
    def load(cls, folder: Path = RASTER_DIR, bounds=None) -> "RasterLayers":
        """All layers in `folder`; with `bounds` (minx, miny, maxx, maxy) only that part of each (see `around`)."""
        rasters = {}
        for name, spec in RASTER_LAYERS.items():
            nodata = 0 if spec.get("categorical") else NODATA
            path = Path(folder) / f"{name}.tif"
            tiles = sorted(Path(folder).glob(f"{name}-*.tif"))  # large Drive exports are split into tiles
            valid_range = INDEX_RANGE if name in INDEX_LAYERS else None
            if path.exists():
                raster = Raster.open(path, nodata=nodata, valid_range=valid_range, bounds=bounds)
            elif tiles:
                raster = Raster.open_tiles(tiles, nodata=nodata, valid_range=valid_range, bounds=bounds)
            else:
                continue
            if raster.valid.any():  # a fully empty file (a failed export) counts as missing, not as data
                rasters[name] = raster
        return cls(rasters)

    @classmethod
    def around(cls, x, y, folder: Path = RASTER_DIR, radius_m: float = BUFFER_M,
               margin_m: float = WINDOW_MARGIN_M) -> "RasterLayers":
        """Only the pixels near the given points (PROJECTED_CRS): what the app reads for a click, instead of
        holding every full GeoTIFF in memory. Sampling it gives the same values as the full layers."""
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            return cls({})
        pad = radius_m + margin_m
        return cls.load(folder, bounds=(x[ok].min() - pad, y[ok].min() - pad, x[ok].max() + pad, y[ok].max() + pad))

    def sample(self, x, y, radius_m: float = BUFFER_M) -> pd.DataFrame:
        n = len(np.atleast_1d(x))
        out = {c: np.full(n, np.nan) for c in RASTER_COLUMNS}
        for name, spec in RASTER_LAYERS.items():
            raster = self.rasters.get(name)
            if raster is None:
                continue
            if spec.get("categorical"):
                out[spec["column"]] = raster.class_at(x, y)
                for col, (classes, _) in LAND_COVER_SHARES.items():
                    out[col] = raster.class_shares(x, y, classes, radius_m)
            else:
                out[spec["column"]] = raster.buffer_mean(x, y, radius_m)
        return pd.DataFrame(out)
