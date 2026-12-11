"""Write losslessly recompressed copies of the satellite GeoTIFFs (data/raw/gee/), small enough to publish and host.

    .venv\\Scripts\\python scripts/compress_rasters.py                 list the layers, their size and compression
    .venv\\Scripts\\python scripts/compress_rasters.py --out FOLDER    write a compressed copy of every layer to FOLDER

The originals are never changed. Each copy is a tiled GeoTIFF with DEFLATE compression and a predictor (3 for
floating point, 2 for integers). Its pixels, nodata value, CRS and transform are compared with the original; if
anything differs the copy is deleted and the script stops with an error. About 840 MB -> 620 MB in total.
scripts/make_public_copy.py uses it to put the layers into the public copy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from valuation.rasters import RASTER_DIR  # noqa: E402


def compress_copy(src_path: Path, dst_path: Path) -> tuple[float, float]:
    """Write a compressed copy of one GeoTIFF; -> (MB before, MB after). Raises if the copy is not identical."""
    src_path, dst_path = Path(src_path), Path(dst_path)
    if src_path.resolve() == dst_path.resolve():
        raise ValueError("the output must be a different file from the original")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src_path) as src:
        data, profile = src.read(), src.profile
        before = dict(crs=src.crs, transform=src.transform, nodata=src.nodata, dtypes=src.dtypes)
    floating = np.issubdtype(data.dtype, np.floating)
    profile.update(compress="deflate", predictor=3 if floating else 2, zlevel=9, tiled=True,
                   blockxsize=512, blockysize=512)
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(data)
    with rasterio.open(dst_path) as chk:
        after = dict(crs=chk.crs, transform=chk.transform, nodata=chk.nodata, dtypes=chk.dtypes)
        same = after == before and np.array_equal(chk.read(), data, equal_nan=floating)
    if not same:
        dst_path.unlink()
        raise RuntimeError(f"{src_path.name}: the compressed copy differs from the original; nothing was written")
    return src_path.stat().st_size / 1e6, dst_path.stat().st_size / 1e6


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=RASTER_DIR, help=f"folder with the GeoTIFFs (default {RASTER_DIR})")
    ap.add_argument("--out", type=Path, help="folder for the compressed copies (must not be the source folder)")
    args = ap.parse_args()
    files = sorted(Path(args.src).glob("*.tif"))
    if not files:
        sys.exit(f"No GeoTIFFs in {args.src}.")
    if args.out is None:
        for path in files:
            with rasterio.open(path) as src:
                print(f"{path.name:20s} {path.stat().st_size / 1e6:7.1f} MB  {src.compression}")
        return
    if args.out.resolve() == Path(args.src).resolve():
        sys.exit("--out must be a different folder: the originals are never overwritten.")
    total_before = total_after = 0.0
    for path in files:
        b, a = compress_copy(path, args.out / path.name)
        total_before, total_after = total_before + b, total_after + a
        print(f"{path.name:20s} {b:7.1f} MB -> {a:7.1f} MB  identical pixels")
    print(f"Total {total_before:.0f} MB -> {total_after:.0f} MB in {args.out}")


if __name__ == "__main__":
    main()
