import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from valuation.features import PROJECTED_CRS
from valuation.rasters import NODATA, RASTER_COLUMNS, Raster, RasterLayers, disk_offsets


def _raster(data, pixel=10.0, nodata=NODATA):
    # top-left at (0, 1000): pixel (row r, col c) has its centre at x = c*p + p/2, y = 1000 - r*p - p/2
    return Raster(np.asarray(data), from_origin(0, 1000, pixel, pixel), nodata)


def test_disk_offsets_is_a_circle():
    dr, dc = disk_offsets(25, 10)  # radius 2.5 px -> 21 pixels (5x5 minus 4 corners)
    assert len(dr) == 21 and (0, 0) in set(zip(dr, dc))


def test_buffer_mean_of_constant_is_constant_and_ignores_nodata():
    data = np.full((100, 100), 2.0)
    data[50, 50] = NODATA
    r = _raster(data)
    assert r.buffer_mean([505], [495], 50)[0] == pytest.approx(2.0)


def test_buffer_mean_averages_neighbourhood():
    data = np.zeros((100, 100))
    data[:, 50:] = 1.0  # right half = 1
    r = _raster(data)
    assert r.buffer_mean([500], [500], 100)[0] == pytest.approx(0.5, abs=0.06)


def test_coarse_pixels_use_the_pixel_under_the_point():
    data = np.arange(4.0).reshape(2, 2)  # 500 m pixels
    r = Raster(data, from_origin(0, 1000, 500, 500), NODATA)
    assert r.buffer_mean([750], [250], 250)[0] == 3.0


def test_outside_raster_and_nan_points_give_nan():
    r = _raster(np.ones((10, 10)))
    out = r.buffer_mean([-5000, np.nan], [-5000, np.nan], 50)
    assert np.isnan(out).all()


def test_land_cover_class_and_shares():
    lc = np.full((50, 50), 40, np.uint8)  # cropland
    lc[:, 25:] = 50  # built-up on the right
    r = _raster(lc, nodata=0)
    assert r.class_at([255], [745])[0] == 50
    assert r.class_shares([250], [750], [50], 100)[0] == pytest.approx(0.5, abs=0.08)


def test_missing_layers_give_nan_columns(tmp_path):
    out = RasterLayers.load(tmp_path).sample([0], [0])
    assert list(out.columns) == RASTER_COLUMNS and out.isna().all(axis=None)


def _write(path, data, crs=PROJECTED_CRS, nodata=NODATA, transform=None):
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype=data.dtype, crs=crs, transform=transform or from_origin(0, 1000, 10, 10),
                       nodata=nodata) as dst:
        dst.write(data, 1)


def test_load_geotiff_and_tiles(tmp_path):
    _write(tmp_path / "ndvi.tif", np.full((20, 20), 0.4, np.float32))
    left, right = np.full((20, 10), 1.0, np.float32), np.full((20, 10), 3.0, np.float32)
    _write(tmp_path / "slope-0000000000-0000000000.tif", left)
    _write(tmp_path / "slope-0000000000-0000000010.tif", right, transform=from_origin(100, 1000, 10, 10))
    layers = RasterLayers.load(tmp_path)
    out = layers.sample([100], [900], 50)
    assert out.ndvi.iloc[0] == pytest.approx(0.4)
    assert out.slope_deg.iloc[0] == pytest.approx(2.0, abs=0.3)
    assert "ndvi" not in layers.missing and "elevation" in layers.missing


def test_wrong_crs_is_rejected(tmp_path):
    _write(tmp_path / "ndvi.tif", np.ones((5, 5), np.float32), crs="EPSG:4326")
    with pytest.raises(ValueError, match="EPSG:32636"):
        RasterLayers.load(tmp_path)


def test_window_read_samples_the_same_values_as_the_full_layer(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.random((200, 300)).astype(np.float32)
    _write(tmp_path / "ndvi.tif", data)
    lc = rng.choice(np.array([10, 40, 50], np.uint8), size=(200, 300))
    _write(tmp_path / "land_cover.tif", lc, nodata=0)
    left, right = data[:, :150].copy(), data[:, 150:].copy()
    _write(tmp_path / "slope-0000000000-0000000000.tif", left)
    _write(tmp_path / "slope-0000000000-0000000150.tif", right, transform=from_origin(1500, 1000, 10, 10))
    x, y = np.array([1234.5, 1490.0, 2995.0]), np.array([-503.2, 10.0, -995.0])  # incl. edge + tile seam
    full = RasterLayers.load(tmp_path).sample(x, y, 50)
    near = RasterLayers.around(x, y, tmp_path, radius_m=50, margin_m=20)
    assert near.rasters["ndvi"].data.size < data.size  # only a window was read
    win = near.sample(x, y, 50)
    np.testing.assert_allclose(win.to_numpy(float), full.to_numpy(float), equal_nan=True)


def test_window_outside_the_raster_gives_nan(tmp_path):
    _write(tmp_path / "ndvi.tif", np.ones((20, 20), np.float32))
    out = RasterLayers.around([50_000], [50_000], tmp_path).sample([50_000], [50_000])
    assert np.isnan(out.ndvi.iloc[0])
