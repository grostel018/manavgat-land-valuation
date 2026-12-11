"""Valuation logic behind the web app (app/), kept free of Streamlit so it can be unit-tested.

- `public_listings`: the listing points the app may show (never İlan No, URL, block/parcel, notes, collector).
- `value_locations`: features + predicted TL/m² for any WGS84 locations and parcel details, computed locally
  from the stored OSM layers and GeoTIFF windows (no GEE / Google call).
- `fair_price`: asking price vs predicted value -> underpriced / fair / overpriced.
"""

from __future__ import annotations

import re

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from valuation.dataset import AD_CATEGORICAL, location_features
from valuation.features import ROOT, DistanceLayers, to_projected
from valuation.modelling import predict_unit_price
from valuation.rasters import RASTER_DIR, RasterLayers

MODEL_PATH = ROOT / "models" / "valuation_model.joblib"
VALUE_POINTS_CSV = ROOT / "data" / "processed" / "value_points.csv"
CV_PREDICTIONS_CSV = ROOT / "data" / "processed" / "cv_predictions.csv"
BOUNDARY_GEOJSON = ROOT / "data" / "boundary" / "manavgat.geojson"

FAIR_TOLERANCE = 0.15  # brief's example: within ±15 % of the predicted value is "fair"

# The only listing columns the app shows or downloads (the brief allows coordinates, price, m², zoning, date).
PUBLIC_LISTING_COLUMNS = [
    "point_id", "longitude", "latitude", "listing_date", "neighbourhood", "zoning", "area_m2", "price_tl",
    "unit_tl_m2", "far", "max_height_m", "title_deed", "listed_by", "location_precision",
]
# Parcel details the user can set for a location (the ad features of the model)
PARCEL_FIELDS = ["area_m2", "zoning", "title_deed", "far", "max_height_m", "listed_by"]


# ----------------------------------------------------------------------------- listings
def public_listings(value_points: pd.DataFrame, cv_predictions: pd.DataFrame | None = None,
                    model_name: str | None = None) -> pd.DataFrame:
    """Public columns only, plus `oof_tl_m2`: the listing's out-of-fold prediction by the saved model type
    (predicted while that listing was held out), NaN when not available.

    point_ids are renumbered whenever the dataset is rebuilt, so a prediction is only used where the CV file's
    observed TL/m² still matches the listing's (rebuilt dataset, model not retrained yet -> no stale match).
    """
    out = value_points.reindex(columns=PUBLIC_LISTING_COLUMNS).copy()
    out["oof_tl_m2"] = np.nan
    col = f"pred_{model_name}" if model_name else None
    if cv_predictions is not None and col in cv_predictions.columns and "point_id" in cv_predictions.columns:
        cv = cv_predictions.drop_duplicates("point_id").set_index("point_id")
        oof = out["point_id"].map(cv[col]).astype(float)
        if "observed_tl_m2" in cv.columns:
            observed = out["point_id"].map(cv["observed_tl_m2"]).astype(float)
            same = np.isclose(observed, out["unit_tl_m2"].astype(float), rtol=0.005)
            oof = oof.where(same)
        out["oof_tl_m2"] = oof
    return out


def load_public_listings(bundle: dict | None, value_points_csv: Path = VALUE_POINTS_CSV,
                         cv_predictions_csv: Path = CV_PREDICTIONS_CSV) -> pd.DataFrame:
    if not Path(value_points_csv).exists():
        return public_listings(pd.DataFrame(columns=PUBLIC_LISTING_COLUMNS))
    vp = pd.read_csv(value_points_csv)
    cv = pd.read_csv(cv_predictions_csv) if Path(cv_predictions_csv).exists() else None
    return public_listings(vp, cv, (bundle or {}).get("model_name"))


# ----------------------------------------------------------------------------- model
@dataclass(frozen=True)
class ModelInfo:
    name: str
    trained_on: str
    n_train: int
    r2: float | None
    rmse_tl_m2: float | None
    version: str


def model_info(bundle: dict, path: Path = MODEL_PATH) -> ModelInfo:
    cv = bundle.get("cv", {}) or {}
    trained = bundle.get("trained_on")
    if not trained and Path(path).exists():
        trained = date.fromtimestamp(Path(path).stat().st_mtime).isoformat()
    name = bundle.get("model_name", "?")
    return ModelInfo(name=name, trained_on=str(trained or "?"), n_train=int(bundle.get("n_train", 0)),
                     r2=_float(cv.get("r2")), rmse_tl_m2=_float(cv.get("rmse_tl_m2")),
                     version=str(bundle.get("version", f"{trained} · {name}")))


def _float(v):
    return None if v is None or pd.isna(v) else float(v)


def default_parcel(bundle: dict) -> dict:
    """The model's reference parcel (median area, most common zoning ...) as the starting parcel details."""
    ref = dict(bundle.get("reference_parcel", {}))
    return {k: ref.get(k, np.nan) for k in PARCEL_FIELDS}


# ----------------------------------------------------------------------------- valuation
def _num(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f if np.isfinite(f) else np.nan


def parcel_columns(parcel: dict, n: int) -> pd.DataFrame:
    """The listing (ad) feature columns for n rows with the same parcel details."""
    area = _num(parcel.get("area_m2"))
    cols = {
        "area_m2": area, "log_area_m2": float(np.log(area)) if area > 0 else np.nan,
        "far": _num(parcel.get("far")), "max_height_m": _num(parcel.get("max_height_m")),
        "listing_age_days": 0.0,  # value "today"
    }
    for c in AD_CATEGORICAL:
        v = parcel.get(c)
        cols[c] = None if v is None or v == "" or (isinstance(v, float) and np.isnan(v)) else str(v)
    return pd.DataFrame({k: [v] * n for k, v in cols.items()})


def value_locations(lon, lat, parcel: dict, bundle: dict, distances: DistanceLayers,
                    raster_dir: Path = RASTER_DIR) -> pd.DataFrame:
    """One row per location: location features, parcel details and pred / low / high TL/m², extrapolated."""
    lon, lat = np.atleast_1d(np.asarray(lon, float)), np.atleast_1d(np.asarray(lat, float))
    if bundle.get("added_features"):  # a retrained version's uploaded parks, stations, roads ...
        from valuation.scenario import with_features

        distances = with_features(distances, bundle["added_features"])
    x, y = to_projected(lon, lat)
    rasters = RasterLayers.around(x, y, raster_dir)  # only the pixels near these points
    loc = location_features(lon, lat, distances, rasters)
    frame = pd.concat([loc, parcel_columns(parcel, len(loc))], axis=1)
    frame = pd.concat([frame, predict_unit_price(bundle, frame)], axis=1)
    frame.insert(0, "longitude", lon)
    frame.insert(1, "latitude", lat)
    return frame


# ----------------------------------------------------------------------------- fair price
@dataclass(frozen=True)
class FairPrice:
    label: str             # "Underpriced" | "Fair" | "Overpriced"
    asking_tl_m2: float
    predicted_tl_m2: float
    difference_pct: float  # (asking / predicted - 1) * 100


def fair_price(asking_price_tl: float, area_m2: float, predicted_tl_m2: float,
               tolerance: float = FAIR_TOLERANCE) -> FairPrice:
    if not (_num(asking_price_tl) > 0 and _num(area_m2) > 0):
        raise ValueError("Enter an asking price and an area above zero.")
    if not _num(predicted_tl_m2) > 0:
        raise ValueError("There is no predicted value for this location.")
    asking = asking_price_tl / area_m2
    diff = asking / predicted_tl_m2 - 1.0
    label = "Underpriced" if diff < -tolerance else "Overpriced" if diff > tolerance else "Fair"
    return FairPrice(label, asking, predicted_tl_m2, diff * 100.0)


# ----------------------------------------------------------------------------- study area
def load_boundary(path: Path = BOUNDARY_GEOJSON):
    """The district polygon (WGS84 shapely geometry), or None if the file is missing."""
    if not Path(path).exists():
        return None
    import geopandas as gpd

    return gpd.read_file(path).to_crs("EPSG:4326").geometry.union_all()


COORD_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")
MANAVGAT_LAT, MANAVGAT_LON = (36.4, 37.4), (30.9, 32.1)  # a loose box around the district, to spot swapped pairs


def parse_lat_lon(text: str) -> tuple[float, float, bool]:
    """(lat, lon, swapped) from typed or pasted coordinates: "36.92794, 31.37642", "36.92794 31.37642",
    "Latitude, longitude<tab>36.92794, 31.37642" (a row copied from the app) or with decimal commas
    ("36,92794; 31,37642"). A pair given as longitude first that only fits Manavgat the other way round is swapped.
    Raises ValueError with a message for the user."""
    numbers = [float(n.replace(",", ".")) for n in COORD_NUMBER.findall(text or "")]
    if len(numbers) != 2:
        raise ValueError("Type two numbers, latitude then longitude, for example 36.92794, 31.37642.")
    lat, lon = numbers
    swapped = False
    in_box = lambda la, lo: MANAVGAT_LAT[0] <= la <= MANAVGAT_LAT[1] and MANAVGAT_LON[0] <= lo <= MANAVGAT_LON[1]
    if not in_box(lat, lon) and in_box(lon, lat):
        lat, lon, swapped = lon, lat, True
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"{lat}, {lon} is not a position on Earth: latitude goes from -90 to 90, "
                         "longitude from -180 to 180.")
    return lat, lon, swapped


# Google Maps links: the pin (!3d..!4d..), a query (q=, ll=, query=, destination=, /search/, /dir/), or the map
# centre (@lat,lon), most precise first
_PAIR = r"(-?\d{1,3}\.\d+)\s*,\s*\+?(-?\d{1,3}\.\d+)"
GOOGLE_PATTERNS = [re.compile(r"!3d(-?\d{1,3}\.\d+)!4d(-?\d{1,3}\.\d+)"),
                   re.compile(r"[?&](?:q|ll|query|destination|daddr|center)=(?:loc:)?" + _PAIR),
                   re.compile(r"/(?:search|place|dir)/(?:[^/@]*/)?" + _PAIR),
                   re.compile(r"@" + _PAIR)]
SHORT_LINK_HOSTS = ("maps.app.goo.gl", "goo.gl", "g.co")


def is_link(text: str) -> bool:
    t = (text or "").strip().lower()
    return t.startswith(("http://", "https://", "www.", "maps.", "goo.gl", "g.co")) or "google." in t


def expand_short_link(url: str, timeout: float = 6.0) -> str:
    """The long address a short Google Maps link (maps.app.goo.gl/...) redirects to. Sends only the link itself."""
    import urllib.request
    from urllib.parse import urlparse

    if not url.startswith("http"):
        url = "https://" + url
    if urlparse(url).hostname not in SHORT_LINK_HOSTS:
        return url
    req = urllib.request.Request(url, method="GET", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (a fixed list of Google hosts)
            return resp.geturl()
    except OSError as exc:
        raise ValueError("Could not open the short link (no internet?). Open it in a browser and paste the long "
                         "address from the address bar, or the coordinates.") from exc


def coords_from_link(url: str) -> tuple[float, float]:
    """(lat, lon) in a Google Maps address; ValueError if it holds none."""
    from urllib.parse import unquote

    text = unquote(unquote(url))  # a consent page wraps the real address, encoded
    for pattern in GOOGLE_PATTERNS:
        if m := pattern.search(text):
            return float(m.group(1)), float(m.group(2))
    raise ValueError("This link has no coordinates in it. In Google Maps, right-click the place, click the "
                     "numbers to copy them, and paste those instead (or share a dropped pin).")


def parse_location(text: str, resolve=expand_short_link) -> tuple[float, float, bool]:
    """(lat, lon, swapped) from "latitude, longitude" (see parse_lat_lon) or a Google Maps link, long or short."""
    text = (text or "").strip()
    if not is_link(text):
        return parse_lat_lon(text)
    lat, lon = coords_from_link(resolve(text))
    return parse_lat_lon(f"{lat}, {lon}")


def inside(boundary, lon: float, lat: float) -> bool:
    if boundary is None:
        return True
    import shapely

    return bool(boundary.covers(shapely.Point(lon, lat)))


def nearest_listing(listings: pd.DataFrame, lon: float, lat: float, max_m: float = 30.0) -> str | None:
    """point_id of the listing within max_m of a position (a marker click), else None."""
    pts = listings.dropna(subset=["longitude", "latitude"])
    if pts.empty:
        return None
    dlat = (pts["latitude"].to_numpy(float) - lat) * 111_320.0
    dlon = (pts["longitude"].to_numpy(float) - lon) * 111_320.0 * np.cos(np.radians(lat))
    d = np.hypot(dlat, dlon)
    i = int(np.argmin(d))
    return str(pts["point_id"].iloc[i]) if d[i] <= max_m else None


# ----------------------------------------------------------------------------- appraisal helpers
PLACES_CSV = ROOT / "data" / "boundary" / "places.csv"
PROFILE_AREAS_M2 = np.unique(np.round(np.geomspace(100, 20_000, 25), -1))


def _metres(df: pd.DataFrame, lon: float, lat: float) -> np.ndarray:
    """Approximate ground distance (m) from (lon, lat) to each row: fine within one district."""
    dlat = (df["latitude"].to_numpy(float) - lat) * 111_320.0
    dlon = (df["longitude"].to_numpy(float) - lon) * 111_320.0 * np.cos(np.radians(lat))
    return np.hypot(dlat, dlon)


def comparables(listings: pd.DataFrame, lon: float, lat: float, k: int = 5,
                exclude: str | None = None) -> pd.DataFrame:
    """The k nearest listings (the appraiser's comparable sales), nearest first, with `distance_km`."""
    pts = listings.dropna(subset=["longitude", "latitude"])
    if exclude is not None:
        pts = pts[pts["point_id"] != exclude]
    out = pts.assign(distance_km=_metres(pts, lon, lat) / 1000.0)
    return out.nsmallest(k, "distance_km").reset_index(drop=True)


def nearest_place(places: pd.DataFrame, lon: float, lat: float) -> tuple[str, float] | None:
    """(name, distance km) of the nearest mahalle / village point, or None without a places table."""
    if places is None or places.empty:
        return None
    d = _metres(places, lon, lat)
    i = int(np.argmin(d))
    return str(places["name"].iloc[i]), float(d[i] / 1000.0)


def load_places(path: Path = PLACES_CSV) -> pd.DataFrame:
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame(columns=["name", "latitude", "longitude"])


def area_profile(valued: pd.DataFrame, bundle: dict, areas=PROFILE_AREAS_M2) -> pd.DataFrame:
    """Predicted TL/m² at one location for a range of parcel areas, all else equal (a value-vs-size curve).

    `valued` is one row from value_locations; only area_m2 / log_area_m2 change between rows.
    """
    areas = np.asarray(areas, float)
    frame = pd.concat([valued.iloc[[0]]] * len(areas), ignore_index=True)
    frame["area_m2"], frame["log_area_m2"] = areas, np.log(areas)
    pred = predict_unit_price(bundle, frame)
    return pd.DataFrame({"area_m2": areas, "pred_tl_m2": pred["pred_tl_m2"].to_numpy(),
                         "low_tl_m2": pred["low_tl_m2"].to_numpy(), "high_tl_m2": pred["high_tl_m2"].to_numpy()})


def class_breaks(values, n: int = 5) -> np.ndarray:
    """Quantile class breaks (n classes -> n - 1 inner breaks), the usual choropleth classing for prices."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return np.unique(np.quantile(v, np.linspace(0, 1, n + 1)[1:-1])) if len(v) else np.array([])


# ----------------------------------------------------------------------------- search and best value
VALUE_CLASSES = ("Underpriced", "Fair", "Overpriced", "No prediction")
SHARED_TITLE = "Shared Title"


def value_classes(asking_tl_m2, predicted_tl_m2, tolerance: float = FAIR_TOLERANCE) -> pd.Series:
    """Fair-price class of each listing: asking vs predicted TL/m², with the same rule as `fair_price`."""
    asking = pd.Series(asking_tl_m2, dtype=float).reset_index(drop=True)
    pred = pd.Series(predicted_tl_m2, dtype=float).reset_index(drop=True)
    diff = asking / pred.where(pred > 0) - 1.0
    out = pd.Series("Fair", index=asking.index, dtype=object)
    out[diff < -tolerance] = "Underpriced"
    out[diff > tolerance] = "Overpriced"
    out[diff.isna()] = "No prediction"
    return out


def search_listings(listings: pd.DataFrame, max_budget_tl: float | None = None,
                    area_m2: tuple[float | None, float | None] = (None, None), zonings=None,
                    hide_shared_title: bool = False, classes=None,
                    tolerance: float = FAIR_TOLERANCE, log_residual_range: tuple[float, float] | None = None
                    ) -> pd.DataFrame:
    """Listings matching a buyer's search, best value first.

    Value is judged against the listing's out-of-fold prediction (the model never saw its price):
    `value_ratio` = asking / predicted TL/m², so 0.80 means 20 % below the model's value. Listings without a
    prediction come last. `rank` numbers the result from 1. With `log_residual_range` (the bundle's 10 % / 90 %
    out-of-fold log residuals), `outside_range` marks gaps larger than the model's usual error: there the model is
    as likely to be wrong as the price is to be a bargain, so the listing needs a closer look.
    """
    df = listings.copy()
    df["value_class"] = value_classes(df["unit_tl_m2"], df["oof_tl_m2"], tolerance).to_numpy()
    df["value_ratio"] = df["unit_tl_m2"] / df["oof_tl_m2"].where(df["oof_tl_m2"] > 0)
    df["difference_pct"] = (df["value_ratio"] - 1.0) * 100.0
    df["outside_range"] = False
    if log_residual_range is not None:
        lo_ratio, hi_ratio = np.exp(log_residual_range[0]), np.exp(log_residual_range[1])
        df["outside_range"] = (df["value_ratio"] < lo_ratio) | (df["value_ratio"] > hi_ratio)
    keep = pd.Series(True, index=df.index)
    if max_budget_tl:
        keep &= df["price_tl"] <= max_budget_tl
    lo, hi = area_m2
    if lo:
        keep &= df["area_m2"] >= lo
    if hi:
        keep &= df["area_m2"] <= hi
    if zonings is not None:
        keep &= df["zoning"].isin(list(zonings))
    if hide_shared_title:
        keep &= df["title_deed"] != SHARED_TITLE
    if classes is not None:
        keep &= df["value_class"].isin(list(classes))
    out = df[keep].sort_values(["value_ratio", "price_tl"], na_position="last", kind="stable")
    out = out.reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out
