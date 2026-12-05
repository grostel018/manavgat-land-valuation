"""Turn the collected listings into the modelling dataset.

    rows (listings_*.csv) -> clean_listings -> + location_features -> value_points / regression_dataset

`location_features` is the single place that computes the location features, so listing points, a
clicked location in the app and the prediction grid always get identical inputs.
Private fields (listing number, URL, notes, collector) only go to the private index, never to outputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from valuation.features import DISTANCE_COLUMNS, PROJECTED_CRS, DistanceLayers, to_projected
from valuation.listings import COLUMNS, PRIVATE_COLUMNS, SITE_FIELDS
from valuation.terms import SHARED_TITLE, categorize, fold, place_name
from valuation.rasters import RASTER_COLUMNS, RasterLayers

TARGET = "unit_tl_m2"
LOG_TARGET = "log_unit_tl_m2"
AD_NUMERIC = ["area_m2", "log_area_m2", "far", "max_height_m", "listing_age_days"]
AD_CATEGORICAL = ["zoning", "title_deed", "listed_by"]
LOCATION_COLUMNS = ["x", "y", *DISTANCE_COLUMNS, *RASTER_COLUMNS]
FEATURES = [*AD_NUMERIC, *AD_CATEGORICAL, *DISTANCE_COLUMNS, *RASTER_COLUMNS]
FLAGS = ["shared_title", "location_precision", "price_outlier"]

VALUE_POINT_COLUMNS = [
    "point_id", "longitude", "latitude", "x", "y", "source", "listing_date", "collected_on", "price_tl", "area_m2",
    TARGET, "zoning", "far", "max_height_m", "title_deed", "shared_title", "listed_by", "neighbourhood",
    "location_precision", "price_outlier",
]
# value_points.gpkg / .shp hold "points with all attributes" (brief): the listing details plus every feature
POINT_COLUMNS = [*VALUE_POINT_COLUMNS, LOG_TARGET, *[c for c in FEATURES if c not in VALUE_POINT_COLUMNS]]
# Brief order: ilan_no, latitude, longitude, x, y, unit_tl_m2, features. ilan_no is private, so build() leaves it
# out and scripts/build_dataset.py adds it only to the private copy (regression_dataset.csv, git-ignored).
REGRESSION_COLUMNS = ["point_id", "latitude", "longitude", "x", "y", TARGET, LOG_TARGET,
                      *[c for c in FEATURES if c not in ("x", "y")], *FLAGS]
PRIVATE_INDEX_COLUMNS = ["point_id", "ilan_no", "url", "block_no", "parcel_no", "collector", "collected_on", "notes"]
VILLAGE_ONLY_PRECISION = "neighbourhood"  # location_precision of a point that is only the village centre
OUTLIER_IQR_FACTOR = 1.5  # Tukey fence on log unit price; flagged, not dropped (the model step decides)

assert not set(PRIVATE_COLUMNS) & (set(POINT_COLUMNS) | set(REGRESSION_COLUMNS))

# Shapefile field names have at most 10 characters: long column names get a fixed short name (data_dictionary.md
# lists them), so the .shp and the .gpkg hold the same values under predictable names.
SHAPEFILE_NAMES = {
    "longitude": "lon", "latitude": "lat", "listing_date": "list_date", "collected_on": "collected",
    "max_height_m": "max_hgt_m", "shared_title": "shared_tit", "neighbourhood": "neighbour",
    "location_precision": "loc_prec", "price_outlier": "outlier", LOG_TARGET: "log_unit", "log_area_m2": "log_area",
    "listing_age_days": "age_days", "dist_city_centre_m": "d_centre", "dist_main_road_m": "d_road",
    "dist_public_transport_m": "d_transp", "dist_school_m": "d_school", "dist_hospital_m": "d_hospital",
    "dist_park_m": "d_park", "dist_coast_m": "d_coast", "dist_river_m": "d_river", "dist_hotel_m": "d_hotel",
    "s1_vv_vh_ratio_db": "s1_ratio", "night_lights": "night_lt", "elevation_m": "elev_m", "roughness_m": "rough_m",
    "built_share": "built_shr", "built_change": "built_chg", "lc_built_share": "lc_built",
    "lc_vegetation_share": "lc_veg", "lc_cropland_share": "lc_crop", "lisa_cluster": "lisa_clust",
}


def shapefile_names(columns) -> dict[str, str]:
    """Column -> unique Shapefile field name (max 10 characters)."""
    out, used = {}, set()
    for c in columns:
        name = SHAPEFILE_NAMES.get(c, c)[:10]
        base, i = name, 1
        while name.lower() in used:  # Shapefile names are case-insensitive
            suffix = str(i)
            name, i = base[:10 - len(suffix)] + suffix, i + 1
        used.add(name.lower())
        out[c] = name
    return out


def shapefile_frame(points):
    """value_points ready for ESRI Shapefile: short names, dates as text, true/false as 1/0."""
    gdf = points.copy()
    for c in gdf.columns:
        if c == gdf.geometry.name:
            continue
        if pd.api.types.is_datetime64_any_dtype(gdf[c]):
            gdf[c] = gdf[c].dt.strftime("%Y-%m-%d").fillna("")
        elif pd.api.types.is_bool_dtype(gdf[c]):
            gdf[c] = gdf[c].astype(int)
    return gdf.rename(columns={c: n for c, n in shapefile_names(gdf.columns.drop(gdf.geometry.name)).items()})


def _truthy(v) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes"}


def clean_listings(rows: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Typed, de-duplicated listings with point ids, plus a report of what was removed and why."""
    df = pd.DataFrame(rows, columns=COLUMNS).astype(object)
    report = {"raw_rows": len(df)}

    for col in ("price_tl", "area_m2", "far", "max_height_m", "latitude", "longitude"):
        df[col] = pd.to_numeric(df[col].replace("", np.nan), errors="coerce")
    for col in ("listing_date", "collected_on"):
        df[col] = pd.to_datetime(df[col].replace("", np.nan), errors="coerce")
    for col in ("ilan_no", "url", "source", *SITE_FIELDS, "neighbourhood", "block_no", "parcel_no",
                "location_precision", "collector", "notes"):
        df[col] = df[col].fillna("").astype(str).str.strip()
    # One name per neighbourhood: "Gündoğdu mevkii" / "Gündoğdu Mh." / "gündoğdu" -> the most used spelling
    raw_names = df["neighbourhood"]
    df["neighbourhood"] = raw_names.map(place_name)
    keys = df["neighbourhood"].map(fold)
    spelling = (df[df["neighbourhood"] != ""].groupby(keys)["neighbourhood"]
                .agg(lambda s: s.value_counts().index[0]))
    df["neighbourhood"] = [spelling.get(k, n) for k, n in zip(keys, df["neighbourhood"])]
    report["merged_neighbourhood_names"] = {old: new for old, new in sorted(set(zip(raw_names, df["neighbourhood"])))
                                            if old != new}
    # Site wording -> English model category (valuation/terms.py). Unknown wording is kept visible, not guessed.
    report["unmapped_wording"] = {}
    for site_col, kind in SITE_FIELDS.items():
        groups = df[site_col].map(lambda w, k=kind: categorize(k, w))
        unmapped = sorted(set(df.loc[groups.isna() & (df[site_col] != ""), site_col]))
        if unmapped:
            report["unmapped_wording"][kind] = unmapped
        df[kind] = groups.fillna("Unmapped")
    df["shared_title"] = df["shared_title"].map(_truthy) | (df["title_deed"] == SHARED_TITLE)

    # Saved twice (both collectors): keep the complete copy (price, area and location), else the first saved
    before = len(df)
    complete = ((df["price_tl"] > 0) & (df["area_m2"] > 0) & df["latitude"].notna() & df["longitude"].notna())
    df = (df.assign(_incomplete=~complete)
          .sort_values(["_incomplete", "collected_on", "ilan_no"], kind="stable")
          .drop_duplicates("ilan_no", keep="first").drop(columns="_incomplete"))
    report["dropped_duplicate_ilan_no"] = before - len(df)

    has_values = (df["price_tl"] > 0) & (df["area_m2"] > 0)
    in_range = df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)
    has_location = df["latitude"].notna() & df["longitude"].notna() & in_range
    # Only a village / neighbourhood centre is not a parcel location "from the map" (brief): left out, reported
    village_only = df["location_precision"].fillna("").astype(str).str.strip().eq(VILLAGE_ONLY_PRECISION)
    report["dropped_missing_price_or_area"] = int((~has_values).sum())
    report["dropped_needs_location"] = int((has_values & ~has_location).sum())
    report["dropped_village_centre_location"] = int((has_values & has_location & village_only).sum())
    df = df[has_values & has_location & ~village_only].copy()

    df[TARGET] = (df["price_tl"] / df["area_m2"]).round(2)  # recomputed, never trusted from the CSV
    df[LOG_TARGET] = np.log(df[TARGET])
    df["log_area_m2"] = np.log(df["area_m2"])
    reference = df["collected_on"].max()
    df["listing_age_days"] = (reference - df["listing_date"]).dt.days if len(df) else pd.Series(dtype=float)

    q1, q3 = df[LOG_TARGET].quantile([0.25, 0.75]) if len(df) else (np.nan, np.nan)
    fence = OUTLIER_IQR_FACTOR * (q3 - q1)
    df["price_outlier"] = (df[LOG_TARGET] < q1 - fence) | (df[LOG_TARGET] > q3 + fence)

    df = df.reset_index(drop=True)
    df.insert(0, "point_id", [f"P{i + 1:04d}" for i in range(len(df))])
    report.update(rows=len(df), shared_title=int(df["shared_title"].sum()),
                  price_outliers=int(df["price_outlier"].sum()),
                  approximate_location=int((df["location_precision"] == "approximate").sum()))
    return df, report


def location_features(lon, lat, distances: DistanceLayers, rasters: RasterLayers) -> pd.DataFrame:
    """x/y (EPSG:32636) + OSM distances + GEE buffer features for any WGS84 locations."""
    x, y = to_projected(lon, lat)
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    return pd.concat([pd.DataFrame({"x": x, "y": y}), distances.distances(x, y), rasters.sample(x, y)], axis=1)


def build(rows: list[dict], distances: DistanceLayers, rasters: RasterLayers):
    """-> (value_points GeoDataFrame in PROJECTED_CRS, regression DataFrame, private index, report)."""
    import geopandas as gpd

    df, report = clean_listings(rows)
    loc = location_features(df["longitude"].to_numpy(), df["latitude"].to_numpy(), distances, rasters)
    df = pd.concat([df, loc], axis=1)
    report["missing_raster_layers"] = rasters.missing
    report["empty_feature_columns"] = [c for c in FEATURES if c in df and df[c].isna().all()]

    points = gpd.GeoDataFrame(df[POINT_COLUMNS].copy(), geometry=gpd.points_from_xy(df["x"], df["y"]),
                              crs=PROJECTED_CRS)
    regression = df[REGRESSION_COLUMNS].copy()
    private = df[PRIVATE_INDEX_COLUMNS].copy()
    return points, regression, private, report


def spatial_autocorrelation(x, y, values, k: int = 8, permutations: int = 999, seed: int = 0):
    """Global Moran's I and LISA on `values` with row-standardised k-nearest-neighbour weights.

    Returns (summary dict, DataFrame[lisa_I, lisa_p, lisa_cluster]). Clusters: High-High, Low-Low,
    High-Low, Low-High where the two-sided local pseudo p-value < 0.05, else "Not significant".
    """
    from esda.moran import Moran, Moran_Local
    from libpysal.weights import KNN

    values = np.asarray(values, float)
    coords = np.column_stack([x, y])
    if len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("Moran's I needs at least 3 points with finite values.")
    k = min(k, len(values) - 1)
    w = KNN.from_array(coords, k=k)
    w.transform = "r"
    np.random.seed(seed)
    mi = Moran(values, w, permutations=permutations)
    lisa = Moran_Local(values, w, permutations=permutations, seed=seed, alternative="two-sided")
    labels = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
    cluster = np.where(lisa.p_sim < 0.05, [labels[q] for q in lisa.q], "Not significant")
    summary = {"variable": "log_unit_tl_m2", "weights": f"KNN k={k}, row-standardised", "n": len(values),
               "morans_I": float(mi.I), "expected_I": float(mi.EI), "z_sim": float(mi.z_sim),
               "p_sim": float(mi.p_sim), "permutations": permutations,
               "clusters": pd.Series(cluster).value_counts().to_dict()}
    return summary, pd.DataFrame({"lisa_I": lisa.Is, "lisa_p": lisa.p_sim, "lisa_cluster": cluster})
