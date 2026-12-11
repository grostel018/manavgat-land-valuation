"""Retrain the model with uploaded listings and feature data (brief: "retrain the model with the uploaded data,
run the prediction again and show the new results ... model accuracy before and after the update, with the model
version and date"), without Streamlit so it can be unit-tested.

Retrain = **refit with the tuned parameters** of the shipped model (nested tuning takes minutes, too long for
a web request; docs/PLAN.md, "Web app"). Before and after are scored the same way: spatial block CV with those
fixed parameters, on the shipped training rows (before) and on the shipped + uploaded rows (after), so the two
numbers differ only by the data.

Uploaded feature data (new parks, stations, roads ...) changes the distance features of every training listing
and grid cell near them. The new version stores them in `added_features`; grid.predict_cells and
valuer.value_locations apply them, so every page that uses the new version sees the new features too.

The shipped model's typical parcel (reference_parcel) is kept, so before / after maps value the same parcel.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from valuation.dataset import LOG_TARGET, TARGET, location_features
from valuation.features import ROOT, DistanceLayers, to_projected
from valuation.modelling import (BLOCK_M, SMALL_SHARE_M2, ModelSpec, block_ids, cross_validate, make_bundle,
                                 model_specs, pipeline, training_frame)
from valuation.rasters import RASTER_DIR, RasterLayers
from valuation.scenario import NewFeature, updated_distances, with_features
from valuation.valuer import PUBLIC_LISTING_COLUMNS

PUBLIC_REGRESSION_CSV = ROOT / "data" / "processed" / "regression_dataset_public.csv"
# Refit noise: the tree models sample rows and columns at random, so refitting the *same* data with another seed
# already moves a cell's value by several % (measured 9 Dec: 9 in 10 cells by over 1 %, 1 in 10 by over 10 %).
# Each version is also fitted with these seeds; comparing seed-matched fits (same seed before and after) and testing
# the change across the pairs separates what the new data changed from that random spread.
NOISE_SEEDS = (1, 2)


# ----------------------------------------------------------------------------- data
def base_training(path: Path = PUBLIC_REGRESSION_CSV) -> pd.DataFrame:
    """The shipped model's training rows (public copy of the regression dataset, same exclusions)."""
    df, _ = training_frame(pd.read_csv(path))
    return df


def upload_rows(accepted: pd.DataFrame, distances: DistanceLayers, today: date | None = None,
                raster_dir: Path = RASTER_DIR, start: int = 1) -> pd.DataFrame:
    """Accepted upload rows (upload.validate_listings) -> regression rows with every model feature.

    Location features come from the same code as the dataset build (OSM distances + GeoTIFF windows around the
    points only). `listing_age_days` is counted to the upload day, as the dataset counts it to the collection day.
    """
    today = today or date.today()
    lon, lat = accepted["longitude"].to_numpy(float), accepted["latitude"].to_numpy(float)
    x, y = to_projected(lon, lat)
    loc = location_features(lon, lat, distances, RasterLayers.around(x, y, raster_dir))
    out = pd.DataFrame({
        "point_id": [f"U{start + i:04d}" for i in range(len(accepted))],
        "latitude": lat, "longitude": lon,
        TARGET: accepted["unit_tl_m2"].to_numpy(float),
        "price_tl": accepted["price_tl"].to_numpy(float),
        "area_m2": accepted["area_m2"].to_numpy(float),
        "far": pd.to_numeric(accepted["far"], errors="coerce").to_numpy(float),
        "max_height_m": pd.to_numeric(accepted["max_height_m"], errors="coerce").to_numpy(float),
        "listing_age_days": [(today - date.fromisoformat(d)).days for d in accepted["listing_date"]],
        "listing_date": accepted["listing_date"].to_numpy(),
        "zoning": accepted["zoning"].to_numpy(), "title_deed": accepted["title_deed"].to_numpy(),
        "listed_by": accepted["listed_by"].to_numpy(), "neighbourhood": accepted["neighbourhood"].to_numpy(),
    })
    out[LOG_TARGET] = np.log(out[TARGET])
    out["log_area_m2"] = np.log(out["area_m2"])
    out["shared_title"] = out["title_deed"].eq("Shared Title")
    out["price_outlier"] = False
    out["location_precision"] = "uploaded"
    return pd.concat([out, loc.reset_index(drop=True)], axis=1)


# ----------------------------------------------------------------------------- model
def fixed_spec(bundle: dict) -> ModelSpec:
    """The bundle's model type with its tuned parameters fixed (no search)."""
    from valuation.modelling import quick_specs

    spec = {**quick_specs(), **model_specs()}[bundle["model_name"]]
    params = dict(bundle.get("params") or {})
    return ModelSpec(spec.name, lambda: spec.make().set_params(**params), scale=spec.scale, tree=spec.tree)


def evaluate(bundle: dict, df: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """Spatial block CV (fixed parameters) of the bundle's model on `df` -> (scores, out-of-fold log predictions)."""
    groups = block_ids(df["x"], df["y"], bundle.get("block_m", BLOCK_M))
    return cross_validate(fixed_spec(bundle), df, bundle["numeric"], bundle["categorical"], groups, tune=False)


def score_row(label: str, summary: dict, n: int) -> dict:
    return {"version": label, "rows": n, "r2": summary["r2"], "rmse_tl_m2": summary["rmse_tl_m2"],
            "mae_tl_m2": summary["mae_tl_m2"], "mape_pct": summary["mape_pct"], "r2_log": summary["r2_log"]}


def retrain(shipped: dict, base: pd.DataFrame, new_rows: pd.DataFrame, features: list[NewFeature] | None = None,
            version_no: int = 2, now: datetime | None = None, parent: dict | None = None) -> dict:
    """A new model version trained on the shipped rows + `new_rows`, with `features` added to the map.

    Returns the new bundle; `bundle["cv"]` holds the after-update CV scores and `bundle["oof"]` the out-of-fold
    TL/m² per point_id (the fair-price check of every listing, including the uploaded ones). `parent` is the version
    the visitor retrained from (shown in the model card); the training data is always version 1's + `new_rows`.
    Uploaded shared-title plots under SMALL_SHARE_M2 are left out of training, like the collected ones.
    """
    now = now or datetime.now()
    features = list(features or [])
    train = base.copy()
    n_uploaded = int(len(new_rows))
    if len(new_rows):
        shared = new_rows.get("shared_title", pd.Series(False, index=new_rows.index)).astype(bool)
        new_rows = new_rows[~(shared & (pd.to_numeric(new_rows["area_m2"], errors="coerce") < SMALL_SHARE_M2))]
    if len(new_rows):  # concat with an empty frame would turn the numeric columns into objects
        train = pd.concat([train, new_rows.reindex(columns=base.columns)], ignore_index=True)
    for c in [*shipped["numeric"], LOG_TARGET, "x", "y"]:
        train[c] = pd.to_numeric(train[c], errors="coerce")
    if features:
        train = updated_distances(train, features)
    for c in shipped["categorical"]:
        train[c] = train[c].where(train[c].isna(), train[c].astype(str).str.replace(r"\.0$", "", regex=True))
    summary, oof = evaluate(shipped, train)
    model = pipeline(fixed_spec(shipped), shipped["numeric"], shipped["categorical"]).fit(
        train[shipped["numeric"] + shipped["categorical"]], train[LOG_TARGET].to_numpy())
    noise_models = seed_fits(shipped, train)
    bundle = make_bundle(model, shipped["model_name"], shipped["numeric"], shipped["categorical"], train, oof,
                         summary, shipped.get("params", {}))
    bundle.update(
        reference_parcel=dict(shipped.get("reference_parcel", {})),
        block_m=shipped.get("block_m", BLOCK_M),
        trained_on=now.strftime("%Y-%m-%d %H:%M"),
        version_no=version_no,
        version=f"v{version_no} · {now:%Y-%m-%d %H:%M} · {len(train)} listings",
        # unique per retrain: app caches are shared by every visitor and keyed on the model (two visitors can make
        # the same "v2 · minute · rows" label)
        version_id=uuid.uuid4().hex,
        parent=version_label(parent or shipped),
        n_new=int(len(new_rows)),
        n_uploaded=n_uploaded,
        added_features=features,
        noise_models=noise_models,
        oof=pd.Series(np.exp(oof), index=train["point_id"].astype(str).to_numpy()),
        training_info={"rows_used": len(train), "uploaded_rows": n_uploaded,
                       "uploaded_rows_used": int(len(new_rows)),
                       "uploaded_features": len(features), "method": "refit with the tuned parameters"},
    )
    return bundle


def seed_fits(shipped: dict, train: pd.DataFrame) -> list:
    """The bundle's model refitted on `train` with each of NOISE_SEEDS (empty for models without randomness)."""
    out = []
    for seed in NOISE_SEEDS:
        alt = pipeline(fixed_spec(shipped), shipped["numeric"], shipped["categorical"])
        if "random_state" not in alt.named_steps["model"].get_params() or bundle_is_deterministic(alt):
            return []
        alt.set_params(model__random_state=seed)
        out.append(alt.fit(train[shipped["numeric"] + shipped["categorical"]], train[LOG_TARGET].to_numpy()))
    return out


def bundle_is_deterministic(pipe) -> bool:
    """True for models whose fit does not depend on the seed (linear models, a mean): no refit noise to measure."""
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import Ridge

    return isinstance(pipe.named_steps["model"], (DummyRegressor, Ridge))


T_CRIT_2DF = 4.303  # two-sided 95 % t value with 2 degrees of freedom (3 seed-matched pairs)


def seed_matched_change(before: list, after: list) -> tuple[np.ndarray, np.ndarray]:
    """Per cell, the % change between two versions averaged over seed-matched pairs (before_i, after_i fitted with
    the same seed), and its t statistic across the pairs. With one pair only, t is NaN."""
    d = np.log(np.vstack([np.asarray(a, float) / np.asarray(b, float) for b, a in zip(before, after)]))
    mean = d.mean(axis=0)
    if len(d) < 2:
        return (np.exp(mean) - 1.0) * 100.0, np.full(mean.shape, np.nan)
    se = d.std(axis=0, ddof=1) / np.sqrt(len(d))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, mean / se, np.where(mean != 0, np.inf, 0.0))
    return (np.exp(mean) - 1.0) * 100.0, t


def real_change(change_pct, t, reliable, min_pct: float = 1.0, t_crit: float = T_CRIT_2DF) -> np.ndarray:
    """Cells inside the training range whose change is at least min_pct and, when seed-matched pairs are
    available, significant (|t| > t_crit): larger than what refitting with another random seed does alone."""
    change, t = np.asarray(change_pct, float), np.asarray(t, float)
    significant = np.where(np.isnan(t), True, np.abs(t) > t_crit)
    return np.asarray(reliable, bool) & (np.abs(change) >= min_pct) & significant


def version_label(bundle: dict) -> str:
    """'v1 · 2026-12-08 · 292 listings' for the shipped model, the stored label for a retrained one."""
    return str(bundle.get("version") or f"v1 · {bundle.get('trained_on')} · {bundle.get('n_train')} listings")


# ----------------------------------------------------------------------------- what the app shows
def public_listings_for(bundle: dict, shipped_listings: pd.DataFrame, new_rows: pd.DataFrame) -> pd.DataFrame:
    """Public listing columns of the shipped + uploaded listings, with the new version's out-of-fold TL/m²."""
    new = new_rows.reindex(columns=PUBLIC_LISTING_COLUMNS).copy()
    new["listing_date"] = new_rows.get("listing_date")
    out = pd.concat([shipped_listings.reindex(columns=PUBLIC_LISTING_COLUMNS), new], ignore_index=True)
    oof = bundle.get("oof")
    out["oof_tl_m2"] = out["point_id"].astype(str).map(oof).astype(float) if oof is not None else np.nan
    return out


def distances_for(bundle: dict, distances: DistanceLayers) -> DistanceLayers:
    """The distance layers a bundle was trained with (the OSM layers + any uploaded features)."""
    feats = bundle.get("added_features") or []
    return with_features(distances, feats) if feats else distances


def features_table(features: list[NewFeature]) -> pd.DataFrame:
    return pd.DataFrame([{"Type": f.kind, "Points": len(f.coords),
                          "Latitude": f.coords[0][0], "Longitude": f.coords[0][1]} for f in features],
                        columns=["Type", "Points", "Latitude", "Longitude"])

