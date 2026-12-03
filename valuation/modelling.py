"""Model training and evaluation for unit land price (TL/m²).

* Target: log(unit_tl_m2). Prices are skewed, so the models learn the log and predictions are turned
  back with exp() (a median-type estimate). Metrics are reported in TL/m² and on the log scale.
* Spatial block cross-validation: points are grouped into BLOCK_M x BLOCK_M squares and whole blocks
  are held out, so a test point never has a near-identical neighbour in training (random splits
  overstate accuracy when prices are spatially clustered, see Moran's I).
* Nested tuning: inside every outer fold, hyper-parameters are tuned by a randomized search with an
  inner spatial block CV on the training part only. The outer scores are therefore honest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from valuation.dataset import AD_CATEGORICAL, FEATURES, LOG_TARGET, TARGET
from valuation.features import DISTANCE_COLUMNS

BLOCK_M = 2000.0
N_OUTER, N_INNER, N_ITER = 5, 3, 25
SEED = 42
CATEGORICAL = [*AD_CATEGORICAL, "land_cover"]  # land cover is a class code, not a number
EXTRAPOLATION_MARGIN = 0.10
SMALL_SHARE_M2 = 150.0  # shared-title plots below this are shares of a bigger parcel: left out of training


# ----------------------------------------------------------------------------- data
def training_frame(regression: pd.DataFrame, drop_shared_title: bool = False, drop_outliers: bool = False,
                   min_share_m2: float = SMALL_SHARE_M2):
    """Rows used for training, plus a note of what was excluded and why.

    Shared-title listings are kept by default (title deed is a model feature): on the 160 listings of 4 Dec they
    improved spatial-CV accuracy on separate-title parcels. Only tiny shares (< min_share_m2) are dropped: their
    price per m² is that of a fraction of a bigger parcel (about 10x the others) and it broke the linear models.
    """
    df = regression.copy()
    for col in ("shared_title", "price_outlier"):
        df[col] = df[col].astype(str).str.lower().isin(["true", "1"])
    info = {"rows_in": len(df)}
    if drop_shared_title:
        info["excluded_shared_title"] = int(df.shared_title.sum())
        df = df[~df.shared_title]
    elif min_share_m2:
        small = df.shared_title & (df["area_m2"] < min_share_m2)
        info["excluded_small_shares"] = int(small.sum())
        df = df[~small]
    if drop_outliers:
        info["excluded_price_outliers"] = int(df.price_outlier.sum())
        df = df[~df.price_outlier]
    info["rows_used"] = len(df)
    for c in CATEGORICAL:
        if c in df:
            df[c] = df[c].where(df[c].isna(), df[c].astype(str).str.replace(r"\.0$", "", regex=True))
    return df.reset_index(drop=True), info


def usable_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(numeric, categorical) features that have at least one value (GEE layers not downloaded yet drop out)."""
    present = [c for c in FEATURES if c in df.columns and df[c].notna().any()]
    return [c for c in present if c not in CATEGORICAL], [c for c in present if c in CATEGORICAL]


def block_ids(x, y, block_m: float = BLOCK_M) -> np.ndarray:
    """Id of the block_m square each point falls in."""
    bx = np.floor(np.asarray(x, float) / block_m).astype(np.int64)
    by = np.floor(np.asarray(y, float) / block_m).astype(np.int64)
    return bx * 1_000_000 + by


# ----------------------------------------------------------------------------- models
def preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3,
                                             sparse_output=False))])
    return ColumnTransformer([("num", Pipeline(num_steps), numeric), ("cat", cat, categorical)],
                             verbose_feature_names_out=False)


@dataclass
class ModelSpec:
    name: str
    make: Callable
    params: dict = field(default_factory=dict)  # randomized-search distributions (without the model__ prefix)
    scale: bool = False
    tree: bool = False


def model_specs(seed: int = SEED) -> dict[str, ModelSpec]:
    """The tuned models compared in the report (brief: at least 3 ML models)."""
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor

    specs = [
        ModelSpec("Baseline (mean)", lambda: DummyRegressor(strategy="mean")),
        ModelSpec("Ridge regression", lambda: Ridge(), {"alpha": loguniform(1e-2, 1e3)}, scale=True),
        ModelSpec("Random Forest", lambda: RandomForestRegressor(n_estimators=500, random_state=seed, n_jobs=-1),
                  {"max_depth": [None, 6, 10, 16], "min_samples_leaf": randint(1, 10),
                   "max_features": [0.3, 0.5, 0.7, 1.0]}, tree=True),
        ModelSpec("XGBoost", lambda: XGBRegressor(n_estimators=400, random_state=seed, n_jobs=-1, verbosity=0),
                  {"learning_rate": loguniform(0.01, 0.2), "max_depth": randint(2, 7),
                   "min_child_weight": randint(1, 10), "subsample": uniform(0.6, 0.4),
                   "colsample_bytree": uniform(0.4, 0.6), "reg_lambda": loguniform(0.1, 20),
                   "n_estimators": randint(150, 800)}, tree=True),
        ModelSpec("LightGBM", lambda: LGBMRegressor(n_estimators=400, random_state=seed, n_jobs=-1, verbose=-1),
                  {"learning_rate": loguniform(0.01, 0.2), "num_leaves": randint(4, 32),
                   "min_child_samples": randint(5, 30), "subsample": uniform(0.6, 0.4), "subsample_freq": [1],
                   "colsample_bytree": uniform(0.4, 0.6), "reg_lambda": loguniform(0.1, 20),
                   "n_estimators": randint(150, 800)}, tree=True),
    ]
    return {s.name: s for s in specs}


def quick_specs(seed: int = SEED) -> dict[str, ModelSpec]:
    """Many regressors with default settings for a broad first comparison (like lazypredict, but spatial CV)."""
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                                  HistGradientBoostingRegressor, RandomForestRegressor)
    from sklearn.linear_model import ElasticNet, Lasso, LinearRegression
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor
    from xgboost import XGBRegressor

    makers = {
        "Baseline (mean)": (DummyRegressor, False),
        "Linear regression": (LinearRegression, True),
        "Ridge": (Ridge, True),
        "Lasso": (lambda: Lasso(alpha=0.01, max_iter=20_000), True),
        "ElasticNet": (lambda: ElasticNet(alpha=0.01, max_iter=20_000), True),
        "K-nearest neighbours": (KNeighborsRegressor, True),
        "Support vector regression": (SVR, True),
        "Decision tree": (lambda: DecisionTreeRegressor(random_state=seed), False),
        "Random Forest": (lambda: RandomForestRegressor(random_state=seed, n_jobs=-1), False),
        "Extra Trees": (lambda: ExtraTreesRegressor(random_state=seed, n_jobs=-1), False),
        "Gradient Boosting": (lambda: GradientBoostingRegressor(random_state=seed), False),
        "Hist Gradient Boosting": (lambda: HistGradientBoostingRegressor(random_state=seed), False),
        "AdaBoost": (lambda: AdaBoostRegressor(random_state=seed), False),
        "XGBoost": (lambda: XGBRegressor(random_state=seed, n_jobs=-1, verbosity=0), False),
        "LightGBM": (lambda: LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1), False),
    }
    return {name: ModelSpec(name, make, scale=scale) for name, (make, scale) in makers.items()}


def pipeline(spec: ModelSpec, numeric, categorical) -> Pipeline:
    return Pipeline([("prep", preprocessor(numeric, categorical, spec.scale)), ("model", spec.make())])


# ----------------------------------------------------------------------------- evaluation
def metrics(y_log_true, y_log_pred) -> dict:
    """R² and RMSE on the TL/m² scale (what the brief asks for) plus log-scale scores."""
    t, p = np.exp(np.asarray(y_log_true)), np.exp(np.asarray(y_log_pred))
    return {"r2": r2_score(t, p), "rmse_tl_m2": math.sqrt(mean_squared_error(t, p)),
            "mae_tl_m2": mean_absolute_error(t, p), "mape_pct": float(np.mean(np.abs(p - t) / t) * 100),
            "r2_log": r2_score(y_log_true, y_log_pred),
            "rmse_log": math.sqrt(mean_squared_error(y_log_true, y_log_pred))}


def outer_folds(groups, n_folds: int = N_OUTER, seed: int = SEED):
    n = min(n_folds, len(np.unique(groups)))
    if n < 2:
        raise ValueError("Spatial cross-validation needs points in at least 2 blocks. Collect more spread-out "
                         "listings or use a smaller --block-m.")
    return list(GroupKFold(n_splits=n, shuffle=True, random_state=seed).split(np.zeros(len(groups)), groups=groups))


def _tuned(spec, numeric, categorical, X, y, groups, n_inner, n_iter, seed):
    pipe = pipeline(spec, numeric, categorical)
    n_inner = min(n_inner, len(np.unique(groups)))
    if not spec.params or n_inner < 2:
        return pipe.fit(X, y), {}
    search = RandomizedSearchCV(
        pipe, {f"model__{k}": v for k, v in spec.params.items()}, n_iter=n_iter,
        cv=GroupKFold(n_splits=n_inner, shuffle=True, random_state=seed), scoring="neg_root_mean_squared_error",
        random_state=seed, n_jobs=1, refit=True)
    search.fit(X, y, groups=groups)
    params = {k.removeprefix("model__"): (v.item() if hasattr(v, "item") else v)
              for k, v in search.best_params_.items()}
    return search.best_estimator_, params


def cross_validate(spec: ModelSpec, df: pd.DataFrame, numeric, categorical, groups, tune: bool = True,
                   n_outer: int = N_OUTER, n_inner: int = N_INNER, n_iter: int = N_ITER, seed: int = SEED):
    """Spatial block CV (nested tuning when tune=True). -> (summary dict, out-of-fold log predictions)."""
    X, y = df[numeric + categorical], df[LOG_TARGET].to_numpy()
    groups = np.asarray(groups)
    oof = np.full(len(df), np.nan)
    fold_scores = []
    for train, test in outer_folds(groups, n_outer, seed):
        if tune:
            model, _ = _tuned(spec, numeric, categorical, X.iloc[train], y[train], groups[train], n_inner, n_iter,
                              seed)
        else:
            model = pipeline(spec, numeric, categorical).fit(X.iloc[train], y[train])
        oof[test] = model.predict(X.iloc[test])
        fold_scores.append(metrics(y[test], oof[test]))
    folds = pd.DataFrame(fold_scores)
    summary = {"model": spec.name, **metrics(y, oof),
               "r2_fold_mean": folds.r2.mean(), "r2_fold_std": folds.r2.std(ddof=0),
               "rmse_fold_mean": folds.rmse_tl_m2.mean(), "rmse_fold_std": folds.rmse_tl_m2.std(ddof=0),
               "folds": len(folds)}
    return summary, oof


def fit_final(spec: ModelSpec, df, numeric, categorical, groups, n_inner=N_INNER, n_iter=N_ITER, seed=SEED):
    """Tune on all rows (spatial CV) and refit -> (pipeline, best params)."""
    return _tuned(spec, numeric, categorical, df[numeric + categorical], df[LOG_TARGET].to_numpy(),
                  np.asarray(groups), n_inner, n_iter, seed)


# ----------------------------------------------------------------------------- explanation
def shap_values(model: Pipeline, X: pd.DataFrame, numeric, categorical):
    """SHAP values of a tree pipeline, with one-hot columns summed back to their original feature.

    -> (values array n x features, feature-value frame for colouring, feature names). Units: log TL/m².
    """
    import shap

    prep, est = model.named_steps["prep"], model.named_steps["model"]
    Xt = prep.transform(X)
    names = list(prep.get_feature_names_out())
    sv = np.asarray(shap.TreeExplainer(est).shap_values(Xt))
    out, display = {}, {}
    for f in numeric:
        out[f] = sv[:, names.index(f)]
        display[f] = X[f].to_numpy(dtype=float)
    for f in categorical:
        idx = [i for i, n in enumerate(names) if n.startswith(f"{f}_")]
        out[f] = sv[:, idx].sum(axis=1) if idx else np.zeros(len(X))
        display[f] = pd.factorize(X[f].astype(str))[0].astype(float)  # colour by category code
    feats = list(out)
    return np.column_stack([out[f] for f in feats]), pd.DataFrame(display)[feats], feats


def shap_importance(values: np.ndarray, feats: list[str]) -> pd.DataFrame:
    imp = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(values).mean(axis=0)})
    return imp.sort_values("mean_abs_shap", ascending=False, ignore_index=True)


# ----------------------------------------------------------------------------- saved model bundle
def reference_parcel(df: pd.DataFrame, numeric, categorical) -> dict:
    """A typical parcel (medians / most common values) used for the prediction grid and app defaults."""
    ref = {}
    for c in ("area_m2", "far", "max_height_m"):
        if c in numeric:
            ref[c] = float(df[c].median())
    if "log_area_m2" in numeric:  # the same parcel: log of the median area (median of logs differs for even n)
        ref["log_area_m2"] = (float(np.log(df["area_m2"].median())) if "area_m2" in df
                              else float(df["log_area_m2"].median()))
    if "listing_age_days" in numeric:
        ref["listing_age_days"] = 0.0
    for c in AD_CATEGORICAL:
        if c in categorical:
            values = df[c].dropna().astype(str)
            ref[c] = "Separate Title" if c == "title_deed" and "Separate Title" in set(values) else values.mode().iloc[0]
    return ref


def make_bundle(model, spec_name, numeric, categorical, df, oof_log, cv_summary, params) -> dict:
    resid = df[LOG_TARGET].to_numpy() - oof_log
    return {
        "model": model, "model_name": spec_name, "numeric": numeric, "categorical": categorical,
        "target": f"log({TARGET})", "params": params, "cv": cv_summary, "n_train": len(df),
        # 80 % range from out-of-fold residuals, used by the prediction grid and the app's fair-price check
        "log_residual_q10": float(np.nanquantile(resid, 0.10)), "log_residual_q90": float(np.nanquantile(resid, 0.90)),
        "reference_parcel": reference_parcel(df, numeric, categorical),
        # furthest distance to each feature seen in training (+ margin); beyond it the model extrapolates
        "max_distances": {c: float(df[c].max()) * (1 + EXTRAPOLATION_MARGIN) for c in numeric
                          if c in DISTANCE_COLUMNS and df[c].notna().any()},
        "categories": {c: sorted(df[c].dropna().astype(str).unique()) for c in categorical},
    }


def predict_unit_price(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Predicted TL/m² with an 80 % range for rows holding the bundle's feature columns.

    `extrapolated` is True where the location is further from some feature (coast, town centre, road ...)
    than any training listing, plus a 10 % margin, e.g. far inland: treat that value as unreliable.
    """
    X = frame.reindex(columns=bundle["numeric"] + bundle["categorical"])
    for c in bundle["categorical"]:
        X[c] = X[c].where(X[c].isna(), X[c].astype(str).str.replace(r"\.0$", "", regex=True))
    log_pred = bundle["model"].predict(X)
    outside = np.zeros(len(X), bool)
    for c, limit in bundle.get("max_distances", {}).items():
        outside |= X[c].to_numpy(dtype=float) > limit
    return pd.DataFrame({"pred_tl_m2": np.exp(log_pred),
                         "low_tl_m2": np.exp(log_pred + bundle["log_residual_q10"]),
                         "high_tl_m2": np.exp(log_pred + bundle["log_residual_q90"]),
                         "extrapolated": outside}, index=frame.index)
