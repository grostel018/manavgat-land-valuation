"""Extra analyses behind docs/GUIDE.pdf (the plain-language report). Reads the frozen dataset and the saved
model; changes neither. Results go to data/processed/guide_analysis.json (git-ignored).

    .venv\\Scripts\\python scripts/guide_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.model_selection import KFold  # noqa: E402

from valuation.dataset import LOG_TARGET, TARGET  # noqa: E402
from valuation.features import DISTANCE_COLUMNS  # noqa: E402
from valuation.modelling import (block_ids, cross_validate, metrics, outer_folds, pipeline,  # noqa: E402
                                 shap_values, training_frame, usable_features)
from valuation.retrain import fixed_spec  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "guide_analysis.json"

GROUPS = {
    "Parcel details (from the ad)": ["area_m2", "log_area_m2", "far", "max_height_m", "listing_age_days", "zoning",
                                     "title_deed", "listed_by"],
    "Distances (OpenStreetMap)": list(DISTANCE_COLUMNS),
    "Night lights": ["night_lights"],
    "Built-up and land cover": ["built_share", "built_change", "land_cover", "lc_built_share",
                                "lc_vegetation_share", "lc_cropland_share"],
    "Terrain": ["elevation_m", "slope_deg", "northness", "eastness", "tpi_m", "roughness_m"],
    "Optical indices (Sentinel-2)": ["ndvi", "ndbi", "mndwi", "ndmi", "savi", "evi", "bsi"],
    "Radar (Sentinel-1)": ["s1_vv_db", "s1_vh_db", "s1_vv_vh_ratio_db"],
}


def main() -> None:
    bundle = joblib.load(ROOT / "models" / "valuation_model.joblib")
    df, info = training_frame(pd.read_csv(PROCESSED / "regression_dataset_public.csv"))
    numeric, categorical = usable_features(df)
    groups = block_ids(df.x, df.y)
    spec = fixed_spec(bundle)
    y = df[LOG_TARGET].to_numpy()
    res: dict = {"info": info, "params": bundle["params"], "cv": bundle["cv"],
                 "q10": bundle["log_residual_q10"], "q90": bundle["log_residual_q90"],
                 "reference_parcel": bundle["reference_parcel"]}

    def score(num, cat, folds=None):
        if folds is None:
            s, _ = cross_validate(spec, df, num, cat, groups, tune=False)
            return {"r2": s["r2"], "rmse": s["rmse_tl_m2"], "mae": s["mae_tl_m2"], "r2_log": s["r2_log"]}
        oof = np.full(len(df), np.nan)
        for tr, te in folds:
            m = pipeline(spec, num, cat).fit(df[num + cat].iloc[tr], y[tr])
            oof[te] = m.predict(df[num + cat].iloc[te])
        s = metrics(y, oof)
        return {"r2": s["r2"], "rmse": s["rmse_tl_m2"], "mae": s["mae_tl_m2"], "r2_log": s["r2_log"]}

    # 1. what happens when information is removed (same folds, same fixed parameters)
    res["all_features"] = score(numeric, categorical)
    res["without_group"], res["only_group"] = {}, {}
    for name, cols in GROUPS.items():
        res["without_group"][name] = score([c for c in numeric if c not in cols],
                                           [c for c in categorical if c not in cols])
        res["only_group"][name] = score([c for c in numeric if c in cols], [c for c in categorical if c in cols])
    # 2. random folds against spatial folds
    res["random_cv"] = score(numeric, categorical, list(KFold(5, shuffle=True, random_state=42).split(df)))
    # 3. learning curve: train on a share of each training fold, test on the same held-out blocks
    folds = outer_folds(groups)
    rng = np.random.default_rng(0)
    res["learning_curve"] = []
    for share in (0.2, 0.4, 0.6, 0.8, 1.0):
        runs = []
        for _ in range(1 if share == 1.0 else 5):
            sub = [(rng.choice(tr, int(round(len(tr) * share)), replace=False), te) for tr, te in folds]
            runs.append(score(numeric, categorical, sub))
        res["learning_curve"].append({"share": share, "n": int(round(len(df) * 0.8 * share)),
                                      "r2": float(np.mean([r["r2"] for r in runs])),
                                      "r2_log": float(np.mean([r["r2_log"] for r in runs])),
                                      "mae": float(np.mean([r["mae"] for r in runs]))})
    # 4. per fold scores of the tuned models, and how sure the ranking is (resampling whole blocks)
    oof = pd.read_csv(PROCESSED / "cv_predictions.csv")
    assert list(oof.point_id) == list(df.point_id)
    models = [c.removeprefix("pred_") for c in oof.columns if c.startswith("pred_")]
    res["per_fold"] = {m: [metrics(y[te], np.log(oof[f"pred_{m}"].to_numpy()[te]))["r2"] for _, te in folds]
                       for m in models}
    res["fold_sizes"] = [int(len(te)) for _, te in folds]
    blocks = np.unique(groups)
    members = [np.flatnonzero(groups == b) for b in blocks]
    t = df[TARGET].to_numpy()
    err = {m: (oof[f"pred_{m}"].to_numpy() - t) for m in models}
    diffs = {m: [] for m in ("Random Forest", "XGBoost")}
    for _ in range(4000):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(blocks), len(blocks))])
        base = np.sqrt(np.mean(err["LightGBM"][idx] ** 2))
        for m in diffs:
            diffs[m].append(np.sqrt(np.mean(err[m][idx] ** 2)) - base)
    res["bootstrap_rmse_gap"] = {
        m: {"gap": float(np.sqrt(np.mean(err[m] ** 2)) - np.sqrt(np.mean(err["LightGBM"] ** 2))),
            "low": float(np.percentile(d, 2.5)), "high": float(np.percentile(d, 97.5)),
            "share_lightgbm_better": float(np.mean(np.array(d) > 0))} for m, d in diffs.items()}
    res["share_sq_error_top5"] = {m: float(np.sort(e ** 2)[-5:].sum() / (e ** 2).sum()) for m, e in err.items()}
    res["largest_error"] = {m: float(np.abs(e).max()) for m, e in err.items()}
    # 5. error of LightGBM by price band
    q = pd.qcut(t, 4, labels=False)
    res["bands"] = [{"low": float(t[q == i].min()), "high": float(t[q == i].max()), "n": int((q == i).sum()),
                     "mae": float(np.mean(np.abs(err["LightGBM"][q == i]))),
                     "median_pct": float(np.median(np.abs(err["LightGBM"][q == i]) / t[q == i]) * 100),
                     "mean_signed_log": float(np.mean(np.log(oof["pred_LightGBM"].to_numpy()[q == i]) - y[q == i]))}
                    for i in range(4)]
    res["median_abs_pct"] = float(np.median(np.abs(err["LightGBM"]) / t) * 100)
    resid = y - np.log(oof["pred_LightGBM"].to_numpy())
    res["range80_coverage"] = float(np.mean((resid >= bundle["log_residual_q10"]) &
                                            (resid <= bundle["log_residual_q90"])))
    # 6. SHAP of the shipped model: single features and whole groups
    values, shown, feats = shap_values(bundle["model"], df[numeric + categorical], numeric, categorical)
    total = np.abs(values).mean(axis=0).sum()
    res["shap"] = {f: float(np.abs(values[:, i]).mean()) for i, f in enumerate(feats)}
    res["shap_groups"] = {g: float(np.abs(values[:, [feats.index(c) for c in cols if c in feats]]
                                          .sum(axis=1)).mean()) for g, cols in GROUPS.items()}
    res["shap_share_night"] = float(res["shap"]["night_lights"] / total)
    # 7. correlations, missing values, counts
    num_df = df[numeric]
    res["spearman_price"] = num_df.corrwith(df[LOG_TARGET], method="spearman").to_dict()
    res["spearman_night"] = num_df.corrwith(df["night_lights"], method="spearman").to_dict()
    res["missing"] = {c: int(df[c].isna().sum()) for c in numeric + categorical if df[c].isna().any()}
    res["price"] = {"min": float(t.min()), "max": float(t.max()), "median": float(np.median(t)),
                    "mean": float(t.mean()), "skew": float(pd.Series(t).skew()),
                    "skew_log": float(pd.Series(y).skew())}
    allrows = pd.read_csv(PROCESSED / "regression_dataset_public.csv")
    res["price_all"] = {"n": len(allrows), "min": float(allrows[TARGET].min()), "max": float(allrows[TARGET].max()),
                        "median": float(allrows[TARGET].median())}
    res["zoning_all"] = allrows.zoning.value_counts().to_dict()
    res["night_quartiles"] = [float(v) for v in df.groupby(pd.qcut(df.night_lights, 4))[TARGET].median()]
    res["night_edges"] = [float(v) for v in df.night_lights.quantile([0, .25, .5, .75, 1])]
    res["n_blocks"] = int(len(blocks))
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
