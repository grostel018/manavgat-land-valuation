"""Save the other models of the comparison as ready-to-use files, so the app can switch between them.

    .venv\\Scripts\\python scripts/train_alternatives.py

The shipped model (models/valuation_model.joblib, LightGBM) is NOT changed: the data were frozen on 8 Dec and the
report's numbers come from it. This script only adds models/alternatives/<name>.joblib, one per other model, in the
same format, plus models/alternatives/index.json (name, file, how it was set up, scores per fold).

* Tuned models (Baseline, Ridge, Random Forest, XGBoost): tuned on all rows exactly as train_models.py tunes the
  best one (randomized search with spatial block CV). Their accuracy is the report's nested-CV accuracy, read from
  data/processed/cv_predictions.csv (out-of-fold predictions of the same run), so nothing is re-scored differently.
* Default-settings models (Gradient Boosting, Extra Trees, K-nearest neighbours, Decision tree): from the quick
  comparison; scored here with the same spatial folds and fitted on all rows.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from valuation.dataset import LOG_TARGET  # noqa: E402
from valuation.modelling import (BLOCK_M, block_ids, cross_validate, fit_final, make_bundle, metrics,  # noqa: E402
                                 model_specs, outer_folds, pipeline, quick_specs, training_frame, usable_features)

PROCESSED = ROOT / "data" / "processed"
SHIPPED = ROOT / "models" / "valuation_model.joblib"
OUT = ROOT / "models" / "alternatives"
TUNED = ["Random Forest", "XGBoost", "Ridge regression", "Baseline (mean)"]
DEFAULTS = ["Gradient Boosting", "Extra Trees", "K-nearest neighbours", "Decision tree"]


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_").replace("__", "_")


def fold_r2(y_log: np.ndarray, oof_log: np.ndarray, groups) -> list[float]:
    return [round(metrics(y_log[test], oof_log[test])["r2"], 4) for _, test in outer_folds(groups)]


def main() -> None:
    warnings.filterwarnings("ignore")
    shipped = joblib.load(SHIPPED)
    path = PROCESSED / "regression_dataset.csv"
    path = path if path.exists() else PROCESSED / "regression_dataset_public.csv"
    df, info = training_frame(pd.read_csv(path))
    numeric, categorical = usable_features(df)
    if numeric != shipped["numeric"] or categorical != shipped["categorical"]:
        sys.exit("The dataset's features differ from the shipped model's: rebuild with the frozen data first.")
    groups = block_ids(df.x, df.y, shipped.get("block_m", BLOCK_M))
    y = df[LOG_TARGET].to_numpy()
    cv = pd.read_csv(PROCESSED / "cv_predictions.csv").set_index("point_id")
    if list(cv.index) != list(df.point_id):
        sys.exit("cv_predictions.csv rows do not match the training rows: re-run train_models.py first.")
    OUT.mkdir(parents=True, exist_ok=True)

    entries = [{"name": shipped["model_name"], "file": None, "setup": "tuned (nested spatial CV)", "shipped": True,
                "r2": shipped["cv"]["r2"], "rmse_tl_m2": shipped["cv"]["rmse_tl_m2"],
                "fold_r2": fold_r2(y, np.log(cv[f"pred_{shipped['model_name']}"].to_numpy()), groups)}]
    for name in TUNED + DEFAULTS:
        t = time.time()
        if name in TUNED:
            spec = model_specs()[name]
            oof = np.log(cv[f"pred_{name}"].to_numpy())
            summary = {"model": name, **metrics(y, oof)}
            model, params = fit_final(spec, df, numeric, categorical, groups)
            setup = "tuned (nested spatial CV)"
        else:
            spec = quick_specs()[name]
            summary, oof = cross_validate(spec, df, numeric, categorical, groups, tune=False)
            model = pipeline(spec, numeric, categorical).fit(df[numeric + categorical], y)
            params, setup = {}, "default settings"
        folds = fold_r2(y, oof, groups)
        bundle = make_bundle(model, name, numeric, categorical, df, oof, summary, params)
        bundle.update(trained_on=date.today().isoformat(), training_info=info, block_m=shipped.get("block_m", BLOCK_M),
                      reference_parcel=dict(shipped["reference_parcel"]), setup=setup,
                      oof=pd.Series(np.exp(oof), index=df.point_id.astype(str).to_numpy()))
        file = f"{slug(name)}.joblib"
        joblib.dump(bundle, OUT / file)
        entries.append({"name": name, "file": file, "setup": setup, "shipped": False, "r2": summary["r2"],
                        "rmse_tl_m2": summary["rmse_tl_m2"], "fold_r2": folds})
        print(f"{name:<22} R² {summary['r2']:.3f}  RMSE {summary['rmse_tl_m2']:,.0f}  ({time.time() - t:.0f} s)")
    (OUT / "index.json").write_text(json.dumps({"made": date.today().isoformat(), "models": entries}, indent=2),
                                    encoding="utf-8")
    print(f"Saved {len(entries) - 1} models in {OUT}")


if __name__ == "__main__":
    main()
