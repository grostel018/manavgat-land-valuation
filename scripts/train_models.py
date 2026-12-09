"""Train, compare and explain the land-value models (run after build_dataset.py).

    .venv\\Scripts\\python scripts/train_models.py

Steps
  1. Quick comparison: ~15 regressors with default settings under spatial block CV (like lazypredict).
  2. Main comparison: Baseline, Ridge, Random Forest, XGBoost, LightGBM with nested tuning
     (randomized search inside each spatial fold), scored by R² and RMSE in TL/m².
  3. The best model is tuned on all rows, saved, and explained with SHAP.

Outputs
  data/processed/quick_comparison.csv, model_comparison.csv, cv_predictions.csv, shap_importance.csv
  docs/model_results.md                  tables for the report
  docs/figures/shap_summary.png, shap_importance.png, observed_vs_predicted.png
  models/valuation_model.joblib          model + metadata used by predict_grid.py and the app
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from valuation.dataset import TARGET  # noqa: E402
from valuation.modelling import (  # noqa: E402
    BLOCK_M,
    N_INNER,
    N_ITER,
    block_ids,
    cross_validate,
    fit_final,
    make_bundle,
    model_specs,
    quick_specs,
    shap_importance,
    shap_values,
    training_frame,
    usable_features,
)

MODEL_PATH = ROOT / "models" / "valuation_model.joblib"
FMT = {"RMSE (TL/m²)": ",.0f", "MAE (TL/m²)": ",.0f", "MAPE (%)": ".1f"}


def md_table(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = [format(row[c], floatfmt.get(c, ".3f")) if isinstance(row[c], (float, np.floating)) else str(row[c])
                 for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparison_view(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).sort_values("r2", ascending=False, ignore_index=True)
    return pd.DataFrame({
        "Model": df.model, "R²": df.r2, "RMSE (TL/m²)": df.rmse_tl_m2, "MAE (TL/m²)": df.mae_tl_m2,
        "MAPE (%)": df.mape_pct, "R² (log)": df.r2_log,
        "R² per fold": [f"{m:.2f} ± {s:.2f}" for m, s in zip(df.r2_fold_mean, df.r2_fold_std)],
    })


def figures(fig_dir: Path, values, shown, feats, imp, observed, predicted, best_name, explain_name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    shap.summary_plot(values, shown, feature_names=feats, max_display=20, show=False)
    plt.title(f"SHAP values, {explain_name} (effect on log TL/m²)")
    plt.savefig(fig_dir / "shap_summary.png", dpi=200, bbox_inches="tight")
    plt.close("all")

    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(top.feature, top.mean_abs_shap, color="#2c7bb6")
    ax.set_xlabel("Mean |SHAP value| (log TL/m²)")
    ax.set_title(f"Feature importance, {explain_name}")
    fig.tight_layout()
    fig.savefig(fig_dir / "shap_importance.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(observed, predicted, s=14, alpha=0.7, color="#d7191c")
    lim = [min(observed.min(), predicted.min()) * 0.8, max(observed.max(), predicted.max()) * 1.2]
    ax.plot(lim, lim, color="#333", linewidth=1)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Observed TL/m²",
           ylabel="Predicted TL/m² (out-of-fold)", title=f"{best_name}, spatial block CV")
    fig.tight_layout()
    fig.savefig(fig_dir / "observed_vs_predicted.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regression", type=Path,
                    help="regression dataset (default: the private regression_dataset.csv, else the public copy "
                         "regression_dataset_public.csv, which has the same rows without İlan No)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--docs-dir", type=Path, default=ROOT / "docs")
    ap.add_argument("--model-path", type=Path, default=MODEL_PATH)
    ap.add_argument("--block-m", type=float, default=BLOCK_M, help=f"spatial CV block size (default {BLOCK_M:.0f} m)")
    ap.add_argument("--n-iter", type=int, default=N_ITER, help="randomized-search candidates per tuning")
    ap.add_argument("--drop-shared-title", action="store_true",
                    help="train on separate-title listings only (default: keep them, minus shares under 150 m²)")
    ap.add_argument("--drop-outliers", action="store_true", help="exclude flagged price outliers")
    ap.add_argument("--skip-quick", action="store_true", help="skip the many-model quick comparison")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    if args.block_m <= 0 or args.n_iter < 1:
        sys.exit("--block-m must be positive and --n-iter at least 1.")

    import joblib

    if args.regression is None:
        processed = ROOT / "data" / "processed"
        private, public = processed / "regression_dataset.csv", processed / "regression_dataset_public.csv"
        args.regression = private if private.exists() else public
    if not args.regression.exists():
        sys.exit(f"{args.regression} not found. Run scripts/build_dataset.py first.")
    df, info = training_frame(pd.read_csv(args.regression), drop_shared_title=args.drop_shared_title,
                              drop_outliers=args.drop_outliers)
    numeric, categorical = usable_features(df)
    groups = block_ids(df.x, df.y, args.block_m)
    info.update(features_used=len(numeric) + len(categorical), spatial_blocks=int(len(np.unique(groups))),
                block_m=args.block_m)
    print(f"Training rows: {len(df)}, features: {info['features_used']}, spatial blocks: {info['spatial_blocks']}")
    if info["spatial_blocks"] < 2 or len(df) < 10:
        sys.exit("Too few training rows or spatial blocks for spatial cross-validation (need >= 10 rows in >= 2 "
                 "blocks). Collect more listings or lower --block-m.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    quick = None
    if not args.skip_quick:
        rows = [cross_validate(spec, df, numeric, categorical, groups, tune=False)[0]
                for spec in quick_specs().values()]
        quick = comparison_view(rows)
        quick.to_csv(args.out_dir / "quick_comparison.csv", index=False)
        print("\nQuick comparison (default settings, spatial block CV):")
        print(quick[["Model", "R²", "RMSE (TL/m²)"]].to_string(index=False))

    print("\nMain comparison (nested tuning, spatial block CV):")
    specs = model_specs()
    rows, oof = [], {}
    for name, spec in specs.items():
        t = time.time()
        summary, oof[name] = cross_validate(spec, df, numeric, categorical, groups, tune=True, n_iter=args.n_iter)
        rows.append(summary)
        print(f"  {name:<18} R² {summary['r2']:.3f}  RMSE {summary['rmse_tl_m2']:,.0f} TL/m²  ({time.time() - t:.0f}s)")
    main_cmp = comparison_view(rows)
    main_cmp.to_csv(args.out_dir / "model_comparison.csv", index=False)
    cv_pred = pd.DataFrame({"point_id": df.point_id, "observed_tl_m2": df[TARGET]})
    for name, pred in oof.items():
        cv_pred[f"pred_{name}"] = np.exp(pred).round(2)
    cv_pred.to_csv(args.out_dir / "cv_predictions.csv", index=False)

    ranked = [r for r in sorted(rows, key=lambda r: -r["r2"]) if r["model"] != "Baseline (mean)"]
    best = ranked[0]["model"]
    explain = best if specs[best].tree else next(r["model"] for r in ranked if specs[r["model"]].tree)
    print(f"\nBest model: {best}. Tuning it on all rows ...")
    model, params = fit_final(specs[best], df, numeric, categorical, groups, n_iter=args.n_iter)
    bundle = make_bundle(model, best, numeric, categorical, df, oof[best], ranked[0], params)
    bundle.update(trained_on=date.today().isoformat(), training_info=info, block_m=args.block_m)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_path)

    shap_model = model if explain == best else fit_final(specs[explain], df, numeric, categorical, groups,
                                                         n_iter=args.n_iter)[0]
    values, shown, feats = shap_values(shap_model, df[numeric + categorical], numeric, categorical)
    imp = shap_importance(values, feats)
    imp.to_csv(args.out_dir / "shap_importance.csv", index=False)
    figures(args.docs_dir / "figures", values, shown, feats, imp, df[TARGET].to_numpy(), np.exp(oof[best]),
            best, explain)

    lines = [
        "# Model results", "",
        f"Generated by `scripts/train_models.py` on {date.today().isoformat()}. Target: log({TARGET}); "
        "scores are on the TL/m² scale unless marked (log).", "",
        f"* Training rows: {info['rows_used']} of {info['rows_in']} "
        f"(excluded: {info.get('excluded_shared_title', 0)} shared-title, "
        f"{info.get('excluded_small_shares', 0)} shared plots under 150 m², "
        f"{info.get('excluded_price_outliers', 0)} price outliers).",
        f"* Features used: {info['features_used']} ({', '.join(numeric + categorical)}).",
        f"* Validation: spatial block cross-validation with {args.block_m / 1000:g} km blocks "
        f"({info['spatial_blocks']} blocks) and {ranked[0]['folds']} outer folds. Tuning: randomized search "
        f"({args.n_iter} candidates) with an up-to-{N_INNER}-fold spatial CV inside each outer training set (nested), "
        "so test blocks never influence tuning.",
        "", "## Main comparison (tuned models)", "", md_table(main_cmp, FMT), "",
        f"**Best model: {best}.** Final hyper-parameters (tuned on all rows): `{json.dumps(params)}`.", "",
    ]
    if quick is not None:
        lines += ["## Quick comparison (default settings, same spatial CV)", "", md_table(quick, FMT), ""]
    lines += [f"## SHAP feature importance ({explain})", "", md_table(imp.head(15), {"mean_abs_shap": ".4f"}), "",
              "![SHAP summary](figures/shap_summary.png)", "",
              "![Observed vs predicted](figures/observed_vs_predicted.png)", ""]
    (args.docs_dir / "model_results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {args.model_path}, comparison tables and figures. Report tables: {args.docs_dir / 'model_results.md'}")


if __name__ == "__main__":
    main()
