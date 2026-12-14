"""Write notebooks/01_pipeline_overview.ipynb from the cells below, then run it so the saved file shows its outputs.

    .venv\\Scripts\\python notebooks/build_notebook.py            # write and run (about 1 minute)
    .venv\\Scripts\\python notebooks/build_notebook.py --no-run   # write only

The notebook is kept as source here so its text can be reviewed and changed like code. Edit the cells in this
file, not in Jupyter, or the next build overwrites the change.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "01_pipeline_overview.ipynb"

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("md", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


# =============================================================================================== introduction
md("""
# A GIS and ML-Based Land Parcel Valuation System for Decision Support: Manavgat, Antalya

**Course:** CME434 Geographic Information Systems, Karabük University\\
**Group:** Rostel Ebele GENI NDOUDI (2210213601), Benicha Divine MANTSANGA MOUNTSO (2210213528)\\
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

This notebook walks through the results of the pipeline, step by step, in the order of the brief. It reads the
files that the scripts write, and section 6 lets you **check the model comparison yourself**: it recomputes every
score from the saved predictions, and can retrain every model from scratch.

| Step | Script | Outputs used here |
|---|---|---|
| Listings, features, Moran's I | `scripts/build_dataset.py` | `data/processed/value_points.csv`, `regression_dataset.csv`, `spatial_autocorrelation.json` |
| Models | `scripts/train_models.py` | `data/processed/model_comparison.csv`, `cv_predictions.csv`, `shap_importance.csv`, `models/valuation_model.joblib` |
| Other models for the comparison | `scripts/train_alternatives.py` | `models/alternatives/*.joblib` |
| Land value map | `scripts/predict_grid.py` | `data/processed/prediction_grid.tif`, `prediction_grid_zoning.tif` |

Only public columns are used: no listing numbers or URLs. The plain-language explanation of every method and
formula is [docs/GUIDE.pdf](../docs/GUIDE.pdf); the numbers here are the same.

To run it: `.venv\\Scripts\\python -m pip install notebook`, then `.venv\\Scripts\\python -m notebook`, or open
the file in VS Code with the `.venv` interpreter. Running all cells takes about a minute.

> The results are guidance only. They are not an official appraisal by a licensed valuation expert.
""")

code("""
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
PROCESSED, FIGURES, MODELS = ROOT / "data" / "processed", ROOT / "docs" / "figures", ROOT / "models"
pd.set_option("display.float_format", "{:,.3f}".format)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
""")

# =============================================================================================== 1-2
md("""
## 1. Study area

Manavgat ilçe (Antalya): coast, the Manavgat river and a mix of tourism, residential and agricultural land,
about 2,300 km². The Sentinel-2 true-colour image below was made in Google Earth Engine
(`scripts/gee_export.py rgb`); its date (8 November 2026) is in the file name and on the figure.

<img src="../docs/figures/sentinel2_rgb_2026-11-08.png" width="650" alt="Sentinel-2 RGB of Manavgat, 8 November 2026">
""")

md("""
## 2. Listings ("Satılık Arsa", collected by hand)

Each listing was read in a normal browser and typed into our own entry form (`collector/`), with the parcel's
location taken from the listing's map. No scraping tool was used, and no seller names or phone numbers were
recorded. The label is `unit_tl_m2` = price / m².
""")

code("""
points = pd.read_csv(PROCESSED / "value_points.csv")
report = json.loads((PROCESSED / "build_report.json").read_text(encoding="utf-8"))
print(f"{len(points)} listings, collected {report['collection_period']} (built {report['built_on']})")
print("Location from the map:", points["location_precision"].value_counts().to_dict())
print(f"Unit price: min {points.unit_tl_m2.min():,.0f}, median {points.unit_tl_m2.median():,.0f}, "
      f"max {points.unit_tl_m2.max():,.0f} TL/m²")
by_zoning = (points.groupby("zoning")["unit_tl_m2"].agg(listings="size", median_tl_m2="median")
             .sort_values("listings", ascending=False))
by_zoning.style.format({"median_tl_m2": "{:,.0f}"})
""")

code("""
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
a.hist(np.log10(points["unit_tl_m2"]), bins=30, color="#1A6FC4")
a.set(xlabel="log10 unit price (TL/m²)", ylabel="listings", title="Unit prices are skewed: the models use ln")
b.hist(np.log10(points["area_m2"]), bins=30, color="#3BB2A5")
b.set(xlabel="log10 area (m²)", title="Parcel areas")
plt.tight_layout()
""")

code("""
district = gpd.read_file(ROOT / "data" / "boundary" / "manavgat.geojson").to_crs(4326)
gdf = gpd.GeoDataFrame(points, geometry=gpd.points_from_xy(points.longitude, points.latitude), crs=4326)
edges = np.quantile(gdf["unit_tl_m2"], [0, 0.2, 0.4, 0.6, 0.8, 1])
gdf["price_class"] = pd.cut(gdf["unit_tl_m2"], edges, include_lowest=True, labels=False)
ax = district.boundary.plot(color="#2A2F36", linewidth=0.8, figsize=(7, 7))
gdf.plot(ax=ax, column="price_class", cmap="YlOrRd", markersize=14, edgecolor="#555", linewidth=0.3)
labels = [f"{edges[i]:,.0f} – {edges[i + 1]:,.0f}" for i in range(5)]
handles = [plt.Line2D([], [], marker="o", ls="", markersize=7, markeredgecolor="#555",
                      markerfacecolor=plt.cm.YlOrRd(i / 4)) for i in range(5)]
ax.legend(handles, labels, title="TL/m² (quintiles)", loc="lower left", fontsize=8)
ax.set_title("Listing points by unit price"); ax.set_axis_off()
""")

# =============================================================================================== 3-4
md("""
## 3. Features

40 candidate features per listing (the brief asks for at least 15): 8 listing details, 9 exact distances to
OpenStreetMap layers and 23 remote-sensing measures (250 m buffer means of the Earth Engine layers; night lights
take the cell under the point because its cells are larger than the buffer). Source, date and resolution of each
are in [docs/data_dictionary.md](../docs/data_dictionary.md). The models never see the coordinates or the
neighbourhood name, only what a place is like, which is why they can value places where nothing is for sale.
""")

code("""
reg = pd.read_csv(PROCESSED / "regression_dataset.csv")
numeric = reg.select_dtypes("number").drop(columns=["latitude", "longitude", "x", "y", "unit_tl_m2",
                                                     "log_unit_tl_m2"], errors="ignore")
corr = numeric.corrwith(reg["log_unit_tl_m2"], method="spearman").dropna()
top = corr.reindex(corr.abs().sort_values(ascending=False).index)[:15]
ax = top[::-1].plot.barh(figsize=(7, 5), color=np.where(top[::-1] > 0, "#D9534F", "#1A6FC4"))
ax.set(title="Spearman correlation with ln unit price (top 15)", xlabel="rho")
plt.tight_layout()
""")

md("""
## 4. Spatial autocorrelation (Global Moran's I and LISA)

ln unit price, 8 nearest neighbours (row-standardised), 999 permutations.

<img src="../docs/figures/lisa_clusters.png" width="600" alt="LISA cluster map of ln unit price">
""")

code("""
sa = json.loads((PROCESSED / "spatial_autocorrelation.json").read_text(encoding="utf-8"))
print(f"Moran's I = {sa['morans_I']:.3f} (expected under no pattern {sa['expected_I']:.3f}), "
      f"z = {sa['z_sim']:.1f}, pseudo p = {sa['p_sim']} -> prices are clustered in space")
print("LISA clusters:", sa["clusters"])
""")

# =============================================================================================== 5 models
md("""
## 5. Models

Five tuned models: a **mean baseline** (does a model beat always answering the average?), **Ridge regression**
(a linear model), **Random Forest**, **XGBoost** and **LightGBM**. All learn ln(unit price) and are scored back in
TL/m², as the brief asks.

* **Spatial block cross-validation.** The district is cut into 2 km squares; whole squares go to one of 5 folds,
  so a test parcel never has its next-door neighbour in training (Roberts et al., 2017).
* **Nested tuning.** Inside each training part, a randomized search (25 candidates, 3 inner spatial folds) picks
  the settings; the outer test fold is never used to choose them.
* **Decision rule** (written in `scripts/train_models.py` before the final run): among the tuned models, keep the
  highest R² in TL/m².

Rows: 300 listings minus 8 shared-title shares under 150 m² (a fraction of a bigger plot has a misleading price
per m²) = 292.

<img src="../docs/figures/observed_vs_predicted.png" width="520" alt="Observed vs out-of-fold predicted unit price">
""")

code("""
comparison = pd.read_csv(PROCESSED / "model_comparison.csv")
comparison.style.format({c: "{:,.3f}" for c in ["R²", "R² (log)"]} |
                        {c: "{:,.0f}" for c in ["RMSE (TL/m²)", "MAE (TL/m²)"]} | {"MAPE (%)": "{:.1f}"})
""")

code("""
shap = pd.read_csv(PROCESSED / "shap_importance.csv").head(12)
ax = shap[::-1].plot.barh(x="feature", y="mean_abs_shap", legend=False, figsize=(6.5, 4.2), color="#1A6FC4")
ax.set(title="What drives the kept model (mean |SHAP|)", xlabel="mean |SHAP| on ln price", ylabel="")
plt.tight_layout()
""")

# =============================================================================================== 6 verify
md("""
## 6. Check the model comparison yourself

The table above comes from `scripts/train_models.py`. The cells below let a reader verify it without trusting
our numbers, in three steps:

1. **Recompute the scores** from the out-of-fold predictions saved in `data/processed/cv_predictions.csv` (one
   prediction per listing and model, each made by a model that never saw that listing's 2 km block). This
   takes a second and must give the table above.
2. **Look at how the models differ**: fold by fold, by price level, with a block bootstrap of the gap, and on
   the same two places.
3. **Retrain everything from scratch** (set `RERUN = True`, about 5 minutes): the nested spatial
   cross-validation runs again from `regression_dataset.csv` with fixed seeds and must reproduce the same scores.
""")

code("""
from valuation.dataset import LOG_TARGET, TARGET
from valuation.modelling import block_ids, metrics, outer_folds, training_frame, usable_features

rows, info = training_frame(reg)
num_cols, cat_cols = usable_features(rows)
groups = block_ids(rows.x, rows.y)                # 2 km squares
folds = outer_folds(groups)                       # the same 5 folds as train_models.py (fixed seed)
oof = pd.read_csv(PROCESSED / "cv_predictions.csv")
assert list(oof.point_id) == list(rows.point_id), "cv_predictions.csv is from another build: rerun train_models.py"
models = [c.removeprefix("pred_") for c in oof.columns if c.startswith("pred_")]
y_log = rows[LOG_TARGET].to_numpy()
print(f"{info['rows_used']} training rows ({info['excluded_small_shares']} small shares left out), "
      f"{len(num_cols) + len(cat_cols)} features, {len(np.unique(groups))} blocks with listings, "
      f"fold sizes {[len(te) for _, te in folds]}")

recomputed = pd.DataFrame({m: metrics(y_log, np.log(oof[f"pred_{m}"])) for m in models}).T
saved = comparison.set_index("Model")
check = pd.DataFrame({
    "R² recomputed": recomputed["r2"], "R² in the table": saved["R²"],
    "RMSE recomputed": recomputed["rmse_tl_m2"], "RMSE in the table": saved["RMSE (TL/m²)"],
    "MAE recomputed": recomputed["mae_tl_m2"], "R² (log) recomputed": recomputed["r2_log"],
}).sort_values("R² recomputed", ascending=False)
# the saved predictions are rounded to 0.01 TL/m², so the match is to about 4 decimals
assert np.allclose(check["R² recomputed"], check["R² in the table"], atol=1e-4)
assert np.allclose(check["RMSE recomputed"], check["RMSE in the table"], rtol=1e-4)
print("The recomputed scores match the table.")
check.style.format("{:,.4f}").format({c: "{:,.0f}" for c in check.columns if "RMSE" in c or "MAE" in c})
""")

md("""
### 6.1 Fold by fold

Each fold is a different set of 2 km squares. If the ranking of the models changed from fold to fold, the
averages would hide it.
""")

code("""
per_fold = pd.DataFrame({m: [metrics(y_log[te], np.log(oof[f"pred_{m}"].to_numpy()[te]))["r2"] for _, te in folds]
                         for m in models}, index=[f"fold {i + 1} ({len(te)} listings)" for i, (_, te) in enumerate(folds)])
trees = ["LightGBM", "Random Forest", "XGBoost"]
best = per_fold[trees].idxmax(axis=1)
print("Best tree model per fold:", best.value_counts().to_dict())
per_fold.T.style.format("{:.3f}").background_gradient(axis=None, cmap="RdYlGn", vmin=-1, vmax=1)
""")

code("""
ax = per_fold[trees].plot(marker="o", figsize=(7, 3.4))
ax.set(ylabel="R² (TL/m²)", title="R² of the three tree models on each held-out fold", ylim=(0.4, 0.9))
ax.set_xticks(range(len(per_fold)), [f"fold {i + 1}" for i in range(len(per_fold))])
plt.tight_layout()
""")

md("""
### 6.2 Observed against predicted, every model

Out-of-fold predictions of all 292 listings, both axes logarithmic. Dots on the black line are exact.
""")

code("""
order = check.index.tolist()
fig, axes = plt.subplots(1, len(order), figsize=(3.1 * len(order), 3.3), sharex=True, sharey=True)
obs = oof["observed_tl_m2"]
for ax, m in zip(axes, order):
    ax.scatter(obs, oof[f"pred_{m}"], s=7, alpha=0.55, color="#1A6FC4")
    lim = [50, 2e5]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=f"{m}\\nR² {check.loc[m, 'R² recomputed']:.3f}",
           xlabel="asking TL/m²")
axes[0].set_ylabel("predicted TL/m² (out of fold)")
plt.tight_layout()
""")

md("""
### 6.3 Errors by price level

Every model pulls towards the middle: cheap land is estimated too high and dear land too low (regression to the
mean). This is why the fair-price check in the app labels very cheap land "underpriced" and very dear land
"overpriced" more often than it should.
""")

code("""
t = oof["observed_tl_m2"].to_numpy()
quarter = pd.qcut(t, 4, labels=["cheapest quarter", "2nd", "3rd", "dearest quarter"])
bands = {}
for m in order:
    p = oof[f"pred_{m}"].to_numpy()
    ratio = pd.Series(np.log(p) - np.log(t)).groupby(quarter, observed=True).mean()
    bands[m] = (np.exp(ratio) - 1) * 100
bias = pd.DataFrame(bands).T
print("Typical over (+) or under (-) estimate in each quarter of asking prices, % (geometric mean):")
bias.style.format("{:+.0f} %")
""")

code("""
median_err = pd.DataFrame({m: pd.Series(np.abs(oof[f"pred_{m}"].to_numpy() - t) / t * 100).groupby(quarter, observed=True).median()
                           for m in order}).T
print("Median size of the error in each quarter, % of the asking price:")
median_err.style.format("{:.0f} %")
""")

md("""
### 6.4 How sure is the ranking? A block bootstrap

With 292 listings, a different set of collected ads could change the order. We redraw the 2 km blocks at
random, with repetition, 4,000 times, and compare the RMSE of the out-of-fold errors each time.
""")

code("""
rng = np.random.default_rng(42)
blocks = np.unique(groups)
members = [np.flatnonzero(groups == b) for b in blocks]
err = {m: oof[f"pred_{m}"].to_numpy() - t for m in models}
gaps = {m: [] for m in ["Random Forest", "XGBoost", "Ridge regression", "Baseline (mean)"]}
for _ in range(4000):
    idx = np.concatenate([members[i] for i in rng.integers(0, len(blocks), len(blocks))])
    base = np.sqrt(np.mean(err["LightGBM"][idx] ** 2))
    for m in gaps:
        gaps[m].append(np.sqrt(np.mean(err[m][idx] ** 2)) - base)
rmse = {m: np.sqrt(np.mean(e ** 2)) for m, e in err.items()}
pd.DataFrame({
    "Extra RMSE vs LightGBM (TL/m²)": {m: rmse[m] - rmse["LightGBM"] for m in gaps},
    "95 % interval, low": {m: np.percentile(d, 2.5) for m, d in gaps.items()},
    "95 % interval, high": {m: np.percentile(d, 97.5) for m, d in gaps.items()},
    "LightGBM better in": {m: f"{np.mean(np.array(d) > 0):.0%} of draws" for m, d in gaps.items()},
}).style.format("{:+,.0f}", subset=["Extra RMSE vs LightGBM (TL/m²)", "95 % interval, low", "95 % interval, high"])
""")

md("""
Reading it: LightGBM is clearly better than Ridge and the baseline. Against Random Forest the interval includes
zero, so its lead is **not** statistically clear; against XGBoost it is borderline (the lower end sits near zero).
The guide and the app's *Compare models* page show the same test from another random draw of 4,000 resamples
(Random Forest −230 to +681, 83 %; XGBoost −32 to +1,011, 97 %); a different seed moves the ends by a few dozen
TL/m², never the conclusion. We keep LightGBM because the
rule fixed before the final run says so, and we report the small margin honestly. The firm conclusion is about
the family: tree ensembles work for this problem, linear models do not in money terms.

### 6.5 Every saved model on the same two places

The app's *Compare models* page lets anyone do this for any point. Here: a typical parcel (median area, most common
zoning, from the training rows) in Manavgat town centre and in Burmahan, an inland village. The features are
computed locally from the stored layers, exactly as the app does.
""")

code("""
from valuation.features import DistanceLayers
from valuation.valuer import default_parcel, value_locations

shipped = joblib.load(MODELS / "valuation_model.joblib")
catalog = json.loads((MODELS / "alternatives" / "index.json").read_text(encoding="utf-8"))["models"]
bundles = {e["name"]: shipped if e.get("shipped") else joblib.load(MODELS / "alternatives" / e["file"])
           for e in catalog if e.get("shipped") or (MODELS / "alternatives" / e["file"]).exists()}
town = gpd.read_file(ROOT / "data" / "osm" / "osm_layers.gpkg", layer="city_centre").to_crs(4326).geometry.iloc[0]
places = pd.read_csv(ROOT / "data" / "boundary" / "places.csv").set_index("name")
spots = {"Manavgat town centre": (town.x, town.y),
         "Burmahan (inland village)": (places.loc["Burmahan", "longitude"], places.loc["Burmahan", "latitude"])}
parcel = default_parcel(shipped)
print("Typical parcel:", {k: v for k, v in parcel.items() if pd.notna(v)})
layers = DistanceLayers.load()
lon = np.array([p[0] for p in spots.values()]); lat = np.array([p[1] for p in spots.values()])
rows_out = {}
for e in catalog:
    if e["name"] not in bundles:
        continue
    v = value_locations(lon, lat, parcel, bundles[e["name"]], layers)
    rows_out[e["name"]] = {"setup": e["setup"], "spatial-CV R²": e["r2"],
                           **{f"{s}, TL/m²": v["pred_tl_m2"].iloc[i] for i, s in enumerate(spots)}}
same_place = pd.DataFrame(rows_out).T
same_place["town / village"] = same_place.iloc[:, 2] / same_place.iloc[:, 3]
same_place.style.format({"spatial-CV R²": "{:.3f}", "town / village": "{:.1f} ×"} |
                        {c: "{:,.0f}" for c in same_place.columns if "TL/m²" in c})
""")

md("""
All the tree models agree that the town centre is many times dearer than the village; they differ in by how much.
The baseline gives every place the same value. The **untuned** rows (gradient boosting, extra trees, k-nearest
neighbours, decision tree) come from the 15-model screening of `train_models.py`: default settings, scored on the
same spatial folds but without nested tuning, so they are not a fair match for the tuned ones.

### 6.6 Retrain from scratch

`RERUN = True` repeats the nested spatial cross-validation of the five tuned models (about 5 minutes on a laptop)
and the 15-model screening with default settings (about 1 minute). Seeds are fixed, so it must reproduce the
saved tables; differences of a few units in the 4th decimal come from the rounding of saved predictions.
""")

code("""
RERUN = False

if RERUN:
    from valuation.modelling import cross_validate, model_specs, quick_specs

    fresh = {}
    for name, spec in model_specs().items():
        summary, _ = cross_validate(spec, rows, num_cols, cat_cols, groups, tune=True)
        fresh[name] = {"R² rerun": summary["r2"], "R² saved": saved.loc[name, "R²"],
                       "RMSE rerun": summary["rmse_tl_m2"], "RMSE saved": saved.loc[name, "RMSE (TL/m²)"]}
        print(f"{name}: done", flush=True)
    display(pd.DataFrame(fresh).T.style.format("{:,.4f}"))

    quick_saved = pd.read_csv(PROCESSED / "quick_comparison.csv").set_index("Model")
    screening = {}
    for name, spec in quick_specs().items():
        summary, _ = cross_validate(spec, rows, num_cols, cat_cols, groups, tune=False)
        screening[name] = {"R² rerun": summary["r2"], "R² saved": quick_saved.loc[name, "R²"]}
    display(pd.DataFrame(screening).T.sort_values("R² rerun", ascending=False).style.format("{:.4f}"))
else:
    print("Set RERUN = True to retrain every model from scratch (about 6 minutes).")
    display(pd.read_csv(PROCESSED / "quick_comparison.csv")[["Model", "R²", "RMSE (TL/m²)", "R² (log)"]]
            .style.format({"R²": "{:.3f}", "R² (log)": "{:.3f}", "RMSE (TL/m²)": "{:,.0f}"}))
""")

md("""
### 6.7 Settings of the kept model

Chosen by the inner search on all 292 rows (`fit_final` in `valuation/modelling.py`), then refitted on them.
""")

code("""
meaning = {"n_estimators": "number of trees added one after another",
           "learning_rate": "share of each tree's suggestion that is used",
           "num_leaves": "most leaves a tree may have", "min_child_samples": "fewest listings allowed in a leaf",
           "colsample_bytree": "share of the columns each tree sees", "subsample": "share of the rows each tree sees",
           "subsample_freq": "re-draw the rows for every tree", "reg_lambda": "penalty on leaf values"}
pd.DataFrame({"value": {k: f"{v:g}" if isinstance(v, float) else str(v) for k, v in shipped["params"].items()},
              "meaning": meaning}).loc[list(shipped["params"])]
""")

# =============================================================================================== 7 map
md("""
## 7. Land value map

The kept model values the same typical parcel (median area, most common zoning) in every 100 m cell of the
district (230,181 cells), so differences on the map come from location only. Grey cells are farther from some
mapped feature than any training listing (plus 10 %): the model would be guessing there.

<img src="../docs/figures/prediction_map.png" width="600" alt="Predicted land value map of Manavgat">
""")

code("""
with rasterio.open(PROCESSED / "prediction_grid.tif") as src:
    pred, flag = src.read(1), src.read(4)
    cell = src.res[0]
reliable = pred[(flag == 0) & np.isfinite(pred)]
print(f"{cell:g} m grid: {np.isfinite(pred).sum():,} cells, {np.nanmean(flag[np.isfinite(pred)]):.0%} outside the "
      f"training range; reliable cells median {np.median(reliable):,.0f} TL/m² "
      f"(from {reliable.min():,.0f} to {reliable.max():,.0f})")
with rasterio.open(PROCESSED / "prediction_grid_zoning.tif") as src:
    medians = {d: float(np.nanmedian(src.read(i + 1)[flag == 0])) for i, d in enumerate(src.descriptions)}
pd.Series(medians, name="median TL/m², typical parcel, reliable cells").sort_values(ascending=False).to_frame() \\
    .style.format("{:,.0f}")
""")

md("""
Only the zonings with many listings get a value of their own: agricultural field (154 training rows),
residential (57), orchard and garden (22) and "other" (20). Zonings with 9 rows or fewer (commercial, villa,
tourism, special use ...) come out at the same value. The kept model needs at least 8 listings on each side of a
split (`min_child_samples` = 8) and zonings seen fewer than 3 times are pooled, so it almost never separates
them. Their own listings are dear (median 20,186 TL/m² over the 9 commercial ads), but so few ads are too few to learn a
district-wide zoning effect from; the model prices them through location instead. More listings of those types
are the fix (section 8, Limits).
""")

# =============================================================================================== 8 findings
md("""
## 8. Findings

**1. Land prices in Manavgat are organised in space.** Asking prices range from 84 to 68,756 TL/m² (median
2,905). They are strongly clustered: Global Moran's I = 0.607 on ln price (8 nearest neighbours; no one of 999
random reshuffles reached it, pseudo p = 0.001). LISA places 52 High-High listings along the coast and around the
town and 48 Low-Low listings inland. This is what made a location-based model worth building.

**2. Tree ensembles work; linear models do not, in money terms.** Under nested spatial block cross-validation
LightGBM scored best (R² 0.671, RMSE 6,266 TL/m², MAE 2,893 TL/m²), ahead of Random Forest (0.646) and
XGBoost (0.618). The baseline scores below zero (−0.136). Ridge is respectable on the log scale (0.745) but the
worst in TL/m² (−0.529): adding effects on the log scale multiplies money, and for a few places unlike its
training folds it extrapolated far beyond any listing (worst miss 165,353 TL/m²). Section 6 recomputes all of this.

**3. The choice between the tree models is not decisive.** LightGBM won four of the five folds, but the folds
themselves move more (R² about 0.53 to 0.82) than the averages differ. A block bootstrap puts LightGBM's lead
over Random Forest inside the noise and over XGBoost at the edge of it. In the untuned 15-model screening plain
gradient boosting even scored 0.693. We kept LightGBM by the rule fixed before the final run, not by picking the
best-looking number afterwards.

**4. What drives the price: how developed a place already is.** Night lights are the strongest single feature
(about 17 % of the summed SHAP weight; Spearman ρ = +0.75 with price): median asking price rises from 919 TL/m² in
the darkest quarter of listings to 15,625 in the brightest. But the nine distances together (to bus stops,
parks, the town centre, the coast ...) and the parcel's own details weigh more than night lights. Removing night
lights lowers R² in TL/m² from 0.66 to 0.61 while the log score stays at 0.79, because the distances and the
built-up share carry the same information for most parcels. Parcel area works the other way: the larger the plot,
the lower the price per m².

**5. Correlation is not cause.** Light, parks and bus stops sit where people already live. A scenario in the app
("add a park here") shows how the model values places that have a park nearby, not a proven effect of building one.

**6. The value map.** The typical parcel is worth a median of 1,232 TL/m² over the reliable cells (274 to 31,191).
The dearest land is on the coast and around Manavgat town, matching the LISA hot spot; values fall quickly towards
the northern hills. 13 % of the cells are outside the training range and shown grey.

**7. How accurate it is, and what that means for a buyer.** The typical error is 35 % of the asking price
(median), and the 80 % range of an estimate runs from 0.47 × to 1.93 × the value. Every model pulls towards the
middle: the cheapest quarter is estimated about 57 % too high and the dearest about 28 % too low. Since the typical
error is larger than the ±15 % fair-price band, the app's label is a prompt to look closer, not a verdict.

**8. More data would help more than another algorithm.** The learning curve (GUIDE.pdf, figure 12) is still
rising at 234 training rows: R² grows from 0.41 with about 47 listings to 0.67.

### Limits

* Asking prices, not sale prices: sale records are not public.
* 300 listings over nine days: no price trend can be learned; few listings in the north.
* 134 of 300 positions are the ad's approximate map pin, not an exact parcel.
* Emsal and gabari are missing for most listings (255 and 269 of 292), so building rights barely move estimates.
  That is a gap in the data, not evidence that they do not matter.
* Rare zonings (tourism, special use) have very few examples.
* Straight-line distances; layers from different years (2000 to 2026); no sea view, beach access or hazard zones.
* No spatial term in the model; geographically weighted regression would be a fair next comparison under the same
  spatial test.

**In one sentence:** lit, developed places near the town and the coast are dear, large farm plots in the dark
hills are cheap, and a tuned tree ensemble explains about two thirds of the price differences at places it has
not seen. It is a guide for decisions, not a valuation certificate.
""")


def build() -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [new_markdown_cell(s) if kind == "md" else new_code_cell(s) for kind, s in CELLS]
    return nb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-run", action="store_true", help="write the notebook without running it")
    args = ap.parse_args()
    nb = build()
    if not args.no_run:
        from nbclient import NotebookClient

        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbformat.write(nb, NOTEBOOK)
    print(f"Wrote {NOTEBOOK} ({len(nb.cells)} cells{'' if args.no_run else ', with outputs'})")


if __name__ == "__main__":
    main()
