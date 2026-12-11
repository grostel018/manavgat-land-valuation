"""Figures and diagrams of docs/GUIDE.pdf (docs/guide/figures/). Run after scripts/guide_analysis.py.

    .venv\\Scripts\\python scripts/guide_figures.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from guide_analysis import GROUPS  # noqa: E402
from valuation.dataset import LOG_TARGET, TARGET, location_features  # noqa: E402
from valuation.features import OSM_GPKG, DistanceLayers, to_projected  # noqa: E402
from valuation.modelling import block_ids, outer_folds, shap_values, training_frame, usable_features  # noqa: E402
from valuation.rasters import RASTER_DIR, RasterLayers  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
FIG = ROOT / "docs" / "guide" / "figures"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#8a8984"
INK = "#20201e"
MODEL_COLOR = {"LightGBM": BLUE, "Random Forest": ORANGE, "XGBoost": AQUA, "Ridge regression": VIOLET,
               "Baseline (mean)": GREY}

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b9b8b2", "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight", "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})

# plain names used on every axis and legend
NAMES = {
    "area_m2": "Parcel area", "log_area_m2": "Parcel area (log)", "far": "Emsal (floor area ratio)",
    "max_height_m": "Gabari (height limit)", "listing_age_days": "Age of the ad", "zoning": "Zoning",
    "title_deed": "Title deed type", "listed_by": "Who listed it", "dist_city_centre_m": "Distance to Manavgat town",
    "dist_main_road_m": "Distance to a main road", "dist_public_transport_m": "Distance to a bus stop",
    "dist_school_m": "Distance to a school", "dist_hospital_m": "Distance to a hospital or clinic",
    "dist_park_m": "Distance to a park", "dist_coast_m": "Distance to the sea", "dist_river_m": "Distance to a river",
    "dist_hotel_m": "Distance to a hotel", "ndvi": "NDVI (green vegetation)", "ndbi": "NDBI (built surfaces)",
    "mndwi": "MNDWI (open water)", "ndmi": "NDMI (moisture)", "savi": "SAVI (vegetation, soil corrected)",
    "evi": "EVI (dense vegetation)", "bsi": "BSI (bare soil)", "s1_vv_db": "Radar VV", "s1_vh_db": "Radar VH",
    "s1_vv_vh_ratio_db": "Radar VV/VH ratio", "night_lights": "Night lights", "elevation_m": "Elevation",
    "slope_deg": "Slope", "northness": "Faces north or south", "eastness": "Faces east or west",
    "tpi_m": "Ridge or valley (TPI)", "roughness_m": "Terrain roughness", "built_share": "Built-up share (GHSL)",
    "built_change": "Growth of built-up 2000-2020", "land_cover": "Land cover class",
    "lc_built_share": "Built-up share (WorldCover)", "lc_vegetation_share": "Vegetation share",
    "lc_cropland_share": "Cropland share",
}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# --------------------------------------------------------------------------------------------- map helpers
BOUNDARY = gpd.read_file(ROOT / "data" / "boundary" / "manavgat.geojson").to_crs("EPSG:32636")
COAST = gpd.read_file(OSM_GPKG, layer="coast").to_crs("EPSG:32636")
RIVERS = gpd.read_file(OSM_GPKG, layer="rivers").to_crs("EPSG:32636")


def basemap(ax, title, scale_km=10, north=True):
    BOUNDARY.boundary.plot(ax=ax, color="#55544f", linewidth=0.8)
    minx, miny, maxx, maxy = BOUNDARY.total_bounds
    COAST.clip(BOUNDARY.buffer(3000)).plot(ax=ax, color="#1c5cab", linewidth=0.9)
    ax.set_xlim(minx - 2500, maxx + 2500)
    ax.set_ylim(miny - 3500, maxy + 2000)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title)
    x0, y0 = minx - 1000, miny - 1800
    for i, c in enumerate(("#20201e", "#ffffff")):
        ax.add_patch(plt.Rectangle((x0 + i * scale_km * 500, y0), scale_km * 500, 700, facecolor=c,
                                   edgecolor="#20201e", linewidth=0.6))
    ax.text(x0, y0 - 600, "0", va="top", ha="center", fontsize=7)
    ax.text(x0 + scale_km * 1000, y0 - 600, f"{scale_km} km", va="top", ha="center", fontsize=7)
    if north:
        ax.annotate("N", xy=(0.95, 0.99), xytext=(0.95, 0.90), xycoords="axes fraction", ha="center",
                    fontsize=8, fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=INK, lw=1))


def cell_raster(cells, meta, values):
    out = np.full((meta["rows"], meta["cols"]), np.nan)
    out[cells["row"].to_numpy(), cells["col"].to_numpy()] = values
    extent = (meta["left"], meta["left"] + meta["cols"] * meta["cell"],
              meta["top"] - meta["rows"] * meta["cell"], meta["top"])
    return out, extent


# --------------------------------------------------------------------------------------------- figures
def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads((PROCESSED / "guide_analysis.json").read_text(encoding="utf-8"))
    bundle = joblib.load(ROOT / "models" / "valuation_model.joblib")
    allrows = pd.read_csv(PROCESSED / "regression_dataset_public.csv")
    df, _ = training_frame(allrows)
    numeric, categorical = usable_features(df)
    X = df[numeric + categorical]
    t = df[TARGET].to_numpy()
    oof = pd.read_csv(PROCESSED / "cv_predictions.csv")
    cells = pd.read_parquet(PROCESSED / "grid_features.parquet")
    meta = json.loads((PROCESSED / "grid_meta.json").read_text(encoding="utf-8"))
    extra: dict = {}

    shutil.copy(ROOT / "docs" / "figures" / "sentinel2_rgb_2026-11-08.png", FIG)
    vp = pd.read_csv(PROCESSED / "value_points.csv")
    lisa = gpd.GeoDataFrame(vp, geometry=gpd.points_from_xy(vp.x, vp.y), crs="EPSG:32636")
    fig, ax = plt.subplots(figsize=(6.6, 7.0))
    basemap(ax, "LISA clusters of the logarithm of price per m²")
    kinds = [("Not significant", "#c9c8c2", 14), ("High-High", "#c0261d", 26), ("Low-Low", "#2a78d6", 26),
             ("High-Low", "#eda100", 30), ("Low-High", "#1baf7a", 30)]
    handles = []
    for k, c, size in kinds:
        part = lisa[lisa.lisa_cluster == k]
        part.plot(ax=ax, color=c, markersize=size, edgecolor="white", linewidth=0.5, zorder=4)
        handles.append(Line2D([], [], marker="o", ls="", color=c, label=f"{k} ({len(part)})"))
    handles.append(Line2D([], [], color="#1c5cab", label="Coastline"))
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.12, 0.84), fontsize=7.5)
    save(fig, "lisa_clusters")

    # price distribution, raw and log
    p = allrows[TARGET].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].hist(p, bins=40, color=BLUE, edgecolor="white", linewidth=0.5)
    ax[0].set(title="(a) Asking price, ordinary scale", xlabel="TL per m²", ylabel="Number of listings")
    ax[1].hist(p, bins=np.geomspace(p.min(), p.max(), 30), color=BLUE, edgecolor="white", linewidth=0.5)
    ax[1].set_xscale("log")
    ax[1].set(title="(b) The same prices, logarithmic scale", xlabel="TL per m² (each step is ×10)")
    fig.tight_layout()
    save(fig, "price_hist")

    # listings map
    pts = gpd.GeoDataFrame(allrows, geometry=gpd.points_from_xy(allrows.x, allrows.y), crs="EPSG:32636")
    fig, ax = plt.subplots(figsize=(6.6, 7.0))
    RIVERS.clip(BOUNDARY).plot(ax=ax, color="#86b6ef", linewidth=0.8)
    basemap(ax, "The 300 listings by asking price")
    edges = [0, 1000, 2500, 5000, 10000, 1e9]
    labels = ["under 1,000", "1,000 to 2,500", "2,500 to 5,000", "5,000 to 10,000", "over 10,000"]
    colors = ["#b7d3f6", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"]
    for lo, hi, c in zip(edges[:-1], edges[1:], colors):
        pts[(pts[TARGET] >= lo) & (pts[TARGET] < hi)].plot(ax=ax, color=c, markersize=22, edgecolor="white",
                                                           linewidth=0.5, zorder=4)
    handles = [Line2D([], [], marker="o", ls="", color=c, label=f"{l} TL/m²") for l, c in zip(labels, colors)]
    handles += [Line2D([], [], color="#1c5cab", label="Coastline"), Line2D([], [], color="#86b6ef", label="River"),
                Line2D([], [], color="#55544f", label="District boundary")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.12, 0.84), fontsize=7.5)
    save(fig, "map_listings")

    # four feature maps from the grid
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 8.4))
    for ax, (col, title, unit, cmap, norm) in zip(axes.ravel(), [
            ("night_lights", "(a) Night lights", "radiance, nW/cm²/sr (log colour scale)", "magma",
             LogNorm(0.3, 80)),
            ("elevation_m", "(b) Elevation", "metres above sea level", "YlOrBr", None),
            ("dist_coast_m", "(c) Distance to the sea", "kilometres", "Blues", None),
            ("ndvi", "(d) NDVI, greenness", "index, higher = greener", "Greens", None)]):
        v = cells[col].to_numpy(float)
        if col == "dist_coast_m":
            v = v / 1000
        if col == "night_lights":
            v = np.clip(v, 0.3, None)
        arr, ext = cell_raster(cells, meta, v)
        im = ax.imshow(arr, extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
        basemap(ax, title, north=col == "night_lights")
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.02)
        cb.set_label(unit, fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, "map_layers")

    # Moran scatter plot (same weights as the dataset build: 8 nearest neighbours)
    from libpysal.weights import KNN

    w = KNN.from_array(allrows[["x", "y"]].to_numpy(), k=8)
    w.transform = "r"
    z = allrows[LOG_TARGET].to_numpy()
    z = (z - z.mean()) / z.std()
    lag = np.array([z[w.neighbors[i]].mean() for i in range(len(z))])
    slope = float((z @ lag) / (z @ z))
    extra["moran_slope"] = slope
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(z, lag, s=14, color=BLUE, edgecolor="white", linewidth=0.4)
    xx = np.array([z.min(), z.max()])
    ax.plot(xx, slope * xx, color=ORANGE, lw=2)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    for x_, y_, s, ha in [(0.98, 0.97, "High-High", "right"), (0.02, 0.03, "Low-Low", "left"),
                          (0.02, 0.97, "Low-High", "left"), (0.98, 0.03, "High-Low", "right")]:
        ax.text(x_, y_, s, transform=ax.transAxes, ha=ha, va="top" if y_ > 0.5 else "bottom", fontweight="bold")
    ax.set(title=f"Moran scatter plot: slope = I = {slope:.3f}", xlabel="Listing's own price (standardised log)",
           ylabel="Average of its 8 neighbours")
    save(fig, "moran")

    # spatial blocks and folds
    groups = block_ids(df.x, df.y)
    fold = np.zeros(len(df), int)
    for k, (_, te) in enumerate(outer_folds(groups)):
        fold[te] = k
    fcol = [BLUE, ORANGE, AQUA, YELLOW, VIOLET]
    fig, ax = plt.subplots(figsize=(6.6, 7.0))
    basemap(ax, "2 km blocks, coloured by the fold that tests them")
    for g in np.unique(groups):
        bx, by = divmod(int(g), 1_000_000)
        ax.add_patch(plt.Rectangle((bx * 2000, by * 2000), 2000, 2000, facecolor=fcol[fold[groups == g][0]],
                                   alpha=0.55, edgecolor="white", linewidth=0.6))
    ax.scatter(df.x, df.y, s=4, color=INK, zorder=5)
    ax.legend(handles=[Patch(color=c, alpha=0.55, label=f"Fold {i + 1}: {res['fold_sizes'][i]} listings")
                       for i, c in enumerate(fcol)] + [Line2D([], [], marker="o", ls="", color=INK, ms=3,
                                                              label="Training listing")],
              loc="upper right", bbox_to_anchor=(1.12, 0.84), fontsize=7.5)
    save(fig, "map_blocks")

    # model comparison
    cmp = pd.read_csv(PROCESSED / "model_comparison.csv")
    cmp = cmp.sort_values("R²", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    for ax, col, title in zip(axes, ["R²", "RMSE (TL/m²)", "MAE (TL/m²)"],
                              ["R² (higher is better)", "RMSE, TL/m² (lower)", "MAE, TL/m² (lower)"]):
        ax.barh(cmp.Model, cmp[col], color=[MODEL_COLOR[m] for m in cmp.Model], height=0.62)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
        lo, hi = min(0, cmp[col].min()), cmp[col].max()
        ax.set_xlim(lo * 1.55 if lo < 0 else 0, hi * 1.35)
        for i, v in enumerate(cmp[col]):
            ax.text(max(v, 0) + hi * 0.02, i, f"{v:.3f}" if col == "R²" else f"{v:,.0f}", va="center", fontsize=7.5)
        if col != "R²":
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "compare")

    # per fold
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    for off, m in zip((-0.18, 0, 0.18), ("LightGBM", "Random Forest", "XGBoost")):
        ax.scatter(np.arange(1, 6) + off, res["per_fold"][m], s=55, color=MODEL_COLOR[m], label=m,
                   marker={"LightGBM": "o", "Random Forest": "s", "XGBoost": "D"}[m], edgecolor="white")
    ax.set(xlabel="Fold (a different set of 2 km blocks is held out each time)", ylabel="R² on the held-out blocks",
           ylim=(0.4, 0.9), xticks=range(1, 6))
    ax.legend(ncol=3, loc="upper right")
    save(fig, "per_fold")

    # observed vs predicted for all five
    models = ["LightGBM", "Random Forest", "XGBoost", "Ridge regression", "Baseline (mean)"]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.2), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), models):
        pred = oof[f"pred_{m}"].to_numpy()
        ax.scatter(t, pred, s=7, color=MODEL_COLOR[m], alpha=0.75, linewidth=0)
        ax.plot([50, 250_000], [50, 250_000], color=INK, lw=0.8)
        ax.set(xscale="log", yscale="log", xlim=(50, 250_000), ylim=(50, 250_000), title=m)
    axes[1, 2].set_axis_off()
    axes[1, 2].legend(handles=[Line2D([], [], color=INK, label="Perfect prediction line"),
                               Line2D([], [], marker="o", ls="", color=GREY, label="One listing the model\ndid not see")],
                      loc="center")
    for ax in axes[1, :2]:
        ax.set_xlabel("Asking TL/m²")
    axes[0, 2].tick_params(labelbottom=True)
    axes[0, 2].set_xlabel("Asking TL/m²")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted TL/m²")
    fig.tight_layout()
    save(fig, "obs_pred")

    # error by price band
    b = res["bands"]
    lab = [f"{x['low']:,.0f} to\n{x['high']:,.0f}" for x in b]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    bias = [(np.exp(x["mean_signed_log"]) - 1) * 100 for x in b]
    axes[0].bar(lab, bias, color=[ORANGE if v > 0 else BLUE for v in bias], width=0.62)
    axes[0].axhline(0, color=INK, lw=0.8)
    axes[0].set(title="(a) Typical bias", ylabel="Predicted vs asking, %", ylim=(-40, 70))
    axes[0].legend(handles=[Patch(color=ORANGE, label="predicts too high"), Patch(color=BLUE, label="too low")],
                   loc="upper right", fontsize=7.5)
    axes[1].bar(lab, [x["median_pct"] for x in b], color=GREY, width=0.62)
    axes[1].set(title="(b) Typical size of the error", ylabel="Median absolute error, %")
    for ax in axes:
        ax.set_xlabel("Price quarter (asking TL/m²), 73 listings each", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "bands")

    # learning curve
    lc = pd.DataFrame(res["learning_curve"])
    fig, ax = plt.subplots(figsize=(5.8, 2.8))
    ax.plot(lc.n, lc.r2_log, "-s", color=ORANGE, lw=2, label="R² on the logarithm of price")
    ax.plot(lc.n, lc.r2, "-o", color=BLUE, lw=2, label="R² in TL/m²")
    ax.set(xlabel="Listings used for training in each fold", ylabel="R² on held-out blocks", ylim=(0.3, 0.9))
    ax.legend(loc="lower right")
    save(fig, "learning_curve")

    # removing / keeping feature groups
    names = list(GROUPS)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.9), sharey=True)
    for row, key, title in ((0, "without_group", "Group removed"), (1, "only_group", "Group used alone")):
        for col, (mkey, mlabel) in enumerate((("r2", "R² in TL/m²"), ("r2_log", "R² on log price"))):
            ax = axes[row, col]
            v = [res[key][n][mkey] for n in names]
            ax.barh(names, v, color=BLUE if row == 0 else AQUA, height=0.65)
            ax.axvline(res["all_features"][mkey], color=ORANGE, lw=1.6)
            ax.axvline(0, color=INK, lw=0.7)
            ax.set_xlim(-0.3, 0.98)
            ax.set_title(f"{title}: {mlabel}", fontsize=8.5)
            ax.grid(axis="y", visible=False)
            for i, x in enumerate(v):
                ax.text(max(x, 0) + 0.015, i, f"{x:.2f}", va="center", fontsize=7)
    axes[0, 0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], color=ORANGE, label=(
        f"All 40 features together: {res['all_features']['r2']:.2f} in TL/m², "
        f"{res['all_features']['r2_log']:.2f} on the log"))], loc="lower center", bbox_to_anchor=(0.55, -0.035))
    fig.tight_layout()
    save(fig, "ablation")

    # SHAP: groups and single features
    sg = pd.Series(res["shap_groups"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.barh(sg.index, sg.values, color=BLUE, height=0.65)
    for i, v in enumerate(sg.values):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set(xlabel="Average push on the predicted log price (mean absolute SHAP value of the whole group)",
           xlim=(0, 0.46))
    ax.grid(axis="y", visible=False)
    save(fig, "shap_groups")
    s = pd.Series(res["shap"]).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh([NAMES[i] for i in s.index], s.values, color=[ORANGE if i == "night_lights" else BLUE for i in s.index],
            height=0.68)
    for i, v in enumerate(s.values):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set(xlabel="Mean absolute SHAP value (log TL/m²)", xlim=(0, 0.36))
    ax.grid(axis="y", visible=False)
    save(fig, "shap_top")
    values, shown, feats = shap_values(bundle["model"], X, numeric, categorical)
    import shap

    plt.figure()
    shap.summary_plot(values, shown, feature_names=[NAMES[f] for f in feats], max_display=12, show=False,
                      plot_size=(6.8, 4.4))
    plt.gca().set_xlabel("SHAP value: push on the log price (right = raises, left = lowers)", fontsize=8.5)
    plt.savefig(FIG / "beeswarm.png")
    plt.close("all")

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2))
    for ax, (f, label, scale, logx) in zip(axes.ravel(), [
            ("night_lights", "Night-light radiance (log scale)", 1, True),
            ("area_m2", "Parcel area, m² (log scale)", 1, True),
            ("dist_public_transport_m", "Distance to a bus stop, km", 1000, False),
            ("dist_park_m", "Distance to a park, km", 1000, False)]):
        v = values[:, feats.index(f)]
        if f == "area_m2":
            v = v + values[:, feats.index("log_area_m2")]
            ax.set_title("Parcel area (both area columns)")
        else:
            ax.set_title(NAMES[f])
        ax.scatter(df[f] / scale, v, s=9, color=BLUE, alpha=0.7, linewidth=0)
        ax.axhline(0, color=INK, lw=0.8)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("SHAP value (log TL/m²)")
    fig.tight_layout()
    save(fig, "dependence")

    # correlations with price, and the night lights scatter
    sp = pd.Series(res["spearman_price"]).drop(["log_area_m2"]).dropna()
    sp = sp.reindex(sp.abs().sort_values().index).tail(16)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.barh([NAMES[i] for i in sp.index], sp.values, color=[ORANGE if v > 0 else BLUE for v in sp.values], height=0.68)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set(xlabel="Spearman rank correlation with price per m²", xlim=(-0.9, 0.9))
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=ORANGE, label="rises with price"), Patch(color=BLUE, label="falls as it grows")],
              loc="lower right")
    save(fig, "corr")
    extra["rho_night_log"] = res["spearman_price"]["night_lights"]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.scatter(df.night_lights, t, s=13, color=BLUE, alpha=0.75, linewidth=0)
    edges = res["night_edges"]
    for lo, hi, med in zip(edges[:-1], edges[1:], res["night_quartiles"]):
        ax.plot([lo, hi], [med, med], color=ORANGE, lw=3)
    ax.set(xscale="log", yscale="log", xlabel="Night-light radiance at the parcel (log scale)",
           ylabel="Asking TL/m² (log scale)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="One listing"),
                       Line2D([], [], color=ORANGE, lw=3, label="Median price of each quarter of listings")],
              loc="upper left")
    save(fig, "night_price")

    # value map
    ref = bundle["reference_parcel"]
    frame = cells.copy()
    for k, v in ref.items():
        frame[k] = v
    Xg = frame.reindex(columns=numeric + categorical)
    for c in categorical:
        Xg[c] = Xg[c].where(Xg[c].isna(), Xg[c].astype(str).str.replace(r"\.0$", "", regex=True))
    pred = np.exp(bundle["model"].predict(Xg))
    outside = np.zeros(len(Xg), bool)
    for c, lim in bundle["max_distances"].items():
        outside |= Xg[c].to_numpy(float) > lim
    extra.update(n_cells=int(len(cells)), outside_share=float(outside.mean()),
                 median_cell=float(np.median(pred[~outside])), min_cell=float(pred[~outside].min()),
                 max_cell=float(pred[~outside].max()))
    bins = [0, 750, 1000, 1500, 2500, 5000, 10000, 1e9]
    labs = ["under 750", "750 to 1,000", "1,000 to 1,500", "1,500 to 2,500", "2,500 to 5,000", "5,000 to 10,000",
            "over 10,000"]
    cols = ["#e8f1fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#1c5cab", "#0d366b"]
    arr, ext = cell_raster(cells, meta, np.where(outside, np.nan, pred))
    grey, _ = cell_raster(cells, meta, np.where(outside, 1.0, np.nan))
    fig, ax = plt.subplots(figsize=(6.6, 7.0))
    ax.imshow(grey, extent=ext, cmap=ListedColormap(["#bdbcb6"]), interpolation="nearest")
    ax.imshow(arr, extent=ext, cmap=ListedColormap(cols), norm=BoundaryNorm(bins, len(cols)), interpolation="nearest")
    basemap(ax, "Predicted value of a typical parcel, TL per m²")
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(cols, labs)]
              + [Patch(color="#bdbcb6", label="outside training range")],
              loc="upper right", bbox_to_anchor=(1.13, 0.84), fontsize=7.5, title="TL per m²")
    save(fig, "map_value")

    # ------------------------------------------------------------------ worked examples (public places only)
    places = pd.read_csv(ROOT / "data" / "boundary" / "places.csv")
    inland = gpd.GeoSeries(gpd.points_from_xy(places.longitude, places.latitude), crs=4326).to_crs(32636)
    town = gpd.read_file(OSM_GPKG, layer="city_centre").to_crs(4326).geometry.iloc[0]
    # an inland village inside the district: the one furthest north that is still inside the training range
    cand = places.assign(x=inland.x, y=inland.y)
    cand = cand[inland.within(BOUNDARY.geometry.union_all()).to_numpy()]
    far_ok = []
    layers = DistanceLayers.load()
    d = layers.distances(cand.x, cand.y)
    ok = np.ones(len(cand), bool)
    for c, lim in bundle["max_distances"].items():
        ok &= d[c].to_numpy() <= lim
    far_ok = cand[ok & (d["dist_coast_m"].to_numpy() > 20_000)]
    village = far_ok.sort_values("y").iloc[len(far_ok) // 2]
    spots = [("Manavgat town centre", town.x, town.y),
             (f"{village['name']} (inland village)", float(village.longitude), float(village.latitude))]
    lon, lat = np.array([s_[1] for s_ in spots]), np.array([s_[2] for s_ in spots])
    px, py = to_projected(lon, lat)
    loc = location_features(lon, lat, layers, RasterLayers.around(px, py, RASTER_DIR))
    ex = loc.copy()
    for k, v in ref.items():
        ex[k] = v
    Xe = ex.reindex(columns=numeric + categorical)
    for c in categorical:
        Xe[c] = Xe[c].where(Xe[c].isna(), Xe[c].astype(str).str.replace(r"\.0$", "", regex=True))
    model = bundle["model"]
    prep, est = model.named_steps["prep"], model.named_steps["model"]
    Xt = pd.DataFrame(prep.transform(Xe), columns=prep.get_feature_names_out())
    steps = [1, 10, 50, 100, 250, 500, 750]
    staged = {n: est.predict(Xt, num_iteration=n) for n in steps}
    base = float(df[LOG_TARGET].mean())
    sv, _, sfe = shap_values(model, Xe, numeric, categorical)
    base_shap = float(est.predict(Xt, pred_contrib=True)[0, -1])
    full = model.predict(Xe)
    examples = []
    for i, (name, lo_, la_) in enumerate(spots):
        examples.append({
            "name": name, "pred": float(np.exp(full[i])), "log": float(full[i]),
            "low": float(np.exp(full[i] + bundle["log_residual_q10"])),
            "high": float(np.exp(full[i] + bundle["log_residual_q90"])),
            "features": {f: float(loc[f].iloc[i]) for f in (
                "night_lights", "dist_public_transport_m", "dist_park_m", "dist_coast_m", "dist_city_centre_m",
                "elevation_m")},
            "staged": {str(n): float(np.exp(staged[n][i])) for n in steps}})
    extra.update(examples=examples, base_log=base_shap, base_tl=float(np.exp(base_shap)), train_mean_log=base)

    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    xs = [0, *steps]
    for i, (c, e) in enumerate(zip((BLUE, ORANGE), examples)):
        ax.plot(xs, [np.exp(base_shap), *[e["staged"][str(n)] for n in steps]], "-o", color=c, lw=2, ms=4,
                label=e["name"])
        ax.annotate(f"{e['pred']:,.0f}", (750, e["pred"]), textcoords="offset points", xytext=(7, -3), fontsize=8)
    ax.set(xlabel="Number of trees added", ylabel="Predicted TL/m² (log scale)", yscale="log", xlim=(-15, 830))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_yticks([700, 1000, 2000, 5000, 10000, 20000])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="center right")
    save(fig, "staged")

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.6))
    for i, (ax, e) in enumerate(zip(axes, examples)):
        c = pd.Series(sv[i], index=sfe)
        c["Parcel area (both columns)"] = c.pop("area_m2") + c.pop("log_area_m2")
        top = c.reindex(c.abs().sort_values(ascending=False).index)[:7]
        parts = [*top.items(), ("All other features", c.sum() - top.sum())]
        level = base_shap
        for j, (f, v) in enumerate(parts):
            ax.barh(j, v, left=level, color=ORANGE if v > 0 else BLUE, height=0.65)
            ax.text(max(level, level + v) + 0.04, j, f"×{np.exp(v):.2f}", va="center", fontsize=7.5)
            level += v
        ax.set_yticks(range(len(parts)), [NAMES.get(f, f) for f, _ in parts], fontsize=7.5)
        ax.invert_yaxis()
        ax.axvline(base_shap, color=GREY, lw=1, ls="--")
        ax.axvline(level, color=INK, lw=1.2)
        ax.set_xlim(5.9, 10.9)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{e['name']}: from {np.exp(base_shap):,.0f} to {np.exp(level):,.0f} TL/m²", fontsize=9)
        extra["examples"][i]["shap"] = {f: float(v) for f, v in parts}
        assert abs(level - e["log"]) < 1e-6
    axes[1].set_xlabel("Predicted log price (each bar multiplies the price by the factor shown)")
    axes[0].legend(handles=[Patch(color=ORANGE, label="raises the value"), Patch(color=BLUE, label="lowers it"),
                            Line2D([], [], color=GREY, ls="--", label="starting point"),
                            Line2D([], [], color=INK, label="final prediction")], loc="center left", fontsize=7)
    fig.tight_layout()
    save(fig, "waterfall")

    # a small real decision tree, to explain what a tree is
    from sklearn.tree import DecisionTreeRegressor

    cols2 = ["night_lights", "area_m2", "dist_public_transport_m", "dist_park_m", "dist_coast_m", "elevation_m"]
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20).fit(df[cols2], df[LOG_TARGET])
    tr = tree.tree_

    def node(i):
        out = {"n": int(tr.n_node_samples[i]), "tl": float(np.exp(tr.value[i][0][0]))}
        if tr.children_left[i] >= 0:
            out.update(feature=cols2[tr.feature[i]], threshold=float(tr.threshold[i]),
                       left=node(tr.children_left[i]), right=node(tr.children_right[i]))
        return out

    extra["tree"] = node(0)
    (PROCESSED / "guide_extra.json").write_text(json.dumps(extra, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(extra, indent=1, ensure_ascii=True))


if __name__ == "__main__":
    main()
