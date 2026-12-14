"""Compare models: put the saved models side by side and let a visitor test them.

  SCOREBOARD        accuracy of every model on areas it had not seen, per test area, how sure the ranking is
  ONE PLACE         every model values the same parcel at the same place
  ONE FEATURE       how each model's estimate reacts when one feature changes (the rest held fixed)
  ON THE LISTINGS   each model's estimates for listings it had not seen, against their asking prices
  TEST IT YOURSELF  choose a model and its settings, run the spatial cross-validation live, keep a log of runs

Nothing here changes the model the other pages use (that is the menu at the top right).
"""

from __future__ import annotations

import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import shared
from valuation import retrain, valuer
from valuation.dataset import TARGET
from valuation.explain import MODEL_NOTES, NAMES, SCORES
from valuation.modelling import ModelSpec, block_ids, cross_validate, model_specs, predict_unit_price, quick_specs

ss = st.session_state
PROCESSED = shared.ROOT / "data" / "processed"
SECTIONS = ["Scoreboard", "One place, every model", "One feature at a time", "On the listings", "Test it yourself"]
GREY, INK = "#8a8984", "#20201e"
COLORS = {  # colour follows the model, never its rank (8 categorical hues + grey for the no-learning reference)
    "LightGBM": "#257de0", "Random Forest": "#f47230", "XGBoost": "#00b894", "Gradient Boosting": "#f2a600",
    "Ridge regression": "#ee7fac", "Extra Trees": "#008a17", "K-nearest neighbours": "#6a4ce2",
    "Decision tree": "#ec4647", "Baseline (mean)": GREY,
}
# Block bootstrap of the out-of-fold errors (scripts/guide_analysis.py, frozen data of 8 Dec, 4,000 draws)
BOOTSTRAP = [("Random Forest", 237, -230, 681, 83), ("XGBoost", 492, -32, 1011, 97)]
SWEEP = ["night_lights", "dist_coast_m", "dist_city_centre_m", "dist_public_transport_m", "dist_park_m",
         "elevation_m", "built_share", "area_m2", "ndvi", "far"]
QUARTERS = ["Cheapest quarter", "2nd quarter", "3rd quarter", "Dearest quarter"]
RATES = [0.005, 0.01, 0.012, 0.02, 0.05, 0.1, 0.2, 0.3]
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

catalog = shared.model_catalog()
if not catalog:
    st.error("No trained model yet. Run `scripts/build_dataset.py`, then `scripts/train_models.py`.",
             icon=":material/error:")
    st.stop()
names = [e["name"] for e in catalog]
by_name = {e["name"]: e for e in catalog}
color_scale = alt.Scale(domain=names, range=[COLORS.get(n, GREY) for n in names])


def scale_for(models: list[str]) -> alt.Scale:
    """The same colours, with a legend listing only the models shown."""
    return alt.Scale(domain=models, range=[COLORS.get(n, GREY) for n in models])
shipped = shared.model_bundle()


# ----------------------------------------------------------------------------- data (cached)
@st.cache_data(show_spinner=False)
def comparison_tables() -> pd.DataFrame:
    """Accuracy of every model: tuned ones from the main comparison, the others from the first screening."""
    frames = [pd.read_csv(PROCESSED / f) for f in ("model_comparison.csv", "quick_comparison.csv")
              if (PROCESSED / f).exists()]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates("Model", keep="first").set_index("Model")


@st.cache_resource(show_spinner="Loading the training data ...")
def training_rows() -> pd.DataFrame:
    return retrain.base_training()


@st.cache_data(max_entries=64, show_spinner="Measuring the place ...")
def place_features(lon: float, lat: float, parcel_items: tuple) -> pd.DataFrame:
    """The 40 features of one place (the same for every model), with the shipped model's columns."""
    return valuer.value_locations(lon, lat, dict(parcel_items), shared.model_bundle(), shared.distance_layers())


def estimate(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    return predict_unit_price(shared.bundle_named(name), frame)


def model_multiselect(key: str, default: list[str]) -> list[str]:
    ss.setdefault(key, [n for n in default if n in names])
    return st.multiselect("Models", names, key=key, max_selections=6,
                          help="Up to 6 at a time. Each model keeps the same colour on every chart.")


def nearest(options: list[float], value: float, log: bool = False) -> float:
    f = (lambda v: np.log(v)) if log else (lambda v: v)
    return min(options, key=lambda v: abs(f(v) - f(value)))


def identity_scatter(pts: pd.DataFrame, color) -> alt.Chart:
    lim = [float(pts[["Asking", "Estimate"]].min().min()) * 0.8, float(pts[["Asking", "Estimate"]].max().max()) * 1.25]
    scale = alt.Scale(type="log", domain=lim)
    line = alt.Chart(pd.DataFrame({"a": lim, "b": lim})).mark_line(color=INK, strokeWidth=1).encode(x="a:Q", y="b:Q")
    dots = alt.Chart(pts).mark_circle(size=22, opacity=0.6).encode(
        x=alt.X("Asking:Q", scale=scale, title="Asking TL/m² (log scale)"),
        y=alt.Y("Estimate:Q", scale=scale, title="Estimate TL/m² (log scale)"), color=color,
        tooltip=[alt.Tooltip("Asking:Q", format=",.0f"), alt.Tooltip("Estimate:Q", format=",.0f")])
    return line + dots


# ----------------------------------------------------------------------------- page
with st.container(border=True):
    st.subheader("Compare models", anchor=False)
    st.caption(f"{len(names)} models learned from the same 292 listings. See how accurate each one is on areas it "
               "had not seen, how they value the same place, how they react when one thing changes, and run the "
               "test yourself with your own settings. The other pages use the model chosen in the menu at the top "
               "right.")
section = st.segmented_control("Section", SECTIONS, default=SECTIONS[0], key="cm_section", required=True,
                               label_visibility="collapsed")

# ----------------------------------------------------------------------------- 1 scoreboard
if section == "Scoreboard":
    table = comparison_tables()
    rows = []
    for name in names:
        e = by_name[name]
        r = table.loc[name] if name in table.index else None
        folds = e.get("fold_r2") or []
        rows.append({
            "Model": name,
            "Settings": ("nothing to tune" if "nothing to tune" in e.get("setup", "")
                         else "tuned by search" if "tuned" in e.get("setup", "") else "default settings"),
            "R²": e.get("r2"), "RMSE": e.get("rmse_tl_m2"),
            "MAE": None if r is None else r["MAE (TL/m²)"], "MAPE": None if r is None else r["MAPE (%)"],
            "R² log": None if r is None else r["R² (log)"],
            "Worst area": min(folds) if folds else None, "Best area": max(folds) if folds else None,
        })
    board = pd.DataFrame(rows).sort_values("R²", ascending=False, ignore_index=True)
    left, right = st.columns([1.35, 1], gap="medium")
    with left, st.container(border=True, height="stretch"):
        shared.panel_title("Accuracy on areas the model had not seen")
        st.dataframe(
            board, hide_index=True, width="stretch", alt="Accuracy of every model under spatial cross-validation",
            column_config={
                "R²": st.column_config.NumberColumn("R²", format="%.3f", help=SCORES["r2"][1]),
                "RMSE": st.column_config.NumberColumn("RMSE, TL/m²", format="%,.0f", help=SCORES["rmse_tl_m2"][1]),
                "MAE": st.column_config.NumberColumn("MAE, TL/m²", format="%,.0f", help=SCORES["mae_tl_m2"][1]),
                "MAPE": st.column_config.NumberColumn("MAPE, %", format="%.1f", help=SCORES["mape_pct"][1]),
                "R² log": st.column_config.NumberColumn("R², log scale", format="%.3f", help=SCORES["r2_log"][1]),
                "Worst area": st.column_config.NumberColumn(format="%.2f", help="Lowest R² of the 5 test areas"),
                "Best area": st.column_config.NumberColumn(format="%.2f", help="Highest R² of the 5 test areas"),
            })
        st.caption("All scores come from spatial cross-validation: the district is cut into 2 km squares and whole "
                   "squares are hidden in turn, so every listing is estimated by a model that never saw its area. "
                   "Tuned models were tuned inside each training part only (nested), so the test stays honest. "
                   "Default-settings models were not tuned at all. Hover a column title for what it means.")
    with right, st.container(border=True, height="stretch"):
        shared.panel_title("R² in each of the 5 test areas")
        dots = pd.DataFrame([{"Model": n, "Test area": i + 1, "R²": v} for n in names
                             for i, v in enumerate(by_name[n].get("fold_r2") or []) if v > -1.5])
        if len(dots):
            order = board["Model"].tolist()
            base = alt.Chart(dots).encode(y=alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
                                          color=alt.Color("Model:N", scale=color_scale, legend=None))
            chart = (base.mark_rule(strokeWidth=2, opacity=0.5).encode(x="min(R²):Q", x2="max(R²):Q")
                     + base.mark_point(filled=True, size=60, opacity=0.9).encode(
                         x=alt.X("R²:Q", scale=alt.Scale(domain=[-1.5, 1]), title="R² of one test area"),
                         tooltip=["Model", "Test area", alt.Tooltip("R²:Q", format=".2f")])
                     + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=GREY, strokeDash=[4, 3]).encode(x="x:Q"))
            st.altair_chart(chart.properties(height=320), alt="R² of every model in each spatial test area")
            st.caption("Each dot is one test area; the line spans the worst and the best. The top tree models "
                       "overlap: which one wins depends on the area tested. The dashed line is R² = 0 (no better "
                       "than the average). Values below −1.5 are not drawn (Ridge collapses in one area).")

    with st.container(border=True):
        shared.panel_title("Why LightGBM is the default, and how sure that is")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown("The rule, written into the training script before the results were known: **among the "
                        "tuned models, keep the one with the highest R² in TL/m²**. LightGBM scored 0.671, Random "
                        "Forest 0.646 and XGBoost 0.618, and LightGBM was best in 4 of the 5 test areas.")
            st.markdown("**But the gap is small.** Redrawing the 144 test squares at random 4,000 times (a block "
                        "bootstrap) shows how much the ranking depends on which listings happened to be collected:")
            st.table(pd.DataFrame([{"Compared with LightGBM": m, "Extra RMSE, TL/m²": f"+{g:,}",
                                    "95 % interval": f"{lo:+,} to {hi:+,}", "LightGBM better in": f"{p} % of draws"}
                                   for m, g, lo, hi, p in BOOTSTRAP]).set_index("Compared with LightGBM"),
                     border="horizontal", alt="Block bootstrap of the RMSE gap between LightGBM and the others")
        with c2:
            st.warning("Against Random Forest the interval includes zero: with 292 listings, LightGBM's lead is not "
                       "statistically clear. Against XGBoost it is borderline. Untuned Gradient Boosting even scored "
                       "higher (0.693), but it was neither tuned nor tested with the nested method, so it is not a "
                       "fair match. The firm result is about the **family**: tree ensembles work for this problem, "
                       "linear models do not in money terms, and more listings would help more than switching "
                       "between tree models.", title="The honest reading", icon=":material/balance:")
    with st.container(border=True):
        shared.panel_title("How each model works")
        cols = st.columns(3, gap="medium")
        for i, name in enumerate(names):
            kind, how, behaved = MODEL_NOTES.get(name, ("", "", ""))
            with cols[i % 3]:
                st.markdown(f"**{name}** · {kind}")
                st.caption(f"{how}  \n**On our data:** {behaved}")

# ----------------------------------------------------------------------------- 2 and 3: choose a place
elif section in SECTIONS[1:3]:
    listings = shared.listings(shipped).dropna(subset=["latitude", "longitude"])
    by_id = listings.set_index("point_id", drop=False)
    places = shared.places().dropna(subset=["latitude", "longitude"]).sort_values("name")
    reference = shipped.get("reference_parcel", {})
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1.3, 1.6], vertical_alignment="bottom")
        kind = c1.segmented_control("Place", ["A listing", "A village or mahalle"], default="A listing",
                                    key="cm_place_kind", required=True)
        if kind == "A listing":
            pid = c2.selectbox("Listing", listings["point_id"].tolist(), key="cm_pid",
                               format_func=lambda p: f"{p} · {by_id.at[p, 'neighbourhood']} · {by_id.at[p, 'zoning']}")
            row = by_id.loc[pid]
            lon, lat = float(row.longitude), float(row.latitude)
            parcel = {k: (None if pd.isna(row[k]) else row[k]) for k in valuer.PARCEL_FIELDS}
            asking = float(row.unit_tl_m2)
            c3.caption(f"Listing {pid}: {row.zoning}, {row.area_m2:,.0f} m², asking {asking:,.0f} TL/m². The models "
                       "value it with its own details.")
        else:
            pname = c2.selectbox("Village or mahalle", places["name"].tolist(), key="cm_place")
            prow = places[places["name"] == pname].iloc[0]
            lon, lat = float(prow.longitude), float(prow.latitude)
            parcel, asking = valuer.default_parcel(shipped), None
            c3.caption(f"The typical parcel ({reference.get('area_m2', 0):,.0f} m², {reference.get('zoning')}, "
                       f"{reference.get('title_deed')}) placed at the {pname} village / mahalle point.")
    if not valuer.inside(shared.boundary(), lon, lat):
        st.warning("This point is outside the district.", icon=":material/wrong_location:")
        st.stop()
    frame = place_features(lon, lat, tuple(sorted(parcel.items())))

    # ------------------------------------------------------------------------- 2 one place
    if section == "One place, every model":
        rows = []
        for name in names:
            p = estimate(name, frame).iloc[0]
            rows.append({"Model": name, "Estimate": p.pred_tl_m2, "Low": p.low_tl_m2, "High": p.high_tl_m2,
                         "Outside range": bool(p.extrapolated)})
        res = pd.DataFrame(rows).sort_values("Estimate", ascending=False, ignore_index=True)
        left, right = st.columns([1.5, 1], gap="medium")
        with left, st.container(border=True, height="stretch"):
            shared.panel_title("Estimated price per m² at this place")
            base = alt.Chart(res).encode(y=alt.Y("Model:N", sort=res["Model"].tolist(), title=None, axis=alt.Axis(labelLimit=220)),
                                         color=alt.Color("Model:N", scale=color_scale, legend=None))
            xs = alt.Scale(type="log")
            chart = (base.mark_rule(strokeWidth=3, opacity=0.35).encode(
                         x=alt.X("Low:Q", scale=xs, title="TL per m² (log scale)"), x2="High:Q")
                     + base.mark_point(filled=True, size=110, opacity=1).encode(
                         x=alt.X("Estimate:Q", scale=xs),
                         tooltip=["Model", alt.Tooltip("Estimate:Q", format=",.0f"),
                                  alt.Tooltip("Low:Q", format=",.0f", title="80 % range from"),
                                  alt.Tooltip("High:Q", format=",.0f", title="80 % range to")]))
            if asking:
                chart += alt.Chart(pd.DataFrame({"x": [asking]})).mark_rule(
                    color=INK, strokeDash=[5, 3], strokeWidth=1.5).encode(x="x:Q")
            st.altair_chart(chart.properties(height=330), alt="Every model's estimate at the chosen place")
            st.caption("Dot: the estimate. Bar: its 80 % range (8 in 10 listings the model had not seen asked a "
                       "price inside it)." + (" Dashed line: the listing's asking price. The listing was part of "
                                              "the training data here; the scoreboard uses honest out-of-fold "
                                              "estimates." if asking else ""))
        with right, st.container(border=True, height="stretch"):
            shared.panel_title("In numbers")
            st.dataframe(res, hide_index=True, width="stretch", alt="Every model's estimate and range at the place",
                         column_config={"Estimate": st.column_config.NumberColumn("TL/m²", format="%,.0f"),
                                        "Low": st.column_config.NumberColumn("80 % from", format="%,.0f"),
                                        "High": st.column_config.NumberColumn("80 % to", format="%,.0f"),
                                        "Outside range": st.column_config.CheckboxColumn(
                                            help="Farther from some mapped feature than any listing the models "
                                                 "learned from: the estimate is a guess")})
            trees = res[res["Model"].isin(["LightGBM", "Random Forest", "XGBoost"])]["Estimate"]
            if len(trees) >= 2:
                st.caption(f"The three tuned tree models differ by {trees.max() / trees.min() * 100 - 100:.0f} % "
                           "here. Compare that with the width of each 80 % range: good models usually disagree less "
                           "than any one of them is uncertain.")

    # ------------------------------------------------------------------------- 3 one feature
    else:
        train = training_rows()
        c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
        feat = c1.selectbox("Feature to change", SWEEP, key="cm_feature", format_func=lambda c: NAMES.get(c, c),
                            help="Everything else stays as measured at the chosen place.")
        with c2:
            chosen = model_multiselect("cm_sweep_models", ["LightGBM", "Random Forest", "Ridge regression",
                                                           "Decision tree"])
        values = train[feat].dropna().to_numpy(float)
        lo, hi = np.quantile(values, [0.01, 0.99])
        grid = np.geomspace(max(lo, 50.0), hi, 60) if feat == "area_m2" else np.linspace(lo, hi, 60)
        sweep = pd.concat([frame] * len(grid), ignore_index=True)
        sweep[feat] = grid
        if feat == "area_m2":
            sweep["log_area_m2"] = np.log(grid)
        label = NAMES.get(feat, feat)
        with st.container(border=True):
            shared.panel_title(f"Estimate as {label.lower()} changes, everything else fixed")
            if not chosen:
                st.info("Choose at least one model.", icon=":material/info:")
            else:
                curves = pd.concat([pd.DataFrame({"value": grid, "Model": n,
                                                  "TL/m²": estimate(n, sweep)["pred_tl_m2"].to_numpy()})
                                    for n in chosen], ignore_index=True)
                here = float(frame[feat].iloc[0])
                xs = alt.Scale(type="log") if feat == "area_m2" else alt.Scale(zero=False)
                layers = [
                    alt.Chart(curves).mark_line(strokeWidth=2).encode(
                        x=alt.X("value:Q", scale=xs, title=label),
                        y=alt.Y("TL/m²:Q", scale=alt.Scale(type="log"), title="Estimated TL per m² (log scale)"),
                        color=alt.Color("Model:N", scale=scale_for(chosen), title=None, legend=alt.Legend(orient="top")),
                        tooltip=["Model", alt.Tooltip("value:Q", format=",.2f", title=label),
                                 alt.Tooltip("TL/m²:Q", format=",.0f")]),
                    alt.Chart(pd.DataFrame({"value": values[(values >= lo) & (values <= hi)]})).mark_tick(
                        color=GREY, opacity=0.5, thickness=1, size=10).encode(x=alt.X("value:Q", scale=xs),
                                                                              y=alt.value(0)),
                ]
                if lo <= here <= hi:
                    layers.append(alt.Chart(pd.DataFrame({"value": [here]})).mark_rule(
                        color=INK, strokeDash=[5, 3]).encode(x="value:Q"))
                st.altair_chart(alt.layer(*layers).properties(height=380),
                                alt=f"Each model's estimate as {label} varies")
                st.caption("Grey ticks at the top: the values of the 292 training listings. Dashed line: the value at "
                           "the chosen place. What to look for: tree models move in **steps** and go flat where no "
                           "listing taught them anything; Ridge follows a **straight line** on this log scale and "
                           "keeps going, which is how it produced impossible prices; the single decision tree jumps in "
                           "a few big steps; the baseline is flat because it ignores every feature.")

# ----------------------------------------------------------------------------- 4 on the listings
elif section == "On the listings":
    chosen = model_multiselect("cm_listing_models", ["LightGBM", "Random Forest", "Ridge regression",
                                                     "Baseline (mean)"])
    frames = []
    for name in chosen:
        lst = shared.listings(shared.bundle_named(name)).dropna(subset=["oof_tl_m2", "unit_tl_m2"])
        frames.append(pd.DataFrame({"Model": name, "Listing": lst["point_id"], "Asking": lst["unit_tl_m2"],
                                    "Estimate": lst["oof_tl_m2"]}))
    if not frames:
        st.info("Choose at least one model.", icon=":material/info:")
        st.stop()
    pts = pd.concat(frames, ignore_index=True)
    pts["Error %"] = (pts["Estimate"] / pts["Asking"] - 1) * 100
    with st.container(border=True):
        shared.panel_title("Estimate against asking price, for listings each model had not seen")
        lim = [float(pts[["Asking", "Estimate"]].min().min()) * 0.8,
               float(pts[["Asking", "Estimate"]].max().max()) * 1.25]
        scale = alt.Scale(type="log", domain=lim)
        line = alt.Chart().mark_line(color=INK, strokeWidth=1).encode(x="Asking:Q", y="Asking:Q")
        dots = alt.Chart().mark_circle(size=22, opacity=0.65).encode(
            x=alt.X("Asking:Q", scale=scale, title="Asking TL/m² (log scale)"),
            y=alt.Y("Estimate:Q", scale=scale, title="Estimate TL/m² (log scale)"),
            color=alt.Color("Model:N", scale=color_scale, legend=None),
            tooltip=["Model", "Listing", alt.Tooltip("Asking:Q", format=",.0f"),
                     alt.Tooltip("Estimate:Q", format=",.0f"), alt.Tooltip("Error %:Q", format="+.0f")])
        chart = alt.layer(line, dots, data=pts).properties(width=230, height=230).facet(
            facet=alt.Facet("Model:N", sort=chosen, title=None), columns=min(len(chosen), 4))
        st.altair_chart(chart, alt="Out-of-fold estimate against asking price, one panel per model")
        st.caption("Each dot is a listing, estimated while its whole 2 km area was hidden from training. On the black "
                   "line the estimate equals the asking price. A flat row of dots means the model answers almost "
                   "the same thing everywhere (the baseline).")
    pts["Quarter"] = pd.cut(pts.groupby("Model")["Asking"].rank(method="first", pct=True), [0, 0.25, 0.5, 0.75, 1],
                            labels=QUARTERS)
    bands = pts.assign(abs_err=pts["Error %"].abs()).groupby(["Model", "Quarter"], observed=True).agg(
        typical=("Error %", lambda e: (np.exp(np.log1p(e / 100).mean()) - 1) * 100),
        size=("abs_err", "median")).reset_index()
    c1, c2 = st.columns(2, gap="medium")
    for col, field, title, note in (
            (c1, "typical", "Too high (+) or too low (−), by price level",
             "Geometric-mean error in each quarter of asking prices. Most models over-estimate cheap land and "
             "under-estimate dear land: with limited information they pull towards the middle."),
            (c2, "size", "Size of the error, by price level",
             "Median absolute error, in % of the asking price. The scale is stretched near zero so that small "
             "and very large errors (the baseline) fit on one chart.")):
        with col, st.container(border=True, height="stretch"):
            shared.panel_title(title)
            bar = alt.Chart(bands).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("Quarter:N", title=None, sort=QUARTERS, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("Model:N", sort=chosen),
                y=alt.Y(f"{field}:Q", title="% of the asking price (stretched scale)",
                        scale=alt.Scale(type="symlog", constant=10)),
                color=alt.Color("Model:N", scale=scale_for(chosen), title=None, legend=alt.Legend(orient="top")),
                tooltip=["Model", "Quarter", alt.Tooltip(f"{field}:Q", format="+.0f" if field == "typical" else ".0f")])
            st.altair_chart(bar.properties(height=260), alt=title)
            st.caption(note)

# ----------------------------------------------------------------------------- 5 test it yourself
else:
    train = training_rows()
    numeric, categorical = shipped["numeric"], shipped["categorical"]
    specs = {**quick_specs(), **model_specs()}
    testable = [n for n in names if n in specs]
    left, right = st.columns([1, 1.7], gap="medium")
    with left, st.container(border=True):
        shared.panel_title("Your test")
        name = st.selectbox("Model", testable, key="cm_test_model",
                            help="The same algorithms as the saved models. Change their settings below; the sliders "
                                 "start at the saved model's settings.")
        saved = (shared.bundle_named(name) or {}).get("params") or {}
        with st.form("cm_test"):
            p: dict = {}
            if name in ("LightGBM", "XGBoost", "Gradient Boosting"):
                trees0 = {"LightGBM": 400, "XGBoost": 400, "Gradient Boosting": 100}[name]
                p["n_estimators"] = st.slider("Number of trees", 10, 1500, int(saved.get("n_estimators", trees0)),
                                              step=10, help="How many trees are added one after another.")
                p["learning_rate"] = st.select_slider(
                    "Learning rate", RATES, value=nearest(RATES, float(saved.get("learning_rate", 0.1)), log=True),
                    help="How much of each new tree's correction is kept. Small = many careful steps.")
                if name == "LightGBM":
                    p["num_leaves"] = st.slider("Leaves per tree", 2, 64, int(saved.get("num_leaves", 31)),
                                                help="Most end points a tree may have: its complexity.")
                    p["min_child_samples"] = st.slider("Fewest listings in a leaf", 1, 40,
                                                       int(saved.get("min_child_samples", 20)))
                else:
                    depth0 = 3 if name == "Gradient Boosting" else 6
                    p["max_depth"] = st.slider("Tree depth", 1, 10, int(saved.get("max_depth", depth0)),
                                               help="How many questions in a row a tree may ask.")
            elif name in ("Random Forest", "Extra Trees", "Decision tree"):
                if name != "Decision tree":
                    p["n_estimators"] = st.slider("Number of trees", 10, 1000, 500 if name == "Random Forest" else 100,
                                                  step=10, help="How many independent trees are averaged.")
                depth = st.slider("Tree depth (0 = no limit)", 0, 30, int(saved.get("max_depth") or 0),
                                  help="How many questions in a row a tree may ask. No limit = grow until pure.")
                p["max_depth"] = depth or None
                p["min_samples_leaf"] = st.slider("Fewest listings in a leaf", 1, 30,
                                                  int(saved.get("min_samples_leaf", 1)))
            elif name == "Ridge regression":
                p["alpha"] = st.select_slider("Penalty strength (alpha)", ALPHAS,
                                              value=nearest(ALPHAS, float(saved.get("alpha", 1.0)), log=True),
                                              help="How strongly large weights are punished.")
            elif name == "K-nearest neighbours":
                p["n_neighbors"] = st.slider("Neighbours averaged", 1, 40, 5)
            method = st.segmented_control(
                "How to test", ["Spatial blocks", "Random split"], default="Spatial blocks", key="cm_method",
                required=True, help="Spatial blocks hide whole squares of the map (honest for new areas). A random "
                                    "split hides scattered listings, so a test listing often has its neighbour in "
                                    "training and the score looks better than it really is.")
            block_km = st.slider("Block size, km", 0.5, 10.0, 2.0, step=0.5,
                                 help="Size of the squares hidden together (spatial blocks only).")
            go = st.form_submit_button("Run the test", type="primary", icon=":material/play_arrow:", width="stretch")
        st.caption(f"{len(train)} listings in 5 rounds: train on 4 parts, estimate the 5th, rotate. The settings are "
                   "fixed (no search), so a run takes a few seconds.")

    if go:
        spec0 = specs[name]
        extra = ({k: saved[k] for k in ("subsample", "subsample_freq", "colsample_bytree", "reg_lambda") if k in saved}
                 if name == "LightGBM" else {})
        params = {**extra, **p}
        spec = ModelSpec(name, lambda: spec0.make().set_params(**params), scale=spec0.scale)
        groups = (block_ids(train["x"], train["y"], block_km * 1000) if method == "Spatial blocks"
                  else np.arange(len(train)))
        t0 = time.time()
        with st.spinner(f"Testing {name} ..."):
            summary, oof = cross_validate(spec, train, numeric, categorical, groups, tune=False)
        run = {"Run": len(ss.get("cm_runs", [])) + 1, "Model": name,
               "Test": method + (f", {block_km:g} km" if method == "Spatial blocks" else ""),
               "Settings": ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in p.items())
               or "default", "R²": summary["r2"], "RMSE": summary["rmse_tl_m2"], "MAE": summary["mae_tl_m2"],
               "R² log": summary["r2_log"], "Seconds": time.time() - t0}
        ss.cm_runs = [*ss.get("cm_runs", []), run]
        ss.cm_last = {"run": run, "asking": train[TARGET].to_numpy(float), "estimate": np.exp(oof)}

    with right:
        last = ss.get("cm_last")
        if last is None:
            st.info("Choose a model and its settings, then press **Run the test**. Ideas: LightGBM with fewer or "
                    "more leaves; Random Forest limited to depth 3; the same model with a random split instead of "
                    "spatial blocks, to see how much a careless test flatters a model.", icon=":material/science:")
        else:
            run = last["run"]
            ref = by_name.get(run["Model"], {})
            with st.container(border=True):
                shared.panel_title(f"Run {run['Run']}: {run['Model']}, {run['Test']}")
                with st.container(horizontal=True):
                    st.metric("R²", f"{run['R²']:.3f}", border=True, help=SCORES["r2"][1],
                              delta=None if ref.get("r2") is None else f"{run['R²'] - ref['r2']:+.3f} vs saved")
                    st.metric("RMSE, TL/m²", f"{run['RMSE']:,.0f}", border=True, help=SCORES["rmse_tl_m2"][1],
                              delta=None if ref.get("rmse_tl_m2") is None else
                              f"{run['RMSE'] - ref['rmse_tl_m2']:+,.0f} vs saved", delta_color="inverse")
                    st.metric("MAE, TL/m²", f"{run['MAE']:,.0f}", border=True, help=SCORES["mae_tl_m2"][1])
                    st.metric("R², log scale", f"{run['R² log']:.3f}", border=True, help=SCORES["r2_log"][1])
                st.caption("\"vs saved\": the difference from the saved model's score (2 km spatial blocks). That "
                           "score came from nested tuning, where the settings were chosen again inside each round, "
                           "so a run with fixed settings lands slightly apart even with the same numbers (LightGBM: "
                           "0.665 here against 0.671).")
                pts = pd.DataFrame({"Asking": last["asking"], "Estimate": last["estimate"]})
                st.altair_chart(identity_scatter(pts, alt.value(COLORS.get(run["Model"], GREY))).properties(height=300),
                                alt="Estimate against asking price in this run")
            with st.container(border=True):
                with st.container(horizontal=True, vertical_alignment="center"):
                    shared.panel_title("Your runs")
                    st.space("stretch")
                    if st.button("Clear", icon=":material/delete_sweep:", key="cm_clear", type="tertiary"):
                        ss.pop("cm_runs", None)
                        ss.pop("cm_last", None)
                        st.rerun()
                st.dataframe(pd.DataFrame(ss.get("cm_runs", [])), hide_index=True, width="stretch",
                             alt="Every test run in this session",
                             column_config={"R²": st.column_config.NumberColumn(format="%.3f"),
                                            "RMSE": st.column_config.NumberColumn("RMSE, TL/m²", format="%,.0f"),
                                            "MAE": st.column_config.NumberColumn("MAE, TL/m²", format="%,.0f"),
                                            "R² log": st.column_config.NumberColumn(format="%.3f"),
                                            "Settings": st.column_config.TextColumn(width="medium"),
                                            "Seconds": st.column_config.NumberColumn(format="%.0f")})
