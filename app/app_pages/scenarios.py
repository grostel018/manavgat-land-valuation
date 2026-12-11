"""Scenarios: change a parcel's emsal, gabari, zoning or title deed, or add a park, a bus / metro station, a school,
a hospital, a hotel or a main road on the map, and see the predicted value before and after.

  SCENARIO (left)  1 the parcel, 2 changes to the parcel, 3 new features (click the map), map layers
  MAP (centre)     the change of the typical parcel's value in every grid cell, the new features, the parcel
  RESULT (right)   before / after for the parcel, what changed, the change map in numbers, download

New features are added to the OpenStreetMap distance layers, so every location near them gets new distance
features and is predicted again (valuation.scenario), with the active model.
"""

from __future__ import annotations

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import maplayers
import shared
from valuation import scenario, valuer
from valuation.features import DISTANCE_LAYERS

ss = st.session_state
MAP_HEIGHT, TOOLBAR_HEIGHT = 560, 49  # as on the other pages: the side panels end level with the map
PARCEL_KEYS = {"zoning": "sc_zoning", "far": "sc_far", "max_height_m": "sc_height", "title_deed": "sc_title"}
MODES = ["Place the parcel", "Add a feature"]

bundle = shared.active_model()
if bundle is None:
    st.error("No trained model yet. Run `scripts/build_dataset.py`, then `scripts/train_models.py`.",
             icon=":material/error:")
    st.stop()
info = valuer.model_info(bundle)
key = shared.model_key(bundle)
listings = shared.listings(bundle).dropna(subset=["latitude", "longitude"])
by_id = listings.set_index("point_id", drop=False)
g = shared.grid_cells()
categories = bundle.get("categories", {})


# ----------------------------------------------------------------------------- state
def clean(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def base_parcel() -> dict:
    """The parcel's details before any change: the chosen listing's, else the model's typical parcel."""
    p = ss.get("sc_parcel") or {}
    if p.get("id") in by_id.index:
        row = by_id.loc[p["id"]]
        return {k: clean(row[k]) for k in ("area_m2", "zoning", "far", "max_height_m", "title_deed", "listed_by")}
    return valuer.default_parcel(bundle)


def reset_parcel_changes() -> None:
    before = base_parcel()
    for field, k in PARCEL_KEYS.items():
        ss[k] = clean(before.get(field))


def place(lat: float, lon: float, pid: str | None = None) -> None:
    ss.sc_parcel = {"lat": lat, "lon": lon, "id": pid}
    reset_parcel_changes()


def on_pick() -> None:
    if ss.sc_pick:
        row = by_id.loc[ss.sc_pick]
        place(float(row.latitude), float(row.longitude), ss.sc_pick)


def finish_road() -> None:
    if len(ss.sc_draft) >= 2:
        ss.sc_features = [*ss.sc_features, {"kind": "Main road", "coords": list(ss.sc_draft)}]
    ss.sc_draft = []


def remove_last() -> None:
    if ss.sc_draft:
        ss.sc_draft = ss.sc_draft[:-1]
    elif ss.sc_features:
        ss.sc_features = ss.sc_features[:-1]


def clear_features() -> None:
    ss.sc_features, ss.sc_draft = [], []


if "sc_features" not in ss:
    ss.sc_features, ss.sc_draft, ss.sc_parcel, ss.sc_pick = [], [], None, None
    reset_parcel_changes()
if "sc_pending" in ss:  # a map click from the last run, applied before the widgets are drawn
    kind, lat, lon = ss.pop("sc_pending")
    if kind == "parcel":
        pid = valuer.nearest_listing(listings, lon, lat, max_m=30.0)
        place(lat, lon, pid)
        ss.sc_pick = pid
    elif kind == "Main road":
        ss.sc_draft = [*ss.sc_draft, (lat, lon)]
    else:
        ss.sc_features = [*ss.sc_features, {"kind": kind, "coords": [(lat, lon)]}]

features = [scenario.NewFeature(f["kind"], [tuple(c) for c in f["coords"]]) for f in ss.sc_features]
signature = tuple((f.kind, tuple(f.coords)) for f in features)


@st.cache_data(max_entries=32, show_spinner="Predicting the district with the new features ...")
def changes_for(model: str, _bundle: dict, sig: tuple) -> pd.DataFrame:
    cells, _ = shared.grid_cells()
    return scenario.cell_changes(_bundle, cells, [scenario.NewFeature(k, list(c)) for k, c in sig])


@st.cache_data(max_entries=64, show_spinner="Valuing the parcel before and after ...")
def parcel_for(model: str, _bundle: dict, lat: float, lon: float, before: tuple, after: tuple, sig: tuple):
    return scenario.parcel_before_after(lon, lat, dict(before), dict(after),
                                        [scenario.NewFeature(k, list(c)) for k, c in sig], _bundle,
                                        shared.distance_layers())


def options(field: str, current) -> list:
    opts = list(categories.get(field, []))
    if current and current not in opts:
        opts.append(current)
    return opts


# ----------------------------------------------------------------------------- panels
left, map_col, right = st.columns([1.2, 3.2, 1.7], gap="small")

with left, st.container(border=True, height=MAP_HEIGHT + TOOLBAR_HEIGHT):
    shared.panel_title("What if ...?")
    shared.section("1. Choose a parcel")
    st.selectbox("Start from a listing", listings["point_id"].tolist(), key="sc_pick", on_change=on_pick,
                 placeholder="A listing, or click the map", label_visibility="collapsed",
                 format_func=lambda pid: f"{pid} · {by_id.at[pid, 'neighbourhood']} · {by_id.at[pid, 'zoning']}")
    shared.section("2. Change the parcel")
    before = base_parcel()
    c1, c2 = st.columns(2)
    c1.selectbox("Zoning", options("zoning", ss.get("sc_zoning")), key="sc_zoning",
                 help="The legal use of the land: what may be built on it.")
    c2.selectbox("Title deed", options("title_deed", ss.get("sc_title")), key="sc_title",
                 help="Separate title: the whole plot. Shared title (hisseli): a share of a bigger parcel.")
    c1.number_input("Emsal", min_value=0.0, max_value=5.0, step=0.05, format="%.2f", key="sc_far",
                    placeholder="Not stated",
                    help="Floor area ratio: floor area allowed ÷ plot area. Most ads do not state it, so the model "
                         "learned little from it and changing it moves the value very little.")
    c2.number_input("Gabari (m)", min_value=0.0, max_value=100.0, step=0.5, format="%.1f", key="sc_height",
                    placeholder="Not stated", help="The tallest building allowed, in metres (rarely stated).")
    st.button("Undo parcel changes", icon=":material/undo:", on_click=reset_parcel_changes, width="stretch")
    shared.section("3. Add something nearby")
    mode = st.segmented_control("A click on the map will", MODES, default=MODES[0], key="sc_mode",
                                width="stretch") or MODES[0]
    kind = st.selectbox("What to add", list(scenario.FEATURE_TYPES), key="sc_kind", disabled=mode != MODES[1],
                        help="Click the map to place it. A road takes two or more clicks, then Finish road.")
    if mode == MODES[1] and kind == "Main road":
        st.caption(f"Road: {len(ss.sc_draft)} point(s) clicked")
        st.button("Finish road", icon=":material/check:", on_click=finish_road, disabled=len(ss.sc_draft) < 2,
                  width="stretch")
    if features or ss.sc_draft:
        counts = pd.Series([f.kind for f in features], dtype=object).value_counts()
        st.caption("Added: " + (", ".join(f"{n} × {k}" for k, n in counts.items()) if len(counts) else "none yet"))
        with st.container(horizontal=True, gap="small"):
            st.button("Remove last", icon=":material/backspace:", on_click=remove_last, width="stretch")
            st.button("Clear all", icon=":material/delete_sweep:", on_click=clear_features, width="stretch")
    st.divider()
    shared.section("Map layers")
    st.selectbox("Background map", ["Streets", "Satellite", "None"], key="sc_basemap",
                 help="Street map or satellite photo from the internet, optional. With None the map uses "
                      "only the app's own local layers.")
    show_change = st.checkbox("Map of value changes", value=True, key="sc_show_change", disabled=g is None,
                              help=f"How much the typical parcel's estimate changes, in %, in every "
                                   f"{shared.grid_cell_label()} square, because of what you added.")
    show_boundary = st.checkbox("District boundary", value=True, key="sc_show_boundary")
    osm_on = [layer for layer in ("main_roads", "coast")
              if st.checkbox(maplayers.OSM_STYLE[layer][0], value=True, key=f"sc_osm_{layer}")]

after = {**before, **{field: clean(ss.get(k)) for field, k in PARCEL_KEYS.items()}}
changes = changes_for(key, bundle, signature) if (g is not None and features) else None

with map_col:
    hint = ("Click the map to place the parcel" if mode == MODES[0] else
            f"Click the map to add: {kind}" + (" (click points, then Finish road)" if kind == "Main road" else ""))
    st.markdown(f"**{hint}** · {len(features)} new feature(s)")
    layer = None
    if show_change and changes is not None:
        cells, meta = g
        layer = maplayers.change_layer(f"{key}|{signature}", changes["change_pct"], cells, meta,
                                       "Change in the typical parcel's TL/m²")
    fmap, legend = maplayers.base_map(shared.MANAVGAT_CENTER, ss.get("sc_basemap") or "None",
                                      shared.boundary_geojson() if show_boundary else None, osm_on, layer,
                                      bounds=shared.district_bounds())
    drawn = folium.FeatureGroup(name="Scenario features").add_to(fmap)
    used = set()
    for f in features:
        color = maplayers.OSM_STYLE[f.layer][1]
        used.add(f.kind)
        if f.kind == "Main road":
            folium.PolyLine(f.coords, color=color, weight=5, opacity=0.9, tooltip="New main road").add_to(drawn)
        else:
            folium.CircleMarker(f.coords[0], radius=8, color="#FFFFFF", weight=2, fill=True, fill_color=color,
                                fill_opacity=1, tooltip=f"New {f.kind.lower()}").add_to(drawn)
    if ss.sc_draft:
        folium.PolyLine(ss.sc_draft, color="#3A3F45", weight=3, dash_array="6 6").add_to(drawn)
        for c in ss.sc_draft:
            folium.CircleMarker(c, radius=3, color="#3A3F45", fill=True, fill_opacity=1).add_to(drawn)
    if used:
        legend.append(("New features", [(maplayers.OSM_STYLE[scenario.FEATURE_TYPES[k][0]][1], k,
                                         "line" if k == "Main road" else "dot") for k in scenario.FEATURE_TYPES
                                        if k in used]))
    if ss.sc_parcel:
        folium.CircleMarker((ss.sc_parcel["lat"], ss.sc_parcel["lon"]), radius=10, color=maplayers.SELECTED_COLOR,
                            weight=3, fill=True, fill_opacity=0.2, tooltip="The parcel").add_to(fmap)
    maplayers.finish_map(fmap, legend)

    out = st_folium(fmap, key="sc_map", height=MAP_HEIGHT, use_container_width=True,
                    returned_objects=["last_clicked"]) or {}
    click = out.get("last_clicked")
    click = (round(click["lat"], 6), round(click["lng"], 6)) if click else None
    if click and click != ss.get("sc_seen_click"):
        ss.sc_seen_click = click
        ss.sc_pending = ("parcel" if mode == MODES[0] else kind, click[0], click[1])
        st.rerun()
    st.caption(f"Model: {info.name} · the map of value changes shows the typical parcel (median area, most common "
               "zoning) in every square; your parcel's own result is on the right")

with right, st.container(border=True, height=MAP_HEIGHT + TOOLBAR_HEIGHT):
    shared.panel_title("Result")
    p = ss.sc_parcel
    parcel_ok = p is not None and valuer.inside(shared.boundary(), p["lon"], p["lat"])
    if p is None:
        st.markdown("Choose a listing or click the map to place a parcel, then change it or add features.")
    elif not parcel_ok:
        st.warning("This point is outside Manavgat district, the area the model was trained on.",
                   icon=":material/wrong_location:")
    else:
        res = parcel_for(key, bundle, p["lat"], p["lon"], tuple(sorted(before.items())),
                         tuple(sorted(after.items())), signature)
        b, a = res.iloc[0], res.iloc[1]
        area = before.get("area_m2") or 0.0
        delta = (a.pred_tl_m2 / b.pred_tl_m2 - 1) * 100
        st.caption(f"{'Listing ' + p['id'] if p.get('id') else 'Location'} · {p['lat']:.5f}, {p['lon']:.5f} · "
                   f"{area:,.0f} m²")
        m1, m2 = st.columns(2)
        moved_parcel = abs(delta) >= 0.05
        m1.metric("Before, TL/m²", f"{b.pred_tl_m2:,.0f}")
        m2.metric("After, TL/m²", f"{a.pred_tl_m2:,.0f}", delta=f"{delta:+.1f} %" if moved_parcel else None)
        m1.metric("Before, parcel TL", f"{b.pred_tl_m2 * area:,.0f}")
        m2.metric("After, parcel TL", f"{a.pred_tl_m2 * area:,.0f}",
                  delta=f"{(a.pred_tl_m2 - b.pred_tl_m2) * area:+,.0f} TL" if moved_parcel else None)
        if bool(a.extrapolated):
            st.warning("After the change, this parcel is outside the range of the training data: treat the value "
                       "as unreliable.", icon=":material/warning:")

        shared.section("What changed for the parcel")
        rows = []
        names = {"zoning": "Zoning", "far": "Emsal", "max_height_m": "Gabari (m)", "title_deed": "Title deed"}
        for field, label in names.items():
            if before.get(field) != after.get(field):
                rows.append((label, str(before.get(field) or "Not stated"),
                             str(after.get(field) or "Not stated")))
        for spec in DISTANCE_LAYERS.values():
            col = spec["column"]
            if col in res and abs(a[col] - b[col]) >= 1:
                label = "Distance: " + col.removeprefix("dist_").removesuffix("_m").replace("_", " ")
                rows.append((label, f"{b[col] / 1000:.2f} km", f"{a[col] / 1000:.2f} km"))
        if rows:
            st.table(pd.DataFrame(rows, columns=["Change", "Before", "After"]).set_index("Change"),
                     border="horizontal", alt="Parcel details and distances before and after the scenario")
        else:
            st.caption("Nothing changed yet for this parcel.")

    if changes is not None:
        shared.section("Map of value changes")
        moved = changes[changes["change_pct"].abs() >= 1]
        cell_km2 = (g[1]["cell"] / 1000) ** 2
        c1, c2 = st.columns(2)
        c1.metric("Squares changed", f"{len(moved):,}",
                  help=f"{shared.grid_cell_label()} squares where the typical parcel's estimate moved by 1 % or more")
        c2.metric("Largest change", f"{changes['change_pct'].abs().max():.1f} %")
        if len(moved):
            st.caption(f"{len(moved) * cell_km2:,.1f} km² affected; median change there "
                       f"{moved['change_pct'].median():+.1f} %. This is how the model links prices to being near "
                       "such features in today's listings, not a measured effect of building one.")

    export = []
    if parcel_ok:
        export.append(pd.DataFrame({"what": ["parcel"], "latitude": [p["lat"]], "longitude": [p["lon"]],
                                    "before_tl_m2": [b.pred_tl_m2], "after_tl_m2": [a.pred_tl_m2],
                                    "change_pct": [delta]}))
    if changes is not None:
        cells, _ = g
        moved_mask = changes["change_pct"].abs() >= 1
        export.append(pd.DataFrame({"what": "grid cell", "latitude": cells.loc[moved_mask, "latitude"],
                                    "longitude": cells.loc[moved_mask, "longitude"],
                                    "before_tl_m2": changes.loc[moved_mask, "before_tl_m2"],
                                    "after_tl_m2": changes.loc[moved_mask, "after_tl_m2"],
                                    "change_pct": changes.loc[moved_mask, "change_pct"]}))
    if export:
        table = pd.concat(export, ignore_index=True).round({"before_tl_m2": 0, "after_tl_m2": 0, "change_pct": 2})
        st.download_button("Download scenario (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                           "manavgat_scenario.csv", mime="text/csv", icon=":material/download:", width="stretch")
