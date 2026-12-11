"""Find land: search the listings by budget, area and zoning, see the best-value options on the map, and filter
listings and predicted values by zoning and value class.

  SEARCH (left)    budget, area, zoning, shared title, value class, fair band; map layers, incl. the value grid
                   for a chosen zoning and only the price classes wanted
  MAP (centre)     matching listings coloured by value class, the best ones numbered
  RESULTS (right)  best value first, the selected listing, open it in the valuation map, download the result

"Best value" compares each asking price per m² with the listing's out-of-fold prediction, i.e. the value the model
gave it while that listing was held out of training (valuation.valuer.search_listings).
"""

from __future__ import annotations

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import maplayers
import shared
from valuation import valuer

ss = st.session_state
MAP_HEIGHT, TOOLBAR_HEIGHT = 560, 49  # as on the valuation map: the side panels end level with the map
TOP_N = 10  # best-value listings numbered on the map

bundle = shared.active_model()
if bundle is None:
    st.error("No trained model yet. Run `scripts/build_dataset.py`, then `scripts/train_models.py`.",
             icon=":material/error:")
    st.stop()
info = valuer.model_info(bundle)
listings = shared.listings(bundle).dropna(subset=["latitude", "longitude", "unit_tl_m2"])
by_id = listings.set_index("point_id", drop=False)
zonings = listings["zoning"].value_counts().index.tolist()  # most common first
breaks = valuer.class_breaks(listings["unit_tl_m2"], len(maplayers.PRICE_COLORS))
price_labels = [label for _, label in maplayers.price_items(breaks)]
reference_zoning = bundle.get("reference_parcel", {}).get("zoning", "typical")

DEFAULTS = {"fl_budget": None, "fl_area_min": None, "fl_area_max": None, "fl_zonings": zonings,
            "fl_hide_shared": False, "fl_classes": list(valuer.VALUE_CLASSES), "fl_tol": 15}
for key, value in DEFAULTS.items():
    ss.setdefault(key, value)
ss.setdefault("fl_sel", None)


def on_reset() -> None:
    for key, value in DEFAULTS.items():
        ss[key] = value
    ss.fl_sel = None


# ----------------------------------------------------------------------------- the search
results = valuer.search_listings(
    listings, max_budget_tl=ss.fl_budget, area_m2=(ss.fl_area_min, ss.fl_area_max), zonings=ss.fl_zonings or [],
    hide_shared_title=ss.fl_hide_shared, classes=ss.fl_classes or [], tolerance=ss.fl_tol / 100,
    log_residual_range=(bundle.get("log_residual_q10", -np.inf), bundle.get("log_residual_q90", np.inf)))
if ss.fl_sel is not None and ss.fl_sel not in set(results["point_id"]):
    ss.fl_sel = None  # the selected listing no longer matches the search

search_col, map_col, results_col = st.columns([1.2, 3.2, 1.7], gap="small")

# ---------------------------------------------------------------- SEARCH
with search_col, st.container(border=True, height=MAP_HEIGHT + TOOLBAR_HEIGHT):
    shared.panel_title("What are you looking for?")
    st.number_input("Maximum budget (TL)", min_value=0.0, step=250_000.0, format="%.0f", key="fl_budget",
                    placeholder="Any")
    c1, c2 = st.columns(2)
    c1.number_input("Area from (m²)", min_value=0.0, step=100.0, format="%.0f", key="fl_area_min", placeholder="Any")
    c2.number_input("to (m²)", min_value=0.0, step=100.0, format="%.0f", key="fl_area_max", placeholder="Any")
    st.pills("Zoning (İmar durumu)", zonings, selection_mode="multi", key="fl_zonings")
    st.checkbox("Hide shared title deeds (hisseli)", key="fl_hide_shared",
                help="Hisseli tapu: the buyer gets a share of a bigger parcel. Its price per m² often misleads.")
    st.pills("Asking price compared with the estimate", list(valuer.VALUE_CLASSES), selection_mode="multi",
             key="fl_classes",
             help="Each asking price per m² against the model's estimate for that listing, made while its area was "
                  "hidden from the model. Fair = within the tolerance below.")
    st.slider("Tolerance ±%", 5, 30, step=1, key="fl_tol",
              help="How far from the estimate a price still counts as fair.")
    st.divider()
    shared.section("Map layers")
    st.selectbox("Background map", ["Satellite", "Streets", "None"], key="fl_basemap",
                 help="Street map or satellite photo from the internet, optional. With None the map uses "
                      "only the app's own local layers.")
    grid_ok = shared.grid_cells() is not None
    show_grid = st.checkbox(f"Estimated value map ({shared.grid_cell_label()} squares)", value=False,
                            key="fl_show_grid", disabled=not grid_ok,
                            help=f"The estimated price per m² of a typical parcel in every "
                                 f"{shared.grid_cell_label()} square.")
    grid_options = [None, *bundle.get("categories", {}).get("zoning", [])]
    grid_zoning = st.selectbox("Value map: zoning of the parcel", grid_options, key="fl_grid_zoning", disabled=not show_grid,
                               format_func=lambda z: f"Typical parcel ({reference_zoning})" if z is None else z,
                               help="The same typical parcel valued under each zoning. Zonings with few listings "
                                    "get values close to the typical parcel's, as the model has little to learn "
                                    "from.")
    grid_classes = st.pills("Value map: price classes shown (TL/m²)", price_labels, selection_mode="multi",
                            default=price_labels, key="fl_grid_classes", disabled=not show_grid)
    show_boundary = st.checkbox("District boundary", value=True, key="fl_show_boundary")
    osm_on = [layer for layer in ("main_roads", "coast")
              if st.checkbox(maplayers.OSM_STYLE[layer][0], value=True, key=f"fl_osm_{layer}")]

# ---------------------------------------------------------------- MAP
with map_col:
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        best = results[results["value_ratio"].notna()]
        summary = f"**{len(results)}** of {len(listings)} listings match"
        if len(best):
            top = best.iloc[0]
            summary += (f" · best value: **{top.point_id}**, {abs(top.difference_pct):.0f} % "
                        f"{'below' if top.difference_pct < 0 else 'above'} the model's value")
        st.markdown(summary)
        st.space("stretch")
        st.button("Reset search", icon=":material/restart_alt:", on_click=on_reset)

    shown = [price_labels.index(c) for c in grid_classes or []] if show_grid else None
    fmap, legend = maplayers.base_map(
        shared.MANAVGAT_CENTER, ss.get("fl_basemap") or "None",
        shared.boundary_geojson() if show_boundary else None, osm_on,
        shared.price_grid_layer(bundle, breaks, grid_zoning, shown) if show_grid else None,
        bounds=shared.district_bounds())
    group = folium.FeatureGroup(name="Listings").add_to(fmap)
    for r in results.itertuples():
        color = maplayers.FAIR_COLORS[r.value_class]
        tip = (f"<b>{r.point_id}</b> · {r.zoning}<br>{r.area_m2:,.0f} m² · {r.price_tl:,.0f} TL"
               f"<br>{r.unit_tl_m2:,.0f} TL/m²" + ("" if np.isnan(r.value_ratio) else
                                                   f" · {r.difference_pct:+.0f} % vs model"))
        if r.rank <= TOP_N and not np.isnan(r.value_ratio):  # best value: a numbered marker
            html = (f'<div style="width:22px;height:22px;border-radius:11px;background:{color};color:#fff;'
                    f'border:2px solid #fff;box-shadow:0 0 0 1px #2A2F36;font:600 12px Arial,sans-serif;'
                    f'display:flex;align-items:center;justify-content:center">{r.rank}</div>')
            folium.Marker((r.latitude, r.longitude), tooltip=tip, z_index_offset=1000 - 10 * r.rank,  # 1 on top
                          icon=folium.DivIcon(html=html, icon_size=(22, 22), icon_anchor=(11, 11))).add_to(group)
        else:
            folium.CircleMarker((r.latitude, r.longitude), radius=5, color="#2A2F36", weight=0.8, fill=True,
                                fill_color=color, fill_opacity=0.95, tooltip=tip).add_to(group)
    present = [k for k in valuer.VALUE_CLASSES if (results["value_class"] == k).any()]
    if present:
        legend.append((f"Listings: asking vs model (±{ss.fl_tol} %)",
                       [(maplayers.FAIR_COLORS[k], k, "dot") for k in present]))
    maplayers.finish_map(fmap, legend)

    selected = folium.FeatureGroup(name="Selected")  # redrawn without reloading the map, so the view stays
    if ss.fl_sel is not None:
        row = by_id.loc[ss.fl_sel]
        folium.CircleMarker((row.latitude, row.longitude), radius=14, color=maplayers.SELECTED_COLOR, weight=3,
                            fill=False).add_to(selected)

    out = st_folium(fmap, key="fl_map", height=MAP_HEIGHT, use_container_width=True, feature_group_to_add=selected,
                    returned_objects=["last_object_clicked"]) or {}
    obj = out.get("last_object_clicked")
    obj = (round(obj["lat"], 6), round(obj["lng"], 6)) if obj else None
    if obj and obj != ss.get("fl_seen_obj"):  # a listing on the map was clicked
        ss.fl_seen_obj = obj
        pid = valuer.nearest_listing(results, obj[1], obj[0])
        if pid and pid != ss.fl_sel:
            ss.fl_sel = pid
            st.rerun()

    st.caption(f"Numbered: the {TOP_N} matches furthest below the estimate · Model: {info.name}, learned from "
               f"{info.n_train} listings")

# ---------------------------------------------------------------- RESULTS
with results_col, st.container(border=True, height=MAP_HEIGHT + TOOLBAR_HEIGHT):
    shared.panel_title("Results")
    if results.empty:
        st.markdown("No listing matches this search. Widen the budget or area, or add zonings or value classes.")
        st.stop()
    m1, m2 = st.columns(2)
    m1.metric("Matches", f"{len(results)}")
    m2.metric("Median TL/m²", f"{results['unit_tl_m2'].median():,.0f}",
              help="The middle asking price per m² of the matches")

    shared.section("Best value first (furthest below the estimate)")
    table = results[["rank", "point_id", "price_tl", "difference_pct", "outside_range"]].assign(
        outside_range=results["outside_range"].map({True: "check", False: ""}))
    picked = st.dataframe(
        table, hide_index=True, on_select="rerun", selection_mode="single-row", height=250,
        key=f"fl_table_{len(results)}_{results['point_id'].iloc[0]}",  # a new search: a fresh selection
        alt="Matching listings ranked by asking price against the model's value",
        column_config={"rank": st.column_config.NumberColumn("#", width=28),
                       "point_id": st.column_config.TextColumn("Listing", width=60),
                       "price_tl": st.column_config.NumberColumn("TL", format="compact", width=56),
                       "difference_pct": st.column_config.NumberColumn(
                           "vs estimate", format="%+.0f%%", width=72,
                           help="Asking price per m² against the estimate: −20 % = 20 % cheaper"),
                       "outside_range": st.column_config.TextColumn(
                           "", width=44, help="The gap is larger than the model's usual error: check the listing")},
    )
    rows = picked.selection.rows if picked else []
    if rows and results["point_id"].iloc[rows[0]] != ss.fl_sel:
        ss.fl_sel = results["point_id"].iloc[rows[0]]
        st.rerun()
    n_check = int(results["outside_range"].sum())
    st.caption("vs estimate: asking price per m² against the model's estimate; −20 % = 20 % cheaper. "
               + (f"{n_check} marked check: the gap is beyond the model's usual error (its 80 % range), so the "
                  "model may simply be wrong there, e.g. inland villages with few listings." if n_check else ""))

    if ss.fl_sel is not None:
        r = results.set_index("point_id").loc[ss.fl_sel]
        shared.section(f"Listing {ss.fl_sel}")
        details = {"Neighbourhood": r.neighbourhood, "Zoning": r.zoning, "Area": f"{r.area_m2:,.0f} m²",
                   "Asking price": shared.tl(r.price_tl), "Asking TL/m²": shared.tl(r.unit_tl_m2, "TL/m²"),
                   "Estimate": shared.tl(r.oof_tl_m2, "TL/m²"),
                   "Compared with the estimate": r.value_class + (" (check: beyond the model's usual error)"
                                                   if r.outside_range else ""),
                   "Title deed": r.title_deed, "Listing date": r.listing_date}
        st.table(pd.DataFrame({"Value": details}).astype(str), hide_header=True, border="horizontal",
                 alt=f"Details of listing {ss.fl_sel}")
        if st.button("Open in valuation map", icon=":material/map:", type="primary", width="stretch"):
            ss.vm_pending = {"kind": "listing", "id": ss.fl_sel, "lat": float(r.latitude), "lon": float(r.longitude)}
            st.switch_page("app_pages/valuation_map.py")

    download = results[["rank", *valuer.PUBLIC_LISTING_COLUMNS, "oof_tl_m2", "value_class", "difference_pct"]]
    st.download_button("Download results (CSV)", download.to_csv(index=False).encode("utf-8-sig"),
                       file_name="manavgat_land_search.csv", mime="text/csv", icon=":material/download:",
                       width="stretch")
