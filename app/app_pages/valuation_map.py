"""Valuation map: a GIS workbench with three panels, as in desktop / web GIS tools.

  LAYERS (left)       basemap, valuation layers (listings, predicted-value grid), OSM reference layers
  MAP (centre)        click any location or a listing point; legend, scale bar, cursor position, measure tool
  PROPERTIES (right)  info of the selected feature, predicted value, parcel controls (Revert / Apply),
                      fair-price check, value-vs-area profile, comparable listings

The features of a clicked location are computed on the spot from the local OpenStreetMap layers and a small
window of each GeoTIFF (valuation.valuer.value_locations), with the same code that built the training data.
"""

from __future__ import annotations

import altair as alt
import folium
import numpy as np
import pandas as pd
import streamlit as st
from folium.plugins import Fullscreen, MeasureControl, MousePosition
from streamlit_folium import st_folium

import maplayers
import shared
from valuation import valuer
from valuation.features import to_projected

ss = st.session_state
MAP_HEIGHT = 560  # the whole workbench fits a 1280 x 800 laptop screen
TOOLBAR_HEIGHT = 49  # the listing search row above the map: side panels end level with the map
PARCEL_KEYS = {"area_m2": "vm_area", "zoning": "vm_zoning", "title_deed": "vm_title", "far": "vm_far",
               "max_height_m": "vm_height", "listed_by": "vm_listed_by"}
LABEL_STYLE = {  # fair-price label -> (alert, icon, wording)
    "Underpriced": (st.success, ":material/trending_down:", "below"),
    "Fair": (st.info, ":material/check_circle:", "within"),
    "Overpriced": (st.error, ":material/trending_up:", "above"),
}
FAIR_COLORS = {"Underpriced": "#2E9E5B", "Fair": "#1A6FC4", "Overpriced": "#D9534F", "No prediction": "#B8BEC6"}
SELECTED_COLOR = "#1A6FC4"  # the accent: the selected feature is the one thing highlighted on the map
BASEMAPS = {
    "Streets": ("OpenStreetMap", None),
    "Satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                  "Esri World Imagery"),
}

bundle = shared.model_bundle()
if bundle is None:
    st.error("No trained model yet. Run `scripts/build_dataset.py`, then `scripts/train_models.py`.",
             icon=":material/error:")
    st.stop()
info = valuer.model_info(bundle)
listings = shared.listings(bundle)
by_id = listings.set_index("point_id", drop=False)


# ----------------------------------------------------------------------------- selection state
def clean(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def parcel_of_listing(row: pd.Series) -> dict:
    return {k: clean(row[k]) for k in PARCEL_KEYS}


def set_parcel(parcel: dict) -> None:
    for field, key in PARCEL_KEYS.items():
        ss[key] = clean(parcel.get(field))


def select(sel: dict) -> None:
    """Apply a selection: a listing fills the parcel details and asking price; a location keeps them."""
    ss.vm_sel = sel
    if sel["kind"] == "listing":
        row = by_id.loc[sel["id"]]
        set_parcel(parcel_of_listing(row))
        ss.vm_asking = clean(float(row["price_tl"]))
        ss.vm_pick = sel["id"]
    else:
        ss.vm_pick = None


def select_listing(pid: str) -> dict:
    return {"kind": "listing", "id": pid, "lat": float(by_id.at[pid, "latitude"]),
            "lon": float(by_id.at[pid, "longitude"])}


if "vm_sel" not in ss:  # first visit: the model's typical parcel, nothing selected
    ss.vm_sel = None
    set_parcel(valuer.default_parcel(bundle))
    ss.vm_asking = None
    ss.vm_pick = None
if "vm_pending" in ss:  # a map / table click from the last run, applied before the widgets are drawn
    select(ss.pop("vm_pending"))


def on_pick() -> None:
    if ss.vm_pick:
        select(select_listing(ss.vm_pick))


def on_clear() -> None:
    ss.vm_sel, ss.vm_pick = None, None


def on_revert() -> None:
    sel = ss.vm_sel
    set_parcel(parcel_of_listing(by_id.loc[sel["id"]]) if sel and sel["kind"] == "listing"
               else valuer.default_parcel(bundle))


@st.cache_data(max_entries=256, show_spinner="Computing the location's features and value ...")
def value_at(lon: float, lat: float, parcel_items: tuple, model_key: str) -> pd.DataFrame:
    return valuer.value_locations(lon, lat, dict(parcel_items), shared.model_bundle(), shared.distance_layers())


def options(field: str, current) -> list:
    opts = list(bundle.get("categories", {}).get(field, []))
    if current and current not in opts:  # wording the model has not seen still shows (the model ignores it)
        opts.append(current)
    return opts


# ----------------------------------------------------------------------------- symbology
priced = listings.dropna(subset=["latitude", "longitude", "unit_tl_m2"]).copy()
breaks = valuer.class_breaks(priced["unit_tl_m2"], len(maplayers.PRICE_COLORS))
zonings = sorted(priced["zoning"].dropna().unique())
zoning_color = {z: maplayers.ZONING_COLORS[i % len(maplayers.ZONING_COLORS)] for i, z in enumerate(zonings)}


def fair_class(row) -> str:
    if pd.isna(row.oof_tl_m2) or not row.oof_tl_m2 > 0:
        return "No prediction"
    diff = row.unit_tl_m2 / row.oof_tl_m2 - 1
    tol = ss.get("vm_tol", 15) / 100
    return "Underpriced" if diff < -tol else "Overpriced" if diff > tol else "Fair"


# ----------------------------------------------------------------------------- panels
layers_col, map_col, props_col = st.columns([1.2, 3.2, 1.7], gap="small")

# ---------------------------------------------------------------- LAYERS
with layers_col, st.container(border=True, height=MAP_HEIGHT + TOOLBAR_HEIGHT):
    shared.panel_title("Layers")
    st.selectbox("Basemap", ["Satellite", "Streets", "None"], key="vm_basemap",
                 help="Online tiles, optional. With None the map uses only the app's own local layers.")
    st.divider()
    shared.section("Valuation")
    show_listings = st.checkbox(f"Listings ({len(priced)})", value=True, key="vm_show_listings")
    symbol = st.selectbox("Symbolise listings by", ["Asking TL/m²", "Zoning", "Fair-price class"],
                          key="vm_symbol", disabled=not show_listings,
                          help="Fair-price class compares each asking price with the listing's out-of-fold "
                               "prediction and the fair band set in Properties.")
    grid_ok = maplayers.GRID_TIF.exists()
    show_grid = st.checkbox("Value grid, 250 m", value=grid_ok, key="vm_show_grid", disabled=not grid_ok,
                            help="Predicted TL/m² for a typical parcel in every 250 m cell. Grey cells lie outside "
                                 "the range of the training data.")
    show_boundary = st.checkbox("District boundary", value=True, key="vm_show_boundary")
    st.divider()
    shared.section("Reference, OSM")
    osm_on = [layer for layer, (label, _, _) in maplayers.OSM_STYLE.items()
              if st.checkbox(label, value=layer in ("main_roads", "coast"), key=f"vm_osm_{layer}")]

# ---------------------------------------------------------------- MAP
with map_col:
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        st.selectbox(
            "Find a listing", listings["point_id"].tolist(), key="vm_pick", on_change=on_pick,
            placeholder="Find a listing", label_visibility="collapsed",
            format_func=lambda pid: f"{pid} · {by_id.at[pid, 'neighbourhood']} · {by_id.at[pid, 'zoning']} · "
                                    f"{shared.tl(by_id.at[pid, 'price_tl'])}",
        )
        st.button("Clear", icon=":material/close:", on_click=on_clear, disabled=ss.vm_sel is None,
                  help="Clear the selection")

    fmap = maplayers.new_map(location=shared.MANAVGAT_CENTER, zoom_start=10, tiles=None, prefer_canvas=True)
    fmap.add_child(maplayers.ScaleBar())
    basemap = ss.get("vm_basemap") or "None"
    if basemap in BASEMAPS:
        tiles, attr = BASEMAPS[basemap]
        folium.TileLayer(tiles, attr=attr, name=basemap).add_to(fmap)
    legend = []
    if show_grid and maplayers.add_grid(fmap, breaks):
        legend.append(("Predicted TL/m² (grid)", [(c, lbl, "square") for c, lbl in
                                                  maplayers.price_items(breaks)]
                       + [(maplayers.NO_VALUE_GREY, "Outside training range", "square")]))
    if show_boundary and (gj := shared.boundary_geojson()) is not None:
        folium.GeoJson(gj, name="Manavgat district", control=False, interactive=False,
                       style_function=lambda _: {"fill": False, "color": "#2A2F36", "weight": 1.8,
                                                 "dashArray": "6 4"}).add_to(fmap)
    for layer in osm_on:
        maplayers.add_osm_layer(fmap, layer)
    if osm_on:
        legend.append(("Reference (OSM)", [(maplayers.OSM_STYLE[layer][1], maplayers.OSM_STYLE[layer][0],
                                            maplayers.OSM_STYLE[layer][2]) for layer in osm_on]))
    if show_listings and len(priced):
        if symbol == "Zoning":
            colors = priced["zoning"].map(zoning_color).fillna("#B8BEC6")
            legend.append(("Listings: zoning", [(zoning_color[z], z, "dot") for z in zonings]))
        elif symbol == "Fair-price class":
            classes = priced.apply(fair_class, axis=1)
            colors = classes.map(FAIR_COLORS)
            legend.append((f"Listings: asking vs predicted (±{ss.get('vm_tol', 15)} %)",
                           [(FAIR_COLORS[k], k, "dot") for k in FAIR_COLORS if (classes == k).any()]))
        else:
            cls = np.searchsorted(breaks, priced["unit_tl_m2"].to_numpy(), side="right")
            colors = pd.Series([maplayers.PRICE_COLORS[i] for i in cls], index=priced.index)
            if not show_grid:
                legend.append(("Listings: asking TL/m²", [(c, lbl, "dot") for c, lbl in
                                                          maplayers.price_items(breaks)]))
        group = folium.FeatureGroup(name="Listings").add_to(fmap)
        for r, color in zip(priced.itertuples(), colors):
            folium.CircleMarker(
                (r.latitude, r.longitude), radius=5.5, color="#2A2F36", weight=0.8, fill=True, fill_opacity=0.95,
                fill_color=color,
                tooltip=f"<b>{r.point_id}</b> · {r.zoning}<br>{r.area_m2:,.0f} m² · {r.unit_tl_m2:,.0f} TL/m²",
            ).add_to(group)
    if legend:
        fmap.add_child(maplayers.Legend(legend))
    Fullscreen(position="topright").add_to(fmap)
    MeasureControl(position="topright", primary_length_unit="meters", secondary_length_unit="kilometers",
                   primary_area_unit="sqmeters", secondary_area_unit="hectares").add_to(fmap)
    MousePosition(position="bottomright", separator="  ·  ", prefix="WGS 84 lat, lng", num_digits=5,
                  lng_first=False, empty_string="").add_to(fmap)

    selected = folium.FeatureGroup(name="Selected")  # redrawn without reloading the map, so the view stays
    if ss.vm_sel:
        folium.CircleMarker((ss.vm_sel["lat"], ss.vm_sel["lon"]), radius=11, color=SELECTED_COLOR, weight=3,
                            fill=True, fill_color=SELECTED_COLOR, fill_opacity=0.2, tooltip="Selected").add_to(selected)
        folium.CircleMarker((ss.vm_sel["lat"], ss.vm_sel["lon"]), radius=2, color=SELECTED_COLOR, weight=2,
                            fill=True, fill_opacity=1).add_to(selected)

    out = st_folium(fmap, key="vm_map", height=MAP_HEIGHT, use_container_width=True, feature_group_to_add=selected,
                    returned_objects=["last_clicked", "last_object_clicked"]) or {}
    obj, click = out.get("last_object_clicked"), out.get("last_clicked")
    obj = (round(obj["lat"], 6), round(obj["lng"], 6)) if obj else None
    click = (round(click["lat"], 6), round(click["lng"], 6)) if click else None
    if obj and obj != ss.get("vm_seen_obj"):  # a listing dot was clicked
        ss.vm_seen_obj, ss.vm_seen_click = obj, click
        pid = valuer.nearest_listing(listings, obj[1], obj[0])
        ss.vm_pending = select_listing(pid) if pid else {"kind": "location", "id": None, "lat": obj[0], "lon": obj[1]}
        st.rerun()
    if click and click != ss.get("vm_seen_click"):  # anywhere else on the map
        ss.vm_seen_click = click
        ss.vm_pending = {"kind": "location", "id": None, "lat": click[0], "lon": click[1]}
        st.rerun()

    # status bar, as at the bottom of a GIS window
    r2 = "–" if info.r2 is None else f"{info.r2:.2f}"
    sel_txt = f"`lat {ss.vm_sel['lat']:.5f}  lng {ss.vm_sel['lon']:.5f}`" if ss.vm_sel else "`no selection`"
    st.caption(f"{sel_txt} · WGS 84 map, UTM 36N features · {info.name}, {info.trained_on}, n = {info.n_train}, "
               f"spatial-CV R² {r2}, RMSE {shared.tl(info.rmse_tl_m2, 'TL/m²')}")

# ---------------------------------------------------------------- PROPERTIES
with props_col, st.container(border=True, height=MAP_HEIGHT + TOOLBAR_HEIGHT):
    shared.panel_title("Properties")
    sel = ss.vm_sel
    if sel is None:
        st.markdown("Click any location on the map, or find a listing, to see its predicted value.")
        st.caption("The value is computed from 40 features: the parcel details, distances to roads, the coast, "
                   "the town centre and services (OpenStreetMap), and satellite measures within 250 m.")
        st.stop()

    listing = by_id.loc[sel["id"]] if sel["kind"] == "listing" else None
    x, y = to_projected(sel["lon"], sel["lat"])
    place = valuer.nearest_place(shared.places(), sel["lon"], sel["lat"])
    rows = {"Name": sel["id"] if listing is not None else "Clicked location",
            "Feature type": "Listing point" if listing is not None else "Location",
            "Mahalle (nearest)": f"{place[0]} ({place[1]:.1f} km)" if place else "–",
            "Lat, lng": f"{sel['lat']:.5f}, {sel['lon']:.5f}",
            "UTM 36N x, y": f"{float(x):,.0f}, {float(y):,.0f}"}
    if listing is not None:
        rows.update({
            "Zoning": listing["zoning"], "Area": f"{listing['area_m2']:,.0f} m²",
            "Asking price": shared.tl(listing["price_tl"]), "Asking TL/m²": shared.tl(listing["unit_tl_m2"], "TL/m²"),
            "Emsal": "Not specified" if pd.isna(listing["far"]) else f"{listing['far']:.2f}",
            "Gabari": "Not specified" if pd.isna(listing["max_height_m"]) else f"{listing['max_height_m']:.1f} m",
            "Title deed": listing["title_deed"], "Listed by": listing["listed_by"],
            "Listing date": listing["listing_date"], "Location accuracy": listing["location_precision"],
        })
    shared.section("Info")
    st.table(pd.DataFrame({"Value": rows}).astype(str), hide_header=True, border="horizontal",
             alt="Properties of the selected point")

    if not valuer.inside(shared.boundary(), sel["lon"], sel["lat"]):
        st.warning("This point is outside Manavgat district, the area the model was trained on. "
                   "Choose a point inside the district boundary.", icon=":material/wrong_location:")
        st.stop()

    shared.section("Parcel")
    with st.form("vm_parcel", border=False):
        c1, c2 = st.columns(2)
        c1.number_input("Area (m²)", min_value=1.0, step=50.0, format="%.0f", key="vm_area")
        c2.selectbox("Zoning (İmar)", options("zoning", ss.get("vm_zoning")), key="vm_zoning")
        c1.number_input("Emsal", min_value=0.0, max_value=5.0, step=0.05, format="%.2f", key="vm_far",
                        placeholder="Not specified")
        c2.number_input("Gabari (m)", min_value=0.0, max_value=100.0, step=0.5, format="%.1f", key="vm_height",
                        placeholder="Not specified")
        c1.selectbox("Title deed", options("title_deed", ss.get("vm_title")), key="vm_title")
        c2.selectbox("Listed by", options("listed_by", ss.get("vm_listed_by")), key="vm_listed_by")
        with st.container(horizontal=True, gap="small"):
            st.form_submit_button("Revert", on_click=on_revert, width="stretch")
            st.form_submit_button("Apply", type="primary", width="stretch")

    parcel = {field: clean(ss.get(key)) for field, key in PARCEL_KEYS.items()}
    result = value_at(sel["lon"], sel["lat"], tuple(sorted(parcel.items())), f"{info.version}|{info.n_train}")
    row = result.iloc[0]
    pred, low, high = float(row["pred_tl_m2"]), float(row["low_tl_m2"]), float(row["high_tl_m2"])
    area = parcel.get("area_m2") or 0.0
    # A listing with unchanged details is judged by its out-of-fold prediction (made while it was held out)
    use_oof = listing is not None and pd.notna(listing["oof_tl_m2"]) and parcel_of_listing(listing) == parcel
    shown = float(listing["oof_tl_m2"]) if use_oof else pred
    if use_oof:  # the same 80 % band around the held-out prediction
        low, high = shown * low / pred, shown * high / pred

    shared.section("Valuation")
    m1, m2 = st.columns(2)
    # units in the labels, so the numbers fit the narrow panel
    m1.metric("Predicted TL/m²", f"{shown:,.0f}")
    m2.metric("Parcel value, TL", f"{shown * area:,.0f}" if area else "–", help="Predicted TL/m² × area")
    st.caption(f"80 % range {low:,.0f} – {high:,.0f} TL/m², from the cross-validation errors."
               + (" Predicted with this listing held out of training." if use_oof else ""))
    if bool(row["extrapolated"]):
        st.warning("This location is further from some service (coast, town centre, roads ...) than any "
                   "listing the model learned from. Treat the value as unreliable.", icon=":material/warning:")

    shared.section("Fair-price check")
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    c1.number_input("Asking price (TL)", min_value=0.0, step=10_000.0, format="%.0f", key="vm_asking",
                    placeholder="e.g. 2500000")
    tol = c2.slider("Fair band ±%", 5, 30, 15, step=1, key="vm_tol")
    if asking := ss.get("vm_asking"):
        try:
            fp = valuer.fair_price(asking, area, shown, tol / 100)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            alert, icon, word = LABEL_STYLE[fp.label]
            alert(f"Asking {shared.tl(fp.asking_tl_m2, 'TL/m²')} is {abs(fp.difference_pct):.0f} % "
                  f"{'below' if fp.difference_pct < 0 else 'above'} the predicted {shared.tl(shown, 'TL/m²')}: "
                  f"{word} the ±{tol} % fair band.", title=fp.label, icon=icon)

    shared.section("Value vs parcel area")
    prof = valuer.area_profile(result, bundle)
    base = alt.Chart(prof).encode(x=alt.X("area_m2:Q", scale=alt.Scale(type="log"), title="Parcel area (m², log)"))
    band = base.mark_area(opacity=0.18, color="#1A6FC4").encode(y="low_tl_m2:Q", y2="high_tl_m2:Q")
    line = base.mark_line(color="#1A6FC4").encode(y=alt.Y("pred_tl_m2:Q", title="TL/m²"),
                                                  tooltip=[alt.Tooltip("area_m2:Q", format=",.0f"),
                                                           alt.Tooltip("pred_tl_m2:Q", format=",.0f")])
    here = alt.Chart(pd.DataFrame({"area_m2": [area], "pred_tl_m2": [pred]})).mark_point(
        filled=True, size=70, color="#1A6FC4").encode(x="area_m2:Q", y="pred_tl_m2:Q")
    st.altair_chart((band + line + here).properties(height=190),
                    alt="Predicted TL/m² against parcel area at this location, with the 80 % range")

    shared.section("Comparable listings, nearest 5")
    comp = valuer.comparables(listings, sel["lon"], sel["lat"], k=5, exclude=sel.get("id"))
    table = comp[["point_id", "distance_km", "zoning", "area_m2", "unit_tl_m2"]].round(
        {"area_m2": 0, "unit_tl_m2": 0}).astype({"area_m2": "Int64", "unit_tl_m2": "Int64"})  # whole m², TL
    picked = st.dataframe(
        table.drop(columns="point_id"), hide_index=True, on_select="rerun", selection_mode="single-row",
        key=f"vm_comp_{sel.get('id')}_{sel['lat']}_{sel['lon']}",  # a fresh table per subject: no stale selection
        alt="The five nearest listings with distance, zoning, area and asking TL/m²",
        column_config={"distance_km": st.column_config.NumberColumn("km", format="%.1f", width=40),
                       "zoning": st.column_config.TextColumn("Zoning", width=112),
                       "area_m2": st.column_config.NumberColumn("m²", format="localized", width=56),
                       "unit_tl_m2": st.column_config.NumberColumn("TL/m²", format="localized", width=60)},
    )
    rows_sel = picked.selection.rows if picked else []
    if rows_sel:
        pid = str(table["point_id"].iloc[rows_sel[0]])
        if pid != sel.get("id"):
            ss.vm_pending = select_listing(pid)
            st.rerun()
    if len(comp):
        st.caption(f"Median asking price of these: {shared.tl(comp['unit_tl_m2'].median(), 'TL/m²')}. "
                   "Select a row to open it.")

    with st.expander("Location features", icon=":material/layers:"):
        dist = {c.removeprefix("dist_").removesuffix("_m").replace("_", " ").capitalize(): f"{row[c] / 1000:.2f} km"
                for c in result.columns if c.startswith("dist_")}
        st.table(pd.DataFrame({"Distance": dist}), border="horizontal", alt="Distances to OpenStreetMap features")
        rs = {"ndvi": ("NDVI, vegetation", "{:.2f}"), "ndbi": ("NDBI, built-up", "{:.2f}"),
              "mndwi": ("MNDWI, water", "{:.2f}"), "night_lights": ("Night lights, nW/cm²/sr", "{:.1f}"),
              "elevation_m": ("Elevation", "{:,.0f} m"), "slope_deg": ("Slope", "{:.1f}°"),
              "built_share": ("Built-up share, GHSL", "{:.0%}"), "lc_built_share": ("Built-up land cover", "{:.0%}"),
              "lc_vegetation_share": ("Tree, shrub or grass", "{:.0%}"), "lc_cropland_share": ("Cropland", "{:.0%}")}
        values = {label: ("–" if pd.isna(row[c]) else fmt.format(row[c])) for c, (label, fmt) in rs.items() if c in result}
        st.table(pd.DataFrame({"Within 250 m": values}), border="horizontal",
                 alt="Satellite measures within 250 m")
