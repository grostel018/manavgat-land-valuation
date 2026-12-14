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
FAIR_COLORS, SELECTED_COLOR = maplayers.FAIR_COLORS, maplayers.SELECTED_COLOR

bundle = shared.active_model()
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
    if not sel.get("typed"):  # a click or a listing: the coordinate box no longer describes the selection
        ss.vm_coords = ""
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
    ss.vm_sel, ss.vm_pick, ss.vm_coords = None, None, ""


def on_coords() -> None:
    """Value the place typed or pasted as "latitude, longitude" (WGS 84 decimal degrees) or a Google Maps link."""
    text = (ss.get("vm_coords") or "").strip()
    if not text:
        return
    try:
        lat, lon, swapped = valuer.parse_location(text)
    except ValueError as exc:
        st.toast(str(exc), icon=":material/error:")
        return
    if swapped:
        st.toast(f"Read as latitude {lat}, longitude {lon} (the two numbers were the other way round).",
                 icon=":material/swap_horiz:")
    select({"kind": "location", "id": None, "lat": round(lat, 6), "lon": round(lon, 6), "typed": True})


def on_revert() -> None:
    sel = ss.vm_sel
    set_parcel(parcel_of_listing(by_id.loc[sel["id"]]) if sel and sel["kind"] == "listing"
               else valuer.default_parcel(bundle))


@st.cache_data(max_entries=256, show_spinner="Computing the location's features and value ...")
def value_at(lon: float, lat: float, parcel_items: tuple, model_key: str) -> pd.DataFrame:
    return valuer.value_locations(lon, lat, dict(parcel_items), shared.active_model(), shared.distance_layers())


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
    shared.panel_title("Map layers")
    st.selectbox("Background map", ["Satellite", "Streets", "None"], key="vm_basemap",
                 help="Satellite photo or street map from the internet, optional. With None the map uses only the "
                      "app's own local layers.")
    st.divider()
    shared.section("Our data")
    show_listings = st.checkbox(f"Land for sale ({len(priced)} listings)", value=True, key="vm_show_listings")
    symbol = st.selectbox("Colour the listings by", ["Asking TL/m²", "Zoning", "Fair-price class"],
                          key="vm_symbol", disabled=not show_listings,
                          format_func=lambda v: {"Asking TL/m²": "Asking price per m²",
                                                 "Fair-price class": "Cheap or expensive"}.get(v, v),
                          help="Cheap or expensive compares each asking price with the model's estimate for that "
                               "listing, made while its area was hidden from the model (an honest test), using the "
                               "tolerance set on the right.")
    grid_ok = shared.grid_cells() is not None
    show_grid = st.checkbox(f"Estimated value map ({shared.grid_cell_label()} squares)", value=grid_ok,
                            key="vm_show_grid", disabled=not grid_ok,
                            help=f"The estimated price per m² of the same typical parcel in every "
                                 f"{shared.grid_cell_label()} square, so colours differ by location only. Grey squares "
                                 "are farther from the sea, town or roads than any listing the model learned from: no "
                                 "reliable value there.")
    show_boundary = st.checkbox("District boundary", value=True, key="vm_show_boundary")
    st.divider()
    shared.section("Roads, coast and services (OpenStreetMap)")
    osm_on = [layer for layer, (label, _, _) in maplayers.OSM_STYLE.items()
              if st.checkbox(label, value=layer in ("main_roads", "coast"), key=f"vm_osm_{layer}")]

# ---------------------------------------------------------------- MAP
with map_col:
    with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
        st.selectbox(
            "Find a listing", listings["point_id"].tolist(), key="vm_pick", on_change=on_pick,
            placeholder="Find a listing (number, mahalle, zoning)",
            label_visibility="collapsed",
            format_func=lambda pid: f"{pid} · {by_id.at[pid, 'neighbourhood']} · {by_id.at[pid, 'zoning']} · "
                                    f"{shared.tl(by_id.at[pid, 'price_tl'])}",
        )
        st.text_input("Go to a position", key="vm_coords", on_change=on_coords, width=300,
                      placeholder="or paste: latitude, longitude or a Google Maps link", label_visibility="collapsed",
                      help="Paste or type a position and press Enter; the estimate appears on the right. Either "
                           "latitude, longitude in decimal degrees (WGS 84), for example 36.92794, 31.37642, or a "
                           "long Google Maps link from the browser's address bar (short maps.app.goo.gl links are not "
                           "opened: the app makes no calls to Google). In Google Maps, right-click a place and click the numbers to copy them, or "
                           "Share a dropped pin.")
        st.button("Clear", icon=":material/close:", on_click=on_clear, disabled=ss.vm_sel is None,
                  help="Clear the selection")

    fmap, legend = maplayers.base_map(
        shared.MANAVGAT_CENTER, ss.get("vm_basemap") or "None",
        shared.boundary_geojson() if show_boundary else None, osm_on,
        shared.price_grid_layer(bundle, breaks) if show_grid else None, bounds=shared.district_bounds())
    if show_listings and len(priced):
        if symbol == "Zoning":
            colors = priced["zoning"].map(zoning_color).fillna("#B8BEC6")
            legend.append(("Listings: zoning", [(zoning_color[z], z, "dot") for z in zonings]))
        elif symbol == "Fair-price class":
            classes = priced.apply(fair_class, axis=1)
            colors = classes.map(FAIR_COLORS)
            legend.append((f"Listings: asking price vs estimate (±{ss.get('vm_tol', 15)} %)",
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
    maplayers.finish_map(fmap, legend)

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
    sel_txt = f"`lat {ss.vm_sel['lat']:.5f}  lng {ss.vm_sel['lon']:.5f}`" if ss.vm_sel else "`nothing selected`"
    acc = ("" if info.r2 is None else f" · explains {info.r2:.0%} of the price differences in areas it had not seen "
           f"(R² {info.r2:.2f}), typical error {shared.tl(info.rmse_tl_m2, 'TL/m²')}")
    st.caption(f"{sel_txt} · Model: {info.name}, learned from {info.n_train} listings{acc}")

# ---------------------------------------------------------------- PROPERTIES
with props_col, st.container(border=True, height=MAP_HEIGHT + TOOLBAR_HEIGHT):
    shared.panel_title("Selected place")
    sel = ss.vm_sel
    if sel is None:
        st.markdown("Click any place on the map, find a listing, or paste a position (latitude, longitude or a "
                    "Google Maps link) above the map to see its estimated price.")
        st.caption("The estimate uses 40 measured facts: the parcel details, straight-line distances to roads, the "
                   "coast, the town centre and services (OpenStreetMap), and satellite measures within 250 m.")
        st.page_link("app_pages/help.py", label="New here? Open the tutorial", icon=":material/school:")
        st.stop()

    listing = by_id.loc[sel["id"]] if sel["kind"] == "listing" else None
    x, y = to_projected(sel["lon"], sel["lat"])
    place = valuer.nearest_place(shared.places(), sel["lon"], sel["lat"])
    rows = {"Name": sel["id"] if listing is not None else "Clicked place",
            "What it is": "A listing (land for sale)" if listing is not None else "A place on the map",
            "Nearest mahalle or village": f"{place[0]} ({place[1]:.1f} km)" if place else "–",
            "Latitude, longitude": f"{sel['lat']:.5f}, {sel['lon']:.5f}",
            "Map grid x, y (UTM 36N, m)": f"{float(x):,.0f}, {float(y):,.0f}"}
    if listing is not None:
        rows.update({
            "Zoning": listing["zoning"], "Area": f"{listing['area_m2']:,.0f} m²",
            "Asking price": shared.tl(listing["price_tl"]), "Asking TL/m²": shared.tl(listing["unit_tl_m2"], "TL/m²"),
            "Emsal (floor area ratio)": "Not stated" if pd.isna(listing["far"]) else f"{listing['far']:.2f}",
            "Gabari (height limit)": "Not stated" if pd.isna(listing["max_height_m"])
            else f"{listing['max_height_m']:.1f} m",
            "Title deed": listing["title_deed"], "Listed by": listing["listed_by"],
            "Listing date": listing["listing_date"], "Position on the map": listing["location_precision"],
        })
    shared.section("About this place")
    st.table(pd.DataFrame({"Value": rows}).astype(str), hide_header=True, border="horizontal",
             alt="Properties of the selected point")

    if not valuer.inside(shared.boundary(), sel["lon"], sel["lat"]):
        st.warning("This point is outside Manavgat district, the area the model was trained on. "
                   "Choose a point inside the district boundary.", icon=":material/wrong_location:")
        st.stop()

    shared.section("Parcel details")
    st.caption("Change a detail, then press Update estimate.")
    with st.form("vm_parcel", border=False):
        c1, c2 = st.columns(2)
        c1.number_input("Area (m²)", min_value=1.0, step=50.0, format="%.0f", key="vm_area")
        c2.selectbox("Zoning (İmar)", options("zoning", ss.get("vm_zoning")), key="vm_zoning",
                     help="The legal use of the land: what may be built on it.")
        c1.number_input("Emsal", min_value=0.0, max_value=5.0, step=0.05, format="%.2f", key="vm_far",
                        placeholder="Not stated",
                        help="Floor area ratio: total floor area allowed ÷ plot area (0.4 on 1,000 m² = 400 m² of "
                             "floors). Most ads do not state it, so it changes the estimate very little.")
        c2.number_input("Gabari (m)", min_value=0.0, max_value=100.0, step=0.5, format="%.1f", key="vm_height",
                        placeholder="Not stated",
                        help="The tallest building allowed, in metres. Rarely stated in ads, so it changes the "
                             "estimate very little.")
        c1.selectbox("Title deed", options("title_deed", ss.get("vm_title")), key="vm_title",
                     help="Separate title: the whole plot is yours. Shared title (hisseli): a share of a bigger "
                          "parcel.")
        c2.selectbox("Listed by", options("listed_by", ss.get("vm_listed_by")), key="vm_listed_by",
                     help="Who posted the ad: owners, agents and builders price differently.")
        with st.container(horizontal=True, gap="small"):
            st.form_submit_button("Reset", on_click=on_revert, width="stretch",
                                  help="Back to the listing's own details (or the typical parcel)")
            st.form_submit_button("Update estimate", type="primary", width="stretch")

    parcel = {field: clean(ss.get(key)) for field, key in PARCEL_KEYS.items()}
    result = value_at(sel["lon"], sel["lat"], tuple(sorted(parcel.items())), shared.model_key(bundle))
    row = result.iloc[0]
    pred, low, high = float(row["pred_tl_m2"]), float(row["low_tl_m2"]), float(row["high_tl_m2"])
    area = parcel.get("area_m2") or 0.0
    # A listing with unchanged details is judged by its out-of-fold prediction (made while it was held out)
    use_oof = listing is not None and pd.notna(listing["oof_tl_m2"]) and parcel_of_listing(listing) == parcel
    shown = float(listing["oof_tl_m2"]) if use_oof else pred
    if use_oof:  # the same 80 % band around the held-out prediction
        low, high = shown * low / pred, shown * high / pred

    shared.section("Estimate")
    m1, m2 = st.columns(2)
    # units in the labels, so the numbers fit the narrow panel
    m1.metric("Estimated TL/m²", f"{shown:,.0f}", help="The estimated asking price per square metre")
    m2.metric("Whole parcel, TL", f"{shown * area:,.0f}" if area else "–", help="Estimated TL/m² × area")
    st.caption(f"Likely range: {low:,.0f} – {high:,.0f} TL/m². In 8 of 10 tests on listings the model had not "
               "seen, the asking price fell inside such a range."
               + (" This listing was valued while its area was hidden from the model, an honest test."
                  if use_oof else ""))
    if bool(row["extrapolated"]):
        st.warning("This place is farther from the sea, the town, a road or a service than any listing the model "
                   "learned from, so the model is guessing. Treat the value as unreliable.",
                   icon=":material/warning:")

    shared.section("Is an asking price fair?")
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    c1.number_input("Asking price (TL)", min_value=0.0, step=10_000.0, format="%.0f", key="vm_asking",
                    placeholder="e.g. 2500000", help="The total price in the ad, for the whole parcel.")
    tol = c2.slider("Tolerance ±%", 5, 30, 15, step=1, key="vm_tol",
                    help="How far from the estimate a price still counts as fair. The model's typical error is "
                         "about 35 %, so treat the verdict as a prompt to look closer.")
    if asking := ss.get("vm_asking"):
        try:
            fp = valuer.fair_price(asking, area, shown, tol / 100)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            alert, icon, word = LABEL_STYLE[fp.label]
            alert(f"Asking {shared.tl(fp.asking_tl_m2, 'TL/m²')} is {abs(fp.difference_pct):.0f} % "
                  f"{'below' if fp.difference_pct < 0 else 'above'} the estimate of {shared.tl(shown, 'TL/m²')}: "
                  f"{word} the ±{tol} % tolerance.", title=fp.label, icon=icon)

    shared.section("Price per m² by plot size, at this place")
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

    shared.section("The 5 nearest listings")
    comp = valuer.comparables(listings, sel["lon"], sel["lat"], k=5, exclude=sel.get("id"))
    table = comp[["point_id", "distance_km", "zoning", "area_m2", "unit_tl_m2"]].round(
        {"area_m2": 0, "unit_tl_m2": 0}).astype({"area_m2": "Int64", "unit_tl_m2": "Int64"})  # whole m², TL
    picked = st.dataframe(
        table.drop(columns="point_id"), hide_index=True, on_select="rerun", selection_mode="single-row",
        key=f"vm_comp_{sel.get('id')}_{sel['lat']}_{sel['lon']}",  # a fresh table per subject: no stale selection
        alt="The five nearest listings with distance, zoning, area and asking TL/m²",
        column_config={"distance_km": st.column_config.NumberColumn("km", format="%.1f", width=40,
                                                                    help="Straight-line distance"),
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
        st.caption(f"Their median asking price: {shared.tl(comp['unit_tl_m2'].median(), 'TL/m²')}. Select a row "
                   "to open that listing.")

    with st.expander("What the model measured here", icon=":material/layers:"):
        dist = {c.removeprefix("dist_").removesuffix("_m").replace("_", " ").capitalize(): f"{row[c] / 1000:.2f} km"
                for c in result.columns if c.startswith("dist_")}
        st.table(pd.DataFrame({"Straight-line distance": dist}), border="horizontal",
                 alt="Distances to OpenStreetMap features")
        rs = {"ndvi": ("NDVI, vegetation", "{:.2f}"), "ndbi": ("NDBI, built-up", "{:.2f}"),
              "mndwi": ("MNDWI, water", "{:.2f}"), "night_lights": ("Night lights, nW/cm²/sr", "{:.1f}"),
              "elevation_m": ("Elevation", "{:,.0f} m"), "slope_deg": ("Slope", "{:.1f}°"),
              "built_share": ("Built-up share, GHSL", "{:.0%}"), "lc_built_share": ("Built-up land cover", "{:.0%}"),
              "lc_vegetation_share": ("Tree, shrub or grass", "{:.0%}"), "lc_cropland_share": ("Cropland", "{:.0%}")}
        values = {label: ("–" if pd.isna(row[c]) else fmt.format(row[c])) for c, (label, fmt) in rs.items() if c in result}
        st.table(pd.DataFrame({"Within 250 m": values}), border="horizontal",
                 alt="Satellite measures within 250 m")
