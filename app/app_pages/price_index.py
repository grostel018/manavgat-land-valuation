"""Price index map: predicted TL/m² of a typical parcel as an index (district median = 100), per grid cell or per
mahalle, with a legend; click for details, a mahalle ranking and downloads.

  INDEX (left)     level (grid / mahalle), parcel zoning, index classes shown, map layers
  MAP (centre)     the index in diverging classes: blue below the district median, red above
  DETAILS (right)  district median, the clicked cell and mahalle, mahalle ranking, downloads

The index follows the active model (valuation.grid): a visitor's retrained model updates it at once.
"""

from __future__ import annotations


import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import maplayers
import shared
from valuation import grid, valuer
from valuation.features import to_projected

ss = st.session_state
MAP_HEIGHT, TOOLBAR_HEIGHT = 560, 49  # as on the other pages: the side panels end level with the map
MAHALLE_GEOJSON = valuer.ROOT / "data" / "boundary" / "mahalle.geojson"

bundle = shared.active_model()
if bundle is None:
    st.error("No trained model yet. Run `scripts/build_dataset.py`, then `scripts/train_models.py`.",
             icon=":material/error:")
    st.stop()
if shared.grid_cells() is None:
    st.error("No prediction grid yet. Run `scripts/predict_grid.py`.", icon=":material/error:")
    st.stop()
info = valuer.model_info(bundle)
key = shared.model_key(bundle)
cells, meta = shared.grid_cells()
reference = bundle.get("reference_parcel", {})
labels = grid.index_labels()


# ----------------------------------------------------------------------------- data (cached per model and zoning)
@st.cache_data(max_entries=24, show_spinner="Indexing the district ...")
def index_grid(model: str, _bundle: dict, zoning: str | None):
    pred = shared.grid_prediction(model, _bundle, zoning)
    index, median = grid.price_index(pred["pred_tl_m2"], pred["extrapolated"])
    return pred, index, median


@st.cache_resource(show_spinner=False)
def mahalle_areas():
    return gpd.read_file(MAHALLE_GEOJSON).to_crs(4326) if MAHALLE_GEOJSON.exists() else None


@st.cache_data(max_entries=24, show_spinner="Summarising by mahalle ...")
def mahalle_index(model: str, _bundle: dict, zoning: str | None) -> pd.DataFrame | None:
    areas = mahalle_areas()
    if areas is None:
        return None
    pred, index, _ = index_grid(model, _bundle, zoning)
    summary = grid.mahalle_summary(cells, pred["pred_tl_m2"], index, areas)
    summary["rank"] = summary["index"].rank(ascending=False, method="min").astype("Int64")
    return summary


@st.cache_data(max_entries=24, show_spinner=False)
def mahalle_geojson(model: str, _bundle: dict, zoning: str | None) -> str:
    summary = mahalle_index(model, _bundle, zoning)
    shapes = mahalle_areas()[["geometry"]].copy()
    shapes["geometry"] = shapes.to_crs(32636).geometry.simplify(25).to_crs(4326)  # lighter page, same picture
    return gpd.GeoDataFrame(summary.join(shapes), geometry="geometry", crs=4326).to_json()


def index_geotiff(index_values) -> bytes:
    """The index grid as a GeoTIFF (EPSG:32636, NaN = not indexed)."""
    import rasterio

    raster = grid.to_raster(index_values, cells, meta)
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", height=meta["rows"], width=meta["cols"], count=1, dtype="float32",
                      crs=meta["crs"], transform=grid.raster_transform(meta), nodata=np.nan, compress="deflate") as dst:
            dst.write(raster, 1)
            dst.set_band_description(1, "price index, district median = 100")
        return bytes(mem.read())


def cell_at(lon: float, lat: float) -> int | None:
    """Position in `cells` of the grid cell under a WGS84 point, or None outside the grid."""
    x, y = to_projected(lon, lat)
    row = int(np.floor((meta["top"] - float(y)) / meta["cell"]))
    col = int(np.floor((float(x) - meta["left"]) / meta["cell"]))
    hit = np.flatnonzero((cells["row"].to_numpy() == row) & (cells["col"].to_numpy() == col))
    return int(hit[0]) if len(hit) else None


def mahalle_at(lon: float, lat: float) -> str | None:
    import shapely

    areas = mahalle_areas()
    if areas is None:
        return None
    hit = areas[areas.covers(shapely.Point(lon, lat))]
    return str(hit["name"].iloc[0]) if len(hit) else None


def describe(value: float) -> str:
    if not np.isfinite(value):
        return "not indexed"
    return f"{value - 100:+.0f} % vs district median" if abs(value - 100) >= 0.5 else "at the district median"


# ----------------------------------------------------------------------------- panels
index_col, map_col, details_col = st.columns([1.2, 3.2, 1.7], gap="small")

with index_col, st.container(border=True, height=MAP_HEIGHT + TOOLBAR_HEIGHT):
    shared.panel_title("Price index")
    st.caption("100 = the middle (median) of the district. 150 = 50 % dearer, 50 = half the price.")
    level = st.segmented_control("Show by", ["Grid", "Mahalle"], default="Grid", key="pi_level", width="stretch",
                                 format_func=lambda v: f"{shared.grid_cell_label()} squares" if v == "Grid" else v,
                                 help=f"Squares: one value per {shared.grid_cell_label()} square. Mahalle: the median "
                                      "index of the squares in each mahalle or village area.") or "Grid"
    zoning = st.selectbox("Zoning of the parcel", [None, *bundle.get("categories", {}).get("zoning", [])],
                          key="pi_zoning",
                          format_func=lambda z: f"Typical parcel ({reference.get('zoning', '?')})" if z is None else z,
                          help="The same typical parcel (median area) valued in every cell, under this zoning.")
    shown_labels = st.pills("Index classes shown on the map", labels, selection_mode="multi", default=labels, key="pi_classes")
    shown = [labels.index(lb) for lb in shown_labels or []]
    st.divider()
    shared.section("Map layers")
    st.selectbox("Background map", ["Streets", "Satellite", "None"], key="pi_basemap",
                 help="Street map or satellite photo from the internet, optional. With None the map uses "
                      "only the app's own local layers.")
    show_boundary = st.checkbox("District boundary", value=True, key="pi_show_boundary")
    osm_on = [layer for layer in ("main_roads", "coast")
              if st.checkbox(maplayers.OSM_STYLE[layer][0], value=True, key=f"pi_osm_{layer}")]
    st.caption(f"Model: {info.name}, learned from {info.n_train} listings. Typical parcel: "
               f"{reference.get('area_m2', 0):,.0f} m², {reference.get('title_deed', '?')}.")

pred, index, median = index_grid(key, bundle, zoning)
summary = mahalle_index(key, bundle, zoning)

with map_col:
    st.markdown(f"**100 = district median, {median:,.0f} TL/m²** · {np.isfinite(index).mean():.0%} of the district "
                f"indexed · {zoning or 'typical parcel'}")
    layer = maplayers.index_layer(f"{key}|{zoning}", index, cells, meta, median, shown) if level == "Grid" else None
    fmap, legend = maplayers.base_map(shared.MANAVGAT_CENTER, ss.get("pi_basemap") or "None",
                                      shared.boundary_geojson() if show_boundary else None, osm_on, layer,
                                      bounds=shared.district_bounds())
    if level == "Mahalle" and summary is not None:
        colours = grid.INDEX_COLORS

        def style(feature):
            value = feature["properties"].get("index")
            if value is None or not np.isfinite(value):
                return {"fillColor": maplayers.NO_VALUE_GREY, "fillOpacity": 0.55, "color": "#5C6773", "weight": 0.6}
            cls = int(grid.index_class([value])[0])
            return {"fillColor": colours[cls], "fillOpacity": 0.75 if cls in shown else 0.0, "color": "#5C6773",
                    "weight": 0.6}

        folium.GeoJson(
            mahalle_geojson(key, bundle, zoning), name="Mahalle index", style_function=style,
            highlight_function=lambda _: {"weight": 2.2, "color": maplayers.SELECTED_COLOR},
            tooltip=folium.GeoJsonTooltip(["name", "index", "median_tl_m2", "cells"],
                                          aliases=["Mahalle", "Index", "Median TL/m²", "Cells"], localize=True),
        ).add_to(fmap)
        legend.append((f"Price index by mahalle (100 = {median:,.0f} TL/m²)",
                       [(c, lb, "square") for i, (c, lb) in enumerate(zip(colours, labels)) if i in shown]
                       + [(maplayers.NO_VALUE_GREY, "Too few indexed cells", "square")]))
    maplayers.finish_map(fmap, legend)

    selected = folium.FeatureGroup(name="Selected")
    if ss.get("pi_click"):
        folium.CircleMarker(ss.pi_click, radius=8, color=maplayers.SELECTED_COLOR, weight=3,
                            fill=False).add_to(selected)
    out = st_folium(fmap, key="pi_map", height=MAP_HEIGHT, use_container_width=True, feature_group_to_add=selected,
                    returned_objects=["last_clicked"]) or {}
    click = out.get("last_clicked")
    click = (round(click["lat"], 6), round(click["lng"], 6)) if click else None
    if click and click != ss.get("pi_seen_click"):
        ss.pi_seen_click = ss.pi_click = click
        st.rerun()
    approximate = mahalle_areas() is not None and str(mahalle_areas()["source"].iloc[0]).startswith("Approximate")
    st.caption("Mahalle areas: " + ("approximate, drawn around each mahalle / village point (OSM has no complete "
                                    "boundaries here)" if approximate else "OpenStreetMap")
               + " · grey: outside the range of the training data, not indexed")

with details_col, st.container(border=True, height=MAP_HEIGHT + TOOLBAR_HEIGHT):
    shared.panel_title("Details")
    m1, m2 = st.columns(2)
    m1.metric("Median TL/m²", f"{median:,.0f}",
              help="The middle estimate of the district's reliable squares: this is index 100")
    m2.metric("Area with a value", f"{np.isfinite(index).mean():.0%}",
              help="Share of the district inside the training range; grey squares have no reliable value")

    if ss.get("pi_click"):
        lat, lon = ss.pi_click
        shared.section("Clicked place")
        i = cell_at(lon, lat)
        name = mahalle_at(lon, lat)
        rows = {"Latitude, longitude": f"{lat:.5f}, {lon:.5f}"}
        if i is not None:
            value = float(index[i])
            rows.update({"Index of this square": "–" if not np.isfinite(value) else f"{value:.0f} ({describe(value)})",
                         "Cell TL/m²": shared.tl(float(pred["pred_tl_m2"].iloc[i]), "TL/m²")})
        else:
            rows["Cell"] = "outside the district"
        if name and summary is not None and (summary["name"] == name).any():
            row = summary[summary["name"] == name].iloc[0]
            rows["Mahalle"] = name
            if pd.notna(row["index"]):
                rows["Mahalle index"] = f"{row['index']:.0f} (rank {row['rank']} of {summary['index'].notna().sum()})"
        st.table(pd.DataFrame({"Value": rows}).astype(str), hide_header=True, border="horizontal",
                 alt="Index of the clicked point")
    else:
        st.caption("Click the map for the index of a cell and its mahalle.")

    if summary is not None:
        shared.section("Mahalle ranking")
        ranking = (summary.dropna(subset=["index"]).sort_values("index", ascending=False)
                   [["rank", "name", "index", "median_tl_m2"]])
        st.dataframe(ranking, hide_index=True, height=220, alt="Mahalles ranked by price index",
                     column_config={"rank": st.column_config.NumberColumn("#", width=28),
                                    "name": st.column_config.TextColumn("Mahalle", width=110),
                                    "index": st.column_config.NumberColumn("Index", format="%.0f", width=50),
                                    "median_tl_m2": st.column_config.NumberColumn("TL/m²", format="localized",
                                                                                  width=60)})

    shared.section("Download")
    cells_out = pd.DataFrame({"longitude": cells["longitude"], "latitude": cells["latitude"], "x": cells["x"],
                              "y": cells["y"], "pred_tl_m2": pred["pred_tl_m2"].round(0),
                              "price_index": np.round(index, 1), "extrapolated": pred["extrapolated"]})
    suffix = (zoning or "typical").lower().replace(" ", "_").replace("&", "and").replace("+", "and")
    st.download_button("Index grid (GeoTIFF)", index_geotiff(index), f"manavgat_price_index_{suffix}.tif",
                       mime="image/tiff", icon=":material/download:", width="stretch")
    st.download_button("Index per cell (CSV)", cells_out.to_csv(index=False).encode("utf-8-sig"),
                       f"manavgat_price_index_cells_{suffix}.csv", mime="text/csv", icon=":material/download:",
                       width="stretch")
    if summary is not None:
        st.download_button("Index per mahalle (CSV)", summary.drop(columns=["source"], errors="ignore")
                           .to_csv(index=False).encode("utf-8-sig"), f"manavgat_price_index_mahalle_{suffix}.csv",
                           mime="text/csv", icon=":material/download:", width="stretch")
