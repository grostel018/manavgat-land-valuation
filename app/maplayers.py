"""Map layers of the web app, all from local files: OSM reference layers, the prediction grid, a legend.

Cartography follows common practice for price maps: one sequential palette (light = low, dark red = high) with
quantile classes, shared by the listing points and the prediction grid so they can be compared by eye; a
legend and a scale bar on the map; reference layers drawn thin and muted so they do not compete with the data.
"""

from __future__ import annotations

import base64
import json
import re
from functools import lru_cache
from pathlib import Path

import folium
import numpy as np
import streamlit as st
from branca.element import MacroElement, Template
from folium.plugins import Fullscreen, MeasureControl, MousePosition

from valuation.features import OSM_GPKG
from valuation.valuer import ROOT


# ----------------------------------------------------------------------------- self-contained map page
# The brief allows no third-party services while the app runs (an online basemap only as an option). Folium
# normally loads Leaflet, its plugins, jQuery and Bootstrap from public CDNs. Instead, the files in app/vendor/
# (Leaflet 1.9.4 BSD-2, leaflet.fullscreen 3.0.0, leaflet-measure 2.1.7, Leaflet.MousePosition: MIT) are handed
# to the page as data: URLs in folium's own library slots, with the CSS icons inlined too. streamlit-folium loads
# those slots as real <script> / <link> tags, so the map runs with no internet connection and no CDN request.
VENDOR = Path(__file__).resolve().parent / "vendor"
VENDOR_ASSETS = {  # class -> (js files, css files), in load order
    folium.Map: (["leaflet/leaflet.js"], ["leaflet/leaflet.css"]),
    Fullscreen: (["fullscreen/Control.FullScreen.min.js"], ["fullscreen/Control.FullScreen.css"]),
    MeasureControl: (["measure/leaflet-measure.min.js"], ["measure/leaflet-measure.min.css"]),
    MousePosition: (["mouseposition/L.Control.MousePosition.min.js"], ["mouseposition/L.Control.MousePosition.min.css"]),
}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _image_uri(path: Path) -> str:
    mime = {".png": "image/png", ".svg": "image/svg+xml"}[path.suffix.lower()]
    return f"data:{mime};base64,{_b64(path.read_bytes())}"


def _css_with_inline_images(path: Path) -> str:
    def inline(m):
        ref = m.group(1).strip("'\"")
        if ref.startswith(("#", "data:")):
            return m.group(0)
        img = path.parent / ref.replace("_@2X", "")  # hi-dpi variants fall back to the 1x icon
        return f"url({_image_uri(img)})" if img.exists() else "none"  # unused icons (default marker) dropped
    return re.sub(r"url\(([^)]*)\)", inline, path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def vendor_uri(rel: str) -> str:
    path = VENDOR / rel
    if path.suffix == ".css":
        return f"data:text/css;base64,{_b64(_css_with_inline_images(path).encode())}"
    return f"data:text/javascript;base64,{_b64(path.read_bytes())}"


for _cls, (_js, _css) in VENDOR_ASSETS.items():
    _cls.default_js = [(Path(f).stem, vendor_uri(f)) for f in _js]
    _cls.default_css = [(Path(f).stem, vendor_uri(f)) for f in _css]
folium.Map.glyphicons_css = ""  # marker icon font hosted on jsDelivr; the app draws no icon markers


def new_map(**kwargs) -> folium.Map:
    """A folium map that carries its own Leaflet copy (no CDN requests)."""
    return folium.Map(**kwargs)
# ColorBrewer YlOrRd, 5 classes: the usual sequential scheme for land / house price maps
PRICE_COLORS = ["#FFFFB2", "#FECC5C", "#FD8D3C", "#F03B20", "#BD0026"]
NO_VALUE_GREY = "#B8BEC6"
ZONING_COLORS = ["#1A6FC4", "#3BB2A5", "#F2A93B", "#D9534F", "#7E6BC4", "#5C6773", "#8BC34A", "#E377C2",
                 "#17BECF", "#BCBD22", "#8C564B"]

# layer -> (label, colour, kind) for the OSM reference layers the valuation features are measured from
OSM_STYLE = {
    "main_roads": ("Main roads", "#3A3F45", "line"),
    "coast": ("Coastline", "#1A6FC4", "line"),
    "rivers": ("Rivers", "#4FA3E0", "line"),
    "city_centre": ("Town centre", "#2A2F36", "point"),
    "public_transport": ("Bus stops / stations", "#7E6BC4", "point"),
    "schools": ("Schools", "#F2A93B", "point"),
    "hospitals": ("Hospitals / clinics", "#D9534F", "point"),
    "parks": ("Parks / gardens", "#3BB2A5", "point"),
    "hotels": ("Hotels / resorts", "#C2185B", "point"),
}


@st.cache_data(show_spinner=False)
def osm_geojson(layer: str) -> str | None:
    """One OSM layer in WGS84 as GeoJSON text: lines simplified to ~15 m, other shapes as points."""
    import geopandas as gpd
    import pyogrio

    if not OSM_GPKG.exists() or layer not in {n for n, _ in pyogrio.list_layers(OSM_GPKG)}:
        return None
    gdf = gpd.read_file(OSM_GPKG, layer=layer)[["geometry"]]
    if OSM_STYLE[layer][2] == "line":
        gdf["geometry"] = gdf.geometry.simplify(15)
    else:
        gdf["geometry"] = gdf.geometry.representative_point()
    return gdf.to_crs("EPSG:4326").to_json()


def add_osm_layer(fmap, layer: str) -> None:
    import folium

    gj = osm_geojson(layer)
    if gj is None:
        return
    label, color, kind = OSM_STYLE[layer]
    if kind == "line":
        folium.GeoJson(gj, name=label, control=False, interactive=False,
                       style_function=lambda _, c=color: {"color": c, "weight": 1.6, "opacity": 0.85}).add_to(fmap)
    else:
        group = folium.FeatureGroup(name=label, control=False).add_to(fmap)
        for f in json.loads(gj)["features"]:
            lon, lat = f["geometry"]["coordinates"]
            folium.CircleMarker((lat, lon), radius=3, color="#FFFFFF", weight=1, fill=True, fill_color=color,
                                fill_opacity=1.0, interactive=False).add_to(group)


DISPLAY_RES_DEG = 0.0003  # ~30 m display pixels: fine enough for the grid edge to follow the coast / boundary
EDGE_FILL_CELLS = 3  # edge cells whose centre fell outside the district take their nearest neighbour's class
OUTSIDE_RANGE = 99  # class code: cell outside the range of the training data (drawn grey, not trusted)
HIDDEN = -1  # class code: cell not shown (filtered out)


@st.cache_data(max_entries=48, show_spinner="Preparing the map layer ...")
def class_image(key: str, _classes: np.ndarray, meta_json: str, palette: tuple, alpha: int = 150):
    """A class raster on the analysis grid (UTM; 0..n = palette index, OUTSIDE_RANGE = grey, HIDDEN = not drawn,
    NaN = outside the district) as an RGBA image in WGS84 and its bounds. `key` names the content for the cache.

    The cells keep their class, but the image is drawn with ~30 m pixels and cut along the district boundary, as
    a raster is clipped to the study area in GIS. Edge cells whose centre lay just outside the district (left empty
    by the grid) first take the class of their nearest cell, so the surface covers all the land up to the boundary
    and stops at the coastline."""
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds
    from scipy.ndimage import distance_transform_edt

    from valuation.valuer import load_boundary

    meta = json.loads(meta_json)
    src_transform = from_origin(meta["left"], meta["top"], meta["cell"], meta["cell"])
    cls = np.asarray(_classes, dtype=np.float32).copy()
    empty = ~np.isfinite(cls)
    if empty.any() and (~empty).any():  # nearest-neighbour fill at the edge (classes must not be blended)
        dist, (ri, ci) = distance_transform_edt(empty, return_indices=True)
        near = empty & (dist <= EDGE_FILL_CELLS)
        cls[near] = cls[ri[near], ci[near]]
    src_bounds = rasterio.transform.array_bounds(meta["rows"], meta["cols"], src_transform)
    west, south, east, north = transform_bounds(meta["crs"], "EPSG:4326", src_bounds[0], src_bounds[1],
                                                src_bounds[2], src_bounds[3])
    w, h = int(np.ceil((east - west) / DISPLAY_RES_DEG)), int(np.ceil((north - south) / DISPLAY_RES_DEG))
    dst_transform = from_origin(west, north, DISPLAY_RES_DEG, DISPLAY_RES_DEG)
    out = np.full((h, w), np.nan, np.float32)
    reproject(cls, out, src_transform=src_transform, src_crs=meta["crs"], src_nodata=np.nan,
              dst_transform=dst_transform, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.nearest)
    boundary = load_boundary()
    if boundary is not None:  # clip to the district (its outline follows the coast)
        out[geometry_mask([boundary], out_shape=(h, w), transform=dst_transform)] = np.nan

    rgba = np.zeros((h, w, 4), np.uint8)
    colours = np.array([_rgb(c) for c in palette], np.uint8)
    drawn = np.isfinite(out) & (out >= 0) & (out < len(palette))
    rgba[drawn, :3] = colours[out[drawn].astype(int)]
    rgba[drawn, 3] = alpha
    grey = out == OUTSIDE_RANGE
    rgba[grey, :3], rgba[grey, 3] = _rgb(NO_VALUE_GREY), alpha - 10
    return rgba, [[north - DISPLAY_RES_DEG * h, west], [north, west + DISPLAY_RES_DEG * w]]


def price_layer(key: str, pred_tl_m2, extrapolated, cells, meta: dict, breaks, shown=None,
                title: str = "Estimated TL/m²"):
    """(rgba, bounds, legend section) of predicted TL/m² in the price classes, optionally only `shown` classes."""
    from valuation.grid import to_raster

    cls = np.clip(np.searchsorted(np.asarray(breaks), np.asarray(pred_tl_m2, float), side="right"),
                  0, len(PRICE_COLORS) - 1).astype(np.float32)
    cls[np.asarray(extrapolated, bool)] = OUTSIDE_RANGE
    if shown is not None:
        cls[~np.isin(cls, list(shown)) & (cls != OUTSIDE_RANGE)] = HIDDEN
    rgba, bounds = class_image(f"price|{key}|{tuple(map(float, breaks))}|{shown}", to_raster(cls, cells, meta),
                               json.dumps(meta), tuple(PRICE_COLORS))
    items = [it for i, it in enumerate(price_items(breaks)) if shown is None or i in set(shown)]
    return rgba, bounds, (title, [(c, lbl, "square") for c, lbl in items]
                          + [(NO_VALUE_GREY, "No reliable value (outside the data)", "square")])


def index_layer(key: str, index, cells, meta: dict, median_tl_m2: float, shown=None):
    """(rgba, bounds, legend section) of the price index (district median = 100) in diverging classes."""
    from valuation.grid import INDEX_COLORS, index_class, index_labels, to_raster

    cls = index_class(index).astype(np.float32)
    cls[cls < 0] = OUTSIDE_RANGE  # no index: outside the training range
    if shown is not None:
        cls[~np.isin(cls, list(shown)) & (cls != OUTSIDE_RANGE)] = HIDDEN
    rgba, bounds = class_image(f"index|{key}|{shown}", to_raster(cls, cells, meta), json.dumps(meta),
                               tuple(INDEX_COLORS), alpha=175)
    items = [(c, lbl, "square") for i, (c, lbl) in enumerate(zip(INDEX_COLORS, index_labels()))
             if shown is None or i in set(shown)]
    return rgba, bounds, (f"Price index (100 = district median, {median_tl_m2:,.0f} TL/m²)",
                          items + [(NO_VALUE_GREY, "No reliable value (outside the data)", "square")])


def change_layer(key: str, change_pct, cells, meta: dict, title: str = "Change in the estimate"):
    """(rgba, bounds, legend section) of a scenario's % change per cell; cells that barely change are not drawn."""
    from valuation.grid import to_raster
    from valuation.scenario import CHANGE_COLORS, NO_CHANGE_CLASS, change_class, change_labels

    cls = change_class(change_pct).astype(np.float32)
    cls[cls == NO_CHANGE_CLASS] = HIDDEN
    present = set(np.unique(cls[cls >= 0]).astype(int))
    rgba, bounds = class_image(f"change|{key}", to_raster(cls, cells, meta), json.dumps(meta),
                               tuple(CHANGE_COLORS), alpha=190)
    items = [(c, lbl, "square") for i, (c, lbl) in enumerate(zip(CHANGE_COLORS, change_labels())) if i in present]
    return rgba, bounds, (title, items or [("#FFFFFF", "No cell changes by 1 % or more", "square")])


def add_image(fmap, rgba, bounds, name: str) -> None:
    folium.raster_layers.ImageOverlay(rgba, bounds=bounds, mercator_project=True, name=name, interactive=False,
                                      zindex=1).add_to(fmap)


# ----------------------------------------------------------------------------- the workbench map
BASEMAPS = {
    "Streets": ("OpenStreetMap", None),
    "Satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                  "Esri World Imagery"),
}
FAIR_COLORS = {"Underpriced": "#2E9E5B", "Fair": "#1A6FC4", "Overpriced": "#D9534F", "No prediction": "#B8BEC6"}
SELECTED_COLOR = "#1A6FC4"  # the accent: the selected feature is the one thing highlighted on the map


def base_map(center, basemap: str, boundary_geojson: str | None, osm_layers=(), grid_layer=None, bounds=None):
    """The map every page starts from: optional basemap, a grid layer ((rgba, bounds, legend section), from
    price_layer / index_layer), district outline, OSM reference layers and a metric scale bar. `bounds`
    ([[south, west], [north, east]]) opens the map on the whole district.
    Returns (map, legend sections); add page layers, then call `finish_map`."""
    fmap = new_map(location=center, zoom_start=10, tiles=None, prefer_canvas=True)
    if bounds is not None:
        fmap.fit_bounds(bounds, padding=(8, 8))
    fmap.add_child(ScaleBar())
    if basemap in BASEMAPS:
        tiles, attr = BASEMAPS[basemap]
        folium.TileLayer(tiles, attr=attr, name=basemap).add_to(fmap)
    legend = []
    if grid_layer is not None:
        rgba, img_bounds, section = grid_layer
        add_image(fmap, rgba, img_bounds, section[0])
        legend.append(section)
    if boundary_geojson is not None:
        folium.GeoJson(boundary_geojson, name="Manavgat district", control=False, interactive=False,
                       style_function=lambda _: {"fill": False, "color": "#2A2F36", "weight": 1.8,
                                                 "dashArray": "6 4"}).add_to(fmap)
    for layer in osm_layers:
        add_osm_layer(fmap, layer)
    if osm_layers:
        legend.append(("OpenStreetMap", [(OSM_STYLE[layer][1], OSM_STYLE[layer][0], OSM_STYLE[layer][2])
                                           for layer in osm_layers]))
    return fmap, legend


def finish_map(fmap, legend) -> None:
    """Legend, full-screen, measure tool and cursor coordinates."""
    if legend:
        fmap.add_child(Legend(legend))
    Fullscreen(position="topright").add_to(fmap)
    MeasureControl(position="topright", primary_length_unit="meters", secondary_length_unit="kilometers",
                   primary_area_unit="sqmeters", secondary_area_unit="hectares").add_to(fmap)
    MousePosition(position="bottomright", separator="  ·  ", prefix="WGS 84 lat, lng", num_digits=5,
                  lng_first=False, empty_string="").add_to(fmap)


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def price_items(breaks) -> list[tuple[str, str]]:
    """Legend labels for quantile classes, open-ended at both ends (< first break, > last break)."""
    b = [f"{v:,.0f}" for v in breaks]
    if not b:
        return [(PRICE_COLORS[0], "All values")]
    labels = [f"< {b[0]}", *[f"{b[i]} – {b[i + 1]}" for i in range(len(b) - 1)], f"> {b[-1]}"]
    return list(zip(PRICE_COLORS, labels))


class ScaleBar(MacroElement):
    """A metric-only scale bar (Leaflet's default also shows feet and miles)."""

    _template = Template(
        "{% macro script(this, kwargs) %}"
        "L.control.scale({imperial: false, maxWidth: 140, position: 'bottomleft'})"
        ".addTo({{ this._parent.get_name() }});"
        "{% endmacro %}"
    )


class Legend(MacroElement):
    """A map legend in the lower-left corner (Leaflet control), as on printed and web maps."""

    def __init__(self, sections: list[tuple[str, list[tuple[str, str, str]]]]):
        super().__init__()
        rows = []
        for title, items in sections:
            rows.append(f'<div style="font-weight:600;margin:6px 0 3px">{title}</div>')
            for color, label, shape in items:
                if shape == "line":
                    sym = (f'<span style="display:inline-block;width:16px;height:0;border-top:2px solid {color};'
                           'vertical-align:middle;margin-right:6px"></span>')
                elif shape == "square":
                    sym = (f'<span style="display:inline-block;width:12px;height:12px;background:{color};'
                           'opacity:.85;margin-right:6px;vertical-align:-1px;border:1px solid #9AA3AD"></span>')
                else:
                    sym = (f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
                           f'background:{color};border:1px solid #2A2F36;margin:0 7px 0 1px;vertical-align:-1px">'
                           '</span>')
                rows.append(f'<div style="white-space:nowrap">{sym}{label}</div>')
        html = "".join(rows)
        self._template = Template(
            "{% macro html(this, kwargs) %}"
            '<div style="position:absolute;z-index:9999;left:10px;bottom:38px;background:rgba(255,255,255,.94);'
            "border:1px solid #DDE1E6;border-radius:3px;padding:4px 10px 8px;font:12px 'Source Sans Pro',Arial,sans-serif;"
            f'color:#2A2F36;box-shadow:0 1px 3px rgba(0,0,0,.15);max-height:60%;overflow:auto">{html}</div>'
            "{% endmacro %}"
        )
