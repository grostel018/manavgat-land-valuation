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

GRID_TIF = ROOT / "data" / "processed" / "prediction_grid.tif"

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
EDGE_FILL_CELLS = 3  # edge cells whose centre fell outside the district take the value of their neighbours


GRID_ZONING_TIF = ROOT / "data" / "processed" / "prediction_grid_zoning.tif"


def grid_zonings() -> list[str]:
    """Zonings of the per-zoning grid (band descriptions), empty if predict_grid.py has not written it."""
    import rasterio

    if not GRID_ZONING_TIF.exists():
        return []
    with rasterio.open(GRID_ZONING_TIF) as src:
        return [d or f"band {i + 1}" for i, d in enumerate(src.descriptions)]


@st.cache_data(max_entries=24, show_spinner="Preparing the prediction grid ...")
def grid_image(mtimes: tuple, breaks: tuple, zoning: str | None = None,
               shown_classes: tuple | None = None) -> tuple[np.ndarray, list] | None:
    """The prediction grid as an RGBA image in WGS84, classed with `breaks`, clipped to the district, + bounds.

    `zoning` picks that band of the per-zoning grid (default: the reference parcel's grid); `shown_classes`
    (class indices 0..4) hides the other price classes. The 250 m cells keep their values (nearest neighbour), but
    the image is drawn with ~30 m pixels and cut along the district boundary, as a raster is clipped to the study
    area in GIS. Cells along the edge whose centre lay just outside the district (so the grid left them empty) get
    their neighbours' value first, so the surface covers all the land up to the boundary and stops at the coast.
    """
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.fill import fillnodata
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds

    from valuation.valuer import load_boundary

    if not GRID_TIF.exists():
        return None
    with rasterio.open(GRID_TIF) as src:
        pred, flag = src.read(1).astype(np.float32), src.read(4).astype(np.float32)
        src_transform, src_crs, src_bounds = src.transform, src.crs, src.bounds
    if zoning is not None:
        zonings = grid_zonings()
        if zoning not in zonings:
            return None
        with rasterio.open(GRID_ZONING_TIF) as src:  # same cells as the main grid; extrapolation flag shared
            pred = src.read(zonings.index(zoning) + 1).astype(np.float32)
    valid = np.isfinite(pred)
    keep = valid.astype(np.uint8)
    reach = fillnodata(valid.astype(np.float32), mask=keep, max_search_distance=EDGE_FILL_CELLS) > 0.5
    pred = fillnodata(np.where(valid, pred, 0).astype(np.float32), mask=keep, max_search_distance=EDGE_FILL_CELLS)
    flag = fillnodata(np.where(valid, flag, 0).astype(np.float32), mask=keep, max_search_distance=EDGE_FILL_CELLS)
    pred[~reach] = np.nan

    west, south, east, north = transform_bounds(src_crs, "EPSG:4326", *src_bounds)
    w, h = int(np.ceil((east - west) / DISPLAY_RES_DEG)), int(np.ceil((north - south) / DISPLAY_RES_DEG))
    dst_transform = from_origin(west, north, DISPLAY_RES_DEG, DISPLAY_RES_DEG)
    out = np.full((2, h, w), np.nan, np.float32)
    for i, band in enumerate((pred, flag)):
        reproject(band, out[i], src_transform=src_transform, src_crs=src_crs, src_nodata=np.nan,
                  dst_transform=dst_transform, dst_crs="EPSG:4326", dst_nodata=np.nan,
                  resampling=Resampling.nearest)
    pred, flag = out
    boundary = load_boundary()
    if boundary is not None:  # clip to the district (its outline follows the coast)
        pred[geometry_mask([boundary], out_shape=(h, w), transform=dst_transform)] = np.nan

    rgba = np.zeros((h, w, 4), np.uint8)
    ok = np.isfinite(pred)
    classes = np.clip(np.searchsorted(np.asarray(breaks), pred, side="right"), 0, len(PRICE_COLORS) - 1)
    if shown_classes is not None:
        ok &= np.isin(classes, list(shown_classes))
    palette = np.array([_rgb(c) for c in PRICE_COLORS], np.uint8)
    rgba[ok, :3] = palette[classes[ok]]
    rgba[ok, 3] = 150
    outside = ok & (flag > 0.5)
    rgba[outside, :3], rgba[outside, 3] = _rgb(NO_VALUE_GREY), 140
    south = north - DISPLAY_RES_DEG * h
    east = west + DISPLAY_RES_DEG * w
    return rgba, [[south, west], [north, east]]


def _mtimes() -> tuple:
    return tuple(f.stat().st_mtime if f.exists() else 0.0 for f in (GRID_TIF, GRID_ZONING_TIF))


def add_grid(fmap, breaks, zoning: str | None = None, shown_classes=None) -> bool:
    img = grid_image(_mtimes(), tuple(float(b) for b in breaks), zoning,
                     None if shown_classes is None else tuple(sorted(shown_classes)))
    if img is None:
        return False
    rgba, bounds = img
    folium.raster_layers.ImageOverlay(rgba, bounds=bounds, mercator_project=True, name="Predicted TL/m²",
                                      interactive=False, zindex=1).add_to(fmap)
    return True


# ----------------------------------------------------------------------------- the workbench map
BASEMAPS = {
    "Streets": ("OpenStreetMap", None),
    "Satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                  "Esri World Imagery"),
}
FAIR_COLORS = {"Underpriced": "#2E9E5B", "Fair": "#1A6FC4", "Overpriced": "#D9534F", "No prediction": "#B8BEC6"}
SELECTED_COLOR = "#1A6FC4"  # the accent: the selected feature is the one thing highlighted on the map


def base_map(center, basemap: str, boundary_geojson: str | None, osm_layers=(), grid_breaks=None,
             grid_zoning: str | None = None, grid_classes=None, grid_title: str = "Predicted TL/m² (grid)",
             bounds=None):
    """The map every page starts from: optional basemap, value grid, district outline, OSM reference layers and a
    metric scale bar. `bounds` ([[south, west], [north, east]]) opens the map on the whole district.
    Returns (map, legend sections); add page layers, then call `finish_map`."""
    fmap = new_map(location=center, zoom_start=10, tiles=None, prefer_canvas=True)
    if bounds is not None:
        fmap.fit_bounds(bounds, padding=(8, 8))
    fmap.add_child(ScaleBar())
    if basemap in BASEMAPS:
        tiles, attr = BASEMAPS[basemap]
        folium.TileLayer(tiles, attr=attr, name=basemap).add_to(fmap)
    legend = []
    if grid_breaks is not None and add_grid(fmap, grid_breaks, grid_zoning, grid_classes):
        items = price_items(grid_breaks)
        if grid_classes is not None:
            items = [it for i, it in enumerate(items) if i in set(grid_classes)]
        legend.append((grid_title, [(c, lbl, "square") for c, lbl in items]
                       + [(NO_VALUE_GREY, "Outside training range", "square")]))
    if boundary_geojson is not None:
        folium.GeoJson(boundary_geojson, name="Manavgat district", control=False, interactive=False,
                       style_function=lambda _: {"fill": False, "color": "#2A2F36", "weight": 1.8,
                                                 "dashArray": "6 4"}).add_to(fmap)
    for layer in osm_layers:
        add_osm_layer(fmap, layer)
    if osm_layers:
        legend.append(("Reference (OSM)", [(OSM_STYLE[layer][1], OSM_STYLE[layer][0], OSM_STYLE[layer][2])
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
