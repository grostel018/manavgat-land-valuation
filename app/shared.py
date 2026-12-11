"""Shared pieces of the web app: the header every page shows and the cached data/model loaders.

Everything is read from local files, so the app runs without Google Earth Engine or any other online service.
The loaders key their cache on the file's modification time, so a retrained model or rebuilt dataset is picked
up without restarting the app.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import maplayers  # noqa: E402
from valuation import grid, storage, valuer  # noqa: E402
from valuation.features import DistanceLayers  # noqa: E402

DISCLAIMER = ("The results are guidance only. They are not an official appraisal by a licensed valuation expert.")
MANAVGAT_CENTER = (36.80, 31.45)
ALTERNATIVES_DIR = ROOT / "models" / "alternatives"  # the other models of the comparison (train_alternatives.py)

project = storage.load_project()


def header() -> None:
    """Project title, group members, supervisor and the disclaimer, with the model picker on the right."""
    members = " · ".join(f"{m['name']} ({m['student_no']})" for m in project["members"])
    text, picker = st.columns([4, 1.1], vertical_alignment="center")
    with text:
        st.markdown(f"**{project['title']}**")
        st.caption(f"{project['course']} · Group: {members} · Supervisor: {project['supervisor']}  \n"
                   f":material/info: {DISCLAIMER}")
    with picker:
        model_picker()


def panel_title(text: str) -> None:
    """Heading of a workbench panel (Layers, Properties)."""
    st.subheader(text, anchor=False)


def section(text: str) -> None:
    """A group inside a panel: sentence case, set apart by weight, not by capitals or icons."""
    st.markdown(f"**{text}**")


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_resource(max_entries=2, show_spinner="Loading the valuation model ...")
def _bundle(path: str, mtime: float):
    import joblib

    return joblib.load(path)


def model_bundle(path: Path = valuer.MODEL_PATH) -> dict | None:
    """The shipped trained model (version 1), or None if none has been trained yet."""
    return _bundle(str(path), _mtime(path)) if Path(path).exists() else None


@st.cache_data(show_spinner=False)
def _catalog(mtime: float) -> list[dict]:
    import json

    return json.loads((ALTERNATIVES_DIR / "index.json").read_text(encoding="utf-8"))["models"]


def model_catalog() -> list[dict]:
    """Every model the visitor can choose: the shipped one first, then the saved alternatives (name, file, setup,
    r2, rmse_tl_m2, fold_r2). Only the shipped model when the alternatives were not made."""
    shipped = model_bundle()
    if shipped is None:
        return []
    index = ALTERNATIVES_DIR / "index.json"
    entries = [e for e in _catalog(_mtime(index)) if e.get("file") is None or (ALTERNATIVES_DIR / e["file"]).exists()] \
        if index.exists() else []
    first = {"name": shipped["model_name"], "file": None, "setup": "tuned (nested spatial CV)", "shipped": True,
             "r2": shipped["cv"].get("r2"), "rmse_tl_m2": shipped["cv"].get("rmse_tl_m2"), "fold_r2": []}
    first.update(next((e for e in entries if e.get("shipped")), {}))
    return [first, *[e for e in entries if not e.get("shipped")]]


def bundle_named(name: str) -> dict | None:
    """The saved model called `name` (the shipped one or an alternative), None if there is no such file."""
    for entry in model_catalog():
        if entry["name"] == name:
            return model_bundle() if entry.get("shipped") else model_bundle(ALTERNATIVES_DIR / entry["file"])
    return None


def chosen_name() -> str | None:
    catalog = model_catalog()
    names = [e["name"] for e in catalog]
    choice = st.session_state.get("model_choice")
    return choice if choice in names else (names[0] if names else None)


def base_model() -> dict | None:
    """The chosen model as saved (version 1 of that model): the shipped LightGBM unless the visitor picked another."""
    name = chosen_name()
    return bundle_named(name) if name else None


def active_model() -> dict | None:
    """The model every page uses: the chosen model, or the visitor's retrained version of it if they made one (kept
    in their own session, see the Data & model page)."""
    override = st.session_state.get("model_override")
    if override is not None and override.get("base_name", override.get("model_name")) == chosen_name():
        return override
    return base_model()


def _on_model_change() -> None:
    st.session_state.pop("model_override", None)  # a retrained version belongs to the model it was made from
    st.session_state.pop("dm_previous", None)


def model_picker() -> None:
    """The 'Model' menu of the header: every page then values land with the chosen model."""
    catalog = model_catalog()
    if not catalog:
        return
    names = [e["name"] for e in catalog]
    st.session_state.setdefault("model_choice", names[0])
    if st.session_state.model_choice not in names:
        st.session_state.model_choice = names[0]
    by_name = {e["name"]: e for e in catalog}

    def label(name: str) -> str:
        e = by_name[name]
        tag = " (used by default)" if e.get("shipped") else (" (untuned)" if "default" in e.get("setup", "") else "")
        return f"{name}{tag}" + (f" · R² {e['r2']:.2f}" if e.get("r2") is not None else "")

    st.selectbox("Model used for the estimates", names, key="model_choice", format_func=label,
                 on_change=_on_model_change,
                 help="Every page values land with this model. LightGBM is the one we chose (best accuracy on "
                      "areas it had not seen). Pick another to see how it behaves; the Compare models page puts them "
                      "side by side. R² = share of price differences explained on unseen areas.")


def model_key(bundle: dict) -> str:
    """A name that changes whenever the model does (cache key for everything predicted with it)."""
    if bundle.get("version_id"):  # a retrained version (unique even when two visitors retrain at the same minute)
        return f"{bundle.get('version')}|{bundle['version_id']}"
    return str(bundle.get("version") or f"v1|{bundle.get('trained_on')}|{bundle.get('n_train')}|"
                                       f"{bundle.get('model_name')}")


@st.cache_resource(show_spinner="Loading the prediction grid ...")
def _grid(mtime: float):
    return grid.load_grid()


def grid_cells():
    """(cells with their location features, grid geometry), or None before predict_grid.py has run."""
    return _grid(_mtime(grid.GRID_FEATURES))


def grid_cell_label() -> str:
    """The stored grid's cell size for labels, e.g. '100 m' (predict_grid.py --cell decides it)."""
    g = grid_cells()
    return f"{g[1]['cell']:,.0f} m" if g is not None else "grid"


@st.cache_data(max_entries=48, show_spinner="Predicting the district ...")
def grid_prediction(key: str, _bundle: dict, zoning: str | None = None, parcel_items: tuple = ()):
    """Predicted TL/m² of the reference parcel (optionally another zoning / parcel details) in every grid cell."""
    cells, _ = grid_cells()
    return grid.predict_cells(_bundle, cells, zoning=zoning, parcel=dict(parcel_items) or None)


def price_grid_layer(bundle: dict, breaks, zoning: str | None = None, shown=None, title: str | None = None):
    """The value grid of `bundle` as a map layer for maplayers.base_map, or None without a stored grid."""
    g = grid_cells()
    if g is None:
        return None
    cells, meta = g
    key = model_key(bundle)
    pred = grid_prediction(key, bundle, zoning)
    return maplayers.price_layer(f"{key}|{zoning}", pred["pred_tl_m2"], pred["extrapolated"], cells, meta, breaks,
                                 shown, title or f"Estimated TL/m², {zoning or 'typical parcel'}")


@st.cache_resource(show_spinner="Loading the OpenStreetMap layers ...")
def distance_layers() -> DistanceLayers:
    return DistanceLayers.load()


@st.cache_data(max_entries=4, show_spinner=False)
def _listings(vp_mtime: float, cv_mtime: float, model_name: str | None):
    return valuer.load_public_listings({"model_name": model_name} if model_name else None)


@st.cache_data(max_entries=12, show_spinner=False)
def _listings_with_oof(key: str, _oof):
    out = _listings(_mtime(valuer.VALUE_POINTS_CSV), _mtime(valuer.CV_PREDICTIONS_CSV), None).copy()
    out["oof_tl_m2"] = out["point_id"].astype(str).map(_oof).astype(float)
    return out


def listings(bundle: dict | None):
    """Listing points with public columns only (+ out-of-fold predictions of the current model type).
    A retrained version carries its own listings (shipped + uploaded) with its own out-of-fold predictions; a saved
    alternative model carries its out-of-fold predictions (`oof`, TL/m² per point_id)."""
    if bundle is not None and bundle.get("listings") is not None:
        return bundle["listings"]
    if bundle is not None and bundle.get("oof") is not None:
        return _listings_with_oof(model_key(bundle), bundle["oof"])
    return _listings(_mtime(valuer.VALUE_POINTS_CSV), _mtime(valuer.CV_PREDICTIONS_CSV),
                     (bundle or {}).get("model_name"))


@st.cache_resource(show_spinner=False)
def boundary():
    return valuer.load_boundary()


@st.cache_data(show_spinner=False)
def district_bounds() -> list | None:
    """[[south, west], [north, east]] of the district, to open maps on all of it."""
    b = boundary()
    if b is None:
        return None
    west, south, east, north = b.bounds
    return [[south, west], [north, east]]


@st.cache_data(show_spinner=False)
def boundary_geojson() -> str | None:
    return valuer.BOUNDARY_GEOJSON.read_text(encoding="utf-8") if valuer.BOUNDARY_GEOJSON.exists() else None


@st.cache_data(show_spinner=False)
def places():
    return valuer.load_places()


def tl(v: float, unit: str = "TL") -> str:
    """12,345 TL (no decimals): the way prices are read in the listings."""
    return "–" if v is None or v != v else f"{v:,.0f} {unit}"
