"""Data & model: upload new listings and feature data, retrain, compare before / after, download the results.

  ACTIVE MODEL   version, date, listings, spatial-CV accuracy; "Back to version 1"
  1 UPLOAD       templates + column guide | file upload with row-level checks, accepted rows on a map
  2 RETRAIN      refit with the uploaded data -> accuracy before / after, value map, price index and change map
  3 DOWNLOAD     listings with predictions, value grid, price index, model card (active model, public columns only)

A retrained version lives in the visitor's own session (docs/PLAN.md, decisions of 5 Dec): every page uses it,
nobody else is affected, and version 1 (the shipped model) is one click away.
"""

from __future__ import annotations

import json

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

import maplayers
import shared
from valuation import grid, retrain, upload, valuer

ss = st.session_state
MAP_HEIGHT = 420
SECTIONS = ["Upload", "Retrain and compare", "Download"]
VIEWS = ["Value map", "Price index", "Change"]
FEATURE_COLOR, ROAD_COLOR = "#3BB2A5", "#C2185B"
RESULTS_MD = shared.ROOT / "docs" / "model_results.md"

shipped = shared.base_model()  # version 1 of the chosen model (the shipped LightGBM unless another was picked)
if shipped is None:
    st.error("No trained model yet. Run `scripts/build_dataset.py`, then `scripts/train_models.py`.",
             icon=":material/error:")
    st.stop()
active = shared.active_model()
g = shared.grid_cells()


# ----------------------------------------------------------------------------- cached work
@st.cache_resource(show_spinner="Loading the training data ...")
def base_rows() -> pd.DataFrame:
    return retrain.base_training()


@st.cache_data(max_entries=2, show_spinner="Scoring version 1 with spatial block CV ...")
def shipped_scores(model: str, _bundle: dict) -> dict:
    summary, _ = retrain.evaluate(_bundle, base_rows())
    return retrain.score_row(retrain.version_label(_bundle), summary, len(base_rows()))


@st.cache_data(max_entries=8, show_spinner="Checking the listings ...")
def check_listings(data: bytes, name: str, model: str) -> upload.Checked:
    table = upload.read_table(data, name)
    return upload.validate_listings(table, shared.boundary(), existing=shared.listings(shipped),
                                    known_zonings=shipped.get("categories", {}).get("zoning"))


@st.cache_data(max_entries=8, show_spinner="Checking the features ...")
def check_features(data: bytes, name: str) -> upload.CheckedFeatures:
    return upload.validate_features(data, name, shared.boundary())


def version_scores(bundle: dict) -> dict:
    """Accuracy of a version, all scored the same way (spatial block CV with the tuned parameters fixed)."""
    if bundle.get("version_no"):
        return retrain.score_row(retrain.version_label(bundle), bundle["cv"], bundle["n_train"])
    return shipped_scores(shared.model_key(bundle), bundle)


def grid_values(bundle: dict) -> tuple[pd.DataFrame, np.ndarray, float]:
    pred = shared.grid_prediction(shared.model_key(bundle), bundle)
    index, median = grid.price_index(pred["pred_tl_m2"], pred["extrapolated"])
    return pred, index, median


def draw_features(fmap, features) -> None:
    for f in features:
        if len(f.coords) > 1:
            folium.PolyLine(f.coords, color=ROAD_COLOR, weight=4, tooltip=f.kind).add_to(fmap)
        else:
            folium.CircleMarker(f.coords[0], radius=7, color="#2A2F36", weight=2, fill_color=FEATURE_COLOR,
                                fill_opacity=1, tooltip=f.kind).add_to(fmap)


@st.cache_resource(max_entries=2, show_spinner="Refitting version 1 with other random seeds ...")
def shipped_seed_models(model: str, _bundle: dict) -> list:
    return retrain.seed_fits(_bundle, base_rows())


def seed_grids(key: str, bundle: dict) -> list[np.ndarray]:
    """The district predicted by the bundle's model refitted with each noise seed (retrain.NOISE_SEEDS)."""
    models = bundle.get("noise_models") if bundle.get("version_no") else shipped_seed_models(key, bundle)
    return [shared.grid_prediction(f"{key}|seed{i}", {**bundle, "model": m})["pred_tl_m2"].to_numpy()
            for i, m in enumerate(models or [])]


def back_to_v1() -> None:
    ss.pop("model_override", None)
    ss.pop("dm_previous", None)


def keep_upload(widget: str, store: str) -> None:
    """Keep the uploaded file (name, bytes) in the session: a file uploader that is not on the page (another
    section) loses its file, but the retrain section still needs it. Runs only when the visitor changes the file."""
    f = ss.get(widget)
    if f is None:
        ss.pop(store, None)
    else:
        ss[store] = (f.name, f.getvalue())


def clear_uploads() -> None:
    for k in ("dm_upload_listings", "dm_upload_features"):
        ss.pop(k, None)
    ss.dm_upload_gen = ss.get("dm_upload_gen", 0) + 1  # new uploader keys: the boxes empty too


# ----------------------------------------------------------------------------- active model
info = valuer.model_info(active)
with st.container(border=True):
    head, action = st.columns([5, 1], vertical_alignment="center")
    with head:
        st.subheader("Data & model", anchor=False)
        st.caption("Upload new listings or feature data, retrain the model, compare it with the version before and "
                   "download the valuation results. A retrained version stays in your own session: every page uses "
                   "it, nobody else is affected.")
    with action:
        st.button("Back to version 1", icon=":material/undo:", on_click=back_to_v1, width="stretch",
                  disabled=active is shipped, key="dm_back",
                  help="Use the shipped model again (trained on the collected listings).")
    with st.container(horizontal=True):
        st.metric("Active version", retrain.version_label(active).split(" · ")[0], border=True,
                  help=retrain.version_label(active))
        st.metric("Trained", str(info.trained_on), border=True)
        st.metric("Model", info.name, border=True)
        st.metric("Training listings", f"{info.n_train:,}", border=True)
        st.metric("Accuracy, R²", "–" if info.r2 is None else f"{info.r2:.3f}", border=True,
                  help="Share of the price differences explained in areas the model had not seen (1 = perfect, "
                       "0 = no better than the average). Spatial block cross-validation: whole 2 km blocks are held out, so a test listing never has "
                       "a near-identical neighbour in training. Version 1's score comes from nested tuning (the "
                       "report's number); retrained versions keep version 1's parameters, so Retrain and compare "
                       "scores every version that same way (fixed parameters) to compare like with like.")
        st.metric("Typical error (RMSE)", "–" if info.rmse_tl_m2 is None else f"{info.rmse_tl_m2:,.0f} TL/m²",
                  border=True, help="The typical size of an error in TL per m²; large misses count more.")

section = st.segmented_control("Section", SECTIONS, default=SECTIONS[0], key="dm_section", required=True,
                               label_visibility="collapsed")

# ----------------------------------------------------------------------------- 1 upload: templates and files
if section == "Upload":
    left, right = st.columns([1, 1.6], gap="medium")
    with left, st.container(border=True):
        shared.panel_title("Templates")
        st.caption("Start from a template: one example row with the columns the upload expects. Column names may "
                   "also be Turkish (enlem, boylam, fiyat, imar, ilan_tarihi). Never add İlan No, URLs or seller "
                   "details: such columns are dropped.")
        st.download_button("Listings template (CSV)", upload.listings_template_csv(), "listings_template.csv",
                           mime="text/csv", icon=":material/download:", width="stretch", on_click="ignore")
        st.download_button("Listings template (GeoJSON)", upload.listings_template_geojson(),
                           "listings_template.geojson", mime="application/geo+json", icon=":material/download:",
                           width="stretch", on_click="ignore")
        st.download_button("Features template (GeoJSON)", upload.features_template_geojson(),
                           "features_template.geojson", mime="application/geo+json", icon=":material/download:",
                           width="stretch", on_click="ignore",
                           help="New parks, bus / metro stations, schools, hospitals, hotels (points) and main roads "
                                "(lines), each with a `type` property.")
        shared.section("Listing columns")
        st.dataframe(upload.column_guide(), hide_index=True, width="stretch", alt="Columns of the listings template")
        shared.section("Feature types")
        st.caption("Park · Bus / metro station · School · Hospital / clinic · Hotel / resort (Point) · "
                   "Main road (LineString). Coordinates in WGS 84 longitude / latitude.")
    with right, st.container(border=True):
        shared.panel_title("Upload")
        up1, up2 = st.columns(2)
        with up1:
            gen = ss.get("dm_upload_gen", 0)
            st.file_uploader("New listings (CSV or GeoJSON)", type=["csv", "geojson", "json"],
                             key=f"dm_listings_file_{gen}", max_upload_size=10, on_change=keep_upload,
                             args=(f"dm_listings_file_{gen}", "dm_upload_listings"),
                             help=f"Up to {upload.MAX_ROWS} rows. Row 1 is the first data row (line 2 in Excel).")
        with up2:
            st.file_uploader("New features (GeoJSON)", type=["geojson", "json"], key=f"dm_features_file_{gen}",
                             max_upload_size=10, on_change=keep_upload,
                             args=(f"dm_features_file_{gen}", "dm_upload_features"),
                             help=f"Up to {upload.MAX_FEATURES} features, each with a `type` property.")
        kept = [v[0] for k in ("dm_upload_listings", "dm_upload_features") if (v := ss.get(k))]
        if kept:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("In use: " + ", ".join(kept))
                st.button("Clear uploads", icon=":material/delete_sweep:", on_click=clear_uploads, key="dm_clear",
                          type="tertiary")

# The checks run in every section, so Retrain sees the rows the Upload section accepted
listing_file, feature_file = ss.get("dm_upload_listings"), ss.get("dm_upload_features")  # (name, bytes)
accepted, features, problems = pd.DataFrame(columns=upload.ACCEPTED_COLUMNS), [], []
checked = checked_features = None
if listing_file is not None:
    try:
        checked = check_listings(listing_file[1], listing_file[0], shared.model_key(shipped))
        accepted = checked.rows
    except upload.UploadError as e:
        problems.append(f"Listings: {e}")
if feature_file is not None:
    try:
        checked_features = check_features(feature_file[1], feature_file[0])
        features = checked_features.features
    except upload.UploadError as e:
        problems.append(f"Features: {e}")

# ----------------------------------------------------------------------------- 1 upload: check results
if section == "Upload":
    with right:
        for p in problems:
            st.error(p, icon=":material/error:")
        if checked is not None:
            with st.container(horizontal=True):
                st.metric("Rows read", checked.n_read, border=True)
                st.metric("Accepted", len(checked.rows), border=True)
                st.metric("Left out (errors)", checked.n_rejected, border=True)
                st.metric("Warnings", len(checked.warnings), border=True)
            if checked.issues:
                st.dataframe(upload.issue_table(checked.issues), hide_index=True, width="stretch", height=220,
                             alt="Problems found in the uploaded listings")
            else:
                st.success("Every row passed the checks.", icon=":material/check_circle:")
        if checked_features is not None:
            st.caption(f"Features: {len(checked_features.features)} of {checked_features.n_read} accepted.")
            if checked_features.issues:
                st.dataframe(upload.issue_table(checked_features.issues), hide_index=True, width="stretch",
                             alt="Problems found in the uploaded features")
        if len(accepted) or features:
            fmap, legend = maplayers.base_map(shared.MANAVGAT_CENTER, "Streets", shared.boundary_geojson(),
                                              bounds=shared.district_bounds())
            for r in accepted.itertuples():
                folium.CircleMarker((r.latitude, r.longitude), radius=6, color="#FFFFFF", weight=1.5,
                                    fill_color=maplayers.SELECTED_COLOR, fill_opacity=0.95,
                                    tooltip=f"Row {r.row}: {r.zoning}, {r.area_m2:,.0f} m², {r.unit_tl_m2:,.0f} TL/m²"
                                    ).add_to(fmap)
            draw_features(fmap, features)
            legend.append(("Upload", [(maplayers.SELECTED_COLOR, "Accepted listing", "point"),
                                      (FEATURE_COLOR, "New feature", "point"), (ROAD_COLOR, "New main road", "line")]))
            maplayers.finish_map(fmap, legend)
            st_folium(fmap, key="dm_upload_map", height=MAP_HEIGHT, use_container_width=True, returned_objects=[])
            st.caption("Next: open **Retrain and compare** above.")
        elif listing_file is None and feature_file is None:
            st.info("Upload a listings file, a features file or both, then open **Retrain and compare**.",
                    icon=":material/upload_file:")

# ----------------------------------------------------------------------------- 2 retrain and compare
elif section == "Retrain and compare":
    next_no = (active.get("version_no") or 1) + 1
    with st.container(border=True):
        shared.panel_title("Retrain")
        what = []
        if len(accepted):
            what.append(f"{len(accepted)} uploaded listing{'s' * (len(accepted) != 1)}")
        if features:
            what.append(f"{len(features)} new feature{'s' * (len(features) != 1)}")
        for p in problems:
            st.error(p, icon=":material/error:")
        st.markdown(f"Training data: the {len(base_rows())} listings of version 1"
                    + (f" **+ {' and '.join(what)}**." if what else
                       (". None of the uploaded rows passed the checks: see the problems in **Upload**."
                        if listing_file or feature_file else ". Upload listings or features first (section **Upload**).")))
        st.caption(f"Model: {shipped['model_name']} (change it in the menu at the top right). "
                   "The model is refitted with the tuned parameters of version 1 (the full tuning takes several "
                   "minutes, too long for a web request). Before and after are scored the same way: spatial block "
                   "cross-validation with 2 km blocks. Each retrain starts from the version 1 data plus the files "
                   "uploaded now.")
        go = st.button(f"Retrain as version {next_no}", type="primary", icon=":material/model_training:",
                       disabled=not what, key="dm_retrain")
    if go:
        with st.status("Retraining ...", expanded=True) as status:
            st.write(f"Location features of {len(accepted)} uploaded listings (OpenStreetMap distances, satellite "
                     "layers around each point) ...")
            new_rows = (retrain.upload_rows(accepted, shared.distance_layers()) if len(accepted)
                        else pd.DataFrame(columns=base_rows().columns))
            st.write("Accuracy of the version before (spatial block CV) ...")
            version_scores(active)
            st.write("Refitting and scoring the new version ...")
            new = retrain.retrain(shipped, base_rows(), new_rows, features, version_no=next_no, parent=active)
            new["base_name"] = shipped["model_name"]
            new["listings"] = retrain.public_listings_for(new, shared.listings(shipped), new_rows)
            st.write("Predicting the district with the new version ...")
            grid_values(new)
            ss.dm_previous = active
            ss.model_override = new
            status.update(label=f"Retrained: {new['version']}", state="complete", expanded=False)
        st.rerun()

    previous = ss.get("dm_previous")
    if active is shipped or previous is None:
        st.info("No retrained version yet. After a retrain this section compares it with the version before: "
                "accuracy, value map, price index and change map.", icon=":material/compare_arrows:")
    else:
        before, after = version_scores(previous), version_scores(active)
        with st.container(border=True):
            shared.panel_title("Accuracy before and after")
            st.caption(f"Before: {before['version']}  ·  After: {after['version']}  ·  "
                       f"{active.get('n_new', 0)} uploaded listings used for training"
                       f"{' (of ' + str(active['n_uploaded']) + ')' if active.get('n_uploaded', 0) != active.get('n_new', 0) else ''}, "
                       f"{len(active.get('added_features') or [])} new features")
            with st.container(horizontal=True):
                st.metric("R²", f"{after['r2']:.3f}", f"{after['r2'] - before['r2']:+.3f}", border=True)
                st.metric("RMSE (TL/m²)", f"{after['rmse_tl_m2']:,.0f}",
                          f"{after['rmse_tl_m2'] - before['rmse_tl_m2']:+,.0f}", delta_color="inverse", border=True)
                st.metric("MAE (TL/m²)", f"{after['mae_tl_m2']:,.0f}",
                          f"{after['mae_tl_m2'] - before['mae_tl_m2']:+,.0f}", delta_color="inverse", border=True)
                st.metric("R² (log scale)", f"{after['r2_log']:.3f}", f"{after['r2_log'] - before['r2_log']:+.3f}",
                          border=True)
                st.metric("Training listings", f"{after['rows']:,}", f"{after['rows'] - before['rows']:+,}",
                          border=True)
            table = pd.DataFrame([{"state": "Before", **before}, {"state": "After", **after}])
            st.dataframe(table, hide_index=True, width="stretch", alt="Accuracy before and after the update",
                         column_order=["state", "version", "rows", "r2", "rmse_tl_m2", "mae_tl_m2", "mape_pct",
                                       "r2_log"],
                         column_config={"state": "State", "version": "Version", "rows": "Listings",
                                        "r2": st.column_config.NumberColumn("R²", format="%.3f"),
                                        "rmse_tl_m2": st.column_config.NumberColumn("RMSE (TL/m²)", format="%,.0f"),
                                        "mae_tl_m2": st.column_config.NumberColumn("MAE (TL/m²)", format="%,.0f"),
                                        "mape_pct": st.column_config.NumberColumn("MAPE (%)", format="%.1f"),
                                        "r2_log": st.column_config.NumberColumn("R² (log)", format="%.3f")})

        if g is not None:
            cells, meta = g
            pred_b, index_b, median_b = grid_values(previous)
            pred_a, index_a, median_a = grid_values(active)
            reliable = ~(pred_a["extrapolated"].to_numpy() | pred_b["extrapolated"].to_numpy())
            key_a, key_b = shared.model_key(active), shared.model_key(previous)
            seeds_a = [pred_a["pred_tl_m2"].to_numpy(), *seed_grids(key_a, active)]
            seeds_b = [pred_b["pred_tl_m2"].to_numpy(), *seed_grids(key_b, previous)]
            n = min(len(seeds_a), len(seeds_b))
            change, t = retrain.seed_matched_change(seeds_b[:n], seeds_a[:n])
            real = retrain.real_change(change, t, reliable)
            shown_change = np.where(real, change, 0.0)  # not significant: drawn as "about 0"
            ref = active.get("reference_parcel", {})
            with st.container(border=True):
                shared.panel_title("What changed on the map")
                st.caption(f"The typical parcel ({shared.tl(ref.get('area_m2'), 'm²')}, {ref.get('zoning')}) valued in "
                           f"every {shared.grid_cell_label()} cell by both versions, inside the training range. The "
                           "tree models sample rows at random, so refitting the same data with another seed already "
                           f"moves cells by a few %. Both versions are therefore fitted with {n} seeds; a cell counts "
                           "as changed when the change, averaged over the seed-matched pairs, is at least 1 % and "
                           "significant (t-test across the pairs, 95 %).")
                with st.container(horizontal=True):
                    st.metric("District median", shared.tl(median_a, "TL/m²"),
                              f"{(median_a / median_b - 1) * 100:+.1f} %", border=True,
                              help="Median predicted TL/m² of the reliable cells (index 100), main fits.")
                    st.metric("Cells that changed", f"{real.sum() / max(reliable.sum(), 1) * 100:.1f} %",
                              border=True, help="Share of reliable cells with a significant change of 1 % or more.")
                    st.metric("Up / down", f"{(real & (change > 0)).sum():,} / {(real & (change < 0)).sum():,} cells",
                              border=True)
                    st.metric("Median change there", f"{np.median(change[real]):+.1f} %" if real.any() else "–",
                              border=True)
                    st.metric("Median change, all cells", f"{np.median(change[reliable]):+.1f} %", border=True,
                              help="Averaged over the seed-matched pairs, so less noisy than one refit.")
                view = st.segmented_control("Map", VIEWS, default=VIEWS[0], key="dm_view", required=True)
                if view == "Change":
                    layer = maplayers.change_layer(f"{shared.model_key(previous)}>{key_a}", shown_change, cells,
                                                   meta, "Change beyond refit noise, typical parcel's TL/m²")
                    fmap, legend = maplayers.base_map(shared.MANAVGAT_CENTER, "Streets", shared.boundary_geojson(),
                                                      grid_layer=layer, bounds=shared.district_bounds())
                    draw_features(fmap, active.get("added_features") or [])
                    maplayers.finish_map(fmap, legend)
                    st_folium(fmap, key="dm_change_map", height=MAP_HEIGHT + 60, use_container_width=True,
                              returned_objects=[])
                else:
                    breaks = valuer.class_breaks(pred_b["pred_tl_m2"][~pred_b["extrapolated"]])
                    sides = [("Before", previous, pred_b, index_b, median_b), ("After", active, pred_a, index_a, median_a)]
                    for col, (label, b, pred, index, median) in zip(st.columns(2, gap="small"), sides):
                        with col:
                            st.markdown(f"**{label}** · {retrain.version_label(b)}")
                            key = shared.model_key(b)
                            layer = (maplayers.price_layer(key, pred["pred_tl_m2"], pred["extrapolated"], cells, meta,
                                                           breaks, title="Estimated TL/m², typical parcel")
                                     if view == "Value map" else maplayers.index_layer(key, index, cells, meta, median))
                            fmap, legend = maplayers.base_map(shared.MANAVGAT_CENTER, "Streets",
                                                              shared.boundary_geojson(), grid_layer=layer,
                                                              bounds=shared.district_bounds())
                            if label == "After":
                                draw_features(fmap, active.get("added_features") or [])
                            maplayers.finish_map(fmap, legend)
                            st_folium(fmap, key=f"dm_{label.lower()}_map", height=MAP_HEIGHT,
                                      use_container_width=True, returned_objects=[])

# ----------------------------------------------------------------------------- 3 download
else:
    listings = shared.listings(active).copy()
    listings["value_class"] = valuer.value_classes(listings["unit_tl_m2"], listings["oof_tl_m2"]).to_numpy()
    listings["difference_pct"] = (listings["unit_tl_m2"] / listings["oof_tl_m2"] - 1.0) * 100.0
    listings = listings.rename(columns={"oof_tl_m2": "predicted_tl_m2"})
    stamp = retrain.version_label(active).split(" · ")[0]

    def listings_geojson() -> bytes:
        pts = listings.dropna(subset=["longitude", "latitude"])
        gdf = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts["longitude"], pts["latitude"]), crs=4326)
        return gdf.to_json(na="null", drop_id=True).encode("utf-8")

    def grid_csv() -> bytes:
        from pyproj import Transformer

        cells, meta = g
        pred, index, _ = grid_values(active)
        lon, lat = Transformer.from_crs(meta["crs"], "EPSG:4326", always_xy=True).transform(
            cells["x"].to_numpy(), cells["y"].to_numpy())
        out = pd.DataFrame({"longitude": np.round(lon, 6), "latitude": np.round(lat, 6),
                            "x": cells["x"].round(1).to_numpy(), "y": cells["y"].round(1).to_numpy(),
                            "pred_tl_m2": pred["pred_tl_m2"].round(1).to_numpy(),
                            "low_tl_m2": pred["low_tl_m2"].round(1).to_numpy(),
                            "high_tl_m2": pred["high_tl_m2"].round(1).to_numpy(),
                            "price_index": np.round(index, 1),
                            "outside_training_range": pred["extrapolated"].to_numpy()})
        return out.to_csv(index=False).encode("utf-8")

    def grid_tiff() -> bytes:
        cells, meta = g
        pred, index, _ = grid_values(active)
        return grid.geotiff({"predicted TL/m2": pred["pred_tl_m2"], "low TL/m2 (10 %)": pred["low_tl_m2"],
                             "high TL/m2 (90 %)": pred["high_tl_m2"], "price index (median = 100)": index,
                             "outside training range (1 = yes)": pred["extrapolated"].astype(float)}, cells, meta)

    def model_card() -> bytes:
        mi, scores = valuer.model_info(active), version_scores(active)
        card = {
            "title": shared.project["title"], "version": retrain.version_label(active), "model": mi.name,
            "trained": mi.trained_on, "training_listings": mi.n_train, "target": active.get("target"),
            "validation": f"spatial block cross-validation, {active.get('block_m', 2000):.0f} m blocks",
            "accuracy": {k: round(float(scores[k]), 4) for k in ("r2", "rmse_tl_m2", "mae_tl_m2", "mape_pct", "r2_log")},
            "accuracy_version_1_nested_tuning": {k: round(float(shipped["cv"][k]), 4)
                                                 for k in ("r2", "rmse_tl_m2", "mae_tl_m2", "r2_log")},
            "parameters": active.get("params"), "features": active["numeric"] + active["categorical"],
            "typical_parcel": active.get("reference_parcel"),
            "retrained_from": active.get("parent"),
            "uploaded": {"listings": int(active.get("n_uploaded", active.get("n_new", 0))),
                         "listings_used_for_training": int(active.get("n_new", 0)),
                         "features": [f.kind for f in active.get("added_features") or []]},
            "note": shared.DISCLAIMER,
        }
        return json.dumps(card, ensure_ascii=False, indent=2, default=str).encode("utf-8")

    st.caption(f"Valuation results of the active version ({retrain.version_label(active)}). Public columns only: "
               "no listing numbers, URLs, block / parcel or seller details.")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1, st.container(border=True, height="stretch"):
        shared.panel_title("Listings")
        st.caption(f"{len(listings)} listings with the asking TL/m², the model's value (out-of-fold: predicted while "
                   "that listing was held out) and the fair-price class (±15 %).")
        st.download_button("Listings with predictions (CSV)", listings.to_csv(index=False).encode("utf-8-sig"),
                           f"manavgat_listings_valued_{stamp}.csv", mime="text/csv", icon=":material/download:",
                           width="stretch", on_click="ignore")
        st.download_button("Listings with predictions (GeoJSON)", listings_geojson,
                           f"manavgat_listings_valued_{stamp}.geojson", mime="application/geo+json",
                           icon=":material/download:", width="stretch", on_click="ignore")
    with c2, st.container(border=True, height="stretch"):
        shared.panel_title("Value grid and price index")
        st.caption(f"Every {shared.grid_cell_label()} cell: predicted TL/m² of the typical parcel with its 80 % "
                   "range, the price index (district median = 100) and the outside-training-range flag. GeoTIFF in "
                   "EPSG:32636 (UTM 36N).")
        st.download_button("Value grid (GeoTIFF, 5 bands)", grid_tiff, f"manavgat_value_grid_{stamp}.tif",
                           mime="image/tiff", icon=":material/download:", width="stretch", on_click="ignore",
                           disabled=g is None)
        st.download_button("Value grid (CSV, one row per cell)", grid_csv, f"manavgat_value_grid_{stamp}.csv",
                           mime="text/csv", icon=":material/download:", width="stretch", on_click="ignore",
                           disabled=g is None)
        st.page_link("app_pages/price_index.py", label="Price index per mahalle", icon=":material/grid_on:")
    with c3, st.container(border=True, height="stretch"):
        shared.panel_title("Model card")
        st.caption("Version, date, accuracy, tuned parameters, the 40 features and the typical parcel the maps value.")
        st.download_button("Model card (JSON)", model_card, f"manavgat_model_card_{stamp}.json",
                           mime="application/json", icon=":material/download:", width="stretch", on_click="ignore")
        if RESULTS_MD.exists():
            st.download_button("Model comparison (Markdown)", RESULTS_MD.read_bytes(), "model_results.md",
                               mime="text/markdown", icon=":material/download:", width="stretch", on_click="ignore",
                               help="All models compared for the report (version 1).")
