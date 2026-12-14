"""UI tests of the web app (app/app.py) with Streamlit's AppTest.

They run the real app in-process against the current model and dataset (models/, data/processed/, both
git-ignored), so they are skipped on a checkout where the model has not been trained yet.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from valuation import grid, storage, valuer

APP = str(Path(__file__).resolve().parent.parent / "app" / "app.py")
PAGES = ["app_pages/valuation_map.py", "app_pages/find_land.py", "app_pages/scenarios.py",
         "app_pages/price_index.py", "app_pages/compare_models.py", "app_pages/data_model.py", "app_pages/help.py",
         "app_pages/testing.py"]
TEAM_ONLY = pytest.mark.skipif(not (Path(APP).parent / "app_pages" / "testing.py").exists(),
                               reason="team-only Testing page: not in the public copy")
PAGES = [p for p in PAGES if (Path(APP).parent / p).exists()]
needs_model = pytest.mark.skipif(not (valuer.MODEL_PATH.exists() and valuer.VALUE_POINTS_CSV.exists()),
                                 reason="no trained model / dataset (run build_dataset.py + train_models.py)")


def _text(at) -> str:
    parts = [e.value for e in [*at.markdown, *at.caption, *at.subheader, *at.header, *at.info, *at.warning,
                               *at.success, *at.error]]
    return "\n".join(str(p) for p in parts)


def _button(at, label):
    return next(b for b in at.button if b.label == label)


@pytest.fixture
def team_copy(monkeypatch):
    """The team's app, with the Testing page, also when the tests run where the public flags are set."""
    for var in ("SPACE_ID", "CME434_PUBLIC"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def at(team_copy):
    return AppTest.from_file(APP, default_timeout=60).run()


@needs_model
@pytest.mark.parametrize("page", PAGES)
def test_every_page_shows_title_members_supervisor_and_disclaimer(at, page):
    at.switch_page(page).run()
    assert not at.exception
    text = _text(at)
    project = storage.load_project()
    assert project["title"] in text and project["supervisor"] in text
    for m in project["members"]:
        assert m["name"] in text
    assert "guidance only" in text and "licensed valuation expert" in text


@needs_model
def test_map_page_starts_with_a_prompt_and_model_info(at):
    assert not at.exception
    text = _text(at)
    assert "Click any place" in text and "areas it had not seen" in text
    assert not at.metric


@needs_model
def test_choosing_a_listing_shows_value_details_and_fair_price(at):
    listings = valuer.load_public_listings(None)
    pid = listings.point_id.iloc[0]
    at.selectbox(key="vm_pick").set_value(pid).run()
    assert not at.exception
    assert at.metric[0].label == "Estimated TL/m²" and float(at.metric[0].value.replace(",", "")) > 0
    assert at.number_input(key="vm_area").value == pytest.approx(listings.area_m2.iloc[0])
    assert at.number_input(key="vm_asking").value == pytest.approx(listings.price_tl.iloc[0])
    labels = {a.title if hasattr(a, "title") else None for a in [*at.success, *at.info, *at.error]}
    assert labels & {"Underpriced", "Fair", "Overpriced"}
    assert at.dataframe, "comparable listings"
    nearest = valuer.comparables(listings, listings.longitude.iloc[0], listings.latitude.iloc[0], exclude=pid)
    assert len(at.dataframe[0].value) == 5 == len(nearest) and pid not in set(nearest.point_id)
    assert at.table, "listing details table"
    text = _text(at) + "\n".join(str(t.value) for t in at.table)
    assert "sahibinden.com/ilan" not in text  # no private listing links


@needs_model
def test_clicking_a_location_values_it_and_fair_price_follows_the_asking_price(at):
    at.session_state["vm_pending"] = {"kind": "location", "id": None, "lat": 36.78, "lon": 31.45}  # near Manavgat
    at.run()
    assert not at.exception
    assert at.metric[0].label == "Estimated TL/m²"
    pred = float(at.metric[0].value.replace(",", ""))
    area = at.number_input(key="vm_area").value
    at.number_input(key="vm_asking").set_value(round(pred * area * 2)).run()  # twice the predicted value
    assert any(e.title == "Overpriced" for e in at.error)
    at.number_input(key="vm_asking").set_value(round(pred * area * 0.5)).run()
    assert any(e.title == "Underpriced" for e in at.success)


@needs_model
def test_typed_coordinates_are_valued_and_a_listing_choice_clears_them(at):
    at.text_input(key="vm_coords").input("Latitude, longitude\t36.92794, 31.37642").run()
    assert not at.exception
    assert at.session_state["vm_sel"]["lat"] == 36.92794 and at.session_state["vm_sel"]["lon"] == 31.37642
    assert at.metric[0].label == "Estimated TL/m²" and float(at.metric[0].value.replace(",", "")) > 0
    at.text_input(key="vm_coords").input("not a place").run()
    assert not at.exception and at.session_state["vm_sel"]["lat"] == 36.92794  # the selection stays
    pid = at.selectbox(key="vm_pick").options[0]
    at.selectbox(key="vm_pick").set_value(pid).run()
    assert at.session_state["vm_coords"] == "" and at.session_state["vm_sel"]["kind"] == "listing"


@needs_model
def test_changing_parcel_details_changes_the_value(at):
    at.session_state["vm_pending"] = {"kind": "location", "id": None, "lat": 36.78, "lon": 31.45}
    at.run()
    before = at.metric[0].value
    zonings = at.selectbox(key="vm_zoning").options
    other = next(z for z in zonings if z != at.selectbox(key="vm_zoning").value)
    at.selectbox(key="vm_zoning").set_value(other)
    _button(at, "Update estimate").click().run()  # parcel details apply on submit, like a properties panel
    assert not at.exception and at.metric[0].value != before
    _button(at, "Reset").click().run()  # back to the default parcel
    assert at.selectbox(key="vm_zoning").value != other and at.metric[0].value == before


@needs_model
def test_a_click_outside_the_district_is_not_valued(at):
    at.session_state["vm_pending"] = {"kind": "location", "id": None, "lat": 39.9, "lon": 32.85}  # Ankara
    at.run()
    assert not at.exception and not at.metric
    assert any("outside Manavgat" in w.value for w in at.warning)


@pytest.mark.skipif(not grid.GRID_FEATURES.exists(), reason="no stored grid yet (run predict_grid.py)")
def test_grid_overlay_is_clipped_to_the_district_and_covers_the_coast():
    import json
    import sys

    import numpy as np

    sys.path.insert(0, str(Path(APP).parent))
    import maplayers

    cells, meta = grid.load_grid()
    classes = grid.to_raster(np.zeros(len(cells)), cells, meta)  # every cell in class 0
    rgba, ((south, west), (north, east)) = maplayers.class_image.__wrapped__(
        "test", classes, json.dumps(meta), tuple(maplayers.PRICE_COLORS))
    h, w = rgba.shape[:2]

    def alpha(lat, lon):  # the overlay is drawn linear in latitude (mercator_project re-projects it)
        return rgba[int((north - lat) / (north - south) * h), int((lon - west) / (east - west) * w), 3]

    assert alpha(36.70, 31.45) == 0       # the sea south of Manavgat: transparent
    assert alpha(36.79, 31.44) > 0        # Manavgat town: valued
    assert alpha(36.7685, 31.3890) > 0    # Side old town, on the coast: covered up to the shore


# Basemap tiles are the one allowed online part (brief: an optional background layer); nothing else may be fetched.
BASEMAP_HOSTS = {"server.arcgisonline.com", "tile.openstreetmap.org", "{s}.tile.openstreetmap.org"}


def _fetched_hosts(html: str) -> set[str]:
    """Hosts the browser would actually request: script / link / img sources, CSS url() and @import.
    (Links inside library comments or XML namespaces are never fetched, so they do not count.)"""
    import re

    q = "[" + chr(34) + chr(39) + "]"  # a quote, either kind
    patterns = [r"(?:src|href)\s*=\s*" + q + r"https?://([^/" + chr(34) + chr(39) + r"]+)",
                r"url\(\s*" + q + r"?https?://([^/" + chr(34) + chr(39) + r")]+)",
                r"@import\s+" + q + r"https?://([^/" + chr(34) + chr(39) + r"]+)"]
    return {h for pat in patterns for h in re.findall(pat, html)}


def test_map_page_embeds_leaflet_and_fetches_nothing_but_the_optional_basemap():
    import sys

    sys.path.insert(0, str(Path(APP).parent))
    import maplayers
    from folium.plugins import Fullscreen, MeasureControl, MousePosition

    fmap = maplayers.new_map(location=(36.8, 31.4), zoom_start=10, tiles=None)
    for control in (Fullscreen(), MeasureControl(), MousePosition()):
        control.add_to(fmap)
    fmap.add_child(maplayers.ScaleBar())
    fmap.add_child(maplayers.Legend([("Test", [("#FFFFB2", "< 1", "square")])]))
    html = fmap.get_root().render()
    assert "data:text/javascript;base64," in html  # Leaflet travels inside the page
    assert _fetched_hosts('<script src="https://cdn.example.net/a.js"></script>') == {"cdn.example.net"}  # self-check
    stray = _fetched_hosts(html) - BASEMAP_HOSTS - {"leafletjs.com"}  # the "Leaflet" attribution is a link, not a fetch
    assert not stray, f"the map page would fetch from {stray}"


def test_app_theme_loads_no_web_fonts():
    config = (Path(APP).parent / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "http" not in config.split("[theme]")[1].split("[client]")[0]


def test_app_makes_no_outside_calls_through_streamlit_settings():
    """Found 14 Dec in the browser: started from the repository root, Streamlit also reads the root
    .streamlit/config.toml, whose collection-form font comes from fonts.googleapis.com; a ":material/..." page icon is
    downloaded from fonts.gstatic.com; and usage statistics go to Streamlit unless switched off."""
    import tomllib

    config = tomllib.loads((Path(APP).parent / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["theme"]["font"] in {"sans-serif", "serif", "monospace"}  # a bundled font overrides the root's
    assert config["browser"]["gatherUsageStats"] is False
    source = Path(APP).read_text(encoding="utf-8")
    assert 'page_icon=":material' not in source and "favicon.png" in source
    assert (Path(APP).parent / "favicon.png").is_file()


# ----------------------------------------------------------------------------- Find land
@pytest.fixture
def fl():
    at = AppTest.from_file(APP, default_timeout=60).run()
    return at.switch_page("app_pages/find_land.py").run()


@needs_model
def test_find_land_starts_with_every_listing_ranked_best_value_first(fl):
    assert not fl.exception
    listings = valuer.load_public_listings(None).dropna(subset=["latitude", "longitude", "unit_tl_m2"])
    assert fl.metric[0].label == "Matches" and fl.metric[0].value == str(len(listings))
    ranked = fl.dataframe[0].value
    diffs = ranked["difference_pct"].dropna().to_list()
    assert diffs == sorted(diffs)  # cheapest against the model's value first


@needs_model
def test_find_land_budget_and_zoning_narrow_the_search(fl):
    fl.number_input(key="fl_budget").set_value(1_500_000).run()
    ranked = fl.dataframe[0].value
    assert not fl.exception and 0 < len(ranked) < int(fl.metric[0].value) + 1
    assert (ranked["price_tl"] <= 1_500_000).all()
    zone_of = valuer.load_public_listings(None).set_index("point_id")["zoning"]
    zoning = zone_of[ranked["point_id"].iloc[0]]
    fl.session_state["fl_zonings"] = [zoning]
    fl.run()
    assert set(zone_of[fl.dataframe[0].value["point_id"]]) == {zoning}


@needs_model
def test_find_land_with_no_match_says_so(fl):
    fl.session_state["fl_classes"] = []
    fl.run()
    assert not fl.exception and not fl.dataframe
    assert any("No listing matches" in m.value for m in fl.markdown)


@needs_model
def test_find_land_opens_a_listing_in_the_valuation_map(fl):
    pid = fl.dataframe[0].value["point_id"].iloc[0]
    fl.session_state["fl_sel"] = pid
    fl.run()
    next(b for b in fl.button if b.label == "Open in valuation map").click().run()
    assert not fl.exception
    assert fl.session_state["vm_sel"]["id"] == pid and fl.metric[0].label == "Estimated TL/m²"


# ----------------------------------------------------------------------------- Price index map
@pytest.fixture
def pi():
    at = AppTest.from_file(APP, default_timeout=90).run()
    return at.switch_page("app_pages/price_index.py").run()


@needs_model
@pytest.mark.skipif(not grid.GRID_FEATURES.exists(), reason="no stored grid yet (run predict_grid.py)")
def test_price_index_is_100_at_the_district_median(pi):
    import joblib
    import numpy as np

    assert not pi.exception
    cells, _ = grid.load_grid()
    pred = grid.predict_cells(joblib.load(valuer.MODEL_PATH), cells)
    _, median = grid.price_index(pred["pred_tl_m2"], pred["extrapolated"])
    assert pi.metric[0].label == "Median TL/m²" and pi.metric[0].value == f"{median:,.0f}"
    assert any("100 = district median" in m.value for m in pi.markdown)
    ranking = pi.dataframe[0].value
    assert list(ranking["index"]) == sorted(ranking["index"], reverse=True) and np.isfinite(ranking["index"]).all()


@needs_model
@pytest.mark.skipif(not grid.GRID_FEATURES.exists(), reason="no stored grid yet (run predict_grid.py)")
def test_price_index_click_mahalle_level_and_zoning(pi):
    pi.session_state["pi_click"] = (36.79, 31.44)  # Manavgat town
    pi.run()
    rows = pi.table[0].value["Value"].to_dict()
    assert not pi.exception and "Index of this square" in rows and "Mahalle" in rows
    before = pi.metric[0].value
    pi.segmented_control(key="pi_level").set_value("Mahalle")
    pi.selectbox(key="pi_zoning").set_value("Residential").run()
    assert not pi.exception and pi.metric[0].value != before  # residential land is valued higher
    assert any(b.label == "Index per mahalle (CSV)" for b in pi.get("download_button"))


# ----------------------------------------------------------------------------- Scenarios
@pytest.fixture
def sc():
    at = AppTest.from_file(APP, default_timeout=90).run()
    return at.switch_page("app_pages/scenarios.py").run()


def _metric(at, label):
    return next(m for m in at.metric if m.label == label)


@needs_model
def test_scenarios_start_with_a_prompt(sc):
    assert not sc.exception and not sc.metric
    assert any("place a parcel" in m.value for m in sc.markdown)


@needs_model
def test_scenario_zoning_change_moves_the_parcel_value(sc):
    sc.session_state["sc_pending"] = ("parcel", 36.78, 31.45)
    sc.run()
    assert not sc.exception
    assert _metric(sc, "Before, TL/m²").value == _metric(sc, "After, TL/m²").value  # nothing changed yet
    current = sc.selectbox(key="sc_zoning").value
    other = next(z for z in sc.selectbox(key="sc_zoning").options if z != current)
    sc.selectbox(key="sc_zoning").set_value(other).run()
    assert not sc.exception and _metric(sc, "Before, TL/m²").value != _metric(sc, "After, TL/m²").value
    assert "Zoning" in sc.table[0].value.index


@needs_model
@pytest.mark.skipif(not grid.GRID_FEATURES.exists(), reason="no stored grid yet (run predict_grid.py)")
def test_scenario_new_park_changes_the_distance_and_the_change_map(sc):
    sc.session_state["sc_pending"] = ("parcel", 36.78, 31.45)
    sc.run()
    sc.session_state["sc_pending"] = ("Park", 36.7801, 31.4501)  # a new park on the parcel
    sc.run()
    assert not sc.exception and len(sc.session_state["sc_features"]) == 1
    changed = sc.table[0].value
    assert "Distance: park" in changed.index and changed.loc["Distance: park", "After"] == "0.01 km"
    assert int(_metric(sc, "Squares changed").value.replace(",", "")) >= 0
    assert any(b.label == "Download scenario (CSV)" for b in sc.get("download_button"))


@needs_model
def test_scenario_road_needs_two_clicks_then_finish(sc):
    sc.segmented_control(key="sc_mode").set_value("Add a feature").run()  # enables the feature list
    sc.selectbox(key="sc_kind").set_value("Main road").run()
    for lat in (36.80, 36.82):
        sc.session_state["sc_pending"] = ("Main road", lat, 31.40)
        sc.run()
    assert len(sc.session_state["sc_draft"]) == 2 and not sc.session_state["sc_features"]
    next(b for b in sc.button if b.label == "Finish road").click().run()
    assert not sc.exception and sc.session_state["sc_features"][0]["kind"] == "Main road"


# ----------------------------------------------------------------------------- Data & model
UPLOAD_CSV = (b"latitude,longitude,price_tl,area_m2,zoning,listing_date\n"
              b"36.79,31.44,3000000,1000,Tarla,2026-12-01\n"
              b"36.80,31.46,9000000,600,Konut,02.12.2026\n"
              b"3.67,31.4,1,1,Tarla,2026-12-01\n")


@pytest.fixture
def dm():
    at = AppTest.from_file(APP, default_timeout=240).run()
    return at.switch_page("app_pages/data_model.py").run()


@needs_model
def test_data_model_upload_shows_row_errors(dm):
    assert not dm.exception
    assert not _button(dm, "Back to version 1").value and _button(dm, "Back to version 1").disabled
    dm.session_state["dm_upload_listings"] = ("new.csv", UPLOAD_CSV)
    dm.run()
    assert not dm.exception
    metrics = {m.label: m.value for m in dm.metric}
    assert metrics["Rows read"] == "3" and metrics["Accepted"] == "2" and metrics["Left out (errors)"] == "1"


@needs_model
@pytest.mark.skipif(not grid.GRID_FEATURES.exists(), reason="no stored grid yet (run predict_grid.py)")
def test_data_model_retrain_compares_and_goes_back_to_v1(dm):
    from valuation import upload

    dm.session_state["dm_upload_listings"] = ("new.csv", UPLOAD_CSV)
    dm.session_state["dm_upload_features"] = ("f.geojson", upload.features_template_geojson())
    dm.run()
    dm.segmented_control(key="dm_section").set_value("Retrain and compare").run()
    dm.button(key="dm_retrain").click().run()
    assert not dm.exception
    metrics = {m.label: m.value for m in dm.metric}
    assert metrics["Active version"] == "v2" and metrics["Training listings"] == "294"
    assert "Cells that changed" in metrics
    for view in ["Price index", "Change"]:
        dm.segmented_control(key="dm_view").set_value(view).run()
        assert not dm.exception
    dm.switch_page("app_pages/valuation_map.py").run()  # every page now uses version 2
    assert not dm.exception
    dm.switch_page("app_pages/data_model.py").run()
    dm.button(key="dm_back").click().run()
    assert {m.label: m.value for m in dm.metric}["Active version"] == "v1"


@needs_model
def test_data_model_downloads_are_public_columns_only(dm):
    dm.segmented_control(key="dm_section").set_value("Download").run()
    assert not dm.exception
    labels = [b.label for b in dm.get("download_button")]
    assert "Value grid (GeoTIFF, 5 bands)" in labels and "Model card (JSON)" in labels
    text = _text(dm)
    assert "Public columns only" in text


# ----------------------------------------------------------------------------- compare models, help, model menu
needs_alternatives = pytest.mark.skipif(
    not (valuer.MODEL_PATH.parent / "alternatives" / "index.json").exists(),
    reason="no saved alternative models (run scripts/train_alternatives.py)")


@pytest.fixture
def cm():
    at = AppTest.from_file(APP, default_timeout=180).run()
    return at.switch_page("app_pages/compare_models.py").run()


@needs_model
@needs_alternatives
def test_compare_models_every_section_runs(cm):
    for section in ["Scoreboard", "One place, every model", "One feature at a time", "On the listings"]:
        cm.segmented_control(key="cm_section").set_value(section).run()
        assert not cm.exception, section
    cm.segmented_control(key="cm_section").set_value("One place, every model").run()
    cm.segmented_control(key="cm_place_kind").set_value("A village or mahalle").run()
    assert not cm.exception


@needs_model
@needs_alternatives
def test_compare_models_live_test_logs_a_run(cm):
    cm.segmented_control(key="cm_section").set_value("Test it yourself").run()
    cm.selectbox(key="cm_test_model").set_value("Decision tree").run()
    next(b for b in cm.get("form_submit_button") if b.label == "Run the test").click().run()
    assert not cm.exception
    runs = cm.session_state["cm_runs"]
    assert len(runs) == 1 and runs[0]["Model"] == "Decision tree" and -1 < runs[0]["R²"] < 1


@needs_model
@needs_alternatives
def test_model_menu_switches_the_whole_app(at):
    at.selectbox(key="model_choice").set_value("Random Forest").run()
    at.session_state["vm_pending"] = {"kind": "location", "id": None, "lat": 36.78, "lon": 31.45}
    at.run()
    assert not at.exception and "Model: Random Forest" in _text(at)
    at.switch_page("app_pages/find_land.py").run()
    assert not at.exception and "Model: Random Forest" in _text(at)


@needs_model
def test_help_page_sections_run(at):
    at.switch_page("app_pages/help.py").run()
    for section in ["Tutorial", "How a value is made", "The models and the test", "What drives the price", "Limits",
                    "Glossary"]:
        at.segmented_control(key="help_section").set_value(section).run()
        assert not at.exception, section


# ----------------------------------------------------------------------------- testing page
@TEAM_ONLY
def test_test_sheet_round_trips_results_and_keeps_its_rows():
    import importlib.util

    spec = importlib.util.spec_from_file_location("testing_page", Path(APP).parent / "app_pages" / "testing.py")
    text = (Path(APP).parent.parent / "docs" / "test_notes_benicha.md").read_text(encoding="utf-8")
    src = spec.loader.get_source("testing_page")
    ns = {}
    exec(compile(src.split("# ----------------------------------------------------------------------------- state")[0],
                 "testing.py", "exec"), ns)  # the pure helpers only, not the page
    header, rows, other = ns["parse_sheet"](text)
    assert len(rows) >= 20 and all(r["test"] for r in rows)
    results = {r["id"]: ("Not tested", "") for r in rows}
    results[rows[0]["id"]] = ("OK", "")
    results[rows[1]["id"]] = ("Problem", "map | froze")
    out = ns["render_sheet"](header, rows, results, "line one", "Last saved: now")
    header2, rows2, other2 = ns["parse_sheet"](out)
    assert [r["test"] for r in rows2] == [r["test"] for r in rows] and other2 == "line one"
    assert ns["state_of"](rows2[0]["result"]) == ("OK", "")
    assert ns["state_of"](rows2[1]["result"]) == ("Problem", "map / froze")
    assert ns["render_sheet"](header2, rows2, results, "line one", "Last saved: now").count("Last saved") == 1
    assert ns["private_bits"]("listing 1234567890") and ns["private_bits"]("see https://x.y")
    assert not ns["private_bits"]("a field in Sorgun, 957 m2, P0001")


@needs_model
@TEAM_ONLY
def test_testing_page_saves_results_but_not_private_notes(tmp_path, monkeypatch, team_copy):
    sheet = tmp_path / "notes.md"
    sheet.write_text((Path(APP).parent.parent / "docs" / "test_notes_benicha.md").read_text(encoding="utf-8"),
                     encoding="utf-8")
    monkeypatch.setenv("CME434_TEST_SHEET", str(sheet))  # never the real sheet
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.switch_page("app_pages/testing.py").run()
    assert not at.exception
    rid = next(iter(at.session_state["tst_results"]))
    at.segmented_control(key=f"tst_state_{rid}").set_value("OK").run()
    assert not at.exception and "Last saved:" in sheet.read_text(encoding="utf-8")
    assert "| OK |" in sheet.read_text(encoding="utf-8")
    at.text_input(key=f"tst_note_{rid}").input("ad 1234567890 froze").run()
    assert any("Not saved" in e.value for e in at.error)
    assert "1234567890" not in sheet.read_text(encoding="utf-8")
    at.segmented_control(key="tst_section").set_value("Setup check").run()
    assert not at.exception and any(m.label == "Tested" for m in at.metric)
