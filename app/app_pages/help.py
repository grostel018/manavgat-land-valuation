"""Help: a tutorial for every page, and the main ideas of the report (docs/GUIDE.pdf) for readers new to GIS and
machine learning: how a value is made, the models and how they are tested, what drives the price, limits, glossary.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import shared
from valuation.explain import FEATURES, GLOSSARY, NAMES, SCORES

FIG = shared.ROOT / "docs" / "guide" / "figures"
GUIDE_PDF = shared.ROOT / "docs" / "GUIDE.pdf"
ANALYSIS = shared.ROOT / "data" / "processed" / "guide_analysis.json"
SECTIONS = ["Tutorial", "How a value is made", "The models and the test", "What drives the price", "Limits",
            "Glossary"]


def figure(name: str, caption: str, width: str | int = "stretch") -> None:
    """A report figure (PNG) or scheme (SVG) with its caption; skipped quietly if the file is missing."""
    path = FIG / name
    if not path.exists():
        return
    image = path.read_text(encoding="utf-8") if path.suffix == ".svg" else str(path)
    st.image(image, width=width, alt=caption)
    st.caption(caption)


@st.cache_data(show_spinner=False)
def analysis() -> dict:
    return json.loads(ANALYSIS.read_text(encoding="utf-8")) if ANALYSIS.exists() else {}


with st.container(border=True):
    head, action = st.columns([5, 1.3], vertical_alignment="center")
    with head:
        st.subheader("Help and tutorial", anchor=False)
        st.caption("How to use each page, and the ideas behind the values, explained without assuming any knowledge "
                   "of GIS or machine learning. The full report with every figure and formula is the PDF.")
    with action:
        if GUIDE_PDF.exists():
            st.download_button("Full report (PDF)", GUIDE_PDF.read_bytes(), "Manavgat_land_value_guide.pdf",
                               mime="application/pdf", icon=":material/picture_as_pdf:", width="stretch",
                               on_click="ignore")
section = st.segmented_control("Section", SECTIONS, default=SECTIONS[0], key="help_section", required=True,
                               label_visibility="collapsed")

# ----------------------------------------------------------------------------- tutorial
if section == "Tutorial":
    st.markdown("**What the app does.** It estimates a fair asking price per m² for any point of Manavgat district, "
                "says whether an ad is cheap or expensive compared with similar land, shows what drives the value, "
                "and shows how the value could change if the surroundings changed. It learned from 300 land ads "
                "collected by hand between 29 November and 7 December 2026.")
    steps = [
        ("app_pages/valuation_map.py", "Valuation map", ":material/map:", "Value any place or check an ad", [
            "**Click anywhere** on the map inside the district (or pick a listing in the box above the map).",
            "The right panel shows the **estimated price per m²**, the value of the whole parcel, and a **likely "
            "range**: in 8 of 10 test cases the real asking price fell inside it.",
            "Under **Parcel details**, change the area, zoning, building rights or title deed, then press **Update "
            "estimate**. **Reset** brings back the original details.",
            "Type an **asking price** to see whether it is below, within or above the estimate (±15 % by "
            "default; the slider changes it).",
            "Lower down: how the price per m² changes with plot size here, the 5 nearest listings, and every "
            "measurement the model used for this place.",
            "Left panel: the **layers**. *Estimated value map* colours the whole district (grey = the model "
            "would be guessing there). The listing dots can be coloured by price, zoning, or cheap / expensive."]),
        ("app_pages/find_land.py", "Find land", ":material/search:", "Search the listings for a good deal", [
            "Set a **budget**, an **area** range and the **zonings** you want on the left.",
            "Listings are ranked **best value first**: the most below the model's estimate. The 10 best are "
            "numbered on the map.",
            "Click a row or a dot to see its details, then **Open in valuation map** to look at it closely.",
            "A **check** mark means the gap is larger than the model's usual error: the model may simply be "
            "wrong there (for example in remote villages)."]),
        ("app_pages/scenarios.py", "Scenarios", ":material/science:", "Ask \"what if?\"", [
            "**1.** Pick a listing or click the map to place a parcel.",
            "**2.** Change its zoning, emsal, gabari or title deed: the right panel shows the value before and "
            "after.",
            "**3.** Choose *Add a feature*, pick a park, bus stop, school, hospital, hotel or main road, and click "
            "the map to place it (a road needs two or more clicks, then *Finish road*).",
            "The map colours every 100 m square by how much its value changed. This shows how the model links "
            "prices to being near such things today; it is not a proof that building one would raise prices.",
            "Emsal and gabari move the value very little: most ads did not state them, so the model could not "
            "learn their effect."]),
        ("app_pages/price_index.py", "Price index map", ":material/grid_on:", "Compare areas", [
            "Every 100 m square, or every mahalle, gets an **index**: 100 is the district middle (median), 150 "
            "is 50 % dearer, 50 is half the price.",
            "Click the map for one square and its mahalle; the right panel ranks the mahalles and has downloads "
            "(GeoTIFF for GIS software, CSV for spreadsheets)."]),
        ("app_pages/compare_models.py", "Compare models", ":material/compare:", "See how the models behave", [
            "**Scoreboard**: the accuracy of all nine models on areas they had not seen, and why LightGBM is the "
            "default (and how small its lead is).",
            "**One place, every model** and **One feature at a time**: the models side by side on a place you "
            "choose, and how each reacts when you change one thing.",
            "**Test it yourself**: pick a model and its settings, press *Run the test*, and compare your runs.",
            "The menu **Model used for the estimates** at the top right of every page switches the whole app to "
            "another model."]),
        ("app_pages/data_model.py", "Data & model", ":material/database:", "Add data and retrain", [
            "Download a **template**, fill in new listings (or new parks, stations, roads), and upload it. Each "
            "row is checked, with a reason for every row left out.",
            "**Retrain and compare** refits the chosen model with your data and shows the accuracy and the maps "
            "before and after. Your version stays in your own browser session.",
            "**Download** the valued listings, the value grid and a model card."]),
    ]
    for i in range(0, len(steps), 2):
        cols = st.columns(2, gap="medium")
        for col, (page, title, icon, goal, items) in zip(cols, steps[i:i + 2]):
            with col, st.container(border=True, height="stretch"):
                st.page_link(page, label=f"{title}: {goal}", icon=icon)
                st.markdown("\n".join(f"- {t}" for t in items))
    with st.container(border=True):
        shared.panel_title("Reading the colours")
        st.markdown("- **Value maps**: pale yellow = cheap, through orange, to dark red = dear. **Grey squares**: outside the range of the "
                    "training data, so no reliable value.\n"
                    "- **Cheap or expensive**: green = asking price more than 15 % below the estimate "
                    "(*underpriced*), blue = within ±15 % (*fair*), red = more than 15 % above (*overpriced*). "
                    "The model's typical error is about 35 %, so treat the label as a prompt to look closer, not "
                    "a verdict.\n"
                    "- **Price index**: blue below the district median, red above.")

# ----------------------------------------------------------------------------- how a value is made
elif section == "How a value is made":
    _, mid, _ = st.columns([1, 3, 1])
    with mid:
        figure("scheme_pipeline.svg", "From ads to a value map. Orange: what we collected ourselves. Green: public "
                                      "geographic data. Blue: the modelling steps. Grey: what a user gets.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        shared.panel_title("1. The price we estimate")
        st.markdown("The **unit price** is the asking price divided by the area. Prices are very uneven (84 to "
                    "68,756 TL/m²), so the models learn its **natural logarithm**: on that scale going from 1,000 "
                    "to 2,000 TL/m² is the same step as from 10,000 to 20,000, and an error of the same factor "
                    "counts the same for cheap and dear land.")
        st.latex(r"\text{unit price} = \frac{\text{asking price (TL)}}{\text{area (m}^2\text{)}} \qquad "
                 r"y = \ln(\text{unit price}) \qquad \text{unit price} = e^{\hat y}")
        shared.panel_title("2. Measuring a place with GIS")
        st.markdown("Map data come in two kinds. **Vector** data are shapes: points (a bus stop), lines (a road, "
                    "the coast), polygons (the district). **Raster** data are grids of square cells, each holding "
                    "a number (height, brightness, greenness); the cell size is the *resolution*.")
        st.markdown("Positions are stored as latitude and longitude (WGS 84, EPSG:4326), which are angles. To "
                    "measure in metres they are projected to **UTM zone 36N (EPSG:32636)**, a flat grid where one "
                    "unit is one metre. The straight-line distance between two points is then:")
        st.latex(r"d = \sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2}")
    with c2:
        figure("scheme_buffer.svg", "How a place becomes numbers. Left: the raster cells within 250 m (a buffer) "
                                    "are averaged, a zonal statistic. Right: the distance to the nearest feature of "
                                    "each kind is measured in a straight line.")
        st.markdown("Satellites measure the light reflected in several colours (bands). An **index** combines "
                    "bands so that one surface stands out, for example greenness:")
        st.latex(r"\mathrm{NDVI} = \frac{\mathrm{NIR} - \mathrm{Red}}{\mathrm{NIR} + \mathrm{Red}} "
                 r"\quad\text{(from } -1 \text{ to } 1\text{; plants are high)}")
    shared.panel_title("3. The 40 features the models see")
    st.caption("A feature is one measured fact about a parcel. The models never see the neighbourhood name or the "
               "coordinates, only what a place is like, so they can value places where nothing is for sale. "
               "ρ: rank correlation with the price per m² (+1 = always rises together, −1 = always opposite). "
               "Weight: how much LightGBM uses the feature (mean |SHAP|, log scale).")
    res = analysis()
    rows = [{"Family": fam, "Feature": NAMES[col], "What it measures": what, "Why it could matter": why,
             "ρ with price": res.get("spearman_price", {}).get(col), "Weight in LightGBM": res.get("shap", {}).get(col)}
            for fam, items in FEATURES.items() for col, what, why in items]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=420,
                 alt="The 40 features with their meaning, correlation with price and weight",
                 column_config={"ρ with price": st.column_config.NumberColumn(format="%+.2f"),
                                "Weight in LightGBM": st.column_config.ProgressColumn(
                                    format="%.3f", min_value=0.0, max_value=0.32)})
    st.info("Sellers rarely state **emsal** (255 of 292 training ads left it empty) and **gabari** (269 of 292). "
            "Missing values are filled with the typical value, so the model learned almost nothing from them: "
            "changing emsal from 0.4 to 2.0 moves an estimate by about 1 %. That is a gap in the data, not proof "
            "that building rights do not matter.", icon=":material/info:", title="Two features are mostly empty")

# ----------------------------------------------------------------------------- models and the test
elif section == "The models and the test":
    c1, c2 = st.columns(2, gap="large")
    with c1:
        shared.panel_title("Machine learning in one picture")
        figure("scheme_supervised.svg", "Training and prediction. The model sees prices only while training; "
                                        "then it estimates places with no price.")
        st.markdown("This is **supervised regression**: every example comes with the right answer (the price), "
                    "and the answer is a number. The building block of the best models is the **decision tree**, "
                    "a chain of yes/no questions. At each step the computer keeps the question that makes the two "
                    "resulting groups most alike inside:")
        st.latex(r"\min \sum_{i \in \text{left}} (y_i - \bar y_{\text{left}})^2 + "
                 r"\sum_{i \in \text{right}} (y_i - \bar y_{\text{right}})^2")
        figure("scheme_tree.svg", "A real, deliberately tiny tree grown on our listings (illustration only). Its "
                                  "first question is about night lights.")
    with c2:
        shared.panel_title("Many trees are better than one")
        st.markdown("One deep tree memorises the examples (**overfitting**); a shallow one is too crude. "
                    "**Ensembles** combine many trees:")
        figure("scheme_bagging_boosting.svg", "Bagging averages many independent trees (Random Forest). Boosting "
                                              "adds small trees one by one, each fixing the remaining error "
                                              "(XGBoost, LightGBM).")
        st.latex(r"\text{Random Forest: } \hat y = \frac{1}{B}\sum_{b=1}^{B} T_b(x) \qquad "
                 r"\text{Boosting: } F_m(x) = F_{m-1}(x) + \eta\, h_m(x)")
        st.caption("T_b = tree number b; h_m = the tree fitted to what is still wrong; η = the learning rate, a "
                   "small number so no single tree dominates.")
        st.markdown("**Ridge regression**, the linear model, adds one weight per feature and keeps the weights "
                    "small:")
        st.latex(r"\hat y = \beta_0 + \sum_j \beta_j x_j, \quad \min \sum_i (y_i - \hat y_i)^2 + "
                 r"\alpha \sum_j \beta_j^2")
    st.divider()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        shared.panel_title("Testing honestly")
        st.markdown("A model can repeat prices it has seen; the question is how well it does on **new places**. "
                    "The district is cut into **2 km squares**; in 5 rounds, one fifth of the squares is hidden, "
                    "the model learns from the rest and estimates the hidden listings. Hiding whole squares "
                    "matters: with a random split a test listing often has its next-door neighbour in training, "
                    "and the model looks better than it is. Settings are chosen inside the training part only "
                    "(**nested** cross-validation), so the test part never influences them.")
        figure("scheme_nested_cv.svg", "Nested spatial cross-validation. The orange test part is never used to "
                                       "choose a setting.")
    with c2:
        shared.panel_title("The scores")
        st.latex(r"R^2 = 1 - \frac{\sum (p_i - \hat p_i)^2}{\sum (p_i - \bar p)^2} \qquad "
                 r"\mathrm{RMSE} = \sqrt{\tfrac{1}{n}\sum (p_i - \hat p_i)^2}")
        st.latex(r"\mathrm{MAE} = \tfrac{1}{n}\sum |p_i - \hat p_i| \qquad "
                 r"\mathrm{MAPE} = \tfrac{100}{n}\sum \frac{|p_i - \hat p_i|}{p_i}")
        st.caption("p = asking price per m², p̂ = the estimate, p̄ = the average.")
        st.table(pd.DataFrame([{"Score": label, "Meaning": text} for label, text in SCORES.values()])
                 .set_index("Score"), border="horizontal", alt="What each accuracy score means")
        figure("compare.png", "The five tuned models: LightGBM explains about two thirds of the price differences "
                              "on unseen areas. The page Compare models has all nine and lets you test them.")
        st.page_link("app_pages/compare_models.py", label="Open Compare models", icon=":material/compare:")

# ----------------------------------------------------------------------------- what drives the price
elif section == "What drives the price":
    st.markdown("**SHAP values** split each estimate into the push of every feature, based on a fair-sharing rule "
                "from game theory (Shapley values). Because the model works on the logarithm, a push φ multiplies "
                "the price by e^φ.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        figure("shap_top.png", "The 15 features the model leans on most. Night lights (orange) is the largest "
                               "single one.")
        figure("night_price.png", "Light against price. The median asking price of the four quarters of "
                                  "listings, from darkest to brightest, is 919, 1,900, 3,300 and 15,625 TL/m².")
    with c2:
        shared.panel_title("Is it just night lights?")
        st.markdown("**No.** Night lights carry about **17 %** of the model's total weight. Whole families of "
                    "features weigh more: the nine **distances together** (0.390) and the **ad's own details** "
                    "(0.365) both outweigh night lights (0.315).")
        figure("shap_groups.png", "Weight of each family of features (contributions summed within a family).")
        st.markdown("Removing one family at a time and retraining tells the same story: without night lights the "
                    "score in TL/m² drops from 0.66 to 0.61, but on the log scale it stays at 0.79, because "
                    "distances to parks and bus stops and the built-up share carry the same information for most "
                    "parcels. Night lights **alone** reach 0.64 in TL/m² but only 0.52 on the log scale: they are "
                    "very good at spotting the very expensive built-up land and much weaker at ordering ordinary "
                    "land.")
        figure("ablation.png", "Ablation study: top, what is lost without a family; bottom, what a family "
                               "achieves alone. Orange line: all 40 features.")
    st.warning("Light at night is produced by homes, shops, hotels and street lamps, so it sums up how developed a "
               "place already is. It is a **sign** of development, not its cause: a street lamp on a field will not "
               "raise its price. The same holds for parks and bus stops in the Scenarios page.",
               title="Correlation is not cause", icon=":material/warning:")

# ----------------------------------------------------------------------------- limits
elif section == "Limits":
    limits = [
        ("Asking prices, not sale prices", "estimates are what sellers ask, probably above what is paid"),
        ("300 listings over nine days", "accuracy is still limited by data; no price trend over time"),
        ("134 positions are the ad's approximate pin", "distances for those may be off"),
        ("Emsal and gabari mostly missing", "building rights barely change an estimate"),
        ("Rare zonings (tourism, special use)", "weak estimates for them"),
        ("Few listings in the northern mountains", "13 % of the district is outside the training range (grey)"),
        ("Pull towards the middle", "cheap land is over-estimated, dear land under-estimated"),
        ("Straight-line distances", "a river or ridge in between is ignored"),
        ("Layers from different years (2000 to 2026)", "they do not describe one single moment"),
        ("No sea view, beach access or hazard zones", "real price factors are absent"),
        ("Typical error about 35 %", "the fair / overpriced label is a prompt to look closer, not a verdict"),
    ]
    st.table(pd.DataFrame(limits, columns=["Limit", "What it means for the values"]).set_index("Limit"),
             border="horizontal", alt="Limits of the data and the model")
    st.caption("The values are guidance only, not an official appraisal by a licensed valuation expert.")

# ----------------------------------------------------------------------------- glossary
else:
    st.table(pd.DataFrame({"Meaning": GLOSSARY}).rename_axis("Term"), border="horizontal",
             alt="Glossary of the terms used in the app")
