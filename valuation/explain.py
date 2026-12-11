"""Plain-language names and explanations shared by the app's help pages and the report (docs/GUIDE.pdf).

No Streamlit here: the report scripts (scripts/build_guide.py, guide_figures.py) and the app read the same words.
"""

from __future__ import annotations

# Short display name of every model feature (column name -> label)
NAMES = {
    "area_m2": "Parcel area", "log_area_m2": "Parcel area (log)", "far": "Emsal (floor area ratio)",
    "max_height_m": "Gabari (height limit)", "listing_age_days": "Age of the ad", "zoning": "Zoning",
    "title_deed": "Title deed type", "listed_by": "Who listed it", "dist_city_centre_m": "Distance to Manavgat town",
    "dist_main_road_m": "Distance to a main road", "dist_public_transport_m": "Distance to a bus stop",
    "dist_school_m": "Distance to a school", "dist_hospital_m": "Distance to a hospital or clinic",
    "dist_park_m": "Distance to a park", "dist_coast_m": "Distance to the sea", "dist_river_m": "Distance to a river",
    "dist_hotel_m": "Distance to a hotel", "ndvi": "NDVI (green vegetation)", "ndbi": "NDBI (built surfaces)",
    "mndwi": "MNDWI (open water)", "ndmi": "NDMI (moisture)", "savi": "SAVI (vegetation, soil corrected)",
    "evi": "EVI (dense vegetation)", "bsi": "BSI (bare soil)", "s1_vv_db": "Radar VV", "s1_vh_db": "Radar VH",
    "s1_vv_vh_ratio_db": "Radar VV/VH ratio", "night_lights": "Night lights", "elevation_m": "Elevation",
    "slope_deg": "Slope", "northness": "Faces north or south", "eastness": "Faces east or west",
    "tpi_m": "Ridge or valley (TPI)", "roughness_m": "Terrain roughness", "built_share": "Built-up share (GHSL)",
    "built_change": "Growth of built-up 2000-2020", "land_cover": "Land cover class",
    "lc_built_share": "Built-up share (WorldCover)", "lc_vegetation_share": "Vegetation share",
    "lc_cropland_share": "Cropland share",
}

# The 40 features in three families: (column, what it measures, why a buyer could care)
FEATURES = {
    "Parcel details, typed from the ad": [
        ("area_m2", "size of the plot in m²", "buyers pay less per m² for a big plot"),
        ("log_area_m2", "natural logarithm of the area", "the same fact on a stretched scale"),
        ("far", "floor area allowed ÷ plot area", "more floor area, more to sell later"),
        ("max_height_m", "tallest building allowed, m", "same reason"),
        ("listing_age_days", "days since the ad was posted", "asking prices drift over time"),
        ("zoning", "legal use: field, housing, tourism …", "decides what may be built"),
        ("title_deed", "separate, shared (hisseli) …", "a shared deed is harder to use"),
        ("listed_by", "agency, owner, builder, bank", "sellers price differently"),
    ],
    "Distances, from OpenStreetMap": [
        ("dist_city_centre_m", "to Manavgat town centre", "jobs, shops, offices"),
        ("dist_main_road_m", "to a main road", "access"),
        ("dist_public_transport_m", "to a bus stop", "access; stops follow settlements"),
        ("dist_school_m", "to a school", "daily life"),
        ("dist_hospital_m", "to a hospital or clinic", "daily life"),
        ("dist_park_m", "to a park or playground", "parks mark built-up quarters"),
        ("dist_coast_m", "to the sea", "tourism and view"),
        ("dist_river_m", "to a river", "water, view, flood risk"),
        ("dist_hotel_m", "to a hotel or resort", "marks the tourism zone"),
    ],
    "Surroundings seen from space (mean within 250 m)": [
        ("night_lights", "light given off at night", "how developed and busy the area is"),
        ("elevation_m", "height above sea level", "coastal plain against mountains"),
        ("slope_deg", "steepness in degrees", "steep ground is costly to build on"),
        ("northness", "1 faces north, −1 south", "sun exposure"),
        ("eastness", "1 faces east, −1 west", "sun exposure"),
        ("tpi_m", "above (+) or below (−) the land around", "ridge top or valley floor"),
        ("roughness_m", "how uneven the ground is", "cost of preparing the plot"),
        ("built_share", "share covered by buildings, 2020", "urban or rural"),
        ("built_change", "growth of that share, 2000–2020", "where the town is expanding"),
        ("land_cover", "class under the point (10 m)", "what is there now"),
        ("lc_built_share", "share classed built-up", "urban or rural"),
        ("lc_vegetation_share", "share of trees, shrubs, grass", "undeveloped land"),
        ("lc_cropland_share", "share classed cropland", "farming area"),
        ("ndvi", "greenness index", "vegetation"),
        ("ndbi", "built-surface index", "buildings and bare ground"),
        ("mndwi", "open-water index", "sea, river, lake nearby"),
        ("ndmi", "moisture index", "irrigated or dry"),
        ("savi", "greenness corrected for soil", "thin vegetation"),
        ("evi", "greenness for dense vegetation", "forest and orchards"),
        ("bsi", "bare-soil index", "empty or ploughed land"),
        ("s1_vv_db", "radar echo, same polarisation (dB)", "rough surfaces and walls"),
        ("s1_vh_db", "radar echo, crossed polarisation (dB)", "plant volume"),
        ("s1_vv_vh_ratio_db", "difference of the two echoes (dB)", "surface type"),
    ],
}

# Every model the app can use: (family, how it works in one or two sentences, how it behaved on our data)
MODEL_NOTES = {
    "LightGBM": ("Boosting (trees added one by one)",
                 "Starts from the average price and adds 750 small decision trees, each one fixing part of the error "
                 "the trees before it still make. Trees grow leaf by leaf, where the error drops most.",
                 "Best score of the tuned models, ahead in 4 of 5 test areas. Its lead over Random Forest is small "
                 "and not statistically certain."),
    "Random Forest": ("Bagging (independent trees averaged)",
                      "Grows 500 deep trees, each on a random re-sample of the listings and a random part of the "
                      "features, and averages their answers.",
                      "Close second. Steady from one test area to the next; a little smoother than LightGBM."),
    "XGBoost": ("Boosting (trees added one by one)",
                "The same idea as LightGBM, but trees grow level by level (balanced) instead of leaf by leaf.",
                "Third. Behind LightGBM in money terms, almost equal on the log scale."),
    "Ridge regression": ("Linear (one weighted sum)",
                         "Gives every feature one weight and adds them up; a penalty keeps the weights small. "
                         "It works on the logarithm of the price, so adding becomes multiplying the money.",
                         "Reasonable on the log scale but the worst in TL/m²: with no ceiling, it invents very high "
                         "prices for a few unusual places (worst miss 165,353 TL/m²)."),
    "Baseline (mean)": ("Reference (no learning)",
                        "Always answers the average (of the log price), about 2,900 TL/m², whatever the place.",
                        "Scores below zero. Any model worth using must beat it clearly."),
    "Gradient Boosting": ("Boosting, scikit-learn, default settings",
                          "The classic boosting algorithm: 100 trees of depth 3, each fitted to the remaining error.",
                          "Untuned, it scored the highest of all in the first screening (R² 0.69). It was not tuned "
                          "or tested with nested cross-validation, so it is not a fair match for the tuned models."),
    "Extra Trees": ("Bagging, default settings",
                    "Like Random Forest, but each split threshold is chosen at random, which makes the trees even "
                    "more different from each other.",
                    "About as good as Random Forest in the screening."),
    "K-nearest neighbours": ("Similarity (no trees)",
                             "Finds the 5 listings whose features are most alike (after scaling) and averages their "
                             "prices.",
                             "Clearly weaker: with 40 features, 'alike' is hard to measure, and every feature counts "
                             "the same."),
    "Decision tree": ("One single tree",
                      "One tree of yes/no questions grown until the leaves are pure.",
                      "Shows why ensembles exist: alone, a deep tree memorises the listings and does poorly on new "
                      "places (R² about 0.40)."),
}

# What each accuracy score means, for tooltips and tables
SCORES = {
    "r2": ("R²", "Share of the price differences the model explains, on listings in areas it did not see. 1 is "
                 "perfect, 0 is no better than always answering the average, below 0 is worse than that."),
    "rmse_tl_m2": ("RMSE, TL/m²", "Typical size of an error in TL per m². Big misses count much more, because "
                                  "errors are squared before averaging."),
    "mae_tl_m2": ("MAE, TL/m²", "Average size of an error in TL per m²."),
    "mape_pct": ("MAPE, %", "Average error as a percentage of the true asking price."),
    "r2_log": ("R², log scale", "R² on the logarithm of the price, so cheap and dear land weigh the same."),
}

GLOSSARY = {
    "Asking price": "the price the seller asks in the ad. Sale prices are not public in Türkiye, so the model "
                    "learns asking prices.",
    "TL/m²": "price per square metre: asking price divided by the parcel area.",
    "Typical parcel": "1,095 m², agricultural field, separate title deed, listed by an agency: the median or most "
                      "common values of the listings. Maps value this same parcel everywhere, so differences come "
                      "from location only.",
    "Emsal": "floor area ratio (KAKS): total floor area allowed divided by the plot area. 0.4 on 1,000 m² allows "
             "400 m² of floors.",
    "Gabari": "the tallest building allowed, in metres.",
    "Hisseli tapu (shared title)": "the buyer owns a share of a bigger parcel, not a separate plot.",
    "Out-of-fold estimate": "the model's estimate for a listing made while that listing's whole area was hidden "
                            "from training: an honest test, used for the fair-price check of listings.",
    "Spatial cross-validation": "the test method: the district is cut into 2 km squares, and whole squares are "
                                "hidden from training in turn, so the model is always tested on areas it has not "
                                "seen.",
    "80 % range": "in 8 of 10 test cases the asking price fell inside this range around the estimate. It runs from "
                  "about 0.47 × to 1.93 × the estimate.",
    "Outside the training range": "the place is farther from some mapped feature (sea, town, road …) than any "
                                  "listing the model learned from, plus 10 %. The model would be guessing.",
    "Price index": "the estimate divided by the district median, × 100. 150 means 50 % dearer than the middle of "
                   "the district.",
    "Feature": "one measured fact about a place, e.g. the distance to the nearest bus stop.",
    "SHAP value": "how much one feature pushed one estimate up or down.",
    "Raster / vector": "map data as a grid of cells (satellite layers) / as points, lines and shapes (roads, stops).",
    "UTM 36N (EPSG:32636)": "the flat map grid in metres used to measure distances; the map shows WGS 84 "
                            "latitude and longitude.",
    "Buffer": "the circle of 250 m around a point in which satellite cells are averaged.",
    "Night lights": "light leaving the ground at night (VIIRS satellite): a sign of homes, shops and hotels.",
}
