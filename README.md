# A GIS and ML-Based Land Parcel Valuation System for Decision Support: Manavgat, Antalya

**Course:** CME434 Geographic Information Systems, Karabük University\
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab\
**Group members:** Rostel Ebele GENI NDOUDI (2210213601, @grostel018), Benicha Divine MANTSANGA MOUNTSO (2210213528, @Beni242)\
**Hosted system:** <https://manavgat-land-value-estimation.streamlit.app/> (Streamlit Community Cloud) · 

**DOI on zenodo: https://zenodo.org/records/25416508?token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6IjU4ZDkzZDMzLTU2NWQtNDgzYS1hNWU1LTA0MThmNDk3MjU0MSIsImRhdGEiOnt9LCJyYW5kb20iOiIwMWE4OWFiMGIwOTg4NDIwMTRjZWY5YjdmNzYzNmQ1MiJ9.23ZGE-hmLUzIovx5DtddbX023j-KwnojI1GulXDVyipBDGBhtEZszitxdix5F9wBVLifQL_zdSRH6174UqgoMg** 

> The results are guidance only. They are not an official appraisal by a licensed valuation expert.

## Status

Data frozen 8 Dec 2026 (300 listings). Final model: LightGBM, spatial-CV R² 0.671, RMSE 6,266 TL/m² ([docs/model_results.md](docs/model_results.md)). Plain-language report with every figure: [docs/GUIDE.pdf](docs/GUIDE.pdf). The written project report is handed in separately. Team working notes (plan, status, team guide, collector guide, test notes, report draft) stay in the team's private repository and are not part of this public copy.

**Complete manual (every command, publishing on GitHub, hosting, the Zenodo DOI, troubleshooting): [docs/REPO_GUIDE.md](docs/REPO_GUIDE.md).**

## Setup

```powershell
git clone <this repository's URL> CME434-GIS
cd CME434-GIS
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app/app.py
```

The public repository includes the data files the app needs (`data/processed/`, `models/`, `data/raw/gee/`), so the
app runs right after cloning. In the team's private repository they come as a private zip. A local `settings.toml` (`copy settings.example.toml settings.toml`) is only needed for the collection
form and the Earth Engine script. Everything else, step by step: [docs/REPO_GUIDE.md](docs/REPO_GUIDE.md).

## How the listings were collected

Every listing was entered **by hand**: we read the ad in a browser and typed it into a local entry form. The form never contacted any listing website and did not record seller names or phone numbers. It is a team tool and stays in the team's private repository; it is not part of this public copy.

Listings were saved to `data/listings/listings_<collector>.csv`. During collection they were shared through the team's **private** repository (`git pull` before collecting, `git push` after). The public repository keeps every version of these files with only the public columns (location, price, area, zoning, dates); the listing numbers, URLs, block / parcel numbers and notes are only in the report's private appendix.

## Notebook: the results, and how to check them yourself

[`notebooks/01_pipeline_overview.ipynb`](notebooks/01_pipeline_overview.ipynb) walks through the results step by step (study area, listings, features, Moran's I and LISA, models and SHAP, value map, findings). It is saved with its outputs, so GitHub shows it without running anything.

Its section 6, **Check the model comparison yourself**, lets a reader verify the model table without trusting it:
it recomputes every score from the saved out-of-fold predictions (`data/processed/cv_predictions.csv`), shows
the scores fold by fold and by price level, tests how sure the ranking is with a block bootstrap, puts all nine
saved models on the same two places, and with `RERUN = True` retrains every model from scratch with fixed seeds
(about 6 minutes; it reproduces the saved scores exactly, checked 14 Dec).

```powershell
.venv\Scripts\python -m pip install notebook
.venv\Scripts\python -m notebook notebooks/01_pipeline_overview.ipynb
```

The notebook is written by `notebooks/build_notebook.py` (`.venv\Scripts\python notebooks/build_notebook.py`
writes and runs it): edit the cells there, not in Jupyter.

## Contributions

| Member | Work | In the commit history |
|---|---|---|
| Benicha Divine MANTSANGA MOUNTSO | Collected 297 of the 302 listings entered by hand with the entry form (295 of the 300 usable) | the `Listings benicha: N rows` commits (29 Nov to 5 Dec) |
| Rostel Ebele GENI NDOUDI | Entry form, checking and cleaning the listings, features, models, value map, web app, documents; 5 listings | every other commit |

`git shortlog -sn` counts the commits per member (`.mailmap` gives the full names). The listing CSVs in this
public history hold only the columns the brief allows to publish (location, price, area, zoning, dates).

## Web app (decision support)

Open it online, without installing anything: <https://manavgat-land-value-estimation.streamlit.app/>

![Valuation map: the 300 listings and the estimated value map over the district](docs/figures/app_valuation_map.png)

![Data & model page: upload new listings or features, retrain and compare, download the results](docs/figures/app_data_model.png)

To run it on your own computer:

```powershell
.venv\Scripts\python -m streamlit run app/app.py
```

Seven pages, all working on the final model and the 100 m grid. The menu
"Model used for the estimates" at the top right switches every page between the default model (LightGBM) and the
eight others saved by `scripts/train_alternatives.py`:

| Page | What it does |
|---|---|
| Valuation map | Click any location or a listing point: predicted TL/m² with an 80 % range, parcel details you can change, and a fair-price check of an asking price (±15 %, adjustable). |
| Find land | Search by budget, area and zoning, best value against the model, filters by zoning and value class, value grid per zoning, CSV download. |
| Scenarios | Change a parcel's emsal, gabari, zoning or title deed, or add parks, stations, schools, hospitals, hotels or a main road on the map: before / after value and a change map of the district. |
| Price index | Estimated TL/m² ÷ district median × 100, per 100 m cell or per mahalle, any zoning, with legend, ranking and GeoTIFF / CSV downloads. |
| Compare models | All nine models side by side: spatial-CV scores per test area and why LightGBM is the default (with the block bootstrap), every model's estimate for one place, how each reacts when one feature changes, out-of-fold errors by price level, and a live cross-validation with your own settings (spatial blocks or random split). |
| Data & model | Templates; upload of new listings (CSV / GeoJSON) and features (GeoJSON) with row-level checks; retrain with before / after accuracy, value map, price index and a noise-aware change map, with version and date; Back to version 1; downloads of the valuation results (listings, value grid GeoTIFF / CSV, model card). |
| Help | A tutorial for every page, and the main ideas of [docs/GUIDE.pdf](docs/GUIDE.pdf) for readers new to GIS and machine learning: how a value is made, the models and the honest test, what drives the price, limits, glossary. |

The alternative models live in `models/alternatives/` (made once with `.venv\Scripts\python scripts/train_alternatives.py`,
about 2 minutes; the shipped model is not touched). The app loads the current `models/valuation_model.joblib` and `data/processed/`, computes features locally (OSM layers + GeoTIFF windows, no Earth Engine or Google calls) and works without the online basemap. A retrained version lives only in the visitor's own session.

## Checking and cleaning the listings

```powershell
.venv\Scripts\python scripts/check_listings.py           # progress, pace, problems, suggested fixes
.venv\Scripts\python scripts/check_listings.py --write   # also add the suggested fixes to the corrections file
```

The collectors' CSVs are never edited by the cleaning step (each laptop writes only its own file). Fixes go to `data/cleaning/corrections.csv`, one line per change with the old value, the new value and the reason, and `build_dataset.py` applies them. A fix is skipped (and reported) if the listing was changed in the form since, so nothing is overwritten blindly. The script suggests the fixes it can estimate safely, such as a month typed wrong (e.g. 01.01 for 01.12). A missing location is never estimated: the brief asks for the parcel location from the listing's map, so the collector adds the pin in the form (Needs location list), and until then the build leaves the listing out and reports it. Other fixes can be added by hand; `exclude` with `true` leaves a listing out.

## Remote-sensing layers (Google Earth Engine, run once)

Google Earth Engine is used only while building the dataset. The hosted app reads the downloaded GeoTIFFs and never calls GEE.

```powershell
.venv\Scripts\earthengine authenticate              # once per laptop, opens a browser sign-in
.venv\Scripts\python scripts/gee_export.py rgb      # report figure: Sentinel-2 RGB with image date
.venv\Scripts\python scripts/gee_export.py export   # 20 feature layers -> Google Drive/CME434_GEE
.venv\Scripts\python scripts/gee_export.py status   # wait until all are COMPLETED
```

Then download the GeoTIFFs from Google Drive into `data/raw/gee/` (the `.tif` files directly in that folder) and compute the layer made locally:

```powershell
.venv\Scripts\python scripts/gee_export.py derive   # tpi.tif from elevation.tif (GEE's own TPI came out empty)
```

`build_dataset.py` treats a layer file with no valid pixel as missing, and spectral-index pixels outside -1..1 (EVI over dark water) as no data. Sources, dates and resolutions are recorded in `data/gee/layers.json`.

| Layer | Source | Resolution |
|---|---|---|
| ndvi, ndbi, mndwi, ndmi, savi, evi, bsi | Sentinel-2 SR, Cloud Score+ masked median of the last 6 months | 20 m |
| vv, vh, vv_vh_ratio | Sentinel-1 GRD (IW) radar backscatter, median of the same 6 months | 20 m |
| night_lights | VIIRS DNB annual V2.2 (latest year) | ~464 m |
| elevation, slope, northness, eastness, tpi, roughness | NASADEM (aspect split into cos/sin because it is circular; TPI within 300 m; roughness = std. dev. in 7 × 7 pixels) | 30 m |
| land_cover | ESA WorldCover v200 (2021) | 10 m |
| built_share, built_change | JRC GHSL GHS-BUILT-S 2020, and change 2000 to 2020 | 100 m |

All layers are exported in EPSG:32636 (UTM 36N), with a 2 km margin around the district.

## Accessibility layers (OpenStreetMap, run once)

```powershell
.venv\Scripts\python scripts/osm_download.py
```

This saves 9 vector layers to `data/osm/osm_layers.gpkg` (EPSG:32636, downloaded with a 10 km margin), with tags and feature counts in `data/osm/layers.json`. `valuation/features.py` computes exact nearest distances from these layers locally, for listing points, any clicked location and the prediction grid. Scenarios such as "add a park" add a shape and recompute.

| Feature column | OSM layer |
|---|---|
| dist_city_centre_m | Manavgat town centre (place=town) |
| dist_main_road_m | motorway / trunk / primary / secondary roads |
| dist_public_transport_m | bus stops, platforms, bus stations |
| dist_school_m | schools, colleges, universities |
| dist_hospital_m | hospitals, clinics |
| dist_park_m | parks, public gardens, playgrounds |
| dist_coast_m | natural=coastline |
| dist_river_m | waterway=river |
| dist_hotel_m | hotels and resorts (tourism zone proxy) |

Neighbourhood and village points for the collection form's map (`data/boundary/places.csv`) come from `scripts/fetch_places.py`. Mahalle areas for the price index (`data/boundary/mahalle.geojson`) come from `scripts/fetch_mahalle.py`: OpenStreetMap has only 5 mahalle boundaries in the district, so the areas are drawn around the 137 mahalle / village points (Thiessen) and marked as approximate.

Map data © OpenStreetMap contributors, ODbL.

## Building the dataset (after collection)

```powershell
.venv\Scripts\python scripts/build_dataset.py
```

This reads every `data/listings/listings_<collector>.csv` and runs four steps:
- Cleans the listings: drops duplicate listing numbers and rows without a price, area or location, and recalculates `unit_tl_m2`. Shared-title rows and price outliers are flagged, not dropped.
- Adds the location features, using the same code (`valuation/dataset.py: location_features`) that the app and the prediction grid use:
  - the 9 OSM distances;
  - the GEE layers, sampled from `data/raw/gee/*.tif` as means within 250 m;
  - land-cover shares.
- Calculates Moran's I and LISA on the log unit price, using 8 nearest neighbours.
- Writes the outputs below.

| Output | Contents |
|---|---|
| `data/processed/value_points.gpkg` / `.shp` / `.geojson` / `.csv` | One point per listing with all attributes (listing details, features, LISA cluster). The `.shp` uses short field names, listed in the data dictionary |
| `data/processed/regression_dataset.csv` | The brief's layout: latitude/longitude, x/y, target, 40 candidate features, flags. The brief's `ilan_no` key is replaced by `point_id`, because the brief also says the İlan No must not be on GitHub |
| `data/processed/regression_dataset_private.csv` | The same with `ilan_no` first. **Private**: team laptops and the report's appendix only, never in the public repository |
| `data/processed/spatial_autocorrelation.json` | Moran's I, p-value, cluster counts |
| `docs/data_dictionary.md` | Every column with unit, source, date and resolution |
| `docs/figures/lisa_clusters.png` | LISA cluster map |
| `<data_dir>/private_point_index.csv` | point_id → listing number + URL (**private**, report appendix only) |

The public outputs never contain listing numbers, URLs, notes or collector names. GEE layers that have not been downloaded yet stay as empty columns, so you can run the build at any time during collection.

## Modelling (after the dataset is built)

```powershell
.venv\Scripts\python scripts/train_models.py
.venv\Scripts\python scripts/predict_grid.py
```

- **Target:** log(`unit_tl_m2`). Scores are reported in TL/m²: R², RMSE, MAE and MAPE.
- **Validation:** spatial block cross-validation. Points are grouped into 2 km blocks, and whole blocks are held out, so a test parcel never has a near-identical neighbour in training.
- **Tuning:** nested. A randomized search with an inner 3-fold spatial cross-validation runs inside each outer fold, so the test blocks never influence the tuning.
- **Models:**
  - the mean baseline, Ridge, Random Forest, XGBoost and LightGBM, all tuned;
  - a quick comparison of about 15 regressors with default settings, using the same spatial cross-validation.
- **Best model:** tuned again on all rows, then saved to `models/valuation_model.joblib`. The file holds the model, its feature list, an 80 % price range taken from the cross-validation errors, and a reference parcel.
- **Explanation:** SHAP values for the best tree model.
- **Excluded by default:** only shared-title plots under 150 m² (shares of a bigger parcel, about 10× the usual TL/m²). Other shared-title listings are kept, with title deed as a feature: in a spatial-CV test on 160 listings (4 Dec) they improved accuracy on separate-title parcels. `--drop-shared-title` trains on separate titles only; `--drop-outliers` also removes the flagged price outliers.

| Output | Contents |
|---|---|
| `docs/model_results.md` | Comparison tables, best hyper-parameters, SHAP ranking (for the report) |
| `docs/figures/shap_summary.png`, `shap_importance.png`, `observed_vs_predicted.png` | Report figures |
| `data/processed/model_comparison.csv`, `quick_comparison.csv`, `cv_predictions.csv`, `shap_importance.csv` | The same results as tables |
| `data/processed/prediction_grid.tif` / `.gpkg`, `docs/figures/prediction_map.png` | Price for a typical parcel in every 100 m cell of the district (`predict_grid.py --cell` sets the size) |

## Licence

Code: MIT (see `LICENSE`). Map data © OpenStreetMap contributors, ODbL; Sentinel-1/2 data © Copernicus (ESA); the
bundled map libraries in `app/vendor/` keep their own licences (Leaflet BSD-2, plugins MIT).
