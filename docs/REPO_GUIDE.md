# Repository guide: install, run, test, rebuild, publish, host, and fix

This is the complete manual of the repository. It covers every command, in the order you need them, and what to do
when something goes wrong. It is written for Windows PowerShell, which both members use. Section 3.4 gives the
macOS / Linux forms.

* New to the project? Read sections 1 to 4, then run the app.
* Publishing the project (GitHub, Hugging Face, Zenodo)? Read sections 10 to 14, in that order.
* Something broke? Go to section 15. Problems are grouped by where they happen.

Every command is run from the **project folder** (the folder holding `README.md`), in **PowerShell**. Commands
call the project's Python as `.venv\Scripts\python` directly, so you never need to "activate" the virtual
environment.

## Contents

1. [Two copies of the repository](#1-two-copies-of-the-repository)
2. [What is where](#2-what-is-where)
3. [First-time setup](#3-first-time-setup)
4. [Run the web app](#4-run-the-web-app)
5. [The collection form (team copy only)](#5-the-collection-form-team-copy-only)
6. [Run the notebook](#6-run-the-notebook)
7. [Run the tests](#7-run-the-tests)
8. [Every script](#8-every-script)
9. [Rebuild the results from scratch](#9-rebuild-the-results-from-scratch)
10. [Publishing: the plan and the dates](#10-publishing-the-plan-and-the-dates)
11. [Make the public copy](#11-make-the-public-copy)
12. [Publish on GitHub](#12-publish-on-github)
13. [Host the app on Hugging Face Spaces](#13-host-the-app-on-hugging-face-spaces)
14. [Get the DOI from Zenodo](#14-get-the-doi-from-zenodo)
15. [Troubleshooting](#15-troubleshooting)
16. [Command summary](#16-command-summary)

---

## 1. Two copies of the repository

| | Team copy (private) | Public copy |
|---|---|---|
| Where | `github.com/grostel018/cme434-manavgat-land-valuation` (private) | A new public repository made from the team copy (section 11) |
| Listing CSVs (`data/listings/`) | Full: İlan No, URL, block / parcel, notes | Only the public columns (location, price, area, zoning, dates), in every commit |
| History | Everything | The same commits, authors and dates, with private files and numbers removed |
| Data files (`data/processed/`, `models/`, `data/raw/gee/`) | **Not** in git: shared as a private zip (section 3.3) | **In** git: the app runs right after cloning |
| `regression_dataset_private.csv` (has İlan No) | On your laptop only | Never. `regression_dataset.csv` (same rows, `point_id` instead of İlan No) is included |
| Settings, assistant files (`settings.toml`, `CLAUDE.md`, `.claude/`, ...) | Local only | Never |

**Rule:** never push anything to the public repository that came from the team copy by hand. Always make the
public copy with `scripts/make_public_copy.py`. It runs the privacy check at the end (section 11).

---

## 2. What is where

| Folder / file | What it holds |
|---|---|
| `app/app.py` | The web app (Streamlit). Pages are in `app/app_pages/`, shared code in `app/shared.py` and `app/maplayers.py`, the look in `app/.streamlit/config.toml`, offline map plugins in `app/vendor/` |
| `collector/app.py` | The listing entry form used during collection (private repository only) |
| `valuation/` | The library: features (`features.py`, `rasters.py`), dataset building (`dataset.py`), models (`modelling.py`), valuation of a point (`valuer.py`), grid (`grid.py`), scenarios, upload and retrain, explanation |
| `scripts/` | Command-line steps of the pipeline, the checks and the publishing tools (section 8) |
| `tests/` | The automatic tests (`pytest`, section 7) |
| `notebooks/01_pipeline_overview.ipynb` | The results, step by step (section 6) |
| `data/boundary/` | District boundary, mahalle areas, place names (from OpenStreetMap) |
| `data/osm/` | The 9 OpenStreetMap layers used for distances (`osm_layers.gpkg`) and their metadata |
| `data/gee/layers.json` | Source, dates and resolution of every satellite layer |
| `data/raw/gee/` | The 20 satellite GeoTIFFs (Sentinel-1/2, VIIRS, NASADEM, WorldCover, GHSL). The app reads small windows of them for every click |
| `data/listings/` | The collected listings, one CSV per collector |
| `data/processed/` | The dataset, value points (`.gpkg` `.shp` `.geojson` `.csv`), model results, prediction grid |
| `models/valuation_model.joblib` | The shipped model (LightGBM, spatial-CV R² 0.671, RMSE 6,266 TL/m²) |
| `models/alternatives/` | The eight other models of the comparison, for the model menu and the Compare models page |
| `docs/` | Plain-language guide (`GUIDE.pdf`), data dictionary, model results, this guide (the team's plan, status, team guide, collector guide, test notes and report draft are in the private repository only) |
| `Dockerfile`, `.dockerignore`, `deploy/huggingface/README.md` | Hosting on Hugging Face Spaces (section 13) |
| `requirements.txt` | Exact package versions |
| `project.toml` | Title, course, supervisor, members (shown on every page) |
| `settings.example.toml` | Template of the local `settings.toml` (collector name, listings folder, Earth Engine project) |
| `.zenodo.json`, `LICENSE` | Metadata for the Zenodo DOI, MIT licence |

---

## 3. First-time setup

### 3.1 Install the tools (once per computer)

1. **Python 3.12, 64-bit**, from <https://www.python.org/downloads/windows/>. In the installer, tick
   *Add python.exe to PATH*. Python 3.12 is the version the project is tested with. Other versions may fail to
   install the pinned packages.
2. **Git**, from <https://git-scm.com/download/win>. Keep the default options.
3. Check both, in a new PowerShell window:

```powershell
py -3.12 --version
```

```powershell
git --version
```

The first must print `Python 3.12.x`.

### 3.2 Get the code and install the packages

Clone the repository. For the team copy you must be signed in to GitHub with access to the private repository; for
the public copy, use its address instead:

```powershell
git clone https://github.com/grostel018/cme434-manavgat-land-valuation.git CME434-GIS
```

```powershell
cd CME434-GIS
```

Create the virtual environment (a private Python for this project, in the `.venv` folder):

```powershell
py -3.12 -m venv .venv
```

Install the packages (a few minutes the first time):

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

Team copy only: create your local settings and edit them (`collector` = your short name, as in `project.toml`):

```powershell
copy settings.example.toml settings.toml
```

### 3.3 Get the data files

* **Public copy:** nothing to do. The data files are in the repository.
* **Team copy:** `data/processed/`, `models/` and `data/raw/gee/` are not in git. Get the private zip from Rostel
  and unpack it in the project folder:

```powershell
tar.exe -x -f CME434_app_data.zip
```

```powershell
Remove-Item CME434_app_data.zip
```

  Rostel makes the zip with the command below. Share it only with the partner, because it holds
  `regression_dataset_private.csv`, which has the listing numbers:

```powershell
tar.exe -a -c -f CME434_app_data.zip data/processed models data/raw/gee
```

### 3.4 Check that everything is there

```powershell
.venv\Scripts\python -m pytest -q
```

Every test must pass (section 7). Then run the app (section 4). In the team copy, the **Testing** page's *Setup
check* lists every file the pages need, with the fix for a missing one.

**macOS / Linux:** use `python3.12 -m venv .venv`, then `.venv/bin/python` wherever this guide says
`.venv\Scripts\python`, `cp` instead of `copy`, `rm` instead of `Remove-Item`, and `tar -xf` instead of
`tar.exe -x -f`.

---

## 4. Run the web app

```powershell
.venv\Scripts\python -m streamlit run app/app.py
```

The app opens in your browser at <http://localhost:8501>. Stop it with **Ctrl + C** in PowerShell.

| Need | Command or action |
|---|---|
| A chosen port (if 8501 is busy, Streamlit already takes the next free one by itself) | `.venv\Scripts\python -m streamlit run app/app.py --server.port 8502` |
| Do not open a browser | add `--server.headless true` |
| Reach it from another device on the same network | add `--server.address 0.0.0.0`, then open `http://<this computer's IP>:8501` |
| Hide the Testing page (as on the public site) | `$env:CME434_PUBLIC = "1"` before the run command. `Remove-Item Env:CME434_PUBLIC` shows it again |
| Point the Testing page at another test sheet | `$env:CME434_TEST_SHEET = "C:\path\sheet.md"` (the tests use this) |
| See code changes | pages reload by themselves. After changing `app/shared.py`, `app/maplayers.py` or `valuation/`, stop and start the app again |

The pages: **Valuation map** (click a place, type a position or paste a Google Maps link, check an asking price),
**Find land**, **Scenarios**, **Price index**, **Compare models**, **Data & model** (upload, retrain, downloads),
**Testing** (team copy only) and **Help** (a tutorial for every page). The menu *Model used for the estimates*, at
the top right, switches all pages between the shipped LightGBM model and the eight others.

The app never calls Google Earth Engine, OpenStreetMap or Google while it runs. It computes every feature from
the local files. The only online part is the optional basemap; a short `maps.app.goo.gl` link is refused rather than opened.

To run it exactly as Hugging Face does, in Docker, see section 13.6.

---

## 5. The collection form (team copy only)

The listing entry form (`collector/app.py`) and its manual (`docs/COLLECTOR_GUIDE.md`) are in the team's private
repository only. Collection is frozen (8 December, 300 listings). In the team copy it starts with
`.venv\Scripts\python -m streamlit run collector/app.py` and needs `settings.toml` (section 3.2).

---

## 6. Run the notebook

Open `notebooks/01_pipeline_overview.ipynb` in VS Code (with the Python and Jupyter extensions), choose the `.venv`
Python as the kernel, and click *Run All* (or `.venv\Scripts\python -m pip install notebook`, then
`.venv\Scripts\python -m notebook`). It reads finished files and takes about a minute. Section 6 checks the model
comparison: it recomputes the scores from the saved predictions, and `RERUN = True` in its last cell retrains every
model from scratch (about 6 minutes; the scores must match the saved table).

The notebook is generated: its cells are in `notebooks/build_notebook.py`. After changing them, or after a new
`train_models.py` run, write and run it again so the saved file shows the new outputs:

```powershell
.venv\Scripts\python notebooks/build_notebook.py
```

To run it without opening it, which is a quick check that it still works:

```powershell
.venv\Scripts\python -c "import nbformat, nbclient; nb = nbformat.read('notebooks/01_pipeline_overview.ipynb', 4); nbclient.NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata': {'path': 'notebooks'}}).execute(); print('notebook OK')"
```

It ends with `notebook OK` and does not change the notebook file. The warnings it prints first
(`Proactor event loop does not implement add_reader`, `Kernel is running over TCP without encryption`) are normal
on Windows and can be ignored. An error names the failing cell's code.

---

## 7. Run the tests

| What | Command |
|---|---|
| All tests (about 5 minutes) | `.venv\Scripts\python -m pytest -q` |
| Stop at the first failure | `.venv\Scripts\python -m pytest -q -x` |
| One file | `.venv\Scripts\python -m pytest -q tests/test_valuer.py` |
| Tests whose name contains a word | `.venv\Scripts\python -m pytest -q -k coords` |
| Show the slowest tests | `.venv\Scripts\python -m pytest -q --durations=10` |

`tests/test_app.py` drives every page of the app with Streamlit's test runner. It needs the data files
(section 3.3). The tests never change the data files, the model or the test sheet: they work on temporary copies.

---

## 8. Every script

Run each one as `.venv\Scripts\python scripts/<name>.py`. Add `--help` to see all its options.

**Careful:** the data were frozen on 8 December and the report's numbers come from the shipped files. Scripts marked
**overwrites results** replace those files. Do not run them unless you mean to rebuild (section 9).

### Checks and publishing tools (safe to run any time)

| Script | What it does |
|---|---|
| `check_listings.py` | Report on the collected listings: progress, problems, suggested fixes. `--write` adds the fixes to `data/cleaning/corrections.csv`. It never edits a listing file. Team copy |
| `check_public.py PATH [--history]` | Privacy check of a folder (and with `--history`, every committed version and message). It looks for real İlan Nos, listing URLs, phone numbers, private files and private CSV columns, in text, binaries and PDFs. Exit code 1 if anything is found |
| `make_public_copy.py DEST [--replace] [--no-data]` | Makes the public copy (section 11) |
| `compress_rasters.py [--out FOLDER]` | Lists the satellite layers. With `--out`, writes losslessly compressed copies to FOLDER (the originals are never changed) |

### Data sources (run once while building; they need the internet)

| Script | What it does |
|---|---|
| `fetch_boundary.py` | District boundary from OpenStreetMap -> `data/boundary/manavgat.geojson` |
| `fetch_places.py` | Mahalle / village points -> `data/boundary/places.csv` |
| `fetch_mahalle.py [--offline]` | Mahalle areas for the price index -> `data/boundary/mahalle.geojson` |
| `osm_download.py` | The 9 OpenStreetMap layers -> `data/osm/osm_layers.gpkg`, `data/osm/layers.json` |
| `gee_export.py rgb` / `export` / `status` / `derive` | Google Earth Engine: report RGB figure, export of the 20 layers to Google Drive, export status, `tpi.tif` made from `elevation.tif`. Needs `earthengine authenticate` once and `gee_project` in `settings.toml` |

### Pipeline (overwrites results)

| Script | Reads | Writes |
|---|---|---|
| `build_dataset.py` | The full listing CSVs (team copy only: it needs the İlan No), OSM layers, rasters | `data/processed/value_points.*`, `regression_dataset.csv` (public), `regression_dataset_private.csv` (with İlan No), `spatial_autocorrelation.json`, `build_report.json`, `docs/data_dictionary.md`, `docs/figures/lisa_clusters.png`, the private point index |
| `train_models.py` | `regression_dataset.csv` | `models/valuation_model.joblib`, `data/processed/*comparison.csv`, `cv_predictions.csv`, `shap_importance.csv`, `docs/model_results.md`, figures |
| `predict_grid.py [--cell 100]` | The model, OSM layers, rasters | `data/processed/prediction_grid.tif` / `.gpkg`, `prediction_grid_zoning.tif`, `grid_features.parquet`, `grid_meta.json`, `docs/figures/prediction_map.png` |
| `train_alternatives.py` (about 2 min) | The shipped model, the dataset, `cv_predictions.csv` | `models/alternatives/*.joblib` and `index.json`. The shipped model is not changed |

### Reports (safe: they only rewrite documents)

| Script | What it does |
|---|---|
| `build_report.py` | `docs/REPORT.md` -> `docs/REPORT.html` and `docs/REPORT.pdf` (needs Microsoft Edge or Google Chrome; private repository only) |
| `guide_analysis.py` | Extra analyses for the plain-language guide -> `data/processed/guide_analysis.json` |
| `guide_figures.py` | Figures of the guide -> `docs/guide/figures/` (run after `guide_analysis.py`) |
| `build_guide.py` | `docs/guide/guide.src.html` -> `docs/GUIDE.pdf` (run after the two above) |
| `notebooks/build_notebook.py` | Writes and runs `notebooks/01_pipeline_overview.ipynb`, saved with its outputs (about 1 min) |

---

## 9. Rebuild the results from scratch

Only needed if the data change, which they should not after the freeze. The order matters, because each step uses
the previous one's output:

```powershell
.venv\Scripts\python scripts/build_dataset.py
```

```powershell
.venv\Scripts\python scripts/train_models.py
```

```powershell
.venv\Scripts\python scripts/predict_grid.py
```

```powershell
.venv\Scripts\python scripts/train_alternatives.py
```

Then rebuild the documents (`guide_analysis.py`, `guide_figures.py`, `build_guide.py`, `build_report.py`), rerun the
tests, and update the numbers in `README.md` and the report. The data sources (`osm_download.py`, `gee_export.py`,
`fetch_*.py`) are not part of a rebuild: their files are already in the repository and should stay as they are.

In the public copy, `build_dataset.py` cannot run, because the listing numbers are not there. `train_models.py` can
run, using `regression_dataset.csv`, and will replace the shipped model.

---

## 10. Publishing: the plan and the dates

The brief asks for a public GitHub repository with every member's commit history, a Zenodo DOI and a hosted app
URL, with no raw listing data published. The order matters, because a Zenodo DOI cannot be changed once it is
made:

| When | Step | Section | Can be undone? |
|---|---|---|---|
| 12–13 Dec | Make the public copy, push it to a **private** test Space on Hugging Face, and check the hosted app | 11, 13 | Yes |
| 14–16 Dec | Fix what the hosted test shows, in the team copy, and make the public copy again | 11 | Yes |
| 17 Dec | Final public copy, push to a **public** GitHub repository, make the Space public | 11, 12, 13 | Mostly: a repository can be made private or deleted, but anything public may have been copied |
| 17–18 Dec | Zenodo: switch the repository on, make the GitHub release, get the DOI, add the DOI and the app link to the README | 14 | No: a Zenodo record can be deleted by its owner only within 30 days, and its files and DOI cannot be changed |
| 19–20 Dec | Buffer | | |

Until the public push, keep working in the team copy and make the public copy again each time (section 11.3). After
the public push, change the public repository directly (section 12.4).

---

## 11. Make the public copy

### 11.1 What the script does

`scripts/make_public_copy.py` reads the team copy and writes a new folder. It never changes the team copy. The
steps:

1. It clones the committed history of the current branch into the new folder. That folder gets no remote, so
   nothing can be pushed from it by mistake.
2. It rewrites every commit with `git filter-repo`:
   * It deletes the private paths from every commit: cleaning corrections, the private point index, local settings,
     and assistant / tool files.
   * It cuts every version of the listing CSVs down to the public columns.
   * It replaces every real İlan No and phone number left in old file versions and commit messages.
   * It removes the `Co-Authored-By` lines from commit messages.

   Authors and dates stay, so every member's work shows.
3. It puts the current files of the team copy on top, including changes not yet committed, minus private files.
4. It adds the data:
   * `data/processed/`, without `regression_dataset_private.csv`;
   * `models/`;
   * the 20 satellite layers, as losslessly compressed copies. Every pixel is checked equal to the original.
5. It commits, then runs `check_public.py` on the copy **and its whole history**. If anything private is found, it
   stops with *do NOT publish this copy*.

### 11.2 Run it

Once per computer, install the history tool:

```powershell
.venv\Scripts\python -m pip install git-filter-repo
```

Commit and push your work in the team copy first (the copy takes committed history plus the current files), then:

```powershell
.venv\Scripts\python scripts/make_public_copy.py ..\cme434-public
```

This takes about 4 to 5 minutes (the satellite layers and the privacy check are most of it). It ends with `OK: nothing private found ...` and `Done`. The copy is in
`..\cme434-public`, next to the project folder. It holds about 800 MB of files, plus as much again in its `.git`
folder. The data files are most of that.

Check the copy before going further:

```powershell
cd ..\cme434-public
```

```powershell
git log --format="%an  %ad  %s" --date=short | Select-Object -First 15
```

```powershell
..\CME434-GIS\.venv\Scripts\python -m pytest -q
```

The first command shows each member's commits. The second must pass every test. To see the app, run
`..\CME434-GIS\.venv\Scripts\python -m streamlit run app/app.py` there.

### 11.3 Make it again

After changing the team copy, rebuild the copy from scratch. Only a folder made by the script is deleted. It
carries the marker file `.made-by-make_public_copy`.

```powershell
.venv\Scripts\python scripts/make_public_copy.py ..\cme434-public --replace
```

The rewritten commits get new hashes each time. Before the copy is on GitHub that does not matter. After it is,
see section 12.4.

`--no-data` makes a code-only copy without the data files, which is quicker for trying the history rewrite.

---

## 12. Publish on GitHub

### 12.1 Create the public repository and push

Use the GitHub CLI (`gh`, <https://cli.github.com>), signed in once with `gh auth login`. From the public copy
folder:

```powershell
cd ..\cme434-public
```

```powershell
gh repo create manavgat-land-valuation --public --source=. --remote=origin --description "GIS and ML land parcel valuation and decision support for Manavgat, Antalya (CME434, Karabük University)"
```

```powershell
git push -u origin main
```

The push sends about 750 MB and takes a while on a slow connection. GitHub prints a warning for files over
50 MB (the largest data files). That is only a warning: the limit is 100 MB per file, and the copy script stops
if any file is over it.

Without `gh`: create an empty public repository on github.com (no README, no licence, no .gitignore), then run
`git remote add origin https://github.com/<user>/<repository>.git` and `git push -u origin main`.

### 12.2 Check it on github.com

* `README.md`, `LICENSE` and the `data/`, `models/` and `docs/` folders are there.
* The *Insights → Contributors* tab shows both members.
* `data/listings/listings_rostel.csv` has no `ilan_no` or `url` column.

### 12.3 Add the partner

On github.com: *Settings → Collaborators → Add people*. Each member pushes their own changes from then on, so the
history keeps showing both.

### 12.4 Changing it after it is public

Do not run `make_public_copy.py --replace` and force-push once the repository is public or has a release. That
would rewrite the public history and break the release's link to it. Make small changes (README links, report
fixes) **directly in the public repository** with normal commits. Make the same change in the team copy too, so the
two stay the same:

```powershell
git add README.md
```

```powershell
git commit -m "Add the DOI and the hosted app link"
```

```powershell
git push
```

Never copy a file from `data/listings/` or `data/cleaning/` of the team copy into the public repository by hand.
Run `check_public.py` on the public folder before each push if in doubt:

```powershell
..\CME434-GIS\.venv\Scripts\python ..\CME434-GIS\scripts\check_public.py . --history
```

---

## 13. Host the app on Hugging Face Spaces

The Space runs the repository's `Dockerfile` (Hugging Face's *Docker* SDK). Free hardware, *CPU basic*, gives
2 vCPU and 16 GB of memory, which is enough. Everything below is done from the **public copy** folder. Only public
data may go to a Space.

### 13.1 Account and token (once)

1. Create an account at <https://huggingface.co/join>.
2. Create a token at <https://huggingface.co/settings/tokens>: *Create new token*, type **Write**. Copy it; it is
   shown once. Keep it out of every file and screenshot.
3. Sign in with it. The CLI comes with the `huggingface_hub` package:

```powershell
..\CME434-GIS\.venv\Scripts\python -m pip install huggingface_hub
```

```powershell
..\CME434-GIS\.venv\Scripts\hf auth login
```

Paste the token when asked. `..\CME434-GIS\.venv\Scripts\hf auth whoami` then prints your user name.

### 13.2 Create the Space

Replace `<user>` with your Hugging Face user name. The test Space is private:

```powershell
..\CME434-GIS\.venv\Scripts\hf repos create <user>/manavgat-land-valuation --type space --sdk docker --private
```

### 13.3 Upload the app

Two uploads: the repository without its GitHub README, then the Space's own README. The Space's README is
`deploy/huggingface/README.md`. Its header tells Hugging Face to use Docker and port 7860.

```powershell
..\CME434-GIS\.venv\Scripts\hf upload <user>/manavgat-land-valuation . . --repo-type space --exclude "README.md" --exclude ".made-by-make_public_copy" --commit-message "Upload the app"
```

```powershell
..\CME434-GIS\.venv\Scripts\hf upload <user>/manavgat-land-valuation deploy/huggingface/README.md README.md --repo-type space --commit-message "Space card"
```

The `.git` folder is never uploaded. Large files are handled by Hugging Face's storage on its own. An interrupted
upload resumes when you run the same command again.

### 13.4 Wait for the build and open it

The first build installs every package, which takes several minutes. Follow it:

```powershell
..\CME434-GIS\.venv\Scripts\hf spaces wait <user>/manavgat-land-valuation --timeout 30m
```

It ends with exit code 0 when the Space is running. Open `https://huggingface.co/spaces/<user>/manavgat-land-valuation`.
The app alone, full page, is at `https://<user>-manavgat-land-valuation.hf.space`. Then check:

* The **Valuation map** values a click.
* The position box values `36.92794, 31.37642`.
* **Compare models** lists nine models.
* The **Testing** page is not in the menu (Hugging Face sets `SPACE_ID`, and the Dockerfile sets `CME434_PUBLIC`).
* An upload on **Data & model** works.

Logs, if something fails:

```powershell
..\CME434-GIS\.venv\Scripts\hf spaces logs <user>/manavgat-land-valuation --build
```

```powershell
..\CME434-GIS\.venv\Scripts\hf spaces logs <user>/manavgat-land-valuation
```

The first shows the build, the second the running app.

### 13.5 Make it public, update it, restart it

* **Public:** run the command below, or use the Space page's *Settings* tab. Then put the link in `README.md` and in
  the report.

```powershell
..\CME434-GIS\.venv\Scripts\hf repos settings <user>/manavgat-land-valuation --type space --public
```

* **Update** after a change: run the two upload commands of 13.3 again. Only changed files are sent, and the Space
  rebuilds by itself.
* **Restart:** `..\CME434-GIS\.venv\Scripts\hf spaces restart <user>/manavgat-land-valuation`.
* **Sleep:** on free hardware a Space goes to sleep after a time without visitors (Hugging Face does not state how
  long). The next visitor wakes it, which takes a minute or two. Open the link shortly before the presentation.
* Changes a visitor makes (uploads, retrained models) live only in that visitor's session. A restart forgets them.

### 13.6 Run the same container on your computer (optional test)

This needs Docker Desktop (<https://www.docker.com/products/docker-desktop/>), started. From the public copy folder:

```powershell
docker build -t cme434-app .
```

```powershell
docker run --rm -p 7860:7860 cme434-app
```

Open <http://localhost:7860>; stop with Ctrl + C. The build takes several minutes the first time. If this works, the
Space will work too, because Hugging Face runs the same `Dockerfile`.

The tests can also run inside the container (`docker run --rm cme434-app python -m pytest -q`). There, 7 tests fail
or report errors, and that is expected:

* in the team copy, the 5 `test_sync.py` tests need the `git` program, which the image does not have; only the
  collection form's Sync button uses it (the public copy has neither).

The 2 Testing-page tests are skipped in the public copy, which has no Testing page.

Every other test must pass.

---

## 14. Get the DOI from Zenodo

Zenodo archives a GitHub **release** of a **public** repository and gives it a DOI. The metadata comes from
`.zenodo.json`: title, both members as authors, the supervisor, keywords and the MIT licence. Check it first: it is
the citation forever.

1. Go to <https://zenodo.org>, click *Log in*, then *Log in with GitHub*, and authorize Zenodo.
2. Open the GitHub page of your Zenodo account: profile menu → **GitHub**, or <https://zenodo.org/account/settings/github/>.
   Click **Sync now**, find the public repository, and switch it **On**. This must be done **before** the release.
   Zenodo only sees releases made after the switch.
3. Make the release, from the public copy folder:

```powershell
gh release create v1.0.0 --title "v1.0.0: final project submission" --notes "Final version of the CME434 project: code, public data, trained models, report and web app."
```

   Without `gh`: on github.com, *Releases → Draft a new release*, new tag `v1.0.0`, title and notes, then
   *Publish release*.
4. After a few minutes the release appears on Zenodo's GitHub page with its DOI and a badge. Open the record and
   check the authors, title and files.
5. Copy the badge (Markdown) from that page. Put it, with the hosted app link, in the lines *Hosted system* and
   *DOI* at the top of `README.md`, in both copies (section 12.4). Put the DOI in the report too.

A new release (for example `v1.0.1`) makes a new version with its own DOI, linked to the first. The record page also
shows a DOI that stands for all versions. Use the version DOI in the report.

---

## 15. Troubleshooting

Find the place where the problem happens, then the message. If a fix does not work, run the command again with
the full error visible and look for the first line that says `Error`.

### 15.1 Setup and installing

| Problem | Cause and fix |
|---|---|
| `py` is not recognised | Python is not installed, or not on PATH. Reinstall Python 3.12 with *Add python.exe to PATH*, then open a **new** PowerShell window |
| `py -3.12` says the version is not found | Only another Python is installed. Install 3.12 next to it (section 3.1) |
| `.venv\Scripts\python` is not recognised | You are not in the project folder, or the venv was not made. `cd` to the folder holding `README.md`, then `py -3.12 -m venv .venv` |
| `pip install` fails on one package (`error: subprocess-exited-with-error`, "Failed building wheel") | pip found no ready-made package for your Python and tried to compile it. Almost always the wrong Python: check `.venv\Scripts\python --version` says 3.12 and 64-bit (`.venv\Scripts\python -c "import struct; print(struct.calcsize('P')*8)"` prints 64). If not, delete the `.venv` folder and make it again with `py -3.12 -m venv .venv` |
| `pip install` stops with a network error or `ReadTimeoutError` | Run the same command again. pip keeps what it already downloaded |
| `ModuleNotFoundError: No module named ...` | The packages are not installed in this venv, or you ran plain `python` or `streamlit`. Use `.venv\Scripts\python -m pip install -r requirements.txt`, then always `.venv\Scripts\python -m ...` |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | You tried to activate the venv. This guide never needs it. Call `.venv\Scripts\python` directly |
| `git clone` asks for a password or says "Repository not found" | The team repository is private: sign in with the account that has access (`gh auth login`), or ask to be added as a collaborator |

### 15.2 Running the app

| Problem | Cause and fix |
|---|---|
| "No trained model yet. Run `scripts/build_dataset.py`, then `scripts/train_models.py`." | `models/valuation_model.joblib` is missing. Team copy: unpack the data zip in the project folder (section 3.3). Public copy: the clone is incomplete, so clone again. Do **not** retrain to fix this |
| Clicked values look odd, all clicks give almost the same value, or many features are empty | The satellite layers are missing: `data/raw/gee/` must hold 20 `.tif` files. The app still answers with empty satellite features, which is why it looks odd. Unpack the zip again (team copy). The Testing page's *Setup check* shows which files are missing |
| Compare models shows only one model, or the model menu has one entry | `models/alternatives/` is missing. Run `.venv\Scripts\python scripts/train_alternatives.py` (about 2 minutes; the shipped model is not changed) |
| The app opens on 8502 (or 8503 ...) instead of 8501 | Another app already uses 8501. Streamlit takes the next free port by itself and prints the address. Use that address, or stop the other app (Ctrl + C in its window) |
| `Port 8502 is not available` | You set `--server.port` to a port that is busy. Choose another number, or stop the app using it |
| The browser does not open | Open the `Local URL` printed in PowerShell (normally <http://localhost:8501>) yourself |
| `AttributeError: module ... has no attribute ...` right after pulling new code | The running app still has the old library loaded. Stop it with Ctrl + C and start it again |
| The basemap is grey, but the values work | No internet, or the tile server is slow. The app works without the basemap. Choose another *Background map* in the *Map layers* panel |
| "This point is outside Manavgat district ..." | The model is only valid inside the district. Click inside the boundary line |
| "farther from the sea, the town, a road or a service than any listing ..." | The place is outside the range of the training data. The value is shown but is less reliable. This is expected, not an error |
| A pasted `maps.app.goo.gl` link gives an error | On purpose: opening it would be a call to Google while the app runs. Open it in the browser, then paste the long link from the address bar, or type `latitude, longitude` |
| The app is slow the first time a page opens | The grid and the models are loaded once and then kept. The next visits are fast |

### 15.3 Tests

| Problem | Cause and fix |
|---|---|
| Many failures in `tests/test_app.py` with missing files | The data files are not there (section 3.3) |
| `test_the_current_code_and_docs_are_clean` fails | A listing number, listing URL or phone number was written into code or docs. The message names the file. Remove it: such data belong only in the report's private appendix |
| One test fails only sometimes | Run it alone with `-k <name>`. If it passes alone, run the whole suite again. If it fails again, read the first error line |

### 15.4 Scripts and the pipeline

| Problem | Cause and fix |
|---|---|
| `build_dataset.py` cannot find listings | `data_dir` in `settings.toml` points elsewhere, or you are in the public copy, which cannot rebuild the dataset (section 9) |
| `gee_export.py`: "Please authorize access" or a project error | Run `.venv\Scripts\earthengine authenticate`, and set `gee_project` in `settings.toml` |
| `build_report.py` cannot print the PDF | It needs Microsoft Edge or Google Chrome installed. The HTML is written anyway |
| `train_alternatives.py`: "The dataset's features differ from the shipped model's" | The dataset was rebuilt with other features than the shipped model. Rebuild with the frozen data first, or retrain the shipped model too (section 9) |

### 15.5 Git (team work)

| Problem | Cause and fix |
|---|---|
| `git pull`: "Your local changes would be overwritten" | `git status` shows the file. If you did not mean to change it: `git restore <file>`. If you did: commit it first |
| `git push` is rejected ("fetch first") | The partner pushed first: `git pull`, then `git push` |
| A merge conflict | `git status` lists the files. Open each, keep the right lines, and remove the `<<<<<<<`, `=======` and `>>>>>>>` markers. Then `git add <file>` and `git commit`. If unsure, `git merge --abort` returns to before the pull |

### 15.6 Making the public copy

| Problem | Cause and fix |
|---|---|
| "git-filter-repo is not installed" | `.venv\Scripts\python -m pip install git-filter-repo` |
| "... already exists. Use --replace" | A copy is already there. Add `--replace` to make it again |
| "... was not made by this script" | The folder exists but is not one of the script's copies. The script will not delete it: choose another folder name, or move that folder away yourself |
| "No listing numbers read from data/listings/" | You ran it in the public copy, or the listing CSVs are missing. Run it in the team copy |
| "Only N GeoTIFFs in data/raw/gee/" or "data/processed/ is missing" | The data files are not on this laptop (section 3.3) |
| ".gitignore changed and no longer has the block ..." | Someone edited `.gitignore`. Update `PUBLIC_GITIGNORE_CHANGES` in the script to match the new text |
| "The privacy check found problems ... do NOT publish this copy" | The list above it names each file and what was found. Remove it from the team copy (or add the path to `PRIVATE_PATHS` in `check_public.py` if a whole file is private), commit, and make the copy again with `--replace` |
| "... MB is over GitHub's 100 MB file limit" | A data file grew too big for GitHub. Do not push. Ask for help: the file must be split or made smaller |
| `Please tell me who you are` when committing | Set your identity once: `git config --global user.name "<name>"` and `git config --global user.email "<GitHub e-mail or no-reply address>"` |
| `PermissionError` while deleting the old copy | A program has a file of the copy open (Explorer preview, VS Code, a running app). Close it and run again |

### 15.7 GitHub

| Problem | Cause and fix |
|---|---|
| `gh` is not recognised | Install the GitHub CLI (<https://cli.github.com>), open a new PowerShell, `gh auth login`. Or use the website (section 12.1) |
| `GraphQL: Name already exists on this account` | A repository with that name exists. Pick another name, or delete the old one on github.com if it is yours and empty |
| `git push` fails with `RPC failed`, `HTTP 500`, `early EOF` or `the remote end hung up unexpectedly` | The large push was cut off. Run `git config http.postBuffer 524288000`, then push again. On a weak connection, retry on a better network |
| `remote: error: File ... is 1xx MB; this exceeds GitHub's file size limit` | A file over 100 MB got in. The copy script should have stopped. Make the copy again and read its size report |
| `warning: File ... is 5x MB; this is larger than GitHub's recommended maximum` | Only a warning. The push succeeded |

### 15.8 Hugging Face Space

| Problem | Cause and fix |
|---|---|
| `hf` is not recognised | Use the full path `..\CME434-GIS\.venv\Scripts\hf`, after `pip install huggingface_hub` (section 13.1) |
| `401 Unauthorized` or `403 Forbidden` on create or upload | Not signed in, or the token is *Read* only. Make a **Write** token and run `hf auth login` again |
| The Space shows **Build error** | `hf spaces logs <user>/<space> --build` shows the failing line. A `pip` error there usually means a package version has no Linux build. The last lines name the package |
| The Space shows **Runtime error** | `hf spaces logs <user>/<space>` shows the Python error. Run the same container locally (section 13.6) to reproduce it |
| The Space stays on *Starting* and then fails ("health check" / "timeout") | The app is not listening on port 7860. Check that `app_port: 7860` is in the Space's README header and that the README is the one from `deploy/huggingface/` (section 13.3) |
| The Space page shows the GitHub README text and no app, or "Missing configuration in README" | The Space README was overwritten by the repository README. Run the second upload command of 13.3 again |
| File upload on **Data & model** fails with `403` | The Dockerfile's `--server.enableXsrfProtection=false` is missing. Use the Dockerfile from the repository |
| The Testing page appears online | `CME434_PUBLIC` is not set in the container. Use the Dockerfile from the repository |
| "No trained model yet" online | The data folders were not uploaded. Upload from the **public copy** (it has the data), not from the team copy |
| The Space is slow to open | It was asleep (section 13.5). Wait a minute or two |

### 15.9 Zenodo

| Problem | Cause and fix |
|---|---|
| The repository is not in Zenodo's list | Click **Sync now**. Zenodo only sees **public** repositories. If the repository belongs to an organisation, its owner may need to approve Zenodo's access |
| No DOI appeared after the release | The switch was off when the release was made. Switch it on, then make a new release (for example `v1.0.1`). Zenodo does not pick up older releases |
| The Zenodo record shows an error, or the archive failed | Very large repositories can fail to archive. Check the record's page and the e-mail from Zenodo. If it failed, upload by hand: on zenodo.org, *New upload*, type *Software*, add the release's source zip (from the GitHub release page), fill in the metadata of `.zenodo.json`, and publish |
| Wrong author or title on the record | Within 30 days you can delete the record, or edit its metadata (*Edit* on the record page). Fix `.zenodo.json` for the next release too. Files and the DOI cannot be changed |

---

## 16. Command summary

| Task | Command |
|---|---|
| Install packages | `.venv\Scripts\python -m pip install -r requirements.txt` |
| Web app | `.venv\Scripts\python -m streamlit run app/app.py` |
| Collection form (team copy only) | `.venv\Scripts\python -m streamlit run collector/app.py` |
| All tests | `.venv\Scripts\python -m pytest -q` |
| Check the listings | `.venv\Scripts\python scripts/check_listings.py` |
| Alternative models | `.venv\Scripts\python scripts/train_alternatives.py` |
| Report PDF | `.venv\Scripts\python scripts/build_report.py` |
| Guide PDF | `guide_analysis.py`, `guide_figures.py`, `build_guide.py` (in that order) |
| Privacy check | `.venv\Scripts\python scripts/check_public.py <folder> --history` |
| Public copy | `.venv\Scripts\python scripts/make_public_copy.py ..\cme434-public [--replace]` |
| Data zip (team) | `tar.exe -a -c -f CME434_app_data.zip data/processed models data/raw/gee` |
| Hugging Face sign-in | `.venv\Scripts\hf auth login` |
| Hugging Face upload | section 13.3 |
| Space logs | `.venv\Scripts\hf spaces logs <user>/<space> [--build]` |
| Docker test | `docker build -t cme434-app .` then `docker run --rm -p 7860:7860 cme434-app` |
| GitHub release (DOI) | `gh release create v1.0.0 --title "..." --notes "..."` |
