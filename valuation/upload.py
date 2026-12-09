"""Upload of new listings and feature data (brief: "CSV or GeoJSON, following a template, with column and
coordinate validation and clear error messages"), without Streamlit so it can be unit-tested.

* `read_table`: the uploaded bytes (CSV or GeoJSON points) -> a table with template column names.
* `validate_listings`: every row checked; rows with an error are left out, rows with a warning are kept.
  Each problem names the row, the column and what to do ("Row 7, latitude: 3.67 is outside Manavgat ...").
* `validate_features`: new parks, stations, schools, hospitals, hotels (points) and main roads (lines) as
  GeoJSON -> scenario.NewFeature objects, which the retrain adds to the OpenStreetMap distance layers.

Row numbers count data rows from 1 (the header of a CSV is not a row; in a GeoJSON, feature 1 is row 1).
Unlike the collection form (listings.validate), an upload never carries İlan No, URL or other private details:
such columns are dropped as soon as the file is read.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from valuation.listings import UNIT_PRICE_SANE_RANGE, parse_tr_number
from valuation.modelling import SMALL_SHARE_M2
from valuation.scenario import FEATURE_TYPES, NewFeature
from valuation.terms import CATEGORIES, categorize

# ----------------------------------------------------------------------------- templates
# column -> (required, meaning, example). The order is the template's column order.
LISTING_COLUMNS: dict[str, tuple[bool, str, object]] = {
    "latitude": (True, "WGS 84 latitude of the parcel (map pin), decimal degrees", 36.7745),
    "longitude": (True, "WGS 84 longitude of the parcel (map pin), decimal degrees", 31.4402),
    "price_tl": (True, "Asking price in TL (Fiyat), above zero", 2500000),
    "area_m2": (True, "Parcel area in m² (m²), above zero", 1200),
    "zoning": (True, "Zoning (İmar Durumu): site wording or English category, e.g. Tarla or Agricultural Field",
               "Tarla"),
    "listing_date": (True, "Listing date (İlan Tarihi), YYYY-MM-DD or DD.MM.YYYY", "2026-12-01"),
    "far": (False, "Floor area ratio (Kaks / Emsal), e.g. 0.30; empty if not given", ""),
    "max_height_m": (False, "Height limit in metres (Gabari); empty if not given", ""),
    "title_deed": (False, "Title deed (Tapu Durumu), e.g. Müstakil Tapulu or Hisseli Tapu", "Müstakil Tapulu"),
    "listed_by": (False, "Listed by (Kimden), e.g. Sahibinden or Emlak Ofisinden", "Sahibinden"),
    "neighbourhood": (False, "Mahalle or village name (for your reference only)", "Sarılar"),
}
REQUIRED = [c for c, (req, _, _) in LISTING_COLUMNS.items() if req]
# Other spellings accepted in an upload -> template name (column names are compared in lower case)
COLUMN_ALIASES = {
    "lat": "latitude", "enlem": "latitude", "lon": "longitude", "lng": "longitude", "long": "longitude",
    "boylam": "longitude", "price": "price_tl", "fiyat": "price_tl", "area": "area_m2", "m2": "area_m2",
    "m²": "area_m2", "imar": "zoning", "imar_durumu": "zoning", "zoning_site": "zoning", "date": "listing_date",
    "ilan_tarihi": "listing_date", "emsal": "far", "kaks": "far", "gabari": "max_height_m",
    "tapu": "title_deed", "title_deed_site": "title_deed", "kimden": "listed_by", "listed_by_site": "listed_by",
    "mahalle": "neighbourhood",
}
# Columns that would carry private details: dropped on upload, never kept (docs/PLAN.md, Privacy)
PRIVATE_UPLOAD_COLUMNS = {"ilan_no", "url", "block_no", "parcel_no", "notes", "collector", "phone", "seller"}

MAX_ROWS = 500       # each uploaded listing needs its own location features (about 0.3 s): keep a request short
MAX_FEATURES = 200
MANAVGAT_BOX = (36.55, 37.45, 31.05, 31.95)  # (lat min, lat max, lon min, lon max), a little wider than the district
OLDEST_LISTING_DAYS = 365  # older listings are kept with a warning: their asking price may be out of date

# Feature data: what the "type" property may say -> scenario.FEATURE_TYPES key
FEATURE_ALIASES = {
    "park": "Park", "garden": "Park", "bus stop": "Bus / metro station", "bus station": "Bus / metro station",
    "station": "Bus / metro station", "metro": "Bus / metro station", "metro station": "Bus / metro station",
    "school": "School", "hospital": "Hospital / clinic", "clinic": "Hospital / clinic", "hotel": "Hotel / resort",
    "resort": "Hotel / resort", "road": "Main road",
}


def listings_template_csv() -> bytes:
    """Header + one example row, UTF-8 with BOM so Excel shows Turkish letters."""
    row = {c: ex for c, (_, _, ex) in LISTING_COLUMNS.items()}
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8-sig")


def listings_template_geojson() -> bytes:
    props = {c: ex for c, (_, _, ex) in LISTING_COLUMNS.items() if c not in ("latitude", "longitude")}
    lat, lon = LISTING_COLUMNS["latitude"][2], LISTING_COLUMNS["longitude"][2]
    fc = {"type": "FeatureCollection",
          "features": [{"type": "Feature", "properties": props,
                        "geometry": {"type": "Point", "coordinates": [lon, lat]}}]}
    return json.dumps(fc, ensure_ascii=False, indent=2).encode("utf-8")


def features_template_geojson() -> bytes:
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"type": "Park", "name": "New park"},
         "geometry": {"type": "Point", "coordinates": [31.4402, 36.7745]}},
        {"type": "Feature", "properties": {"type": "Bus / metro station", "name": "New station"},
         "geometry": {"type": "Point", "coordinates": [31.4602, 36.7845]}},
        {"type": "Feature", "properties": {"type": "Main road", "name": "New road"},
         "geometry": {"type": "LineString", "coordinates": [[31.40, 36.80], [31.45, 36.82]]}},
    ]}
    return json.dumps(fc, ensure_ascii=False, indent=2).encode("utf-8")


def column_guide() -> pd.DataFrame:
    return pd.DataFrame([{"Column": c, "Required": "yes" if req else "no", "What to enter": meaning,
                          "Example": str(ex)} for c, (req, meaning, ex) in LISTING_COLUMNS.items()])


# ----------------------------------------------------------------------------- result types
@dataclass(frozen=True)
class Issue:
    row: int | None       # 1-based data row, None for the whole file
    column: str
    message: str
    level: str = "error"  # "error": the row is left out; "warning": the row is kept

    def text(self) -> str:
        where = f"Row {self.row}" if self.row is not None else "File"
        return f"{where}, {self.column}: {self.message}" if self.column else f"{where}: {self.message}"


def issue_table(issues: list[Issue]) -> pd.DataFrame:
    return pd.DataFrame([{"Row": i.row, "Column": i.column or "–", "Level": i.level.capitalize(),
                          "Problem": i.message} for i in issues], columns=["Row", "Column", "Level", "Problem"])


@dataclass
class Checked:
    rows: pd.DataFrame                       # accepted rows: template columns, numbers parsed, model categories
    issues: list[Issue] = field(default_factory=list)
    n_read: int = 0

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def n_rejected(self) -> int:
        return len({i.row for i in self.errors})


class UploadError(ValueError):
    """The file as a whole cannot be used (wrong format, missing columns ...)."""


# ----------------------------------------------------------------------------- reading
def _text(data: bytes) -> str:
    """UTF-8 (with or without BOM), else Windows-1254: Turkish Excel saves "CSV" in that code page."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1254", errors="replace")


def _crs_is_wgs84(fc: dict) -> bool:
    name = str(((fc.get("crs") or {}).get("properties") or {}).get("name", "")).upper()
    return not name or "4326" in name or "CRS84" in name


def _feature_collection(data: bytes, filename: str) -> dict:
    try:
        fc = json.loads(_text(data))
    except json.JSONDecodeError as e:
        raise UploadError(f"{filename} is not valid GeoJSON ({e}). Start from the GeoJSON template.") from e
    if not isinstance(fc, dict) or fc.get("type") != "FeatureCollection" or not isinstance(fc.get("features"), list):
        raise UploadError(f"{filename} must be a GeoJSON FeatureCollection.")
    if not _crs_is_wgs84(fc):
        raise UploadError(f"{filename} is not in WGS 84 (EPSG:4326). Export it as WGS 84 longitude / latitude.")
    return fc


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    """CSV or GeoJSON (points) -> DataFrame with template column names where recognised."""
    name = filename.lower()
    if name.endswith((".geojson", ".json")):
        rows = []
        for f in _feature_collection(data, filename)["features"]:
            f = f if isinstance(f, dict) else {}
            props = dict(f.get("properties") or {})
            geom = f.get("geometry") or {}
            coords = geom.get("coordinates") if geom.get("type") == "Point" else None
            ok = isinstance(coords, list) and len(coords) >= 2
            props["longitude"], props["latitude"] = (coords[0], coords[1]) if ok else ("", "")
            props["_geometry"] = geom.get("type") or "none"
            rows.append(props)
        df = pd.DataFrame(rows)
    elif name.endswith((".csv", ".txt")):
        text = _text(data)
        first = text.splitlines()[0] if text.strip() else ""
        sep = max([",", ";", "	"], key=first.count)  # Turkish Excel saves CSV with ;, some tools with tabs
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            raise UploadError(f"{filename} could not be read as CSV ({e}). Start from the CSV template.") from e
    else:
        raise UploadError(f"{filename}: upload a .csv or .geojson file.")
    if len(df) > MAX_ROWS:
        raise UploadError(f"{filename} has {len(df):,} rows; upload at most {MAX_ROWS} at a time (each new listing "
                          "needs its own location features).")
    df.columns = [COLUMN_ALIASES.get(str(c).strip().lower(), str(c).strip().lower()) for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    return df.drop(columns=[c for c in df.columns if c in PRIVATE_UPLOAD_COLUMNS])


# ----------------------------------------------------------------------------- listings
def _date(v) -> date | None:
    s = str(v or "").strip()
    if len(s) > 10 and s[:4].isdigit() and s[10] in "T ":  # "2026-12-01T00:00:00" from GIS / Excel exports
        s = s[:10]
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y"):
        try:
            return pd.to_datetime(s, format=fmt).date()
        except (ValueError, TypeError):
            continue
    return None


def _empty(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == ""


def _inside(boundary, lon: float, lat: float) -> bool:
    import shapely

    return bool(boundary.covers(shapely.Point(lon, lat)))


ACCEPTED_COLUMNS = ["row", "latitude", "longitude", "price_tl", "area_m2", "unit_tl_m2", "zoning", "listing_date",
                    "far", "max_height_m", "title_deed", "listed_by", "neighbourhood"]


def validate_listings(df: pd.DataFrame, boundary=None, today: date | None = None,
                      existing: pd.DataFrame | None = None, known_zonings=None) -> Checked:
    """Check every row of an uploaded listings table.

    `boundary`: the district polygon (WGS84 shapely) for the "inside Manavgat" check; `existing`: listings already
    in the dataset (latitude, longitude, price_tl, area_m2) to catch re-uploads; `known_zonings`: the zonings the
    model was trained on (others are accepted with a warning: the model has no price level for them yet).
    """
    today = today or date.today()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise UploadError("Missing column(s): " + ", ".join(missing) + ". The template lists every column; "
                          "Turkish names (enlem, boylam, fiyat, imar, ilan_tarihi) also work.")
    if df.empty:
        raise UploadError("The file has no rows.")

    issues: list[Issue] = []
    out = []
    seen: dict[tuple, int] = {}
    old_keys = set()
    if existing is not None and len(existing):
        cols = existing[["latitude", "longitude", "price_tl", "area_m2"]].apply(pd.to_numeric, errors="coerce")
        old_keys = {(round(a, 5), round(o, 5), round(p), round(m)) for a, o, p, m in cols.dropna().to_numpy()}
    known = set(known_zonings or [])
    lat0, lat1, lon0, lon1 = MANAVGAT_BOX

    for i, r in enumerate(df.to_dict("records"), start=1):
        n_before = len(issues)

        def err(col, msg, i=i):
            issues.append(Issue(i, col, msg))

        def warn(col, msg, i=i):
            issues.append(Issue(i, col, msg, "warning"))

        def failed(n_before=n_before) -> bool:
            return any(x.level == "error" for x in issues[n_before:])

        geom = r.get("_geometry")
        if geom is not None and geom != "Point":
            err("geometry", f"is {'missing' if geom == 'none' else 'a ' + str(geom)}; each listing must be a Point "
                            "(the parcel's map pin).")
            continue
        for col in REQUIRED:
            if _empty(r.get(col)):
                err(col, "is empty; it is required.")
        if failed():
            continue

        lat = parse_tr_number(r["latitude"], decimal=True)
        lon = parse_tr_number(r["longitude"], decimal=True)
        if lat is None or lon is None:
            err("latitude" if lat is None else "longitude", "is not a number. Use decimal degrees, e.g. 36.7745.")
        elif not (-90 <= lat <= 90 and -180 <= lon <= 180):
            err("latitude", f"{lat:g}, {lon:g} is not WGS 84 latitude / longitude (metres of a projected system?). "
                            "Use decimal degrees.")
        elif lat0 <= lon <= lat1 and lon0 <= lat <= lon1:
            err("latitude", f"{lat:g} and longitude {lon:g} look swapped: Manavgat lies at latitude 36.6 to 37.4, "
                            "longitude 31.1 to 31.9.")
        elif not (lat0 <= lat <= lat1 and lon0 <= lon <= lon1) or (boundary is not None
                                                                   and not _inside(boundary, lon, lat)):
            err("latitude", f"{lat:g}, {lon:g} is outside Manavgat district. Check the map pin (the model only "
                            "values land inside the district).")

        price, area = parse_tr_number(r["price_tl"]), parse_tr_number(r["area_m2"])
        if price is None or price <= 0:
            err("price_tl", f"'{r['price_tl']}' is not a price above zero (e.g. 2500000 or 2.500.000).")
        if area is None or area <= 0:
            err("area_m2", f"'{r['area_m2']}' is not an area above zero (e.g. 1200).")

        zoning = categorize("zoning", r["zoning"])
        if zoning is None:
            err("zoning", f"'{r['zoning']}' is not a known zoning. Use one of: " + ", ".join(CATEGORIES["zoning"])
                          + " (or the Turkish site wording, e.g. Tarla, Konut).")
        elif known and zoning not in known:
            warn("zoning", f"{zoning}: no training listing has this zoning, so the model has no price level for it.")

        listed = _date(r["listing_date"])
        if listed is None:
            err("listing_date", f"'{r['listing_date']}' is not a date. Use YYYY-MM-DD or DD.MM.YYYY.")
        elif listed > today:
            err("listing_date", f"{listed:%d.%m.%Y} is in the future.")
        elif (today - listed).days > OLDEST_LISTING_DAYS:
            warn("listing_date", f"{listed:%d.%m.%Y} is more than a year ago; the asking price may be out of date.")

        far = height = None
        if not _empty(r.get("far")):
            far = parse_tr_number(r["far"], decimal=True)
            if far is None or not 0 < far <= 10:
                err("far", f"'{r['far']}' is not a floor area ratio (a number such as 0.30 or 1.5).")
            elif not 0.05 <= far <= 3:
                warn("far", f"{far:g} is unusual (floor area ratios are usually 0.05 to 3); check the value.")
        if not _empty(r.get("max_height_m")):
            height = parse_tr_number(r["max_height_m"], decimal=True)
            if height is None or not 0 < height <= 200:
                err("max_height_m", f"'{r['max_height_m']}' is not a height in metres (e.g. 9.5).")
            elif height > 60:
                warn("max_height_m", f"{height:g} m is unusual (gabari is usually 3 to 60 m); check the value.")
        title = categorize("title_deed", r.get("title_deed")) if not _empty(r.get("title_deed")) else None
        if title is None and not _empty(r.get("title_deed")):
            warn("title_deed", f"'{r['title_deed']}' is not a known title deed; treated as not given.")
        listed_by = categorize("listed_by", r.get("listed_by")) if not _empty(r.get("listed_by")) else None
        if listed_by is None and not _empty(r.get("listed_by")):
            warn("listed_by", f"'{r['listed_by']}' is not known; treated as not given.")
        if failed():
            continue

        unit = price / area
        if title == "Shared Title" and area < SMALL_SHARE_M2:
            warn("area_m2", f"a shared title of {area:,.0f} m² is a share of a bigger parcel; like the collected "
                            f"ones under {SMALL_SHARE_M2:,.0f} m², it is shown but not used for training.")
        lo, hi = UNIT_PRICE_SANE_RANGE
        if not lo <= unit <= hi:
            warn("price_tl", f"{unit:,.0f} TL/m² is unusual (listings range {lo:,.0f} to {hi:,.0f}); check price "
                             "and area.")
        key = (round(lat, 5), round(lon, 5), round(price), round(area))
        if key in old_keys:
            err("", "this listing is already in the dataset (same location, price and area).")
            continue
        if key in seen:
            err("", f"repeats row {seen[key]} (same location, price and area).")
            continue
        seen[key] = i
        out.append({"row": i, "latitude": lat, "longitude": lon, "price_tl": price, "area_m2": area,
                    "unit_tl_m2": round(unit, 2), "zoning": zoning, "listing_date": listed.isoformat(),
                    "far": far, "max_height_m": height, "title_deed": title, "listed_by": listed_by,
                    "neighbourhood": str(r.get("neighbourhood") or "").strip()})
    return Checked(rows=pd.DataFrame(out, columns=ACCEPTED_COLUMNS), issues=issues, n_read=len(df))


# ----------------------------------------------------------------------------- feature data
@dataclass
class CheckedFeatures:
    features: list[NewFeature]
    issues: list[Issue] = field(default_factory=list)
    n_read: int = 0


def validate_features(data: bytes, filename: str, boundary=None) -> CheckedFeatures:
    """GeoJSON of new features: each needs a `type` property (Park, Bus / metro station, School, Hospital / clinic,
    Hotel / resort, Main road) and a Point (a LineString for a main road) in WGS 84 inside or touching Manavgat."""
    if not filename.lower().endswith((".geojson", ".json")):
        raise UploadError(f"{filename}: feature data must be a .geojson file (points and road lines).")
    fc = _feature_collection(data, filename)
    if not fc["features"]:
        raise UploadError(f"{filename} has no features.")
    if len(fc["features"]) > MAX_FEATURES:
        raise UploadError(f"{filename} has {len(fc['features']):,} features; upload at most {MAX_FEATURES}.")

    import shapely

    out, issues = [], []
    lat0, lat1, lon0, lon1 = MANAVGAT_BOX
    for i, f in enumerate(fc["features"], start=1):
        f = f if isinstance(f, dict) else {}
        props = {str(k).strip().lower(): v for k, v in (f.get("properties") or {}).items()}
        geom = f.get("geometry") or {}
        raw = str(props.get("type") or props.get("layer") or "").strip()
        kind = next((k for k in FEATURE_TYPES if k.lower() == raw.lower()), FEATURE_ALIASES.get(raw.lower()))
        if kind is None:
            issues.append(Issue(i, "type", f"'{raw}' is not a feature type. Use one of: {', '.join(FEATURE_TYPES)}."))
            continue
        want, gtype = FEATURE_TYPES[kind][1], geom.get("type")
        if gtype in ("MultiPoint", "MultiLineString"):  # one feature per part
            parts = geom.get("coordinates") or []
            gtype = gtype.removeprefix("Multi")
            if want == ("point" if gtype == "Point" else "line") and parts:
                sub = [{"type": "Feature", "properties": {"type": kind},
                        "geometry": {"type": gtype, "coordinates": c}} for c in parts]
                more = validate_features(json.dumps({"type": "FeatureCollection", "features": sub}).encode(),
                                         filename, boundary)
                out.extend(more.features)
                issues.extend(Issue(i, x.column, f"part {x.row}: {x.message}") for x in more.issues)
                continue
        if (want == "point") != (gtype == "Point") or (want == "line" and gtype != "LineString"):
            issues.append(Issue(i, "geometry", f"a {kind.lower()} must be a {'Point' if want == 'point' else 'LineString'}"
                                               f", not {gtype or 'missing'}."))
            continue
        coords = geom.get("coordinates") or []
        try:
            lonlat = [(float(c[0]), float(c[1])) for c in ([coords] if gtype == "Point" else coords)]
        except (TypeError, ValueError, IndexError):
            issues.append(Issue(i, "geometry", "has coordinates that are not numbers."))
            continue
        if want == "line" and len(lonlat) < 2:
            issues.append(Issue(i, "geometry", "a road needs at least two points."))
            continue
        if any(not (lat0 <= la <= lat1 and lon0 <= lo <= lon1) for lo, la in lonlat):
            issues.append(Issue(i, "geometry", "is outside Manavgat or not in WGS 84 longitude / latitude."))
            continue
        shape = shapely.Point(lonlat[0]) if want == "point" else shapely.LineString(lonlat)
        if boundary is not None and not boundary.intersects(shape):
            issues.append(Issue(i, "geometry", "is outside Manavgat district."))
            continue
        out.append(NewFeature(kind, [(la, lo) for lo, la in lonlat]))
    return CheckedFeatures(out, issues, len(fc["features"]))
