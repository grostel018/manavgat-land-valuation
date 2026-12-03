"""Listing schema, parsing helpers and validation for manually collected land-for-sale listings.

Project language is English. Zoning, title deed and "listed by" are saved exactly as the listing words them
(Turkish or English site), in the *_site columns; valuation/terms.py groups that wording into English model
categories when the dataset is built. So collectors never have to force a term into a list.

Privacy rule from the brief: there are NO seller name / phone fields. `url` and `ilan_no` are private
and must never be published (see `PUBLIC_COLUMNS`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date

from valuation.terms import SHARED_TITLE, categorize, fold  # noqa: F401  (SHARED_TITLE re-exported)

SOURCE_OPTIONS = ["sahibinden", "hepsiemlak", "emlakjet", "other"]
PRECISION_OPTIONS = ["exact", "approximate"]
SITE_FIELDS = {"zoning_site": "zoning", "title_deed_site": "title_deed", "listed_by_site": "listed_by"}


COLUMNS = [
    "ilan_no",  # listing number, name fixed by the brief
    "listing_date",
    "url",
    "source",
    "price_tl",
    "area_m2",
    "unit_tl_m2",  # label of the models, name fixed by the brief
    "zoning_site",  # imar durumu, exactly as on the listing
    "far",  # floor area ratio, kaks / emsal
    "max_height_m",  # gabari
    "title_deed_site",  # tapu durumu, exactly as on the listing
    "shared_title",
    "listed_by_site",  # kimden (agency / owner / ...), never the person's name
    "neighbourhood",  # mahalle
    "block_no",  # ada no (land registry block)
    "parcel_no",  # parsel no
    "latitude",
    "longitude",
    "location_precision",
    "collector",
    "collected_on",
    "notes",
]
# Block/parcel identify the exact property in the land registry, so they stay private like the URL.
PRIVATE_COLUMNS = ["ilan_no", "url", "notes", "collector", "block_no", "parcel_no"]
PUBLIC_COLUMNS = [c for c in COLUMNS if c not in PRIVATE_COLUMNS]

# Generous fallback box around Manavgat district, used only if the boundary file is missing.
MANAVGAT_BBOX = (31.10, 36.60, 31.90, 37.40)  # (min_lon, min_lat, max_lon, max_lat)

UNIT_PRICE_SANE_RANGE = (50.0, 250_000.0)  # TL/m²; outside means "double-check", not an error
DUPLICATE_RADIUS_M = 30.0

_UNIT_WORDS = re.compile(r"m\s*[²2]|metrekare|metre kare|sqm")
_EMPTY_WORDS = {"", "-", "belirtilmemiş", "belirtilmemis", "not specified", "none", "nan"}


def parse_tr_number(text: object, decimal: bool = False) -> float | None:
    """Parse a number as written on Turkish listing pages.

    "26.725.000 TL" -> 26725000, "6.500 m²" -> 6500, "1.250,50" -> 1250.5, "0,30" -> 0.3.
    Unit words ("m2", "m²", "metrekare") are ignored. With ``decimal=True`` "%30" -> 0.3, and a single dot is always a decimal point ("0.30" -> 0.3, "1.25" -> 1.25),
    which suits floor area ratio and max height. Returns None for empty / "not specified".
    """
    if text is None:
        return None
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return float(text) if math.isfinite(text) else None
    s = str(text).strip().lower()
    if s in _EMPTY_WORDS:
        return None
    percent = "%" in s
    s = _UNIT_WORDS.sub("", s)  # "6.500 m2": the 2 of m2 is not part of the number
    s = re.sub(r"[^\d.,\-]", "", s)
    if not re.search(r"\d", s):
        return None
    if "." in s and "," in s:
        # Turkish style: dot = thousands, comma = decimal
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", "") if s.count(",") > 1 else s.replace(",", ".")
    elif "." in s:
        if s.count(".") > 1:
            s = s.replace(".", "")
        elif not decimal and re.fullmatch(r"-?\d{1,3}\.\d{3}", s):
            s = s.replace(".", "")
    try:
        value = float(s)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value / 100 if (percent and decimal) else value  # floor area ratio "%30" -> 0.3


_LATLON_PATTERNS = [
    re.compile(r"!3d(-?\d+\.\d+)!4d(-?\d+\.\d+)"),  # Google Maps place URL (exact pin)
    re.compile(r"@(-?\d+\.\d+),(-?\d+\.\d+)"),  # Google Maps view URL
    # links of an embedded map ("Google Haritalar'da aç", directions): ?ll=, ?q=, ?center=, ?daddr=, ?query=
    re.compile(r"[?&](?:ll|q|center|daddr|destination|query|sll)=(-?\d+\.\d+)(?:,|%2C)\s*(-?\d+\.\d+)",
               re.IGNORECASE),
    re.compile(r"(?<![\d.])(-?\d{1,2}\.\d+)\s*[,;:\s]\s*(-?\d{1,3}\.\d+)(?![\d.])"),  # "36.78, 31.44" or TKGM's "36.7861 : 31.4120"
]


_LATLON_COMMA_DECIMALS = re.compile(r"(?<![\d,])(-?\d{1,2}),(\d+)\s*[,;\s]\s*(-?\d{1,3}),(\d+)(?![\d,])")  # "36,78 31,44"


def parse_latlon(text: str | None) -> tuple[float, float] | None:
    """Return (lat, lon) from "36.78, 31.44", "36,78 31,44" or a Google Maps link, else None."""
    if not text:
        return None
    if "." not in text:
        m = _LATLON_COMMA_DECIMALS.search(text)
        if m:
            text = f"{m.group(1)}.{m.group(2)}, {m.group(3)}.{m.group(4)}"
    for pattern in _LATLON_PATTERNS:
        m = pattern.search(text)
        if m:
            lat, lon = float(m.group(1)), float(m.group(2))
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return lat, lon
    return None


def ilan_no_from_url(url: str | None) -> str | None:
    """Pull the listing number out of a sahibinden-style URL ("...-1234567890/detay")."""
    if not url:
        return None
    m = re.search(r"(\d{8,12})(?:/detay)?/?(?:[?#].*)?$", url.strip())
    return m.group(1) if m else None


def unit_price(price_tl: float | None, area_m2: float | None) -> float | None:
    if not price_tl or not area_m2 or area_m2 <= 0:
        return None
    return round(price_tl / area_m2, 2)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _parcel_key(r: dict) -> tuple | None:
    """(neighbourhood, block, parcel) when block and parcel are both given; parcels repeat across neighbourhoods."""
    block, parcel = str(r.get("block_no") or "").strip(), str(r.get("parcel_no") or "").strip()
    if not (block and parcel):
        return None
    return str(r.get("neighbourhood") or "").strip().casefold(), block, parcel


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # information only, never blocks saving

    @property
    def ok(self) -> bool:
        return not self.errors


def validate(record: dict, existing: list[dict], boundary=None, today: date | None = None,
             editing: str | None = None, collector: str | None = None) -> ValidationResult:
    """Check one listing record before saving.

    ``existing``: rows already saved (by both collectors). ``boundary``: a shapely geometry of the
    district in EPSG:4326, or None to fall back to MANAVGAT_BBOX (with a warning). ``editing``: listing
    number of the saved entry being edited, which is left out of the duplicate checks (only the editing
    ``collector``'s own row when given, so a partner's copy of the same listing is still reported).
    Errors block saving; warnings ask the collector to double-check; notes are information only.
    A listing may be saved without a location ("locate later"); it is then listed under "Needs location".
    """
    res = ValidationResult()
    today = today or date.today()
    if editing:
        existing = [r for r in existing if not (str(r.get("ilan_no") or "").strip() == str(editing).strip()
                                                and (collector is None or r.get("collector") == collector))]

    ilan_no = str(record.get("ilan_no") or "").strip()
    if not ilan_no:
        res.errors.append("Listing number is required.")
    elif not ilan_no.isdigit():
        res.errors.append("Listing number must contain digits only.")
    elif any(str(r.get("ilan_no") or "").strip() == ilan_no for r in existing):
        who = next(r.get("collector") for r in existing if str(r.get("ilan_no") or "").strip() == ilan_no)
        res.errors.append(f"Listing {ilan_no} is already saved (by {who}).")

    url = str(record.get("url") or "").strip()
    if not re.match(r"https?://\S+$", url):
        res.errors.append("URL is required (it is the reference for every listing).")
    elif ilan_no and ilan_no not in url and record.get("source") == "sahibinden":
        res.warnings.append("The URL does not contain the listing number. Check that they belong to the same listing.")

    listing_date = record.get("listing_date")
    if not listing_date:
        res.errors.append("Listing date is required.")
    elif listing_date > today:
        res.errors.append("Listing date cannot be in the future.")
    elif (today - listing_date).days > 180:
        res.warnings.append(f"Listing date {listing_date:%d.%m.%Y} is more than 6 months ago. Check the month "
                            "(e.g. 01.01 typed instead of 01.12).")

    price, area = record.get("price_tl"), record.get("area_m2")
    if not price or price <= 0:
        res.errors.append("Price (TL) must be a positive number.")
    if not area or area <= 0:
        res.errors.append("Area (m²) must be a positive number.")
    up = unit_price(price, area)
    if up is not None and not (UNIT_PRICE_SANE_RANGE[0] <= up <= UNIT_PRICE_SANE_RANGE[1]):
        res.warnings.append(f"Unit price {up:,.0f} TL/m² looks unusual. Check the price and area for typos.")

    for col, label in (("zoning_site", "Zoning"), ("title_deed_site", "Title deed"), ("listed_by_site", "Listed by")):
        wording = str(record.get(col) or "").strip()
        if not wording:
            res.errors.append(f"{label} is required (type it exactly as on the listing if it is not suggested).")
        elif categorize(SITE_FIELDS[col], wording) is None:
            res.notes.append(f"{label} '{wording}' is new wording. It is saved as is and grouped after collection.")

    far = record.get("far")
    if far is not None and not (0.05 <= far <= 3):
        res.warnings.append("Floor area ratio is usually between 0.05 and 3. Check the value.")
    height = record.get("max_height_m")
    if height is not None and not (0 < height <= 60):
        res.warnings.append("Max height (gabari) is usually between 3 and 60 m. Check the value.")

    lat, lon = record.get("latitude"), record.get("longitude")
    if (lat is None) != (lon is None):
        res.errors.append("The location has only one coordinate. Set the point again (or clear it).")
    elif lat is None:
        res.notes.append("No location yet: the listing goes on the 'Needs location' list. Add it later with Edit.")
    else:
        if not record.get("location_precision"):
            res.errors.append("Location precision (exact / approximate) is required.")
        if boundary is not None:
            from shapely.geometry import Point

            if not boundary.covers(Point(lon, lat)):
                res.errors.append("The point is outside the Manavgat boundary.")
        else:
            min_lon, min_lat, max_lon, max_lat = MANAVGAT_BBOX
            if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
                res.errors.append("The point is outside the Manavgat area.")
            res.warnings.append("Boundary file is missing, so only a rough box check was done.")
        for r in existing:
            try:
                d = haversine_m(lat, lon, float(r["latitude"]), float(r["longitude"]))
                same_size = bool(area) and abs(float(r["area_m2"]) - area) <= 0.02 * area
            except (KeyError, TypeError, ValueError):
                continue
            if d <= DUPLICATE_RADIUS_M and same_size:
                res.warnings.append(f"Possible duplicate of listing {r.get('ilan_no')} ({d:.0f} m away, same area).")

    for field_name, label in (("block_no", "Block (ada)"), ("parcel_no", "Parcel (parsel)")):
        value = str(record.get(field_name) or "").strip()
        if value and not value.isdigit():
            res.errors.append(f"{label} must contain digits only (leave it blank if not given).")
    parcel_key = _parcel_key(record)
    if parcel_key:
        for r in existing:
            if _parcel_key(r) == parcel_key:
                res.warnings.append(f"Same block/parcel as listing {r.get('ilan_no')} (by {r.get('collector')}). "
                                    "Probably the same land posted twice: check before saving.")
                break

    return res


# ----------------------------------------------------------------------------- quick fill from pasted page text
# The collector selects the listing page themselves (Ctrl+A, Ctrl+C) and pastes it into the form. Nothing contacts
# the website: this only reads text the person copied by hand. Only the fields below are taken; the pasted text
# (which also contains the seller's name and phone) is never stored.
_LABELS = {
    "ilan_no": ["İlan No", "Listing No", "Listing Number"],
    "listing_date": ["İlan Tarihi", "Listing Date"],
    "zoning": ["İmar Durumu", "Zoning Status", "Zoning"],
    "far": ["Kaks (Emsal)", "Land to Building Ratio", "Emsal (KAKS)", "Emsal", "KAKS"],
    "max_height": ["Gabari", "Height Restriction"],
    "title_deed": ["Tapu Durumu", "Land Status", "Title Deed Status"],
    "listed_by": ["Kimden", "From"],
    "block_no": ["Ada No", "Block Number", "Block No"],
    "parcel_no": ["Parsel No", "Parcel Number", "Parcel No"],
    "unit_price_site": ["m² Fiyatı", "m2 Fiyatı", "m² Price", "m2 Price"],
    "area_text": ["Arsa Alanı", "Arsa Alani", "Arsa Büyüklüğü", "Alan"],  # descriptions, e.g. "Arsa Alanı: 1.291 m²"
}
# Descriptions often write block and parcel together: "530 Ada – 14 Parsel", "Ada/Parsel: 530/14", "Ada 530 Parsel 14"
_ADA_PARSEL = [
    re.compile(r"(\d{1,6})\s*Ada\W{0,5}(\d{1,6})\s*Parsel", re.IGNORECASE),
    re.compile(r"Ada\W{0,5}(\d{1,6})\W{0,10}Parsel\W{0,5}(\d{1,6})", re.IGNORECASE),
    re.compile(r"Ada\s*/\s*Parsel\W{0,5}(\d{1,6})\s*/\s*(\d{1,6})", re.IGNORECASE),
]
_LOCATION_LINE = re.compile(r"Antalya\s*/\s*Manavgat\s*/\s*([^/]+)$")
_BREADCRUMB = re.compile(r"Antalya\s+Manavgat\s+Manavgat\s+(\S.*?)\s*$")
_MONTHS = {fold(m): i + 1 for i, m in enumerate(
    ["ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık"])}
_MONTHS.update({m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
     "december"])})



def _norm(s: str) -> str:
    return re.sub(r"\s*\+\s*", " + ", re.sub(r"\s+", " ", s)).strip()


def _field(lines: list[str], labels: list[str]) -> str | None:
    for i, line in enumerate(lines):
        for label in labels:
            if line == label:  # label and value on separate lines
                return next((v for v in lines[i + 1:i + 3] if v), None)
            m = re.match(rf"^{re.escape(label)}(?:\s*[:\t]\s*|\s+)(.+)$", line)
            if m:
                return m.group(1).strip()
    return None


def parse_listing_text(text: str) -> dict:
    """Fields read from a listing page that the collector copied by hand (Turkish or English site).

    Returns {"fields": {...}, "unknown": [...], "warnings": [...]}. Field names match the CSV columns:
    url, ilan_no, listing_date (date), price_tl, area_m2, zoning_site, title_deed_site, listed_by_site, far,
    max_height_m, neighbourhood, block_no, parcel_no. Zoning / title deed / listed by keep the page's exact
    wording; "unknown" lists wording that terms.py cannot group yet (information only).
    Seller name and phone are never read.
    """
    lines = [re.sub(r"\s+", " ", ln.replace("\xa0", " ")).strip() for ln in (text or "").splitlines()]
    lines = [re.sub(r"^[*•\-–·]\s+", "", ln) for ln in lines]  # bullet points in descriptions
    # Some browsers copy links as Markdown "[Side](https://...)": keep the URLs aside, keep only the link text
    link_urls = [u for ln in lines for u in re.findall(r"\]\((https?://[^)\s]+)\)", ln)]
    lines = [re.sub(r"\[([^\]]*)\]\((?:https?://[^)\s]*)\)", r"\1", ln).strip() for ln in lines]
    out: dict = {}
    unknown: list[str] = []
    warnings: list[str] = []

    url = next((m.group(0) for ln in lines if (m := re.match(r"https?://\S+", ln))), None)
    ilan = _field(lines, _LABELS["ilan_no"]) or (ilan_no_from_url(url) if url else None)
    if not url and ilan:  # no pasted address: use this listing's own link from the page (not other listings')
        url = next((u.split("#")[0].split("?")[0] for u in link_urls if "/ilan/" in u and ilan in u), None)
    if url:
        out["url"] = url
    if ilan and re.fullmatch(r"\d{6,12}", ilan.strip()):
        out["ilan_no"] = ilan.strip()

    d = _field(lines, _LABELS["listing_date"])
    m = re.search(r"(\d{1,2})\s+([^\W\d_]+)\s+(\d{4})", d or "")
    if m and fold(m.group(2)) in _MONTHS:
        try:
            out["listing_date"] = date(int(m.group(3)), _MONTHS[fold(m.group(2))], int(m.group(1)))
        except ValueError:
            pass

    # Price: the first "<number> TL" that is not a per-m² price
    for ln in lines:
        pm = re.search(r"(?<![\d.,])(\d{1,3}(?:\.\d{3})+|\d{1,3}(?: \d{3})+|\d+)(?:,\d+)?\s*TL\b(?!\s*/)", ln)
        if pm and "fiyat" not in ln.casefold() and "price" not in ln.casefold():
            price = parse_tr_number(pm.group(0))
            if price:
                out["price_tl"] = price
                break
    for i, ln in enumerate(lines):  # area: a line that is exactly "m²" (+ value), not "m² Fiyatı"
        am = re.match(r"^m\s*[²2](?:\s*[:\t]\s*|\s+)([\d.,]+)$", ln)
        if am or (re.fullmatch(r"m\s*[²2]", ln) and i + 1 < len(lines) and re.fullmatch(r"[\d.,]+", lines[i + 1])):
            out["area_m2"] = parse_tr_number(am.group(1) if am else lines[i + 1])
            break
    if "area_m2" not in out:  # only the description was pasted
        area = parse_tr_number(_field(lines, _LABELS["area_text"]))
        if area:
            out["area_m2"] = area

    for kind in ("zoning", "title_deed", "listed_by"):
        wording = _field(lines, _LABELS[kind])
        if wording:
            out[f"{kind}_site"] = _norm(wording)
            if categorize(kind, wording) is None:
                unknown.append(f"{kind.replace('_', ' ')}: '{_norm(wording)}'")

    far = parse_tr_number(_field(lines, _LABELS["far"]), decimal=True)
    if far is not None:
        out["far"] = far
    height = parse_tr_number(_field(lines, _LABELS["max_height"]), decimal=True)
    if height is not None:
        out["max_height_m"] = height
    for key in ("block_no", "parcel_no"):
        v = _field(lines, _LABELS[key])
        if v and re.fullmatch(r"\d+", v):
            out[key] = v
    if "block_no" not in out or "parcel_no" not in out:
        for ln in lines:
            m = next((m for rx in _ADA_PARSEL if (m := rx.search(ln))), None)
            if m and out.get("block_no", m.group(1)) == m.group(1) and out.get("parcel_no", m.group(2)) == m.group(2):
                out.setdefault("block_no", m.group(1))
                out.setdefault("parcel_no", m.group(2))
                break

    # Neighbourhood: the "Antalya / Manavgat / X" line just above the listing table. Other listings shown on the
    # page (showcase, "similar listings") have their own such lines, so the one closest above "İlan No" wins.
    ilan_line = next((i for i, ln in enumerate(lines)
                      if any(ln == lb or ln.startswith(lb + " ") or ln.startswith(lb + "\t") or ln.startswith(lb + ":")
                             for lb in _LABELS["ilan_no"])), len(lines))
    found = [(i, m.group(1)) for i, ln in enumerate(lines) if (m := _LOCATION_LINE.search(ln))]
    before = [f for f in found if f[0] < ilan_line]
    crumb = next((m.group(1) for ln in lines if (m := _BREADCRUMB.search(ln))), None)
    name = before[-1][1] if before else crumb or (found[0][1] if found else None)
    if name:
        out["neighbourhood"] = re.sub(r"\s+(Mh\.?|Mah\.?|Mahallesi)$", "", name.strip())

    # Location: the listing's own map is a Google map; when it is loaded, the copied page carries its links
    # ("Google Haritalar'da aç", directions...) with the pin's coordinates. Plain map links in the pasted text count too.
    map_links = [u for u in link_urls if "google." in u and "/maps" in u]
    map_links += [m.group(0) for ln in lines for m in re.finditer(r"https?://[^\s)]*google\.[^\s)]*/maps[^\s)]*", ln)]
    for u in map_links:
        ll = parse_latlon(u.replace("%2C", ","))
        if ll and 36.0 < ll[0] < 37.6 and 30.8 < ll[1] < 32.2:  # Manavgat area only (ignores world-view links)
            out["latitude"], out["longitude"] = ll
            break

    site_unit = parse_tr_number(_field(lines, _LABELS["unit_price_site"]))
    calc = unit_price(out.get("price_tl"), out.get("area_m2"))
    if site_unit and calc and abs(calc - site_unit) > 0.02 * site_unit:
        warnings.append(f"Price / area = {calc:,.0f} TL/m², but the page says {site_unit:,.0f} TL/m². "
                        "Check the price and area.")
    return {"fields": out, "unknown": unknown, "warnings": warnings}
