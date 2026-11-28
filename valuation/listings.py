"""Listing schema, parsing helpers and validation for manually collected land-for-sale listings.

Project language is English. Stored values are English; the Turkish term shown on the listing site is
kept only as a display aid in the dropdowns ("Residential (Konut)") so collectors can match the page.

Privacy rule from the brief: there are NO seller name / phone fields. `url` and `ilan_no` are private
and must never be published (see `PUBLIC_COLUMNS`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date

# English value -> Turkish term as shown on the listing site (display aid only).
# Week-1 task: check the Turkish terms against the live site and edit them here (single source of truth).
ZONING = {
    "Residential": "Konut",
    "Commercial": "Ticari",
    "Commercial + Residential": "Ticari + Konut",
    "Tourism": "Turizm",
    "Tourism + Residential": "Turizm + Konut",
    "Tourism + Commercial": "Turizm + Ticari",
    "Villa": "Villa",
    "Mass Housing": "Toplu Konut",
    "Industrial": "Sanayi",
    "Warehouse": "Depo & Antrepo",
    "Agricultural Field": "Tarla",
    "Orchard & Garden": "Bağ & Bahçe",
    "Olive Grove": "Zeytinlik",
    "Greenhouse": "Sera",
    "Mixed Use": "Muhtelif",
    "Education": "Eğitim",
    "Health": "Sağlık",
    "Sports Area": "Spor Alanı",
    "Special Use": "Özel Kullanım",
    "Protected Site": "Sit Alanı",
    "Other": "Diğer",
}
TITLE_DEED = {
    "Separate Title": "Müstakil Tapulu",
    "Shared Title": "Hisseli Tapu",
    "Allocation Title": "Tahsis Tapu",
    "Possession Only": "Zilliyet",
    "No Title Deed": "Tapu Kaydı Yok",
    "Not Specified": "Belirtilmemiş",
}
LISTED_BY = {
    "Real Estate Agency": "Emlak Ofisinden",
    "Owner": "Sahibinden",
    "Construction Company": "İnşaat Firmasından",
    "Bank": "Bankadan",
    "Other": "Diğer",
}
SOURCE_OPTIONS = ["sahibinden", "hepsiemlak", "emlakjet", "other"]
PRECISION_OPTIONS = ["exact", "approximate"]
SHARED_TITLE = "Shared Title"


def display_label(value: str, mapping: dict[str, str]) -> str:
    """'Residential' -> 'Residential (Konut)' for dropdowns."""
    tr = mapping.get(value)
    return f"{value} ({tr})" if tr and tr != value else value


COLUMNS = [
    "ilan_no",  # listing number, name fixed by the brief
    "listing_date",
    "url",
    "source",
    "price_tl",
    "area_m2",
    "unit_tl_m2",  # label of the models, name fixed by the brief
    "zoning",  # imar durumu
    "far",  # floor area ratio, kaks / emsal
    "max_height_m",  # gabari
    "title_deed",  # tapu durumu
    "shared_title",
    "listed_by",  # kimden (agency / owner / ...), never the person's name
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
    if isinstance(text, (int, float)):
        return None if (isinstance(text, float) and math.isnan(text)) else float(text)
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
    return value / 100 if (percent and decimal) else value  # floor area ratio "%30" -> 0.3


_LATLON_PATTERNS = [
    re.compile(r"!3d(-?\d+\.\d+)!4d(-?\d+\.\d+)"),  # Google Maps place URL (exact pin)
    re.compile(r"@(-?\d+\.\d+),(-?\d+\.\d+)"),  # Google Maps view URL
    re.compile(r"(-?\d{1,2}\.\d+)\s*[,;\s]\s*(-?\d{1,3}\.\d+)"),  # "36.78, 31.44"
]


_LATLON_COMMA_DECIMALS = re.compile(r"(-?\d{1,2}),(\d+)\s*[,;\s]\s*(-?\d{1,3}),(\d+)")  # "36,78 31,44"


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

    @property
    def ok(self) -> bool:
        return not self.errors


def validate(record: dict, existing: list[dict], boundary=None, today: date | None = None) -> ValidationResult:
    """Check one listing record before saving.

    ``existing``: rows already saved (by both collectors). ``boundary``: a shapely geometry of the
    district in EPSG:4326, or None to fall back to MANAVGAT_BBOX (with a warning).
    Errors block saving; warnings only ask the collector to double-check.
    """
    res = ValidationResult()
    today = today or date.today()

    ilan_no = str(record.get("ilan_no") or "").strip()
    if not ilan_no:
        res.errors.append("Listing number is required.")
    elif not ilan_no.isdigit():
        res.errors.append("Listing number must contain digits only.")
    elif any(str(r.get("ilan_no")) == ilan_no for r in existing):
        who = next(r.get("collector") for r in existing if str(r.get("ilan_no")) == ilan_no)
        res.errors.append(f"Listing {ilan_no} is already saved (by {who}).")

    url = str(record.get("url") or "").strip()
    if not url.startswith("http"):
        res.errors.append("URL is required (it is the reference for every listing).")
    elif ilan_no and ilan_no not in url and record.get("source") == "sahibinden":
        res.warnings.append("The URL does not contain the listing number. Check that they belong to the same listing.")

    listing_date = record.get("listing_date")
    if not listing_date:
        res.errors.append("Listing date is required.")
    elif listing_date > today:
        res.errors.append("Listing date cannot be in the future.")

    price, area = record.get("price_tl"), record.get("area_m2")
    if not price or price <= 0:
        res.errors.append("Price (TL) must be a positive number.")
    if not area or area <= 0:
        res.errors.append("Area (m²) must be a positive number.")
    up = unit_price(price, area)
    if up is not None and not (UNIT_PRICE_SANE_RANGE[0] <= up <= UNIT_PRICE_SANE_RANGE[1]):
        res.warnings.append(f"Unit price {up:,.0f} TL/m² looks unusual. Check the price and area for typos.")

    if not record.get("zoning"):
        res.errors.append("Zoning is required.")
    if not record.get("title_deed"):
        res.errors.append("Title deed is required.")
    if not record.get("listed_by"):
        res.errors.append("Listed by is required.")

    far = record.get("far")
    if far is not None and not (0 < far <= 10):
        res.warnings.append("Floor area ratio is usually between 0.05 and 3. Check the value.")

    lat, lon = record.get("latitude"), record.get("longitude")
    if lat is None or lon is None:
        res.errors.append("Location is required. Click the map or paste 'lat, lon'.")
    else:
        if boundary is not None:
            from shapely.geometry import Point

            if not boundary.contains(Point(lon, lat)):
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

    if not record.get("location_precision"):
        res.errors.append("Location precision (exact / approximate) is required.")

    return res
