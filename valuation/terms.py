"""Site wording -> model category, for zoning, title deed and "listed by".

Collectors save the wording exactly as the listing shows it (Turkish or English site), so nothing is ever
rejected for "not being in the list". This table groups the wording into the English categories the model
uses. It is applied when the dataset is built, so it can be extended after collection with any new wording
(scripts/build_dataset.py reports wording it could not group).
"""

from __future__ import annotations

import re
import unicodedata

# kind -> category -> known wording (Turkish site first: it is offered as a suggestion in the form)
CATEGORIES: dict[str, dict[str, list[str]]] = {
    "zoning": {
        "Residential": ["Konut", "Residential", "Housing"],
        "Commercial": ["Ticari", "Commercial", "Commercially"],
        "Commercial + Residential": ["Ticari + Konut", "Konut + Ticari", "Commercial + Residential"],
        "Tourism": ["Turizm", "Tourism"],
        "Tourism + Residential": ["Turizm + Konut", "Konut + Turizm", "Tourism + Residential"],
        "Tourism + Commercial": ["Turizm + Ticari", "Ticari + Turizm", "Tourism + Commercial"],
        "Villa": ["Villa"],
        "Mass Housing": ["Toplu Konut", "Mass Housing"],
        "Industrial": ["Sanayi", "Industrial", "Industry"],
        "Warehouse": ["Depo & Antrepo", "Depo", "Warehouse"],
        "Agricultural Field": ["Tarla", "Field", "Agricultural"],
        "Orchard & Garden": ["Bağ & Bahçe", "Bağ Bahçe", "Vineyard & Garden", "Orchard"],
        "Olive Grove": ["Zeytinlik", "Olive Grove"],
        "Greenhouse": ["Sera", "Greenhouse"],
        "Unzoned": ["İmarsız", "Unzoned", "Not Zoned"],
        "Mixed Use": ["Muhtelif", "Karışık", "Mixed"],
        "Education": ["Eğitim", "Education"],
        "Health": ["Sağlık", "Health"],
        "Sports Area": ["Spor Alanı", "Sports"],
        "Special Use": ["Özel Kullanım", "Special Use"],
        "Protected Site": ["Sit Alanı", "Protected"],
        # "Arsa" as zoning only says "building land", without the use: grouped with the unspecified rest
        "Other": ["Diğer", "Other", "Arsa"],
    },
    "title_deed": {
        "Separate Title": ["Müstakil Tapulu", "Müstakil Parsel", "Müstakil", "Detached Title Deed", "Separate"],
        "Shared Title": ["Hisseli Tapu", "Hisseli", "Joint Title Deed", "Shared"],
        "Allocation Title": ["Tahsis Tapu", "Tahsisli", "Allocation"],
        "Possession Only": ["Zilliyet", "Possession"],
        "No Title Deed": ["Tapu Kaydı Yok", "No Title Deed"],
        "Not Specified": ["Belirtilmemiş", "Bilinmiyor", "Not Specified", "Unknown"],
    },
    "listed_by": {
        "Real Estate Agency": ["Emlak Ofisinden", "Emlak Ofisi", "Real Estate Agency", "From Real Estate Agency"],
        "Owner": ["Sahibinden", "From Owner", "Owner"],
        "Construction Company": ["İnşaat Firmasından", "Construction Company", "From Construction Company"],
        "Bank": ["Bankadan", "Bank", "From Bank"],
        "Other": ["Diğer", "Other"],
    },
}
SHARED_TITLE = "Shared Title"


def fold(text: object) -> str:
    """Comparison key: no accents, dotless ı = i, lower case, single spaces around + and &."""
    s = unicodedata.normalize("NFKD", str(text or "")).replace("ı", "i")
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).casefold()
    s = re.sub(r"\s*([+&/-])\s*", r" \1 ", s)
    return re.sub(r"\s+", " ", s).strip()


_INDEX = {kind: [(fold(term), cat) for cat, terms in cats.items() for term in terms]
          for kind, cats in CATEGORIES.items()}


def categorize(kind: str, wording: object) -> str | None:
    """Model category for the site wording, or None if it is new (to be added to CATEGORIES)."""
    key = fold(wording)
    if not key:
        return None
    pairs = _INDEX[kind]
    for term, cat in pairs:
        if key == term:
            return cat
    # "Konut Alanı" -> "Residential": the wording starts with a known term as a whole word (longest term wins),
    # so "Depolama" is not "Depo" and "Otherwise" is not "Other"
    starts = [(len(term), cat) for term, cat in pairs
              if len(term) >= 4 and key.startswith(term) and not key[len(term):len(term) + 1].isalnum()]
    return max(starts)[1] if starts else None


_PLACE_SUFFIX = re.compile(r"\s+(mh\.?|mah\.?|mahallesi|mahalle|mevkii|mevki|mevkisi|köyü|koyu|köy)$", re.IGNORECASE)


def place_name(name: object) -> str:
    """Neighbourhood without "Mh." / "Mahallesi" / "Köyü" / "mevkii": "Gündoğdu mevkii" -> "Gündoğdu"."""
    s = re.sub(r"\s+", " ", str(name or "")).strip()
    while (stripped := _PLACE_SUFFIX.sub("", s)) != s:
        s = stripped.strip()
    return s


def suggestions(kind: str, used: list[str] | None = None) -> list[str]:
    """Dropdown suggestions: the Turkish site wording of each category, plus wording already used by anyone."""
    out = [terms[0] for terms in CATEGORIES[kind].values()]
    seen = {fold(o) for o in out}
    for w in used or []:
        w = str(w or "").strip()
        if w and fold(w) not in seen:
            out.append(w)
            seen.add(fold(w))
    return out
