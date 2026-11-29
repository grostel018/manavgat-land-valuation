from datetime import date

import pytest

from valuation import storage
from valuation.listings import (
    COLUMNS,
    PUBLIC_COLUMNS,
    ilan_no_from_url,
    parse_latlon,
    parse_tr_number,
    unit_price,
    validate,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("26.725.000 TL", 26_725_000),
        ("6.500 m²", 6500),
        ("6500", 6500),
        ("1.250,50", 1250.5),
        ("0,30", 0.3),
        ("Belirtilmemiş", None),
        ("", None),
        (None, None),
        (2.7e7, 2.7e7),
    ],
)
def test_parse_tr_number(text, expected):
    assert parse_tr_number(text) == expected


@pytest.mark.parametrize("text, expected", [("0.30", 0.3), ("1.25", 1.25), ("1,5", 1.5), ("6.50", 6.5)])
def test_parse_tr_number_decimal_mode(text, expected):
    assert parse_tr_number(text, decimal=True) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("36.7812, 31.4432", (36.7812, 31.4432)),
        ("36.7812 31.4432", (36.7812, 31.4432)),
        ("36.7861 : 31.4120", (36.7861, 31.412)),  # TKGM Parsel Sorgu coordinate box
        ("https://www.google.com/maps/@36.7812,31.4432,15z", (36.7812, 31.4432)),
        ("https://www.google.com/maps/place/x/@36.70,31.40,15z/data=!3d36.7812!4d31.4432", (36.7812, 31.4432)),
        ("hello", None),
        ("", None),
    ],
)
def test_parse_latlon(text, expected):
    assert parse_latlon(text) == expected


def test_ilan_no_from_url():
    url = "https://www.sahibinden.com/ilan/emlak-arsa-satilik-manavgat-deniz-manzarali-1234567890/detay"
    assert ilan_no_from_url(url) == "1234567890"
    assert ilan_no_from_url("https://example.com/x") is None


def test_unit_price_matches_spreadsheet_example():
    assert unit_price(26_725_000, 6500) == pytest.approx(4111.54, abs=0.01)
    assert unit_price(100, 0) is None


def test_site_wording_is_grouped_into_english_categories():
    from valuation.terms import CATEGORIES, categorize, suggestions

    assert categorize("zoning", "Ticari + Turizm") == "Tourism + Commercial"
    assert categorize("zoning", "Commercially") == "Commercial"  # English site
    assert categorize("title_deed", "Joint Title Deed") == "Shared Title"
    assert categorize("listed_by", "Sahibinden") == "Owner"
    assert categorize("zoning", "Kat Karşılığı") is None  # new wording: grouped after collection
    for cats in CATEGORIES.values():
        assert all(c.isascii() for c in cats)  # model categories are English
    assert suggestions("zoning", ["Kat Karşılığı", "turizm"])[-1] == "Kat Karşılığı"  # learned, no duplicate


def _good_record(**overrides):
    rec = {
        "ilan_no": "1234567890",
        "url": "https://www.sahibinden.com/ilan/x-1234567890/detay",
        "source": "sahibinden",
        "listing_date": date(2026, 11, 20),
        "price_tl": 26_725_000.0,
        "area_m2": 6500.0,
        "zoning_site": "Turizm + Ticari",
        "title_deed_site": "Müstakil Tapulu",
        "listed_by_site": "Emlak Ofisinden",
        "far": 0.3,
        "latitude": 36.78,
        "longitude": 31.44,
        "location_precision": "exact",
    }
    rec.update(overrides)
    return rec


TODAY = date(2026, 11, 28)


def test_valid_record_passes_with_bbox_fallback_warning():
    res = validate(_good_record(), [], boundary=None, today=TODAY)
    assert res.ok, res.errors
    assert any("Boundary file is missing" in w for w in res.warnings)


def test_duplicate_ilan_no_is_an_error():
    existing = [{"ilan_no": "1234567890", "collector": "member2", "latitude": "36.0", "longitude": "31.0"}]
    res = validate(_good_record(), existing, today=TODAY)
    assert any("already saved (by member2)" in e for e in res.errors)


def test_nearby_same_size_listing_is_a_duplicate_warning():
    existing = [{"ilan_no": "999", "latitude": "36.78005", "longitude": "31.44", "area_m2": "6500"}]
    res = validate(_good_record(), existing, today=TODAY)
    assert res.ok
    assert any("Possible duplicate of listing 999" in w for w in res.warnings)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"ilan_no": ""}, "Listing number is required"),
        ({"url": ""}, "URL is required"),
        ({"price_tl": None}, "Price (TL)"),
        ({"area_m2": 0}, "Area (m²)"),
        ({"location_precision": None}, "Location precision"),
        ({"latitude": 39.9, "longitude": 32.8}, "outside the Manavgat"),
        ({"listing_date": date(2027, 1, 1)}, "future"),
        ({"zoning_site": ""}, "Zoning is required"),
    ],
)
def test_invalid_records(overrides, message):
    res = validate(_good_record(**overrides), [], today=TODAY)
    assert any(message in e for e in res.errors), res.errors


def test_boundary_polygon_is_used_when_given():
    from shapely.geometry import box

    boundary = box(31.40, 36.70, 31.50, 36.80)
    assert validate(_good_record(), [], boundary=boundary, today=TODAY).ok
    res = validate(_good_record(longitude=31.60), [], boundary=boundary, today=TODAY)
    assert any("outside the Manavgat boundary" in e for e in res.errors)


def test_unusual_unit_price_is_only_a_warning():
    res = validate(_good_record(price_tl=100.0), [], today=TODAY)
    assert res.ok
    assert any("looks unusual" in w for w in res.warnings)


def test_no_seller_identity_fields_and_private_fields_not_public():
    for banned in ("name", "phone", "telefon", "email"):
        assert not any(banned in c for c in COLUMNS)
    assert "url" not in PUBLIC_COLUMNS and "ilan_no" not in PUBLIC_COLUMNS


def test_storage_roundtrip_and_delete(tmp_path):
    storage.append(tmp_path, "member1", _good_record(unit_tl_m2=4111.54, collector="member1"))
    storage.append(tmp_path, "member2", _good_record(ilan_no="555", collector="member2"))
    rows = storage.read_all(tmp_path)
    assert {r["ilan_no"] for r in rows} == {"1234567890", "555"}
    assert rows[0]["zoning_site"] == "Turizm + Ticari"
    assert storage.delete(tmp_path, "member1", "1234567890")
    assert {r["ilan_no"] for r in storage.read_all(tmp_path)} == {"555"}
    assert not storage.delete(tmp_path, "member1", "nope")


# ---------------------------------------------------------------- bug-hunt regressions
@pytest.mark.parametrize("text, expected", [("6.500 m2", 6500), ("1.250 M2", 1250), ("750 m²", 750),
                                            ("12 500 m2", 12500), ("6.500 metrekare", 6500)])
def test_area_unit_suffix_is_not_read_as_a_digit(text, expected):
    assert parse_tr_number(text) == expected


@pytest.mark.parametrize("text, expected", [("%30", 0.3), ("30%", 0.3), ("% 120", 1.2)])
def test_far_written_as_percent(text, expected):
    assert parse_tr_number(text, decimal=True) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["36,7812, 31,4432", "36,7812 31,4432", "36,7812; 31,4432"])
def test_parse_latlon_turkish_decimal_commas(text):
    assert parse_latlon(text) == (36.7812, 31.4432)


def test_bad_area_in_existing_row_does_not_crash_validation():
    existing = [{"ilan_no": "1", "latitude": "36.78", "longitude": "31.44", "area_m2": "abc", "collector": "m"}]
    rec = _good_record(latitude=36.78, longitude=31.44)
    assert validate(rec, existing, today=date(2026, 12, 1)).ok


def test_drive_conflict_copies_are_ignored(tmp_path):
    storage.append(tmp_path, "member1", _good_record(collector="member1"))
    (tmp_path / "listings_member1 (1).csv").write_bytes((tmp_path / "listings_member1.csv").read_bytes())
    assert len(storage.read_all(tmp_path)) == 1
    assert storage.stray_files(tmp_path) == ["listings_member1 (1).csv"]


def test_no_title_deed_wording_is_known():
    from valuation.terms import categorize

    assert categorize("title_deed", "Tapu Kaydı Yok") == "No Title Deed"


def test_listing_can_be_saved_without_location_and_new_wording_is_only_a_note():
    res = validate(_good_record(latitude=None, longitude=None, location_precision=None, zoning_site="Kat Karşılığı"),
                   [], today=TODAY)
    assert res.ok, res.errors
    assert any("Needs location" in n for n in res.notes) and any("new wording" in n for n in res.notes)


def test_editing_an_entry_does_not_flag_itself_as_duplicate():
    existing = [{"ilan_no": "1234567890", "collector": "rostel", "latitude": "36.78", "longitude": "31.44",
                 "area_m2": "6500"}]
    assert not validate(_good_record(), existing, today=TODAY).ok
    res = validate(_good_record(), existing, today=TODAY, editing="1234567890")
    assert res.ok and not any("duplicate" in w for w in res.warnings)


def test_block_parcel_are_private_and_digits_only():
    assert {"block_no", "parcel_no"} <= set(COLUMNS) and not {"block_no", "parcel_no"} & set(PUBLIC_COLUMNS)
    res = validate(_good_record(block_no="53a", parcel_no="14"), [], today=date(2026, 12, 1))
    assert any("Block (ada)" in e for e in res.errors)


def test_same_block_parcel_in_same_neighbourhood_is_a_duplicate_warning():
    old = {"ilan_no": "1", "collector": "rostel", "neighbourhood": "Side", "block_no": "530", "parcel_no": "14"}
    rec = _good_record(neighbourhood="side ", block_no="530", parcel_no="14")
    assert any("Same block/parcel" in w for w in validate(rec, [old], today=date(2026, 12, 1)).warnings)
    other = _good_record(neighbourhood="Kızılot", block_no="530", parcel_no="14")
    assert not any("Same block/parcel" in w for w in validate(other, [old], today=date(2026, 12, 1)).warnings)


def test_old_csv_header_is_upgraded_without_losing_rows(tmp_path):
    old_cols = [c for c in COLUMNS if c not in ("block_no", "parcel_no")]
    path = tmp_path / "listings_rostel.csv"
    path.write_text(",".join(old_cols) + "\n" + ",".join("1" if c == "ilan_no" else "x" for c in old_cols) + "\n",
                    encoding="utf-8-sig")
    storage.append(tmp_path, "rostel", _good_record(ilan_no="2", block_no="530", parcel_no="14"))
    rows = storage.read_all(tmp_path)
    assert [r["ilan_no"] for r in rows] == ["1", "2"] and rows[1]["parcel_no"] == "14" and rows[0]["block_no"] == ""


def test_data_dir_defaults_to_repo_listings_folder_and_rejects_other_repo_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(storage, "LISTINGS_DIR", (tmp_path / "data" / "listings").resolve())
    (tmp_path / "project.toml").write_text('[[members]]\nname = "A"\ncollector = "rostel"\n', encoding="utf-8")
    for value, expected in [("", "data/listings"), ("data/listings", "data/listings")]:
        (tmp_path / "settings.toml").write_text(f'collector = "rostel"\ndata_dir = "{value}"\n', encoding="utf-8")
        assert storage.load_settings()["data_dir"] == (tmp_path / expected).resolve()
    (tmp_path / "settings.toml").write_text('collector = "rostel"\ndata_dir = "docs"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="data_dir can only be"):
        storage.load_settings()


def test_only_group_collector_names_are_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(storage, "LISTINGS_DIR", (tmp_path / "data" / "listings").resolve())
    (tmp_path / "project.toml").write_text(
        '[[members]]\nname = "A"\ncollector = "rostel"\n[[members]]\nname = "B"\ncollector = "benicha"\n',
        encoding="utf-8")
    (tmp_path / "settings.toml").write_text('collector = "member1"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="rostel, benicha"):
        storage.load_settings()
    (tmp_path / "settings.toml").write_text('collector = "benicha"\n', encoding="utf-8")
    assert storage.load_settings()["collector"] == "benicha"


def test_update_replaces_own_row_in_place(tmp_path):
    for n in ("1", "2", "3"):
        storage.append(tmp_path, "rostel", _good_record(ilan_no=n))
    assert storage.update(tmp_path, "rostel", "2", _good_record(ilan_no="22", price_tl=1.0))
    rows = storage.read_all(tmp_path)
    assert [r["ilan_no"] for r in rows] == ["1", "22", "3"] and rows[1]["price_tl"] == "1.0"
    assert not storage.update(tmp_path, "rostel", "999", _good_record())
    assert not list(tmp_path.glob("*.tmp"))
