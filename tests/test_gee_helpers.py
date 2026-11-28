from datetime import date

from scripts.gee_export import composite_window, rank_scene_dates


def test_rank_scene_dates_groups_tiles_by_day_and_prefers_recent_clear_days():
    scenes = [
        {"date": "2026-11-20", "cloud": 2.0},
        {"date": "2026-11-20", "cloud": 4.0},  # second tile of the same pass -> mean 3
        {"date": "2026-11-25", "cloud": 40.0},  # too cloudy
        {"date": "2026-11-10", "cloud": 0.5},
    ]
    assert rank_scene_dates(scenes, max_cloud=10) == ["2026-11-20", "2026-11-10"]


def test_rank_scene_dates_empty_when_all_cloudy():
    assert rank_scene_dates([{"date": "2026-11-01", "cloud": 80}], max_cloud=10) == []


def test_composite_window_six_months_ending_this_month():
    assert composite_window(date(2026, 11, 28)) == ("2026-05-01", "2026-11-01")


def test_composite_window_crosses_year_boundary():
    assert composite_window(date(2027, 2, 10)) == ("2026-08-01", "2027-02-01")
