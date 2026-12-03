import numpy as np
import pandas as pd
import pytest

from valuation.dataset import FEATURES, LOG_TARGET, REGRESSION_COLUMNS
from valuation.modelling import (
    block_ids,
    cross_validate,
    fit_final,
    make_bundle,
    model_specs,
    outer_folds,
    predict_unit_price,
    quick_specs,
    shap_importance,
    shap_values,
    training_frame,
    usable_features,
)


def _frame(n=160, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: np.nan for c in REGRESSION_COLUMNS}, index=range(n))
    df["point_id"] = [f"P{i:04d}" for i in range(n)]
    df["x"], df["y"] = rng.uniform(300_000, 340_000, n), rng.uniform(4_060_000, 4_100_000, n)
    df["dist_coast_m"] = rng.uniform(0, 20_000, n)
    df["dist_city_centre_m"] = rng.uniform(0, 30_000, n)
    df["area_m2"] = rng.uniform(300, 8000, n)
    df["log_area_m2"] = np.log(df.area_m2)
    df["land_cover"] = rng.choice([40.0, 50.0], n)
    df["zoning"] = rng.choice(["Residential", "Tourism"], n)
    df["title_deed"], df["listed_by"] = "Separate Title", "Owner"
    df[LOG_TARGET] = 9.0 - df.dist_coast_m / 6000 + 0.3 * (df.zoning == "Tourism") + rng.normal(0, 0.1, n)
    df["unit_tl_m2"] = np.exp(df[LOG_TARGET])
    df["shared_title"], df["price_outlier"], df["location_precision"] = "False", "False", "exact"
    return df


def test_blocks_group_nearby_points_and_folds_never_share_a_block():
    assert block_ids([10, 1990, 2010], [0, 0, 0]).tolist()[:2] == block_ids([10, 1990], [5, 5]).tolist()
    df = _frame()
    groups = block_ids(df.x, df.y)
    for train, test in outer_folds(groups):
        assert not set(groups[train]) & set(groups[test])


def test_training_frame_keeps_shared_title_but_drops_tiny_shares():
    df = _frame(20)
    df.loc[:4, "shared_title"] = "True"
    df.loc[0, "area_m2"] = 40.0  # a 40 m² share of a bigger parcel
    used, info = training_frame(df)
    assert len(used) == 19 and info["excluded_small_shares"] == 1
    used, info = training_frame(df, drop_shared_title=True)
    assert len(used) == 15 and info["excluded_shared_title"] == 5


def test_usable_features_skip_empty_columns():
    numeric, categorical = usable_features(training_frame(_frame())[0])
    assert "dist_coast_m" in numeric and "ndvi" not in numeric
    assert set(categorical) == {"zoning", "title_deed", "listed_by", "land_cover"}
    assert set(numeric + categorical) <= set(FEATURES)


@pytest.fixture(scope="module")
def fitted():
    df, _ = training_frame(_frame())
    numeric, categorical = usable_features(df)
    groups = block_ids(df.x, df.y, 5000)
    return df, numeric, categorical, groups


def test_tuned_forest_beats_baseline_under_spatial_cv(fitted):
    df, numeric, categorical, groups = fitted
    specs = model_specs()
    base, _ = cross_validate(specs["Baseline (mean)"], df, numeric, categorical, groups, tune=False)
    rf, oof = cross_validate(specs["Random Forest"], df, numeric, categorical, groups, n_iter=3)
    assert base["r2"] < 0.05 and rf["r2"] > 0.6 and rf["rmse_tl_m2"] < base["rmse_tl_m2"]
    assert not np.isnan(oof).any()


def test_quick_comparison_models_all_run(fitted):
    df, numeric, categorical, groups = fitted
    for spec in quick_specs().values():
        summary, _ = cross_validate(spec, df, numeric, categorical, groups, tune=False, n_outer=3)
        assert np.isfinite(summary["rmse_tl_m2"]), spec.name


def test_shap_ranks_the_true_driver_first_and_bundle_predicts(fitted):
    df, numeric, categorical, groups = fitted
    spec = model_specs()["LightGBM"]
    model, params = fit_final(spec, df, numeric, categorical, groups, n_iter=3)
    values, shown, feats = shap_values(model, df[numeric + categorical], numeric, categorical)
    assert values.shape == (len(df), len(feats)) and list(shown.columns) == feats
    assert shap_importance(values, feats).feature.iloc[0] == "dist_coast_m"

    oof = model.predict(df[numeric + categorical])
    bundle = make_bundle(model, spec.name, numeric, categorical, df, oof, {}, params)
    new = df.head(3).copy()
    new.loc[0, "zoning"] = "Never seen"  # unknown category must not crash
    pred = predict_unit_price(bundle, new)
    assert (pred.low_tl_m2 <= pred.pred_tl_m2).all() and (pred.pred_tl_m2 <= pred.high_tl_m2).all()
    assert bundle["reference_parcel"]["title_deed"] == "Separate Title"
    assert not pred.extrapolated.any()
    far = df.head(1).copy()
    far["dist_coast_m"] = 90_000  # further from the coast than any training point
    assert predict_unit_price(bundle, far).extrapolated.iloc[0]
