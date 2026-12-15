"""Small fitted regression fixtures; no historical tuning or delivery writes."""

from copy import deepcopy
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.regression_training_config import load_regression_config as load_config
from src.pipeline_preprocessing import FittedTaskFeatures
from src.regression_tuning_validation import make_inner_folds
import src.regression_feature_selection as preprocessing
import src.tune_regression as tuning


@pytest.fixture
def config():
    cfg = load_config()
    cfg["modeling"]["task"] = "regression"
    inner = cfg["hyperparameter_tuning"]["nested_cv"]["inner"]
    inner.update(max_splits=3, min_train_rows=20, min_validation_rows=5)
    selection = cfg["preprocessing"]["feature_selection"]
    # Real supervised Lasso selection and consensus; expensive selectors have
    # separate RFECV coverage. No fitted selector is replaced with canned votes.
    for name in ("mrmr", "rfecv", "boruta"):
        selection["methods"][name]["enabled"] = False
    selection["methods"]["logistic_l1"]["regression_alpha"] = .1
    selection["consensus"].update(rejection_threshold=1, apply_threshold=1)
    cfg["preprocessing"]["categorical_missing"]["strategy"] = "history"
    cfg["preprocessing"]["encoding"]["rare_categories"]["min_frequency_by_column"] = {
        "transport_method": 2, "payment_type": 2, "salesperson": 2, "commercial_zone": 2,
    }
    return cfg


@pytest.fixture
def purchases():
    n = 240
    i = np.arange(n)
    value = 20.0 + (i % 23) * 5
    frame = pd.DataFrame({
        "Total a Pagar": value, "Total Bruto": value * 1.2,
        "Total Liquido": value, "Total Imp_": value * .2,
        "Total Portes": 2., "Total Desc_ Global": 0., "Total Desc_ Linha": 1.,
        "Custo": value * .5, "N_ Detalhes": 2., "invoice_count_current_purchase": 1.,
        "repeat_purchase_90d": 1, "spend_next_90d": 100 + 2 * value + np.sin(i),
        "days_since_previous_purchase": 7., "customer_tenure_days": (i + 3) * 7.,
        "prior_purchase_count": i + 3., "prior_total_spend": (i + 3) * 50.,
        "prior_mean_purchase_value": 50., "prior_std_purchase_value": 5.,
        "prior_min_purchase_value": 20., "prior_max_purchase_value": 100.,
        "prior_mean_gap_days": 7., "prior_std_gap_days": 1.,
        "purchase_count_30d": 3., "spend_30d": 150.,
        "purchase_count_90d": 8., "spend_90d": value * 3,
        "purchase_count_180d": 12., "spend_180d": value * 4,
        "purchase_count_365d": 15., "spend_365d": 300. + i,
        "customer_id": 1, "payment_type": np.where(i % 3, "Card", "Cash"),
        "salesperson": "S1", "commercial_zone": "Z1",
        "transport_method": np.where(i % 3, "Van", "Post"),
        "warehouse": "W1", "document_series": "D1",
        "purchase_date": pd.date_range("2016-01-01", periods=n, freq="7D"),
        "ID": i + 1000, "random_noise": 0.,
    }, index=i * 3 + 10)
    frame.loc[frame.index[::11], "spend_365d"] = np.nan
    frame.loc[frame.index[::13], "repeat_purchase_90d"] = 0
    frame.loc[frame.repeat_purchase_90d.eq(0), "spend_next_90d"] = np.nan
    frame.loc[frame.index[5::29], "spend_next_90d"] = np.nan
    return frame


def record_features(monkeypatch):
    fits = []

    class RecordedFeatures(FittedTaskFeatures):
        def fit_transform(self, rows):
            result = super().fit_transform(rows)
            fits.append((self, rows.copy(), result.copy()))
            return result

    monkeypatch.setattr(tuning, "FittedTaskFeatures", RecordedFeatures)
    return fits


def eligible(rows):
    return rows.loc[rows.repeat_purchase_90d.eq(1) & rows.spend_next_90d.notna()]


@pytest.mark.parametrize("strategy", ["expanding_window", "sliding_window"])
def test_each_inner_fit_has_its_own_embargoed_raw_history_and_selection(
        config, purchases, monkeypatch, strategy):
    config["hyperparameter_tuning"]["nested_cv"]["inner"]["strategy"] = strategy
    original_config = deepcopy(config)
    original_rows = purchases.copy(deep=True)
    fits = record_features(monkeypatch)
    selections = []
    select = preprocessing.run_feature_selection

    def record_selection(X, y, dates, cfg, raw_train_fold=None, task=None):
        selections.append((raw_train_fold.index.copy(), y.copy(), task))
        return select(X, y, dates, cfg, raw_train_fold=raw_train_fold, task=task)

    monkeypatch.setattr(preprocessing, "run_feature_selection", record_selection)
    boundaries = make_inner_folds(eligible(purchases), config)
    folds = tuning.prepare_inner_folds(config, purchases)
    assert len(fits) == len(selections) == len(folds) == 3
    assert len({id(f.numeric.preprocessor) for f, _, _ in fits}) == 3
    assert len({id(f.config) for f, _, _ in fits}) == 3
    for (features, raw, _), fold, boundary, (ids, y, task) in zip(
            fits, folds, boundaries, selections):
        start = boundary["validation_start"]
        assert (raw.purchase_date + pd.Timedelta(days=90) < start).all()
        assert not raw.index.intersection(boundary["val"].index).size
        assert ids.equals(eligible(raw).index)
        np.testing.assert_allclose(y, np.log1p(eligible(raw).spend_next_90d))
        assert task == "regression"
        assert fold.X_train.index.equals(fold.y_train.index)
        assert set(fold.X_train.index) == set(boundary["train"].index)
        assert fold.X_val.index.equals(boundary["val"].index)
        assert fold.X_train.columns.equals(fold.X_val.columns)
        # Numeric state includes available non-returners, supervised fit does not.
        assert len(raw) > len(fold.X_train)
        assert features.numeric.preprocessor.history_.purchase_date.max() == raw.purchase_date.max()
    assert config == original_config
    pd.testing.assert_frame_equal(purchases, original_rows)


def test_validation_outcomes_covariates_and_embargo_rows_cannot_fit_state(
        config, purchases, monkeypatch):
    fits = record_features(monkeypatch)
    folds = tuning.prepare_inner_folds(config, purchases)
    original = fits[-1][0]
    start = make_inner_folds(eligible(purchases), config)[-1]["validation_start"]
    altered = purchases.copy()
    excluded = altered.purchase_date + pd.Timedelta(days=90) >= start
    # Keep eligibility fixed, while changing outcomes and all kinds of predictors.
    altered.loc[excluded & altered.spend_next_90d.notna(), "spend_next_90d"] *= 10000
    altered.loc[excluded, "spend_90d"] = 1e9
    altered.loc[excluded, "payment_type"] = "Future payment"
    altered.loc[excluded, "transport_method"] = "Future transport"
    other = tuning.prepare_inner_folds(config, altered)
    changed = fits[-1][0]
    pd.testing.assert_frame_equal(folds[-1].X_train, other[-1].X_train)
    assert original.selected_features_ == changed.selected_features_
    pd.testing.assert_frame_equal(original.selection_, changed.selection_)
    assert joblib.hash(original.numeric) == joblib.hash(changed.numeric)
    assert joblib.hash(original.transformer) == joblib.hash(changed.transformer)
    assert not folds[-1].y_val.equals(other[-1].y_val)


def test_recovery_uses_cutoff_history_and_query_order_is_preserved(config, purchases, monkeypatch):
    fits = record_features(monkeypatch)
    folds = tuning.prepare_inner_folds(config, purchases)
    features, raw, _ = fits[-1]
    query = purchases.loc[folds[-1].X_val.index[:3]].copy().iloc[::-1]
    query["days_since_previous_purchase"] = np.nan
    query["payment_type"] = None
    result = features.numeric.transform(query)
    expected_gap = (query.purchase_date - raw.purchase_date.max()).dt.days
    np.testing.assert_allclose(result.days_since_previous_purchase, expected_gap)
    assert result.payment_type.eq(raw.payment_type.iloc[-1]).all()
    matrix = features.transform(query)
    assert matrix.index.equals(query.index)
    predictor = Ridge().fit(folds[-1].X_train, folds[-1].y_train)
    predictions = predictor.predict(matrix)
    assert predictions.shape == (len(query),)
    np.testing.assert_allclose(predictor.predict(features.transform(query.iloc[::-1])), predictions[::-1])
    for i in range(len(query)):
        pd.testing.assert_frame_equal(matrix.iloc[[i]], features.transform(query.iloc[[i]]))


def test_exact_embargo_boundary_is_excluded(config, purchases, monkeypatch):
    start = make_inner_folds(eligible(purchases), config)[-1]["validation_start"]
    boundary_row = purchases.iloc[[1]].copy()
    boundary_row.index = [99999]
    boundary_row["purchase_date"] = start - pd.Timedelta(days=90)
    fits = record_features(monkeypatch)
    tuning.prepare_inner_folds(config, pd.concat([purchases, boundary_row]))
    assert 99999 not in fits[-1][1].index
    boundary_row["purchase_date"] -= pd.Timedelta(days=1)
    tuning.prepare_inner_folds(config, pd.concat([purchases, boundary_row]))
    assert 99999 in fits[-1][1].index


@pytest.mark.parametrize("entry", ["nested", "final"])
def test_both_tuning_entry_paths_fit_inner_stages_independently(config, purchases, monkeypatch, entry):
    fits = record_features(monkeypatch)
    # Exercise orchestration and real learned features without Optuna/model search.
    def study(cfg, name, *args):
        assert len(fits) >= 3
        folds = args[0]
        assert len(folds) == 3
        return {}, type("Study", (), {"best_value": 0., "trials_dataframe": lambda *a, **k: pd.DataFrame()})()

    monkeypatch.setattr(tuning, "run_study", study)
    if entry == "final":
        tuning.final_study(config, purchases, {}, ["ridge"], lambda _: None)
        assert len(fits) == 3  # No full-development feature fit is needed for search.
    else:
        train, val = purchases.iloc[:210], purchases.iloc[220:]
        monkeypatch.setattr(tuning, "outer_folds", lambda *a: [(2020, train, val)])
        monkeypatch.setattr(tuning, "fit_predict", lambda cfg, name, params, X, y, query: np.full(len(query), y.mean()))
        tuning.nested_evaluation(config, purchases, {}, ["ridge"], lambda _: None)
        assert len(fits) == 4
        assert fits[-1][1].index.equals(train.index)
        assert all(not raw.index.intersection(val.index).size for _, raw, _ in fits)


def test_trial_mutation_does_not_change_reused_inner_matrices(config, purchases, monkeypatch):
    folds = tuning.prepare_inner_folds(config, purchases)
    before = joblib.hash(folds)
    def mutate(cfg, name, params, X, y, query):
        y.iloc[:] = -1
        X.iloc[:, :] = 999
        query.iloc[:, :] = 999
        return np.zeros(len(query))
    monkeypatch.setattr(tuning, "fit_predict", mutate)
    settings = {"search_spaces": {"ridge": {"alpha": {"type": "float", "low": 1., "high": 2.}}},
                "n_trials": 2, "random_state": 42}
    tuning.run_study(config, "ridge", folds, settings)
    assert joblib.hash(folds) == before


@pytest.mark.parametrize("failure", ["nested", "final"])
def test_failed_fit_publishes_no_experimental_outputs(config, purchases, monkeypatch, tmp_path, failure):
    config["paths"]["results"] = str(tmp_path)
    config["regression_tuning"]["models"] = ["ridge"]
    monkeypatch.setattr(tuning, "load_config", lambda: config)
    monkeypatch.setattr(tuning, "load_development_data", lambda _: purchases)
    monkeypatch.setattr(sys, "argv", ["tune_regression", "--output", str(tmp_path / "new")])
    def fail(*args):
        raise ValueError("controlled fit failure")
    if failure == "nested":
        monkeypatch.setattr(tuning, "nested_evaluation", fail)
    else:
        monkeypatch.setattr(tuning, "nested_evaluation", lambda *a: (pd.DataFrame(), pd.DataFrame()))
        monkeypatch.setattr(tuning, "final_study", fail)
    with pytest.raises(ValueError, match="controlled fit failure"):
        tuning.main()
    assert list(tmp_path.iterdir()) == []


def test_insufficient_nested_rfecv_rows_fail_without_disabling_selection(config, purchases):
    settings = config["preprocessing"]["feature_selection"]["methods"]["rfecv"]
    settings["enabled"] = True  # Preserve real configured minima 500/100.
    with pytest.raises(ValueError, match="Not enough valid temporal inner splits"):
        tuning.prepare_inner_folds(config, purchases)
    assert settings["enabled"] is True
