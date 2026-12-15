"""Exercise real encoders and small RFE forests in synthetic temporal folds."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import RFE

import src.regression_feature_selection as selection
from src.fold_preprocessing import prepare_numeric_fold
from src.feature_transformer import fit_feature_transformer, apply_feature_transformer
from tests.test_regression_temporal_isolation import config, purchases, eligible


def matrices(raw, config, task):
    train, _, _ = prepare_numeric_fold(raw, raw.iloc[:1], config, task=task)
    transformer, columns = fit_feature_transformer(train, config, task=task)
    return apply_feature_transformer(train, transformer, columns, config)


def rfecv_settings(config):
    settings = deepcopy(config["preprocessing"]["feature_selection"]["methods"]["rfecv"])
    settings.update(n_estimators=3, min_samples_leaf=2, step=.5,
                    min_features_to_select=3, inner_splits=2,
                    min_train_rows=20, min_validation_rows=10)
    return settings


def test_rfecv_uses_local_regression_frequencies_vocabulary_and_order(config, purchases, monkeypatch):
    raw = eligible(purchases).copy()
    raw.loc[raw.index[-45:], "payment_type"] = "Later payment"
    raw.loc[raw.index[-45:], "transport_method"] = "Later transport"
    settings = rfecv_settings(config)
    X = matrices(raw, config, "regression")
    y = np.log1p(raw.spend_next_90d)
    splits = selection.temporal_inner_splits(raw.purchase_date, config, settings)
    fits, encoders, preprocessing_fits = [], [], []
    fit_encoder = selection.fit_feature_transformer
    prepare = selection.prepare_numeric_fold

    def encoder(train, cfg, *, task=None):
        result = fit_encoder(train, cfg, task=task)
        encoders.append((task, train.copy(), result))
        return result

    def numeric(train, val, cfg, task=None):
        assert train.purchase_date.max() + pd.Timedelta(days=90) < val.purchase_date.min()
        result = prepare(train, val, cfg, task=task)
        preprocessing_fits.append((train.index.copy(), result[2]["__numeric_features__"]))
        return result

    class RecordedRFE(RFE):
        def fit(self, X, y, **kwargs):
            fits.append(X.copy())
            return super().fit(X, y, **kwargs)

    monkeypatch.setattr(selection, "fit_feature_transformer", encoder)
    monkeypatch.setattr(selection, "prepare_numeric_fold", numeric)
    monkeypatch.setattr(selection, "RFE", RecordedRFE)
    result = selection.select_rfecv(X, y, raw.purchase_date, raw, config, settings, 42, task="regression")
    assert result.index.equals(X.columns)
    assert len(encoders) == len(preprocessing_fits) == len(splits) == 2
    assert len({id(state) for _, state in preprocessing_fits}) == 2
    for (train_idx, val_idx), (task, prepared, (transformer, columns)), (_, state) in zip(
            splits, encoders, preprocessing_fits):
        assert task == "regression"
        assert prepared.index.equals(raw.iloc[train_idx].index)
        expected = apply_feature_transformer(prepared, transformer, columns, config)
        assert "frequency__transport_method" in expected
        assert "frequency__payment_type" not in expected
        frequency = transformer.named_transformers_["frequency"]
        assert frequency.frequencies_["transport_method"].to_dict() == (
            prepared.transport_method.value_counts(normalize=True).to_dict())
        assert any("payment_type" in name for name in expected.columns)
        assert "Later transport" not in frequency.frequencies_["transport_method"].index
        # RFE really fits these columns/values; no outer reindex or zero fill.
        inner_fits = [matrix for matrix in fits if matrix.index.equals(expected.index)]
        assert inner_fits
        for matrix in inner_fits:
            pd.testing.assert_frame_equal(matrix, expected)
        validation = raw.iloc[val_idx].iloc[::-1]
        transformed = apply_feature_transformer(
            state.transform(validation),
            transformer, columns, config,
        )
        assert transformed.index.equals(validation.index)
        assert transformed.columns.equals(expected.columns)
        # Unseen future transport gets the encoder's explicit unknown frequency.
        novel = validation.transport_method.eq("Later transport")
        assert transformed.loc[novel, "frequency__transport_method"].eq(0).all()


def test_outer_future_category_columns_never_enter_regression_inner_rfe(config, purchases, monkeypatch):
    raw = eligible(purchases)
    X = matrices(raw, config, "regression")
    # Represents a category seen only in later outer rows. Its name must not
    # define any earlier RFECV inner matrix or candidate budget.
    X["categorical__future_only_marker"] = 0.
    fitted = []
    class RecordedRFE(RFE):
        def fit(self, matrix, y, **kwargs):
            fitted.append(matrix.copy())
            return super().fit(matrix, y, **kwargs)
    monkeypatch.setattr(selection, "RFE", RecordedRFE)
    selection.select_rfecv(X, np.log1p(raw.spend_next_90d), raw.purchase_date,
                           raw, config, rfecv_settings(config), 42, task="regression")
    assert all("categorical__future_only_marker" not in x for x in fitted[:-1])
    assert "categorical__future_only_marker" in fitted[-1]


@pytest.mark.parametrize("step", [.5, 10])
def test_regression_rfecv_is_deterministic_with_different_fold_widths(config, purchases, step):
    raw = eligible(purchases).copy()
    raw.loc[raw.index[80:], "warehouse"] = "W2"
    raw.loc[raw.index[150:], "warehouse"] = "W3"
    X = matrices(raw, config, "regression")
    settings = rfecv_settings(config)
    settings["step"] = step
    y = np.log1p(raw.spend_next_90d)
    a = selection.select_rfecv(X, y, raw.purchase_date, raw, config, settings, 42, task="regression")
    b = selection.select_rfecv(X, y, raw.purchase_date, raw, config, settings, 42, task="regression")
    pd.testing.assert_series_equal(a, b)
    assert a.sum() >= settings["min_features_to_select"]


def test_classification_keeps_its_encoder_and_absolute_count_schema(config, purchases, monkeypatch):
    raw = purchases.copy()
    X = matrices(raw, config, "classification")
    settings = rfecv_settings(config)
    captured, tasks = [], []
    real_encoder = selection.fit_feature_transformer
    def encoder(train, cfg, *, task=None):
        tasks.append(task)
        return real_encoder(train, cfg, task=task)
    class RecordedRFE(RFE):
        def fit(self, matrix, y, **kwargs):
            captured.append((matrix.copy(), self.n_features_to_select))
            return super().fit(matrix, y, **kwargs)
    monkeypatch.setattr(selection, "fit_feature_transformer", encoder)
    monkeypatch.setattr(selection, "RFE", RecordedRFE)
    result = selection.select_rfecv(X, raw.repeat_purchase_90d, raw.purchase_date,
                                    raw, config, settings, 42, task="classification")
    assert tasks == ["classification", "classification"]
    expected_counts = list(range(X.shape[1], settings["min_features_to_select"],
                                 -max(1, int(settings["step"] * X.shape[1]))))
    if settings["min_features_to_select"] not in expected_counts:
        expected_counts.append(settings["min_features_to_select"])
    assert [count for _, count in captured[:-1:2]] == expected_counts
    for matrix, _ in captured:
        assert matrix.columns.equals(X.columns)
        assert "frequency__payment_type" in matrix
        assert "frequency__transport_method" not in matrix
    assert result.index.equals(X.columns)
