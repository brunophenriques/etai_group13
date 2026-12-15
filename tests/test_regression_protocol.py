import json
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src import tune_regression as tuning
from src.regression_training_config import load_regression_config as load_config
from src.data_loader import load_development_data
from src.preprocessing import prepare_rows
from src.regression_tuning_validation import make_inner_folds
from src.validation import temporal_cv
from src.regression_feature_selection import temporal_inner_splits


def test_protocol_stdout_only(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["tune_regression", "--dry-run"])
    tuning.main()
    report = json.loads(capsys.readouterr().out)
    assert list(tmp_path.iterdir()) == []
    assert [r["year"] for r in report["outer"]] == [2021, 2022, 2023]
    counts = [[f["rfecv"]["valid_count"] for f in r["inner"]] for r in report["outer"]]
    assert counts == [[2, 2, 3], [3, 3, 3], [3, 3, 3]]
    assert [r["rfecv"]["valid_count"] for r in report["outer"]] == [3]*3
    assert [r["rfecv"]["valid_count"] for r in report["final_inner"]] == [3]*3


@pytest.mark.parametrize("years", [None, [], [2023, 2021], [2021, 2021], [2019], [2024]])
def test_invalid_override(years):
    cfg = load_config()
    cfg["regression_tuning"]["outer_cv_years"] = years
    with pytest.raises(ValueError, match="outer_cv_years"):
        tuning.outer_folds(cfg, None)
    assert cfg["validation"]["cv_years"] == [2020, 2021, 2022, 2023]


def test_original_2020_subfolds_still_fail():
    cfg = load_config()
    rows = prepare_rows(load_development_data(cfg), cfg)
    _, train, _ = next(temporal_cv(rows, [2020]))
    eligible = train.loc[train.repeat_purchase_90d.eq(1) & train.spend_next_90d.notna()]
    for fold, expected in zip(make_inner_folds(eligible, cfg), [766, 908]):
        dates = fold["train"].purchase_date.sort_values()
        assert len(dates) == expected
        with pytest.raises(ValueError, match="Not enough valid"):
            temporal_inner_splits(dates, cfg, cfg["preprocessing"]["feature_selection"]["methods"]["rfecv"])


@pytest.mark.parametrize("strategy", ["mean", "median"])
def test_same_fit_and_training_only_baseline(strategy):
    class Counted(DummyRegressor):
        def fit(self, X, y):
            self.calls = getattr(self, "calls", 0) + 1
            return super().fit(X, y)

    model = Counted(strategy=strategy)
    y = pd.Series([1., 2., 12.])
    val = pd.Series([50., 70.])
    result = tuning.diagnostic_scores(model, np.ones((3, 1)), y, np.ones((2, 1)), val, [60])
    assert model.calls == 1
    constant = y.mean() if strategy == "mean" else y.median()
    assert result["mae"] == pytest.approx((val - constant).abs().mean())
    assert result["train_mae"] == pytest.approx((y - constant).abs().mean())
    assert result["validation_minus_train_mae"] == result["mae"] - result["train_mae"]
