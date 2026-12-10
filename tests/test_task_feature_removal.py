"""Task-specific removal of input variables (preprocessing.feature_selection.drop_columns_by_task).

Run with pytest, or directly: python -m tests.test_task_feature_removal
"""

from copy import deepcopy

from src.data_loader import load_config, load_development_data
from src.pipeline_preprocessing import (
    FittedTaskFeatures,
    remove_variables,
    task_variables_to_remove,
)
from src.preprocessing import prepare_rows
from src.validation import temporal_cv

VARIABLES = ("warehouse", "commercial_zone", "document_series")


def raises(error, function, *args):
    try:
        function(*args)
    except error:
        return True
    return False


def first_fold(config):
    validation = config["validation"]
    data = prepare_rows(load_development_data(config), config)
    _, train, _ = next(temporal_cv(
        data,
        validation["cv_years"][:1],
        horizon_days=validation["target_horizon_days"],
        strategy=validation["strategy"],
        train_years=validation.get("sliding_window", {}).get("train_years"),
    ))
    return train


def test_config_declares_regression_only_removal():
    config = load_config()
    assert set(task_variables_to_remove(config, "regression")) == set(VARIABLES)
    assert task_variables_to_remove(config, "classification") == []


def test_remove_variables_cleans_every_list_and_keeps_the_original():
    config = load_config()
    original = deepcopy(config)
    cleaned = remove_variables(config, VARIABLES)

    assert config == original, "The original config must not be modified."

    prep = cleaned["preprocessing"]
    assert set(VARIABLES) <= set(prep["feature_selection"]["drop_columns"])
    assert not set(VARIABLES) & set(prep["encoding"]["categorical_columns"])
    assert not set(VARIABLES) & set(prep["encoding"]["rare_categories"]["min_frequency_by_column"])
    assert not set(VARIABLES) & set(prep["categorical_missing"]["recover_from_customer_history"])
    assert not set(VARIABLES) & set(prep["categorical_missing"].get("keep_unknown", []))
    for columns in prep["encoding"]["frequency_columns_by_task"].values():
        assert not set(VARIABLES) & set(columns)

    # Variables that stay are untouched.
    assert "payment_type" in prep["encoding"]["categorical_columns"]
    assert "salesperson" in prep["categorical_missing"]["recover_from_customer_history"]
    assert prep["feature_selection"]["drop_columns"][:3] == ["ID", "customer_id", "random_noise"]


def test_unknown_task_in_drop_columns_by_task_is_rejected():
    config = load_config()
    config["preprocessing"]["feature_selection"]["drop_columns_by_task"] = {"regresion": ["x"]}
    assert raises(ValueError, task_variables_to_remove, config, "regression")


def test_classification_features_are_not_affected():
    config = load_config()
    assert FittedTaskFeatures(config, "classification").config == config, (
        "Classification must keep exactly the same configuration."
    )


def test_regression_drops_the_variables_and_only_those():
    config = load_config()
    # This test checks the removal only, so selection is switched off.
    config["preprocessing"]["feature_selection"]["enabled"] = False
    train = first_fold(config)

    kept = FittedTaskFeatures(config, "regression")
    with_removal = kept.fit_transform(train)

    unchanged = deepcopy(config)
    unchanged["preprocessing"]["feature_selection"]["drop_columns_by_task"] = {}
    baseline = FittedTaskFeatures(unchanged, "regression").fit_transform(train)

    # The control is not vacuous: without the removal the variables are in the matrix.
    assert any(v in column for column in baseline.columns for v in VARIABLES)
    # With the removal none of them is left, in any form (one-hot, rare group...).
    assert not [c for c in with_removal.columns if any(v in c for v in VARIABLES)]
    assert not [c for c in kept.selected_features_ if any(v in c for v in VARIABLES)]

    # Everything else is identical: same rows, and the remaining columns keep their values.
    assert with_removal.shape[0] == baseline.shape[0]
    removed_columns = set(baseline.columns) - set(with_removal.columns)
    assert removed_columns and all(any(v in c for v in VARIABLES) for c in removed_columns)
    common = [c for c in with_removal.columns if c in baseline.columns]
    assert len(common) == with_removal.shape[1]
    assert (with_removal[common] == baseline[common]).all().all(), (
        "Removing the variables must not change any other feature."
    )

    # New rows go through the same fitted pipeline without the variables.
    transformed = kept.transform(train.head(5))
    assert list(transformed.columns) == list(with_removal.columns)


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("ok  ", name)
    print("Task feature removal checks passed.")
