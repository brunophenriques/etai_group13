"""Tuning helpers for regression: search spaces, starting trials and the reproducible model factory."""

import optuna

from src.data_loader import load_config
from src.tune_regression import build_model, scores, suggest_params

optuna.logging.set_verbosity(optuna.logging.WARNING)


def regression_config():
    config = load_config()
    config["modeling"]["task"] = "regression"
    return config


def test_search_spaces_sample_valid_values():
    spaces = regression_config()["regression_tuning"]["search_spaces"]
    for name, space in spaces.items():
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=1))
        for _ in range(10):
            trial = study.ask()
            params = suggest_params(trial, space)
            assert set(params) == set(space), name
            for key, spec in space.items():
                if spec["type"] in ("int", "float"):
                    assert spec["low"] <= params[key] <= spec["high"], (name, key)
                else:
                    assert params[key] in spec["choices"], (name, key)
            study.tell(trial, 0.0)


def test_starting_trials_lie_inside_the_search_spaces():
    settings = regression_config()["regression_tuning"]
    for name, starts in settings["starting_trials"].items():
        space = settings["search_spaces"][name]
        for start in starts:
            assert set(start) == set(space), name
            for key, value in start.items():
                spec = space[key]
                if spec["type"] == "categorical":
                    assert value in spec["choices"], (name, key)
                else:
                    assert spec["low"] <= value <= spec["high"], (name, key)


def test_models_are_reproducible_and_accept_overrides():
    config = regression_config()
    forest = build_model(config, "random_forest", {"max_depth": 4})
    assert forest.get_params()["max_depth"] == 4
    assert forest.get_params()["random_state"] == config["random_state"]
    catboost = build_model(config, "catboost", {"depth": 3})
    assert catboost.get_params()["depth"] == 3


def test_scores_have_the_expected_keys():
    result = scores([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
    assert set(result) == {"rmse", "mae", "r2"}
    assert abs(result["rmse"] - (1 / 3) ** 0.5) < 1e-9
