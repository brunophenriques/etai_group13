"""Checks for the constrained selection policy within temporal tuning."""

import unittest
from unittest.mock import patch

from sklearn.ensemble import RandomForestClassifier

from src.data_loader import load_config
from src.models import build_models
from src.tune_models import (
    configure_regularization, search_parameters, select_regularized_trial, validate_search_space,
)


class RegularizationTuningTests(unittest.TestCase):
    def test_analysis_profiles_do_not_require_a_legacy_search_space(self):
        for name in ("hist_gradient_boosting", "logistic_regression"):
            with self.subTest(model=name):
                original = load_config()
                settings = original["hyperparameter_tuning"]
                settings["model"] = name
                settings["search_space"].pop(name, None)
                config = configure_regularization(original, finalist_analysis=True)
                validate_search_space(build_models(config)[name], config["hyperparameter_tuning"])
                self.assertNotIn(name, settings["search_space"])

    def test_prefers_low_gap_within_tolerance(self):
        trials = [
            {"trial": 1, "eligible": True, "inner_f1_mean": 0.750, "inner_abs_f1_gap_mean": 0.03},
            {"trial": 2, "eligible": True, "inner_f1_mean": 0.746, "inner_abs_f1_gap_mean": 0.02},
            {"trial": 3, "eligible": True, "inner_f1_mean": 0.744, "inner_abs_f1_gap_mean": 0.01},
            {"trial": 4, "eligible": False, "inner_f1_mean": 0.760, "inner_abs_f1_gap_mean": 0.01},
            {"trial": 5, "eligible": True, "inner_f1_mean": 0.747, "inner_abs_f1_gap_mean": 0.02},
        ]
        self.assertIs(select_regularized_trial(trials, 0.005), trials[4])

    @patch("src.tune_models.score_candidate", return_value=([0.78, 0.81], [0.74, 0.75]))
    def test_no_candidate_if_any_training_fold_exceeds_ceiling(self, score):
        original = load_config()
        original["hyperparameter_tuning"]["model"] = "random_forest"
        config = configure_regularization(original)
        config["hyperparameter_tuning"]["optuna"]["n_trials"] = 2
        params, inner_f1, trials = search_parameters(RandomForestClassifier(), [], config, 2020)

        self.assertIsNone(params)
        self.assertNotEqual(inner_f1, inner_f1)  # No inner score for the baseline fallback.
        self.assertEqual(len(trials), 2)
        self.assertTrue(all(not trial["eligible"] and not trial["selected"] for trial in trials))
        starting_trials = config["hyperparameter_tuning"]["regularization"]["models"]["random_forest"]["starting_trials"]
        self.assertEqual([call.args[1] for call in score.call_args_list], starting_trials)
        self.assertTrue(original["hyperparameter_tuning"]["threshold_optimization"]["enabled"])

    @patch("src.tune_models.score_candidate")
    def test_finalist_analysis_selects_by_validation_only(self, score):
        score.side_effect = [
            ([0.98, 0.96], [0.76, 0.75]),
            ([0.77, 0.78], [0.73, 0.74]),
        ]
        original = load_config()
        original["hyperparameter_tuning"]["model"] = "random_forest"
        config = configure_regularization(original, finalist_analysis=True)
        config["hyperparameter_tuning"]["optuna"]["n_trials"] = 2
        params, inner_f1, trials = search_parameters(RandomForestClassifier(), [], config, 2020)

        self.assertEqual(params, {"max_depth": 5, "min_samples_leaf": 25})
        self.assertAlmostEqual(inner_f1, 0.755)
        self.assertTrue(trials[0]["selected"])
        self.assertTrue(all(trial["eligible"] for trial in trials))
        self.assertEqual(len(config["preprocessing"]["feature_engineering"]["features"]), 13)


if __name__ == "__main__":
    unittest.main()
