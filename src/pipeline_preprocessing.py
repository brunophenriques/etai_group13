"""Orchestrator O1 - Shared feature lifecycle across stages 04-08.

Owns repeated training fits and frozen query transforms; it is not a thirteenth
sequential stage.

Shared fitted model features for evaluation, tuning and label-free prediction.
"""

from copy import deepcopy

from src.feature_transformer import fit_feature_transformer, apply_feature_transformer
from src.fold_preprocessing import NumericFeaturePreprocessor
from src.outliers import build_anomaly_scorer
from src.feature_selection import run_feature_selection, apply_consensus_selection


class FittedTaskFeatures:
    """Own the reusable stages shared by evaluation, tuning, and prediction.

    Parameters:
        config: Configuration deep-copied to preserve the fitted feature contract.
        task: classification or regression.

    Attributes:
        numeric, transformer, columns, anomaly: Fitted preparation state.
        training_mask_/training_index_: Eligible supervised rows. selection_:
        Classification votes or None. selected_features_: Final ordered names.

    Notes:
        Regression fits numeric state on the whole training portion but
        encoding/scaling/detection on known-spend returners. Classification selection
        is never applied to regression.
    """

    def __init__(self, config, task):
        if task not in {"classification", "regression"}:
            raise ValueError("Unsupported task: " + task)
        self.config = deepcopy(config)
        self.task = task

    def fit_transform(self, train):
        """Fit shared feature stages and return eligible training predictors.

        Parameters:
            train: Raw training frame including the task labels and configured predictors.

        Returns:
            DataFrame: Final numeric matrix, restricted to eligible training rows.

        Notes:
            Fits numeric preparation before eligibility masking, then encoding, optional
            anomaly scoring, and classification consensus. Raw training rows are passed to
            RFECV so inner statistics can be refitted safely; no eligible rows raises.
        """
        cfg = self.config
        columns = cfg["columns"]
        self.numeric = NumericFeaturePreprocessor(cfg, self.task).fit(train)
        prepared = self.numeric.transform(train)
        if self.task == "regression":
            mask = (train[columns["classification_target"]].eq(1)
                    & train[columns["regression_target"]].notna())
        else:
            mask = train[columns["classification_target"]].isin([0, 1])
        self.training_mask_ = mask.to_numpy()
        self.training_index_ = train.index[mask]
        raw_train = train.loc[mask]
        if raw_train.empty:
            raise ValueError("No eligible training rows for " + self.task)
        prepared = prepared.loc[mask]
        self.transformer, self.columns = fit_feature_transformer(prepared, cfg, task=self.task)
        X = apply_feature_transformer(prepared, self.transformer, self.columns, cfg)
        self.anomaly = build_anomaly_scorer(cfg)
        if self.anomaly is not None:
            X = self.anomaly.fit_transform(X)
        self.n_features_before_selection_ = X.shape[1]
        self.selection_ = None
        settings = cfg["preprocessing"]["feature_selection"]
        if (settings.get("enabled", False)
                and settings.get("consensus", {}).get("enabled", False)
                and (self.task == "classification" or "invalid_values" in cfg["preprocessing"])):
            date = cfg["preprocessing"]["date_features"]["source_column"]
            if self.task == "regression":
                import numpy as np
                from src.regression_feature_selection import run_feature_selection as regression_selection
                target = np.log1p(raw_train[columns["regression_target"]])
                self.selection_ = regression_selection(
                    X, target, raw_train[date], cfg, raw_train_fold=raw_train, task="regression"
                )
            else:
                target = raw_train[columns["classification_target"]]
                self.selection_ = run_feature_selection(
                    X, target, raw_train[date], cfg, raw_train_fold=raw_train
                )
            X, _ = apply_consensus_selection(X, X, self.selection_, cfg)
        self.selected_features_ = list(X.columns)
        return X

    def transform(self, frame):
        """Transform every query row using the frozen training feature contract.

        Parameters:
            frame: Raw query predictors; either target column may be absent.

        Returns:
            DataFrame: Final selected features in saved order, retaining query row
            indices.

        Notes:
            No fitting, label-based filtering, or selector rerun occurs. Uses saved column
            names so inference cannot silently alter the estimator schema.
        """
        X = apply_feature_transformer(
            self.numeric.transform(frame), self.transformer, self.columns, self.config
        )
        if self.anomaly is not None:
            X = self.anomaly.transform(X)
        return X.loc[:, self.selected_features_].copy()
