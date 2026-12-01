"""Ridge with training-fitted winsorization and log1p of ratio/amount features (Notebook 08b).

Notebook 08 showed that Ridge predicted up to 48,334% on a few joint applications
whose primary income is about $1: loan_to_income reaches values never seen in
training and a linear model extrapolates without limit. This module refits the
same Ridge candidates after clipping every numeric predictor to its training
0.5%/99.5% quantiles and taking log1p of heavy-tailed nonnegative columns, the
same conditioning Notebook 10 uses for the neural network. Notebook 08 results
are kept unchanged; this is a declared revision, selected by training CV only.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd

from .preprocessing import LendingClubPreprocessor
from .supervised_models import (SupervisedExperimentConfig, SupervisedExperimentRunner,
                                SupervisedModelFactory)


class RatioConditioner:
    """Clip to training quantiles, log1p heavy tails, then the shared imputer/scaler/encoder.

    Same column list and quantiles as ``NeuralPreprocessor`` in deep_learning.py,
    written without PyTorch so Ridge does not depend on it.
    """
    LOG_COLUMNS = ('annual_inc', 'loan_amnt', 'revol_bal', 'tot_cur_bal', 'tot_hi_cred_lim',
                   'bc_open_to_buy', 'loan_to_income', 'dti_x_loan_to_income', 'bc_pressure',
                   'installment_burden', 'loan_per_term', 'rate_burden')

    def __init__(self, numeric, categorical, task, lower_quantile=0.005, upper_quantile=0.995):
        self.numeric, self.categorical, self.task = list(numeric), list(categorical), task
        self.lower_quantile, self.upper_quantile = lower_quantile, upper_quantile
        self.log_columns = [c for c in self.numeric if c in self.LOG_COLUMNS]

    def _prepare(self, data):
        frame = data[self.numeric + self.categorical].copy()
        frame[self.numeric] = frame[self.numeric].astype(float).replace([np.inf, -np.inf], np.nan)
        for col in self.log_columns:
            frame[col] = frame[col].where(frame[col] >= 0)
        return frame

    def _condition(self, frame):
        frame = frame.copy()
        frame[self.numeric] = frame[self.numeric].clip(
            lower=self.bounds_.iloc[0], upper=self.bounds_.iloc[1], axis=1)
        for col in self.log_columns:
            frame[col] = np.log1p(frame[col])
        return frame

    def fit(self, data):
        frame = self._prepare(data)
        self.bounds_ = frame[self.numeric].quantile([self.lower_quantile, self.upper_quantile])
        self.preprocessor_ = LendingClubPreprocessor(self.numeric, self.categorical, self.task)
        self.preprocessor_.fit(self._condition(frame))
        return self

    def transform(self, data):
        return self.preprocessor_.transform(self._condition(self._prepare(data)))

    def fit_transform(self, data):
        return self.fit(data).transform(data)


class ConditionedRidgeFactory(SupervisedModelFactory):
    """Only the Ridge candidates of Notebook 08, so results are directly comparable."""

    def candidates(self, task):
        if task != 'regression':
            raise ValueError('Conditioned Ridge is a regression-only revision.')
        return [(family, p) for family, p in super().candidates(task) if family == 'ridge']


class ConditionedRidgeRunner(SupervisedExperimentRunner):
    """Notebook 08's CV/selection/validation loop with RatioConditioner as preprocessing."""

    def __init__(self, setup, output_dir, config=None, protocol=None):
        super().__init__(setup, output_dir, config or SupervisedExperimentConfig(), protocol)
        self.factory = ConditionedRidgeFactory(self.config)

    def prepare(self, task, training, evaluation):
        columns = self.setup.predictors(task)
        plan = self.setup.predictor_plan[task]
        pre = RatioConditioner(plan['numeric'], plan['categorical'], task)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            X = pre.fit_transform(training[columns])
            Z = pre.transform(evaluation[columns])
        if not np.isfinite(X).all() or not np.isfinite(Z).all():
            raise ValueError('Preprocessed predictors must be finite.')
        notes = ' | '.join(dict.fromkeys(str(w.message) for w in captured))
        return pre, X, Z, notes

    def _save_interpretation(self, task, family, model, pre):
        super()._save_interpretation(task, family, model, pre.preprocessor_)

    def run(self, task='regression'):
        if task != 'regression':
            raise ValueError('Conditioned Ridge is a regression-only revision.')
        return super().run(task)
