"""Borrower clustering for Notebook 11 (KMeans and Gaussian mixtures).

Clusters describe borrowers by credit profile only: the outcome class is never a
clustering input and is used afterwards to describe the groups. Winsorization,
log1p, imputation and scaling are fitted on the training-period sample only.
No held-out test data are loaded by this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


@dataclass
class ClusteringConfig:
    seed: int = 42
    features: tuple = ('fico_range_low', 'dti', 'credit_hist_months', 'revol_util', 'annual_inc')
    log_features: tuple = ('annual_inc',)
    sample_size: int = 50000
    validation_sample_size: int = 50000
    k_values: tuple = tuple(range(2, 11))
    kmeans_n_init: int = 10
    covariance_types: tuple = ('full', 'diag')
    gmm_n_init: int = 3
    silhouette_sample: int = 10000
    stability_runs: int = 10
    lower_quantile: float = 0.005
    upper_quantile: float = 0.995

    def to_dict(self):
        return asdict(self)


class ClusteringPreprocessor:
    """Clip, log-transform, impute and standardize with training statistics only.

    KMeans and GMM use Euclidean geometry, so a feature in dollars would dominate
    one measured in points without scaling. Clipping at training quantiles stops a
    few extreme incomes or DTIs from creating one-borrower clusters.
    """

    def __init__(self, features, log_features=(), lower_quantile=0.005, upper_quantile=0.995):
        self.features = list(features)
        self.log_features = [c for c in log_features if c in self.features]
        self.lower_quantile, self.upper_quantile = lower_quantile, upper_quantile

    def _condition(self, data):
        frame = data[self.features].astype(float).replace([np.inf, -np.inf], np.nan)
        frame = frame.clip(lower=self.bounds_.loc['lower'], upper=self.bounds_.loc['upper'], axis=1)
        for col in self.log_features:
            frame[col] = np.log1p(frame[col].where(frame[col] >= 0))
        return frame

    def fit(self, data):
        frame = data[self.features].astype(float).replace([np.inf, -np.inf], np.nan)
        bounds = frame.quantile([self.lower_quantile, self.upper_quantile])
        bounds.index = ['lower', 'upper']
        self.bounds_ = bounds
        conditioned = self._condition(data)
        self.imputer_ = SimpleImputer(strategy='median').fit(conditioned)
        self.scaler_ = StandardScaler().fit(self.imputer_.transform(conditioned))
        return self

    def transform(self, data):
        matrix = self.scaler_.transform(self.imputer_.transform(self._condition(data)))
        if not np.isfinite(matrix).all():
            raise ValueError('Nonfinite clustering input')
        return matrix

    def fit_transform(self, data):
        return self.fit(data).transform(data)


class BorrowerClustering:
    """Sweep KMeans and GMM, select a solution per family, test stability and describe groups."""

    def __init__(self, setup, output_dir, config=None):
        self.setup = setup
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.config = config or ClusteringConfig()

    # ------------------------------ data ---------------------------------
    def load(self):
        """Training (2007-2014) and validation (2015-2016) borrowers of the classification cohort."""
        train, validation = self.setup.load_development('classification')
        missing = set(self.config.features) - set(train.columns)
        if missing:
            raise ValueError(f'Clustering features not in the predictor plan: {sorted(missing)}')
        keep = list(self.config.features) + ['target_class', 'issue_d']
        return train[keep], validation[keep]

    def sample(self, data, size, seed):
        """Seeded rows without replacement, kept in chronological order."""
        if size >= len(data):
            return data.reset_index(drop=True)
        rows = np.sort(np.random.default_rng(seed).choice(len(data), size=size, replace=False))
        return data.iloc[rows].reset_index(drop=True)

    def preprocessor(self):
        c = self.config
        return ClusteringPreprocessor(c.features, c.log_features, c.lower_quantile, c.upper_quantile)

    # ------------------------------ models -------------------------------
    def build(self, family, k, covariance_type='full', seed=None):
        seed = self.config.seed if seed is None else seed
        if family == 'kmeans':
            return KMeans(n_clusters=k, n_init=self.config.kmeans_n_init, random_state=seed)
        if family == 'gmm':
            return GaussianMixture(n_components=k, covariance_type=covariance_type,
                                   n_init=self.config.gmm_n_init, random_state=seed)
        raise ValueError('family must be kmeans or gmm')

    def internal_scores(self, X, labels):
        """Silhouette (higher is better) on a seeded subsample, Davies-Bouldin (lower) and Calinski-Harabasz (higher)."""
        if len(np.unique(labels)) < 2:
            return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
        size = min(self.config.silhouette_sample, len(X))
        return dict(silhouette=silhouette_score(X, labels, sample_size=size, random_state=self.config.seed),
                    davies_bouldin=davies_bouldin_score(X, labels),
                    calinski_harabasz=calinski_harabasz_score(X, labels))

    def sweep(self, X):
        """Every k for KMeans and every k x covariance type for GMM, with internal measures."""
        records = []
        for k in self.config.k_values:
            model = self.build('kmeans', k).fit(X)
            labels = model.labels_
            records.append(dict(family='kmeans', k=k, covariance_type='', inertia=model.inertia_,
                                bic=np.nan, aic=np.nan, converged=True,
                                smallest_cluster_share=np.bincount(labels).min() / len(labels),
                                **self.internal_scores(X, labels)))
            for cov in self.config.covariance_types:
                model = self.build('gmm', k, cov).fit(X)
                labels = model.predict(X)
                records.append(dict(family='gmm', k=k, covariance_type=cov, inertia=np.nan,
                                    bic=model.bic(X), aic=model.aic(X), converged=model.converged_,
                                    smallest_cluster_share=np.bincount(labels, minlength=k).min() / len(labels),
                                    **self.internal_scores(X, labels)))
        return pd.DataFrame(records)

    @staticmethod
    def elbow(k_values, values):
        """k farthest from the straight line joining the first and last points (kneedle rule)."""
        k = np.asarray(k_values, dtype=float)
        v = np.asarray(values, dtype=float)
        kn = (k - k.min()) / (k.max() - k.min())
        vn = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else np.zeros_like(v)
        distance = np.abs((vn[-1] - vn[0]) * kn - (kn[-1] - kn[0]) * vn + kn[-1] * vn[0] - vn[-1] * kn[0])
        return int(k[np.argmax(distance)])

    def select(self, sweep):
        """KMeans: highest silhouette. GMM: covariance type with lowest BIC overall, k at its BIC elbow.

        BIC usually keeps falling with k on large samples, so the elbow gives the
        point where extra components stop paying off. Both rules use training data only.
        """
        km = sweep[sweep.family == 'kmeans']
        kmeans_k = int(km.sort_values(['silhouette', 'k'], ascending=[False, True]).iloc[0].k)
        gm = sweep[(sweep.family == 'gmm') & sweep.converged]
        cov = gm.sort_values('bic').iloc[0].covariance_type
        curve = gm[gm.covariance_type == cov].sort_values('k')
        gmm_k = self.elbow(curve.k, curve.bic)
        return {'kmeans': {'k': kmeans_k}, 'gmm': {'k': gmm_k, 'covariance_type': cov}}

    def fit_selected(self, family, parameters, X, seed=None):
        return self.build(family, parameters['k'], parameters.get('covariance_type', 'full'), seed).fit(X)

    @staticmethod
    def labels(model, X):
        return model.predict(X)

    # ---------------------------- stability ------------------------------
    def stability(self, data, family, parameters):
        """Refit on independent samples; compare labels on one fixed reference sample with ARI.

        ARI ignores label numbering, so cluster 0 in one run may be cluster 3 in
        another. Each run refits its own preprocessing, as a fresh analysis would.
        """
        c = self.config
        reference = self.sample(data, min(c.sample_size, len(data)), c.seed + 1000)
        runs = []
        for r in range(c.stability_runs):
            fit_rows = self.sample(data, c.sample_size, c.seed + r)
            pre = self.preprocessor().fit(fit_rows)
            model = self.fit_selected(family, parameters, pre.transform(fit_rows), seed=c.seed + r)
            runs.append(self.labels(model, pre.transform(reference)))
        pairs = [dict(family=family, run_a=a, run_b=b, ari=adjusted_rand_score(runs[a], runs[b]))
                 for a in range(len(runs)) for b in range(a + 1, len(runs))]
        return pd.DataFrame(pairs)

    # --------------------------- description -----------------------------
    def profile(self, data, labels, family):
        """Size, original-unit feature medians and outcome shares per cluster (outcomes are not inputs)."""
        frame = data.copy()
        frame['cluster'] = labels
        table = frame.groupby('cluster').agg(
            n=('target_class', 'size'),
            **{f'median_{c}': (c, 'median') for c in self.config.features},
            good_rate=('target_class', lambda s: (s == 0).mean()),
            at_risk_rate=('target_class', lambda s: (s == 1).mean()),
            default_rate=('target_class', lambda s: (s == 2).mean()),
        ).reset_index()
        table.insert(1, 'share', table.n / table.n.sum())
        table.insert(0, 'family', family)
        return table.sort_values('default_rate').reset_index(drop=True)

    def temporal_check(self, train_profile, validation_profile):
        """Do the training-period groups keep their size and default ordering in 2015-2016?"""
        cols = ['family', 'cluster', 'share', 'default_rate']
        merged = train_profile[cols].merge(validation_profile[cols], on=['family', 'cluster'],
                                           how='outer', suffixes=('_train', '_validation'))
        merged['share_change'] = merged.share_validation - merged.share_train
        merged['default_rate_change'] = merged.default_rate_validation - merged.default_rate_train
        return merged

    # ------------------------------- run ---------------------------------
    def run(self):
        c = self.config
        train, validation = self.load()
        fit_rows = self.sample(train, c.sample_size, c.seed)
        pre = self.preprocessor().fit(fit_rows)
        X = pre.transform(fit_rows)

        sweep = self.sweep(X)
        sweep.to_csv(self.output / 'sweep.csv', index=False)
        selections = self.select(sweep)
        (self.output / 'selection.json').write_text(json.dumps(
            {'source': 'training-period sample only', 'kmeans_rule': 'highest silhouette',
             'gmm_rule': 'lowest-BIC covariance type, k at BIC elbow', 'models': selections}, indent=2))

        validation_rows = self.sample(validation, c.validation_sample_size, c.seed)
        Z = pre.transform(validation_rows)
        models, profiles, temporal, stability = {}, [], [], []
        for family, parameters in selections.items():
            model = self.fit_selected(family, parameters, X)
            models[family] = model
            train_profile = self.profile(fit_rows, self.labels(model, X), family)
            validation_profile = self.profile(validation_rows, self.labels(model, Z), family)
            profiles.append(train_profile.assign(partition='train'))
            profiles.append(validation_profile.assign(partition='validation'))
            temporal.append(self.temporal_check(train_profile, validation_profile))
            stability.append(self.stability(train, family, parameters))
            print(f'{family} {parameters}: fitted, profiled and stability-tested', flush=True)

        profiles = pd.concat(profiles, ignore_index=True)
        temporal = pd.concat(temporal, ignore_index=True)
        stability = pd.concat(stability, ignore_index=True)
        stability_summary = stability.groupby('family').ari.agg(['mean', 'std', 'min']).reset_index()
        profiles.to_csv(self.output / 'profiles.csv', index=False)
        temporal.to_csv(self.output / 'temporal_check.csv', index=False)
        stability.to_csv(self.output / 'stability_pairs.csv', index=False)
        stability_summary.to_csv(self.output / 'stability_summary.csv', index=False)

        bundle = dict(models=models, preprocessing=pre, features=list(c.features),
                      selections=selections, config=c.to_dict(), split=self.setup.split_config,
                      stage='development: training-period sample; outcomes used only to describe clusters')
        path = self.output / 'clustering_models.joblib'
        joblib.dump(bundle, path, compress=3)
        restored = joblib.load(path)
        for family, model in models.items():
            check = restored['preprocessing'].transform(fit_rows.iloc[:20])
            np.testing.assert_array_equal(restored['models'][family].predict(check), model.predict(X[:20]))
        (self.output / 'experiment_config.json').write_text(json.dumps(
            {'configuration': c.to_dict(), 'split': self.setup.split_config,
             'n_train_available': len(train), 'n_fit': len(fit_rows),
             'n_validation_profiled': len(validation_rows),
             'test_policy': 'No test rows read'}, indent=2))
        return dict(sweep=sweep, selections=selections, models=models, preprocessing=pre,
                    fit_rows=fit_rows, X=X, validation_rows=validation_rows, Z=Z,
                    profiles=profiles, temporal=temporal, stability=stability,
                    stability_summary=stability_summary)
