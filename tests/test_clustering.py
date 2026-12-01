"""Check training-only conditioning, the elbow rule and label-invariant stability."""
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import pandas as pd
from Python.clustering import BorrowerClustering, ClusteringConfig, ClusteringPreprocessor


def borrowers(n, seed=0):
    rng = np.random.default_rng(seed)
    centre = rng.integers(0, 3, n)
    return pd.DataFrame({'fico_range_low': 650 + 50 * centre + rng.normal(0, 5, n),
                         'dti': 30 - 10 * centre + rng.normal(0, 1, n),
                         'credit_hist_months': 100 + 60 * centre + rng.normal(0, 5, n),
                         'revol_util': 80 - 30 * centre + rng.normal(0, 3, n),
                         'annual_inc': 30000 * (1 + centre) * rng.lognormal(0, 0.05, n),
                         'target_class': np.where(centre == 0, 2, 0),
                         'issue_d': pd.Timestamp('2014-01-01')})


class ClusteringTests(unittest.TestCase):
    def test_preprocessing_uses_training_statistics_only(self):
        train = pd.DataFrame({'a': [0., 1., 2., 3.], 'b': [1., 10., 100., np.nan]})
        pre = ClusteringPreprocessor(['a', 'b'], log_features=['b'], lower_quantile=0, upper_quantile=1).fit(train)
        Z = pre.transform(pd.DataFrame({'a': [1000.], 'b': [-5.]}))
        self.assertTrue(np.isfinite(Z).all())
        self.assertAlmostEqual(pre.bounds_.loc['upper', 'a'], 3.)
        # 1000 is clipped to the training maximum, so it maps to the largest training z-score
        self.assertAlmostEqual(Z[0, 0], pre.transform(train.iloc[[3]])[0, 0])

    def test_elbow_finds_bend(self):
        self.assertEqual(BorrowerClustering.elbow([1, 2, 3, 4, 5, 6], [100, 40, 15, 12, 10, 9]), 3)

    def test_recovers_clear_groups_and_is_stable(self):
        data = borrowers(3000)
        config = ClusteringConfig(sample_size=1500, k_values=(2, 3, 4), stability_runs=3,
                                  silhouette_sample=1000, kmeans_n_init=3, gmm_n_init=1)
        with tempfile.TemporaryDirectory() as out:
            clustering = BorrowerClustering(SimpleNamespace(), out, config)
            fit_rows = clustering.sample(data, 1500, 42)
            X = clustering.preprocessor().fit_transform(fit_rows)
            selections = clustering.select(clustering.sweep(X))
            self.assertEqual(selections['kmeans']['k'], 3)
            stability = clustering.stability(data, 'kmeans', selections['kmeans'])
            model = clustering.fit_selected('kmeans', selections['kmeans'], X)
            profile = clustering.profile(fit_rows, model.predict(X), 'kmeans')
        self.assertGreater(stability.ari.min(), 0.95)
        self.assertEqual(profile.n.sum(), len(fit_rows))
        self.assertAlmostEqual(profile.default_rate.max(), 1.0)


if __name__ == '__main__':
    unittest.main()
