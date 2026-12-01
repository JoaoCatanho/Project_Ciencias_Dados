"""Check that ratio conditioning bounds unseen extremes using training quantiles only."""
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from Python.conditioned_ridge import ConditionedRidgeFactory, RatioConditioner


class ConditionedRidgeTests(unittest.TestCase):
    def test_extreme_ratio_cannot_explode_prediction(self):
        rng = np.random.default_rng(0)
        train = pd.DataFrame({'loan_to_income': rng.uniform(0.05, 0.5, 500), 'term': rng.choice([36., 60.], 500)})
        y = 10 + 20 * train.loan_to_income + 0.05 * train.term
        pre = RatioConditioner(['loan_to_income', 'term'], [], 'regression').fit(train)
        model = Ridge(alpha=1.0).fit(pre.transform(train), y)
        extreme = pd.DataFrame({'loan_to_income': [35000.], 'term': [36.]})
        self.assertLess(model.predict(pre.transform(extreme))[0], y.max() + 1)
        self.assertAlmostEqual(pre.bounds_.loc[0.995, 'loan_to_income'], train.loan_to_income.quantile(0.995))

    def test_negative_log_input_becomes_missing_then_imputed(self):
        train = pd.DataFrame({'annual_inc': [10., 100., 1000.]})
        pre = RatioConditioner(['annual_inc'], [], 'regression').fit(train)
        self.assertTrue(np.isfinite(pre.transform(pd.DataFrame({'annual_inc': [-1.]}))).all())

    def test_only_ridge_candidates(self):
        families = {family for family, _ in ConditionedRidgeFactory().candidates('regression')}
        self.assertEqual(families, {'ridge'})
        with self.assertRaises(ValueError):
            ConditionedRidgeFactory().candidates('classification')


if __name__ == '__main__':
    unittest.main()
