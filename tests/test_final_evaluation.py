"""Check the one-time test guard and the final comparison table layout."""
import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd
from Python.final_evaluation import FinalTestRunner


class FinalEvaluationTests(unittest.TestCase):
    def test_test_set_is_scored_only_once(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / 'outputs').mkdir()
            (Path(root) / 'outputs/split_definition.json').write_text(json.dumps(
                {'date_col': 'issue_d', 'train_end': '2014-12', 'val_end': '2016-12'}))
            (Path(root) / 'outputs/predictor_plan.json').write_text(json.dumps(
                {'regression': {'numeric': ['loan_amnt'], 'categorical': []}}))
            runner = FinalTestRunner(root, Path(root) / 'out', Path(root) / 'models')
            (Path(root) / 'out/regression_test_scores.csv').write_text('model\nx\n')
            with self.assertRaises(RuntimeError):
                runner.run('regression')

    def test_final_table_averages_seeds(self):
        development = pd.DataFrame({'model': ['tree', 'mlp'], 'rmse_cv_mean': [2., 2.1]})
        scores = pd.DataFrame({'model': ['tree', 'mlp', 'mlp', 'mlp'], 'mae': [1., 1., 2., 3.],
                               'rmse': [2., 2., 3., 4.], 'r2': [.4, .4, .3, .2]})
        table = FinalTestRunner.final_table(development, scores, 'regression').set_index('model')
        self.assertAlmostEqual(table.loc['mlp', 'rmse_test'], 3.)
        self.assertAlmostEqual(table.loc['mlp', 'rmse_test_seed_std'], 1.)
        self.assertAlmostEqual(table.loc['tree', 'rmse_test'], 2.)


if __name__ == '__main__':
    unittest.main()
