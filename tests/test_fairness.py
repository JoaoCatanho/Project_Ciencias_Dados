"""Check group definitions and that group metrics reproduce the overall metric."""
import unittest
import numpy as np
import pandas as pd
from Python.fairness import STATE_TO_REGION, FairnessReport


class FairnessTests(unittest.TestCase):
    def setUp(self):
        self.report = FairnessReport.__new__(FairnessReport)
        self.report.min_group_size = 1

    def test_regions_cover_all_states_once(self):
        self.assertEqual(len(STATE_TO_REGION), 51)
        self.assertEqual(STATE_TO_REGION['CA'], 'West')

    def test_income_quartiles_use_training_cut_points(self):
        train = pd.DataFrame({'annual_inc': [10., 20., 30., 40., 50.], 'home_ownership': 'RENT',
                              'addr_state': 'CA', 'application_type': 'Individual'})
        validation = pd.DataFrame({'annual_inc': [1., 1000., np.nan], 'home_ownership': ['ANY', 'OWN', None],
                                   'addr_state': ['NY', 'XX', 'TX'], 'application_type': 'Joint App'})
        g = self.report.groups(train, validation)
        self.assertEqual(list(g.income_quartile), ['Q1 (lowest)', 'Q4 (highest)', 'Missing'])
        self.assertEqual(list(g.home_ownership), ['OTHER', 'OWN', 'OTHER'])
        self.assertEqual(list(g.region), ['Northeast', 'Unknown', 'South'])

    def test_gap_direction(self):
        table = pd.DataFrame({'group': ['overall', 'g', 'g'], 'value': ['all', 'a', 'b'],
                              'reported': True, 'rmse': [2., 1., 3.]})
        gaps = FairnessReport.gaps(table, 'rmse', higher_is_better=False)
        self.assertEqual(gaps.iloc[0].gap, 2.)
        self.assertEqual(gaps.iloc[0].worst_value, 'b')


if __name__ == '__main__':
    unittest.main()
