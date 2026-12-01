"""Group-wise validation metrics for the fairness discussion (Notebook 11b).

Reuses saved validation predictions; nothing is refitted and no test rows are
read. Groups are descriptive: addr_state is aggregated to the four US Census
regions, and income quartiles use training-period cut points only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .modelling_setup import BaselineRunner

CENSUS_REGIONS = {
    'Northeast': ['CT', 'ME', 'MA', 'NH', 'RI', 'VT', 'NJ', 'NY', 'PA'],
    'Midwest': ['IL', 'IN', 'MI', 'OH', 'WI', 'IA', 'KS', 'MN', 'MO', 'NE', 'ND', 'SD'],
    'South': ['DE', 'DC', 'FL', 'GA', 'MD', 'NC', 'SC', 'VA', 'WV', 'AL', 'KY', 'MS', 'TN',
              'AR', 'LA', 'OK', 'TX'],
    'West': ['AZ', 'CO', 'ID', 'MT', 'NV', 'NM', 'UT', 'WY', 'AK', 'CA', 'HI', 'OR', 'WA'],
}
STATE_TO_REGION = {state: region for region, states in CENSUS_REGIONS.items() for state in states}


class FairnessReport:
    """Compare one saved model's validation metrics across borrower groups."""

    GROUPS = ('home_ownership', 'region', 'application_type', 'income_quartile')

    def __init__(self, setup, output_dir, min_group_size=1000):
        self.setup = setup
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.min_group_size = min_group_size
        self.metrics = BaselineRunner().metrics

    def groups(self, train, validation):
        """Group labels for validation rows; income cut points come from training only."""
        g = pd.DataFrame(index=validation.index)
        home = validation['home_ownership'].fillna('MISSING')
        g['home_ownership'] = home.where(home.isin(['MORTGAGE', 'RENT', 'OWN']), 'OTHER')
        g['region'] = validation['addr_state'].map(STATE_TO_REGION).fillna('Unknown')
        g['application_type'] = validation['application_type'].fillna('MISSING')
        edges = train['annual_inc'].quantile([0.25, 0.5, 0.75]).to_numpy()
        bins = np.concatenate([[-np.inf], edges, [np.inf]])
        quartile = pd.cut(validation['annual_inc'], bins, labels=['Q1 (lowest)', 'Q2', 'Q3', 'Q4 (highest)'])
        g['income_quartile'] = quartile.cat.add_categories('Missing').fillna('Missing').astype(str)
        return g

    def load_predictions(self, task, path):
        """Saved validation predictions joined back to their rows; targets must match."""
        train, validation = self.setup.load_development(task)
        target = 'int_rate' if task == 'regression' else 'target_class'
        predictions = pd.read_parquet(path).sort_values('partition_row').reset_index(drop=True)
        if len(predictions) != len(validation) or not np.array_equal(predictions.partition_row, np.arange(len(validation))):
            raise ValueError('Predictions do not cover the validation rows in order.')
        if not np.allclose(predictions[target].to_numpy(float), validation[target].to_numpy(float)):
            raise ValueError('Saved targets differ from the loaded validation targets.')
        return train, validation, predictions

    def evaluate(self, task, path, model_name):
        train, validation, predictions = self.load_predictions(task, path)
        target = 'int_rate' if task == 'regression' else 'target_class'
        groups = self.groups(train, validation)
        y = validation[target].to_numpy()
        pred = predictions['prediction'].to_numpy()
        prob = (predictions[[f'probability_{k}' for k in [0, 1, 2]]].to_numpy()
                if task == 'classification' else None)
        records = []
        for column in ['overall'] + list(self.GROUPS):
            labels = pd.Series('all', index=validation.index) if column == 'overall' else groups[column]
            for value, index in labels.groupby(labels).groups.items():
                rows = validation.index.get_indexer(index)
                record = dict(task=task, model=model_name, group=column, value=value, n=len(rows),
                              reported=len(rows) >= self.min_group_size)
                record.update(self.metrics(task, y[rows], pred[rows], None if prob is None else prob[rows]))
                if task == 'regression':
                    record['mean_residual'] = float(np.mean(y[rows] - pred[rows]))
                    record['mean_actual'] = float(np.mean(y[rows]))
                else:
                    for k, name in [(0, 'good'), (1, 'at_risk'), (2, 'default')]:
                        record[f'actual_{name}_rate'] = float(np.mean(y[rows] == k))
                        record[f'predicted_{name}_rate'] = float(np.mean(pred[rows] == k))
                        positive = y[rows] == k
                        record[f'recall_{name}'] = float(np.mean(pred[rows][positive] == k)) if positive.any() else np.nan
                records.append(record)
        table = pd.DataFrame(records)
        table.to_csv(self.output / f'{task}_{model_name}_group_metrics.csv', index=False)
        return table

    @staticmethod
    def gaps(table, metric, higher_is_better=True):
        """Largest minus smallest value of a metric across reported groups of each grouping."""
        reported = table[table.reported & table.group.ne('overall')]
        summary = reported.groupby('group')[metric].agg(['min', 'max'])
        summary['gap'] = summary['max'] - summary['min']
        worst = reported.groupby('group')[metric].idxmin() if higher_is_better else reported.groupby('group')[metric].idxmax()
        summary['worst_value'] = reported.loc[worst].set_index('group').value
        return summary.reset_index().assign(metric=metric)
