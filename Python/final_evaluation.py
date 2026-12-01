"""Final model comparison and one-time held-out test evaluation (Notebook 12).

Development comparison tables reuse the saved training-CV and validation scores
of Notebooks 06-10 and 08b; nothing is re-selected. Each selected model is then
refitted once on the whole development period (training + validation,
2007-2016) with its frozen hyperparameters and scored once on the test period
(2017-2018). A guard refuses to score the test set a second time unless forced.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import gc
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from .conditioned_ridge import ConditionedRidgeRunner
from .ensemble_models import EnsembleExperimentRunner
from .knn import KNNClassifierScratch, KNNRegressorScratch
from .knn_experiments import KNNExperimentConfig, KNNExperimentRunner
from .modelling_setup import BaselineRunner, ModellingDataSetup
from .preprocessing import LendingClubPreprocessor
from .supervised_models import SupervisedExperimentRunner

REGRESSION_METRICS = ['mae', 'rmse', 'r2']
CLASSIFICATION_METRICS = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro',
                          'precision_micro', 'recall_micro', 'f1_micro', 'auc_macro_ovr', 'auc_micro_ovr']


def target_of(task):
    return 'int_rate' if task == 'regression' else 'target_class'


def metrics_of(task):
    return REGRESSION_METRICS if task == 'regression' else CLASSIFICATION_METRICS


@dataclass
class FinalEvaluationConfig:
    seed: int = 42
    blas_threads: int = 2
    neural_seeds: tuple = (42, 43, 44)
    min_month_size: int = 1000

    def to_dict(self):
        return asdict(self)


class FinalDataSetup(ModellingDataSetup):
    """Development period (training + validation) and the held-out test period."""

    def load_final(self, task):
        target = target_of(task)
        columns = self.predictors(task) + [target, 'issue_d']
        test_start = pd.Timestamp(self.split_config['val_end']) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)
        train, validation = self.load_development(task)
        development = pd.concat([train, validation], ignore_index=True)
        test = pd.read_parquet(
            self.root / f'data/processed/accepted_{task}_fe.parquet',
            columns=columns, filters=[('issue_d', '>=', test_start)],
        ).sort_values('issue_d', kind='stable').reset_index(drop=True)
        if test.empty or test['issue_d'].isna().any() or test[target].isna().any():
            raise ValueError('Test dates and targets must be present and complete.')
        if not development.issue_d.max() < test.issue_d.min():
            raise ValueError('Development and test periods overlap.')
        if task == 'classification':
            test[target] = test[target].astype(int)
        return development, test


class ModelCatalogue:
    """The configuration each family selected by training CV, read from saved outputs."""

    def __init__(self, root):
        self.outputs = Path(root) / 'outputs'

    def _json(self, *parts):
        return json.loads((self.outputs.joinpath(*parts)).read_text())

    def selected(self, task):
        sup = self._json('supervised', f'{task}_selection.json')['models']
        ens = self._json('ensembles', f'{task}_selection.json')['models']
        knn = self._json('knn', f'{task}_selection.json')
        mlp = self._json('deep_learning', f'{task}_selection.json')['parameters']
        models = ([dict(name='dummy_mean', group='baseline', family='dummy', parameters={'strategy': 'mean'}),
                   dict(name='dummy_median', group='baseline', family='dummy', parameters={'strategy': 'median'})]
                  if task == 'regression' else
                  [dict(name='dummy_most_frequent', group='baseline', family='dummy', parameters={'strategy': 'most_frequent'}),
                   dict(name='dummy_prior', group='baseline', family='dummy', parameters={'strategy': 'prior'})])
        models.append(dict(name='knn_scratch', group='kNN (NumPy)', family='knn',
                           parameters={'k': int(knn['k']), 'weights': knn['weights']}))
        if task == 'regression':
            ridge = self._json('supervised_conditioned_ridge', 'regression_selection.json')['models']['ridge']
            models.append(dict(name='ridge_conditioned', group='non-ensemble', family='ridge', parameters=ridge))
        else:
            models.append(dict(name='logistic', group='non-ensemble', family='logistic', parameters=sup['logistic']))
        models += [dict(name='decision_tree', group='non-ensemble', family='decision_tree', parameters=sup['decision_tree']),
                   dict(name='random_forest', group='bagging', family='random_forest', parameters=ens['random_forest']),
                   dict(name='hist_gradient_boosting', group='boosting', family='hist_gradient_boosting',
                        parameters=ens['hist_gradient_boosting']),
                   dict(name='mlp', group='deep learning', family='mlp', parameters=mlp)]
        return models


class ComparisonTables:
    """CV mean ± std and validation scores of every selected model from saved outputs."""

    def __init__(self, root):
        self.outputs = Path(root) / 'outputs'
        self.catalogue = ModelCatalogue(root)

    def _read(self, *parts):
        return pd.read_csv(self.outputs.joinpath(*parts))

    def _rows(self, task, model):
        """Saved CV and validation rows of one selected model (one row per fold or seed)."""
        name, p = model['name'], model['parameters']
        key = json.dumps(p, sort_keys=True)
        if model['family'] == 'dummy':
            t = self._read('modelling_setup', 'baseline_scores.csv')
            return t[(t.task == task) & (t.model == name)]
        if model['family'] == 'knn':
            cv = self._read('knn', f'{task}_cv_scores.csv')
            val = self._read('knn', f'{task}_validation_scores.csv')
            pick = lambda t: t[(t.model == 'knn_scratch') & (t.k == p['k']) & (t.weights == p['weights'])]
            return pd.concat([pick(cv), pick(val)])
        if model['family'] == 'mlp':
            cv = self._read('deep_learning', f'{task}_cv_scores.csv')
            val = self._read('deep_learning', f'{task}_validation_scores.csv')
            return pd.concat([cv[cv.parameters == key], val])
        folder = {'ridge': 'supervised_conditioned_ridge', 'logistic': 'supervised', 'decision_tree': 'supervised',
                  'random_forest': 'ensembles', 'hist_gradient_boosting': 'ensembles'}[model['family']]
        cv = self._read(folder, f'{task}_cv_scores.csv')
        val = self._read(folder, f'{task}_validation_scores.csv')
        pick = lambda t: t[(t.model == model['family']) & (t.parameters == key)]
        return pd.concat([pick(cv), pick(val)])

    def development(self, task):
        records = []
        for model in self.catalogue.selected(task):
            rows = self._rows(task, model)
            cv = rows[rows.partition.astype(str).str.startswith('cv_')]
            val = rows[rows.partition == 'validation']
            if len(cv) == 0 or len(val) == 0:
                raise ValueError(f'Missing saved CV or validation scores for {model["name"]}')
            record = dict(model=model['name'], group=model['group'],
                          parameters=json.dumps(model['parameters'], sort_keys=True),
                          n_cv_folds=len(cv), n_validation_runs=len(val))
            for m in metrics_of(task):
                record[f'{m}_cv_mean'] = cv[m].mean()
                record[f'{m}_cv_std'] = cv[m].std()
                record[f'{m}_validation'] = val[m].mean()
            records.append(record)
        return pd.DataFrame(records)

    def clustering(self):
        """Selected clustering solutions with internal measures and stability."""
        sweep = self._read('clustering', 'sweep.csv')
        stability = self._read('clustering', 'stability_summary.csv').set_index('family')
        selection = json.loads((self.outputs / 'clustering' / 'selection.json').read_text())['models']
        records = []
        for family, p in selection.items():
            mask = (sweep.family == family) & (sweep.k == p['k'])
            if family == 'gmm':
                mask &= sweep.covariance_type == p['covariance_type']
            row = sweep[mask].iloc[0]
            records.append(dict(family=family, k=p['k'], covariance_type=p.get('covariance_type', ''),
                                silhouette=row.silhouette, davies_bouldin=row.davies_bouldin,
                                calinski_harabasz=row.calinski_harabasz,
                                smallest_cluster_share=row.smallest_cluster_share,
                                stability_ari_mean=stability.loc[family, 'mean'],
                                stability_ari_std=stability.loc[family, 'std']))
        return pd.DataFrame(records)


class FinalTestRunner:
    """Refit every selected model on 2007-2016 and score the 2017-2018 test period once."""

    def __init__(self, root, output_dir, models_dir, config=None):
        self.root = Path(root)
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.models = Path(models_dir)
        self.models.mkdir(parents=True, exist_ok=True)
        self.config = config or FinalEvaluationConfig()
        self.setup = FinalDataSetup(root)
        self.catalogue = ModelCatalogue(root)
        self.metrics = BaselineRunner().metrics

    # ------------------------------ fitting ------------------------------
    def _fit_predict(self, task, model, development, test):
        """Return (prediction, probabilities or None, saved bundle or None, n_train, extra info)."""
        family, p = model['family'], model['parameters']
        target = target_of(task)
        y = development[target].to_numpy()
        if family == 'dummy':
            est = (DummyRegressor(**p) if task == 'regression'
                   else DummyClassifier(random_state=self.config.seed, **p))
            est.fit(np.zeros((len(development), 1)), y)
            placeholder = np.zeros((len(test), 1))
            prob = None
            if task == 'classification':
                prob = np.zeros((len(test), 3))
                prob[:, est.classes_.astype(int)] = est.predict_proba(placeholder)
            return est.predict(placeholder), prob, dict(model=est), len(development), {}
        if family == 'knn':
            helper = KNNExperimentRunner(self.setup, self.output / 'knn_work', KNNExperimentConfig(seed=self.config.seed))
            # Same budget and sampler as Notebook 07; seed offset 200 marks the final refit.
            sample = development.iloc[helper.sample_indices(development, task, self.config.seed + 200)]
            plan = self.setup.predictor_plan[task]
            pre = LendingClubPreprocessor(plan['numeric'], plan['categorical'], task=task)
            predictors = self.setup.predictors(task)
            X = pre.fit_transform(sample[predictors])
            Z = pre.transform(test[predictors])
            cls = KNNRegressorScratch if task == 'regression' else KNNClassifierScratch
            est = cls(n_neighbors=p['k'], weights=p['weights'], batch_size=helper.config.batch_size)
            est.fit(X, sample[target].to_numpy())
            with threadpool_limits(limits=self.config.blas_threads, user_api='blas'):
                if task == 'regression':
                    return est.predict(Z), None, dict(model=est, preprocessing=pre), len(sample), {}
                prob = np.zeros((len(Z), 3))
                prob[:, est.classes_.astype(int)] = est.predict_proba(Z)
            return prob.argmax(axis=1), prob, dict(model=est, preprocessing=pre), len(sample), {}
        if family == 'mlp':
            from .deep_learning_experiments import NeuralExperimentRunner  # PyTorch only when needed
            runner = NeuralExperimentRunner(self.root, self.output / 'mlp_work')
            predictions, info = [], {}
            for seed in self.config.neural_seeds:
                with threadpool_limits(limits=runner.config.threads):
                    row, bundle, prediction = runner.fit_partition(task, development, test, p, seed, 'test')
                bundle.save(self.models / f'{task}_mlp_seed{seed}',
                            dict(task=task, parameters=p, seed=seed, selected_epochs=row['selected_epochs'],
                                 split=self.setup.split_config, predictors=self.setup.predictor_plan[task],
                                 stage='final: trained on 2007-2016, scored once on 2017-2018'))
                predictions.append(prediction)
                info[f'seed{seed}_epochs'] = row['selected_epochs']
                n_train = row['n_train']
            return predictions, None, None, n_train, info
        if family == 'ridge':
            runner = ConditionedRidgeRunner(self.setup, self.output / 'work')
        elif family in ('logistic', 'decision_tree'):
            runner = SupervisedExperimentRunner(self.setup, self.output / 'work')
        else:
            runner = EnsembleExperimentRunner(self.setup, self.output / 'work')
        # Preprocessing is fitted on the development rows only, then applied to test.
        pre, X, Z, _ = runner.prepare(task, development, test)
        _, est, prediction, prob = runner.fit_and_score(task, family, p, X, y, Z, test[target].to_numpy())
        del X, Z
        return prediction, prob, dict(model=est, preprocessing=pre), len(development), {}

    # ------------------------------ scoring ------------------------------
    def _monthly(self, task, test, prediction, prob, name):
        target = target_of(task)
        primary = 'rmse' if task == 'regression' else 'f1_macro'
        rows = []
        months = test.issue_d.dt.to_period('M')
        for month, index in test.groupby(months).groups.items():
            rows_idx = test.index.get_indexer(index)
            if len(rows_idx) < self.config.min_month_size:
                continue
            score = self.metrics(task, test[target].to_numpy()[rows_idx], prediction[rows_idx],
                                 None if prob is None else prob[rows_idx])
            rows.append(dict(model=name, month=str(month), n=len(rows_idx), **{primary: score[primary]}))
        return pd.DataFrame(rows)

    def run(self, task, force=False):
        target = target_of(task)
        scores_path = self.output / f'{task}_test_scores.csv'
        if scores_path.exists() and not force:
            raise RuntimeError(f'{scores_path.name} exists: the test set was already scored once. '
                               'Read the saved results instead; pass force=True only to reproduce them exactly.')
        development, test = self.setup.load_final(task)
        y_test = test[target].to_numpy()
        records, monthly, confusions = [], [], {}
        for model in self.catalogue.selected(task):
            name = model['name']
            started = perf_counter()
            prediction, prob, bundle, n_train, info = self._fit_predict(task, model, development, test)
            seconds = perf_counter() - started
            runs = prediction if isinstance(prediction, list) else [prediction]
            for run, pred in enumerate(runs):
                if task == 'classification' and np.ndim(pred) == 2:
                    prob, pred = pred, pred.argmax(axis=1)
                score = self.metrics(task, y_test, pred, prob)
                record = dict(task=task, model=name, group=model['group'],
                              parameters=json.dumps(model['parameters'], sort_keys=True),
                              run=run, n_train=n_train, n_test=len(test), fit_predict_seconds=seconds, **score, **info)
                if task == 'classification':
                    for label in [0, 1, 2]:
                        truth = y_test == label
                        record[f'recall_class_{label}'] = float(np.mean(pred[truth] == label)) if truth.any() else np.nan
                        record[f'precision_class_{label}'] = float(np.mean(truth[pred == label])) if (pred == label).any() else np.nan
                records.append(record)
                if run == 0:
                    frame = test[['issue_d', target]].copy()
                    frame['prediction'] = pred
                    if prob is not None:
                        for label in [0, 1, 2]:
                            frame[f'probability_{label}'] = prob[:, label]
                    frame.to_parquet(self.output / f'{task}_{name}_test_predictions.parquet', index=False)
                    monthly.append(self._monthly(task, test, pred, prob, name))
                    if task == 'classification':
                        confusions[name] = confusion_matrix(y_test, pred, labels=[0, 1, 2])
            if bundle is not None:
                bundle.update(predictors=self.setup.predictors(task), task=task, target=target,
                              parameters=model['parameters'], split=self.setup.split_config,
                              n_train=n_train, stage='final: trained on 2007-2016, scored once on 2017-2018')
                joblib.dump(bundle, self.models / f'{task}_{name}.joblib', compress=3)
            pd.DataFrame(records).to_csv(scores_path, index=False)
            print(f'{task} {name}: refitted on {n_train:,} rows and scored on {len(test):,} test rows '
                  f'({seconds / 60:.1f} min)', flush=True)
            del prediction, prob, bundle
            gc.collect()
        scores = pd.DataFrame(records)
        scores.to_csv(scores_path, index=False)
        monthly = pd.concat(monthly, ignore_index=True)
        monthly.to_csv(self.output / f'{task}_test_monthly.csv', index=False)
        if confusions:
            pd.concat({k: pd.DataFrame(v, index=['true_good', 'true_at_risk', 'true_default'],
                                       columns=['pred_good', 'pred_at_risk', 'pred_default'])
                       for k, v in confusions.items()}).to_csv(self.output / 'classification_test_confusion.csv')
        (self.output / f'{task}_test_info.json').write_text(json.dumps(dict(
            task=task, n_development=len(development), n_test=len(test),
            development_period=[str(development.issue_d.min().date()), str(development.issue_d.max().date())],
            test_period=[str(test.issue_d.min().date()), str(test.issue_d.max().date())],
            config=self.config.to_dict(), policy='frozen CV-selected hyperparameters; refit on training + validation; test scored once'), indent=2))
        return scores, monthly, confusions

    @staticmethod
    def final_table(development_table, test_scores, task):
        """CV mean ± std, validation and test (mean over runs) side by side."""
        test = test_scores.groupby('model')[metrics_of(task)].mean().add_suffix('_test').reset_index()
        spread = test_scores.groupby('model')[metrics_of(task)].std().add_suffix('_test_seed_std').reset_index()
        table = development_table.merge(test, on='model', how='left')
        if (test_scores.groupby('model').size() > 1).any():
            table = table.merge(spread, on='model', how='left')
        return table
