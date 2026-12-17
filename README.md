# Projeto de Ciência de Dados — Lending Club

Projeto da unidade curricular de **Ciência de Dados** (Universidade da Madeira), de João Sousa e Gonçalo Ramos.
Usamos os dados públicos da Lending Club (empréstimos aceites e pedidos rejeitados, 2007–2018) para três tarefas:

* **Regressão:** prever a taxa de juro (`int_rate`) antes de o empréstimo ter preço (sem `grade`, `sub_grade` e `installment`);
* **Classificação:** prever o resultado do empréstimo em 3 classes (Good / At risk / Default) no momento da origem;
* **Clustering:** agrupar perfis de crédito dos clientes, sem usar o resultado.

A **parte 1** (formulação, limpeza, EDA, testes de hipóteses, feature engineering) foi feita em **Python** e em **R** com as mesmas regras. A **parte 2** (modelos, avaliação final, fairness, deployment) foi feita só em **Python**. Em todo o projeto: o mesmo split temporal (treino até 2014-12, validação 2015-01 a 2016-12, teste 2017-01 a 2018-12), as mesmas listas contra *leakage* e a mesma seed (42).

## Principais resultados (teste 2017–2018, avaliado uma única vez)

| Tarefa | Modelo escolhido | Resultado no teste | Baseline |
|---|---|---|---|
| Regressão | Histogram gradient boosting | RMSE 4,02 · MAE 2,97 · R² 0,40 | RMSE 5,18 (média) |
| Classificação | Histogram gradient boosting | macro F1 0,380 · AUC macro 0,64 | macro F1 0,277 (classe mais frequente) |
| Clustering | KMeans, k = 2 | silhouette 0,23 · ARI 0,96 | GMM k = 6: silhouette 0,12 · ARI 0,68 |

No teste, a classe At risk passa de cerca de 0,1% (treino) para 9,7%, por causa do follow-up desigual dos empréstimos de 2017–2018. A regressão logística teve o melhor macro F1 no teste (0,401), mas o modelo escolhido continua a ser o HGB, porque a escolha é feita só com a validação cruzada do treino. Os detalhes estão no relatório e no notebook 12.

## Estrutura do repositório

```
Project_Ciencias_Dados/
├── README.md
├── requirements.txt       dependências Python (inclui PyTorch)
├── notebooks/             notebooks Jupyter: parte 1 (01 a 05b) e parte 2 (06 a 12)
├── Python/                módulos Python usados pelos notebooks
├── tests/                 testes unitários (unittest)
├── R/                     scripts R da parte 1 (00 a 05, run_all.R) e módulos em R/src/
├── outputs/               resultados do Python: figuras, tabelas, JSON do split e do plano de preditores,
│                          e uma pasta por notebook da parte 2 (knn/, supervised/, ensembles/, ...)
├── outputs_R/             resultados do R (figuras, tabelas, recipe)
├── models/final/          modelos finais (fora do Git por causa do tamanho; ver "Modelos finais")
└── Relatorio/             relatório final (PDF) e executive summary
```

## Dados

Os ficheiros são grandes e não estão no repositório. Descarregar do Kaggle
([Lending Club Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)):

* `accepted_2007_to_2018Q4.csv`
* `rejected_2007_to_2018Q4.csv`

O Python lê-os de `data/raw/` e o R lê-os da raiz do projeto. Os notebooks 01, 02 e 05 criam os ficheiros `data/processed/*.parquet` de que a parte 2 precisa.

## Como correr

### Python

Na pasta do projeto, com um ambiente virtual:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt        
jupyter lab
```

Correr os notebooks em `notebooks/` por ordem:
01 → 02 → 03 → 04 → 05 → 05b (parte 1) e depois
06 → 07 → 08 → 08b → 09 → 09b → 09c → 10 → 11 → 11b → 12 (parte 2).
O notebook 12 avalia o teste **uma única vez**; se for corrido de novo, carrega os resultados guardados.

Testes:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

### R (só parte 1)

No RStudio, com o diretório de trabalho na raiz do projeto:

```r
source("R/00_install_packages.R")  
source("R/run_all.R")               
```

O script 02 tem de correr antes do 03, 04 e 05. Mais detalhes em [`R/README.md`](R/README.md).

## Fases do trabalho

| # | Fase | Python | R |
|---|------|--------|---|
| 01 | Formulação do problema e split temporal | `01_problem_formulation.ipynb` | `01_problem_formulation.R` |
| 02 | Limpeza dos dados | `02_data_cleaning.ipynb` | `02_data_cleaning.R` |
| 03 | Análise exploratória (EDA, PCA, UMAP) | `03_eda.ipynb` | `03_eda.R` |
| 04 | Testes de hipóteses | `04_hypothesis_testing.ipynb` | `04_hypothesis_testing.R` |
| 05 | Feature engineering e plano de modelos | `05_feature_engineering_model_plan.ipynb`, `05b_feature_validation.ipynb` | `05_feature_engineering_model_plan.R` |
| 06 | Setup dos modelos, CV temporal, baselines | `06_modelling_setup.ipynb` | — |
| 07 | kNN implementado de raiz (NumPy) | `07_knn_from_scratch.ipynb` | — |
| 08 | Ridge / Logística e árvore de decisão | `08_supervised_models.ipynb`, `08b_conditioned_ridge.ipynb` | — |
| 09 | Ensembles (random forest, gradient boosting) e diagnósticos | `09_ensemble_models.ipynb`, `09b_imbalance_diagnostics.ipynb`, `09c_target_predictor_audit.ipynb` | — |
| 10 | Deep learning (MLP em PyTorch) | `10_deep_learning.ipynb` | — |
| 11 | Clustering e fairness | `11_clustering.ipynb`, `11b_fairness.ipynb` | — |
| 12 | Comparação final e teste | `12_final_evaluation.ipynb` | — |

## Part 2: modelling setup

Run `notebooks/06_modelling_setup.ipynb` from the repository root or the notebooks directory using the project Python environment. It requires the feature-engineered parquet files produced by Notebook 05, plus `outputs/predictor_plan.json`, `outputs/split_definition.json`, and `outputs/split_ids.json`.

Notebook 06 validates the development cohorts and eligible inputs, defines expanding calendar-month CV, checks preprocessing on bounded training/validation samples, and evaluates dummy baselines on all development evaluation rows. It reads no held-out test outcomes. Tables, configuration, plots, and generated interpretation are saved in `outputs/modelling_setup/`.

The baseline models intentionally ignore predictors. Later modelling notebooks must build fresh preprocessing-plus-model pipelines within each CV fold. The month-based CV utility accepts origination dates through `groups`. Chronological evaluation uses retrospective labels and does not establish historical label availability.

Run focused checks with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Execute the notebook with JupyterLab, or programmatically with `nbclient`. Install dependencies from `requirements.txt`; explicit notebook-execution dependencies are included.

## Part 2: custom kNN

Run `notebooks/07_knn_from_scratch.ipynb` after Notebook 06. `Python/knn.py` implements exact batched Euclidean neighbour search, classification voting/probabilities, and regression averaging in NumPy. `Python/knn_experiments.py` handles fold-local preprocessing, reproducible training sampling, CV selection, full validation scoring, and model persistence.

The declared budget is 10,000 training rows per fold, six k/weight settings, five chronological folds, and two BLAS threads. All evaluation rows are retained. Classification sampling approximately preserves prevalence while ensuring every available training class is represented. Full training and sample-matched dummy comparisons are both included. Test rows remain reserved for final evaluation.

Outputs are in `outputs/knn/`: experiment configuration, sampled training positions, CV/tuning tables, validation predictions, plots, interpretation, and saved preprocessing/model bundles. Bundles are development artifacts fitted on training samples, not final deployment models. `joblib` and `threadpoolctl` are used directly for persistence and BLAS resource control. The notebook can take several minutes; exact search scales linearly with training rows, evaluation rows, and encoded features.

## Part 2: non-ensemble supervised models

Run `notebooks/08_supervised_models.ipynb` after Notebooks 06 and 07. The reusable classes in `Python/supervised_models.py` define experiment settings, construct Ridge/logistic regression and individual decision trees, and run fold-aware training, CV selection, validation scoring, and persistence. No additional packages beyond `requirements.txt` are needed.

Notebook 08 retains every training and validation row. It compares nine regression and twelve classification configurations across the same five chronological folds used previously. Classification compares ordinary and balanced class weights. All learned preprocessing and class weights use the current training partition only. Candidates must converge in all CV folds to be eligible for selection. The selected parameters are saved before external validation scoring; saved-model prediction and probability checks run automatically.

Outputs in `outputs/supervised/` include configuration, candidate and tuning tables, per-fold/full-validation metrics and timing, predictions, coefficients/importances, confusion matrices, plots, analysis, and four development model bundles. Comparisons with kNN verify identical validation targets and order, but kNN used 10,000 training rows while these models use the full training cohorts. Final test rows remain unread. Full-cohort CV may take several minutes; runtime depends on the machine and optimizer convergence.

Notebook 08 also audits an observed Ridge extrapolation failure using `Python/regression_diagnostics.py`. It traces large errors to the primary-income loan-to-income ratio on joint applications and saves diagnostic rows, coefficient contributions, and train/validation feature-support summaries. Joint income is used only for this audit. The original fitted models, evaluation rows, and scores are retained; the notebook documents future feature-policy work rather than silently repairing validation results.

## Part 2: ensemble models

Run `notebooks/09_ensemble_models.ipynb` after Notebook 08. `Python/ensemble_models.py` provides bagging (random forests) and histogram gradient boosting for both tasks, reusing the full-cohort, fold-aware runner and save/reload checks from Notebook 08. No additional packages are required beyond `requirements.txt`.

The declared search has six regression and eight classification configurations across five chronological folds (70 CV fits), plus four selected full-training fits. Forests use 64 trees, a 50%-size bootstrap draw per tree, and two workers. Boosting uses 100 iterations with random internal early stopping disabled. All evaluation rows are retained; class weights and preprocessing are fitted within training folds. The fixed budget is checked explicitly and does not establish optimum convergence.

`outputs/ensembles/` contains tuning/metric tables, comparisons with Notebooks 06–08, predictions, confusion matrices, plots, forest importances, boosting structure summaries, application-type diagnostics, analysis, and four development model bundles. Cohort targets and order are verified against previous predictions. The joint-applicant feature policy is deliberately unchanged; its effects are documented rather than repaired using validation results. Final test data remain unread.

## Part 2: imbalance and treatment diagnostics

Run `notebooks/09b_imbalance_diagnostics.ipynb` after Notebook 09. The POO implementation in `Python/imbalance_diagnostics.py` compares unchanged fitting, balanced class weights, partial random undersampling, partial oversampling, and a hybrid. Random policies use three seeds. Training-fold preprocessing is held constant across samplers; uniform fitting weights sum to the original fold size. All minority originals are retained, replication is capped, and evaluation rows are never sampled. No new packages or synthetic-data dependencies are required.

The staged diagnostic selects sampling by training CV, then compares current features, removal of engineered columns, joint-income affordability, and joint affordability with training-fitted clipping/log transforms. It selects an At risk decision threshold using training out-of-fold predictions, reports per-class average precision and a fixed 1% review budget, and confirms the selected combined treatment with fixed-parameter boosting. An unchanged boosting reference is reused transparently. This is a staged ablation, not an exhaustive interaction study.

Outputs in `outputs/imbalance_diagnostics/` contain the declared configuration, CV predictions/summaries, sampling provenance, seed variability, development validation comparisons, confusions, plots, selected model bundles, and analysis. Joint income is an explicitly declared auxiliary origination-time input; absent/non-applicable values are not replaced with zero. The existing predictor plan and earlier datasets/results remain unchanged. Previous validation findings motivated the design, so results are development comparisons; the final test set remains unread.

## Part 2: target/predictor audit and class-specific review

Run `notebooks/09c_target_predictor_audit.ipynb` after 09b. `Python/target_predictor_audit.py` audits development statuses by vintage and loan term, Current/unknown exclusions, event-date metadata, hypothetical scheduled-term scenarios, predictor missingness, joint non-applicability, and every available source column. It does not infer an observation cutoff from payment maxima or change the target/cohorts.

The controlled experiment compares current inputs, adding original grade/subgrade for the after-pricing classifier, and a conditional extension with three original-bureau counts. The issuer prospectus supports the concepts at underwriting, but cannot certify every historical record's timestamp; the bureau extension remains conditional and other fields remain deferred. Grades remain forbidden for pre-pricing regression. Fixed balanced logistic and histogram boosting models use the same five chronological folds (30 CV fits and six final training fits).

Model/scenario choices maximize training-CV average precision separately for At risk and Default review. Illustrative precision floors must be met with at least 20 alerts in every CV fold or are reported infeasible. Validation evaluates those fixed rules and 1%/5% review budgets without replacing the three-class prediction task. Outputs, saved models, input/availability manifests, PR curves, operating tables, and analysis are in `outputs/target_predictor_audit/`. No final test rows are read and earlier results/plans are retained.

The general leakage guard now explicitly includes `last_pymnt_amnt`, `deferral_term`, `payment_plan_start_date`, and `orig_projected_additional_accrued_interest`. Previous modelling allowlists already excluded these, so the fix does not change their inputs or scores.

## Part 2: deep learning

Run `notebooks/10_deep_learning.ipynb` after the diagnostic notebooks. Install the updated `requirements.txt` (PyTorch is required). `Python/deep_learning.py` provides the tabular MLP, training-only numeric conditioning, calendar early stopping, trainer, and reloadable model bundle; `Python/deep_learning_experiments.py` runs chronological CV and three final training seeds per task.

The original splits, three classes, and predictor allowlists are retained. Numerical conditioning uses training-fitted 0.5–99.5% clipping, declared nonnegative log transforms, and the existing imputation/scaling/encoding pipeline. No grade or joint-income extension is introduced. Classification retains every available fitting row, including all 611 At risk examples in final refits. Regression fitting is capped at a seeded 50,000 rows; all stopping and evaluation rows are retained.

The latest month inside each fitting partition selects the epoch count. Fresh preprocessing and a fresh network then refit that whole partition for the selected count; outer validation never selects epochs. Five original calendar folds compare two configurations per task, followed by seeds 42/43/44. The declared CPU budget is 60 epochs, patience 8, two threads, and a 128–64 ReLU/dropout architecture. Training histories, epoch/support tables, bounds, seed variability, comparisons, predictions, plots, and analysis are saved under `outputs/deep_learning/`.

Model directories contain `model.pt` (state dict and target statistics), fitted preprocessing, and metadata. `NeuralModelBundle.load(directory).predict_frame(data)` performs inference; automatic save/reload checks run during the notebook. Artifacts are development models, not final test-evaluated models. The original test set remains unread, and snapshot/follow-up limitations remain applicable.

## Part 2: conditioned Ridge (revision of Notebook 08)

Run `notebooks/08b_conditioned_ridge.ipynb` after Notebook 08. `Python/conditioned_ridge.py` refits the same Ridge candidates after clipping numeric predictors to their training 0.5–99.5% quantiles and applying log1p to heavy-tailed amounts and ratios (the conditioning used by Notebook 10). It addresses the validation failure caused by joint applications with primary income near $1. Selection uses training CV only; Notebook 08 outputs are unchanged. Results are saved under `outputs/supervised_conditioned_ridge/`.

## Part 2: clustering

Run `notebooks/11_clustering.ipynb`. `Python/clustering.py` clusters a seeded 50,000-row training-period sample of the classification cohort on FICO, DTI, credit-history length, revolving utilization and log income. KMeans (k = 2–10, chosen by silhouette) and Gaussian mixtures (k = 2–10, full/diag covariance, chosen by the BIC elbow) are compared with silhouette, Davies-Bouldin and Calinski-Harabasz. Stability is the pairwise ARI over 10 refits on independent samples; 2015–2016 borrowers are assigned without refitting to check temporal drift. Outcome classes describe clusters but are never inputs. Results and the saved models are under `outputs/clustering/`.

## Part 2: fairness

Run `notebooks/11b_fairness.ipynb` after Notebook 09. `Python/fairness.py` compares the saved validation predictions of the histogram gradient boosting models across home ownership, US Census region, application type and training-defined income quartiles. Nothing is refitted and no test rows are read. Results are under `outputs/fairness/`.

## Part 2: final comparison and test evaluation

Run `notebooks/12_final_evaluation.ipynb` last. `Python/final_evaluation.py` builds the development comparison tables (training-CV mean ± standard deviation and validation score of every CV-selected model) from the saved outputs of Notebooks 06–10 and 08b, plus the clustering comparison from Notebook 11. It then refits each selected configuration once on 2007–2016 (training + validation), with preprocessing fitted on those rows only, and scores the 2017–2018 test period once; a guard refuses a second test scoring. Results are under `outputs/final_evaluation/`. Final fitted models are saved to `models/final/` (not committed because of their size; shared as a zip).

## Modelos finais e deployment

Os modelos finais (re-treinados em 2007–2016) estão em `models/final/`, que não está no Git por causa do tamanho.

Cada modelo scikit-learn é um ficheiro `joblib` (`<tarefa>_<modelo>.joblib`) com o pré-processamento já ajustado (medianas do imputador, escala, categorias do one-hot, limites de corte), o modelo treinado, as colunas de entrada, os hiperparâmetros e a definição do split. Assim, um pedido novo passa exatamente pelas mesmas transformações do treino. Os MLP ficam numa pasta com `model.pt` (state dict do PyTorch), o pré-processamento e os metadados.

Exemplo de uso:

```python
import joblib
bundle = joblib.load('models/final/regression_hist_gradient_boosting.joblib')
print(bundle.keys())
```

Como os modelos seriam usados:

* **Regressão:** antes de definir o preço, depois de obtido o relatório de crédito, como referência para a taxa.
* **Classificação:** na origem, antes do financiamento, como apoio à decisão do analista de crédito. As previsões At risk não devem ser usadas sozinhas.
* **Monitorização:** todos os meses, a deriva das entradas, a mistura de classes prevista e observada, o RMSE e o macro F1; as métricas de fairness do notebook 11b a cada trimestre. Re-treinar com um alarme persistente e, no mínimo, uma vez por ano.