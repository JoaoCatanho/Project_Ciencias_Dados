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
.venv/bin/python -m pip install -r requirements.txt        # Windows: .venv\Scripts\python -m pip install -r requirements.txt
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
source("R/00_install_packages.R")   # só da primeira vez
source("R/run_all.R")               # corre os scripts 01 a 05 por ordem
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
