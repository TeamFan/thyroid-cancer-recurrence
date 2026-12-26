# Factor Analysis and Prediction of Thyroid Cancer Recurrence

Undergraduate thesis (B.Sc. Information and Computing Science, Southwest Petroleum
University, 2025, supervised by Prof. Bin Zhou).

The project identifies the factors associated with the recurrence of
differentiated thyroid cancer and predicts recurrence with support vector machines,
random forests and neural networks, using the public
*Differentiated Thyroid Cancer Recurrence* dataset (383 patients, 16 clinical
variables; Borzooei et al., UCI Machine Learning Repository).

| Folder | Content |
|---|---|
| [`thesis/`](thesis) | Thesis in English (`main.tex`, `chapters/`, `references.bib`) and compiled `main.pdf` |
| [`src/`](src) | Analysis pipeline |
| [`results/`](results) | Model results (JSON), tables (CSV) and figures used by the thesis |
| [`data/`](data) | `Thyroid_Diff.csv` (UCI dataset, CC BY 4.0) |

## Pipeline

```bash
pip install -r requirements.txt
python src/run_all.py        # ~2 minutes; writes results/
cd thesis && latexmk -pdf main.tex   # or: tectonic main.tex
```

| Script | Step |
|---|---|
| `eda.py` | Descriptive statistics and distribution / cross-tabulation figures |
| `statistical_tests.py` | Chi-square tests with Cramér's V, Mann–Whitney tests for age, sex × smoking logistic interaction, association matrix, generalized VIF |
| `feature_selection.py` | Bootstrap-stabilized L1 logistic regression (1000 resamples, training set only) and random-forest importances |
| `svm.py` | Kernel comparison, grid search (RBF / sigmoid), evaluation |
| `random_forest.py` | Strongly regularized forest on all and on the selected features |
| `ann.py` | One-hidden-layer network (PyTorch): 37 ReLU units, dropout 0.5, L2, Adam, early stopping |
| `compare_models.py` | Test-set comparison table and ROC curves |
| `ablation.py` | Ridge logistic models with and without treatment response, tuned by validation log loss |
| `paired.py` | Response benchmark, paired AUC contrasts, Brier scores and profile overlap |

**Protocol.** Stratified 75/25 split (287 / 96 patients); every choice — selected
features, hyper-parameters and the decision threshold — is made on the training set
(5-fold cross-validation, out-of-fold predictions for the threshold); test metrics
come with 2000-sample bootstrap confidence intervals. All randomness is seeded and
the pipeline is deterministic.

## Main results

* Strongest factors: response to initial treatment (Cramér's V 0.90), ATA risk
  (0.74), N stage / adenopathy (0.63), T stage (0.60).
* Selected predictors (selection probability > 0.7): treatment response, ATA risk,
  clinical stage, thyroid function, N stage, T stage, pathology.
* Test-set performance (96 patients, 27 recurrences):

| Model | Test AUC | Accuracy (0.5) | F1 (0.5) | F1 at training-selected threshold |
|---|---|---|---|---|
| SVM, RBF, 7 features | 0.978 | 0.969 | 0.943 | 0.909 (0.15) |
| Random forest, 16 features | 0.994 | 0.938 | 0.897 | 0.902 (0.60) |
| Random forest, 7 features | 0.991 | 0.938 | 0.897 | 0.897 (0.50) |
| Neural network, 16 features | 0.992 | 0.969 | 0.943 | 0.881 (0.25) |
| Neural network, 7 features | 0.990 | 0.938 | 0.880 | 0.945 (0.45) |

The training recurrence rate within each treatment-response category gives
a reference AUC of 0.9871. The full forest gains 0.0064 in AUC (paired
95% bootstrap interval −0.0078 to 0.0236). The seven-variable SVM has the
lowest Brier score (0.0243). Seven test records match a training profile
on all 16 predictors. Excluding them changes each of the five AUCs by less than 0.002.

Matched ridge logistic models give an AUC of 0.9348 without response and
0.9909 with it (difference 0.0561, paired 95% interval 0.0097 to 0.1176).
The timing of response assessment limits interpretation to retrospective
classification in this cohort.
