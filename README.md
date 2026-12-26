# Factor Analysis and Prediction of Thyroid Cancer Recurrence

Undergraduate thesis (B.Sc. Information and Computing Science, Southwest Petroleum
University, 2025, supervised by Prof. Bin Zhou).

[Full thesis](thesis/main.pdf) · [Held-out scores and contrasts](results/paired.json) · [Repeated grouped evaluation](results/tables/profiles.csv)

How much do other clinical fields add to recorded treatment response when classifying recurrence? I compare rankings, probability errors and decisions on 383 records with 16 predictors in the [UCI cohort](https://archive.ics.uci.edu/dataset/915/differentiated+thyroid+cancer+recurrence). The file includes follow-up information but no individual assessment and event dates. The analysis concerns retrospective classification.

| Folder | Content |
|---|---|
| [`thesis/`](thesis) | Thesis in English (`main.tex`, `chapters/`, `references.bib`) and compiled `main.pdf` |
| [`src/`](src) | Analysis pipeline |
| [`results/`](results) | Model results (JSON), tables (CSV) and figures used by the thesis |
| [`data/`](data) | `Thyroid_Diff.csv` (UCI dataset, CC BY 4.0) |

## Pipeline

```bash
pip install -r requirements.txt
python src/run_all.py
python -m unittest discover -s src
cd thesis && latexmk -pdf main.tex   # or: tectonic main.tex
```

| Script | Step |
|---|---|
| `eda.py` | Descriptive statistics and distribution / cross-tabulation figures |
| `statistical_tests.py` | Chi-square tests with Cramér's V, Mann–Whitney tests for age, sex × smoking logistic interaction, association matrix, generalized VIF |
| `conditional_tests.py` | Exact conditional Pearson tails for categorical predictors and Holm adjustment across 16 comparisons |
| `feature_selection.py` | Bootstrap-stabilized L1 logistic regression (1000 resamples, training set only) and random-forest importances |
| `svm.py` | Kernel comparison, grid search (RBF / sigmoid), evaluation |
| `random_forest.py` | Strongly regularized forest on all and on the selected features |
| `ann.py` | One-hidden-layer network (PyTorch): 37 ReLU units, dropout 0.5, L2, Adam, early stopping |
| `compare_models.py` | Test-set comparison table and ROC curves |
| `ablation.py` | Ridge logistic models with and without treatment response, tuned by validation log loss |
| `profiles.py` | Risk and response cell estimates, nested five-fold comparisons with matching profiles kept together |
| `paired.py` | Paired AUC intervals, within-response pair credits, Brier scores and profile overlap |

The stratified split assigns 287 records to training and 96 to testing. Feature selection, tuning and threshold search use the training records. The classifier tables include 2,000-draw bootstrap intervals. The paired comparisons use 10,000 stratified resamples with shared indices. Nested evaluation repeats the allocation of 270 distinct training profiles ten times. In `profiles.csv`, repetitions 1–10 identify the outer folds. Repetition 0 holds the test results after tuning on all training records with grouped folds.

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
lowest Brier score among the five classifiers above (0.0243). Seven test records match a training profile
on all 16 predictors. Excluding them changes each of the five AUCs by less than 0.002.

Matched ridge logistic models give an AUC of 0.9348 without response and
0.9909 with it (difference 0.0561, paired 95% interval 0.0097 to 0.1176).
The timing of response assessment limits interpretation to retrospective
classification in this cohort.


Only 40 of the 1,863 positive–negative test pairs share a response category. The full forest gains 15 concordance credits within these pairs and loses three across categories. A score that shrinks risk-specific proportions towards each response mean gains the same 15 credits and keeps all 1,819 cross-category credits of the response-only score.

This exploratory two-field score achieves test AUC 0.9952 and Brier score 0.0200. Across repeated nested folds in the training sample, the full ridge model ranks first among the four reference scores (mean AUC 0.9793 and Brier score 0.0417). Grouped tuning selects a different penalty for the 15-field model and gives test AUC 0.9450. The thesis distinguishes that estimate from the stratified tuning comparison above.
