# Factor analysis and prediction of thyroid cancer recurrence

[Read PDF](https://teamfan.github.io/thyroid-cancer-recurrence/thyroid-recurrence.pdf) · [GitHub](thesis/main.pdf) · [LaTeX](thesis/main.tex) · [References](thesis/references.bib)

Recorded treatment response separates most recurrences from other
outcomes in the test sample. The analysis examines which patient pairs
change order when other clinical fields enter the model.

The [UCI cohort](https://archive.ics.uci.edu/dataset/915/differentiated+thyroid+cancer+recurrence)
contains 383 records with 16 predictors. The file includes follow-up
information without individual response assessment or event dates.
The comparison therefore concerns retrospective classification.

## Discrimination beyond treatment response

The training recurrence rate in each response category gives a test AUC
of 0.9871. The full random forest gains 0.0064 in AUC (paired 95%
bootstrap interval −0.0078 to 0.0236). Only 40 of the 1,863 positive–negative
test pairs share a response category. The forest gains 15 concordance
credits within these pairs and loses three across categories.

A score that shrinks risk-specific proportions towards the response
mean gains the same 15 credits and keeps all 1,819 cross-category
credits. This exploratory score gives test AUC 0.9952 and Brier score
0.0200. Across repeated nested folds in the training sample, the full
ridge model ranks first among the four reference scores (mean AUC
0.9793 and Brier score 0.0417).

## Held-out classification

A stratified split (seed 42) assigns 287 records to training and 96 to
testing, including 27 recurrences in the test set. Selection, tuning and
threshold choice use training records. Parentheses in the last column
give the selected threshold.

| Model | Test AUC | Accuracy (0.5) | F1 (0.5) | F1 at training-selected threshold |
| --- | ---: | ---: | ---: | ---: |
| SVM, RBF, 7 features | 0.978 | 0.969 | 0.943 | 0.909 (0.15) |
| Random forest, 16 features | 0.994 | 0.938 | 0.897 | 0.902 (0.60) |
| Random forest, 7 features | 0.991 | 0.938 | 0.897 | 0.897 (0.50) |
| Neural network, 16 features | 0.992 | 0.969 | 0.943 | 0.881 (0.25) |
| Neural network, 7 features | 0.990 | 0.938 | 0.880 | 0.945 (0.45) |

The [seven selected predictors](results/tables/bootstrap_selection_probability.csv)
are treatment response, ATA risk, clinical stage, thyroid function,
N stage, T stage and pathology. Seven test records match a training
profile on all 16 predictors. Excluding them changes each AUC in the
table by less than 0.002. Matching on the 15 fields excluding response
leaves 86 test records with 26 recurrences. On these records the two
ridge fits give AUC 0.9500 without response and 0.9904 with it.

The [paired analysis](results/paired.json) uses 10,000 stratified resamples
with shared indices. Matched ridge models give AUC 0.9348 without response
and 0.9909 with it (difference 0.0561, paired 95% interval 0.0097 to
0.1176). Keeping identical profiles together during tuning changes the
selected penalty for the 15-field model and gives test AUC 0.9450.
In the [grouped evaluation](results/tables/profiles.csv), repetitions
1–10 cover the outer folds on 270 distinct training profiles. Repetition
0 records the test scores after grouped tuning on all training records.

## Data and reproduction

Shiva Borzooei and Aidin Tarokhian (2023), [Differentiated Thyroid Cancer
Recurrence](https://doi.org/10.24432/C5632J), UCI Machine Learning
Repository. The [data file](data/Thyroid_Diff.csv) is available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The thesis builds from the archived tables and figures with
`latexmk -cd -pdf thesis/main.tex`. The [analysis pipeline](src/run_all.py)
uses Python 3.11 or later and scikit-learn 1.9.x. In this version the
[forest](https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/ensemble/_forest.py)
uses class weights to draw the bootstrap samples. This affects both
leaf probabilities and the records available for out-of-bag scoring.
Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python src/run_all.py
python -m unittest discover -s src
```

The pipeline writes [statistical tests](results/statistical_tests.json),
[feature selection frequencies](results/feature_selection.json),
[classifier comparisons](results/tables/model_comparison.csv) and
[paired contrasts](results/paired.json). The [conditional tests](src/conditional_tests.py)
use exact conditional Pearson tails and a Holm adjustment over 16 fields.
