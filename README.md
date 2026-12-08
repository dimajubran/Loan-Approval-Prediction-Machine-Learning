# Loan Approval Prediction Using Machine Learning

This academic project compares four binary classifiers for predicting whether a loan application is approved. The Random Forest ranked first in the archived experiment, with a validation ROC AUC of **0.9107** and a mean three-fold cross-validation ROC AUC of **0.9106**.

## Data

The course archive provided 27,676 labeled training records and 4,885 unlabeled test records. The target, `Loan_Approval`, is 1 for approval and 0 for rejection. Approvals account for 24.1% of the labeled records. The notebook uses `customer_id` to associate test predictions with records and excludes it from the model inputs.

The archive's download metadata points to the course Moodle site. Redistribution rights could not be verified. The repository contains the notebook, feature names, and aggregate model scores. To run the notebook, obtain authorized copies of the original course inputs and place them at these paths:

| File | Local path | Contents |
| --- | --- | --- |
| `train(1).csv` | `data/train.csv` | Application features and `Loan_Approval` |
| `test(1).csv` | `data/test.csv` | Application features for scoring |

## Methodology

1. Explore missing values, class balance, correlations, and outliers. The notebook flags outliers with the 1.5×IQR rule and retains those records.
2. Impute numeric values with each file's column median and categorical values with its mode, falling back to `Unknown` when a mode is unavailable. Label-encode `Gender` and one-hot encode the remaining categorical variables with one level dropped.
3. Remove the empty `B` column and `customer_id`. Align the encoded train and test columns, then fit a `StandardScaler` on the 108 training features and apply it to both files.
4. Train Logistic Regression, Random Forest, Decision Tree, and a Multilayer Perceptron on an 80/20 stratified split of the labeled data. Evaluate validation probabilities with ROC AUC and compare ROC curves and confusion matrices.
5. Run shuffled three-fold `KFold` cross-validation on the full labeled set. Select the model with the highest mean cross-validation ROC AUC and use its fitted estimator to score the unlabeled test records.

The original experiment preprocesses the full labeled file before the holdout split and cross-validation. This allows preprocessing statistics to reflect validation rows. The experiment also uses sensitive demographic features such as gender and ethnicity, and it includes no fairness evaluation or labeled external test set.

## Archived results

Values are rounded to four decimals. The [archived results CSV](results/model_comparison_results.csv) preserves full precision.

| Model | Validation ROC AUC | Mean CV ROC AUC | CV standard deviation |
| --- | ---: | ---: | ---: |
| Random Forest | 0.9107 | 0.9106 | 0.0034 |
| Logistic Regression | 0.9030 | 0.9035 | 0.0023 |
| Multilayer Perceptron | 0.8772 | 0.8758 | 0.0020 |
| Decision Tree | 0.8316 | 0.8337 | 0.0021 |

## Reproduce the experiment

Use Python 3.9 with the pinned dependencies. The original saved models recorded scikit-learn 1.0.2. Run these commands from the repository root:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

After placing the data files, open [the notebook](notebooks/loan_approval_prediction.ipynb) with `jupyter lab` and run all cells. For a headless run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 jupyter nbconvert \
  --to notebook --execute --output-dir=outputs \
  --output=loan_approval_prediction.executed \
  --ExecutePreprocessor.timeout=600 notebooks/loan_approval_prediction.ipynb
```

The notebook reads the [original feature column order](notebooks/feature_order.json) recorded in the fitted models so that it can reproduce the experiment across Python sessions. Each run writes a local comparison table, prediction probabilities, and fitted models under `outputs/`. The archived comparison in `results/` serves as the reference for reruns.

On Linux x86-64 with Python 3.9.25, a full run with the original inputs reproduced all 4,885 archived Random Forest probabilities exactly. Eleven of the twelve metrics matched at full precision. Logistic Regression validation ROC AUC differed by about 0.00000018 and matched to four decimals.
