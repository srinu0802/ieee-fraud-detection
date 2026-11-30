# IEEE-CIS Fraud Detection

End-to-end machine learning workflow for transaction fraud detection on the **IEEE-CIS Fraud Detection** dataset using exploratory data analysis, leakage-safe feature engineering, imbalanced classification with **LightGBM**, business-cost threshold optimization, and **SHAP** model explainability.

## Dataset & Problem Overview

- **Source:** Kaggle — IEEE-CIS Fraud Detection (`train_transaction.csv` and `train_identity.csv`)
- **Merged Dataset Size:** `590,540` rows and `434` initial columns (`3.50%` overall fraud rate in `isFraud`)
- **Time-Aware Split:** Sorted transactions chronologically by `TransactionDT` and applied an **80/20 train-test split** (`472,432` training rows at `3.51%` fraud rate; `118,108` test rows at `3.44%` fraud rate) to avoid temporal data leakage.

## Key Exploratory Findings

- **Severe Class Imbalance:** Fraudulent transactions represent roughly `3.5%` of transactions, making precision-recall metrics and cost-sensitive evaluation critical alongside ROC-AUC.
- **High Missingness:** `74` columns had more than `80%` missing values and `12` columns had more than `90%` missing values.
- **Segment & Amount Patterns:** Fraud rates varied noticeably across product codes, card types/categories, device types, and transaction amounts.

## Feature Engineering & Preprocessing

- **Transaction Amount Features:** Extracted decimal/cent patterns (`TransactionAmt_decimal`) and log-transformed transaction amounts (`TransactionAmt_log`).
- **Train-Only Aggregations & Frequency Encoding:** Computed `card1` transaction amount mean and standard deviation, `amt_to_card1_mean_ratio`, and frequency encodings (`card1_freq`, `addr1_freq`, `P_emaildomain_freq`) strictly on the training set before mapping to the test set.
- **Missing Value Filtering & Pipeline:** Dropped columns exceeding `90%` missingness in training data and built a `ColumnTransformer` using median imputation for numerical features and constant (`'missing'`) imputation + `OrdinalEncoder` (with unknown-category handling) for categorical features.

## Modeling & Business-Cost Thresholding

- **Baseline Model:** Standardized features (`StandardScaler`) with `LogisticRegression(class_weight='balanced')` (`ROC-AUC: 0.8292`, `PR-AUC: 0.1814`, `F1: 0.2112` at `0.50` threshold).
- **LightGBM Model:** Trained `LGBMClassifier` with imbalance weighting (`scale_pos_weight = 27.46`) and early stopping (`ROC-AUC: 0.8452`, `PR-AUC: 0.2671`).
- **Threshold Optimization:** Evaluated thresholds from `0.10` to `0.90` using a business-cost function assuming a **$15** false-positive cost and **100% of `TransactionAmt`** lost per false negative, finding threshold `0.10` lowest in dollar loss (`$484,512.50`) and highest in F1 (`0.3123`) in the tested grid.
- **Explainability:** Generated a SHAP summary plot (`shap_summary.png`) on a `2,000`-row test sample using `shap.TreeExplainer`.

## Repository Contents

- `project.ipynb` — Complete Kaggle notebook covering data loading, EDA, feature engineering, preprocessing, baseline vs. LightGBM modeling, threshold optimization, SHAP explainability, and artifact bundling.
