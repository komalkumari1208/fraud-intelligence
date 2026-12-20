# Fraud Intelligence: Credit Card Fraud Decision Engine

A Streamlit application that scores card transactions for fraud risk, explains each decision, and helps choose a decision threshold based on business cost. It is built on an XGBoost classifier (compared against Logistic Regression, Random Forest and Gradient Boosting) and the public Kaggle credit card fraud dataset.

**Live demo:** https://komalkumari1208-fraud-intelligence-app-h8hh4n.streamlit.app/ (login: `viewer` / `viewer123`)

> **Status:** academic demonstration. It is not a production fraud system. See [Limitations](#limitations).
>
> ## Screenshots

<img width="900" alt="Screenshot 1" src="ss%20screenshots/Screenshot%202026-12-19%20124848.png" />

<img width="900" alt="Screenshot 2" src="ss%20screenshots/Screenshot%202026-12-19%20124901.png" />

<img width="900" alt="Screenshot 3" src="ss%20screenshots/Screenshot%202026-12-19%20125008.png" />

<img width="900" alt="Screenshot 4" src="ss%20screenshots/Screenshot%202026-12-19%20125023.png" />

<img width="900" alt="Screenshot 5" src="ss%20screenshots/Screenshot%202026-12-19%20125049.png" />

<img width="900" alt="Screenshot 6" src="ss%20screenshots/Screenshot%202026-12-19%20125109.png" />

<img width="900" alt="Screenshot 7" src="ss%20screenshots/Screenshot%202026-12-19%20125134.png" />

## What the app does

- **Overview:** KPI cards, daily activity with fraud rate, risk-tier breakdown, score distribution and recent alerts.
- **Analyze transaction:** scores one transaction, shows a probability gauge, a risk tier, and a SHAP explanation of the top drivers.
- **Batch analysis:** validates an uploaded CSV, scores every row, shows analytics, flags the riskiest records, runs a data drift check, and exports reports.
- **Model performance:** held-out test results, precision-recall curve, confusion matrix, baseline comparison, global SHAP importance and error analysis.
- **Cost simulator:** prices missed fraud and false alarms, then shows the total cost across thresholds and the cheapest threshold.
- **Audit history:** every saved prediction, searchable and filterable, with CSV export.
- **Accounts:** admin and analyst roles, optional hashed passwords, a login lockout after repeated failures, and an analyst name saved on every audit record.

## Data

- Source: the public Kaggle "Credit Card Fraud Detection" dataset (European card transactions, two days in 2013).
- 284,807 transactions, 30 features (`Time`, `Amount`, and anonymised `V1` to `V28`), and a `Class` label.
- 1,081 exact duplicate rows were removed before any splitting.
- Fraud is rare: **0.167%** of transactions.

## Method

1. **Split:** stratified 60 / 20 / 20 into train (170,235), validation (56,745) and test (56,746) rows. The test set contains 95 frauds.
2. **Models compared:** Logistic Regression, Random Forest, Gradient Boosting and XGBoost, all handling imbalance with class weights (or `scale_pos_weight` for XGBoost). No resampling was applied, so no synthetic rows can leak into evaluation.
3. **Threshold:** each model's decision threshold was chosen on the validation set (best F1), never on the test set.
4. **Reporting:** the test set was used once, for the results below.
5. **Chosen model:** XGBoost (300 trees, depth 6, learning rate 0.08, `scale_pos_weight` for the class imbalance). It had the highest validation PR-AUC among the two tree models the app can explain with SHAP. The choice was made on validation data, not on the test set.

## Results (held-out test set)

| Model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.731 | 0.887 | 0.747 | 0.811 |
| Random Forest | 0.857 | 0.947 | 0.758 | 0.842 |
| Gradient Boosting | 0.757 | 0.826 | 0.800 | 0.813 |
| **XGBoost (used in app)** | **0.866** | **0.962** | **0.800** | **0.874** |

Accuracy is deliberately not reported: with 0.167% fraud, a model that flags nothing is already about 99.8% accurate.

XGBoost is the best model on every metric, but the margin over Random Forest is small (PR-AUC 0.866 against 0.857, about 4 more frauds caught on a test set with only 95 frauds), so it should not be read as a decisive win. At its saved threshold of 0.618 it catches 76 of 95 frauds, misses 19, and raises 3 false alarms.

## Cost analysis

The simulator prices errors. With **assumed** costs of 500 per missed fraud and 10 per false alarm (illustrative values, not real business data):

| Threshold | Frauds caught | Frauds missed | False alarms | Precision | Recall | Total cost |
|---|---|---|---|---|---|---|
| 0.618 (saved, best F1 on validation) | 76 | 19 | 3 | 96.2% | 80.0% | 9,530 |
| 0.01 (cheapest under these costs) | 83 | 12 | 62 | 57.2% | 87.4% | 6,620 |

With no model at all, missing every fraud would cost 47,500, so the saved threshold saves 79.9%. Lowering the threshold to 0.01 catches 7 more frauds but adds 59 more false alarms, roughly 8 extra false alarms for each additional fraud caught, and cuts precision from 96% to 57%. Whether that is worth it depends on real costs and on how many alerts an analyst team can review. The cheapest threshold sits at the edge of the searched range and was found on the test set, so treat it as an illustration of the trade-off rather than a tuned result.

## Project structure

```
fraud-intelligence/
├── app.py              Streamlit application
├── core.py             Pure logic (risk tiers, costs, validation, passwords)
├── train.py            Cleans data, trains and evaluates models, saves artifacts
├── requirements.txt
├── data/
│   └── test_set.csv    held-out rows, created by train.py
└── models/
    ├── fraud_model.pkl
    ├── threshold.pkl
    ├── metrics.json
    └── reference.json  small data summary so the app runs without the large CSV
```

The raw Kaggle file (`data/creditcard.csv`) and the cleaned copy are not committed because of their size. Download the raw file from Kaggle to retrain.

## Run it locally

```bash
pip install -r requirements.txt
python train.py          # optional: retrains and rewrites models/ and data/test_set.csv
python -m streamlit run app.py
```

Create `.streamlit/secrets.toml` before starting the app:

```toml
[auth]
username = "admin"
password = "choose-a-password"

[users."viewer"]
password = "choose-another-password"
role = "analyst"
```

Admins can delete audit history. Analysts can analyze and export but not delete. Passwords can also be stored hashed with `core.hash_password` (use a `password_hash` field instead of `password`). Never commit `secrets.toml`.

## Deployment (Streamlit Community Cloud)

The live demo runs on Streamlit Community Cloud from this repository (main file `app.py`). The logins are set in the app's Secrets settings, not in the repository. The SQLite audit database resets whenever the cloud app restarts.

## Limitations

- The dataset is public, anonymised and from 2013, so it may not reflect current fraud patterns.
- Features `V1` to `V28` are anonymised, so SHAP explanations show model behaviour but cannot be tied to business reasons.
- The test set has only 95 frauds. One extra caught or missed fraud moves recall by about one percentage point, so small differences between models are not reliable.
- Results come from a single random split.
- The cost figures are assumptions. The cheapest threshold was found on the test set and is optimistic.
- Audit history includes demo runs, so its fraud rates are not real-world rates.
- Accounts live in a secrets file, the lockout is per browser session, audit data is in SQLite, and drift monitoring is only a simple feature-shift check on uploaded files.

## Possible next steps

- Evaluate with repeated stratified cross-validation to get confidence intervals.
- Calibrate predicted probabilities.
- Replace SQLite and the secrets file with a hosted database and a real identity provider.
- Add scheduled retraining and proper drift monitoring.
