# Customer Retention Targeting

A customer churn prediction and retention targeting project built using the Online Retail II dataset.

## Objective

Predict which customers are likely to churn and identify which customers should receive a retention offer under a fixed budget.

## Approach

### Data Cleaning

- Removed duplicate transactions
- Removed transactions without Customer ID
- Identified cancelled transactions
- Removed transactions with invalid prices
- Created transaction revenue

### Customer Features

Customer-level features include:

- Recency
- Frequency
- Monetary value
- 90-day spend
- Average order value
- Customer tenure
- Cancellation rate
- UK indicator
- Number of countries
- Single-order indicator
- Wholesale indicator

All features are calculated using only information available before the prediction cutoff.

### Churn Model

A logistic regression model is evaluated using walk-forward, out-of-time validation and compared against a recency-based baseline.

Metrics:

- PR-AUC
- ROC-AUC
- Brier score
- Reliability curve

### Final Test Results

| Model | PR-AUC | ROC-AUC | Brier |
|---|---:|---:|---:|
| Recency baseline | 0.642 | 0.699 | 0.239 |
| Logistic regression | 0.727 | 0.757 | 0.208 |

### Targeting Policies

Three policies are compared:

1. Recency
2. Churn-only
3. Expected value

Expected value:

`P(churn) × save rate × margin × spend90 − offer cost`

Default assumptions:

- Budget: $5,000
- Offer cost: $15
- Margin: 30%
- Save rate: 25%

### Targeting Results

| Policy | Customers | Cost | Net Profit | ROI |
|---|---:|---:|---:|---:|
| A. Recency | 333 | $4,995 | -$4,995 | -100% |
| B. Churn-only | 333 | $4,995 | -$4,995 | -100% |
| C. Expected value | 333 | $4,995 | $4,493.14 | 89.95% |

The expected-value policy performs best because it considers both churn risk and customer economic value.

## Project Structure

```text
ANTBOX/
├── app/
│   └── app.py
├── src/
│   ├── __init__.py
│   ├── clean.py
│   ├── features.py
│   ├── policy.py
│   └── run.py
├── tests/
│   └── test_leakage.py
├── outputs/
│   ├── customers.csv
│   ├── backtest.csv
│   ├── test_scores.csv
│   ├── policy.csv
│   └── reliability.png
├── requirements.txt
├── README.md
└── .gitignore
```

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python -m src.run
```

Run the tests:

```bash
pytest
```

Run the dashboard:

```bash
streamlit run app/app.py
```

## Limitations

The save rate is an assumption rather than an experimentally measured value. A controlled treatment and holdout experiment would be required to estimate the true incremental impact of the retention offer.