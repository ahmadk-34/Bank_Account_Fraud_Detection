# Bank Account Fraud Detection

This is our project for the Projects in Machine Learning course at the University of Haifa.

## Project Overview

The goal of this project is to detect fraudulent bank account applications using machine learning.

Since only around 1% of applications are fraudulent, accuracy alone is not sufficient to evaluate model performance. We focus on Average Precision, Precision–Recall curves, and Recall at a maximum False Positive Rate of 5%.

## Dataset

We use the `Base.csv` file from the Bank Account Fraud (BAF) dataset.

The dataset contains 1,000,000 applications over 8 months.

- Months 0–4: Training
- Month 5: Validation
- Months 6–7: Final testing (reserved for Stage 3)

The dataset can be downloaded from [Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022).

Place `Base.csv` inside the `data/` directory.

## Data Exploration

The `data_analysis/` directory contains our Exploratory Data Analysis (EDA) scripts.

We explored:

- Class distribution
- Fraud rates across months
- Missing values
- Numerical feature distributions
- Categorical fraud rates
- Feature correlations

## Stage 1 — Rare Fraud

In this stage, we investigated how to evaluate a fraud detector when fraudulent applications represent only a small percentage of the data.

### Experiments

1. Never-Fraud Baseline
2. Data Preprocessing
3. Standard Logistic Regression
4. Decision Threshold Analysis
5. Balanced Logistic Regression

### Results

| Model | Average Precision | Recall at FPR ≤ 5% |
|---|---:|---:|
| Standard Logistic Regression | 0.154753 | 0.501063 |
| Balanced Logistic Regression | 0.149810 | 0.500354 |

Class weighting increased recall at the default classification threshold but did not improve the overall ranking compared with standard Logistic Regression.

Standard Logistic Regression was selected as the baseline for Stage 2.

## Stage 2 — Random Forest

In this stage, we investigated whether Random Forest could improve fraud detection by learning nonlinear patterns and feature interactions.

### Experiments

1. Random Forest preprocessing
2. Initial Random Forest evaluation
3. Tree depth analysis
4. Minimum leaf size analysis
5. Class weight analysis
6. Spearman rank correlation analysis
7. Final model comparison
8. Comprehensive results summary

We evaluated 10 distinct Random Forest configurations using the same temporal split and evaluation metrics as Stage 1.

### Results

| Model | Average Precision | Recall at FPR ≤ 5% | Fraud Detected |
|---|---:|---:|---:|
| Logistic Regression | 0.154753 | 0.501063 | 707 |
| Initial Random Forest | 0.131375 | 0.451453 | 637 |
| Random Forest — Best AP | 0.149284 | 0.491141 | 693 |
| Random Forest — Best Recall | 0.131811 | 0.498937 | 704 |

### Selected Random Forest Configuration

- Number of trees: 100
- Maximum depth: 8
- Minimum samples per leaf: 1
- Maximum features: sqrt
- Class weight: balanced_subsample
- Random state: 42

The complete experimental results are available in `reports/stage2/comprehensive_results.csv`.

### Saved Models

The selected Logistic Regression and Random Forest pipelines are generated in the `models/` directory, together with their validation thresholds.

These models will be used in Stage 3.

## Stage 3 — Decisions Under a Limited Review Budget

Planned experiments:

- Temporal generalization
- Fixed-threshold evaluation
- Top-K review policies
- Review budgets of 1% and 5%
- Final model and review policy recommendation

Stage 3 has not started yet. Months 6 and 7 remain reserved for final testing.

## Project Structure

| Directory or File | Description |
|---|---|
| `data/` | Dataset |
| `data_analysis/` | Exploratory Data Analysis |
| `stage1/` | Stage 1 experiments |
| `stage2/` | Stage 2 experiments |
| `reports/stage1/` | Stage 1 figures and results |
| `reports/stage2/` | Stage 2 figures and results |
| `models/` | Generated trained model pipelines |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |

## How to Run

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

Run all Stage 1 experiments:

```bash
python stage1/run_all.py
```

Run all Stage 2 experiments:

```bash
python stage2/run_all.py
```

All figures and experimental results are generated automatically in the corresponding report directories.

## Reproducibility

All experiments use a fixed random seed of 42 and the same temporal data split.

Preprocessing is fitted only on the training data. The final testing months are reserved for Stage 3.

