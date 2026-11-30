
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix
)


# ==========================================================
# CONFIGURATION
# ==========================================================

RANDOM_STATE = 42
MAX_FPR = 0.05

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "Base.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "stage2"
MODELS_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 1. LOAD AND SPLIT DATA
# ==========================================================

print("=" * 70)
print("STAGE 2 - FINAL MODEL COMPARISON")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

train_df = df[df["month"].between(0, 4)].copy()
val_df = df[df["month"] == 5].copy()

drop_columns = [
    "fraud_bool",
    "month",
    "device_fraud_count"
]

X_train = train_df.drop(columns=drop_columns)
y_train = train_df["fraud_bool"]

X_val = val_df.drop(columns=drop_columns)
y_val = val_df["fraud_bool"]

numerical_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os"
]

print("\nTraining applications:", len(y_train))
print("Validation applications:", len(y_val))
print("Validation fraud cases:", y_val.sum())


# ==========================================================
# 2. PREPROCESSING
# ==========================================================

def create_preprocessor(scale=False):

    numerical_transformer = (
        StandardScaler() if scale else "passthrough"
    )

    return ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_transformer,
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )


# ==========================================================
# 3. CREATE MODELS
# ==========================================================

models = {
    "Logistic Regression": Pipeline([
        ("preprocessing", create_preprocessor(scale=True)),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ]),

    "Initial Random Forest": Pipeline([
        ("preprocessing", create_preprocessor(scale=False)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]),

    "Best RF by AP": Pipeline([
        ("preprocessing", create_preprocessor(scale=False)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]),

    "Best RF by Recall": Pipeline([
        ("preprocessing", create_preprocessor(scale=False)),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
}


# ==========================================================
# 4. UNIFIED EVALUATION FUNCTION
# ==========================================================

def evaluate_model(y_true, y_scores):

    ap = average_precision_score(y_true, y_scores)

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_scores,
        drop_intermediate=False
    )

    valid_indices = np.where(fpr <= MAX_FPR)[0]

    best_index = valid_indices[
        np.argmax(tpr[valid_indices])
    ]

    threshold = thresholds[best_index]

    y_pred = (y_scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn)
    actual_fpr = fp / (fp + tn)

    return {
        "Average Precision": ap,
        "Recall at 5% FPR": recall,
        "Precision at 5% FPR": precision,
        "Actual FPR": actual_fpr,
        "Threshold": threshold,
        "Fraud Detected": tp,
        "Fraud Missed": fn,
        "False Positives": fp,
        "True Negatives": tn,
        "Flagged Applications": tp + fp,
        "Unique Scores": np.unique(y_scores).size
    }


# ==========================================================
# 5. TRAIN AND EVALUATE ALL MODELS
# ==========================================================

results = []
all_scores = {}

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print(model_name.upper())
    print("=" * 70)

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    y_scores = model.predict_proba(X_val)[:, 1]

    all_scores[model_name] = y_scores

    metrics = evaluate_model(y_val, y_scores)

    metrics["Model"] = model_name
    metrics["Training Time"] = training_time

    results.append(metrics)

    print(f"Training time: {training_time:.2f} seconds")

    for metric, value in metrics.items():

        if metric in ["Model", "Training Time"]:
            continue

        if isinstance(value, (float, np.floating)):
            print(f"{metric}: {value:.6f}")
        else:
            print(f"{metric}: {value}")

    # Save selected models with their preprocessing
    # and validation threshold for Stage 3.

    if model_name == "Logistic Regression":

        joblib.dump(
            {
                "model": model,
                "threshold": metrics["Threshold"],
                "training_months": [0, 1, 2, 3, 4],
                "validation_month": 5
            },
            MODELS_DIR / "logistic_regression.joblib",
            compress=3
        )

        print("Logistic Regression saved!")

    elif model_name == "Best RF by Recall":

        joblib.dump(
            {
                "model": model,
                "threshold": metrics["Threshold"],
                "training_months": [0, 1, 2, 3, 4],
                "validation_month": 5
            },
            MODELS_DIR / "random_forest.joblib",
            compress=3
        )

        print("Selected Random Forest saved!")


# ==========================================================
# 6. FINAL RESULTS TABLE
# ==========================================================

results_df = pd.DataFrame(results)

columns = [
    "Model",
    "Average Precision",
    "Recall at 5% FPR",
    "Precision at 5% FPR",
    "Actual FPR",
    "Fraud Detected",
    "Fraud Missed"
]

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(
    results_df[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

results_df.to_csv(
    OUTPUT_DIR / "final_results.csv",
    index=False
)


# ==========================================================
# 7. PRECISION-RECALL COMPARISON
# ==========================================================

colors = {
    "Logistic Regression": "royalblue",
    "Initial Random Forest": "gray",
    "Best RF by AP": "darkorange",
    "Best RF by Recall": "forestgreen"
}

plt.figure(figsize=(11, 7))

for model_name, scores in all_scores.items():

    precision, recall, _ = precision_recall_curve(
        y_val,
        scores
    )

    ap = average_precision_score(y_val, scores)

    plt.plot(
        recall,
        precision,
        linewidth=2,
        color=colors[model_name],
        label=f"{model_name} (AP={ap:.4f})"
    )

plt.axhline(
    y_val.mean(),
    color="black",
    linestyle="--",
    label="Random ranking baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Final Precision-Recall Model Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "final_pr_comparison.png",
    dpi=300
)

plt.close()


# ==========================================================
# 8. RECALL COMPARISON
# ==========================================================

plt.figure(figsize=(11, 6))

bars = plt.bar(
    results_df["Model"],
    results_df["Recall at 5% FPR"],
    color=[colors[name] for name in results_df["Model"]]
)

for bar in bars:

    value = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.01,
        f"{value:.4f}",
        ha="center"
    )

plt.ylabel("Recall at FPR <= 5%")
plt.title("Final Recall Comparison")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "final_recall_comparison.png",
    dpi=300
)

plt.close()


# ==========================================================
# 9. AVERAGE PRECISION COMPARISON
# ==========================================================

plt.figure(figsize=(11, 6))

bars = plt.bar(
    results_df["Model"],
    results_df["Average Precision"],
    color=[colors[name] for name in results_df["Model"]]
)

for bar in bars:

    value = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.002,
        f"{value:.4f}",
        ha="center"
    )

plt.ylabel("Average Precision")
plt.title("Final Average Precision Comparison")

plt.ylim(
    0,
    results_df["Average Precision"].max() * 1.2
)

plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "final_ap_comparison.png",
    dpi=300
)

plt.close()


# ==========================================================
# 10. BEST MODELS
# ==========================================================

best_recall = results_df.loc[
    results_df["Recall at 5% FPR"].idxmax()
]

best_ap = results_df.loc[
    results_df["Average Precision"].idxmax()
]

print("\n" + "=" * 70)
print("FINAL CONCLUSIONS")
print("=" * 70)

print("Best model by Recall:", best_recall["Model"])
print("Recall:", best_recall["Recall at 5% FPR"])

print("\nBest model by AP:", best_ap["Model"])
print("Average Precision:", best_ap["Average Precision"])

print("\nSaved models:", MODELS_DIR)
print("Saved results:", OUTPUT_DIR)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON COMPLETED")
print("=" * 70)
