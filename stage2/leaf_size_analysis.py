
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_curve,
    confusion_matrix,
    precision_recall_curve
)

from preprocessing import prepare_data, RANDOM_STATE


# Output directory
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "reports"
    / "stage2"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Logistic Regression baseline
LR_AP = 0.15475307910397806
LR_RECALL = 0.5010630758327428

# Best depth from Experiment 2
BEST_DEPTH = 8


# 1. Prepare data
print("=" * 70)
print("STAGE 2 - LEAF SIZE AND CLASS WEIGHTS")
print("=" * 70)

X_train, X_val, y_train, y_val, _ = prepare_data()


# 2. Define experiments
leaf_sizes = [1, 10, 50]

class_weights = [
    None,
    "balanced_subsample"
]

results = []
model_scores = {}


# 3. Train all six models
for leaf_size in leaf_sizes:

    for class_weight in class_weights:

        weight_name = (
            "Unweighted"
            if class_weight is None
            else "Balanced"
        )

        model_name = f"Leaf {leaf_size} - {weight_name}"

        print("\n" + "=" * 70)
        print(model_name)
        print("=" * 70)

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=BEST_DEPTH,
            min_samples_leaf=leaf_size,
            max_features="sqrt",
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        # Training
        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        # Fraud scores
        y_scores = model.predict_proba(X_val)[:, 1]

        model_scores[(leaf_size, weight_name)] = y_scores

        # Average Precision
        ap = average_precision_score(y_val, y_scores)

        # Recall at FPR <= 5%
        fpr, tpr, thresholds = roc_curve(
            y_val,
            y_scores,
            drop_intermediate=False
        )

        valid_indices = np.where(fpr <= 0.05)[0]

        best_index = valid_indices[
            np.argmax(tpr[valid_indices])
        ]

        threshold = thresholds[best_index]

        y_pred = (y_scores >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            y_pred,
            labels=[0, 1]
        ).ravel()

        recall = tp / (tp + fn)

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0
        )

        actual_fpr = fp / (fp + tn)

        unique_scores = np.unique(y_scores).size

        legitimate_scores = y_scores[y_val == 0]
        fraudulent_scores = y_scores[y_val == 1]

        # Store results
        results.append({
            "Model": model_name,
            "Max Depth": BEST_DEPTH,
            "Min Samples Leaf": leaf_size,
            "Class Weight": weight_name,
            "Average Precision": ap,
            "Recall at 5% FPR": recall,
            "Precision at 5% FPR": precision,
            "Actual FPR": actual_fpr,
            "Threshold": threshold,
            "Fraud Detected": tp,
            "Fraud Missed": fn,
            "False Positives": fp,
            "Unique Scores": unique_scores,
            "Mean Legitimate Score": legitimate_scores.mean(),
            "Mean Fraud Score": fraudulent_scores.mean(),
            "Training Time": training_time
        })

        # Print results
        print(f"Training time: {training_time:.2f} seconds")
        print(f"Average Precision: {ap:.6f}")
        print(f"Recall at 5% FPR: {recall:.6f}")
        print(f"Precision at 5% FPR: {precision:.6f}")
        print(f"Actual FPR: {actual_fpr:.6f}")
        print(f"Threshold: {threshold:.6f}")

        print("Fraud detected:", tp)
        print("Fraud missed:", fn)
        print("False positives:", fp)
        print("Unique scores:", unique_scores)

        print(
            f"Mean legitimate score: "
            f"{legitimate_scores.mean():.6f}"
        )

        print(
            f"Mean fraudulent score: "
            f"{fraudulent_scores.mean():.6f}"
        )

        del model


# 4. Create results table
results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("FINAL LEAF SIZE AND CLASS WEIGHT COMPARISON")
print("=" * 70)

comparison_columns = [
    "Min Samples Leaf",
    "Class Weight",
    "Average Precision",
    "Recall at 5% FPR",
    "Actual FPR",
    "Fraud Detected"
]

print(
    results_df[comparison_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

results_df.to_csv(
    OUTPUT_DIR / "leaf_size_analysis_results.csv",
    index=False
)


# 5. Spearman Rank Correlation
print("\n" + "=" * 70)
print("SPEARMAN RANK CORRELATION")
print("=" * 70)

correlation_results = []

for leaf_size in leaf_sizes:

    standard_scores = model_scores[
        (leaf_size, "Unweighted")
    ]

    balanced_scores = model_scores[
        (leaf_size, "Balanced")
    ]

    correlation, _ = spearmanr(
        standard_scores,
        balanced_scores
    )

    correlation_results.append({
        "Min Samples Leaf": leaf_size,
        "Spearman Correlation": correlation
    })

    print(
        f"Leaf size {leaf_size}: "
        f"{correlation:.6f}"
    )

print("Stage 1 Logistic Regression correlation: 0.991867")

pd.DataFrame(correlation_results).to_csv(
    OUTPUT_DIR / "rank_correlation_results.csv",
    index=False
)


# 6. Plot Recall comparison
positions = np.arange(len(leaf_sizes))
width = 0.35

unweighted = (
    results_df[
        results_df["Class Weight"] == "Unweighted"
    ]
    .set_index("Min Samples Leaf")
    .loc[leaf_sizes]
)

balanced = (
    results_df[
        results_df["Class Weight"] == "Balanced"
    ]
    .set_index("Min Samples Leaf")
    .loc[leaf_sizes]
)

plt.figure(figsize=(10, 6))

plt.bar(
    positions - width / 2,
    unweighted["Recall at 5% FPR"],
    width,
    label="Unweighted",
    color="steelblue"
)

plt.bar(
    positions + width / 2,
    balanced["Recall at 5% FPR"],
    width,
    label="Balanced Subsample",
    color="darkorange"
)

plt.axhline(
    LR_RECALL,
    color="gray",
    linestyle="--",
    label=f"Logistic Regression ({LR_RECALL:.4f})"
)

plt.xticks(positions, leaf_sizes)
plt.xlabel("Minimum Samples per Leaf")
plt.ylabel("Recall at FPR <= 5%")
plt.title("Effect of Leaf Size and Class Weights on Recall")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "leaf_size_vs_recall.png",
    dpi=300
)

plt.close()


# 7. Plot Average Precision comparison
plt.figure(figsize=(10, 6))

plt.bar(
    positions - width / 2,
    unweighted["Average Precision"],
    width,
    label="Unweighted",
    color="steelblue"
)

plt.bar(
    positions + width / 2,
    balanced["Average Precision"],
    width,
    label="Balanced Subsample",
    color="darkorange"
)

plt.axhline(
    LR_AP,
    color="gray",
    linestyle="--",
    label=f"Logistic Regression ({LR_AP:.4f})"
)

plt.xticks(positions, leaf_sizes)
plt.xlabel("Minimum Samples per Leaf")
plt.ylabel("Average Precision")
plt.title("Effect of Leaf Size and Class Weights on AP")
plt.ylim(bottom=0)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "leaf_size_vs_average_precision.png",
    dpi=300
)

plt.close()


# 8. Precision-Recall Curves
plt.figure(figsize=(11, 7))

for (leaf_size, weight_name), scores in model_scores.items():

    precision, recall, _ = precision_recall_curve(
        y_val,
        scores
    )

    ap = average_precision_score(y_val, scores)

    plt.plot(
        recall,
        precision,
        label=f"Leaf {leaf_size} - {weight_name} (AP={ap:.4f})"
    )

plt.axhline(
    y_val.mean(),
    color="gray",
    linestyle="--",
    label="Random ranking baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves: Leaf Size and Class Weights")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "leaf_size_pr_comparison.png",
    dpi=300
)

plt.close()


# 9. Identify best model
best_model = results_df.sort_values(
    by=["Recall at 5% FPR", "Average Precision"],
    ascending=[False, False]
).iloc[0]

print("\n" + "=" * 70)
print("BEST MODEL IN LEAF SIZE EXPERIMENT")
print("=" * 70)

print("Model:", best_model["Model"])
print("Max depth:", best_model["Max Depth"])
print("Min samples leaf:", best_model["Min Samples Leaf"])
print("Class weight:", best_model["Class Weight"])

print(
    "Average Precision:",
    best_model["Average Precision"]
)

print(
    "Recall at 5% FPR:",
    best_model["Recall at 5% FPR"]
)

print("Fraud detected:", best_model["Fraud Detected"])

print(
    "Additional fraud vs Logistic Regression:",
    int(best_model["Fraud Detected"]) - 707
)

print(
    "Recall difference vs Logistic Regression:",
    f"{(best_model['Recall at 5% FPR'] - LR_RECALL) * 100:+.4f}",
    "percentage points"
)

print(
    "AP difference vs Logistic Regression:",
    f"{(best_model['Average Precision'] - LR_AP) * 100:+.4f}",
    "percentage points"
)

print("\nAll results and figures saved successfully!")

print("=" * 70)
print("LEAF SIZE AND CLASS WEIGHT ANALYSIS COMPLETED")
print("=" * 70)
