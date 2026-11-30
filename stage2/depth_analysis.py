
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_curve,
    confusion_matrix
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


# 1. Prepare data
print("=" * 70)
print("STAGE 2 - TREE DEPTH ANALYSIS")
print("=" * 70)

X_train, X_val, y_train, y_val, _ = prepare_data()


# 2. Define tree depths
depths = [1, 2, 4, 8, None]

results = []


# 3. Train a model for each depth
for depth in depths:

    depth_name = "Unlimited" if depth is None else str(depth)

    print("\n" + "=" * 60)
    print(f"Training Random Forest - Depth: {depth_name}")
    print("=" * 60)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=depth,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # Training
    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    # Fraud scores
    y_scores = model.predict_proba(X_val)[:, 1]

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
    precision = tp / (tp + fp) if tp + fp else 0
    actual_fpr = fp / (fp + tn)

    # Additional diagnostics
    unique_scores = np.unique(y_scores).size

    average_tree_depth = np.mean([
        tree.get_depth()
        for tree in model.estimators_
    ])

    # Store results
    results.append({
        "Depth": depth_name,
        "Average Precision": ap,
        "Recall at 5% FPR": recall,
        "Precision at 5% FPR": precision,
        "Actual FPR": actual_fpr,
        "Threshold": threshold,
        "Fraud Detected": tp,
        "Fraud Missed": fn,
        "False Positives": fp,
        "Unique Scores": unique_scores,
        "Average Tree Depth": average_tree_depth,
        "Training Time": training_time
    })

    # Display results
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Average Precision: {ap:.6f}")
    print(f"Recall at 5% FPR: {recall:.6f}")
    print(f"Precision at 5% FPR: {precision:.6f}")
    print(f"Actual FPR: {actual_fpr:.6f}")
    print(f"Selected threshold: {threshold:.6f}")

    print("Fraud detected:", tp)
    print("Fraud missed:", fn)
    print("False positives:", fp)

    print("Unique fraud scores:", unique_scores)
    print(f"Average actual tree depth: {average_tree_depth:.2f}")

    del model


# 4. Create results table
results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("FINAL TREE DEPTH COMPARISON")
print("=" * 70)

comparison_columns = [
    "Depth",
    "Average Precision",
    "Recall at 5% FPR",
    "Actual FPR",
    "Fraud Detected",
    "Training Time"
]

print(
    results_df[comparison_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# 5. Save results
results_df.to_csv(
    OUTPUT_DIR / "depth_analysis_results.csv",
    index=False
)


# 6. Plot recall against tree depth
labels = results_df["Depth"].tolist()
positions = np.arange(len(labels))

plt.figure(figsize=(10, 6))

plt.plot(
    positions,
    results_df["Recall at 5% FPR"],
    marker="o",
    linewidth=2,
    markersize=8,
    color="forestgreen",
    label="Random Forest"
)

plt.axhline(
    y=LR_RECALL,
    color="royalblue",
    linestyle="--",
    label=f"Logistic Regression ({LR_RECALL:.4f})"
)

for i, value in enumerate(results_df["Recall at 5% FPR"]):
    plt.annotate(
        f"{value:.4f}",
        (positions[i], value),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center"
    )

plt.xticks(positions, labels)
plt.xlabel("Maximum Tree Depth")
plt.ylabel("Recall at FPR <= 5%")
plt.title("Effect of Tree Depth on Fraud Detection")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "depth_vs_recall.png",
    dpi=300
)

plt.close()


# 7. Plot Average Precision against tree depth
plt.figure(figsize=(10, 6))

plt.plot(
    positions,
    results_df["Average Precision"],
    marker="o",
    linewidth=2,
    markersize=8,
    color="darkorange",
    label="Random Forest"
)

plt.axhline(
    y=LR_AP,
    color="royalblue",
    linestyle="--",
    label=f"Logistic Regression ({LR_AP:.4f})"
)

for i, value in enumerate(results_df["Average Precision"]):
    plt.annotate(
        f"{value:.4f}",
        (positions[i], value),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center"
    )

plt.xticks(positions, labels)
plt.xlabel("Maximum Tree Depth")
plt.ylabel("Average Precision")
plt.title("Effect of Tree Depth on Average Precision")
plt.ylim(bottom=0)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "depth_vs_average_precision.png",
    dpi=300
)

plt.close()


# 8. Identify best model
best_model = results_df.loc[
    results_df["Recall at 5% FPR"].idxmax()
]

print("\n" + "=" * 70)
print("BEST RANDOM FOREST DEPTH")
print("=" * 70)

print("Best depth:", best_model["Depth"])

print(
    "Best recall:",
    best_model["Recall at 5% FPR"]
)

print(
    "Average Precision:",
    best_model["Average Precision"]
)

print(
    "Fraud detected:",
    best_model["Fraud Detected"]
)

print(
    "Recall difference vs Logistic Regression:",
    f"{(best_model['Recall at 5% FPR'] - LR_RECALL) * 100:+.4f}",
    "percentage points"
)

print("\nAll results and figures saved successfully!")

print("=" * 70)
print("TREE DEPTH ANALYSIS COMPLETED")
print("=" * 70)
