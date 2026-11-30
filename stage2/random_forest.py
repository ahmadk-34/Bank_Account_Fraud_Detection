
from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    roc_curve
)

from preprocessing import prepare_data, RANDOM_STATE


# Output directory
OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "reports"
    / "stage2"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Prepare data
print("=" * 60)
print("STAGE 2 - RANDOM FOREST")
print("=" * 60)

X_train, X_val, y_train, y_val, _ = prepare_data()

print("\nTraining applications:", len(y_train))
print("Validation applications:", len(y_val))


# 2. Initialize Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight=None,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# 3. Train model
print("\nTraining Random Forest...")

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print("Training completed!")
print(f"Training time: {training_time:.2f} seconds")


# 4. Predictions
y_pred = model.predict(X_val)

y_scores = model.predict_proba(X_val)[:, 1]


# 5. Default threshold evaluation
ap = average_precision_score(y_val, y_scores)

print("\nRandom Forest Results")
print("-" * 60)

print("Accuracy:", accuracy_score(y_val, y_pred))
print("Precision:", precision_score(
    y_val, y_pred, zero_division=0
))
print("Recall:", recall_score(y_val, y_pred))
print("F1 Score:", f1_score(y_val, y_pred))
print("Average Precision:", ap)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred, labels=[0, 1]))


# 6. Recall at FPR <= 5%
fpr, tpr, thresholds = roc_curve(
    y_val,
    y_scores,
    drop_intermediate=False
)

valid_indices = np.where(fpr <= 0.05)[0]

best_index = valid_indices[
    np.argmax(tpr[valid_indices])
]

best_threshold = thresholds[best_index]

y_pred_fpr = (y_scores >= best_threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_val,
    y_pred_fpr,
    labels=[0, 1]
).ravel()

rf_recall = tp / (tp + fn)
rf_precision = tp / (tp + fp) if tp + fp else 0
actual_fpr = fp / (fp + tn)

print("\nRandom Forest at FPR <= 5%")
print("-" * 60)

print("Selected threshold:", best_threshold)
print("Actual FPR:", actual_fpr)
print("Precision:", rf_precision)
print("Recall:", rf_recall)

print("\nFraud detected (TP):", tp)
print("False alarms (FP):", fp)
print("Fraud missed (FN):", fn)
print("True negatives (TN):", tn)

print("Total flagged applications:", tp + fp)


# 7. Comparison with Stage 1 results
lr_ap = 0.15475307910397806
lr_recall = 0.5010630758327428

print("\nComparison with Logistic Regression")
print("-" * 60)

print(f"{'Metric':<25}{'Logistic':<15}{'Forest':<15}")

print(
    f"{'Average Precision':<25}"
    f"{lr_ap:<15.6f}{ap:<15.6f}"
)

print(
    f"{'Recall at 5% FPR':<25}"
    f"{lr_recall:<15.6f}{rf_recall:<15.6f}"
)

print(
    f"{'Fraud Detected':<25}"
    f"{707:<15}{tp:<15}"
)

print("\nPerformance difference:")

print(
    f"AP difference: "
    f"{(ap - lr_ap) * 100:+.4f} percentage points"
)

print(
    f"Recall difference: "
    f"{(rf_recall - lr_recall) * 100:+.4f} percentage points"
)

print(f"Additional fraud detected: {tp - 707:+d}")


# 8. Precision-Recall Curve
precision, recall, _ = precision_recall_curve(
    y_val,
    y_scores
)

plt.figure(figsize=(10, 7))

plt.plot(
    recall,
    precision,
    label=f"Random Forest (AP={ap:.4f})",
    color="forestgreen",
    linewidth=2
)

plt.axhline(
    y=y_val.mean(),
    color="gray",
    linestyle="--",
    label="Random ranking baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Random Forest Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "random_forest_pr_curve.png",
    dpi=300
)

plt.close()

print("\nPrecision-Recall Curve saved successfully!")

print("\n" + "=" * 60)
print("RANDOM FOREST EXPERIMENT COMPLETED")
print("=" * 60)
