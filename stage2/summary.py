
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "reports" / "stage2"

print("=" * 80)
print("STAGE 2 - COMPREHENSIVE RESULTS SUMMARY")
print("=" * 80)


# 1. Load previous experiment results
depth_results = pd.read_csv(
    OUTPUT_DIR / "depth_analysis_results.csv"
)

leaf_results = pd.read_csv(
    OUTPUT_DIR / "leaf_size_analysis_results.csv"
)

final_results = pd.read_csv(
    OUTPUT_DIR / "final_results.csv"
)

results = []


# 2. Add Logistic Regression baseline
lr = final_results[
    final_results["Model"] == "Logistic Regression"
].iloc[0]

results.append({
    "Model": "Logistic Regression",
    "Depth": "N/A",
    "Leaf Size": "N/A",
    "Class Weight": "None",
    "Average Precision": lr["Average Precision"],
    "Recall at 5% FPR": lr["Recall at 5% FPR"],
    "Precision at 5% FPR": lr["Precision at 5% FPR"],
    "Actual FPR": lr["Actual FPR"],
    "Fraud Detected": lr["Fraud Detected"],
    "Fraud Missed": lr["Fraud Missed"],
    "Training Time": lr["Training Time"]
})


# 3. Add tree depth experiment results
for _, row in depth_results.iterrows():

    results.append({
        "Model": "Random Forest",
        "Depth": str(row["Depth"]),
        "Leaf Size": 1,
        "Class Weight": "None",
        "Average Precision": row["Average Precision"],
        "Recall at 5% FPR": row["Recall at 5% FPR"],
        "Precision at 5% FPR": row["Precision at 5% FPR"],
        "Actual FPR": row["Actual FPR"],
        "Fraud Detected": row["Fraud Detected"],
        "Fraud Missed": row["Fraud Missed"],
        "Training Time": row["Training Time"]
    })


# 4. Add leaf size and class weight results
for _, row in leaf_results.iterrows():

    # Already included in the depth experiment
    if (
        row["Min Samples Leaf"] == 1
        and row["Class Weight"] == "Unweighted"
    ):
        continue

    weight = (
        "None"
        if row["Class Weight"] == "Unweighted"
        else "balanced_subsample"
    )

    results.append({
        "Model": "Random Forest",
        "Depth": str(int(row["Max Depth"])),
        "Leaf Size": int(row["Min Samples Leaf"]),
        "Class Weight": weight,
        "Average Precision": row["Average Precision"],
        "Recall at 5% FPR": row["Recall at 5% FPR"],
        "Precision at 5% FPR": row["Precision at 5% FPR"],
        "Actual FPR": row["Actual FPR"],
        "Fraud Detected": row["Fraud Detected"],
        "Fraud Missed": row["Fraud Missed"],
        "Training Time": row["Training Time"]
    })


# 5. Create comprehensive results table
summary = pd.DataFrame(results)

summary = summary.sort_values(
    by=["Recall at 5% FPR", "Average Precision"],
    ascending=[False, False]
).reset_index(drop=True)

summary.insert(
    0,
    "Rank",
    range(1, len(summary) + 1)
)

print("\nCOMPREHENSIVE MODEL COMPARISON")
print("-" * 100)

display_columns = [
    "Rank",
    "Model",
    "Depth",
    "Leaf Size",
    "Class Weight",
    "Average Precision",
    "Recall at 5% FPR",
    "Fraud Detected"
]

print(
    summary[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# 6. Save comprehensive results
summary.to_csv(
    OUTPUT_DIR / "comprehensive_results.csv",
    index=False
)

print("\nComprehensive results saved!")


# 7. Create model labels
def create_label(row):

    if row["Model"] == "Logistic Regression":
        return "Logistic Regression"

    weight = (
        "Balanced"
        if row["Class Weight"] == "balanced_subsample"
        else "Unweighted"
    )

    return (
        f"RF | Depth {row['Depth']} | "
        f"Leaf {row['Leaf Size']} | {weight}"
    )


labels = summary.apply(create_label, axis=1)

colors = [
    "royalblue"
    if model == "Logistic Regression"
    else "forestgreen"
    for model in summary["Model"]
]


# 8. Plot comprehensive Recall comparison
plt.figure(figsize=(13, 8))

bars = plt.barh(
    labels,
    summary["Recall at 5% FPR"],
    color=colors
)

for bar in bars:

    value = bar.get_width()

    plt.text(
        value + 0.004,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.4f}",
        va="center"
    )

plt.gca().invert_yaxis()
plt.xlabel("Recall at FPR <= 5%")
plt.title("Stage 2 - Comprehensive Recall Comparison")
plt.xlim(0, 0.60)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "comprehensive_recall.png",
    dpi=300
)

plt.close()


# 9. Plot comprehensive Average Precision comparison
ap_summary = summary.sort_values(
    by="Average Precision",
    ascending=False
)

ap_labels = ap_summary.apply(create_label, axis=1)

ap_colors = [
    "royalblue"
    if model == "Logistic Regression"
    else "darkorange"
    for model in ap_summary["Model"]
]

plt.figure(figsize=(13, 8))

bars = plt.barh(
    ap_labels,
    ap_summary["Average Precision"],
    color=ap_colors
)

for bar in bars:

    value = bar.get_width()

    plt.text(
        value + 0.001,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.4f}",
        va="center"
    )

plt.gca().invert_yaxis()
plt.xlabel("Average Precision")
plt.title("Stage 2 - Comprehensive Average Precision Comparison")
plt.xlim(0, 0.18)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "comprehensive_ap.png",
    dpi=300
)

plt.close()


# 10. Identify best models
rf_results = summary[
    summary["Model"] == "Random Forest"
]

best_rf_recall = rf_results.loc[
    rf_results["Recall at 5% FPR"].idxmax()
]

best_rf_ap = rf_results.loc[
    rf_results["Average Precision"].idxmax()
]

print("\n" + "=" * 80)
print("FINAL STAGE 2 SUMMARY")
print("=" * 80)

print("Total unique models:", len(summary))
print("Random Forest configurations:", len(rf_results))

print("\nBest overall model by Recall:")
print(summary.iloc[0]["Model"])

print("\nBest Random Forest by Recall:")
print(best_rf_recall.to_string())

print("\nBest Random Forest by Average Precision:")
print(best_rf_ap.to_string())

print("\nAll summary files saved successfully!")

print("=" * 80)
print("STAGE 2 SUMMARY COMPLETED")
print("=" * 80)
