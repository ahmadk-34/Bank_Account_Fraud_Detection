
from pathlib import Path
import subprocess
import sys
import time


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE2_DIR = PROJECT_ROOT / "stage2"


# Stage 2 experiments in execution order
scripts = [
    "preprocessing.py",
    "random_forest.py",
    "depth_analysis.py",
    "leaf_size_analysis.py",
    "model_comparison.py",
    "summary.py"
]


print("=" * 70)
print("BANK ACCOUNT FRAUD DETECTION - STAGE 2")
print("=" * 70)

start_time = time.perf_counter()

completed = 0


# Run all experiments
for script in scripts:

    print(f"\nRunning {script}...", flush=True)
    print("-" * 70, flush=True)

    script_path = STAGE2_DIR / script

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT
    )

    # Stop if an experiment fails
    if result.returncode != 0:

        print(f"\nERROR: {script} failed.")

        print(
            f"Completed experiments: "
            f"{completed}/{len(scripts)}"
        )

        sys.exit(result.returncode)

    completed += 1

    print(f"\n{script} completed successfully!")

    print(
        f"Progress: {completed}/{len(scripts)} "
        f"({completed / len(scripts) * 100:.1f}%)"
    )


# Total execution time
total_time = time.perf_counter() - start_time


print("\n" + "=" * 70)
print("ALL STAGE 2 EXPERIMENTS COMPLETED!")
print("=" * 70)

print(f"Completed scripts: {completed}/{len(scripts)}")
print(f"Total execution time: {total_time:.2f} seconds")
print(f"Total execution time: {total_time / 60:.2f} minutes")

print("\nResults directory: reports/stage2/")
print("Saved models directory: models/")

print("=" * 70)
