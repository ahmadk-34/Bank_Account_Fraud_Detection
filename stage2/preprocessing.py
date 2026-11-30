
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "Base.csv"
)


def prepare_data():

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    # 2. Identify target column
    if "fraud_bool" in df.columns:
        target = "fraud_bool"
    elif "is_fraud" in df.columns:
        target = "is_fraud"
    else:
        raise ValueError("Fraud target column not found")

    print("Target column:", target)
    print("Dataset shape:", df.shape)

    # 3. Temporal split
    train = df[df["month"].between(0, 4)]
    val = df[df["month"] == 5]

    # 4. Check constant feature
    print(
        "device_fraud_count unique values:",
        train["device_fraud_count"].nunique()
    )

    # 5. Remove unnecessary columns
    drop_columns = [
        target,
        "month",
        "device_fraud_count"
    ]

    X_train = train.drop(columns=drop_columns)
    y_train = train[target]

    X_val = val.drop(columns=drop_columns)
    y_val = val[target]

    # 6. Identify categorical features
    categorical_features = [
        "payment_type",
        "employment_status",
        "housing_status",
        "source",
        "device_os"
    ]

    numerical_features = [
        col for col in X_train.columns
        if col not in categorical_features
    ]

    print("\nNumerical features:", len(numerical_features))
    print("Categorical features:", len(categorical_features))

    # 7. Preprocessing without scaling
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                "passthrough",
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    # 8. Fit on training data only
    X_train_processed = preprocessor.fit_transform(X_train)

    X_val_processed = preprocessor.transform(X_val)

    return (
        X_train_processed,
        X_val_processed,
        y_train,
        y_val,
        preprocessor
    )


if __name__ == "__main__":

    print("=" * 60)
    print("STAGE 2 - RANDOM FOREST PREPROCESSING")
    print("=" * 60)

    X_train, X_val, y_train, y_val, preprocessor = prepare_data()

    print("\n" + "=" * 60)
    print("PREPROCESSING RESULTS")
    print("=" * 60)

    print("\nTraining shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    print("\nTraining applications:", len(y_train))
    print("Validation applications:", len(y_val))

    print("\nTraining fraud cases:", y_train.sum())
    print("Validation fraud cases:", y_val.sum())

    print(f"\nTraining fraud rate: {y_train.mean() * 100:.4f}%")
    print(f"Validation fraud rate: {y_val.mean() * 100:.4f}%")

    print("\nStandardization: Disabled")
    print("One-Hot Encoding: Enabled")

    print("\nPreprocessing completed successfully!")
