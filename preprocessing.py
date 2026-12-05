import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_prepare_data(random_state: int = 42):
    """
    Loads the UCI Room Occupancy Estimation dataset (ID: 864),
    removes non-sensor timestamp columns, performs a stratified 70/15/15
    train/validation/test split, and applies StandardScaler fitted strictly
    on the training set to prevent data leakage.
    """
    # 1. Fetch dataset directly from UCI Machine Learning Repository
    dataset = fetch_ucirepo(id=864)
    X = dataset.data.features.copy()
    y = dataset.data.targets.iloc[:, 0].copy()

    # 2. Drop Date and Time so models learn strictly from physical sensor readings
    timestamp_cols = [col for col in ["Date", "Time"] if col in X.columns]
    X = X.drop(columns=timestamp_cols)

    feature_names = list(X.columns)
    class_names = sorted(y.unique().tolist())

    # 3. Stratified Split: 70% Train, 15% Validation, 15% Test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    # 4. Feature Scaling: Fit ONLY on training data, then transform val & test
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train.to_numpy(),
        "y_val": y_val.to_numpy(),
        "y_test": y_test.to_numpy(),
        "feature_names": feature_names,
        "class_names": class_names,
        "scaler": scaler,
    }


# Quick verification block when running this file directly
if __name__ == "__main__":
    data = load_and_prepare_data()
    print("Dataset loaded and preprocessed successfully!")
    print(f"Features ({len(data['feature_names'])}): {data['feature_names']}")
    print(f"Classes: {data['class_names']}")
    print(f"Train shape: {data['X_train'].shape} | Class counts: {np.bincount(data['y_train'])}")
    print(f"Val shape:   {data['X_val'].shape} | Class counts: {np.bincount(data['y_val'])}")
    print(f"Test shape:  {data['X_test'].shape} | Class counts: {np.bincount(data['y_test'])}")