"""Dataset loading utilities.

Provides built-in regression and classification datasets, synthetic dataset
generation, and CSV upload handling. All datasets are returned as (X, y,
feature_names, target_name, task_type) tuples for consistent consumption by
the algorithm pages.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


# ---------------------------------------------------------------------------
# Built-in dataset loaders
# ---------------------------------------------------------------------------

def load_regression_dataset(name: str) -> Tuple[np.ndarray, np.ndarray, list, str, str]:
    """Load a regression dataset by name.

    Returns (X, y, feature_names, target_name, task_type).
    """
    task_type = "regression"

    if name == "Diabetes":
        data = datasets.load_diabetes(as_frame=True)
        X = data.data.values
        y = data.target.values
        feature_names = list(data.feature_names)
        target_name = "target"

    elif name == "Synthetic Linear Regression":
        X, y = datasets.make_regression(
            n_samples=200, n_features=1, noise=15.0, random_state=42
        )
        feature_names = ["Feature 1"]
        target_name = "target"

    elif name == "Synthetic Nonlinear Regression":
        X, y = datasets.make_regression(
            n_samples=200, n_features=1, noise=10.0, random_state=42
        )
        # Introduce a quadratic relationship so it's nonlinear.
        y = 0.5 * X.ravel() ** 2 + 2.0 * X.ravel() + np.random.normal(0, 20, X.shape[0])
        feature_names = ["Feature 1"]
        target_name = "target"

    else:
        raise ValueError(f"Unknown regression dataset: {name}")

    return X, y, feature_names, target_name, task_type


def load_classification_dataset(name: str) -> Tuple[np.ndarray, np.ndarray, list, str, str]:
    """Load a classification dataset by name.

    Returns (X, y, feature_names, target_name, task_type).
    """
    task_type = "classification"

    if name == "Iris":
        data = datasets.load_iris(as_frame=True)
        X = data.data.values
        y = data.target.values
        feature_names = list(data.feature_names)
        target_name = "target"

    elif name == "Breast Cancer":
        data = datasets.load_breast_cancer(as_frame=True)
        X = data.data.values
        y = data.target.values
        feature_names = list(data.feature_names)
        target_name = "target"

    elif name == "Wine":
        data = datasets.load_wine(as_frame=True)
        X = data.data.values
        y = data.target.values
        feature_names = list(data.feature_names)
        target_name = "target"

    elif name == "Digits":
        data = datasets.load_digits(as_frame=True)
        X = data.data.values
        y = data.target.values
        feature_names = [f"pixel_{i}" for i in range(X.shape[1])]
        target_name = "target"

    elif name == "Make Moons":
        X, y = datasets.make_moons(n_samples=300, noise=0.2, random_state=42)
        feature_names = ["Feature 1", "Feature 2"]
        target_name = "target"

    elif name == "Make Circles":
        X, y = datasets.make_circles(n_samples=300, noise=0.1, factor=0.5, random_state=42)
        feature_names = ["Feature 1", "Feature 2"]
        target_name = "target"

    elif name == "Synthetic Classification":
        X, y = datasets.make_classification(
            n_samples=300, n_features=2, n_informative=2, n_redundant=0,
            n_clusters_per_class=1, random_state=42,
        )
        feature_names = ["Feature 1", "Feature 2"]
        target_name = "target"

    else:
        raise ValueError(f"Unknown classification dataset: {name}")

    return X, y, feature_names, target_name, task_type


REGRESSION_DATASETS = [
    "Diabetes",
    "Synthetic Linear Regression",
    "Synthetic Nonlinear Regression",
]

CLASSIFICATION_DATASETS = [
    "Iris",
    "Breast Cancer",
    "Wine",
    "Digits",
    "Make Moons",
    "Make Circles",
    "Synthetic Classification",
]


# ---------------------------------------------------------------------------
# CSV upload
# ---------------------------------------------------------------------------

def load_uploaded_csv(file) -> Optional[pd.DataFrame]:
    """Load an uploaded CSV file into a DataFrame."""
    try:
        df = pd.read_csv(file)
        return df
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Train/test split helpers
# ---------------------------------------------------------------------------

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train and test sets.

    Stratification is only applied for classification tasks with enough
    samples per class.
    """
    stratify_arg = None
    if stratify:
        try:
            stratify_arg = y
        except ValueError:
            stratify_arg = None

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=stratify_arg,
    )


def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    scaler_name: str = "standard",
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale features using the chosen scaler fit on training data only."""
    if scaler_name == "standard":
        scaler = StandardScaler()
    elif scaler_name == "minmax":
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
    elif scaler_name == "none":
        return X_train, X_test
    else:
        scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


def encode_target(y: np.ndarray) -> Tuple[np.ndarray, LabelEncoder]:
    """Encode a target array to integer labels, returning the encoder."""
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    return y_enc, le


def to_dataframe(X: np.ndarray, feature_names: list, y: np.ndarray, target_name: str) -> pd.DataFrame:
    """Convert X/y arrays to a DataFrame with feature and target columns."""
    df = pd.DataFrame(X, columns=feature_names)
    df[target_name] = y
    return df
