"""Mathematical synthetic dataset generators with metadata.

Every generator returns a real pandas DataFrame built from the requested
parameters (no fabricated results) together with the information needed to
explain how the data was produced.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.datasets import (
    make_blobs,
    make_circles,
    make_classification,
    make_moons,
    make_regression,
)

from utils.state_manager import add_custom_dataset

CLASSIFICATION_GENERATORS = ["Make Classification", "Make Blobs", "Make Moons", "Make Circles"]
REGRESSION_GENERATORS = ["Make Regression", "Custom Linear Regression"]
TARGET_COLUMN = "target"


def _feature_names(n: int) -> list[str]:
    return [f"Feature {i + 1}" for i in range(n)]


def _parse_weights(weights: Optional[Any], n_classes: int) -> Optional[list[float]]:
    """Accept a comma-separated string or a sequence and validate class weights."""
    if weights is None:
        return None
    if isinstance(weights, str):
        text = weights.strip()
        if not text:
            return None
        parts = [p.strip() for p in text.split(",") if p.strip()]
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError("Class weights must be comma-separated numbers.") from exc
    else:
        vals = [float(v) for v in weights]
    if len(vals) != n_classes:
        raise ValueError(f"Provide exactly {n_classes} class weight(s).")
    if any(v < 0 for v in vals):
        raise ValueError("Class weights cannot be negative.")
    if sum(vals) <= 0:
        raise ValueError("At least one class weight must be positive.")
    return vals


def _class_counts(y: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(y, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values, counts)}


def _visual_features(features: list[str], n_vis: Optional[int]) -> list[str]:
    if not n_vis:
        return list(features)
    k = max(1, min(int(n_vis), len(features)))
    return list(features[:k])


def generate_classification(generator: str, params: dict) -> dict:
    """Generate a classification dataset and return a shared-dataset spec."""
    n_samples = int(params.get("n_samples", 300))
    random_state = int(params.get("random_state", 42))
    n_features = int(params.get("n_features", 2))
    if n_samples < 4:
        raise ValueError("Number of samples must be at least 4.")
    if n_features < 1:
        raise ValueError("Number of features must be at least 1.")

    if generator == "Make Classification":
        n_informative = int(params.get("n_informative", min(2, n_features)))
        n_redundant = int(params.get("n_redundant", 0))
        n_repeated = int(params.get("n_repeated", 0))
        n_classes = int(params.get("n_classes", 2))
        n_clusters = int(params.get("n_clusters_per_class", 1))
        class_sep = float(params.get("class_sep", 1.0))
        flip_y = float(params.get("flip_y", 0.01))
        weights = _parse_weights(params.get("weights"), n_classes)
        if n_classes < 2:
            raise ValueError("Number of classes must be at least 2.")
        if n_classes > n_samples:
            raise ValueError("Number of classes cannot exceed the number of samples.")
        if n_informative < 1:
            raise ValueError("At least one feature must be informative.")
        if n_redundant < 0 or n_repeated < 0:
            raise ValueError("Redundant and repeated feature counts cannot be negative.")
        if n_informative + n_redundant + n_repeated > n_features:
            raise ValueError("Informative + redundant + repeated features cannot exceed the total features.")
        if n_clusters < 1:
            raise ValueError("Clusters per class must be at least 1.")
        if n_clusters * n_classes > n_samples:
            raise ValueError("Clusters per class × classes cannot exceed the number of samples.")
        if not 0.0 <= flip_y <= 0.5:
            raise ValueError("Label noise (flip_y) must be between 0 and 0.5.")
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=n_redundant,
            n_repeated=n_repeated,
            n_classes=n_classes,
            n_clusters_per_class=n_clusters,
            weights=weights,
            class_sep=class_sep,
            flip_y=flip_y,
            random_state=random_state,
        )
        noise = flip_y
        extra = {
            "n_informative": n_informative, "n_redundant": n_redundant,
            "n_repeated": n_repeated, "n_classes": n_classes,
            "n_clusters_per_class": n_clusters, "class_sep": class_sep,
            "class_weights": weights, "flip_y": flip_y,
        }
    elif generator == "Make Blobs":
        n_centers = int(params.get("n_centers", params.get("n_classes", 3)))
        class_std = float(params.get("cluster_std", 1.0))
        separation = float(params.get("center_box", 5.0))
        n_classes = n_centers
        weights = _parse_weights(params.get("weights"), n_classes)
        if n_centers < 2:
            raise ValueError("Choose at least two centers/classes.")
        if n_centers > n_samples:
            raise ValueError("Number of centers cannot exceed the number of samples.")
        if class_std <= 0:
            raise ValueError("Cluster standard deviation must be positive.")
        if separation <= 0:
            raise ValueError("Cluster separation must be positive.")
        counts = None
        if weights is not None:
            w = np.asarray(weights, dtype=float)
            w = w / w.sum()
            counts = np.maximum(1, np.floor(w * n_samples).astype(int))
            counts[0] += n_samples - int(counts.sum())
            if counts[0] < 1:
                raise ValueError("Class weights leave too few samples for the first class.")
        center_rng = np.random.RandomState(random_state)
        centers = center_rng.uniform(-separation, separation, size=(n_centers, n_features))
        X, y = make_blobs(
            n_samples=counts if counts is not None else n_samples,
            n_features=n_features,
            centers=centers,
            cluster_std=class_std,
            shuffle=True,
            random_state=random_state,
        )
        noise = class_std
        extra = {
            "n_centers": n_centers, "n_classes": n_classes,
            "cluster_std": class_std, "cluster_separation": separation,
            "class_weights": weights,
        }
    elif generator == "Make Moons":
        noise = float(params.get("noise", 0.2))
        if n_features != 2:
            raise ValueError("Make Moons produces exactly two features.")
        if noise < 0:
            raise ValueError("Noise must be non-negative.")
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
        extra = {"n_classes": 2, "noise": noise}
    elif generator == "Make Circles":
        noise = float(params.get("noise", 0.1))
        factor = float(params.get("factor", 0.5))
        if n_features != 2:
            raise ValueError("Make Circles produces exactly two features.")
        if noise < 0:
            raise ValueError("Noise must be non-negative.")
        if not 0.0 < factor < 1.0:
            raise ValueError("Inner-circle factor must be between 0 and 1.")
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=factor, random_state=random_state)
        extra = {"n_classes": 2, "noise": noise, "factor": factor}
    else:
        raise ValueError(f"Unknown classification generator: {generator}")

    names = _feature_names(X.shape[1])
    df = pd.DataFrame(X, columns=names)
    df[TARGET_COLUMN] = y
    visual = _visual_features(names, params.get("n_vis_features"))
    metadata = {
        "kind": "synthetic",
        "task": "Classification",
        "generator": generator,
        "params": {
            "n_samples": int(n_samples), "n_features": int(n_features),
            "random_state": random_state, **extra,
        },
        "noise": noise,
        "random_state": random_state,
        "class_counts": _class_counts(np.asarray(y)),
        "visual_features": visual,
        "feature_names": names,
        "target": TARGET_COLUMN,
        "label_column": TARGET_COLUMN,
    }
    return {
        "df": df,
        "name": generator,
        "target": TARGET_COLUMN,
        "features": names,
        "task": "Classification",
        "metadata": metadata,
    }


def generate_regression(generator: str, params: dict) -> dict:
    """Generate a regression dataset and return a shared-dataset spec."""
    n_samples = int(params.get("n_samples", 200))
    random_state = int(params.get("random_state", 42))
    n_features = int(params.get("n_features", 1))
    if n_samples < 3:
        raise ValueError("Number of samples must be at least 3.")
    if n_features < 1:
        raise ValueError("Number of features must be at least 1.")
    names = _feature_names(n_features)

    if generator == "Make Regression":
        n_informative = int(params.get("n_informative", min(n_features, max(1, n_features))))
        noise = float(params.get("noise", 10.0))
        bias = float(params.get("bias", 0.0))
        n_targets = int(params.get("n_targets", 1))
        if n_informative < 1 or n_informative > n_features:
            raise ValueError("Informative features must be between 1 and the total number of features.")
        if noise < 0:
            raise ValueError("Noise must be non-negative.")
        if n_targets < 1:
            raise ValueError("Number of targets must be at least 1.")
        X, y, coef_true = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_targets=n_targets,
            noise=noise,
            bias=bias,
            random_state=random_state,
            coef=True,
        )
        y_arr = np.asarray(y, dtype=float)
        coef_true = np.asarray(coef_true, dtype=float)
        if n_targets == 1:
            y_arr = y_arr.reshape(-1, 1)
            coef = coef_true.reshape(1, -1)
        else:
            coef = coef_true.T.reshape(n_targets, n_features)
        target_names = [TARGET_COLUMN] if n_targets == 1 else [f"target_{i + 1}" for i in range(n_targets)]
        df = pd.DataFrame(X, columns=names)
        for i, tname in enumerate(target_names):
            df[tname] = y_arr[:, i]
        metadata = {
            "kind": "synthetic",
            "task": "Regression",
            "generator": generator,
            "params": {
                "n_samples": int(n_samples), "n_features": int(n_features),
                "n_informative": int(n_informative), "n_targets": int(n_targets),
                "noise": noise, "bias": bias, "random_state": random_state,
            },
            "noise": noise,
            "random_state": random_state,
            "true_coef": [float(v) for v in coef[0]],
            "intercept": bias,
            "all_coefs": [[float(v) for v in row] for row in coef],
            "target_columns": target_names,
            "visual_features": _visual_features(names, params.get("n_vis_features")),
            "feature_names": names,
            "target": target_names[0],
        }
        return {
            "df": df,
            "name": generator,
            "target": target_names[0],
            "features": names,
            "task": "Regression",
            "metadata": metadata,
        }

    if generator == "Custom Linear Regression":
        raw_weights = params.get("weights")
        if isinstance(raw_weights, str):
            try:
                weights = [float(p.strip()) for p in raw_weights.split(",") if p.strip()]
            except ValueError as exc:
                raise ValueError("Feature weights must be comma-separated numbers.") from exc
        elif raw_weights is None:
            weights = [1.0] * n_features
        else:
            weights = [float(v) for v in raw_weights]
        if len(weights) != n_features:
            raise ValueError(f"Provide exactly {n_features} feature weight(s).")
        bias = float(params.get("bias", 0.0))
        noise = float(params.get("noise", 1.0))
        if noise < 0:
            raise ValueError("Noise must be non-negative.")
        rng = np.random.RandomState(random_state)
        X = rng.normal(0.0, 1.0, size=(n_samples, n_features))
        epsilon = rng.normal(0.0, noise, size=n_samples) if noise > 0 else np.zeros(n_samples)
        y = X @ np.asarray(weights) + bias + epsilon
        df = pd.DataFrame(X, columns=names)
        df[TARGET_COLUMN] = y
        metadata = {
            "kind": "synthetic",
            "task": "Regression",
            "generator": generator,
            "params": {
                "n_samples": int(n_samples), "n_features": int(n_features),
                "weights": [float(w) for w in weights], "bias": bias,
                "noise": noise, "random_state": random_state,
            },
            "noise": noise,
            "random_state": random_state,
            "true_coef": [float(w) for w in weights],
            "intercept": bias,
            "target_columns": [TARGET_COLUMN],
            "visual_features": _visual_features(names, params.get("n_vis_features")),
            "feature_names": names,
            "target": TARGET_COLUMN,
        }
        return {
            "df": df,
            "name": "Custom Linear Regression",
            "target": TARGET_COLUMN,
            "features": names,
            "task": "Regression",
            "metadata": metadata,
        }

    raise ValueError(f"Unknown regression generator: {generator}")


def equation_text(metadata: dict) -> str:
    """Human-readable regression equation from generator metadata."""
    coef = metadata.get("true_coef") or []
    features = metadata.get("feature_names") or []
    intercept = float(metadata.get("intercept", 0.0))
    terms = " + ".join(f"{float(c):.3f}·{name}" for c, name in zip(coef, features))
    return f"ŷ = {intercept:.3f}" + (f" + {terms}" if terms else "")


def generate_dataset(task: str, generator: str, params: dict) -> dict:
    if task == "Classification":
        return generate_classification(generator, params)
    if task == "Regression":
        return generate_regression(generator, params)
    raise ValueError(f"Unknown task type: {task}")


# Algorithm-oriented starting points. They only pre-fill real generator
# parameters; users can still change any value or use any other dataset.
PRESETS: dict[str, dict] = {
    "Logistic Regression": {
        "task": "Classification", "generator": "Make Classification",
        "params": {"n_samples": 400, "n_features": 2, "n_informative": 2, "n_redundant": 0,
                   "n_repeated": 0, "n_classes": 2, "n_clusters_per_class": 1, "class_sep": 2.5,
                   "flip_y": 0.01, "random_state": 42, "n_vis_features": 2},
    },
    "K-Nearest Neighbors": {
        "task": "Classification", "generator": "Make Blobs",
        "params": {"n_samples": 400, "n_features": 2, "n_centers": 3, "cluster_std": 0.8,
                   "center_box": 4.0, "random_state": 42, "n_vis_features": 2},
    },
    "Naive Bayes": {
        "task": "Classification", "generator": "Make Classification",
        "params": {"n_samples": 400, "n_features": 4, "n_informative": 3, "n_redundant": 1,
                   "n_repeated": 0, "n_classes": 2, "n_clusters_per_class": 1, "class_sep": 1.5,
                   "flip_y": 0.02, "random_state": 42, "n_vis_features": 2},
    },
    "Support Vector Machine": {
        "task": "Classification", "generator": "Make Moons",
        "params": {"n_samples": 400, "n_features": 2, "noise": 0.18, "random_state": 42,
                   "n_vis_features": 2},
    },
    "Decision Tree": {
        "task": "Classification", "generator": "Make Moons",
        "params": {"n_samples": 400, "n_features": 2, "noise": 0.22, "random_state": 42,
                   "n_vis_features": 2},
    },
    "Random Forest": {
        "task": "Classification", "generator": "Make Classification",
        "params": {"n_samples": 500, "n_features": 8, "n_informative": 5, "n_redundant": 2,
                   "n_repeated": 0, "n_classes": 3, "n_clusters_per_class": 1, "class_sep": 1.2,
                   "flip_y": 0.02, "random_state": 42, "n_vis_features": 2},
    },
    "Extra Trees": {
        "task": "Classification", "generator": "Make Blobs",
        "params": {"n_samples": 400, "n_features": 2, "n_centers": 3, "cluster_std": 1.1,
                   "center_box": 4.0, "random_state": 42, "n_vis_features": 2},
    },
    "XGBoost": {
        "task": "Classification", "generator": "Make Classification",
        "params": {"n_samples": 500, "n_features": 6, "n_informative": 4, "n_redundant": 1,
                   "n_repeated": 0, "n_classes": 2, "n_clusters_per_class": 1, "class_sep": 1.3,
                   "flip_y": 0.02, "random_state": 42, "n_vis_features": 2},
    },
    "Multilayer Perceptron": {
        "task": "Classification", "generator": "Make Circles",
        "params": {"n_samples": 400, "n_features": 2, "noise": 0.12, "factor": 0.45,
                   "random_state": 42, "n_vis_features": 2},
    },
    "Linear Regression": {
        "task": "Regression", "generator": "Custom Linear Regression",
        "params": {"n_samples": 200, "n_features": 3, "weights": [2.0, -1.5, 0.75],
                   "bias": 3.0, "noise": 1.5, "random_state": 42, "n_vis_features": 2},
    },
    "Gradient Descent": {
        "task": "Regression", "generator": "Custom Linear Regression",
        "params": {"n_samples": 150, "n_features": 1, "weights": [2.5],
                   "bias": 1.0, "noise": 2.0, "random_state": 42, "n_vis_features": 1},
    },
}


def store_generated(spec: dict) -> None:
    """Register a generated dataset in the shared dataset manager."""
    add_custom_dataset(
        spec["df"], spec["name"], spec["target"], spec["features"], spec["task"],
        metadata=spec["metadata"],
    )
