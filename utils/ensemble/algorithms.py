"""Registry, learner pools and estimator factories for ensemble learning.

The UI, comparison dashboard and tests all build models through
:func:`build_estimator`, so every page configures the same algorithms in the
same way.  Optional third-party libraries (XGBoost, LightGBM, CatBoost and
imbalanced-learn) are imported lazily; missing packages raise an informative
:class:`MissingDependencyError` or use a clearly-labelled educational fallback
where one is provided.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from utils.models import make_logistic_regression
from utils.ensemble.custom import (
    BalancedRandomForestClassifier as FallbackBalancedRF,
    BlendingEnsemble,
    DeepEnsemble,
    EasyEnsembleClassifier as FallbackEasyEnsemble,
    RUSBoostClassifier as FallbackRUSBoost,
    RotationForest,
    SnapshotEnsemble,
    StackingEnsemble,
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TechniqueSpec:
    key: str
    name: str
    family: str
    tasks: tuple[str, ...] = ("Classification", "Regression")
    optional_dep: str = ""
    summary: str = ""


FAMILY_VOTING = "Voting & Averaging"
FAMILY_BAGGING = "Bagging & Forests"
FAMILY_BOOSTING = "Boosting"
FAMILY_STACKING = "Stacking & Blending"
FAMILY_ADVANCED = "Advanced Ensembles"

_SPECS = [
    TechniqueSpec("hard_voting", "Hard Voting (Majority Vote)", FAMILY_VOTING, ("Classification",),
                  summary="Every base classifier casts one vote; the class with the most votes wins."),
    TechniqueSpec("soft_voting", "Soft Voting", FAMILY_VOTING, ("Classification",),
                  summary="Average the predicted class probabilities and pick the most probable class."),
    TechniqueSpec("weighted_voting", "Weighted Voting", FAMILY_VOTING, ("Classification",),
                  summary="Soft voting where each base classifier's probabilities are multiplied by a weight."),
    TechniqueSpec("max_voting", "Max Voting", FAMILY_VOTING, ("Classification",),
                  summary="Plurality vote: the class selected by the largest number of base models wins."),
    TechniqueSpec("averaging", "Averaging (Voting Regressor)", FAMILY_VOTING, ("Regression",),
                  summary="Average the numeric predictions of several regressors."),
    TechniqueSpec("weighted_averaging", "Weighted Averaging", FAMILY_VOTING, ("Regression",),
                  summary="Weighted mean of base regressor predictions."),
    TechniqueSpec("bagging", "Bagging", FAMILY_BAGGING, ("Classification", "Regression"),
                  summary="Train each base model on a bootstrap sample drawn with replacement."),
    TechniqueSpec("pasting", "Pasting", FAMILY_BAGGING, ("Classification", "Regression"),
                  summary="Train each base model on a random subset drawn without replacement."),
    TechniqueSpec("random_subspaces", "Random Subspaces", FAMILY_BAGGING, ("Classification", "Regression"),
                  summary="Each base model sees all rows but only a random subset of features."),
    TechniqueSpec("random_patches", "Random Patches", FAMILY_BAGGING, ("Classification", "Regression"),
                  summary="Each base model sees a bootstrap sample of rows AND a random subset of features."),
    TechniqueSpec("random_forest", "Random Forest", FAMILY_BAGGING, ("Classification", "Regression"),
                  summary="Bagged decision trees with random feature subsets at every split."),
    TechniqueSpec("extra_trees", "Extra Trees", FAMILY_BAGGING, ("Classification", "Regression"),
                  summary="Trees with random split thresholds, which further decorrelates the ensemble."),
    TechniqueSpec("adaboost", "AdaBoost", FAMILY_BOOSTING, ("Classification", "Regression"),
                  summary="Sequentially add weak learners, up-weighting rows the current ensemble gets wrong."),
    TechniqueSpec("gradient_boosting", "Gradient Boosting", FAMILY_BOOSTING, ("Classification", "Regression"),
                  summary="Fit each new tree to the negative gradient (pseudo-residuals) of the loss."),
    TechniqueSpec("stochastic_gradient_boosting", "Stochastic Gradient Boosting", FAMILY_BOOSTING,
                  ("Classification", "Regression"),
                  summary="Gradient boosting where each tree is fitted on a random row subsample."),
    TechniqueSpec("hist_gradient_boosting", "Histogram-Based Gradient Boosting", FAMILY_BOOSTING,
                  ("Classification", "Regression"),
                  summary="Binned-feature gradient boosting with leaf-wise growth and built-in early stopping."),
    TechniqueSpec("xgboost", "XGBoost", FAMILY_BOOSTING, ("Classification", "Regression"),
                  optional_dep="xgboost", summary="Regularised second-order gradient boosting."),
    TechniqueSpec("lightgbm", "LightGBM", FAMILY_BOOSTING, ("Classification", "Regression"),
                  optional_dep="lightgbm", summary="Leaf-wise histogram gradient boosting (Microsoft)."),
    TechniqueSpec("catboost", "CatBoost", FAMILY_BOOSTING, ("Classification", "Regression"),
                  optional_dep="catboost", summary="Ordered/oblivious-tree gradient boosting (Yandex)."),
    TechniqueSpec("stacking", "Stacking", FAMILY_STACKING, ("Classification", "Regression"),
                  summary="Train a meta-model on out-of-fold predictions of several base models."),
    TechniqueSpec("multi_level_stacking", "Multi-level Stacking", FAMILY_STACKING,
                  ("Classification", "Regression"),
                  summary="Stack stacked models: each level consumes the previous level's out-of-fold predictions."),
    TechniqueSpec("super_learner", "Super Learner", FAMILY_STACKING, ("Classification", "Regression"),
                  summary="Cross-validated stacking with a full base library and a meta-learner."),
    TechniqueSpec("blending", "Blending", FAMILY_STACKING, ("Classification", "Regression"),
                  summary="Train base models on one part of the training data and a meta-model on a holdout part."),
    TechniqueSpec("rf_feature_subsampling", "Random Forest with Feature Subsampling", FAMILY_ADVANCED,
                  ("Classification", "Regression"),
                  summary="Focus on the random-feature mechanism inside a random forest."),
    TechniqueSpec("rotation_forest", "Rotation Forest", FAMILY_ADVANCED, ("Classification", "Regression"),
                  summary="Rotate random feature subsets with PCA, then train base models on the rotated space."),
    TechniqueSpec("balanced_random_forest", "Balanced Random Forest", FAMILY_ADVANCED, ("Classification",),
                  summary="Random forest with class-balanced bootstrap samples for imbalanced data."),
    TechniqueSpec("easy_ensemble", "EasyEnsemble", FAMILY_ADVANCED, ("Classification",),
                  summary="An ensemble of AdaBoost models, each trained on a class-balanced subset."),
    TechniqueSpec("rusboost", "RUSBoost", FAMILY_ADVANCED, ("Classification",),
                  summary="Boosting with random undersampling of the majority class at every round."),
    TechniqueSpec("snapshot_ensemble", "Snapshot Ensemble", FAMILY_ADVANCED, ("Classification", "Regression"),
                  summary="Save one neural network snapshot at the end of each cosine learning-rate cycle."),
    TechniqueSpec("deep_ensemble", "Deep Ensemble", FAMILY_ADVANCED, ("Classification", "Regression"),
                  summary="Average independently initialised neural networks trained on bootstrap samples."),
]

TECHNIQUES: dict[str, TechniqueSpec] = {s.key: s for s in _SPECS}


def get_spec(key: str) -> TechniqueSpec:
    if key not in TECHNIQUES:
        raise KeyError(f"Unknown ensemble technique: {key}")
    return TECHNIQUES[key]


def techniques_for_family(family: str, task: Optional[str] = None) -> list[TechniqueSpec]:
    return [
        s for s in _SPECS
        if s.family == family and (task is None or task in s.tasks)
    ]


def techniques_for_task(task: Optional[str] = None) -> list[TechniqueSpec]:
    return [s for s in _SPECS if task is None or task in s.tasks]


# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------

INSTALL_HINTS = {
    "xgboost": "pip install xgboost",
    "lightgbm": "pip install lightgbm",
    "catboost": "pip install catboost",
    "imblearn": "pip install imbalanced-learn",
}


class MissingDependencyError(ImportError):
    """Raised when a requested optional ensemble library is not installed."""

    def __init__(self, library: str, install: Optional[str] = None, original: Optional[BaseException] = None):
        self.library = library
        self.install = install or INSTALL_HINTS.get(library, f"pip install {library}")
        msg = (
            f"The optional library '{library}' is required for this technique but is not installed "
            f"(or failed to import). Install it with: {self.install}"
        )
        if original is not None:
            msg += f" Original error: {original}"
        super().__init__(msg)


def _module_version(module_name: str) -> Optional[str]:
    try:
        if importlib.util.find_spec(module_name) is None:
            return None
        mod = importlib.import_module(module_name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def optional_dependency_status() -> dict[str, Optional[str]]:
    """Return ``{library: version}`` (``None`` when unavailable)."""
    return {name: _module_version(name) for name in ("xgboost", "lightgbm", "catboost", "imblearn")}


def implementation_note(estimator) -> str:
    note = getattr(estimator, "_ensemble_impl_note", None)
    if note:
        return str(note)
    name = type(estimator).__name__
    module = type(estimator).__module__
    if module.startswith("sklearn"):
        return f"scikit-learn {name}"
    if module.startswith("xgboost"):
        return f"xgboost {name}"
    if module.startswith("lightgbm"):
        return f"lightgbm {name}"
    if module.startswith("catboost"):
        return f"catboost {name}"
    if module.startswith("imblearn"):
        return f"imbalanced-learn {name}"
    return name


# ---------------------------------------------------------------------------
# Reusable learner pools (base models for voting, stacking, blending, bagging)
# ---------------------------------------------------------------------------

_CLS_BASE_FACTORIES = {
    "Logistic Regression": lambda rs: make_logistic_regression(random_state=rs),
    "K-Nearest Neighbors": lambda rs: KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": lambda rs: DecisionTreeClassifier(max_depth=4, random_state=rs),
    "Random Forest": lambda rs: RandomForestClassifier(
        n_estimators=30, max_depth=6, random_state=rs, n_jobs=1),
    "Extra Trees": lambda rs: ExtraTreesClassifier(
        n_estimators=30, max_depth=6, random_state=rs, n_jobs=1),
    "Gaussian Naive Bayes": lambda rs: GaussianNB(),
    "Gradient Boosting": lambda rs: GradientBoostingClassifier(
        n_estimators=30, max_depth=2, learning_rate=0.1, random_state=rs),
}
_REG_BASE_FACTORIES = {
    "Ridge Regression": lambda rs: Ridge(alpha=1.0),
    "Linear Regression": lambda rs: LinearRegression(),
    "K-Nearest Neighbors": lambda rs: KNeighborsRegressor(n_neighbors=5),
    "Decision Tree": lambda rs: DecisionTreeRegressor(max_depth=4, random_state=rs),
    "Random Forest": lambda rs: RandomForestRegressor(
        n_estimators=30, max_depth=6, random_state=rs, n_jobs=1),
    "Extra Trees": lambda rs: ExtraTreesRegressor(
        n_estimators=30, max_depth=6, random_state=rs, n_jobs=1),
    "Gradient Boosting": lambda rs: GradientBoostingRegressor(
        n_estimators=30, max_depth=2, learning_rate=0.1, random_state=rs),
}
_META_CLS_FACTORIES = {
    "Logistic Regression": lambda rs: make_logistic_regression(random_state=rs),
    "Random Forest": lambda rs: RandomForestClassifier(n_estimators=40, max_depth=3, random_state=rs, n_jobs=1),
    "Gradient Boosting": lambda rs: GradientBoostingClassifier(n_estimators=40, max_depth=2, random_state=rs),
    "K-Nearest Neighbors": lambda rs: KNeighborsClassifier(n_neighbors=5),
}
_META_REG_FACTORIES = {
    "Ridge Regression": lambda rs: Ridge(alpha=1.0),
    "Random Forest": lambda rs: RandomForestRegressor(n_estimators=40, max_depth=3, random_state=rs, n_jobs=1),
    "Gradient Boosting": lambda rs: GradientBoostingRegressor(n_estimators=40, max_depth=2, random_state=rs),
    "Linear Regression": lambda rs: LinearRegression(),
}


def base_learner_names(task: str) -> list[str]:
    return list(_CLS_BASE_FACTORIES if task == "Classification" else _REG_BASE_FACTORIES)


def meta_learner_names(task: str) -> list[str]:
    return list(_META_CLS_FACTORIES if task == "Classification" else _META_REG_FACTORIES)


def make_base_learner(name: str, task: str, random_state: int = 42):
    pool = _CLS_BASE_FACTORIES if task == "Classification" else _REG_BASE_FACTORIES
    if name not in pool:
        raise ValueError(f"Unknown base learner '{name}' for {task}.")
    return pool[name](int(random_state))


def make_meta_learner(name: str, task: str, random_state: int = 42):
    pool = _META_CLS_FACTORIES if task == "Classification" else _META_REG_FACTORIES
    if name not in pool:
        raise ValueError(f"Unknown meta learner '{name}' for {task}.")
    return pool[name](int(random_state))


def _bagging_base(name: str, task: str, max_depth, random_state: int):
    rs = int(random_state)
    if name == "Decision Tree":
        if task == "Classification":
            return DecisionTreeClassifier(max_depth=max_depth, random_state=rs)
        return DecisionTreeRegressor(max_depth=max_depth, random_state=rs)
    if name == "Logistic Regression":
        if task != "Classification":
            raise ValueError("Logistic Regression is only a classification base learner.")
        return make_logistic_regression(random_state=rs)
    if name == "Ridge Regression":
        if task != "Regression":
            raise ValueError("Ridge Regression is only a regression base learner.")
        return Ridge(alpha=1.0)
    if name == "K-Nearest Neighbors":
        return (KNeighborsClassifier(n_neighbors=5) if task == "Classification"
                else KNeighborsRegressor(n_neighbors=5))
    if name == "Gaussian Naive Bayes":
        if task != "Classification":
            raise ValueError("Gaussian Naive Bayes is only a classification base learner.")
        return GaussianNB()
    raise ValueError(f"Unknown bagging base learner '{name}' for {task}.")


def bagging_base_learner_names(task: str) -> list[str]:
    if task == "Classification":
        return ["Decision Tree", "Logistic Regression", "K-Nearest Neighbors", "Gaussian Naive Bayes"]
    return ["Decision Tree", "Ridge Regression", "K-Nearest Neighbors"]


def rotation_base_learner_names(task: str) -> list[str]:
    if task == "Classification":
        return ["Decision Tree", "Logistic Regression", "Gaussian Naive Bayes"]
    return ["Decision Tree", "Ridge Regression", "K-Nearest Neighbors"]


# ---------------------------------------------------------------------------
# Default parameters
# ---------------------------------------------------------------------------

def _defaults_for(key: str, task: str, rs: int = 42) -> dict:
    cls = task == "Classification"
    bases = ["Logistic Regression", "Decision Tree", "K-Nearest Neighbors"] if cls else [
        "Ridge Regression", "Decision Tree", "K-Nearest Neighbors"]
    meta = "Logistic Regression" if cls else "Ridge Regression"
    common_voting = {"base_learners": bases, "weights": [1.0, 1.0, 1.0], "random_state": rs}
    if key in {"hard_voting", "soft_voting", "max_voting", "weighted_voting"}:
        return dict(common_voting)
    if key in {"averaging", "weighted_averaging"}:
        return dict(common_voting)
    if key in {"bagging", "pasting", "random_subspaces", "random_patches"}:
        return {
            "base_learner": "Decision Tree",
            "n_estimators": 25, "max_samples": 0.8 if key in {"pasting", "random_patches"} else 1.0,
            "max_features": 0.5 if key in {"random_subspaces", "random_patches"} else 1.0,
            "max_depth": None,
            "bootstrap": key in {"bagging", "random_patches"},
            "oob": key in {"bagging", "random_patches"},
            "random_state": rs,
        }
    if key in {"random_forest", "extra_trees"}:
        return {
            "n_estimators": 120,
            "criterion": "gini" if cls else "squared_error",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt" if cls else 1.0,
            "bootstrap": key == "random_forest",
            "oob": key == "random_forest",
            "max_samples": 1.0,
            "random_state": rs,
        }
    if key == "rf_feature_subsampling":
        return {
            "n_estimators": 120,
            "criterion": "gini" if cls else "squared_error",
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": 0.5,
            "bootstrap": True,
            "oob": True,
            "max_samples": 1.0,
            "random_state": rs,
        }
    if key == "adaboost":
        return {
            "n_estimators": 80, "learning_rate": 1.0, "base_depth": 1,
            "loss": "linear", "random_state": rs,
        }
    if key in {"gradient_boosting", "stochastic_gradient_boosting"}:
        return {
            "n_estimators": 150, "learning_rate": 0.1, "max_depth": 3, "min_samples_leaf": 1,
            "subsample": 0.7 if key == "stochastic_gradient_boosting" else 1.0,
            "loss": "log_loss" if cls else "squared_error",
            "early_stopping": False, "patience": 10, "random_state": rs,
        }
    if key == "hist_gradient_boosting":
        return {
            "max_iter": 150, "learning_rate": 0.1, "max_leaf_nodes": 31, "max_depth": None,
            "min_samples_leaf": 20, "l2_regularization": 0.0,
            "loss": "log_loss" if cls else "squared_error",
            "early_stopping": False, "patience": 10, "random_state": rs,
        }
    if key == "xgboost":
        return {
            "n_estimators": 150, "learning_rate": 0.1, "max_depth": 4, "subsample": 1.0,
            "colsample_bytree": 1.0, "min_child_weight": 1.0, "gamma": 0.0,
            "reg_alpha": 0.0, "reg_lambda": 1.0, "random_state": rs,
        }
    if key == "lightgbm":
        return {
            "n_estimators": 150, "learning_rate": 0.1, "num_leaves": 31, "max_depth": None,
            "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.0,
            "min_child_samples": 20, "random_state": rs,
        }
    if key == "catboost":
        return {
            "n_estimators": 150, "learning_rate": 0.1, "depth": 6, "l2_leaf_reg": 3.0,
            "random_strength": 1.0, "random_state": rs,
        }
    if key == "stacking":
        return {"base_learners": bases, "meta_learner": meta, "cv": 5, "passthrough": False,
                "random_state": rs}
    if key == "multi_level_stacking":
        level2 = ["Logistic Regression", "Decision Tree"] if cls else ["Ridge Regression", "Decision Tree"]
        return {"base_learners": bases, "level2_learners": level2, "meta_learner": meta, "cv": 5,
                "passthrough": False, "random_state": rs}
    if key == "super_learner":
        library = ["Logistic Regression", "Decision Tree", "K-Nearest Neighbors", "Random Forest"] if cls else [
            "Ridge Regression", "Decision Tree", "K-Nearest Neighbors", "Random Forest"]
        return {"base_learners": library, "meta_learner": meta, "cv": 5, "passthrough": False,
                "random_state": rs}
    if key == "blending":
        return {"base_learners": bases, "meta_learner": meta, "holdout_size": 0.25,
                "passthrough": False, "random_state": rs}
    if key == "rotation_forest":
        return {"base_learner": "Decision Tree", "n_estimators": 20, "n_feature_subsets": 3,
                "bootstrap_sample_size": 0.75, "max_depth": None, "random_state": rs}
    if key == "balanced_random_forest":
        return {"n_estimators": 80, "max_depth": None, "max_features": "sqrt",
                "min_samples_leaf": 1, "random_state": rs}
    if key == "easy_ensemble":
        return {"n_estimators": 10, "adaboost_estimators": 50, "base_depth": 1, "random_state": rs}
    if key == "rusboost":
        return {"n_estimators": 50, "learning_rate": 1.0, "base_depth": 2, "random_state": rs}
    if key == "snapshot_ensemble":
        return {"hidden_layer_sizes": (32, 16), "n_cycles": 4, "epochs_per_cycle": 10,
                "eta_max": 0.05, "eta_min": 0.001, "alpha": 1e-4, "batch_size": 32,
                "random_state": rs}
    if key == "deep_ensemble":
        return {"hidden_layer_sizes": (32, 16), "n_members": 5, "epochs": 120, "alpha": 1e-4,
                "learning_rate": 0.001, "batch_size": 32, "bootstrap": True, "random_state": rs}
    raise KeyError(f"Unknown ensemble technique: {key}")


def default_params(key: str, task: str) -> dict:
    spec = get_spec(key)
    if task not in spec.tasks:
        raise ValueError(f"{spec.name} does not support {task}.")
    return _defaults_for(key, task)


# ---------------------------------------------------------------------------
# Helpers for estimator construction
# ---------------------------------------------------------------------------

def _p(params: dict, key: str, default=None):
    return params.get(key, default)


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _clean_weights(weights, n: int, required: bool = False) -> Optional[list[float]]:
    if weights is None:
        if required:
            raise ValueError("Weights are required for weighted voting/averaging.")
        return None
    weights = [float(w) for w in list(weights)]
    if required and len(weights) != n:
        raise ValueError(f"Expected {n} weights (one per base learner), got {len(weights)}.")
    if len(weights) != n:
        raise ValueError(f"Number of weights ({len(weights)}) must equal number of base learners ({n}).")
    if any(not np.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Weights must be finite and non-negative.")
    if sum(weights) <= 0:
        raise ValueError("At least one weight must be positive.")
    return weights


def _base_pairs(names, task: str, rs: int, min_count: int = 2) -> list[tuple[str, Any]]:
    names = _as_list(names)
    if len(names) < min_count:
        raise ValueError(f"Select at least {min_count} base learners.")
    if len(set(names)) != len(names):
        raise ValueError("Base learners must be unique.")
    return [(str(name), make_base_learner(str(name), task, rs)) for name in names]


def _max_features_value(value):
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"none", "all", ""}:
            return None
        if v in {"sqrt", "log2"}:
            return v
        try:
            return float(v)
        except ValueError:
            return value
    return value


def _none_if_zero(value):
    if value is None:
        return None
    try:
        iv = int(value)
    except Exception:
        return value
    return None if iv <= 0 else iv


def _hidden_tuple(value) -> tuple:
    if isinstance(value, str):
        value = value.strip().strip("()")
        parts = [p.strip() for p in value.split(",") if p.strip()]
        return tuple(int(p) for p in parts) if parts else (32, 16)
    if isinstance(value, (int, np.integer)):
        return (int(value),)
    return tuple(int(v) for v in value)


# ---------------------------------------------------------------------------
# Main factory
# ---------------------------------------------------------------------------

def build_estimator(key: str, task: str, params: Optional[dict] = None, random_state: Optional[int] = None):
    """Build an unfitted estimator for ``key`` on ``task``.

    Raises
    ------
    MissingDependencyError
        If the technique needs a third-party library that is not installed.
    ValueError
        For invalid configurations (too few base learners, bad weights, ...).
    """
    spec = get_spec(key)
    if task not in spec.tasks:
        raise ValueError(f"{spec.name} is not available for {task}. Supported: {', '.join(spec.tasks)}.")
    params = dict(params or {})
    if random_state is None:
        random_state = int(params.get("random_state", 42))
    else:
        random_state = int(random_state)
    rs = random_state
    cls = task == "Classification"

    # ---- Voting / averaging ----
    if key in {"hard_voting", "soft_voting", "max_voting", "weighted_voting"}:
        if not cls:
            raise ValueError("Voting classifiers require a classification task.")
        pairs = _base_pairs(_p(params, "base_learners"), task, rs)
        if key in {"weighted_voting"}:
            weights = _clean_weights(_p(params, "weights"), len(pairs), required=True)
            voting = "soft"
        elif key == "soft_voting":
            weights = _clean_weights(_p(params, "weights"), len(pairs)) if _p(params, "weights") is not None else None
            voting = "soft"
        else:
            weights = None
            voting = "hard"
        return VotingClassifier(estimators=pairs, voting=voting, weights=weights, n_jobs=1)

    if key in {"averaging", "weighted_averaging"}:
        if cls:
            raise ValueError("Averaging regressors require a regression task.")
        pairs = _base_pairs(_p(params, "base_learners"), task, rs)
        weights = (_clean_weights(_p(params, "weights"), len(pairs), required=(key == "weighted_averaging"))
                   if key == "weighted_averaging" or _p(params, "weights") is not None else None)
        return VotingRegressor(estimators=pairs, weights=weights, n_jobs=1)

    # ---- Bagging family ----
    if key in {"bagging", "pasting", "random_subspaces", "random_patches"}:
        base_name = str(_p(params, "base_learner", "Decision Tree"))
        base = _bagging_base(base_name, task, _none_if_zero(_p(params, "max_depth")), rs)
        n_estimators = int(_p(params, "n_estimators", 25))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        if key == "pasting":
            bootstrap, bootstrap_features, max_samples = False, False, float(_p(params, "max_samples", 0.8))
        elif key == "random_subspaces":
            bootstrap, bootstrap_features, max_samples = False, True, 1.0
        elif key == "random_patches":
            bootstrap, bootstrap_features, max_samples = True, True, float(_p(params, "max_samples", 0.8))
        else:
            bootstrap = bool(_p(params, "bootstrap", True))
            bootstrap_features = False
            max_samples = float(_p(params, "max_samples", 1.0))
        max_features = _max_features_value(_p(params, "max_features", 1.0))
        if not (0 < max_samples <= 1.0):
            raise ValueError("max_samples must be in (0, 1].")
        if isinstance(max_features, (int, float)) and not (0 < float(max_features) <= 1.0):
            raise ValueError("max_features must be in (0, 1] when given as a fraction.")
        oob = bool(_p(params, "oob", False)) and bootstrap
        kwargs = dict(
            estimator=base, n_estimators=n_estimators, max_samples=max_samples,
            max_features=max_features, bootstrap=bootstrap, bootstrap_features=bootstrap_features,
            oob_score=oob, random_state=rs, n_jobs=1,
        )
        return (BaggingClassifier(**kwargs) if cls else BaggingRegressor(**kwargs))

    if key in {"random_forest", "extra_trees", "rf_feature_subsampling"}:
        n_estimators = int(_p(params, "n_estimators", 120))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        max_depth = _none_if_zero(_p(params, "max_depth"))
        max_features = _max_features_value(_p(params, "max_features", 0.5 if key == "rf_feature_subsampling" else "sqrt"))
        if isinstance(max_features, (int, float)) and not (0 < float(max_features) <= 1.0):
            raise ValueError("max_features must be in (0, 1] when given as a fraction.")
        criterion = _p(params, "criterion", "gini" if cls else "squared_error")
        bootstrap = bool(_p(params, "bootstrap", key != "extra_trees"))
        oob = bool(_p(params, "oob", False)) and bootstrap
        kwargs = dict(
            n_estimators=n_estimators, criterion=criterion, max_depth=max_depth,
            min_samples_split=int(_p(params, "min_samples_split", 2)),
            min_samples_leaf=int(_p(params, "min_samples_leaf", 1)),
            max_features=max_features, bootstrap=bootstrap, oob_score=oob,
            random_state=rs, n_jobs=1,
        )
        if key != "extra_trees" and bootstrap:
            kwargs["max_samples"] = float(_p(params, "max_samples", 1.0))
        if key == "extra_trees":
            return ExtraTreesClassifier(**kwargs) if cls else ExtraTreesRegressor(**kwargs)
        return RandomForestClassifier(**kwargs) if cls else RandomForestRegressor(**kwargs)

    # ---- Boosting ----
    if key == "adaboost":
        n_estimators = int(_p(params, "n_estimators", 80))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        depth = int(_p(params, "base_depth", 1))
        if depth < 1:
            raise ValueError("base_depth must be at least 1.")
        lr = float(_p(params, "learning_rate", 1.0))
        if not (0 < lr <= 5.0):
            raise ValueError("learning_rate must be in (0, 5].")
        if cls:
            return AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=depth, random_state=rs),
                n_estimators=n_estimators, learning_rate=lr, random_state=rs,
            )
        return AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=depth, random_state=rs),
            n_estimators=n_estimators, learning_rate=lr,
            loss=str(_p(params, "loss", "linear")), random_state=rs,
        )

    if key in {"gradient_boosting", "stochastic_gradient_boosting"}:
        n_estimators = int(_p(params, "n_estimators", 150))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        subsample = float(_p(params, "subsample", 0.7 if key == "stochastic_gradient_boosting" else 1.0))
        if key == "stochastic_gradient_boosting" and subsample >= 1.0:
            # Keep the stochastic variant genuinely stochastic.
            subsample = min(subsample, 0.95)
        if not (0 < subsample <= 1.0):
            raise ValueError("subsample must be in (0, 1].")
        early = bool(_p(params, "early_stopping", False))
        kwargs = dict(
            n_estimators=n_estimators, learning_rate=float(_p(params, "learning_rate", 0.1)),
            max_depth=int(_p(params, "max_depth", 3)),
            min_samples_leaf=int(_p(params, "min_samples_leaf", 1)),
            subsample=subsample, random_state=rs,
        )
        if early:
            kwargs["n_iter_no_change"] = int(max(1, min(int(_p(params, "patience", 10)), n_estimators)))
            kwargs["validation_fraction"] = 0.1
            kwargs["tol"] = 1e-4
        if cls:
            loss = str(_p(params, "loss", "log_loss"))
            if loss not in {"log_loss", "exponential"}:
                loss = "log_loss"
            return GradientBoostingClassifier(loss=loss, **kwargs)
        loss = str(_p(params, "loss", "squared_error"))
        if loss not in {"squared_error", "absolute_error", "huber", "quantile"}:
            loss = "squared_error"
        return GradientBoostingRegressor(loss=loss, **kwargs)

    if key == "hist_gradient_boosting":
        max_iter = int(_p(params, "max_iter", 150))
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1.")
        early = bool(_p(params, "early_stopping", False))
        patience = int(max(1, min(int(_p(params, "patience", 10)), max_iter)))
        max_depth = _none_if_zero(_p(params, "max_depth"))
        kwargs = dict(
            max_iter=max_iter, learning_rate=float(_p(params, "learning_rate", 0.1)),
            max_leaf_nodes=int(_p(params, "max_leaf_nodes", 31)), max_depth=max_depth,
            min_samples_leaf=int(_p(params, "min_samples_leaf", 20)),
            l2_regularization=float(_p(params, "l2_regularization", 0.0)),
            early_stopping=early, n_iter_no_change=patience,
            validation_fraction=0.1 if early else None, random_state=rs,
        )
        if cls:
            loss = str(_p(params, "loss", "log_loss"))
            if loss != "log_loss":
                loss = "log_loss"
            return HistGradientBoostingClassifier(loss=loss, **kwargs)
        loss = str(_p(params, "loss", "squared_error"))
        if loss not in {"squared_error", "absolute_error"}:
            loss = "squared_error"
        return HistGradientBoostingRegressor(loss=loss, **kwargs)

    if key == "xgboost":
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except Exception as exc:  # pragma: no cover - depends on environment
            raise MissingDependencyError("xgboost", original=exc) from exc
        n_estimators = int(_p(params, "n_estimators", 150))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        common = dict(
            n_estimators=n_estimators, learning_rate=float(_p(params, "learning_rate", 0.1)),
            max_depth=int(_p(params, "max_depth", 4)), subsample=float(_p(params, "subsample", 1.0)),
            colsample_bytree=float(_p(params, "colsample_bytree", 1.0)),
            min_child_weight=float(_p(params, "min_child_weight", 1.0)),
            gamma=float(_p(params, "gamma", 0.0)), reg_alpha=float(_p(params, "reg_alpha", 0.0)),
            reg_lambda=float(_p(params, "reg_lambda", 1.0)),
            random_state=rs, n_jobs=1, verbosity=0, tree_method="hist",
        )
        if cls:
            n_classes = int(_p(params, "n_classes", 2))
            return XGBClassifier(
                objective="binary:logistic" if n_classes <= 2 else "multi:softprob",
                eval_metric="logloss" if n_classes <= 2 else "mlogloss", **common,
            )
        return XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **common)

    if key == "lightgbm":
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
        except Exception as exc:  # pragma: no cover - depends on environment
            raise MissingDependencyError("lightgbm", original=exc) from exc
        n_estimators = int(_p(params, "n_estimators", 150))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        subsample = float(_p(params, "subsample", 1.0))
        if not (0 < subsample <= 1.0):
            raise ValueError("subsample must be in (0, 1].")
        common = dict(
            n_estimators=n_estimators, learning_rate=float(_p(params, "learning_rate", 0.1)),
            num_leaves=int(_p(params, "num_leaves", 31)),
            max_depth=int(_p(params, "max_depth") if _p(params, "max_depth") else -1),
            subsample=subsample, subsample_freq=1 if subsample < 1.0 else 0,
            colsample_bytree=float(_p(params, "colsample_bytree", 1.0)),
            reg_lambda=float(_p(params, "reg_lambda", 0.0)),
            min_child_samples=int(_p(params, "min_child_samples", 20)),
            random_state=rs, n_jobs=1, verbosity=-1, deterministic=True,
        )
        return LGBMClassifier(**common) if cls else LGBMRegressor(**common)

    if key == "catboost":
        try:
            from catboost import CatBoostClassifier, CatBoostRegressor
        except Exception as exc:  # pragma: no cover - depends on environment
            raise MissingDependencyError("catboost", original=exc) from exc
        n_estimators = int(_p(params, "n_estimators", 150))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        common = dict(
            iterations=n_estimators, learning_rate=float(_p(params, "learning_rate", 0.1)),
            depth=int(_p(params, "depth", 6)), l2_leaf_reg=float(_p(params, "l2_leaf_reg", 3.0)),
            random_strength=float(_p(params, "random_strength", 1.0)),
            random_seed=rs, verbose=False, allow_writing_files=False, thread_count=1,
        )
        if cls:
            n_classes = int(_p(params, "n_classes", 2))
            return CatBoostClassifier(
                loss_function="Logloss" if n_classes <= 2 else "MultiClass", **common,
            )
        return CatBoostRegressor(loss_function="RMSE", **common)

    # ---- Stacking family ----
    if key in {"stacking", "super_learner", "multi_level_stacking"}:
        names = _p(params, "base_learners")
        level1 = _base_pairs(names, task, rs)
        meta_name = str(_p(params, "meta_learner", "Logistic Regression" if cls else "Ridge Regression"))
        meta = make_meta_learner(meta_name, task, rs)
        levels = [level1]
        if key == "multi_level_stacking":
            l2_names = _p(params, "level2_learners")
            levels.append(_base_pairs(l2_names, task, rs))
        cv = int(_p(params, "cv", 5))
        if cv < 2:
            raise ValueError("cv must be at least 2.")
        return StackingEnsemble(
            levels=levels, meta_estimator=meta, task=task, cv=cv,
            passthrough=bool(_p(params, "passthrough", False)), random_state=rs,
        )

    if key == "blending":
        pairs = _base_pairs(_p(params, "base_learners"), task, rs)
        meta_name = str(_p(params, "meta_learner", "Logistic Regression" if cls else "Ridge Regression"))
        meta = make_meta_learner(meta_name, task, rs)
        holdout = float(_p(params, "holdout_size", 0.25))
        if not (0.05 <= holdout <= 0.5):
            raise ValueError("holdout_size should be between 0.05 and 0.5.")
        return BlendingEnsemble(
            estimators=pairs, meta_estimator=meta, task=task, holdout_size=holdout,
            passthrough=bool(_p(params, "passthrough", False)), random_state=rs,
        )

    # ---- Advanced ensembles ----
    if key == "rotation_forest":
        base_name = str(_p(params, "base_learner", "Decision Tree"))
        base = _bagging_base(base_name, task, _none_if_zero(_p(params, "max_depth")), rs)
        n_estimators = int(_p(params, "n_estimators", 20))
        n_subsets = int(_p(params, "n_feature_subsets", 3))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        if n_subsets < 2:
            raise ValueError("n_feature_subsets must be at least 2.")
        boot = float(_p(params, "bootstrap_sample_size", 0.75))
        if not (0.1 <= boot <= 1.0):
            raise ValueError("bootstrap_sample_size must be in [0.1, 1.0].")
        return RotationForest(
            base_estimator=base, n_estimators=n_estimators, n_feature_subsets=n_subsets,
            bootstrap_sample_size=boot, task=task, random_state=rs,
        )

    if key == "balanced_random_forest":
        if not cls:
            raise ValueError("Balanced Random Forest is only available for classification.")
        n_estimators = int(_p(params, "n_estimators", 80))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        max_depth = _none_if_zero(_p(params, "max_depth"))
        max_features = _max_features_value(_p(params, "max_features", "sqrt"))
        kwargs = dict(n_estimators=n_estimators, max_depth=max_depth, max_features=max_features,
                      min_samples_leaf=int(_p(params, "min_samples_leaf", 1)), random_state=rs)
        try:
            import imblearn
            from imblearn.ensemble import BalancedRandomForestClassifier as ImbBRF
            est = ImbBRF(n_jobs=1, **kwargs)
            est._ensemble_impl_note = (
                f"imbalanced-learn {getattr(imblearn, '__version__', '')} BalancedRandomForestClassifier "
                "(balanced bootstrap per tree)."
            )
            return est
        except Exception:
            return FallbackBalancedRF(**kwargs)

    if key == "easy_ensemble":
        if not cls:
            raise ValueError("EasyEnsemble is only available for classification.")
        n_estimators = int(_p(params, "n_estimators", 10))
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        adaboost_n = int(_p(params, "adaboost_estimators", 50))
        depth = int(_p(params, "base_depth", 1))
        if adaboost_n < 1 or depth < 1:
            raise ValueError("adaboost_estimators and base_depth must be at least 1.")
        base = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=depth, random_state=rs),
            n_estimators=adaboost_n, random_state=rs,
        )
        try:
            import imblearn
            from imblearn.ensemble import EasyEnsembleClassifier as ImbEasy
            est = ImbEasy(estimator=base, n_estimators=n_estimators, random_state=rs, n_jobs=1)
            est._ensemble_impl_note = (
                f"imbalanced-learn {getattr(imblearn, '__version__', '')} EasyEnsembleClassifier "
                "(AdaBoost on class-balanced bootstrap bags)."
            )
            return est
        except Exception:
            return FallbackEasyEnsemble(base_estimator=base, n_estimators=n_estimators, random_state=rs)

    if key == "rusboost":
        if not cls:
            raise ValueError("RUSBoost is only available for classification.")
        n_estimators = int(_p(params, "n_estimators", 50))
        depth = int(_p(params, "base_depth", 2))
        lr = float(_p(params, "learning_rate", 1.0))
        if n_estimators < 1 or depth < 1:
            raise ValueError("n_estimators and base_depth must be at least 1.")
        if not (0 < lr <= 5.0):
            raise ValueError("learning_rate must be in (0, 5].")
        base = DecisionTreeClassifier(max_depth=depth, random_state=rs)
        try:
            import imblearn
            from imblearn.ensemble import RUSBoostClassifier as ImbRUS
            est = ImbRUS(estimator=base, n_estimators=n_estimators, learning_rate=lr, random_state=rs)
            est._ensemble_impl_note = (
                f"imbalanced-learn {getattr(imblearn, '__version__', '')} RUSBoostClassifier "
                "(random undersampling inside SAMME boosting)."
            )
            return est
        except Exception:
            return FallbackRUSBoost(estimator=base, n_estimators=n_estimators, learning_rate=lr,
                                    random_state=rs)

    if key == "snapshot_ensemble":
        n_cycles = int(_p(params, "n_cycles", 4))
        epochs = int(_p(params, "epochs_per_cycle", 10))
        if n_cycles < 2:
            raise ValueError("Use at least 2 cosine cycles for a snapshot ensemble.")
        if epochs < 2:
            raise ValueError("epochs_per_cycle must be at least 2.")
        eta_max = float(_p(params, "eta_max", 0.05))
        eta_min = float(_p(params, "eta_min", 0.001))
        if eta_min <= 0 or eta_max <= eta_min:
            raise ValueError("Require 0 < eta_min < eta_max.")
        return SnapshotEnsemble(
            hidden_layer_sizes=_hidden_tuple(_p(params, "hidden_layer_sizes", (32, 16))),
            n_cycles=n_cycles, epochs_per_cycle=epochs, eta_max=eta_max, eta_min=eta_min,
            alpha=float(_p(params, "alpha", 1e-4)), batch_size=int(_p(params, "batch_size", 32)),
            task=task, random_state=rs,
        )

    if key == "deep_ensemble":
        n_members = int(_p(params, "n_members", 5))
        epochs = int(_p(params, "epochs", 120))
        if n_members < 2:
            raise ValueError("A deep ensemble needs at least 2 members.")
        if epochs < 1:
            raise ValueError("epochs must be at least 1.")
        return DeepEnsemble(
            hidden_layer_sizes=_hidden_tuple(_p(params, "hidden_layer_sizes", (32, 16))),
            n_members=n_members, epochs=epochs, alpha=float(_p(params, "alpha", 1e-4)),
            learning_rate=float(_p(params, "learning_rate", 0.001)),
            batch_size=int(_p(params, "batch_size", 32)), bootstrap=bool(_p(params, "bootstrap", True)),
            task=task, random_state=rs,
        )

    raise KeyError(f"Unknown ensemble technique: {key}")
