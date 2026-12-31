"""Leakage-safe custom ensemble estimators used by the Ensemble Learning module.

Standard algorithms come from scikit-learn (and dedicated libraries when
installed).  The classes here cover the techniques that scikit-learn does not
ship out of the box:

* :class:`StackingEnsemble` - cross-validated stacking with one or more levels
  and optional passthrough of the original features.
* :class:`BlendingEnsemble` - holdout blending (base models never see the
  meta-training rows).
* :class:`RotationForest` - PCA rotations inside random feature partitions.
* :class:`BalancedRandomForestClassifier`, :class:`EasyEnsembleClassifier` and
  :class:`RUSBoostClassifier` - transparent educational fallbacks used when
  ``imbalanced-learn`` is unavailable.
* :class:`SnapshotEnsemble` and :class:`DeepEnsemble` - neural network
  ensembles trained with scikit-learn MLPs.

Every class follows the scikit-learn estimator protocol (``fit``, ``predict``,
``predict_proba`` where applicable, ``get_params`` via ``BaseEstimator``) so it
can be passed to the shared training/evaluation pipeline.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _as_task_labels(y, task: str):
    y = np.asarray(y)
    if task == "Classification":
        return y.astype(int).ravel()
    return y.astype(float).ravel()


def _safe_proba(est, X: np.ndarray, n_classes: Optional[int] = None) -> np.ndarray:
    """Probabilities aligned to ``0..n_classes-1`` for any classifier member."""
    n = len(X)
    if hasattr(est, "predict_proba"):
        try:
            P = np.asarray(est.predict_proba(X), dtype=float)
        except Exception:
            P = None
        if P is not None and P.ndim == 2:
            classes = getattr(est, "classes_", None)
            if n_classes is None:
                n_classes = max(int(P.shape[1]), int(np.max(classes)) + 1 if classes is not None else 0)
            out = np.zeros((n, int(n_classes)), dtype=float)
            if classes is not None and len(classes) == P.shape[1]:
                for j, c in enumerate(classes):
                    c = int(c)
                    if 0 <= c < out.shape[1]:
                        out[:, c] = P[:, j]
            else:
                k = min(out.shape[1], P.shape[1])
                out[:, :k] = P[:, :k]
            return out
    if hasattr(est, "decision_function"):
        try:
            d = np.asarray(est.decision_function(X), dtype=float)
            if d.ndim == 1:
                p = 1.0 / (1.0 + np.exp(-np.clip(d, -50, 50)))
                return np.column_stack([1.0 - p, p])
            d = d - d.max(axis=1, keepdims=True)
            e = np.exp(d)
            return e / e.sum(axis=1, keepdims=True)
        except Exception:
            pass
    pred = np.asarray(est.predict(X)).astype(int).ravel()
    if n_classes is None:
        n_classes = int(pred.max()) + 1 if len(pred) else 1
    out = np.zeros((n, int(n_classes)), dtype=float)
    out[np.arange(n), np.clip(pred, 0, out.shape[1] - 1)] = 1.0
    return out


def _meta_features(est, X: np.ndarray, task: str, n_classes: Optional[int] = None) -> np.ndarray:
    """Output of a fitted base model as meta-features.

    Classification: predicted probability of the positive class for binary
    problems, the full probability vector for multiclass problems.  Regression:
    the predicted value.  This keeps the meta-feature width compact and is the
    standard stacking/blending representation.
    """
    if task == "Classification":
        P = _safe_proba(est, X, n_classes)
        if P.shape[1] == 2:
            return P[:, 1:2]
        return P
    return np.asarray(est.predict(X), dtype=float).reshape(-1, 1)


def _meta_width_from_columns(name: str, task: str, n_cols: int) -> list[str]:
    if task != "Classification":
        return [name]
    if n_cols == 1:
        return [f"{name} · P(positive)"]
    return [f"{name} · P(class {k})" for k in range(n_cols)]


def _score_estimator(est, X: np.ndarray, y: np.ndarray, task: str) -> float:
    pred = np.asarray(est.predict(X))
    if task == "Classification":
        return float(accuracy_score(y, pred.astype(int).ravel()))
    return float(r2_score(y, pred.astype(float).ravel()))


def _make_cv_splits(X: np.ndarray, y: np.ndarray, task: str, cv: int, random_state: int):
    n = len(y)
    cv = int(max(2, min(int(cv), n)))
    if task == "Classification":
        _, counts = np.unique(y, return_counts=True)
        min_count = int(counts.min()) if len(counts) else 0
        if min_count >= 2:
            cv = min(cv, min_count)
            splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=int(random_state))
            return list(splitter.split(X, y))
    splitter = KFold(n_splits=cv, shuffle=True, random_state=int(random_state))
    return list(splitter.split(X, y))


def _bootstrap_indices(y: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Bootstrap row indices that keep every class present (resampling fallback)."""
    y = np.asarray(y)
    n = len(y)
    classes = np.unique(y)
    if len(classes) <= 1:
        return rng.randint(0, n, size=n)
    for _ in range(12):
        idx = rng.randint(0, n, size=n)
        if len(np.unique(y[idx])) == len(classes):
            return idx
    # Stratified bootstrap guarantees every class is represented.
    pieces = []
    for c in classes:
        where = np.where(y == c)[0]
        pieces.append(rng.choice(where, size=len(where), replace=True))
    idx = np.concatenate(pieces)
    rng.shuffle(idx)
    return idx


def _balanced_indices(y: np.ndarray, rng: np.random.RandomState, replacement: bool = False) -> np.ndarray:
    """Randomly undersample every class to the size of the smallest class."""
    y = np.asarray(y).astype(int)
    classes, counts = np.unique(y, return_counts=True)
    n_min = int(counts.min())
    pieces = []
    for c in classes:
        where = np.where(y == c)[0]
        pieces.append(rng.choice(where, size=n_min, replace=bool(replacement)))
    idx = np.concatenate(pieces)
    rng.shuffle(idx)
    return idx


def _auto_hidden(hidden_layer_sizes) -> tuple:
    if isinstance(hidden_layer_sizes, int):
        return (int(hidden_layer_sizes),)
    return tuple(int(h) for h in hidden_layer_sizes)


# ---------------------------------------------------------------------------
# Stacking (single and multi-level)
# ---------------------------------------------------------------------------

class StackingEnsemble(BaseEstimator):
    """Cross-validated stacking with any number of base-model levels.

    ``levels`` is a list of levels; each level is a list of ``(name, estimator)``
    pairs.  For one level this is ordinary stacking.  For two or more levels,
    each level is trained on the out-of-fold meta-features produced by the
    previous level - never on in-sample predictions.

    The final meta-estimator is trained on the out-of-fold predictions of the
    last level (plus the raw features when ``passthrough=True``).  At prediction
    time the refitted base models are applied sequentially.
    """

    _ensemble_impl_note = (
        "Custom cross-validated stacking implementation: out-of-fold meta-features only, "
        "base/meta estimators from scikit-learn."
    )

    def __init__(
        self,
        levels,
        meta_estimator,
        task: str = "Classification",
        cv: int = 5,
        passthrough: bool = False,
        random_state: int = 42,
    ) -> None:
        self.levels = levels
        self.meta_estimator = meta_estimator
        self.task = task
        self.cv = cv
        self.passthrough = passthrough
        self.random_state = random_state

    def _set_type(self) -> None:
        self._estimator_type = "classifier" if self.task == "Classification" else "regressor"

    def fit(self, X, y):
        self._set_type()
        X = np.asarray(X, dtype=float)
        y = _as_task_labels(y, self.task)
        n = len(y)
        if len(self.levels) == 0:
            raise ValueError("Stacking needs at least one level of base estimators.")
        self.n_features_in_ = X.shape[1]
        self.n_classes_ = int(np.max(y)) + 1 if self.task == "Classification" else 0
        if self.task == "Classification":
            self.classes_ = np.arange(self.n_classes_)

        splits = _make_cv_splits(X, y, self.task, self.cv, self.random_state)
        self.fold_indices_ = splits
        self.level_estimators_ = []
        self.oof_features_ = []
        self.level_columns_ = []
        self.feature_slices_ = []
        self.fold_scores_ = []
        self.oof_row_counts_ = []

        prev_features = X
        for specs in self.levels:
            if not specs:
                raise ValueError("Every stacking level needs at least one estimator.")
            cols, names_all, slices, fitted = [], [], {}, []
            level_fold_scores = {}
            for name, est in specs:
                oof = None
                scores = []
                fill_counts = np.zeros(n, dtype=int)
                for tr, va in splits:
                    fold_est = clone(est).fit(prev_features[tr], y[tr])
                    f_va = _meta_features(fold_est, prev_features[va], self.task, self.n_classes_)
                    if oof is None:
                        oof = np.zeros((n, f_va.shape[1]), dtype=float)
                        oof[:] = np.nan
                    oof[va] = f_va
                    fill_counts[va] += 1
                    scores.append(_score_estimator(fold_est, prev_features[va], y[va], self.task))
                n_cols = int(oof.shape[1])
                # Every row must receive exactly one out-of-fold prediction.
                if np.isnan(oof).any() or not np.all(fill_counts == 1):
                    raise RuntimeError("Out-of-fold predictions were not assigned exactly once per row.")
                final_est = clone(est).fit(prev_features, y)
                cols.append(oof)
                start = sum(c.shape[1] for c in cols[:-1])
                slices[name] = list(range(start, start + n_cols))
                names_all.extend(_meta_width_from_columns(name, self.task, n_cols))
                fitted.append((name, final_est))
                level_fold_scores[name] = scores
            level_oof = np.hstack(cols)
            self.oof_features_.append(level_oof)
            self.level_columns_.append(names_all)
            self.feature_slices_.append(slices)
            self.level_estimators_.append(fitted)
            self.fold_scores_.append(level_fold_scores)
            self.oof_row_counts_.append(int(fill_counts.min()))
            prev_features = level_oof

        meta_parts = [self.oof_features_[-1]]
        meta_names = list(self.level_columns_[-1])
        if self.passthrough:
            meta_parts.insert(0, X)
            meta_names = ["raw · " + str(nm) for nm in [f"f{j}" for j in range(X.shape[1])]] + meta_names
        self.meta_X_ = np.hstack(meta_parts)
        self.meta_column_names_ = meta_names
        self.meta_estimator_ = clone(self.meta_estimator).fit(self.meta_X_, y)
        self.meta_features_source_ = "oof"
        self.n_levels_ = len(self.levels)
        return self

    def _final_meta_matrix(self, X: np.ndarray) -> np.ndarray:
        Z = np.asarray(X, dtype=float)
        for fitted in self.level_estimators_:
            cols = [_meta_features(est, Z, self.task, self.n_classes_) for _, est in fitted]
            Z = np.hstack(cols)
        if self.passthrough:
            Z = np.hstack([np.asarray(X, dtype=float), Z])
        return Z

    @property
    def base_estimators_(self):
        """Final fitted base estimators of the first level (for inspection)."""
        return self.level_estimators_[0] if self.level_estimators_ else []

    def predict(self, X):
        Z = self._final_meta_matrix(X)
        pred = np.asarray(self.meta_estimator_.predict(Z))
        if self.task == "Classification":
            return pred.astype(int).ravel()
        return pred.astype(float).ravel()

    def predict_proba(self, X):
        if self.task != "Classification":
            raise AttributeError("predict_proba is only available for classification stacking.")
        Z = self._final_meta_matrix(X)
        if hasattr(self.meta_estimator_, "predict_proba"):
            P = np.asarray(self.meta_estimator_.predict_proba(Z), dtype=float)
            classes = getattr(self.meta_estimator_, "classes_", np.arange(P.shape[1]))
            out = np.zeros((len(Z), self.n_classes_), dtype=float)
            for j, c in enumerate(classes):
                c = int(c)
                if 0 <= c < self.n_classes_:
                    out[:, c] = P[:, j]
            row_sums = out.sum(axis=1, keepdims=True)
            out = np.divide(out, np.where(row_sums == 0, 1.0, row_sums))
            return out
        pred = self.predict(X)
        out = np.zeros((len(Z), self.n_classes_), dtype=float)
        out[np.arange(len(Z)), np.clip(pred, 0, self.n_classes_ - 1)] = 1.0
        return out


# ---------------------------------------------------------------------------
# Blending (holdout meta-learning)
# ---------------------------------------------------------------------------

class BlendingEnsemble(BaseEstimator):
    """Holdout blending: base models train on one part of the training split,
    their predictions on the untouched holdout part become meta-features, and
    the meta-model learns only from those holdout predictions.

    Base estimators are **not** refitted on the full training set, so the
    meta-model always sees predictions from models that never trained on those
    rows.  The test split is never touched during fitting.
    """

    _ensemble_impl_note = (
        "Custom holdout blending implementation: base models never see the meta-training "
        "holdout rows; base/meta estimators from scikit-learn."
    )

    def __init__(
        self,
        estimators,
        meta_estimator,
        task: str = "Classification",
        holdout_size: float = 0.25,
        passthrough: bool = False,
        random_state: int = 42,
    ) -> None:
        self.estimators = estimators
        self.meta_estimator = meta_estimator
        self.task = task
        self.holdout_size = holdout_size
        self.passthrough = passthrough
        self.random_state = random_state

    def _set_type(self) -> None:
        self._estimator_type = "classifier" if self.task == "Classification" else "regressor"

    def fit(self, X, y):
        self._set_type()
        X = np.asarray(X, dtype=float)
        y = _as_task_labels(y, self.task)
        n = len(y)
        if not self.estimators:
            raise ValueError("Blending needs at least one base estimator.")
        if not (0.0 < float(self.holdout_size) < 1.0):
            raise ValueError("holdout_size must lie strictly between 0 and 1.")
        self.n_features_in_ = X.shape[1]
        self.n_classes_ = int(np.max(y)) + 1 if self.task == "Classification" else 0
        if self.task == "Classification":
            self.classes_ = np.arange(self.n_classes_)

        idx = np.arange(n)
        strat = None
        if self.task == "Classification":
            _, counts = np.unique(y, return_counts=True)
            if len(counts) and counts.min() >= 2:
                strat = y
        try:
            fit_idx, hold_idx = train_test_split(
                idx, test_size=float(self.holdout_size), random_state=int(self.random_state), stratify=strat
            )
        except ValueError:
            fit_idx, hold_idx = train_test_split(
                idx, test_size=float(self.holdout_size), random_state=int(self.random_state)
            )
        self.fit_indices_ = np.asarray(fit_idx, dtype=int)
        self.holdout_indices_ = np.asarray(hold_idx, dtype=int)
        if len(self.holdout_indices_) == 0 or len(self.fit_indices_) == 0:
            raise ValueError("Blending holdout split produced an empty subset.")
        self.fold_indices_ = [(self.fit_indices_, self.holdout_indices_)]

        X_fit, y_fit = X[self.fit_indices_], y[self.fit_indices_]
        X_hold, y_hold = X[self.holdout_indices_], y[self.holdout_indices_]
        if self.task == "Classification":
            present = set(np.unique(y).tolist())
            in_holdout = set(np.unique(y_hold).tolist())
            missing = sorted(present - in_holdout)
            if missing:
                raise ValueError(
                    "The blending holdout split is missing class(es) "
                    f"{missing} from its {len(y_hold)} rows, so the meta-model cannot learn them. "
                    "Increase the holdout fraction, reduce the number of classes, or add more rows per class."
                )

        fitted, cols, names_all, slices, scores = [], [], [], {}, {}
        for name, est in self.estimators:
            base = clone(est).fit(X_fit, y_fit)
            f_hold = _meta_features(base, X_hold, self.task, self.n_classes_)
            fitted.append((name, base))
            start = sum(c.shape[1] for c in cols)
            cols.append(f_hold)
            slices[name] = list(range(start, start + f_hold.shape[1]))
            names_all.extend(_meta_width_from_columns(name, self.task, f_hold.shape[1]))
            scores[name] = [_score_estimator(base, X_hold, y_hold, self.task)]

        self.base_estimators_ = fitted
        self.holdout_meta_features_ = np.hstack(cols)
        self.oof_features_ = [self.holdout_meta_features_]
        self.level_estimators_ = [fitted]
        self.level_columns_ = [names_all]
        self.feature_slices_ = [slices]
        self.fold_scores_ = [scores]
        self.oof_row_counts_ = [1]
        self.n_levels_ = 1
        self.meta_features_source_ = "holdout"

        meta_parts = [self.holdout_meta_features_]
        meta_names = list(names_all)
        if self.passthrough:
            meta_parts.insert(0, X_hold)
            meta_names = ["raw · " + str(nm) for nm in [f"f{j}" for j in range(X.shape[1])]] + meta_names
        self.meta_X_ = np.hstack(meta_parts)
        self.meta_column_names_ = meta_names
        self.meta_estimator_ = clone(self.meta_estimator).fit(self.meta_X_, y_hold)
        self.meta_train_indices_ = self.holdout_indices_.copy()
        return self

    def _final_meta_matrix(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        cols = [_meta_features(est, X, self.task, self.n_classes_) for _, est in self.base_estimators_]
        Z = np.hstack(cols)
        if self.passthrough:
            Z = np.hstack([X, Z])
        return Z

    def predict(self, X):
        Z = self._final_meta_matrix(X)
        pred = np.asarray(self.meta_estimator_.predict(Z))
        if self.task == "Classification":
            return pred.astype(int).ravel()
        return pred.astype(float).ravel()

    def predict_proba(self, X):
        if self.task != "Classification":
            raise AttributeError("predict_proba is only available for classification blending.")
        Z = self._final_meta_matrix(X)
        if hasattr(self.meta_estimator_, "predict_proba"):
            P = np.asarray(self.meta_estimator_.predict_proba(Z), dtype=float)
            classes = getattr(self.meta_estimator_, "classes_", np.arange(P.shape[1]))
            out = np.zeros((len(Z), self.n_classes_), dtype=float)
            for j, c in enumerate(classes):
                c = int(c)
                if 0 <= c < self.n_classes_:
                    out[:, c] = P[:, j]
            row_sums = out.sum(axis=1, keepdims=True)
            out = np.divide(out, np.where(row_sums == 0, 1.0, row_sums))
            return out
        pred = self.predict(X)
        out = np.zeros((len(Z), self.n_classes_), dtype=float)
        out[np.arange(len(Z)), np.clip(pred, 0, self.n_classes_ - 1)] = 1.0
        return out


# ---------------------------------------------------------------------------
# Rotation Forest
# ---------------------------------------------------------------------------

class RotationForest(BaseEstimator):
    """Random feature partitions + PCA rotations + base classifiers/regressors.

    Educational implementation of the Rotation Forest idea (Rodriguez,
    Kuncheva & Alonso, 2006).  For every ensemble member the features are
    randomly split into ``n_feature_subsets`` groups; a PCA rotation is fitted
    on a bootstrap sample of each group and the rotated groups are concatenated
    before training the member.  Classification aggregates member votes
    (hard voting); regression averages predictions.
    """

    _ensemble_impl_note = (
        "Educational Rotation Forest implementation (random feature partitions + PCA rotations + "
        "base tree); classification reports hard-vote shares as probabilities."
    )

    def __init__(
        self,
        base_estimator=None,
        n_estimators: int = 10,
        n_feature_subsets: int = 3,
        bootstrap_sample_size: float = 0.75,
        task: str = "Classification",
        random_state: int = 42,
    ) -> None:
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.n_feature_subsets = n_feature_subsets
        self.bootstrap_sample_size = bootstrap_sample_size
        self.task = task
        self.random_state = random_state

    def _set_type(self) -> None:
        self._estimator_type = "classifier" if self.task == "Classification" else "regressor"

    def _default_base(self):
        if self.task == "Classification":
            return DecisionTreeClassifier(random_state=int(self.random_state))
        from sklearn.tree import DecisionTreeRegressor

        return DecisionTreeRegressor(random_state=int(self.random_state))

    def _fit_rotations(self, X: np.ndarray, rng: np.random.RandomState):
        d = X.shape[1]
        n = X.shape[0]
        n_groups = int(max(2, min(int(self.n_feature_subsets), d)))
        perm = rng.permutation(d)
        subsets = [np.asarray(s, dtype=int) for s in np.array_split(perm, n_groups) if len(s) > 0]
        n_boot = int(max(2, round(float(self.bootstrap_sample_size) * n)))
        boot = rng.choice(n, size=min(n_boot, max(2, n)), replace=True)
        blocks = []
        for subset in subsets:
            Xs = X[np.ix_(boot, subset)]
            pipe = Pipeline([
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=len(subset), svd_solver="full")),
            ])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(Xs)
            blocks.append(pipe)
        return blocks, subsets

    def _transform(self, X: np.ndarray, blocks, subsets) -> np.ndarray:
        parts = []
        for block, subset in zip(blocks, subsets):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parts.append(np.asarray(block.transform(X[:, subset]), dtype=float))
        return np.hstack(parts)

    def fit(self, X, y):
        self._set_type()
        X = np.asarray(X, dtype=float)
        y = _as_task_labels(y, self.task)
        n, d = X.shape
        self.n_features_in_ = d
        self.n_classes_ = int(np.max(y)) + 1 if self.task == "Classification" else 0
        if self.task == "Classification":
            self.classes_ = np.arange(self.n_classes_)
        rng = np.random.RandomState(int(self.random_state))
        base = self.base_estimator if self.base_estimator is not None else self._default_base()
        self.estimators_ = []
        self.rotations_ = []
        self.feature_subsets_ = []
        group_count = int(max(2, min(int(self.n_feature_subsets), d)))
        for _ in range(int(self.n_estimators)):
            attempts = 0
            while True:
                blocks, subsets = self._fit_rotations(X, rng)
                if len(subsets) == group_count or attempts >= 5:
                    break
                attempts += 1
            X_rot = self._transform(X, blocks, subsets)
            est = clone(base).fit(X_rot, y)
            self.estimators_.append(est)
            self.rotations_.append(blocks)
            self.feature_subsets_.append(subsets)
        return self

    def transform_for_estimator(self, idx: int, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return self._transform(X, self.rotations_[idx], self.feature_subsets_[idx])

    def predict_proba(self, X):
        if self.task != "Classification":
            raise AttributeError("predict_proba is only available for classification Rotation Forest.")
        X = np.asarray(X, dtype=float)
        n = len(X)
        votes = np.zeros((n, self.n_classes_), dtype=float)
        for i, est in enumerate(self.estimators_):
            pred = np.asarray(est.predict(self.transform_for_estimator(i, X))).astype(int).ravel()
            np.add.at(votes, (np.arange(n), np.clip(pred, 0, self.n_classes_ - 1)), 1.0)
        return votes / max(1, len(self.estimators_))

    def predict(self, X):
        if self.task == "Classification":
            return np.argmax(self.predict_proba(X), axis=1).astype(int)
        X = np.asarray(X, dtype=float)
        preds = [np.asarray(est.predict(self.transform_for_estimator(i, X)), dtype=float).ravel()
                 for i, est in enumerate(self.estimators_)]
        return np.mean(preds, axis=0)


# ---------------------------------------------------------------------------
# Transparent educational fallbacks when imbalanced-learn is unavailable
# ---------------------------------------------------------------------------

class BalancedRandomForestClassifier(BaseEstimator):
    """Educational class-balanced bootstrap forest (fallback for imblearn).

    Each tree is trained on a random *class-balanced* subset: the same number
    of rows is drawn from every class (default: the size of the smallest
    class), then a decision tree with ``max_features`` is fitted.  This is a
    transparent variant of the balanced-bootstrap idea, not a byte-for-byte
    reimplementation of imbalanced-learn's BalancedRandomForestClassifier.
    """

    _ensemble_impl_note = (
        "Educational fallback: class-balanced bootstrap forest (imbalanced-learn not installed). "
        "Not identical to imbalanced-learn's BalancedRandomForestClassifier."
    )

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth=None,
        max_features="sqrt",
        min_samples_leaf: int = 1,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        self._estimator_type = "classifier"
        X = np.asarray(X, dtype=float)
        y = _as_task_labels(y, "Classification")
        self.n_features_in_ = X.shape[1]
        self.n_classes_ = int(np.max(y)) + 1
        self.classes_ = np.arange(self.n_classes_)
        rng = np.random.RandomState(int(self.random_state))
        self.estimators_ = []
        for i in range(int(self.n_estimators)):
            idx = _balanced_indices(y, rng, replacement=False)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth, max_features=self.max_features,
                min_samples_leaf=int(self.min_samples_leaf), random_state=int(self.random_state) + i,
            )
            tree.fit(X[idx], y[idx])
            self.estimators_.append(tree)
        return self

    @property
    def feature_importances_(self):
        if not self.estimators_:
            return None
        return np.mean([t.feature_importances_ for t in self.estimators_], axis=0)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        P = np.mean([_safe_proba(t, X, self.n_classes_) for t in self.estimators_], axis=0)
        return P

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1).astype(int)


class EasyEnsembleClassifier(BaseEstimator):
    """Educational EasyEnsemble fallback (imbalanced-learn not installed).

    Draws ``n_estimators`` class-balanced subsets (undersampling every class
    to the smallest class size) and fits one AdaBoost classifier per subset.
    The final score is the average predicted probability across bags.
    """

    _ensemble_impl_note = (
        "Educational fallback: EasyEnsemble-style balanced bags (imbalanced-learn not installed). "
        "Not identical to imbalanced-learn's EasyEnsembleClassifier."
    )

    def __init__(self, base_estimator=None, n_estimators: int = 10, random_state: int = 42) -> None:
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        self._estimator_type = "classifier"
        X = np.asarray(X, dtype=float)
        y = _as_task_labels(y, "Classification")
        self.n_features_in_ = X.shape[1]
        self.n_classes_ = int(np.max(y)) + 1
        self.classes_ = np.arange(self.n_classes_)
        rng = np.random.RandomState(int(self.random_state))
        if self.base_estimator is None:
            base = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, random_state=int(self.random_state)),
                n_estimators=50, random_state=int(self.random_state),
            )
        else:
            base = self.base_estimator
        self.estimators_ = []
        for i in range(int(self.n_estimators)):
            idx = _balanced_indices(y, rng, replacement=False)
            est = clone(base)
            try:
                est.set_params(random_state=int(self.random_state) + i)
            except Exception:
                pass
            est.fit(X[idx], y[idx])
            self.estimators_.append(est)
        return self

    @property
    def feature_importances_(self):
        imps = [getattr(e, "feature_importances_", None) for e in getattr(self, "estimators_", [])]
        imps = [np.asarray(i, dtype=float) for i in imps if i is not None]
        return np.mean(imps, axis=0) if imps else None

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        P = np.mean([_safe_proba(e, X, self.n_classes_) for e in self.estimators_], axis=0)
        return P

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1).astype(int)


class RUSBoostClassifier(BaseEstimator):
    """Educational RUSBoost fallback (imbalanced-learn not installed).

    Each boosting round draws a random undersampled, class-balanced subset,
    fits a weak learner on it with the current sample weights, and updates the
    full training weights using the weighted error (SAMME-style alpha and
    ``log(K-1)`` multiclass correction).  The final prediction is a weighted
    average of member probabilities.
    """

    _ensemble_impl_note = (
        "Educational fallback: RUSBoost-style random undersampling + AdaBoost (imbalanced-learn not installed). "
        "Not identical to imbalanced-learn's RUSBoostClassifier."
    )

    def __init__(
        self,
        estimator=None,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        self._estimator_type = "classifier"
        X = np.asarray(X, dtype=float)
        y = _as_task_labels(y, "Classification")
        n = len(y)
        self.n_features_in_ = X.shape[1]
        self.n_classes_ = int(np.max(y)) + 1
        self.classes_ = np.arange(self.n_classes_)
        rng = np.random.RandomState(int(self.random_state))
        base = self.estimator or DecisionTreeClassifier(max_depth=2, random_state=int(self.random_state))
        weights = np.full(n, 1.0 / n, dtype=float)
        self.estimators_ = []
        self.estimator_weights_ = []
        self.estimator_errors_ = []
        self.sample_indices_ = []
        log_k = np.log(max(2, self.n_classes_)) if self.n_classes_ > 2 else 0.0
        for _ in range(int(self.n_estimators)):
            sub = _balanced_indices(y, rng, replacement=False)
            est = clone(base).fit(X[sub], y[sub], sample_weight=weights[sub])
            pred = np.asarray(est.predict(X)).astype(int).ravel()
            wrong = (pred != y).astype(float)
            err = float(np.sum(weights * wrong) / max(np.sum(weights), 1e-12))
            err_c = float(np.clip(err, 1e-10, 1.0 - 1e-10))
            alpha = float(self.learning_rate) * (np.log((1.0 - err_c) / err_c) + log_k)
            alpha = max(alpha, 1e-10)
            self.estimators_.append(est)
            self.sample_indices_.append(sub)
            self.estimator_errors_.append(err)
            self.estimator_weights_.append(alpha)
            weights = weights * np.exp(alpha * wrong)
            total = float(weights.sum())
            weights = weights / total if total > 0 and np.isfinite(total) else np.full(n, 1.0 / n)
        return self

    @property
    def feature_importances_(self):
        imps = [getattr(e, "feature_importances_", None) for e in getattr(self, "estimators_", [])]
        imps = [np.asarray(i, dtype=float) for i in imps if i is not None]
        if not imps:
            return None
        w = np.asarray(self.estimator_weights_, dtype=float)
        w = w / max(w.sum(), 1e-12)
        return np.sum([wi * imp for wi, imp in zip(w, imps)], axis=0)

    def _weighted_proba(self, X):
        X = np.asarray(X, dtype=float)
        w = np.asarray(self.estimator_weights_, dtype=float)
        w = w / max(w.sum(), 1e-12)
        P = np.zeros((len(X), self.n_classes_), dtype=float)
        for wi, est in zip(w, self.estimators_):
            P += wi * _safe_proba(est, X, self.n_classes_)
        return P

    def predict_proba(self, X):
        return self._weighted_proba(X)

    def predict(self, X):
        return np.argmax(self._weighted_proba(X), axis=1).astype(int)


# ---------------------------------------------------------------------------
# Snapshot Ensembles (cyclic cosine learning-rate snapshots)
# ---------------------------------------------------------------------------

class SnapshotEnsemble(BaseEstimator):
    """Snapshot Ensemble trained with a cyclic cosine learning-rate schedule.

    A single MLP is trained through several cycles.  Within one cycle the
    learning rate follows ``eta_min + 0.5 (eta_max - eta_min)
    (1 + cos(pi * t / T))`` so it starts high (exploration) and decays towards
    a local minimum.  The weights at the end of each cycle are saved as a
    snapshot; predictions average all snapshots (probabilities for
    classification, values for regression).

    This is an educational implementation of the snapshot idea (Huang et al.,
    2017) using scikit-learn MLPs; it does not use warm restarts inside a
    single optimiser schedule, but explicitly sets the learning rate each epoch.
    """

    _ensemble_impl_note = (
        "Educational snapshot ensemble: scikit-learn MLP trained epoch-by-epoch with a cosine "
        "learning-rate cycle; one snapshot saved at the end of each cycle."
    )

    def __init__(
        self,
        hidden_layer_sizes=(32, 16),
        n_cycles: int = 4,
        epochs_per_cycle: int = 10,
        eta_max: float = 0.05,
        eta_min: float = 0.001,
        alpha: float = 1e-4,
        batch_size: int = 32,
        task: str = "Classification",
        random_state: int = 42,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.n_cycles = n_cycles
        self.epochs_per_cycle = epochs_per_cycle
        self.eta_max = eta_max
        self.eta_min = eta_min
        self.alpha = alpha
        self.batch_size = batch_size
        self.task = task
        self.random_state = random_state

    def _set_type(self) -> None:
        self._estimator_type = "classifier" if self.task == "Classification" else "regressor"

    def _new_model(self, rng):
        common = dict(
            hidden_layer_sizes=_auto_hidden(self.hidden_layer_sizes),
            activation="relu", solver="adam", alpha=float(self.alpha),
            batch_size=int(max(1, self.batch_size)), learning_rate_init=float(self.eta_max),
            max_iter=1, warm_start=True, shuffle=True, random_state=rng,
            early_stopping=False, tol=0.0, n_iter_no_change=100000,
        )
        if self.task == "Classification":
            return MLPClassifier(**common)
        return MLPRegressor(**common)

    def fit(self, X, y):
        self._set_type()
        X = np.asarray(X, dtype=float)
        y = _as_task_labels(y, self.task)
        self.n_features_in_ = X.shape[1]
        self.n_classes_ = int(np.max(y)) + 1 if self.task == "Classification" else 0
        if self.task == "Classification":
            self.classes_ = np.arange(self.n_classes_)
        rng = np.random.RandomState(int(self.random_state))
        model = self._new_model(rng)
        n_cycles = int(self.n_cycles)
        epochs = int(self.epochs_per_cycle)
        self.snapshots_ = []
        self.snapshot_cycle_ = []
        self.lr_history_ = []
        self.loss_history_ = []
        self.snapshot_losses_ = []
        self.cycle_boundaries_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            for c in range(n_cycles):
                for e in range(epochs):
                    progress = e / max(1, epochs - 1)
                    lr = float(self.eta_min) + 0.5 * (float(self.eta_max) - float(self.eta_min)) * (
                        1.0 + np.cos(np.pi * progress)
                    )
                    lr = max(lr, 1e-8)
                    model.learning_rate_init = lr
                    model.fit(X, y)
                    loss = float(model.loss_curve_[-1]) if getattr(model, "loss_curve_", None) else np.nan
                    self.lr_history_.append(lr)
                    self.loss_history_.append(loss)
                snap = copy.deepcopy(model)
                if self.task == "Classification":
                    snap.classes_ = np.arange(self.n_classes_)
                self.snapshots_.append(snap)
                self.snapshot_cycle_.append(c + 1)
                self.snapshot_losses_.append(float(self.loss_history_[-1]))
                self.cycle_boundaries_.append(len(self.lr_history_))
        self.estimators_ = list(self.snapshots_)
        return self

    def predict_proba(self, X):
        if self.task != "Classification":
            raise AttributeError("predict_proba is only available for classification SnapshotEnsemble.")
        X = np.asarray(X, dtype=float)
        return np.mean([_safe_proba(s, X, self.n_classes_) for s in self.snapshots_], axis=0)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if self.task == "Classification":
            return np.argmax(self.predict_proba(X), axis=1).astype(int)
        return np.mean([np.asarray(s.predict(X), dtype=float).ravel() for s in self.snapshots_], axis=0)


# ---------------------------------------------------------------------------
# Deep Ensembles (independently initialised neural networks)
# ---------------------------------------------------------------------------

class DeepEnsemble(BaseEstimator):
    """Deep Ensemble of independently initialised MLPs.

    Each member is trained from a different random initialisation on a
    bootstrap sample of the training data; predictions average probabilities
    (classification) or values (regression).  This is the core idea of Deep
    Ensembles (Lakshminarayanan et al., 2017) in a compact educational form
    using scikit-learn MLPs - no adversarial training or proper scoring rules.
    """

    _ensemble_impl_note = (
        "Educational deep ensemble: independently initialised scikit-learn MLPs on bootstrap samples; "
        "average probabilities / predictions."
    )

    def __init__(
        self,
        hidden_layer_sizes=(32, 16),
        n_members: int = 5,
        epochs: int = 120,
        alpha: float = 1e-4,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        bootstrap: bool = True,
        task: str = "Classification",
        random_state: int = 42,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.n_members = n_members
        self.epochs = epochs
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.bootstrap = bootstrap
        self.task = task
        self.random_state = random_state

    def _set_type(self) -> None:
        self._estimator_type = "classifier" if self.task == "Classification" else "regressor"

    def fit(self, X, y):
        self._set_type()
        X = np.asarray(X, dtype=float)
        y = _as_task_labels(y, self.task)
        n = len(y)
        self.n_features_in_ = X.shape[1]
        self.n_classes_ = int(np.max(y)) + 1 if self.task == "Classification" else 0
        if self.task == "Classification":
            self.classes_ = np.arange(self.n_classes_)
        rng = np.random.RandomState(int(self.random_state))
        self.estimators_ = []
        self.member_indices_ = []
        self.member_losses_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            for m in range(int(self.n_members)):
                seed = int(rng.randint(0, 2**31 - 1))
                if self.bootstrap:
                    idx = _bootstrap_indices(y, rng)
                else:
                    idx = np.arange(n)
                common = dict(
                    hidden_layer_sizes=_auto_hidden(self.hidden_layer_sizes),
                    activation="relu", solver="adam", alpha=float(self.alpha),
                    batch_size=int(max(1, self.batch_size)), learning_rate_init=float(self.learning_rate),
                    max_iter=int(self.epochs), random_state=seed, early_stopping=False,
                )
                if self.task == "Classification":
                    model = MLPClassifier(**common)
                    model.fit(X[idx], y[idx])
                    model.classes_ = np.arange(self.n_classes_)
                else:
                    model = MLPRegressor(**common)
                    model.fit(X[idx], y[idx])
                self.estimators_.append(model)
                self.member_indices_.append(idx)
                self.member_losses_.append(getattr(model, "loss_curve_", []))
        return self

    def predict_proba(self, X):
        if self.task != "Classification":
            raise AttributeError("predict_proba is only available for classification DeepEnsemble.")
        X = np.asarray(X, dtype=float)
        return np.mean([_safe_proba(m, X, self.n_classes_) for m in self.estimators_], axis=0)

    def member_std(self, X) -> np.ndarray:
        """Standard deviation of member predicted probabilities / values."""
        X = np.asarray(X, dtype=float)
        if self.task == "Classification":
            stack = np.stack([_safe_proba(m, X, self.n_classes_) for m in self.estimators_], axis=0)
        else:
            stack = np.stack([np.asarray(m.predict(X), dtype=float).ravel() for m in self.estimators_], axis=0)
        return np.std(stack, axis=0)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if self.task == "Classification":
            return np.argmax(self.predict_proba(X), axis=1).astype(int)
        return np.mean([np.asarray(m.predict(X), dtype=float).ravel() for m in self.estimators_], axis=0)
