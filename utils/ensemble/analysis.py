"""Training, diagnostics and comparison helpers for ensemble models.

This module contains no Streamlit widgets: it turns fitted estimators into
plain data (tables, arrays, metric dictionaries) that the pages and Plotly
helpers can render.  Everything is computed from the actually fitted model and
the shared train/test split.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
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
    VotingClassifier,
    VotingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from utils.ensemble.algorithms import (
    build_estimator,
    default_params,
    get_spec,
    implementation_note,
    make_base_learner,
)
from utils.models import make_logistic_regression
from utils.studio import ModelBundle, fit_model


# ---------------------------------------------------------------------------
# Signatures and training
# ---------------------------------------------------------------------------

def split_hash(split: dict) -> str:
    """Content-aware signature: changing the dataset triggers retraining."""
    h = hashlib.md5()
    for key in ("X_train", "X_test", "y_train", "y_test"):
        arr = np.ascontiguousarray(np.asarray(split[key]))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    h.update(str(split.get("scaling")).encode("utf-8"))
    return h.hexdigest()[:12]


def ensemble_signature(split: dict, hyper: str = "") -> str:
    return f"{split_hash(split)}|{hashlib.md5(str(hyper).encode('utf-8')).hexdigest()[:10]}"


def hyper_string(key: str, params: dict) -> str:
    items = []
    for k in sorted(params):
        v = params[k]
        if isinstance(v, float):
            v = f"{v:g}"
        items.append(f"{k}={v}")
    return f"{key}|" + "|".join(items)


def _params_for_split(key: str, params: Optional[dict], split: dict) -> dict:
    p = dict(default_params(key, split["task"]) if params is None else params)
    if split["task"] == "Classification":
        p["n_classes"] = len(split.get("classes") or []) or int(np.max(split["y_train"])) + 1
    return p


def cache_signature(key: str, params: Optional[dict], split: dict, hyper: Optional[str] = None) -> str:
    """Signature of exactly what :func:`train_ensemble` would train.

    Uses the same derived parameters (for example ``n_classes`` added for
    classification) so UI cache lookups in ``train_with_feedback`` match the
    signature stored on the bundle.
    """
    p = _params_for_split(key, params, split)
    return ensemble_signature(split, hyper or hyper_string(key, p))


def train_ensemble(
    prefix: str,
    key: str,
    params: Optional[dict],
    split: dict,
    *,
    name: Optional[str] = None,
    extras: Optional[dict] = None,
    hyper: Optional[str] = None,
) -> ModelBundle:
    """Build and fit ``key`` on the shared (already scaled) split using fit_model.

    The resulting :class:`ModelBundle` behaves exactly like bundles on the
    other playground pages, so the existing Visualization Studio and metrics
    helpers can be reused unchanged.
    """
    task = split["task"]
    spec = get_spec(key)
    if task not in spec.tasks:
        raise ValueError(f"{spec.name} is not available for {task}.")
    p = _params_for_split(key, params, split)
    rs = int(p.get("random_state", 42))
    est = build_estimator(key, task, p, rs)
    hyper = hyper or hyper_string(key, p)
    ex = {
        "technique": key,
        "family": spec.family,
        "params": p,
        "target": split["bundle"].get("target", "target"),
        "implementation": implementation_note(est),
        "ensemble_signature": ensemble_signature(split, hyper),
    }
    if extras:
        ex.update(extras)
    bundle = fit_model(prefix, name or spec.name, est, task=task, split=split, hyper=hyper, extras=ex)
    bundle.extras["implementation"] = implementation_note(bundle.estimator)
    _label_passthrough_columns(bundle, split)
    return bundle


def _label_passthrough_columns(bundle: ModelBundle, split: dict) -> None:
    """Replace placeholder raw-feature names on stacked meta-models with real names."""
    est = bundle.estimator
    if not getattr(est, "passthrough", False) or not hasattr(est, "meta_column_names_"):
        return
    raw = [str(f) for f in (split.get("feature_names") or [])]
    names = list(getattr(est, "meta_column_names_", []))
    if raw and len(raw) == int(getattr(est, "n_features_in_", len(raw))) and len(names) >= len(raw):
        est.meta_column_names_ = ["raw · " + f for f in raw] + names[len(raw):]


def build_unfitted(key: str, task: str, params: dict, split: Optional[dict] = None):
    p = dict(params)
    if task == "Classification":
        if split is not None:
            p["n_classes"] = len(split.get("classes") or []) or int(np.max(split["y_train"])) + 1
        else:
            p.setdefault("n_classes", 2)
    return build_estimator(key, task, p, int(p.get("random_state", 42)))


# ---------------------------------------------------------------------------
# Scores and member inspection
# ---------------------------------------------------------------------------

def primary_metric_name(task: str) -> str:
    return "Accuracy" if task == "Classification" else "R²"


def primary_metric(metrics: dict, task: str) -> float:
    if task == "Classification":
        return float(metrics.get("accuracy", np.nan))
    return float(metrics.get("r2", np.nan))


def primary_metric_from_arrays(y_true, y_pred, task: str) -> float:
    if task == "Classification":
        return float(accuracy_score(y_true, np.asarray(y_pred).astype(int).ravel()))
    return float(r2_score(y_true, np.asarray(y_pred, dtype=float).ravel()))


def _label_names(task: str, classes: Sequence) -> list[str]:
    if task == "Classification":
        return [str(c) for c in (classes or [])]
    return ["target"]


def _estimate_arrays(est, X: np.ndarray, task: str) -> np.ndarray:
    pred = np.asarray(est.predict(X))
    return pred.astype(int).ravel() if task == "Classification" else pred.astype(float).ravel()


_MEMBER_PREFIX = {
    "BaggingClassifier": "Estimator", "BaggingRegressor": "Estimator",
    "RandomForestClassifier": "Tree", "RandomForestRegressor": "Tree",
    "ExtraTreesClassifier": "Tree", "ExtraTreesRegressor": "Tree",
    "AdaBoostClassifier": "Weak learner", "AdaBoostRegressor": "Weak learner",
    "SnapshotEnsemble": "Snapshot", "DeepEnsemble": "Member",
    "BalancedRandomForestClassifier": "Tree",
    "EasyEnsembleClassifier": "Bag", "RUSBoostClassifier": "Round",
}


class _MemberView:
    """Predict-only adapter that feeds a member its selected feature columns.

    Random Subspaces / Random Patches (and any bagging-like model with
    ``max_features < 1``) fit each member on a different subset of columns
    recorded in ``estimators_features_``.  Member diagnostics are handed the
    full scaled matrix, so this adapter slices to the columns each member was
    actually trained on.
    """

    def __init__(self, estimator, features=None) -> None:
        self.estimator = estimator
        self.features = None if features is None else np.asarray(features, dtype=int)

    def _slice(self, X):
        if self.features is None:
            return X
        return np.asarray(X)[:, self.features]

    def predict(self, X):
        return self.estimator.predict(self._slice(X))

    def predict_proba(self, X):
        return self.estimator.predict_proba(self._slice(X))

    def __getattr__(self, name):
        est = self.__dict__.get("estimator")
        if est is None:
            raise AttributeError(name)
        return getattr(est, name)


def member_estimators(fitted_estimator) -> list[tuple[str, Any]]:
    """Expose individually applicable fitted base members when available.

    Raw gradient-boosting trees (which predict residuals, not targets) and
    rotation-forest trees (which need member-specific rotations) are handled
    by their dedicated diagnostics instead of being listed here.
    """
    est = fitted_estimator
    cls_name = type(est).__name__
    if isinstance(est, (VotingClassifier, VotingRegressor)):
        names = [str(n) for n, _ in getattr(est, "estimators", [])]
        fitted = list(getattr(est, "estimators_", []))
        return [(names[i] if i < len(names) else f"Model {i + 1}", m) for i, m in enumerate(fitted)]
    if hasattr(est, "base_estimators_") and cls_name == "BlendingEnsemble":
        return [(str(n), m) for n, m in est.base_estimators_]
    if hasattr(est, "level_estimators_") and cls_name in {"StackingEnsemble", "BlendingEnsemble"}:
        if not est.level_estimators_:
            return []
        # First-level base models are the natural single-model comparison for stacking.
        return [(str(n), m) for n, m in est.level_estimators_[0]]
    if cls_name == "RotationForest":
        return []
    if isinstance(est, (GradientBoostingClassifier, GradientBoostingRegressor)):
        return []
    if not hasattr(est, "estimators_"):
        return []
    members = getattr(est, "estimators_")
    if isinstance(members, np.ndarray):
        # Gradient boosting stores one tree per class per round: not standalone models.
        return []
    if not isinstance(members, (list, tuple)):
        return []
    if not all(hasattr(m, "predict") for m in members):
        return []
    prefix = _MEMBER_PREFIX.get(cls_name, "Member")
    if cls_name == "EasyEnsembleClassifier" and members and type(members[0]).__name__ == "Pipeline":
        # imbalanced-learn pipelines still expose predict/predict_proba directly.
        pass
    try:
        feature_lists = list(getattr(est, "estimators_features_", []) or [])
    except Exception:
        feature_lists = []
    exposed = []
    for i, m in enumerate(members):
        feats = feature_lists[i] if i < len(feature_lists) else None
        member = _MemberView(m, feats) if feats is not None else m
        exposed.append((f"{prefix} {i + 1}", member))
    return exposed


def _scaled_xy(split: dict):
    if split.get("scaler") is not None:
        return split["X_train_scaled"], split["X_test_scaled"]
    return split["X_train"], split["X_test"]


def member_performance(bundle: ModelBundle, max_members: int = 80) -> pd.DataFrame:
    """Per-member train/test primary score on the scaled shared split."""
    split = bundle.extras["split"]
    task = bundle.task
    Xtr, Xte = _scaled_xy(split)
    members = member_estimators(bundle.estimator)
    rows = []
    for i, (name, m) in enumerate(members):
        if i >= max_members:
            break
        try:
            tr_pred = _estimate_arrays(m, Xtr, task)
            te_pred = _estimate_arrays(m, Xte, task)
            rows.append({
                "Member": name,
                "Train score": primary_metric_from_arrays(bundle.y_train, tr_pred, task),
                "Test score": primary_metric_from_arrays(bundle.y_test, te_pred, task),
            })
        except Exception as exc:  # pragma: no cover - defensive for unusual third-party members
            rows.append({"Member": name, "Train score": np.nan, "Test score": np.nan, "Note": str(exc)})
    if not rows:
        return pd.DataFrame(columns=["Member", "Train score", "Test score"])
    return pd.DataFrame(rows)


def _best_members_for_predictions(bundle: ModelBundle, perf: pd.DataFrame, limit: int = 8) -> list[str]:
    if perf.empty:
        return []
    ranked = perf.sort_values("Test score", ascending=False)["Member"].tolist()
    return ranked[:limit]


def member_prediction_table(bundle: ModelBundle, max_rows: int = 20, include_reference: bool = True) -> pd.DataFrame:
    """Rows of actual vs each exposed member prediction vs ensemble prediction."""
    split = bundle.extras["split"]
    task = bundle.task
    Xtr, Xte = _scaled_xy(split)
    perf = member_performance(bundle)
    names = _best_members_for_predictions(bundle, perf, limit=8)
    members = dict(member_estimators(bundle.estimator))
    chosen = [m for m in names if m in members]
    cols: dict[str, Any] = {}
    if task == "Classification":
        class_names = [str(c) for c in bundle.class_names]
        cols["Actual"] = [class_names[int(v)] for v in bundle.y_test]
        for name in chosen:
            p = _estimate_arrays(members[name], Xte, task)
            cols[name] = [class_names[int(v)] for v in p]
        if not chosen and include_reference:
            ref = single_reference_predictions(split, task, "tree")
            cols["Single Decision Tree"] = [class_names[int(v)] for v in ref["y_pred_test"]]
        cols["Ensemble"] = [class_names[int(v)] for v in bundle.y_pred_test]
        df = pd.DataFrame(cols)
        df["Correct"] = df["Ensemble"] == df["Actual"]
    else:
        cols["Actual"] = bundle.y_test.astype(float)
        for name in chosen:
            cols[name] = _estimate_arrays(members[name], Xte, task)
        if not chosen and include_reference:
            ref = single_reference_predictions(split, task, "tree")
            cols["Single Decision Tree"] = ref["y_pred_test"]
        cols["Ensemble"] = bundle.y_pred_test.astype(float)
        cols["Residual"] = cols["Ensemble"] - cols["Actual"]
        df = pd.DataFrame(cols)
    n = min(int(max_rows), len(df))
    return df.head(n).reset_index(drop=True)


def single_reference_predictions(split: dict, task: str, kind: str = "tree") -> dict:
    """Fit a single reference learner (tree or linear) on the shared scaled train split."""
    Xtr, Xte = _scaled_xy(split)
    rs = int(split.get("random_state", 42))
    if kind == "linear":
        est = (make_logistic_regression(random_state=rs) if task == "Classification" else __import__(
            "sklearn.linear_model", fromlist=["Ridge"]).Ridge(alpha=1.0))
        name = "Logistic Regression" if task == "Classification" else "Ridge Regression"
    else:
        est = (DecisionTreeClassifier(random_state=rs) if task == "Classification"
               else DecisionTreeRegressor(random_state=rs))
        name = "Single Decision Tree"
    t0 = time.perf_counter()
    est.fit(Xtr, split["y_train"])
    fit_time = time.perf_counter() - t0
    t1 = time.perf_counter()
    pred_tr = _estimate_arrays(est, Xtr, task)
    pred_te = _estimate_arrays(est, Xte, task)
    pred_time = time.perf_counter() - t1
    return {
        "name": name, "kind": kind, "estimator": est,
        "y_pred_train": pred_tr, "y_pred_test": pred_te,
        "train_score": primary_metric_from_arrays(split["y_train"], pred_tr, task),
        "test_score": primary_metric_from_arrays(split["y_test"], pred_te, task),
        "fit_time": fit_time, "predict_time": pred_time,
    }


# ---------------------------------------------------------------------------
# Plotly-friendly mechanism data
# ---------------------------------------------------------------------------

def selection_data(estimator, n_rows: int, max_trees: int = 30) -> dict:
    """Bootstrap membership counts and per-estimator feature subsets when exposed."""
    out = {"sample_counts": None, "feature_matrix": None, "feature_subsets": None,
           "n_trees_available": 0, "source": ""}
    samples = None
    try:
        samples = getattr(estimator, "estimators_samples_", None)
    except Exception:
        samples = None
    features = None
    try:
        features = getattr(estimator, "estimators_features_", None)
    except Exception:
        features = None
    if samples is not None:
        try:
            samples = list(samples)
        except Exception:
            samples = None
    if samples:
        n = min(len(samples), max_trees)
        counts = []
        for i in range(n):
            idx = np.asarray(samples[i], dtype=int)
            if idx.size == 0:
                counts.append(np.zeros(n_rows, dtype=float))
            elif idx.max(initial=0) < n_rows:
                counts.append(np.bincount(idx, minlength=n_rows).astype(float))
            else:
                counts.append(np.zeros(n_rows, dtype=float))
        out["sample_counts"] = np.vstack(counts)
        out["n_trees_available"] = len(samples)
    if features is not None:
        try:
            feats = list(features)
        except Exception:
            feats = None
        if feats:
            n = min(len(feats), max_trees)
            d = int(np.max([np.max(np.asarray(f, dtype=int)) for f in feats if len(f)])) + 1 if feats else 0
            if n_rows >= 0 and d > 0:
                mat = np.zeros((n, d), dtype=float)
                for i in range(n):
                    f = np.asarray(feats[i], dtype=int)
                    mat[i, f] = 1.0
                out["feature_matrix"] = mat
                out["feature_subsets"] = [np.asarray(f, dtype=int) for f in feats]
                out["n_trees_available"] = max(out["n_trees_available"], len(feats))
    out["source"] = type(estimator).__name__
    return out


def oob_score(estimator) -> Optional[float]:
    value = getattr(estimator, "oob_score_", None)
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def tree_diversity_data(estimator, X_test_scaled: np.ndarray, y_test: np.ndarray, task: str,
                        max_trees: int = 40) -> Optional[dict]:
    """Per-member scores and pairwise disagreement/correlation for tree or MLP ensembles."""
    members = member_estimators(estimator)
    if len(members) < 2:
        return None
    members = members[:max_trees]
    names = [n for n, _ in members]
    if task == "Classification":
        preds = np.vstack([_estimate_arrays(m, X_test_scaled, task) for _, m in members])
        scores = np.array([accuracy_score(y_test, p) for p in preds])
        dis = np.zeros((len(members), len(members)), dtype=float)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                val = float(np.mean(preds[i] != preds[j]))
                dis[i, j] = dis[j, i] = val
        return {"kind": "classification", "names": names, "scores": scores,
                "matrix": dis, "matrix_label": "Pairwise disagreement rate", "preds": preds,
                "n_pairs": len(members)}
    preds = np.vstack([_estimate_arrays(m, X_test_scaled, task) for _, m in members])
    scores = np.array([r2_score(y_test, p) for p in preds])
    corr = np.corrcoef(preds)
    corr = np.nan_to_num(corr, nan=1.0)
    return {"kind": "regression", "names": names, "scores": scores, "matrix": corr,
            "matrix_label": "Correlation between predictions", "preds": preds, "n_pairs": len(members)}


def regression_member_curves(members: list[tuple[str, Any]], ensemble_predict_raw, X_train_raw: np.ndarray,
                             X_test_raw: np.ndarray, y_test: np.ndarray, feature_names: Sequence[str],
                             scaler, x_idx: int, n_grid: int = 80) -> tuple[np.ndarray, dict, dict]:
    """1-D response curves for regression members plus the full ensemble.

    Other features are held at the training median.  Each member is evaluated in
    the scaled space and wrapped back into raw feature units.
    """
    X_all = np.vstack([X_train_raw, X_test_raw])
    ref = np.median(X_train_raw, axis=0)
    xs = np.linspace(float(X_all[:, x_idx].min()), float(X_all[:, x_idx].max()), int(n_grid))
    grid = np.tile(ref, (len(xs), 1))
    grid[:, x_idx] = xs
    grid_s = scaler.transform(grid) if scaler is not None else grid
    member_lines = {}
    for name, m in members:
        try:
            member_lines[name] = np.asarray(m.predict(grid_s), dtype=float).ravel()
        except Exception:
            continue
    ens_line = np.asarray(ensemble_predict_raw(grid), dtype=float).ravel()
    return xs, member_lines, {"Ensemble": ens_line}


# --- Sequential boosting progress -----------------------------------------

def trained_rounds(est) -> int:
    """Number of boosting rounds that actually exist on the fitted estimator.

    Some constructors stop early (for example ``AdaBoostRegressor`` may fit
    fewer members than the requested ``n_estimators`` and exposes no
    ``n_estimators_``), so prefer the smallest positive count reported by the
    fitted attributes and the actual members.
    """
    counts: list[int] = []
    for attr in ("n_estimators_", "n_iter_", "tree_count_"):
        if hasattr(est, attr):
            val = getattr(est, attr)
            try:
                if isinstance(val, (int, np.integer)) and int(val) > 0:
                    counts.append(int(val))
                elif isinstance(val, (list, np.ndarray)) and len(val):
                    counts.append(len(val))
            except Exception:
                pass
    if hasattr(est, "estimators_"):
        try:
            members = getattr(est, "estimators_")
            if isinstance(members, (list, tuple)):
                if len(members):
                    counts.append(len(members))
            elif isinstance(members, np.ndarray) and members.ndim >= 1 and len(members):
                counts.append(len(members))
        except Exception:
            pass
    if counts:
        return int(min(counts))
    for attr in ("n_estimators", "max_iter"):
        if hasattr(est, attr):
            val = getattr(est, attr)
            if isinstance(val, (int, np.integer)) and int(val) > 0:
                return int(val)
    return 0


def _stage_collect(est, X: np.ndarray, want_proba: bool, rounds: list[int],
                   n_classes: Optional[int] = None) -> Optional[dict[int, np.ndarray]]:
    """Collect staged predictions at the requested 1-based rounds."""
    wanted = set(int(r) for r in rounds)
    out: dict[int, np.ndarray] = {}
    method_name = "staged_predict_proba" if want_proba else "staged_predict"
    if hasattr(est, method_name):
        try:
            gen = getattr(est, method_name)(X)
            for i, val in enumerate(gen, start=1):
                if i in wanted:
                    out[i] = np.asarray(val)
            if out:
                return out
        except Exception:
            out = {}
    module = type(est).__module__
    try:
        if module.startswith("xgboost"):
            if want_proba and not hasattr(est, "predict_proba"):
                return None
            for k in sorted(wanted):
                out[k] = np.asarray((est.predict_proba(X, iteration_range=(0, k)) if want_proba
                                     else est.predict(X, iteration_range=(0, k))))
            return out
        if module.startswith("lightgbm"):
            for k in sorted(wanted):
                out[k] = np.asarray((est.predict_proba(X, num_iteration=k) if want_proba
                                     else est.predict(X, num_iteration=k)))
            return out
        if module.startswith("catboost"):
            for k in sorted(wanted):
                if want_proba:
                    if hasattr(est, "predict_proba"):
                        out[k] = np.asarray(est.predict_proba(X, ntree_end=k))
                    else:
                        return None
                else:
                    out[k] = np.asarray(est.predict(X, ntree_end=k))
            return out
    except Exception:
        return None
    return None


def _metric_row(task: str, y_true, y_pred, proba=None, n_classes: Optional[int] = None) -> dict:
    row: dict[str, float] = {}
    if task == "Classification":
        pred = np.asarray(y_pred).astype(int).ravel()
        row["Accuracy"] = float(accuracy_score(y_true, pred))
        if proba is not None:
            try:
                P = np.clip(np.asarray(proba, dtype=float), 1e-7, 1.0)
                P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
                labels = list(range(int(n_classes) if n_classes else P.shape[1]))
                row["Log-loss"] = float(log_loss(y_true, P, labels=labels))
            except Exception:
                row["Log-loss"] = float("nan")
        else:
            row["Log-loss"] = float("nan")
    else:
        pred = np.asarray(y_pred, dtype=float).ravel()
        row["R²"] = float(r2_score(y_true, pred))
        row["RMSE"] = float(np.sqrt(mean_squared_error(y_true, pred)))
        row["MAE"] = float(mean_absolute_error(y_true, pred))
    return row


def boosting_progress(bundle: ModelBundle, rounds: Optional[Sequence[int]] = None) -> Optional[dict]:
    """Train/test curves, residuals/pseudo-gradients for staged boosting."""
    est = bundle.estimator
    split = bundle.extras["split"]
    task = bundle.task
    Xtr, Xte = _scaled_xy(split)
    total = trained_rounds(est)
    if total <= 0:
        return None
    if rounds is None:
        step = max(1, total // 30)
        rounds = sorted(set(list(range(step, total + 1, step)) + [total]))
    rounds = sorted(set(int(k) for k in rounds if 1 <= int(k) <= total))
    n_classes = len(bundle.class_names) if task == "Classification" else None
    p_tr = _stage_collect(est, Xtr, False, rounds, n_classes)
    p_te = _stage_collect(est, Xte, False, rounds, n_classes)
    if not p_tr or not p_te:
        return {"error": "This estimator does not expose staged predictions in the installed library version.",
                "total_rounds": total, "rounds": rounds}
    proba_tr = _stage_collect(est, Xtr, True, rounds, n_classes) if task == "Classification" else None
    proba_te = _stage_collect(est, Xte, True, rounds, n_classes) if task == "Classification" else None
    rows = []
    for k in rounds:
        if k not in p_tr or k not in p_te:
            continue
        row = {"Round": k}
        for prefix, y, pred, prob in (("Train", bundle.y_train, p_tr[k], (proba_tr or {}).get(k)),
                                      ("Test", bundle.y_test, p_te[k], (proba_te or {}).get(k))):
            m = _metric_row(task, y, pred, prob, n_classes)
            for mk, mv in m.items():
                row[f"{prefix} {mk}"] = mv
        rows.append(row)
    if not rows:
        return {"error": "Staged predictions were not available at the requested rounds.",
                "total_rounds": total, "rounds": rounds}
    return {"df": pd.DataFrame(rows), "total_rounds": total, "rounds": rounds,
            "proba_train": proba_tr, "proba_test": proba_te,
            "pred_train": p_tr, "pred_test": p_te}


def boosting_stage_predict_raw(est, scaler, task: str, k: int, n_classes: Optional[int] = None):
    """Return a raw-feature prediction closure for the first ``k`` boosting rounds."""
    available = trained_rounds(est)
    if available > 0:
        k = int(max(1, min(int(k), available)))

    def _predict(X_raw):
        X = np.asarray(X_raw, dtype=float)
        Xs = scaler.transform(X) if scaler is not None else X
        pred = est.predict(Xs, iteration_range=(0, int(k))) if type(est).__module__.startswith("xgboost") else None
        if pred is not None:
            return np.asarray(pred).astype(int if task == "Classification" else float).ravel()
        out = _stage_collect(est, Xs, False, [int(k)], n_classes)
        if out is None or int(k) not in out:
            raise ValueError("Staged prediction is not available for this estimator.")
        arr = np.asarray(out[int(k)])
        return arr.astype(int).ravel() if task == "Classification" else arr.astype(float).ravel()
    return _predict


def pseudo_residuals_at_round(bundle: ModelBundle, k: int) -> Optional[pd.DataFrame]:
    """Negative-gradient values for the chosen round (squared-error residual or 1 - p_true)."""
    est = bundle.estimator
    split = bundle.extras["split"]
    task = bundle.task
    Xtr, Xte = _scaled_xy(split)
    n_classes = len(bundle.class_names) if task == "Classification" else None
    p_tr = _stage_collect(est, Xtr, False, [int(k)], n_classes)
    p_te = _stage_collect(est, Xte, False, [int(k)], n_classes)
    if not p_tr or not p_te or int(k) not in p_tr or int(k) not in p_te:
        return None
    rows = []
    if task == "Regression":
        for label, y, pred in (("Train", bundle.y_train, np.asarray(p_tr[int(k)], dtype=float).ravel()),
                               ("Test", bundle.y_test, np.asarray(p_te[int(k)], dtype=float).ravel())):
            for i in range(len(y)):
                rows.append({"Split": label, "Row": i + 1, "Prediction": float(pred[i]),
                             "Residual / pseudo-residual": float(y[i] - pred[i])})
        return pd.DataFrame(rows)
    proba_tr = _stage_collect(est, Xtr, True, [int(k)], n_classes)
    proba_te = _stage_collect(est, Xte, True, [int(k)], n_classes)
    if not proba_tr or not proba_te or int(k) not in proba_tr or int(k) not in proba_te:
        return None
    for label, y, P in (("Train", bundle.y_train, np.asarray(proba_tr[int(k)], dtype=float)),
                        ("Test", bundle.y_test, np.asarray(proba_te[int(k)], dtype=float))):
        P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
        for i in range(len(y)):
            rows.append({"Split": label, "Row": i + 1, "Prediction": float(P[i].max()),
                         "Residual / pseudo-residual": float(1.0 - P[i, int(y[i])])})
    return pd.DataFrame(rows)


def adaboost_data(bundle: ModelBundle) -> Optional[dict]:
    """Estimator weights/errors and replayed sample-weight history for AdaBoost."""
    est = bundle.estimator
    if not isinstance(est, (AdaBoostClassifier, AdaBoostRegressor)):
        return None
    split = bundle.extras["split"]
    Xtr, _ = _scaled_xy(split)
    y = bundle.y_train
    weights = np.asarray(getattr(est, "estimator_weights_", []), dtype=float)
    errors = np.asarray(getattr(est, "estimator_errors_", []), dtype=float)
    out: dict[str, Any] = {
        "alphas": weights, "errors": errors, "task": bundle.task, "rounds": len(errors),
        "sample_history": None, "history_errors": None, "final_weights": None,
    }
    if isinstance(est, AdaBoostClassifier):
        members = list(est.estimators_)
        m = min(len(members), len(weights))
        n = len(y)
        w = np.full(n, 1.0 / n, dtype=float)
        hist, hist_err = [], []
        for t in range(m):
            hist.append(w.copy())
            pred = np.asarray(members[t].predict(Xtr)).astype(int).ravel()
            wrong = pred != y
            hist_err.append(wrong)
            alpha = float(weights[t])
            w = w * np.exp(alpha * wrong.astype(float))
            total = float(w.sum())
            w = w / total if total > 0 else np.full(n, 1.0 / n)
        hist.append(w.copy())
        out["sample_history"] = np.vstack(hist)            # (rounds + 1, n_train)
        out["history_errors"] = np.vstack(hist_err) if hist_err else None
        out["final_weights"] = w
    return out


def adaboost_weighted_vote_raw(est: AdaBoostClassifier, scaler, k: int):
    """Weighted vote of the first k weak learners, accepting raw feature input."""
    k = int(max(1, min(int(k), len(est.estimators_))))
    ws = np.asarray(est.estimator_weights_[:k], dtype=float)
    members = est.estimators_[:k]

    def _predict(X_raw):
        X = np.asarray(X_raw, dtype=float)
        Xs = scaler.transform(X) if scaler is not None else X
        n = len(Xs)
        scores = np.zeros((n, len(est.classes_)), dtype=float)
        for w, m in zip(ws, members):
            p = np.asarray(m.predict(Xs)).astype(int).ravel()
            np.add.at(scores, (np.arange(n), np.clip(p, 0, scores.shape[1] - 1)), w)
        return np.argmax(scores, axis=1).astype(int)
    return _predict


# ---------------------------------------------------------------------------
# Importance, reports, learning curves
# ---------------------------------------------------------------------------

def permutation_importance_data(bundle: ModelBundle, n_repeats: int = 5, random_state: int = 42) -> Optional[dict]:
    split = bundle.extras["split"]
    _, Xte = _scaled_xy(split)
    scoring = "accuracy" if bundle.task == "Classification" else "r2"
    try:
        pi = permutation_importance(bundle.estimator, Xte, bundle.y_test, scoring=scoring,
                                    n_repeats=int(n_repeats), random_state=int(random_state), n_jobs=1)
        return {"mean": np.asarray(pi.importances_mean, dtype=float),
                "std": np.asarray(pi.importances_std, dtype=float), "scoring": scoring}
    except Exception:
        return None


def classification_report_data(y_true, y_pred, class_names: Sequence) -> tuple[pd.DataFrame, str]:
    names = [str(c) for c in class_names]
    labels = list(range(len(names)))
    rep_dict = classification_report(y_true, y_pred, labels=labels, target_names=names,
                                     output_dict=True, zero_division=0)
    text = classification_report(y_true, y_pred, labels=labels, target_names=names, zero_division=0)
    rows = []
    for label in names + ["macro avg", "weighted avg"]:
        if label in rep_dict:
            d = rep_dict[label]
            rows.append({"Class": label, "Precision": d["precision"], "Recall": d["recall"],
                         "F1-score": d["f1-score"], "Support": d["support"]})
    return pd.DataFrame(rows), text


def learning_curve_data(key: str, params: dict, split: dict, n_points: int = 5,
                        random_state: int = 42) -> dict:
    """Train/test score as the training subset grows on the same untouched test split."""
    task = split["task"]
    p = _params_for_split(key, params, split)
    template = build_estimator(key, task, p, int(p.get("random_state", 42)))
    out = learning_curve_for_template(template, split, n_points=n_points, random_state=random_state)
    out["key"] = key
    return out


def learning_curve_for_template(template, split: dict, n_points: int = 5,
                                random_state: int = 42) -> dict:
    """Learning curve for any unfitted estimator template on the shared split."""
    task = split["task"]
    Xtr, Xte = _scaled_xy(split)
    ytr, yte = split["y_train"], split["y_test"]
    n = len(ytr)
    n_points = int(max(2, min(int(n_points), n)))
    sizes = sorted(set(int(round(v)) for v in np.linspace(max(2, int(0.2 * n)), n, n_points)))
    sizes = [s for s in sizes if s <= n]
    rows = []
    for size in sizes:
        idx = np.arange(n)
        strat = None
        if task == "Classification":
            _, counts = np.unique(ytr, return_counts=True)
            if len(counts) and counts.min() >= 2 and size >= len(counts) * 2:
                strat = ytr
        try:
            if size >= n:
                # train_test_split rejects train_size == n_samples (the full curve endpoint).
                sub = idx
            else:
                sub, _ = train_test_split(idx, train_size=int(size), random_state=int(random_state), stratify=strat)
        except Exception:
            if size >= n:
                sub = idx
            else:
                sub, _ = train_test_split(idx, train_size=int(size), random_state=int(random_state))
        t0 = time.perf_counter()
        est = clone(template)
        est.fit(Xtr[sub], ytr[sub])
        fit_time = time.perf_counter() - t0
        tr_pred = _estimate_arrays(est, Xtr[sub], task)
        te_pred = _estimate_arrays(est, Xte, task)
        rows.append({
            "Training rows": int(size),
            "Train score": primary_metric_from_arrays(ytr[sub], tr_pred, task),
            "Test score": primary_metric_from_arrays(yte, te_pred, task),
            "Fit time (s)": fit_time,
        })
    return {"df": pd.DataFrame(rows), "metric": primary_metric_name(task), "key": ""}


def describe_complexity(estimator) -> str:
    """Short human-readable model size/complexity description."""
    try:
        if hasattr(estimator, "n_levels_") and hasattr(estimator, "level_estimators_"):
            counts = " + ".join(str(len(level)) for level in estimator.level_estimators_)
            return f"{estimator.n_levels_} level(s) · {counts} models · {getattr(estimator, 'n_features_in_', '?')} input features"
        if hasattr(estimator, "snapshots_"):
            return f"{len(estimator.snapshots_)} snapshots · MLP {getattr(estimator, 'hidden_layer_sizes', '')}"
        if hasattr(estimator, "base_estimators_") and isinstance(getattr(estimator, "base_estimators_"), list):
            return f"{len(estimator.base_estimators_)} base models + 1 meta-model"
        if hasattr(estimator, "rotations_"):
            return f"{len(estimator.estimators_)} rotated members · {len(estimator.feature_subsets_[0])} PCA blocks each"
        if hasattr(estimator, "estimators_") and not isinstance(estimator.estimators_, np.ndarray):
            n = len(estimator.estimators_)
            cls = type(estimator).__name__
            if "Forest" in cls or "Trees" in cls or "Bagging" in cls:
                trees = [m for m in estimator.estimators_ if hasattr(m, "get_depth")]
                if trees:
                    return (f"{n} trees · avg depth {np.mean([t.get_depth() for t in trees]):.1f} · "
                            f"avg leaves {np.mean([t.get_n_leaves() for t in trees]):.0f}")
            return f"{n} members · {cls}"
        if hasattr(estimator, "n_estimators"):
            return f"{estimator.n_estimators} estimators · {type(estimator).__name__}"
        return type(estimator).__name__
    except Exception:
        return type(estimator).__name__


def param_table(params: dict) -> pd.DataFrame:
    """Readable hyperparameter table (hides helper n_classes)."""
    rows = []
    for k in sorted(params):
        if k == "n_classes":
            continue
        v = params[k]
        if isinstance(v, float):
            v = f"{v:g}"
        elif isinstance(v, (list, tuple)):
            v = ", ".join(str(x) for x in v)
        rows.append({"Hyperparameter": k, "Value": str(v)})
    return pd.DataFrame(rows)


def train_proba_or_none(bundle: ModelBundle) -> Optional[np.ndarray]:
    if bundle.proba_test is not None:
        return np.asarray(bundle.proba_test, dtype=float)
    return None

# ---------------------------------------------------------------------------
# Standalone single-model baselines (for the comparison dashboard)
# ---------------------------------------------------------------------------

def single_option_labels(task: str) -> dict[str, str]:
    if task == "Classification":
        return {
            "single_logistic": "Single Logistic Regression",
            "single_tree": "Single Decision Tree",
            "single_knn": "Single K-Nearest Neighbors",
        }
    return {
        "single_ridge": "Single Ridge Regression",
        "single_tree": "Single Decision Tree",
        "single_knn": "Single K-Nearest Neighbors",
    }


def build_single_estimator(key: str, task: str, random_state: int = 42):
    """Unfitted standalone baseline (not an ensemble)."""
    cls = task == "Classification"
    if key == "single_logistic" and cls:
        return make_logistic_regression(random_state=int(random_state))
    if key == "single_ridge" and not cls:
        return Ridge(alpha=1.0)
    if key == "single_tree":
        return (DecisionTreeClassifier(random_state=int(random_state)) if cls
                else DecisionTreeRegressor(random_state=int(random_state)))
    if key == "single_knn":
        return (KNeighborsClassifier(n_neighbors=5) if cls else KNeighborsRegressor(n_neighbors=5))
    raise ValueError(f"Unknown single-model baseline '{key}' for {task}.")


def train_single(prefix: str, key: str, split: dict) -> ModelBundle:
    task = split["task"]
    label = single_option_labels(task).get(key)
    if label is None:
        raise ValueError(f"Unknown single-model baseline '{key}' for {task}.")
    est = build_single_estimator(key, task, int(split.get("random_state", 42)))
    hyper = f"single|{key}|rs={int(split.get('random_state', 42))}"
    ex = {
        "technique": key, "family": "Single model (baseline)", "params": {},
        "target": split["bundle"].get("target", "target"),
        "implementation": implementation_note(est), "single": True,
        "ensemble_signature": ensemble_signature(split, hyper),
    }
    bundle = fit_model(prefix, label, est, task=task, split=split, hyper=hyper, extras=ex)
    bundle.extras["implementation"] = implementation_note(bundle.estimator)
    return bundle
