"""Model training wrappers and the universal Visualization Studio.

A :class:`Predictor` wraps a fitted scikit-learn compatible estimator together
with the scaler fitted on the training split, so that predictions can always be
requested in the **original feature units**.  Every visualization and metric in
the application goes through this object, which guarantees that plots show
actual model responses for actual observations.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils.metrics import classification_metrics, regression_metrics
from utils.state_manager import p_checkbox, p_number_input, p_selectbox, p_slider, p_state, p_set
from utils.ui import apply_plot_theme, callout, metric_row, render_chart, show_dataframe
from utils import visualization_2d as v2
from utils import visualization_3d as v3
from utils.visualization import (
    confusion_matrix_plot,
    feature_importance_plot,
    precision_recall_curve_plot,
    roc_curve_plot,
)

COLORSCALES = ["Viridis", "Plasma", "Turbo", "Cividis", "Inferno", "RdYlBu_r"]


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

def _positive_proba(est, X: np.ndarray) -> np.ndarray:
    """Best-effort probability (n, k) from any fitted classifier."""
    if hasattr(est, "predict_proba"):
        return np.asarray(est.predict_proba(X), dtype=float)
    if hasattr(est, "decision_function"):
        d = np.asarray(est.decision_function(X), dtype=float)
        if d.ndim == 1:
            p = 1.0 / (1.0 + np.exp(-np.clip(d, -50, 50)))
            return np.column_stack([1 - p, p])
        d = d - d.max(axis=1, keepdims=True)
        e = np.exp(d)
        return e / e.sum(axis=1, keepdims=True)
    raise ValueError("Estimator provides neither predict_proba nor decision_function")


class Predictor:
    """Fitted estimator + training scaler, callable with **raw** features."""

    def __init__(
        self,
        estimator,
        scaler=None,
        *,
        task: str = "Classification",
        threshold: Optional[float] = None,
        n_classes: int = 2,
    ) -> None:
        self.estimator = estimator
        self.scaler = scaler
        self.task = task
        self.threshold = threshold
        self.n_classes = int(n_classes)

    # -- plumbing ---------------------------------------------------------
    def _transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.scaler is not None:
            return self.scaler.transform(X)
        return X

    @property
    def classes_(self):
        return getattr(self.estimator, "classes_", np.arange(self.n_classes))

    # -- public API -------------------------------------------------------
    def predict(self, X) -> np.ndarray:
        Xt = self._transform(X)
        if (
            self.task == "Classification"
            and self.threshold is not None
            and self.n_classes == 2
            and hasattr(self.estimator, "predict_proba")
        ):
            p = self.estimator.predict_proba(Xt)[:, 1]
            return (p >= float(self.threshold)).astype(int)
        return np.asarray(self.estimator.predict(Xt))

    def predict_proba(self, X) -> np.ndarray:
        return _positive_proba(self.estimator, self._transform(X))

    def decision_function(self, X) -> np.ndarray:
        Xt = self._transform(X)
        if hasattr(self.estimator, "decision_function"):
            return np.asarray(self.estimator.decision_function(Xt), dtype=float)
        if hasattr(self.estimator, "predict_proba"):
            P = np.asarray(self.estimator.predict_proba(Xt), dtype=float)
            if P.shape[1] == 2:
                return np.log(np.clip(P[:, 1], 1e-12, 1) / np.clip(P[:, 0], 1e-12, 1))
            return np.log(np.clip(P, 1e-12, 1))
        raise ValueError("Estimator has no decision_function or predict_proba")


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------

@dataclass
class ModelBundle:
    prefix: str
    name: str
    task: str
    estimator: Any
    predictor: Predictor
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list
    class_names: list
    y_pred_train: np.ndarray
    y_pred_test: np.ndarray
    proba_train: Optional[np.ndarray]
    proba_test: Optional[np.ndarray]
    metrics: dict
    signature: str = ""
    threshold: Optional[float] = None
    fit_time: float = 0.0
    predict_time: float = 0.0
    extras: dict = field(default_factory=dict)

    # Convenience ---------------------------------------------------------
    @property
    def n_features(self) -> int:
        return int(self.X_train.shape[1])

    @property
    def is_binary(self) -> bool:
        return self.task == "Classification" and len(self.class_names) == 2

    @property
    def classes_display(self) -> list:
        if self.task == "Classification":
            return [str(c) for c in self.class_names]
        return ["target"]

    def score_label(self, y: np.ndarray) -> np.ndarray:
        if self.task == "Classification":
            y = np.asarray(y).astype(int)
            names = np.asarray([str(c) for c in self.class_names], dtype=object)
            return names[y]
        return np.asarray(y, dtype=float)

    def importances(self) -> Optional[np.ndarray]:
        est = self.estimator
        if hasattr(est, "feature_importances_"):
            return np.asarray(est.feature_importances_, dtype=float).ravel()
        if hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=float)
            if coef.ndim == 1:
                return coef
            return np.mean(np.abs(coef), axis=0)
        return None


def _signature(*parts) -> str:
    raw = "||".join(str(p) for p in parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def data_signature(split: dict) -> str:
    b = split["bundle"]
    cfg = st.session_state.get("data_config", {})
    return _signature(
        b.get("name"), b.get("target"), tuple(b.get("features", [])), b.get("task"),
        cfg.get("test_size"), cfg.get("random_state"), cfg.get("scaling"),
        cfg.get("stratify"), cfg.get("max_samples"),
        len(b.get("X", [])),
    )


def compute_classification_metrics(
    y_true, y_pred, proba: Optional[np.ndarray], n_classes: int
) -> dict:
    average = "binary" if n_classes == 2 else "weighted"
    y_prob = None
    if proba is not None:
        y_prob = proba[:, 1] if (n_classes == 2 and proba.ndim == 2) else proba
    m = classification_metrics(np.asarray(y_true), np.asarray(y_pred), y_prob=y_prob, average=average)
    if n_classes == 2 and proba is not None:
        try:
            m["average_precision"] = float(average_precision_score(y_true, proba[:, 1]))
        except Exception:
            pass
    return m


def apply_live_threshold(bundle: ModelBundle, threshold: float) -> ModelBundle:
    """Recompute binary predictions and metrics for a new decision threshold.

    The underlying model is *not* retrained: only the cut-off applied to
    ``P(class = 1)`` changes.
    """
    if bundle.task != "Classification" or bundle.proba_test is None or len(bundle.class_names) != 2:
        return bundle
    t = float(threshold)
    bundle.threshold = t
    bundle.predictor.threshold = t
    bundle.y_pred_test = (bundle.proba_test[:, 1] >= t).astype(int)
    bundle.y_pred_train = (
        (bundle.proba_train[:, 1] >= t).astype(int) if bundle.proba_train is not None else bundle.y_pred_train
    )
    bundle.metrics = compute_classification_metrics(
        bundle.y_test, bundle.y_pred_test, bundle.proba_test, 2
    )
    st.session_state[f"{bundle.prefix}_bundle"] = bundle
    return bundle


def fit_model(
    prefix: str,
    name: str,
    estimator,
    *,
    task: str,
    split: Optional[dict] = None,
    threshold: Optional[float] = None,
    hyper: Any = "",
    extras: Optional[dict] = None,
    auto_threshold_apply: bool = True,
) -> ModelBundle:
    """Fit ``estimator`` on the shared split (scaled) and build a bundle.

    The estimator is fitted on the scaled training split.  The returned
    bundle's predictor accepts **raw** feature values.
    """
    from utils.state_manager import split_bundle

    if split is None:
        split = split_bundle()
    if split is None:
        raise ValueError("No dataset is loaded.")
    X_train_raw, X_test_raw = split["X_train"], split["X_test"]
    y_train, y_test = split["y_train"], split["y_test"]
    if task == "Classification":
        y_train = np.asarray(y_train).astype(int)
        y_test = np.asarray(y_test).astype(int)
    else:
        y_train = np.asarray(y_train, dtype=float).ravel()
        y_test = np.asarray(y_test, dtype=float).ravel()
    scaler = split.get("scaler")
    X_train = split["X_train_scaled"] if scaler is not None else X_train_raw
    X_test = split["X_test_scaled"] if scaler is not None else X_test_raw

    t0 = time.perf_counter()
    estimator.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    class_names = list(split["bundle"].get("classes") or [])
    n_classes = len(class_names) if task == "Classification" else 0
    predictor = Predictor(
        estimator, scaler, task=task,
        threshold=threshold if (task == "Classification" and n_classes == 2) else None,
        n_classes=n_classes,
    )

    t1 = time.perf_counter()
    try:
        y_pred_train = predictor.predict(X_train_raw)
        y_pred_test = predictor.predict(X_test_raw)
    except Exception:
        # Models that require scaled input in custom code paths (e.g. manual
        # implementations expecting scaled features) can be wrapped by the
        # caller; fall back to scaled features here.
        y_pred_train = predictor.predict(X_train)
        y_pred_test = predictor.predict(X_test)
    predict_time = time.perf_counter() - t1

    proba_train = proba_test = None
    if task == "Classification":
        try:
            proba_train = predictor.predict_proba(X_train_raw)
            proba_test = predictor.predict_proba(X_test_raw)
        except Exception:
            proba_train = proba_test = None
        y_pred_train = np.asarray(y_pred_train).astype(int)
        y_pred_test = np.asarray(y_pred_test).astype(int)
        metrics = compute_classification_metrics(y_test, y_pred_test, proba_test, n_classes)
    else:
        y_pred_train = np.asarray(y_pred_train, dtype=float).ravel()
        y_pred_test = np.asarray(y_pred_test, dtype=float).ravel()
        metrics = regression_metrics(y_test, y_pred_test)

    bundle = ModelBundle(
        prefix=prefix, name=name, task=task, estimator=estimator, predictor=predictor,
        X_train=X_train_raw, X_test=X_test_raw, y_train=y_train, y_test=y_test,
        feature_names=list(split["feature_names"]), class_names=class_names,
        y_pred_train=y_pred_train, y_pred_test=y_pred_test,
        proba_train=proba_train, proba_test=proba_test, metrics=metrics,
        signature=_signature(data_signature(split), hyper),
        threshold=predictor.threshold, fit_time=fit_time, predict_time=predict_time,
        extras=dict(extras or {}),
    )
    bundle.extras.setdefault("split", split)
    st.session_state[f"{prefix}_bundle"] = bundle
    return bundle


def store_bundle(bundle: ModelBundle) -> ModelBundle:
    st.session_state[f"{bundle.prefix}_bundle"] = bundle
    return bundle


def auto_train(prefix: str, split: dict, train_fn: Callable[[], ModelBundle]) -> ModelBundle:
    """Train automatically when no model exists for the current dataset/split."""
    ds_sig = data_signature(split)
    bundle = st.session_state.get(f"{prefix}_bundle")
    if bundle is None or st.session_state.get(f"{prefix}_ds_sig") != ds_sig:
        with st.spinner("Training model on the active dataset …"):
            bundle = train_fn()
        st.session_state[f"{prefix}_ds_sig"] = ds_sig
    return bundle


# ---------------------------------------------------------------------------
# Hyper-parameter panel helper
# ---------------------------------------------------------------------------

def training_panel(
    train_key: str,
    train_label: str = "Train model",
    extra_buttons: Optional[Sequence[dict]] = None,
    note: str = "",
) -> list[str]:
    """Render the Train / Retrain row.  Returns the clicked button keys."""
    cols = st.columns(1 + (len(extra_buttons) if extra_buttons else 0))
    clicked: list[str] = []
    with cols[0]:
        if st.button(f"🚀  {train_label}", key=train_key, type="primary", width="stretch"):
            clicked.append(train_key)
    for i, spec in enumerate(extra_buttons or [], start=1):
        with cols[i]:
            if st.button(spec["label"], key=spec["key"], width="stretch", help=spec.get("help")):
                clicked.append(spec["key"])
    if note:
        st.caption(note)
    return clicked


def stale_notice(bundle: ModelBundle, current_signature: str, prefix: str = "") -> None:
    if bundle is not None and bundle.signature and bundle.signature != current_signature:
        st.warning("The settings changed since this model was trained. Click **Retrain** to refresh "
                   "the model and every metric/plot below for the new configuration.")


# ---------------------------------------------------------------------------
# Metric cards
# ---------------------------------------------------------------------------

def classification_metric_cards(bundle: ModelBundle) -> None:
    m = bundle.metrics
    items = [
        ("Accuracy", f"{m.get('accuracy', float('nan')):.3f}", "Correct predictions / all predictions"),
        ("Precision", f"{m.get('precision', float('nan')):.3f}", "TP / (TP + FP)"),
        ("Recall", f"{m.get('recall', float('nan')):.3f}", "TP / (TP + FN)"),
        ("F1-score", f"{m.get('f1', float('nan')):.3f}", "Harmonic mean of precision and recall"),
    ]
    if m.get("roc_auc") is not None:
        items.append(("ROC-AUC", f"{m['roc_auc']:.3f}", "Area under the ROC curve"))
    metric_row(items)


def regression_metric_cards(bundle: ModelBundle) -> None:
    m = bundle.metrics
    metric_row([
        ("MAE", f"{m['mae']:.4f}", "Mean absolute error"),
        ("MSE", f"{m['mse']:.4f}", "Mean squared error"),
        ("RMSE", f"{m['rmse']:.4f}", "Root mean squared error"),
        ("R²", f"{m['r2']:.4f}", "Coefficient of determination"),
    ])


# ---------------------------------------------------------------------------
# Small chart helpers used by diagnostics / extras
# ---------------------------------------------------------------------------

def _bar_fig(x, y, title, x_title="", y_title="", colors=None, text=None, height=340) -> go.Figure:
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=colors or v2.PALETTE[0], text=text,
                           textposition="outside"))
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, height=height,
                      margin=dict(l=60, r=30, t=70, b=50))
    return fig


def scatter_actual_predicted(y_true, y_pred, title="Actual vs predicted", height=460) -> go.Figure:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", name="Observations",
                             marker=dict(size=7, color=v2.PALETTE[0], opacity=0.75,
                                         line=dict(width=0.6, color="white"))))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction (y = ŷ)",
                             line=dict(color="#dc2626", width=2, dash="dash")))
    fig.update_layout(title=title, xaxis_title="Actual target", yaxis_title="Predicted target",
                      height=height, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center",
                                                 yanchor="bottom"))
    return fig


def residual_plot(y_true, y_pred, title="Residual plot", height=440) -> go.Figure:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    res = y_true - y_pred
    fig = go.Figure(go.Scatter(
        x=y_pred, y=res, mode="markers", name="Residual = actual − predicted",
        marker=dict(size=7, color=v2.PALETTE[1], opacity=0.75, line=dict(width=0.6, color="white")),
        hovertemplate="Predicted: %{x:.3f}<br>Residual: %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="#111827", line_width=2, line_dash="dash")
    fig.update_layout(title=title, xaxis_title="Predicted value", yaxis_title="Residual (actual − predicted)",
                      height=height)
    return fig


def residual_histogram(y_true, y_pred, title="Residual distribution", height=400) -> go.Figure:
    res = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    fig = go.Figure(go.Histogram(x=res, nbinsx=30, marker_color=v2.PALETTE[0], opacity=0.8,
                                 name="Residuals"))
    fig.add_vline(x=0, line_color="#dc2626", line_width=2, line_dash="dash")
    fig.add_vline(x=float(np.mean(res)), line_color="#111827", line_width=2,
                  annotation_text=f"mean = {np.mean(res):.3f}", annotation_position="top right")
    fig.update_layout(title=title, xaxis_title="Residual (actual − predicted)", yaxis_title="Count",
                      height=height, showlegend=False)
    return fig


def learning_curve_figure(bundle: ModelBundle, prefix: str, cv: int = 5, height: int = 420):
    """Real learning curve (train vs cross-validation score) for any estimator."""
    from sklearn.base import clone
    from sklearn.model_selection import learning_curve

    split = bundle.extras.get("split")
    Xtr = split["X_train_scaled"] if split is not None else bundle.X_train
    ytr = bundle.y_train
    scoring = "accuracy" if bundle.task == "Classification" else "r2"
    try:
        est = bundle.estimator
        # Refit single-threaded clones inside the cross-validation loop: joblib worker
        # processes started from Streamlit's script thread add large overhead on Windows.
        try:
            if "n_jobs" in est.get_params():
                est = clone(est).set_params(n_jobs=1)
            else:
                est = clone(est)
        except Exception:
            est = clone(bundle.estimator)
        sizes, train_scores, val_scores = learning_curve(
            est, Xtr, ytr, cv=cv, scoring=scoring,
            train_sizes=np.linspace(0.15, 1.0, 6), random_state=42, n_jobs=1,
        )
    except Exception as exc:  # pragma: no cover
        st.info(f"Learning curve could not be computed for this model: {exc}")
        return None
    y_tr = train_scores.mean(axis=1)
    y_va = val_scores.mean(axis=1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sizes, y=y_tr, mode="lines+markers", name="Training score",
                             line=dict(color=v2.PALETTE[0], width=3)))
    fig.add_trace(go.Scatter(x=sizes, y=y_va, mode="lines+markers", name=f"{cv}-fold CV score",
                             line=dict(color=v2.PALETTE[1], width=3)))
    fig.add_trace(go.Scatter(x=sizes, y=val_scores.std(axis=1), mode="lines", showlegend=False,
                             line=dict(width=0), hoverinfo="skip"))
    lo = y_va - val_scores.std(axis=1)
    hi = y_va + val_scores.std(axis=1)
    fig.add_trace(go.Scatter(x=np.concatenate([sizes, sizes[::-1]]),
                             y=np.concatenate([lo, hi[::-1]]), fill="toself",
                             fillcolor="rgba(234,88,12,0.15)", line=dict(width=0),
                             name="CV ± 1 std", hoverinfo="skip"))
    fig.update_layout(title=f"Learning curve ({'accuracy' if scoring == 'accuracy' else 'R²'})",
                      xaxis_title="Training examples", yaxis_title=scoring.replace("_", " "),
                      height=height, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center",
                                                 yanchor="bottom"))
    return fig


def diagnostic_importance(bundle: ModelBundle) -> None:
    imp = bundle.importances()
    if imp is None:
        st.info("This estimator does not expose feature importances or coefficients.")
        return
    fig = v2.importance_bar(imp, bundle.feature_names, title="Feature importance (permutation-free, native)",
                            top_n=30)
    fig.update_xaxes(title_text="Importance / |coefficient|")
    render_chart(fig, key=f"{bundle.prefix}_imp")


def diagnostic_confusion(bundle: ModelBundle, prefix: str) -> None:
    labels = list(range(len(bundle.class_names)))
    cm = confusion_matrix(bundle.y_test, bundle.y_pred_test, labels=labels)
    norm = p_checkbox("Show row-normalised (recall) values", key=f"{prefix}_cm_norm", default=False)
    z = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None) if norm else cm
    text = np.round(z, 2) if norm else cm
    names = [str(c) for c in bundle.class_names]
    fig = go.Figure(go.Heatmap(
        z=z, x=names, y=names, colorscale="Blues", text=text, texttemplate="%{text}",
        colorbar=dict(title="Proportion" if norm else "Count"), xgap=3, ygap=3,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Value: %{z}<extra></extra>",
    ))
    fig.update_layout(title="Confusion matrix (test set)", xaxis_title="Predicted class",
                      yaxis_title="Actual class", height=440,
                      yaxis=dict(autorange="reversed"))
    col1, col2 = st.columns([1, 1])
    with col1:
        render_chart(fig, key=f"{prefix}_cm")
    with col2:
        rep = pd.DataFrame(cm, index=[f"actual {n}" for n in names],
                           columns=[f"pred {n}" for n in names])
        st.markdown("**Confusion matrix counts**")
        show_dataframe(rep)
        tn = cm.ravel() if cm.shape == (2, 2) else None
        if tn is not None:
            st.markdown(
                f"- True negatives: **{tn[0]}** · False positives: **{tn[1]}**\n"
                f"- False negatives: **{tn[2]}** · True positives: **{tn[3]}**"
            )
        st.caption("Every test observation is counted once: rows are the actual class, columns the "
                   "predicted class.")


def diagnostic_roc_pr(bundle: ModelBundle, prefix: str) -> None:
    proba = bundle.proba_test
    if proba is None:
        st.info("ROC and precision–recall curves need predicted probabilities, which this estimator "
                "does not provide.")
        return
    n_classes = len(bundle.class_names)
    if n_classes == 2:
        p = proba[:, 1]
        fpr, tpr, _ = roc_curve(bundle.y_test, p)
        auc = roc_auc_score(bundle.y_test, p)
        pr, rc, _ = precision_recall_curve(bundle.y_test, p)
        ap = average_precision_score(bundle.y_test, p)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {auc:.3f})",
                                     line=dict(color=v2.PALETTE[0], width=3)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random classifier",
                                     line=dict(color="#94a3b8", dash="dash", width=1.5)))
            fig.update_layout(title="ROC curve", xaxis_title="False positive rate (1 − specificity)",
                              yaxis_title="True positive rate (recall)", height=430,
                              legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
            render_chart(fig, key=f"{prefix}_roc")
        with c2:
            base = float(np.mean(bundle.y_test))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=rc, y=pr, mode="lines", name=f"PR (AP = {ap:.3f})",
                                     line=dict(color=v2.PALETTE[1], width=3), fill="tozeroy",
                                     fillcolor="rgba(234,88,12,0.12)"))
            fig.add_hline(y=base, line_dash="dash", line_color="#94a3b8",
                          annotation_text=f"baseline = {base:.2f} (prevalence)")
            fig.update_layout(title="Precision–Recall curve", xaxis_title="Recall",
                              yaxis_title="Precision", height=430,
                              legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
            render_chart(fig, key=f"{prefix}_pr")
        st.caption("AUC = probability that a random positive is ranked above a random negative. "
                   "AP summarises the precision–recall curve and is more informative on imbalanced data.")
    else:
        fig = go.Figure()
        for k, name in enumerate(bundle.class_names):
            y_bin = (bundle.y_test == k).astype(int)
            if y_bin.min() == y_bin.max():
                continue
            fpr, tpr, _ = roc_curve(y_bin, proba[:, k])
            auc = roc_auc_score(y_bin, proba[:, k])
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} vs rest (AUC = {auc:.3f})",
                                     line=dict(color=v2.PALETTE[k % len(v2.PALETTE)], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                 line=dict(color="#94a3b8", dash="dash")))
        fig.update_layout(title="One-vs-rest ROC curves", xaxis_title="False positive rate",
                          yaxis_title="True positive rate", height=460)
        render_chart(fig, key=f"{prefix}_roc_multi")
        st.caption("For multiclass problems each curve treats one class as positive and the rest as "
                   "negative. AUC is reported weighted by class support in the metric cards.")


# ---------------------------------------------------------------------------
# Studio: 2D tab
# ---------------------------------------------------------------------------

def _ref_note(bundle: ModelBundle, used: Sequence[int], ref: Optional[np.ndarray]) -> None:
    d = bundle.n_features
    if d > len(used) and ref is not None:
        others = [j for j in range(d) if j not in used]
        held = ", ".join(f"{bundle.feature_names[j]} = {ref[j]:.3f}" for j in others[:6])
        more = " …" if len(others) > 6 else ""
        st.caption(
            f"ℹ️ The model was trained on all **{d} features**. This slice varies the selected "
            f"{len(used)} feature(s); the remaining {len(others)} are held at their training median "
            f"({held}{more}). The model itself is unchanged — it does not imply the model was "
            "trained on only the plotted features."
        )
    elif d > len(used):
        st.caption("ℹ️ The remaining features are held constant at their training median in this slice.")


def _label_df(bundle: ModelBundle, X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(np.asarray(X, dtype=float), columns=bundle.feature_names)
    df["Class"] = bundle.score_label(y)
    return df


def _feature_pair_controls(prefix: str, feature_names: Sequence[str], key_prefix: str) -> tuple[int, int]:
    n = len(feature_names)
    c1, c2 = st.columns(2)
    with c1:
        x_name = p_selectbox("X-axis feature", list(feature_names), key=f"{key_prefix}_x",
                             default=feature_names[0])
    with c2:
        y_default = feature_names[1] if n > 1 else feature_names[0]
        y_name = p_selectbox("Y-axis feature", list(feature_names), key=f"{key_prefix}_y",
                             default=y_default)
    return list(feature_names).index(x_name), list(feature_names).index(y_name)


def studio_2d(bundle: ModelBundle, key_prefix: str) -> None:
    fn = bundle.feature_names
    is_clf = bundle.task == "Classification"
    views = (["Decision regions", "Probability heatmap", "Prediction confidence", "Data only"]
             if is_clf else
             ["Actual vs predicted", "Residual plot", "Residual distribution",
              "Feature vs target (model response)", "Data only"])
    default_view = views[0] if is_clf else views[0]
    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1])
    with c1:
        view = p_selectbox("2D view", views, key=f"{key_prefix}_view", default=default_view)
    grid_views = is_clf and view in ("Decision regions", "Probability heatmap", "Prediction confidence")
    extra = is_clf and view == "Feature vs target (model response)"

    x_idx = y_idx = 0
    if grid_views or (not is_clf and view in ("Feature vs target (model response)", "Data only")):
        with c2:
            x_idx = fn.index(p_selectbox("X-axis feature", fn, key=f"{key_prefix}_x", default=fn[0]))
        if is_clf:
            with c3:
                y_idx = fn.index(p_selectbox("Y-axis feature", fn, key=f"{key_prefix}_y",
                                              default=fn[1] if len(fn) > 1 else fn[0]))
    with c4:
        pass
    with st.expander("Display options", expanded=False):
        o1, o2, o3, o4, o5 = st.columns(5)
        with o1:
            point_size = p_slider("Point size", 2.0, 16.0, key=f"{key_prefix}_pt", default=7.0, step=0.5)
        with o2:
            point_opacity = p_slider("Point opacity", 0.1, 1.0, key=f"{key_prefix}_pop", default=0.9,
                                     step=0.05)
        with o3:
            colorscale = p_selectbox("Color scale", COLORSCALES, key=f"{key_prefix}_cs", default="Viridis")
        with o4:
            show_train = p_checkbox("Show training points", key=f"{key_prefix}_train", default=True)
        with o5:
            cfg_opacity = p_slider("Surface opacity", 0.1, 1.0, key=f"{key_prefix}_op", default=0.5,
                                   step=0.05)
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            n_grid = p_slider("Grid resolution", 30, 180, key=f"{key_prefix}_grid", default=90, step=10)
        with d2:
            proba_class_name = None
            if is_clf and len(fn) >= 0:
                proba_class_name = p_selectbox("Probability of class", [str(c) for c in bundle.class_names],
                                               key=f"{key_prefix}_pclass", default=str(bundle.class_names[-1]))
        with d3:
            show_contours = p_checkbox("Contour lines", key=f"{key_prefix}_contours", default=True)
        with d4:
            mark_mis = p_checkbox("Mark misclassified test points", key=f"{key_prefix}_mis", default=True)
        reset = st.button("Reset zoom / pan", key=f"{key_prefix}_reset2d")

    X_train = bundle.X_train
    X_test = bundle.X_test
    y_train, y_test = bundle.y_train, bundle.y_test
    cls_colors = v2.class_color_map([str(c) for c in bundle.class_names])

    if is_clf and view in ("Decision regions", "Probability heatmap", "Prediction confidence"):
        mode = {"Decision regions": "regions", "Probability heatmap": "probability",
                "Prediction confidence": "confidence"}[view]
        proba_class = 1
        if mode == "probability" and proba_class_name is not None:
            proba_class = [str(c) for c in bundle.class_names].index(proba_class_name)
        X_use_tr = X_train if show_train else X_train[:0]
        y_use_tr = y_train if show_train else y_train[:0]
        if bundle.proba_test is None:
            callout("This estimator does not expose probabilities, so only the decision-region view "
                    "is available.", "info")
            return
        fig = v2.decision_slice_2d(
            bundle.predictor.predict, X_use_tr, y_use_tr, X_test, y_test,
            x_idx=x_idx, y_idx=y_idx, feature_names=fn, class_names=[str(c) for c in bundle.class_names],
            mode=mode, proba_fn=bundle.predictor.predict_proba, proba_class=proba_class,
            n_grid=int(n_grid), point_size=point_size, opacity=cfg_opacity,
            point_opacity=point_opacity, colorscale=colorscale, show_contours=show_contours,
            title=f"{view} · {fn[x_idx]} vs {fn[y_idx]}", height=580,
        )
        # Mark misclassified test observations (real prediction vs actual).
        if mark_mis and len(y_test):
            wrong = bundle.y_pred_test != y_test
            if wrong.any():
                fig.add_trace(go.Scatter(
                    x=X_test[wrong, x_idx], y=X_test[wrong, y_idx], mode="markers",
                    name=f"Misclassified test ({int(wrong.sum())})",
                    marker=dict(size=point_size * 2.0, color="rgba(0,0,0,0)", symbol="circle-open",
                                line=dict(width=2.2, color="#dc2626")),
                    hovertemplate="Misclassified test point<extra></extra>",
                ))
        ref = np.median(np.vstack([X_train, X_test]), axis=0)
        _ref_note(bundle, [x_idx, y_idx], ref)
        render_chart(fig, key=f"{key_prefix}_2d_{view}_{x_idx}_{y_idx}")
        return

    if is_clf and view == "Data only":
        df = pd.concat([_label_df(bundle, X_test, y_test),
                        _label_df(bundle, X_train, y_train) if show_train else pd.DataFrame()],
                       ignore_index=True)
        with st.expander("Axis selection", expanded=False):
            x_idx, y_idx = _feature_pair_controls(key_prefix, fn, f"{key_prefix}_do")
        fig, _ = v2.scatter_2d(
            df, fn[x_idx], fn[y_idx], target_col="Class", color_type="class",
            point_size=point_size, opacity=point_opacity, title="2D data space (test + train)",
            height=560, colors=[v2.PALETTE[int(c) % len(v2.PALETTE)] for c in range(len(bundle.class_names))],
        )
        fig.for_each_trace(lambda t: t.update(name=t.name.replace("Class ", "")))
        render_chart(fig, key=f"{key_prefix}_2d_data_{x_idx}_{y_idx}")
        return

    # ---------------- Regression 2D views ----------------
    if view == "Actual vs predicted":
        c1, c2 = st.columns(2)
        with c1:
            fig = scatter_actual_predicted(y_test, bundle.y_pred_test, "Test set: actual vs predicted")
            render_chart(fig, key=f"{key_prefix}_ap_test")
        with c2:
            if show_train:
                fig = scatter_actual_predicted(y_train, bundle.y_pred_train,
                                               "Training set: actual vs predicted")
                render_chart(fig, key=f"{key_prefix}_ap_train")
        st.caption("Points on the dashed line are perfect predictions. Vertical distance from the line "
                   "is the prediction error (residual).")
        return

    if view == "Residual plot":
        fig = residual_plot(y_test, bundle.y_pred_test, "Test set residuals")
        render_chart(fig, key=f"{key_prefix}_resid")
        st.caption("A good fit shows residuals scattered randomly around zero with no funnel or curve.")
        return

    if view == "Residual distribution":
        c1, c2 = st.columns(2)
        with c1:
            render_chart(residual_histogram(y_test, bundle.y_pred_test, "Test residuals"),
                         key=f"{key_prefix}_rhist")
        with c2:
            if show_train:
                render_chart(residual_histogram(y_train, bundle.y_pred_train, "Training residuals"),
                             key=f"{key_prefix}_rhist_tr")
        st.caption("Residuals should be roughly bell-shaped around 0. A long tail or second peak hints at "
                   "outliers, a missing feature or a non-linear relationship.")
        return

    # Feature vs target (model response along one feature) and data-only
    if view == "Feature vs target (model response)":
        x_idx = fn.index(p_selectbox("Feature", fn, key=f"{key_prefix}_fx", default=fn[0]))
        X_all = np.vstack([X_train, X_test]) if show_train else X_test
        ref = np.median(np.vstack([X_train, X_test]), axis=0)
        xs = np.linspace(X_all[:, x_idx].min(), X_all[:, x_idx].max(), 160)
        grid = np.tile(ref, (len(xs), 1))
        grid[:, x_idx] = xs
        ys = np.asarray(bundle.predictor.predict(grid), dtype=float)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=X_test[:, x_idx], y=y_test, mode="markers", name="Test observations",
                                 marker=dict(size=point_size, color=v2.PALETTE[1], opacity=point_opacity)))
        if show_train:
            fig.add_trace(go.Scatter(x=X_train[:, x_idx], y=y_train, mode="markers",
                                     name="Training observations",
                                     marker=dict(size=point_size, color=v2.PALETTE[0],
                                                 opacity=min(point_opacity, 0.6))))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Model response (other features at median)",
                                 line=dict(color="#111827", width=3)))
        fig.update_layout(title=f"Model response along {fn[x_idx]}", xaxis_title=fn[x_idx],
                          yaxis_title=bundle.extras.get("target", "target"), height=520)
        _ref_note(bundle, [x_idx], ref)
        render_chart(fig, key=f"{key_prefix}_resp_{x_idx}")
        return

    # Data only (regression)
    x_idx = fn.index(p_selectbox("X-axis feature", fn, key=f"{key_prefix}_x", default=fn[0]))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=X_test[:, x_idx], y=y_test, mode="markers", name="Test",
                             marker=dict(size=point_size, color=v2.PALETTE[1], opacity=point_opacity)))
    if show_train:
        fig.add_trace(go.Scatter(x=X_train[:, x_idx], y=y_train, mode="markers", name="Training",
                                 marker=dict(size=point_size, color=v2.PALETTE[0], opacity=0.6)))
    fig.update_layout(title=f"{fn[x_idx]} vs target", xaxis_title=fn[x_idx],
                      yaxis_title=bundle.extras.get("target", "target"), height=500)
    render_chart(fig, key=f"{key_prefix}_2d_data_{x_idx}")


# ---------------------------------------------------------------------------
# Studio: 3D tab
# ---------------------------------------------------------------------------

def _triple_controls(key_prefix: str, fn: Sequence[str]) -> tuple[int, int, int]:
    n = len(fn)
    c1, c2, c3 = st.columns(3)
    with c1:
        x = p_selectbox("X-axis feature", list(fn), key=f"{key_prefix}_x", default=fn[0])
    with c2:
        y = p_selectbox("Y-axis feature", list(fn), key=f"{key_prefix}_y", default=fn[1 % n])
    with c3:
        z = p_selectbox("Z-axis feature", list(fn), key=f"{key_prefix}_z", default=fn[2 % n])
    return list(fn).index(x), list(fn).index(y), list(fn).index(z)


def studio_3d(bundle: ModelBundle, key_prefix: str) -> None:
    fn = bundle.feature_names
    d = bundle.n_features
    is_clf = bundle.task == "Classification"
    if d < 2:
        st.info("3D views need at least two features. Pick more features in the Dataset Explorer.")
        return
    views = (["Prediction regions", "Probability surface & decision boundary", "Confidence slices",
              "Data only"] if is_clf else
             ["Regression surface + errors", "Regression surface", "Data only"])
    c1, c2, c3, c4 = st.columns([1.5, 1, 1, 1])
    with c1:
        view = p_selectbox("3D view", views, key=f"{key_prefix}_view", default=views[0])
    with c2:
        pass
    with st.expander("3D display options", expanded=False):
        o1, o2, o3, o4, o5 = st.columns(5)
        with o1:
            n_grid = p_slider("Grid resolution (per axis)", 8, 40, key=f"{key_prefix}_grid", default=20)
        with o2:
            plane_opacity = p_slider("Surface opacity", 0.1, 1.0, key=f"{key_prefix}_op", default=0.55,
                                     step=0.05)
        with o3:
            point_opacity = p_slider("Point opacity", 0.1, 1.0, key=f"{key_prefix}_pop", default=0.9,
                                     step=0.05)
        with o4:
            point_size = p_slider("Point size", 1.5, 8.0, key=f"{key_prefix}_pt", default=4.0, step=0.5)
        with o5:
            colorscale = p_selectbox("Color scale", COLORSCALES, key=f"{key_prefix}_cs", default="Viridis")
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            show_train = p_checkbox("Show training points", key=f"{key_prefix}_train", default=True)
        with e2:
            show_centroids = p_checkbox("Class centroids", key=f"{key_prefix}_cent", default=False)
        with e3:
            pclass_name = p_selectbox("Probability of class", [str(c) for c in bundle.class_names],
                                      key=f"{key_prefix}_pclass",
                                      default=str(bundle.class_names[-1])) if is_clf else None
        with e4:
            reset = st.button("Reset camera", key=f"{key_prefix}_reset3d")
            if reset:
                st.session_state[f"{key_prefix}_cam_n"] = st.session_state.get(f"{key_prefix}_cam_n", 0) + 1
    cam_n = st.session_state.get(f"{key_prefix}_cam_n", 0)

    X_test_use = bundle.X_test
    X_train_use = bundle.X_train if show_train else bundle.X_train[:0]
    y_train_use = bundle.y_train if show_train else bundle.y_train[:0]

    if is_clf:
        if view == "Data only" or bundle.proba_test is None and view != "Prediction regions":
            x_idx, y_idx, z_idx = _triple_controls(key_prefix, fn)
            df = pd.concat([_label_df(bundle, X_test_use, bundle.y_test),
                            _label_df(bundle, X_train_use, y_train_use) if show_train else pd.DataFrame()],
                           ignore_index=True)
            fig = v3.scatter_3d(
                df, fn[x_idx], fn[y_idx], fn[z_idx], target_col="Class", color_type="class",
                point_size=point_size + 1.5, opacity=point_opacity,
                title=f"3D feature space · {fn[x_idx]}, {fn[y_idx]}, {fn[z_idx]}", height=680,
            )
            fig.for_each_trace(lambda t: t.update(name=t.name.replace("Class ", "")))
            render_chart(fig, key=f"{key_prefix}_3d_data_{x_idx}_{y_idx}_{z_idx}_{cam_n}")
            st.caption("Drag to rotate · scroll to zoom · right-drag / shift-drag to pan · hover a point "
                       "for its feature values. All points are real observations coloured by their class.")
            return
        if bundle.proba_test is None and view == "Prediction regions":
            pass  # decision regions only need predict
        elif view != "Prediction regions" and bundle.proba_test is None:
            st.info("This estimator does not provide class probabilities.")
            return
        c1, c2, c3 = st.columns([1.5, 1, 1])
        with c1:
            x_idx, y_idx, z_idx = _triple_controls(key_prefix, fn)
        mode = {"Prediction regions": "regions", "Probability surface & decision boundary": "probability",
                "Confidence slices": "confidence"}[view]
        if mode == "regions":
            fig = v3.prediction_regions_3d(
                bundle.predictor.predict, X_train_use, y_train_use, X_test_use, bundle.y_test,
                feature_names=fn, dims=(x_idx, y_idx, z_idx),
                class_names=[str(c) for c in bundle.class_names], mode="regions",
                n_grid=int(n_grid), point_size=point_size, point_opacity=point_opacity,
                plane_opacity=plane_opacity, show_centroids=show_centroids,
                title=f"3D prediction regions · {fn[x_idx]}, {fn[y_idx]}, {fn[z_idx]}", height=680,
            )
        else:
            proba_class = [str(c) for c in bundle.class_names].index(pclass_name) if pclass_name else 1
            fig = v3.prediction_regions_3d(
                bundle.predictor.predict, X_train_use, y_train_use, X_test_use, bundle.y_test,
                feature_names=fn, dims=(x_idx, y_idx, z_idx),
                class_names=[str(c) for c in bundle.class_names], mode=mode,
                proba_fn=bundle.predictor.predict_proba, proba_class=proba_class,
                n_grid=int(n_grid), point_size=point_size, point_opacity=point_opacity,
                plane_opacity=plane_opacity, show_centroids=show_centroids,
                colorscale=colorscale,
                title=f"3D {view.lower()} · {fn[x_idx]}, {fn[y_idx]}, {fn[z_idx]}", height=680,
            )
        ref = np.median(np.vstack([bundle.X_train, bundle.X_test]), axis=0)
        _ref_note(bundle, [x_idx, y_idx, z_idx], ref)
        st.caption("The semi-transparent planes are the model's real predictions evaluated on a 3D grid "
                   "through the reference point; with probability mode the grey isosurface is the "
                   "learned decision boundary P(class) = 0.5 (binary).")
        render_chart(fig, key=f"{key_prefix}_3d_{mode}_{x_idx}_{y_idx}_{z_idx}_{cam_n}")
        return

    # ---------------- Regression 3D ----------------
    if view == "Data only":
        x_idx, y_idx, z_idx = _triple_controls(key_prefix, fn)
        df = _label_df(bundle, bundle.X_test, bundle.y_test)
        fig = v3.scatter_3d(
            df, fn[x_idx], fn[y_idx], "Class", color_type="continuous", color_col="Class",
            colorscale=colorscale, point_size=point_size + 1.5, opacity=point_opacity,
            title=f"3D feature–target space · {fn[x_idx]}, {fn[y_idx]}, target", height=680,
        )
        render_chart(fig, key=f"{key_prefix}_3d_data_{x_idx}_{y_idx}_{z_idx}_{cam_n}")
        return
    c1, c2, c3 = st.columns([1.5, 1, 1])
    with c1:
        x_idx = fn.index(p_selectbox("Surface X feature", fn, key=f"{key_prefix}_x", default=fn[0]))
        y_idx = fn.index(p_selectbox("Surface Y feature", fn, key=f"{key_prefix}_y",
                                     default=fn[1] if d > 1 else fn[0]))
    idx = np.arange(len(bundle.y_test))
    X_plot = bundle.X_test[idx]
    y_pred_full = bundle.y_pred_test[idx]
    fig = v3.regression_surface_3d(
        bundle.predictor.predict, X_plot, bundle.y_test, fn, dims=(x_idx, y_idx),
        y_pred=y_pred_full, n_grid=28, surface_opacity=plane_opacity, colorscale=colorscale,
        show_errors=(view == "Regression surface + errors"), max_error_lines=80,
        title=f"3D regression surface · {fn[x_idx]} × {fn[y_idx]} → {bundle.extras.get('target', 'target')}",
        height=680,
    )
    ref = np.median(np.vstack([bundle.X_train, bundle.X_test]), axis=0)
    _ref_note(bundle, [x_idx, y_idx], ref)
    st.caption("The surface is the model's prediction while the two chosen features vary (other features "
               "at the training median). Red vertical stems connect each test observation to the model's "
               "actual full-feature prediction — their length is that observation's error.")
    render_chart(fig, key=f"{key_prefix}_3d_{view[:6]}_{x_idx}_{y_idx}_{cam_n}")


# ---------------------------------------------------------------------------
# Unified results section
# ---------------------------------------------------------------------------

def render_results(
    bundle: ModelBundle,
    key_prefix: str,
    extra_tabs: Optional[Sequence[tuple[str, Callable[[], None]]]] = None,
    metrics_cards: bool = True,
    show_metric_note: bool = True,
) -> None:
    """Metrics + Visualization Studio (2D / 3D) + page-specific extra tabs."""
    if metrics_cards:
        if bundle.task == "Classification":
            classification_metric_cards(bundle)
        else:
            regression_metric_cards(bundle)
    if show_metric_note:
        if bundle.task == "Classification":
            avg = "binary" if len(bundle.class_names) == 2 else "weighted"
            st.caption(
                f"Test set: {len(bundle.y_test)} observations · trained on {len(bundle.y_train)} · "
                f"{bundle.n_features} feature(s) · precision/recall/F1 averaged ({avg}) · "
                f"fit {bundle.fit_time * 1000:.1f} ms."
            )
        else:
            st.caption(
                f"Test set: {len(bundle.y_test)} observations · trained on {len(bundle.y_train)} · "
                f"{bundle.n_features} feature(s) · fit {bundle.fit_time * 1000:.1f} ms."
            )

    tab_labels = ["🎛️ 2D Visualization Studio", "🧊 3D Visualization Studio"]
    extra_tabs = list(extra_tabs or [])
    tab_labels += [label for label, _ in extra_tabs]
    tabs = st.tabs(tab_labels)
    with tabs[0]:
        studio_2d(bundle, f"{key_prefix}_s2")
    with tabs[1]:
        studio_3d(bundle, f"{key_prefix}_s3")
    for i, (_, fn) in enumerate(extra_tabs):
        with tabs[2 + i]:
            fn()


def standard_diagnostics(bundle: ModelBundle, key_prefix: str,
                         include: Sequence[str] = ("importance", "confusion", "roc", "learning")) -> list:
    """Ready-made extra tabs shared by most classification/regression pages."""
    tabs: list[tuple[str, Callable[[], None]]] = []
    if bundle.task == "Classification":
        if "confusion" in include:
            tabs.append(("🔢 Confusion matrix", lambda: diagnostic_confusion(bundle, key_prefix)))
        if "roc" in include:
            tabs.append(("📈 ROC & PR curves", lambda: diagnostic_roc_pr(bundle, key_prefix)))
    if "importance" in include:
        tabs.append(("⭐ Feature importance", lambda: diagnostic_importance(bundle)))
    if "learning" in include:
        tabs.append(("📚 Learning curve", lambda: _learning_curve_tab(bundle, key_prefix)))
    return tabs


def _learning_curve_tab(bundle: ModelBundle, key_prefix: str) -> None:
    fig = learning_curve_figure(bundle, key_prefix)
    if fig is not None:
        render_chart(fig, key=f"{key_prefix}_lc")
        st.caption("Each point re-fits the model on increasing subsets of the training data and scores it "
                   "on the held-out folds. A large gap between the curves means overfitting (high variance); "
                   "both curves low means underfitting (high bias).")
