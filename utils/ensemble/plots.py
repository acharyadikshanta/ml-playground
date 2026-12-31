"""Plotly figure builders for ensemble mechanisms and diagnostics.

Every function here is a pure data -> ``go.Figure`` transformation.  The
figures are built from arrays/tables computed by
:mod:`utils.ensemble.analysis`; nothing in this module invents results.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils import visualization_2d as v2

PALETTE = list(v2.PALETTE)


def _axis_title(name: str) -> str:
    return str(name).replace("_", " ")


# ---------------------------------------------------------------------------
# Generic score / bar / heatmap figures
# ---------------------------------------------------------------------------

def horizontal_scores_figure(
    labels: Sequence,
    values: Sequence,
    title: str,
    x_title: str,
    color: str = PALETTE[0],
    vline: Optional[float] = None,
    vline_text: str = "",
    height: Optional[int] = None,
    text_fmt: str = ".3f",
) -> go.Figure:
    labels = [str(x) for x in labels]
    vals = np.asarray(values, dtype=float)
    order = np.argsort(np.nan_to_num(vals, nan=-1e9))
    fig = go.Figure(go.Bar(
        x=vals[order], y=np.asarray(labels)[order], orientation="h",
        marker_color=color, text=[f"{v:{text_fmt}}" for v in vals[order]],
        textposition="outside", cliponaxis=False,
    ))
    if vline is not None and np.isfinite(vline):
        fig.add_vline(x=float(vline), line_color="#16a34a", line_width=2.5, line_dash="dash",
                      annotation_text=vline_text or f"{vline:.3f}", annotation_position="top right")
    fig.update_layout(
        title=title, xaxis_title=x_title, yaxis_title="", height=height or max(300, 30 * len(labels) + 130),
        margin=dict(l=10, r=40, t=60, b=45),
    )
    return fig


def grouped_score_figure(
    labels: Sequence,
    series: dict[str, Sequence],
    title: str,
    y_title: str,
    height: int = 400,
    text_fmt: str = ".3f",
) -> go.Figure:
    """Grouped vertical bars, e.g. train vs test score for several models."""
    labels = [str(x) for x in labels]
    fig = go.Figure()
    for i, (name, vals) in enumerate(series.items()):
        vals = [None if (v is None or not np.isfinite(v)) else float(v) for v in vals]
        fig.add_trace(go.Bar(
            x=labels, y=vals, name=str(name), marker_color=PALETTE[i % len(PALETTE)],
            text=[f"{v:{text_fmt}}" if v is not None else "" for v in vals],
            textposition="outside", cliponaxis=False,
        ))
    fig.update_layout(
        title=title, xaxis_title="", yaxis_title=y_title, barmode="group", height=height,
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"),
        margin=dict(t=80, b=60),
    )
    return fig


def heatmap_figure(
    matrix: np.ndarray,
    x: Sequence,
    y: Sequence,
    title: str,
    colorbar_title: str,
    colorscale: str = "Viridis",
    text: Optional[np.ndarray] = None,
    height: int = 440,
    x_title: str = "",
    y_title: str = "",
    zmin: Optional[float] = None,
    zmax: Optional[float] = None,
) -> go.Figure:
    mat = np.asarray(matrix, dtype=float)
    kwargs = dict(
        z=mat, x=[str(v) for v in x], y=[str(v) for v in y], colorscale=colorscale,
        colorbar=dict(title=colorbar_title), zmin=zmin, zmax=zmax,
        hovertemplate="%{y} · %{x}<br>value: %{z:.4f}<extra></extra>",
    )
    if text is not None:
        kwargs.update(text=np.asarray(text), texttemplate="%{text}")
    fig = go.Figure(go.Heatmap(**kwargs))
    fig.update_layout(
        title=title, xaxis_title=x_title, yaxis_title=y_title, height=height,
        yaxis=dict(autorange="reversed"), margin=dict(t=70, b=50, l=80, r=30),
    )
    return fig


def confusion_heatmap_figure(cm: np.ndarray, class_names: Sequence, title: str = "Confusion matrix",
                             normalise: bool = False, height: int = 420) -> go.Figure:
    cm = np.asarray(cm)
    z = cm.astype(float)
    if normalise:
        z = z / np.clip(z.sum(axis=1, keepdims=True), 1, None)
    text = np.round(z, 2) if normalise else cm
    names = [str(c) for c in class_names]
    fig = go.Figure(go.Heatmap(
        z=z, x=names, y=names, colorscale="Blues", text=text, texttemplate="%{text}",
        colorbar=dict(title="Proportion" if normalise else "Count"), xgap=3, ygap=3,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Value: %{z}<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title="Predicted class", yaxis_title="Actual class",
                      height=height, yaxis=dict(autorange="reversed"))
    return fig


# ---------------------------------------------------------------------------
# Voting / averaging mechanics
# ---------------------------------------------------------------------------

def voting_breakdown_figure(
    model_names: Sequence[str],
    contributions: np.ndarray,
    ensemble_scores: np.ndarray,
    class_names: Sequence[str],
    title: str,
    x_title: str,
    ensemble_label: str = "ENSEMBLE",
) -> go.Figure:
    """Contribution of each base model per class, plus the aggregate row.

    ``contributions`` has shape (n_models, n_classes).  For hard voting it
    contains 0/1 votes; for soft/weighted voting it contains weighted
    probabilities.  ``ensemble_scores`` is the normalised class score.
    """
    C = np.asarray(contributions, dtype=float)
    E = np.asarray(ensemble_scores, dtype=float).ravel()
    names = [str(n) for n in model_names] + [str(ensemble_label)]
    M = np.vstack([C, E[None, :]])
    fig = go.Figure()
    for k, cname in enumerate(class_names):
        fig.add_trace(go.Bar(
            y=names, x=M[:, k], orientation="h", name=f"Class {cname}",
            marker_color=PALETTE[k % len(PALETTE)],
            hovertemplate="%{y}<br>Class " + str(cname) + ": %{x:.4f}<extra></extra>",
        ))
    fig.update_layout(
        title=title, xaxis_title=x_title, yaxis_title="", barmode="group", height=max(360, 34 * len(names) + 150),
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"),
        margin=dict(l=140, r=30, t=80, b=50), yaxis=dict(autorange="reversed"),
    )
    return fig


def vote_count_figure(vote_counts: np.ndarray, class_names: Sequence[str], title: str,
                      winner_idx: Optional[int] = None) -> go.Figure:
    counts = np.asarray(vote_counts, dtype=float).ravel()
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(counts))]
    if winner_idx is not None:
        colors = ["#16a34a" if i == int(winner_idx) else "#94a3b8" for i in range(len(counts))]
    fig = go.Figure(go.Bar(
        x=[str(c) for c in class_names], y=counts, marker_color=colors,
        text=[f"{int(round(v))}" for v in counts], textposition="outside", cliponaxis=False,
    ))
    fig.update_layout(title=title, xaxis_title="Class", yaxis_title="Votes / score", height=340,
                      showlegend=False, margin=dict(t=60, b=45))
    return fig


# ---------------------------------------------------------------------------
# Learning curves and staged boosting curves
# ---------------------------------------------------------------------------

def learning_curve_figure(df: pd.DataFrame, metric_label: str, title: str = "Learning curve") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Training rows"], y=df["Train score"], mode="lines+markers",
                             name="Train score", line=dict(color=PALETTE[0], width=3)))
    fig.add_trace(go.Scatter(x=df["Training rows"], y=df["Test score"], mode="lines+markers",
                             name="Test score (held-out split)", line=dict(color=PALETTE[1], width=3)))
    fig.update_layout(
        title=title, xaxis_title="Training examples used", yaxis_title=metric_label, height=420,
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"),
    )
    return fig


def staged_curves_figure(df: pd.DataFrame, columns: Sequence[str], title: str, y_title: str,
                         x_title: str = "Boosting round") -> go.Figure:
    fig = go.Figure()
    for i, col in enumerate(columns):
        if col not in df.columns:
            continue
        fig.add_trace(go.Scatter(
            x=df["Round"], y=df[col], mode="lines+markers", name=col,
            line=dict(color=PALETTE[i % len(PALETTE)], width=2.5,
                      dash="solid" if col.startswith("Train") else "dash"),
            marker=dict(size=5),
        ))
    fig.update_layout(
        title=title, xaxis_title=x_title, yaxis_title=y_title, height=400,
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"),
    )
    return fig


def adaboost_weight_figure(alphas: np.ndarray, errors: np.ndarray) -> go.Figure:
    alphas = np.asarray(alphas, dtype=float)
    errors = np.asarray(errors, dtype=float)
    rounds = np.arange(1, len(alphas) + 1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=rounds, y=alphas, name="Learner weight α", marker_color=PALETTE[0],
                         opacity=0.75), secondary_y=False)
    fig.add_trace(go.Scatter(x=rounds, y=errors, mode="lines+markers", name="Weighted training error",
                             line=dict(color=PALETTE[1], width=2.5), marker=dict(size=5)), secondary_y=True)
    fig.update_layout(
        title="AdaBoost: learner weight and weighted error per round",
        xaxis_title="Boosting round", height=420,
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"),
    )
    fig.update_yaxes(title_text="Learner weight α", secondary_y=False)
    fig.update_yaxes(title_text="Weighted error", secondary_y=True)
    return fig


def weight_history_figure(history: np.ndarray, max_rows: int = 80) -> go.Figure:
    """Sample-weight evolution (round × training row); rows are down-sampled."""
    H = np.asarray(history, dtype=float)
    if H.ndim != 2 or H.size == 0:
        return go.Figure()
    n_rows = H.shape[1]
    if n_rows > max_rows:
        idx = np.linspace(0, n_rows - 1, max_rows).astype(int)
        H = H[:, idx]
    rounds = [f"t={i}" for i in range(H.shape[0])]
    rows = [f"row {i + 1}" for i in range(H.shape[1])]
    fig = go.Figure(go.Heatmap(
        z=H.T, x=rounds, y=rows, colorscale="Magma", colorbar=dict(title="Weight"),
        hovertemplate="%{y} · %{x}<br>weight: %{z:.5f}<extra></extra>",
    ))
    fig.update_layout(
        title="Sample weights after each reweighting step (bright = harder rows)",
        xaxis_title="Iteration (t=0 is uniform)", yaxis_title="Training row",
        height=460, yaxis=dict(autorange="reversed"),
    )
    return fig


# ---------------------------------------------------------------------------
# Neural ensembles (snapshots & deep ensembles)
# ---------------------------------------------------------------------------

def snapshot_schedule_figure(lr_history: Sequence[float], loss_history: Sequence[float],
                             cycle_boundaries: Sequence[int]) -> go.Figure:
    lr = np.asarray(lr_history, dtype=float)
    loss = np.asarray(loss_history, dtype=float)
    steps = np.arange(1, len(lr) + 1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=steps, y=lr, mode="lines", name="Learning rate (cosine cycle)",
                             line=dict(color=PALETTE[0], width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(x=steps, y=loss, mode="lines", name="Training loss",
                             line=dict(color=PALETTE[1], width=2.5)), secondary_y=True)
    for k, b in enumerate(cycle_boundaries):
        fig.add_vline(x=int(b), line_dash="dash", line_color="#16a34a", opacity=0.65,
                      annotation_text=f"snapshot {k + 1}" if k < 8 else "", annotation_position="top")
    fig.update_layout(
        title="Snapshot Ensemble: cosine learning-rate cycles and loss",
        xaxis_title="Epoch", height=420,
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"),
    )
    fig.update_yaxes(title_text="Learning rate", secondary_y=False)
    fig.update_yaxes(title_text="Training loss", secondary_y=True)
    return fig


def histogram_figure(values: Sequence[float], title: str, x_title: str, bins: int = 25,
                     vline: Optional[float] = None, vline_text: str = "",
                     color: str = PALETTE[0]) -> go.Figure:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    fig = go.Figure(go.Histogram(x=vals, nbinsx=int(bins), marker_color=color, opacity=0.85))
    if vline is not None and np.isfinite(vline):
        fig.add_vline(x=float(vline), line_color="#dc2626", line_width=2, line_dash="dash",
                      annotation_text=vline_text, annotation_position="top right")
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title="Count", height=380,
                      showlegend=False)
    return fig


def uncertainty_scatter_figure(prediction: Sequence[float], uncertainty: Sequence[float],
                               correct: Optional[Sequence[bool]], title: str,
                               x_title: str, y_title: str, class_names: Optional[Sequence[str]] = None) -> go.Figure:
    pred = np.asarray(prediction, dtype=float)
    unc = np.asarray(uncertainty, dtype=float)
    fig = go.Figure()
    if correct is not None:
        correct = np.asarray(correct, dtype=bool)
        for flag, label, color in ((True, "Correct prediction", "#16a34a"), (False, "Incorrect prediction", "#dc2626")):
            m = correct == flag
            if m.any():
                fig.add_trace(go.Scatter(
                    x=pred[m], y=unc[m], mode="markers", name=label,
                    marker=dict(size=7, color=color, opacity=0.75, line=dict(width=0.5, color="white")),
                ))
    else:
        fig.add_trace(go.Scatter(
            x=pred, y=unc, mode="markers", name="Test observation",
            marker=dict(size=7, color=PALETTE[0], opacity=0.75, line=dict(width=0.5, color="white")),
        ))
    fig.update_layout(
        title=title, xaxis_title=x_title, yaxis_title=y_title, height=420,
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"),
    )
    return fig


# ---------------------------------------------------------------------------
# Comparison dashboard
# ---------------------------------------------------------------------------

def comparison_bar_figure(df: pd.DataFrame, label_col: str, value_col: str, title: str,
                          value_title: str, color_by_sign: bool = False) -> go.Figure:
    d = df.dropna(subset=[value_col]).sort_values(value_col, ascending=True)
    if color_by_sign:
        colors = ["#16a34a" if v >= 0 else "#dc2626" for v in d[value_col]]
    else:
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(d))]
    fig = go.Figure(go.Bar(
        x=d[value_col], y=d[label_col], orientation="h", marker_color=colors,
        text=[f"{v:.3f}" for v in d[value_col]], textposition="outside", cliponaxis=False,
    ))
    fig.update_layout(title=title, xaxis_title=value_title, yaxis_title="",
                      height=max(330, 30 * len(d) + 130), margin=dict(l=150, r=40, t=60, b=45))
    return fig


def train_test_scatter_figure(df: pd.DataFrame, label_col: str, train_col: str, test_col: str,
                              title: str, train_title: str, test_title: str) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=df[train_col], y=df[test_col], mode="markers+text", text=df[label_col],
        textposition="top center", textfont=dict(size=9),
        marker=dict(size=9, color=PALETTE[0], opacity=0.8, line=dict(width=0.6, color="white")),
        hovertemplate="%{text}<br>" + train_title + ": %{x:.3f}<br>" + test_title + ": %{y:.3f}<extra></extra>",
    ))
    lo = float(np.nanmin([df[train_col].min(), df[test_col].min()]))
    hi = float(np.nanmax([df[train_col].max(), df[test_col].max()]))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Train = Test",
                             line=dict(color="#94a3b8", dash="dash")))
    fig.update_layout(title=title, xaxis_title=train_title, yaxis_title=test_title, height=440,
                      showlegend=False)
    return fig


def timing_bar_figure(labels: Sequence[str], fit_times: Sequence[float], predict_times: Sequence[float],
                      title: str = "Training and prediction time") -> go.Figure:
    fit = np.asarray(fit_times, dtype=float) * 1000.0
    pred = np.asarray(predict_times, dtype=float) * 1000.0
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[str(x) for x in labels], y=fit, name="Fit time (ms)", marker_color=PALETTE[0]))
    fig.add_trace(go.Bar(x=[str(x) for x in labels], y=pred, name="Predict time (ms)",
                         marker_color=PALETTE[1]))
    fig.update_layout(title=title, xaxis_title="", yaxis_title="Milliseconds", barmode="group",
                      height=max(380, 40 * len(labels) + 150),
                      legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"))
    return fig
