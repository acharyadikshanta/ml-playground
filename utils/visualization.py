"""Shared visualization utilities for the ML Playground.

All functions return Plotly figure objects so they render consistently and
interactively across pages. Colors are chosen to work in both light and dark
Streamlit themes.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# A brand-neutral, colorblind-friendly palette that works in light and dark.
PALETTE = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
    "#bcbd22",  # olive
    "#17becf",  # cyan
]

TEMPLATE = "plotly_white"


def _base_layout(title: str, height: int = 500, width: Optional[int] = None) -> go.Layout:
    return go.Layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        template=TEMPLATE,
        height=height,
        width=width,
        legend=dict(title=None, orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
        margin=dict(l=60, r=20, t=80, b=60),
    )


# ---------------------------------------------------------------------------
# Scatter / regression visualizations
# ---------------------------------------------------------------------------

def scatter_regression_1d(
    x: np.ndarray,
    y: np.ndarray,
    y_pred: np.ndarray,
    x_line: Optional[np.ndarray] = None,
    y_line: Optional[np.ndarray] = None,
    residuals: bool = False,
    title: str = "Linear Regression Fit",
    height: int = 500,
) -> go.Figure:
    """1D scatter with fitted regression line and optional residual lines."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers", name="Actual",
        marker=dict(color=PALETTE[0], size=8, opacity=0.8),
    ))

    if residuals and x_line is not None and y_line is not None:
        for xi, yi, pi in zip(x_line, y_line, y_pred if len(y_pred) == len(x_line) else y_line):
            fig.add_trace(go.Scatter(
                x=[xi, xi], y=[yi, pi],
                mode="lines", line=dict(color=PALETTE[3], width=1, dash="dot"),
                hoverinfo="skip", showlegend=False,
            ))

    if x_line is not None and y_line is not None:
        fig.add_trace(go.Scatter(
            x=x_line, y=y_line, mode="lines", name="Fitted line",
            line=dict(color=PALETTE[3], width=3),
        ))

    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="Feature")
    fig.update_yaxes(title_text="Target")
    return fig


def scatter_with_predictions(
    y: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Actual vs Predicted",
    height: int = 500,
) -> go.Figure:
    """Scatter of actual vs predicted values with a perfect-prediction diagonal."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y, y=y_pred, mode="markers", name="Predictions",
        marker=dict(color=PALETTE[0], size=8, opacity=0.7),
    ))

    lo = float(min(np.min(y), np.min(y_pred)))
    hi = float(max(np.max(y), np.max(y_pred)))
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
        line=dict(color=PALETTE[3], width=2, dash="dash"),
    ))

    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="Actual")
    fig.update_yaxes(title_text="Predicted")
    return fig


def residual_plot(
    y: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Residual Plot",
    height: int = 450,
) -> go.Figure:
    """Residuals vs predicted values."""
    residuals = y - y_pred
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_pred, y=residuals, mode="markers", name="Residuals",
        marker=dict(color=PALETTE[0], size=8, opacity=0.7),
    ))
    fig.add_trace(go.Scatter(
        x=[np.min(y_pred), np.max(y_pred)], y=[0, 0],
        mode="lines", name="Zero line",
        line=dict(color=PALETTE[3], width=2, dash="dash"),
    ))
    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="Predicted values")
    fig.update_yaxes(title_text="Residuals")
    return fig


# ---------------------------------------------------------------------------
# 3D regression plane
# ---------------------------------------------------------------------------

def regression_plane_3d(
    X: np.ndarray,
    y: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    feature_names: Sequence[str],
    title: str = "3D Regression Plane",
    height: int = 600,
) -> go.Figure:
    """3D scatter of observations plus a fitted regression plane."""
    if X.shape[1] != 2:
        raise ValueError("regression_plane_3d requires exactly 2 features.")

    x0 = np.linspace(X[:, 0].min(), X[:, 0].max(), 30)
    x1 = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
    x0_grid, x1_grid = np.meshgrid(x0, x1)
    y_grid = intercept + coef[0] * x0_grid + coef[1] * x1_grid

    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=X[:, 0], y=X[:, 1], z=y, mode="markers", name="Actual",
        marker=dict(size=5, color=PALETTE[0], opacity=0.8),
    ))

    fig.add_trace(go.Surface(
        x=x0_grid, y=x1_grid, z=y_grid, name="Fitted plane",
        colorscale="Blues", opacity=0.7, showscale=False,
    ))

    fig.update_layout(_base_layout(title, height=height),
                      scene=dict(
                          xaxis_title=feature_names[0],
                          yaxis_title=feature_names[1],
                          zaxis_title="Target",
                      ))
    return fig


# ---------------------------------------------------------------------------
# Decision boundary visualizations (2D)
# ---------------------------------------------------------------------------

def decision_boundary_2d(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str] = ("Feature 1", "Feature 2"),
    title: str = "Decision Boundary",
    height: int = 550,
    n_grid: int = 300,
    cmap: str = "RdBu",
    predict_proba: bool = False,
) -> go.Figure:
    """Plot a 2D decision boundary for a classifier with a predict/predict_proba API."""
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, n_grid),
                         np.linspace(y_min, y_max, n_grid))
    grid = np.c_[xx.ravel(), yy.ravel()]

    if predict_proba and hasattr(model, "predict_proba"):
        Z = model.predict_proba(grid)[:, 1]
        Z = Z.reshape(xx.shape)
        fig = go.Figure()
        fig.add_trace(go.Contour(
            x=np.linspace(x_min, x_max, n_grid),
            y=np.linspace(y_min, y_max, n_grid),
            z=Z, colorscale=cmap, opacity=0.6, showscale=True,
            colorbar=dict(title="Prob. of class 1"),
            contours=dict(start=0, end=1, size=0.05),
            name="Probability",
        ))
    else:
        Z = model.predict(grid)
        Z = Z.reshape(xx.shape)
        fig = go.Figure()
        fig.add_trace(go.Contour(
            x=np.linspace(x_min, x_max, n_grid),
            y=np.linspace(y_min, y_max, n_grid),
            z=Z, colorscale=cmap, opacity=0.5, showscale=False,
            name="Decision regions",
        ))

    # Overlay data points.
    for cls in np.unique(y):
        mask = y == cls
        fig.add_trace(go.Scatter(
            x=X[mask, 0], y=X[mask, 1], mode="markers",
            name=f"Class {cls}",
            marker=dict(size=8, color=PALETTE[int(cls) % len(PALETTE)], opacity=0.85, line=dict(width=1, color="white")),
        ))

    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text=feature_names[0])
    fig.update_yaxes(title_text=feature_names[1])
    return fig


# ---------------------------------------------------------------------------
# Sigmoid curve
# ---------------------------------------------------------------------------

def sigmoid_curve(
    title: str = "Sigmoid Function",
    height: int = 400,
) -> go.Figure:
    """Plot the sigmoid / logistic function."""
    z = np.linspace(-10, 10, 400)
    p = 1.0 / (1.0 + np.exp(-z))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=z, y=p, mode="lines", name="sigmoid(z)",
        line=dict(color=PALETTE[0], width=3),
    ))
    fig.add_trace(go.Scatter(
        x=[0], y=[0.5], mode="markers", name="sigmoid(0)=0.5",
        marker=dict(color=PALETTE[3], size=10),
    ))
    fig.add_trace(go.Scatter(
        x=[-10, 10], y=[0.5, 0.5], mode="lines",
        line=dict(color=PALETTE[7], width=1, dash="dot"), showlegend=False,
    ))
    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="z (linear score)")
    fig.update_yaxes(title_text="σ(z) = probability")
    fig.update_yaxes(range=[-0.05, 1.05])
    return fig


# ---------------------------------------------------------------------------
# Cost function surface (gradient descent)
# ---------------------------------------------------------------------------

def cost_surface_3d(
    w_vals: np.ndarray,
    b_vals: np.ndarray,
    cost_fn,
    w_path: Optional[np.ndarray] = None,
    b_path: Optional[np.ndarray] = None,
    cost_path: Optional[np.ndarray] = None,
    title: str = "Cost Function Surface",
    height: int = 650,
) -> go.Figure:
    """3D cost surface with optional optimization trajectory."""
    W, B = np.meshgrid(w_vals, b_vals)
    Z = np.array([[cost_fn(w, b) for w in w_vals] for b in b_vals])

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=W, y=B, z=Z, colorscale="Viridis", opacity=0.85, showscale=True,
        colorbar=dict(title="Cost J(w,b)"),
        name="Cost surface",
    ))

    if w_path is not None and b_path is not None and cost_path is not None:
        fig.add_trace(go.Scatter3d(
            x=w_path, y=b_path, z=cost_path, mode="lines+markers",
            name="Optimization path",
            line=dict(color=PALETTE[3], width=4),
            marker=dict(size=4, color=PALETTE[3]),
        ))

    fig.update_layout(_base_layout(title, height=height),
                      scene=dict(
                          xaxis_title="Weight w",
                          yaxis_title="Bias b",
                          zaxis_title="Cost J(w,b)",
                      ))
    return fig


def cost_curve(
    iterations: np.ndarray,
    costs: np.ndarray,
    title: str = "Cost vs Iteration",
    height: int = 400,
) -> go.Figure:
    """Plot cost over iterations."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=costs, mode="lines", name="Cost",
        line=dict(color=PALETTE[0], width=3),
    ))
    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="Iteration")
    fig.update_yaxes(title_text="Cost J(w,b)")
    return fig


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def confusion_matrix_plot(
    cm: np.ndarray,
    class_names: Optional[Sequence[str]] = None,
    title: str = "Confusion Matrix",
    height: int = 450,
) -> go.Figure:
    """Plot a confusion matrix as a heatmap."""
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=class_names, y=class_names, colorscale="Blues",
        showscale=True, colorbar=dict(title="Count"),
        text=cm, texttemplate="%{text}",
    ))
    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="Predicted label")
    fig.update_yaxes(title_text="True label")
    return fig


# ---------------------------------------------------------------------------
# ROC curve
# ---------------------------------------------------------------------------

def roc_curve_plot(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    title: str = "ROC Curve",
    height: int = 450,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {auc:.3f})",
        line=dict(color=PALETTE[0], width=3),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random",
        line=dict(color=PALETTE[7], width=2, dash="dash"),
    ))
    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate")
    return fig


# ---------------------------------------------------------------------------
# Precision-recall curve
# ---------------------------------------------------------------------------

def precision_recall_curve_plot(
    precision: np.ndarray,
    recall: np.ndarray,
    ap: float,
    title: str = "Precision-Recall Curve",
    height: int = 450,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recall, y=precision, mode="lines", name=f"PR (AP = {ap:.3f})",
        line=dict(color=PALETTE[2], width=3),
    ))
    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="Recall")
    fig.update_yaxes(title_text="Precision")
    return fig


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def feature_importance_plot(
    importances: np.ndarray,
    feature_names: Sequence[str],
    title: str = "Feature Importance",
    height: int = 450,
) -> go.Figure:
    order = np.argsort(importances)[::-1]
    fig = go.Figure(data=go.Bar(
        x=importances[order],
        y=[feature_names[i] for i in order],
        orientation="h",
        marker_color=PALETTE[0],
    ))
    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="Importance")
    fig.update_yaxes(title_text="Feature", autorange="reversed")
    return fig


# ---------------------------------------------------------------------------
# Training history (loss / accuracy)
# ---------------------------------------------------------------------------

def training_history_plot(
    train_loss: Sequence[float],
    val_loss: Optional[Sequence[float]] = None,
    train_acc: Optional[Sequence[float]] = None,
    val_acc: Optional[Sequence[float]] = None,
    title: str = "Training History",
    height: int = 500,
) -> go.Figure:
    epochs = list(range(1, len(train_loss) + 1))
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Loss", "Accuracy"))

    fig.add_trace(go.Scatter(
        x=epochs, y=train_loss, mode="lines+markers", name="Train loss",
        line=dict(color=PALETTE[0]), showlegend=False,
    ), row=1, col=1)
    if val_loss is not None:
        fig.add_trace(go.Scatter(
            x=epochs, y=val_loss, mode="lines+markers", name="Val loss",
            line=dict(color=PALETTE[3]), showlegend=False,
        ), row=1, col=1)

    if train_acc is not None:
        fig.add_trace(go.Scatter(
            x=epochs, y=train_acc, mode="lines+markers", name="Train acc",
            line=dict(color=PALETTE[2]), showlegend=False,
        ), row=1, col=2)
    if val_acc is not None:
        fig.add_trace(go.Scatter(
            x=epochs, y=val_acc, mode="lines+markers", name="Val acc",
            line=dict(color=PALETTE[1]), showlegend=False,
        ), row=1, col=2)

    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Accuracy", row=1, col=2)
    return fig


# ---------------------------------------------------------------------------
# Distribution / histogram
# ---------------------------------------------------------------------------

def histogram(
    values: np.ndarray,
    title: str = "Distribution",
    x_label: str = "Value",
    nbins: int = 30,
    height: int = 400,
) -> go.Figure:
    fig = go.Figure(data=go.Histogram(
        x=values, nbinsx=nbins, marker_color=PALETTE[0], opacity=0.75,
    ))
    fig.update_layout(_base_layout(title, height=height))
    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(title_text="Count")
    return fig


# ---------------------------------------------------------------------------
# Box plot
# ---------------------------------------------------------------------------

def box_plot(
    df,
    columns: Sequence[str],
    title: str = "Box Plots",
    height: int = 450,
) -> go.Figure:
    fig = go.Figure()
    for col in columns:
        fig.add_trace(go.Box(y=df[col], name=col, marker_color=PALETTE[len(fig.data) % len(PALETTE)]))
    fig.update_layout(_base_layout(title, height=height))
    fig.update_yaxes(title_text="Value")
    return fig
