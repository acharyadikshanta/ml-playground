"""Reusable 2D interactive visualization builders (Plotly).

Every function here returns a ``plotly.graph_objects.Figure`` built from the
actual observations or actual model predictions.  Pages only add controls and
call :func:`utils.ui.render_chart`.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = [
    "#2563eb", "#ea580c", "#16a34a", "#dc2626", "#9333ea",
    "#0891b2", "#ca8a04", "#db2777", "#4b5563", "#65a30d",
    "#7c3aed", "#0d9488",
]
TRAIN_SYMBOLS = ["circle", "circle", "circle", "circle"]
TEST_SYMBOLS = ["diamond", "diamond", "diamond", "diamond"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def class_color_map(classes: Sequence, colors: Optional[Sequence[str]] = None) -> dict:
    colors = colors or PALETTE
    return {str(c): colors[i % len(colors)] for i, c in enumerate(classes)}


def _hover_texts(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    target_col: Optional[str],
    extra_cols: Sequence[str],
    z_col: Optional[str] = None,
) -> list[str]:
    texts = []
    cols = [c for c in [x_col, y_col] + ([z_col] if z_col else []) + list(extra_cols)
            if c and c in df.columns]
    cols = list(dict.fromkeys(cols))
    for _, row in df.iterrows():
        lines = []
        if target_col and target_col in df.columns:
            lines.append(f"<b>{target_col}: {row[target_col]}</b>")
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                lines.append(f"{c}: {v:.3f}")
            else:
                lines.append(f"{c}: {v}")
        texts.append("<br>".join(lines))
    return texts


def _short_name(name: str, max_len: int = 22) -> str:
    return name if len(name) <= max_len else name[: max_len - 1] + "…"


def density_contours_2d(fig: go.Figure, x: np.ndarray, y: np.ndarray, color: str = "#64748b",
                        ncontours: int = 8, width: float = 0.8) -> None:
    """Add Gaussian-density contour lines for a set of 2D points."""
    if len(x) < 8:
        return
    try:
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(np.vstack([x, y]))
        xmin, xmax = np.min(x), np.max(x)
        ymin, ymax = np.min(y), np.max(y)
        pad_x = (xmax - xmin) * 0.08 + 1e-9
        pad_y = (ymax - ymin) * 0.08 + 1e-9
        gx, gy = np.meshgrid(np.linspace(xmin - pad_x, xmax + pad_x, 80),
                             np.linspace(ymin - pad_y, ymax + pad_y, 80))
        dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        fig.add_trace(go.Contour(
            x=gx[0], y=gy[:, 0], z=dens, showscale=False, hoverinfo="skip",
            contours=dict(coloring="lines", showlabels=False, ncontours=ncontours),
            line=dict(color=color, width=width), opacity=0.55,
        ))
    except Exception:
        # Fallback: 2D histogram density contours
        fig.add_trace(go.Histogram2dContour(
            x=x, y=y, showscale=False, hoverinfo="skip", ncontours=ncontours,
            contours=dict(coloring="lines", showlabels=False),
            line=dict(color=color, width=width), opacity=0.55,
        ))


# ---------------------------------------------------------------------------
# Generic 2D data-space scatter
# ---------------------------------------------------------------------------

def scatter_2d(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    target_col: Optional[str] = None,
    color_type: str = "class",          # "class" | "continuous" | "none"
    color_col: Optional[str] = None,
    classes_to_show: Optional[Sequence[str]] = None,
    train_mask: Optional[np.ndarray] = None,
    point_size: float = 8,
    opacity: float = 0.8,
    colorscale: str = "Viridis",
    show_centroids: bool = False,
    show_density: bool = False,
    highlight_idx: Optional[int] = None,
    extra_hover_cols: Sequence[str] = (),
    colors: Optional[Sequence[str]] = None,
    title: str = "2D Data Space",
    height: int = 560,
    legend_max: int = 14,
    mark_selected: bool = True,
) -> tuple[go.Figure, Optional[str]]:
    """Interactive 2D scatter with class/continuous coloring and rich overlays.

    Returns ``(figure, colorbar_title)``.
    """
    colors = colors or PALETTE
    df = df.reset_index(drop=True)
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    n = len(df)
    if train_mask is None:
        train_mask = np.zeros(n, dtype=bool)
    train_mask = np.asarray(train_mask, dtype=bool)
    hover = _hover_texts(df, x_col, y_col, target_col, extra_hover_cols)

    fig = go.Figure()
    colorbar_title = None

    if color_type == "class" and (color_col or target_col) is not None:
        ccol = color_col or target_col
        labels = df[ccol].astype(str).to_numpy()
        class_order = list(pd.unique(labels))
        try:
            class_order = sorted(class_order)
        except Exception:
            pass
        cmap = {c: colors[i % len(colors)] for i, c in enumerate(class_order)}
        if classes_to_show is None:
            classes_to_show = class_order
        visible = [c for c in class_order if c in set(classes_to_show)]

        has_split = bool(train_mask.any())
        for c in visible:
            mask = labels == c
            color = cmap[c]
            if has_split:
                for is_test, symbol, suffix, sz_mul in [
                    (False, "circle", "train", 1.0), (True, "diamond", "test", 1.15),
                ]:
                    m = mask & (train_mask if is_test else ~train_mask)
                    if not m.any():
                        continue
                    fig.add_trace(go.Scatter(
                        x=x[m], y=y[m], mode="markers", name=f"{c} · {suffix}",
                        marker=dict(size=point_size * sz_mul, color=color, opacity=opacity,
                                    symbol=symbol, line=dict(width=0.8, color="white")),
                        hovertext=[hover[i] for i in np.where(m)[0]],
                        hovertemplate="%{hovertext}<extra></extra>",
                        legendgroup=c, showlegend=True,
                    ))
            else:
                fig.add_trace(go.Scatter(
                    x=x[mask], y=y[mask], mode="markers", name=f"Class {c}",
                    marker=dict(size=point_size, color=color, opacity=opacity,
                                symbol="circle", line=dict(width=0.8, color="white")),
                    hovertext=[hover[i] for i in np.where(mask)[0]],
                    hovertemplate="%{hovertext}<extra></extra>",
                    legendgroup=c, showlegend=True,
                ))

        if show_density:
            for c in visible:
                m = labels == c
                if m.sum() >= 8:
                    density_contours_2d(fig, x[m], y[m], color=cmap[c])

        if show_centroids:
            for c in visible:
                m = labels == c
                if not m.any():
                    continue
                fig.add_trace(go.Scatter(
                    x=[float(np.mean(x[m]))], y=[float(np.mean(y[m]))],
                    mode="markers+text", name=f"{c} centroid", text=["✚"],
                    textfont=dict(size=16, color=cmap[c]), textposition="middle center",
                    marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(width=0)),
                    hovertemplate=f"Centroid of {c}<br>{_short_name(x_col)}: %{{x:.3f}}"
                                  f"<br>{_short_name(y_col)}: %{{y:.3f}}<extra></extra>",
                    legendgroup=c, showlegend=False,
                ))
    else:
        # Continuous or none: single or train/test-split scatter.
        cvals = df[color_col].to_numpy(dtype=float) if color_col else np.zeros(n)
        hover_full = hover
        trace_common = dict(
            mode="markers", text=hover_full, hovertemplate="%{text}<extra></extra>",
            marker=dict(size=point_size, opacity=opacity, colorscale=colorscale,
                        color=cvals, showscale=(color_col is not None),
                        colorbar=dict(title=_short_name(color_col or "", 20)),
                        line=dict(width=0.6, color="white")),
        )
        if train_mask.any() and train_mask.any() and (~train_mask).any():
            fig.add_trace(go.Scatter(x=x[~train_mask], y=y[~train_mask], name="Training",
                                     marker=dict(**{**trace_common["marker"], "symbol": "circle"}),
                                     text=[hover_full[i] for i in np.where(~train_mask)[0]],
                                     hovertemplate="%{text}<extra></extra>"))
            fig.add_trace(go.Scatter(x=x[train_mask], y=y[train_mask], name="Test",
                                     marker=dict(**{**trace_common["marker"], "symbol": "diamond",
                                                    "showscale": False}),
                                     text=[hover_full[i] for i in np.where(train_mask)[0]],
                                     hovertemplate="%{text}<extra></extra>"))
        else:
            fig.add_trace(go.Scatter(x=x, y=y, name="Observations", **trace_common))
        if color_col:
            colorbar_title = color_col
        if show_density:
            density_contours_2d(fig, x, y, color="#475569")
        if show_centroids:
            fig.add_trace(go.Scatter(
                x=[float(np.mean(x))], y=[float(np.mean(y))], mode="markers+text",
                text=["✚"], textfont=dict(size=16, color="#111827"),
                marker=dict(size=20, color="rgba(0,0,0,0)"), name="Overall centroid",
                hovertemplate=f"Overall centroid<extra></extra>",
            ))

    if highlight_idx is not None and 0 <= int(highlight_idx) < n:
        i = int(highlight_idx)
        fig.add_trace(go.Scatter(
            x=[x[i]], y=[y[i]], mode="markers", name=f"Selected row #{i}",
            marker=dict(size=max(point_size * 2.4, 16), color="#facc15", symbol="star",
                        line=dict(width=2, color="#111827")),
            hovertext=[hover[i]], hovertemplate="%{hovertext}<extra></extra>",
        ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=height, hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center",
                    font=dict(size=11)),
        margin=dict(l=70, r=30, t=95, b=60),
        clickmode="event+select",
    )
    fig.update_xaxes(title_text=x_col, zeroline=False)
    fig.update_yaxes(title_text=y_col, zeroline=False)
    return fig, colorbar_title


# ---------------------------------------------------------------------------
# Class distribution / 1D distribution helpers
# ---------------------------------------------------------------------------

def class_distribution_chart(y: Sequence, title: str = "Class distribution",
                             height: int = 320, horizontal: bool = False,
                             colorscale: Optional[Sequence[str]] = None) -> go.Figure:
    s = pd.Series(y).astype(str)
    counts = s.value_counts()
    try:
        counts = counts.reindex(sorted(counts.index))
    except Exception:
        pass
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(counts))]
    fig = go.Figure(go.Bar(
        x=counts.values if horizontal else counts.index,
        y=counts.index if horizontal else counts.values,
        orientation="h" if horizontal else "v",
        marker_color=colors,
        text=[f"{v}  ({v / len(s) * 100:.1f}%)" for v in counts.values],
        textposition="outside",
    ))
    fig.update_layout(title=title, height=height, xaxis_title="Count" if horizontal else "Class",
                      yaxis_title="Class" if horizontal else "Count", showlegend=False,
                      margin=dict(l=60, r=30, t=70, b=50))
    if not horizontal:
        fig.update_yaxes(range=[0, counts.max() * 1.22])
    return fig


def feature_histogram(df: pd.DataFrame, feature: str, target: Optional[str] = None,
                      class_colors: Optional[dict] = None, nbins: int = 35,
                      color_type: str = "class", title: Optional[str] = None,
                      height: int = 380, opacity: float = 0.6) -> go.Figure:
    fig = go.Figure()
    if target is not None and target in df.columns and color_type == "class":
        s = df[target].astype(str)
        for i, cls in enumerate(sorted(s.unique())):
            vals = df.loc[s == cls, feature].dropna().astype(float)
            color = (class_colors or {}).get(cls, PALETTE[i % len(PALETTE)])
            fig.add_trace(go.Histogram(
                x=vals, name=f"Class {cls}", nbinsx=nbins, opacity=opacity,
                marker_color=color, histnorm="probability density",
            ))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(
            x=df[feature].dropna().astype(float), nbinsx=nbins, opacity=0.8,
            marker_color=PALETTE[0], histnorm="probability density",
        ))
    fig.update_layout(title=title or f"Distribution of {feature}", height=height,
                      xaxis_title=feature, yaxis_title="Density",
                      legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center",
                                  yanchor="bottom"))
    return fig


def grouped_box_or_violin(df: pd.DataFrame, feature: str, target: str,
                          kind: str = "box", class_colors: Optional[dict] = None,
                          height: int = 380, points: bool = False) -> go.Figure:
    fig = go.Figure()
    s = df[target].astype(str)
    for i, cls in enumerate(sorted(s.unique())):
        vals = df.loc[s == cls, feature].dropna().astype(float)
        color = (class_colors or {}).get(cls, PALETTE[i % len(PALETTE)])
        common = dict(y=vals, name=f"Class {cls}", marker_color=color,
                      boxpoints="outliers" if points and kind == "box" else False)
        if kind == "box":
            fig.add_trace(go.Box(**common))
        else:
            fig.add_trace(go.Violin(**common, box_visible=True, meanline_visible=True,
                                    opacity=0.75))
    fig.update_layout(title=f"{feature} by {target}", height=height, yaxis_title=feature,
                      xaxis_title=target, showlegend=False)
    return fig


def correlation_heatmap(df: pd.DataFrame, features: Optional[Sequence[str]] = None,
                        title: str = "Correlation matrix", height: int = 560) -> go.Figure:
    cols = list(features) if features else list(df.select_dtypes(include=np.number).columns)
    corr = df[cols].corr(numeric_only=True)
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=cols, y=cols, colorscale="RdBu_r", zmin=-1, zmax=1,
        colorbar=dict(title="r"), text=np.round(corr.values, 2), texttemplate="%{text}",
        hoverongaps=False,
    ))
    fig.update_layout(title=title, height=height, margin=dict(l=100, t=70, b=80))
    fig.update_xaxes(tickangle=-40)
    return fig


def pairwise_splom(df: pd.DataFrame, features: Sequence[str], target: str,
                   class_colors: Optional[dict] = None, height: int = 720,
                   opacity: float = 0.65, point_size: float = 4,
                   max_features: int = 5) -> go.Figure:
    """Scatter plot matrix (pairwise feature relationships) with class colors."""
    cols = list(features)[:max_features]
    s = df[target].astype(str)
    fig = go.Figure()
    for i, cls in enumerate(sorted(s.unique())):
        sub = df.loc[s == cls]
        color = (class_colors or {}).get(cls, PALETTE[i % len(PALETTE)])
        fig.add_trace(go.Splom(
            dimensions=[dict(label=c, values=sub[c]) for c in cols],
            name=f"Class {cls}", marker=dict(color=color, size=point_size,
                                            opacity=opacity, line=dict(width=0.3, color="white")),
            diagonal_visible=False, showupperhalf=False,
            hovertemplate="<b>" + f"{target}: {cls}" + "</b><br>%{xaxis.title.text}: %{x:.3f}"
                          "<br>%{yaxis.title.text}: %{y:.3f}<extra></extra>",
        ))
    fig.update_layout(title="Pairwise feature relationships", height=height,
                      dragmode="select", hovermode="closest",
                      legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
    return fig


# ---------------------------------------------------------------------------
# Model decision slices (2D) for arbitrary feature counts
# ---------------------------------------------------------------------------

def build_slice_grid_2d(
    X: np.ndarray, x_idx: int, y_idx: int, n_grid: int = 120,
    ref_values: Optional[np.ndarray] = None, pad: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a full-feature grid varying two dimensions, others at reference."""
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    if ref_values is None:
        ref_values = np.median(X, axis=0)
    ref_values = np.asarray(ref_values, dtype=float).copy()
    x_min, x_max = float(np.min(X[:, x_idx])), float(np.max(X[:, x_idx]))
    y_min, y_max = float(np.min(X[:, y_idx])), float(np.max(X[:, y_idx]))
    px = (x_max - x_min) * pad + 1e-9
    py = (y_max - y_min) * pad + 1e-9
    xv = np.linspace(x_min - px, x_max + px, n_grid)
    yv = np.linspace(y_min - py, y_max + py, n_grid)
    xx, yy = np.meshgrid(xv, yv)
    grid = np.tile(ref_values, (xx.size, 1))
    grid[:, x_idx] = xx.ravel()
    grid[:, y_idx] = yy.ravel()
    return xx, yy, grid, ref_values


def decision_slice_2d(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    x_idx: int = 0,
    y_idx: int = 1,
    feature_names: Sequence[str] = ("Feature 1", "Feature 2"),
    class_names: Optional[Sequence[str]] = None,
    mode: str = "regions",                 # "regions" | "probability" | "confidence"
    proba_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    proba_class: int = 1,
    n_grid: int = 120,
    ref_values: Optional[np.ndarray] = None,
    point_size: float = 7,
    opacity: float = 0.45,
    point_opacity: float = 0.9,
    colorscale: str = "Viridis",
    show_contours: bool = True,
    title: str = "Decision boundary",
    height: int = 560,
    colors: Optional[Sequence[str]] = None,
) -> go.Figure:
    """2D decision regions / probability field from actual model predictions.

    When the model uses more than two features, the grid varies ``x_idx`` and
    ``y_idx`` while every other feature is held at its reference value (median
    by default).  The model itself is never retrained.
    """
    colors = colors or PALETTE
    X_all = np.vstack([X_train] + ([X_test] if X_test is not None else []))
    xx, yy, grid, ref_values = build_slice_grid_2d(X_all, x_idx, y_idx, n_grid, ref_values)
    n_classes = len(class_names) if class_names is not None else int(max(y_train.max(), 0)) + 1

    fig = go.Figure()
    if mode == "regions":
        Z = np.asarray(predict_fn(grid)).reshape(xx.shape)
        # Discrete colorscale with one color band per class.
        class_colors = [colors[i % len(colors)] for i in range(n_classes)]
        scale = []
        for i, col in enumerate(class_colors):
            lo = i / n_classes
            hi = (i + 1) / n_classes
            scale.append([lo, col])
            scale.append([hi, col])
        fig.add_trace(go.Contour(
            x=xx[0], y=yy[:, 0], z=Z.astype(float), colorscale=scale,
            zmin=-0.5, zmax=n_classes - 0.5,
            contours=dict(coloring="fill", start=-0.5, end=n_classes - 0.5, size=1,
                          showlines=False),
            opacity=opacity, showscale=False, hoverinfo="skip", name="Predicted regions",
        ))
        if show_contours and n_classes > 1:
            fig.add_trace(go.Contour(
                x=xx[0], y=yy[:, 0], z=Z.astype(float), showscale=False, hoverinfo="skip",
                contours=dict(coloring="lines", start=0.5, end=n_classes - 0.5, size=1,
                              showlabels=False),
                line=dict(color="rgba(255,255,255,0.85)", width=1.6), opacity=0.8,
            ))
    else:
        if proba_fn is None:
            raise ValueError("proba_fn is required for probability/confidence mode")
        P = np.asarray(proba_fn(grid), dtype=float)
        if mode == "confidence":
            Z = P.max(axis=1).reshape(xx.shape)
            cbar_title = "Confidence (max prob.)"
        else:
            k = int(np.clip(proba_class, 0, P.shape[1] - 1))
            Z = P[:, k].reshape(xx.shape)
            label = class_names[k] if class_names is not None and k < len(class_names) else str(k)
            cbar_title = f"P(class = {label})"
        fig.add_trace(go.Contour(
            x=xx[0], y=yy[:, 0], z=Z, colorscale=colorscale, opacity=opacity,
            contours=dict(coloring="heatmap", showlabels=False),
            colorbar=dict(title=dict(text=cbar_title)), showscale=True,
            hovertemplate=f"{feature_names[x_idx]}: %{{x:.3f}}<br>{feature_names[y_idx]}: %{{y:.3f}}"
                          f"<br>{cbar_title}: %{{z:.3f}}<extra></extra>",
        ))
        if show_contours:
            levels = [0.5] if mode != "confidence" else [0.5, 0.7, 0.9]
            fig.add_trace(go.Contour(
                x=xx[0], y=yy[:, 0], z=Z, showscale=False, hoverinfo="skip",
                contours=dict(coloring="lines", start=min(levels), end=max(levels),
                              size=(max(levels) - min(levels)) + 1e-6,
                              showlabels=True, labelfont=dict(size=10, color="white")),
                line=dict(color="rgba(255,255,255,0.9)", width=1.4),
            ))

    # Training / test observations.
    def _add_points(Xp, yp, is_test):
        if Xp is None or yp is None:
            return
        for c in sorted(pd.unique(yp)):
            mask = np.asarray(yp) == c
            label = class_names[int(c)] if class_names is not None and int(c) < len(class_names) else str(c)
            color = colors[int(c) % len(colors)]
            fig.add_trace(go.Scatter(
                x=Xp[mask, x_idx], y=Xp[mask, y_idx], mode="markers",
                name=f"{'Test' if is_test else 'Train'} · {label}",
                marker=dict(size=point_size * (1.1 if is_test else 1.0), color=color,
                            symbol="diamond" if is_test else "circle",
                            opacity=point_opacity, line=dict(width=1, color="white")),
                hovertemplate=f"<b>Class {label}</b><br>{feature_names[x_idx]}: %{{x:.3f}}"
                              f"<br>{feature_names[y_idx]}: %{{y:.3f}}<extra></extra>",
            ))

    _add_points(X_train, np.asarray(y_train), False)
    if X_test is not None:
        _add_points(X_test, np.asarray(y_test), True)

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"), height=height,
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center",
                    font=dict(size=11)),
        margin=dict(l=70, r=30, t=95, b=60),
    )
    fig.update_xaxes(title_text=feature_names[x_idx], zeroline=False)
    fig.update_yaxes(title_text=feature_names[y_idx], zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# Metric curves
# ---------------------------------------------------------------------------

def curve_figure(series: dict, title: str, x_title: str, y_title: str,
                 height: int = 420, markers: bool = False, hline: Optional[float] = None,
                 x_values: Optional[Sequence] = None) -> go.Figure:
    """Generic multi-line chart from ``{name: y-values}``."""
    fig = go.Figure()
    for i, (name, values) in enumerate(series.items()):
        x = list(x_values) if x_values is not None else list(range(1, len(values) + 1))
        fig.add_trace(go.Scatter(
            x=x, y=list(values), mode="lines+markers" if markers else "lines", name=str(name),
            line=dict(color=PALETTE[i % len(PALETTE)], width=3),
            marker=dict(size=5),
        ))
    if hline is not None:
        fig.add_hline(y=hline, line_dash="dash", line_color="#64748b", opacity=0.7)
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, height=height,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5,
                                  xanchor="center"))
    return fig


def threshold_metrics_plot(y_true: np.ndarray, y_prob: np.ndarray,
                           current_threshold: float = 0.5, height: int = 400) -> tuple[go.Figure, float]:
    """Precision / recall / F1 as a function of the binary decision threshold."""
    from sklearn.metrics import precision_score, recall_score, f1_score
    thresholds = np.linspace(0.02, 0.98, 49)
    precs, recs, f1s = [], [], []
    for t in thresholds:
        yp = (y_prob >= t).astype(int)
        precs.append(precision_score(y_true, yp, zero_division=0))
        recs.append(recall_score(y_true, yp, zero_division=0))
        f1s.append(f1_score(y_true, yp, zero_division=0))
    fig = curve_figure({"Precision": precs, "Recall": recs, "F1-score": f1s},
                       "Precision / Recall / F1 vs decision threshold",
                       "Decision threshold", "Score", height=height, x_values=thresholds)
    f1_now = f1_score(y_true, (y_prob >= current_threshold).astype(int), zero_division=0)
    fig.add_trace(go.Scatter(x=[current_threshold], y=[f1_now], mode="markers+text",
                             text=[f" t={current_threshold:.2f}"], textposition="top center",
                             marker=dict(size=13, color="#111827", symbol="star"),
                             name="Current threshold"))
    best_i = int(np.argmax(f1s))
    return fig, float(thresholds[best_i])


def importance_bar(importances: Sequence[float], names: Sequence[str],
                   title: str = "Feature importance", height: int = 420,
                   top_n: int = 20) -> go.Figure:
    imp = np.asarray(importances, dtype=float)
    names = list(names)
    order = np.argsort(imp)
    if top_n and len(order) > top_n:
        order = order[-top_n:]
    fig = go.Figure(go.Bar(
        x=imp[order], y=[names[i] for i in order], orientation="h",
        marker_color=[PALETTE[0]] * len(order),
        text=[f"{imp[i]:.3f}" for i in order], textposition="outside",
    ))
    fig.update_layout(title=title, height=max(300, min(height, 22 * len(order) + 120)),
                      xaxis_title="Importance", yaxis_title="",
                      margin=dict(l=140, r=50, t=70, b=50))
    return fig


def coefficient_bar(coef: np.ndarray, names: Sequence[str], intercept: float = 0.0,
                    title: str = "Learned coefficients (weights)", height: int = 380) -> go.Figure:
    coef = np.asarray(coef, dtype=float).ravel()
    names = list(names)
    if len(names) != len(coef):
        names = [f"x{i}" for i in range(len(coef))]
    colors = [PALETTE[0] if c >= 0 else PALETTE[3] for c in coef]
    fig = go.Figure(go.Bar(x=names, y=coef, marker_color=colors,
                           text=[f"{c:.3f}" for c in coef], textposition="outside"))
    fig.add_hline(y=0, line_color="#94a3b8", line_width=1)
    fig.update_layout(title=f"{title}  ·  intercept = {intercept:.4f}", height=height,
                      yaxis_title="Coefficient", xaxis_title="")
    fig.update_xaxes(tickangle=-35)
    return fig
