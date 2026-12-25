"""Reusable 3D interactive visualization builders (Plotly).

All 3D views are genuine 3D plots built from actual observations or actual
model predictions.  Models trained on more than three features are *sliced*:
three chosen features vary over a 3D grid while every other feature is held at
a fixed reference value (median by default).  The model itself is never
retrained and callers clearly display the reference values.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from utils.visualization_2d import PALETTE

DEFAULT_CAMERA = dict(eye=dict(x=1.55, y=1.45, z=1.05), center=dict(x=0, y=0, z=0))


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------

def build_slice_grid_3d(
    X: np.ndarray,
    dims: Sequence[int],
    n_grid: int = 22,
    ref_values: Optional[np.ndarray] = None,
    pad: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xv, yv, zv, grid_points, ref_values)``.

    ``grid_points`` has shape ``(n_grid**3, n_features)``.  Only the three
    dimensions in ``dims`` vary; all other columns stay at ``ref_values``.
    """
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    if ref_values is None:
        ref_values = np.median(X, axis=0)
    ref_values = np.asarray(ref_values, dtype=float).copy()
    d0, d1, d2 = [int(i) for i in dims]
    axes = []
    for j in (d0, d1, d2):
        lo, hi = float(np.min(X[:, j])), float(np.max(X[:, j]))
        p = (hi - lo) * pad + 1e-9
        axes.append(np.linspace(lo - p, hi + p, n_grid))
    gx, gy, gz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    grid = np.tile(ref_values, (gx.size, 1))
    grid[:, d0] = gx.ravel()
    grid[:, d1] = gy.ravel()
    grid[:, d2] = gz.ravel()
    return axes[0], axes[1], axes[2], grid, ref_values


def _discrete_colorscale(n_classes: int, colors: Sequence[str]) -> list:
    scale = []
    for i in range(n_classes):
        col = colors[i % len(colors)]
        scale.append([i / n_classes, col])
        scale.append([(i + 1) / n_classes, col])
    return scale


def _scene_layout(feature_names: Sequence[str], dims: Sequence[int], camera=None) -> dict:
    d0, d1, d2 = dims
    return dict(
        xaxis=dict(title=dict(text=str(feature_names[d0]))),
        yaxis=dict(title=dict(text=str(feature_names[d1]))),
        zaxis=dict(title=dict(text=str(feature_names[d2]))),
        aspectmode="cube",
        camera=camera or DEFAULT_CAMERA,
    )


def _hover_class(X: np.ndarray, labels: Sequence, feature_names: Sequence[str],
                 is_test: np.ndarray, target_label: str,
                 dims: Optional[Sequence[int]] = None) -> list[str]:
    hover = []
    cols = list(range(X.shape[1])) if dims is None else [int(d) for d in dims]
    for i in range(len(X)):
        parts = [f"<b>{target_label}: {labels[i]}</b>",
                 f"Split: {'Test' if is_test[i] else 'Train'}"]
        for j in cols:
            parts.append(f"{feature_names[j]}: {X[i, j]:.3f}")
        hover.append("<br>".join(parts))
    return hover


# ---------------------------------------------------------------------------
# 3D scatter (Data Space Explorer + model pages)
# ---------------------------------------------------------------------------

def scatter_3d(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    z_col: str,
    target_col: Optional[str] = None,
    color_type: str = "class",
    color_col: Optional[str] = None,
    classes_to_show: Optional[Sequence[str]] = None,
    train_mask: Optional[np.ndarray] = None,
    point_size: float = 5,
    opacity: float = 0.85,
    colorscale: str = "Viridis",
    show_centroids: bool = False,
    show_density: bool = False,
    highlight_idx: Optional[int] = None,
    extra_hover_cols: Sequence[str] = (),
    colors: Optional[Sequence[str]] = None,
    title: str = "3D Data Space",
    height: int = 660,
    camera: Optional[dict] = None,
) -> go.Figure:
    """Genuine interactive 3D scatter: rotate, zoom, pan and hover."""
    colors = colors or PALETTE
    df = df.reset_index(drop=True)
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    z = df[z_col].to_numpy(dtype=float)
    n = len(df)
    if train_mask is None:
        train_mask = np.zeros(n, dtype=bool)
    train_mask = np.asarray(train_mask, dtype=bool)

    # Hover text with all relevant feature values.
    cols = list(dict.fromkeys([x_col, y_col, z_col] + list(extra_hover_cols)))
    hover = []
    for i, (_, row) in enumerate(df.iterrows()):
        lines = []
        if target_col and target_col in df.columns:
            lines.append(f"<b>{target_col}: {row[target_col]}</b>")
        lines.append("Test" if train_mask[i] else "Training")
        for c in cols:
            v = row[c]
            lines.append(f"{c}: {v:.3f}" if isinstance(v, (float, np.floating)) else f"{c}: {v}")
        hover.append("<br>".join(lines))

    fig = go.Figure()
    if color_type == "class" and (color_col or target_col) is not None:
        ccol = color_col or target_col
        labels = df[ccol].astype(str).to_numpy()
        order = sorted(pd.unique(labels))
        cmap = {c: colors[i % len(colors)] for i, c in enumerate(order)}
        visible = order if classes_to_show is None else [c for c in order if c in set(classes_to_show)]
        has_split = bool(train_mask.any())
        for c in visible:
            mask = labels == c
            if has_split:
                for is_test, symbol in [(False, "circle"), (True, "diamond")]:
                    m = mask & (train_mask if is_test else ~train_mask)
                    if not m.any():
                        continue
                    fig.add_trace(go.Scatter3d(
                        x=x[m], y=y[m], z=z[m], mode="markers",
                        name=f"{c} · {'test' if is_test else 'train'}",
                        marker=dict(size=point_size * (1.2 if is_test else 1.0), color=cmap[c],
                                    opacity=opacity, symbol=symbol,
                                    line=dict(width=0.6, color="white")),
                        hovertext=[hover[i] for i in np.where(m)[0]],
                        hovertemplate="%{hovertext}<extra></extra>", legendgroup=str(c),
                    ))
            else:
                fig.add_trace(go.Scatter3d(
                    x=x[mask], y=y[mask], z=z[mask], mode="markers",
                    name=f"Class {c}",
                    marker=dict(size=point_size, color=cmap[c], opacity=opacity,
                                symbol="circle", line=dict(width=0.6, color="white")),
                    hovertext=[hover[i] for i in np.where(mask)[0]],
                    hovertemplate="%{hovertext}<extra></extra>", legendgroup=str(c),
                ))
        if show_centroids:
            for c in visible:
                m = labels == c
                if m.any():
                    fig.add_trace(go.Scatter3d(
                        x=[float(x[m].mean())], y=[float(y[m].mean())], z=[float(z[m].mean())],
                        mode="markers", name=f"{c} centroid",
                        marker=dict(size=point_size * 2.6, color=cmap[c], symbol="x",
                                    line=dict(width=3, color="#111827")),
                        hovertemplate=f"Centroid of class {c}<extra></extra>", showlegend=False,
                    ))
    else:
        cvals = df[color_col].to_numpy(dtype=float) if color_col else z
        marker_kwargs = dict(size=point_size, opacity=opacity, colorscale=colorscale, color=cvals,
                             showscale=bool(color_col), colorbar=dict(title=str(color_col or "")),
                             line=dict(width=0.5, color="white"))
        if train_mask.any() and (~train_mask).any():
            fig.add_trace(go.Scatter3d(
                x=x[~train_mask], y=y[~train_mask], z=z[~train_mask], mode="markers",
                name="Training", marker=dict(**marker_kwargs, symbol="circle"),
                hovertext=[hover[i] for i in np.where(~train_mask)[0]],
                hovertemplate="%{hovertext}<extra></extra>"))
            m2 = dict(marker_kwargs); m2["showscale"] = False
            fig.add_trace(go.Scatter3d(
                x=x[train_mask], y=y[train_mask], z=z[train_mask], mode="markers",
                name="Test", marker=dict(**m2, symbol="diamond"),
                hovertext=[hover[i] for i in np.where(train_mask)[0]],
                hovertemplate="%{hovertext}<extra></extra>"))
        else:
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="markers", name="Observations",
                marker=marker_kwargs, hovertext=hover,
                hovertemplate="%{hovertext}<extra></extra>"))

    if highlight_idx is not None and 0 <= int(highlight_idx) < n:
        i = int(highlight_idx)
        fig.add_trace(go.Scatter3d(
            x=[x[i]], y=[y[i]], z=[z[i]], mode="markers", name=f"Selected row #{i}",
            marker=dict(size=max(point_size * 2.2, 12), color="#facc15", symbol="diamond",
                        opacity=1.0, line=dict(width=2, color="#111827")),
            hovertext=[hover[i]], hovertemplate="%{hovertext}<extra></extra>",
        ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"), height=height,
        scene=_scene_layout([x_col, y_col, z_col], (0, 1, 2), camera),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.5, xanchor="center",
                    font=dict(size=11)),
        margin=dict(l=10, r=10, t=95, b=10),
        uirevision=title,
    )
    return fig


# ---------------------------------------------------------------------------
# Classification: 3D scatter + real prediction slice planes / isosurface
# ---------------------------------------------------------------------------

def prediction_regions_3d(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: Optional[np.ndarray],
    y_test: Optional[np.ndarray],
    feature_names: Sequence[str],
    dims: Sequence[int],
    class_names: Optional[Sequence[str]] = None,
    mode: str = "regions",                # "regions" | "probability" | "confidence"
    proba_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    proba_class: int = 1,
    n_grid: int = 26,
    ref_values: Optional[np.ndarray] = None,
    point_size: float = 5,
    point_opacity: float = 0.9,
    plane_opacity: float = 0.55,
    show_points: bool = True,
    show_iso: bool = True,
    show_centroids: bool = False,
    colors: Optional[Sequence[str]] = None,
    colorscale: str = "Viridis",
    title: str = "3D prediction regions",
    height: int = 660,
    camera: Optional[dict] = None,
) -> go.Figure:
    """3D scatter of the data overlaid with model prediction slices.

    Three orthogonal planes through the reference point are coloured with the
    model's actual predictions (or probabilities), evaluated on a real 3D grid.
    For binary probability mode an isosurface at P = 0.5 visualises the learned
    decision boundary in 3D.
    """
    colors = colors or PALETTE
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).astype(int)
    d0, d1, d2 = [int(i) for i in dims]
    X_parts = [X_train] + ([np.asarray(X_test, dtype=float)] if X_test is not None else [])
    X_all = np.vstack(X_parts)
    if ref_values is None:
        ref_values = np.median(X_all, axis=0)
    ref_values = np.asarray(ref_values, dtype=float).copy()
    d = X_all.shape[1]

    # Axis ranges from actual data.
    axes = []
    for j in (d0, d1, d2):
        lo, hi = float(np.min(X_all[:, j])), float(np.max(X_all[:, j]))
        p = (hi - lo) * 0.06 + 1e-9
        axes.append(np.linspace(lo - p, hi + p, n_grid))
    xv, yv, zv = axes

    # Reference coordinates clamped into the plotted ranges.
    ref = ref_values.copy()
    for j, ax in zip((d0, d1, d2), axes):
        ref[j] = float(np.clip(ref[j], ax[0], ax[-1]))

    fig = go.Figure()

    def _plane_grid(axis: int) -> np.ndarray:
        """n×n grid with the given plotted axis fixed at its reference value."""
        a, b = [k for k in (0, 1, 2) if k != axis]
        A, B = np.meshgrid(axes[a], axes[b], indexing="ij")
        g = np.tile(ref_values, (A.size, 1))
        g[:, d0] = ref[d0]; g[:, d1] = ref[d1]; g[:, d2] = ref[d2]
        g[:, (d0, d1, d2)[a]] = A.ravel()
        g[:, (d0, d1, d2)[b]] = B.ravel()
        return A, B, g

    def _plane_coords(A, B, axis: int):
        if axis == 0:  # x fixed, vary y (A) and z (B)
            return np.full(A.shape, ref[d0]), A, B
        if axis == 1:  # y fixed, vary x (A) and z (B)
            return A, np.full(A.shape, ref[d1]), B
        return A, B, np.full(A.shape, ref[d2])  # z fixed, vary x (A), y (B)

    n_classes = len(class_names) if class_names is not None else int(max(y_train.max(0), 1)) + 1
    if mode == "regions":
        scale = _discrete_colorscale(n_classes, colors)
        cmin, cmax = -0.5, n_classes - 0.5
        for axis, axis_name in enumerate(("x", "y", "z")):
            A, B, g = _plane_grid(axis)
            pred = np.asarray(predict_fn(g)).reshape(A.shape).astype(float)
            px, py, pz = _plane_coords(A, B, axis)
            fig.add_trace(go.Surface(
                x=px, y=py, z=pz, surfacecolor=pred, colorscale=scale, cmin=cmin, cmax=cmax,
                opacity=plane_opacity, showscale=(axis == 2),
                colorbar=dict(title="Predicted class", tickvals=list(range(n_classes)),
                              ticktext=[str(c) for c in (class_names or range(n_classes))]),
                name=f"Prediction slice ({axis_name} fixed)", showlegend=True, hoverinfo="skip",
            ))
    else:
        if proba_fn is None:
            raise ValueError("proba_fn is required for probability/confidence mode")
        # Full 3D grid values for the isosurface.
        gx, gy, gz = np.meshgrid(xv, yv, zv, indexing="ij")
        full = np.tile(ref_values, (gx.size, 1))
        full[:, d0] = gx.ravel(); full[:, d1] = gy.ravel(); full[:, d2] = gz.ravel()
        P_full = np.asarray(proba_fn(full), dtype=float)
        if mode == "confidence":
            V_full = P_full.max(axis=1)
            cbar_title = "Confidence (max prob.)"
        else:
            k = int(np.clip(proba_class, 0, P_full.shape[1] - 1))
            V_full = P_full[:, k]
            label = class_names[k] if class_names is not None and k < len(class_names) else str(k)
            cbar_title = f"P(class = {label})"

        for axis, axis_name in enumerate(("x", "y", "z")):
            A, B, g = _plane_grid(axis)
            P = np.asarray(proba_fn(g), dtype=float)
            V = P.max(axis=1) if mode == "confidence" else P[:, k]
            px, py, pz = _plane_coords(A, B, axis)
            fig.add_trace(go.Surface(
                x=px, y=py, z=pz, surfacecolor=V.reshape(A.shape), colorscale=colorscale,
                cmin=0.0, cmax=1.0, opacity=plane_opacity,
                showscale=(axis == 2), colorbar=dict(title=cbar_title),
                name=f"Probability slice ({axis_name} fixed)", hoverinfo="skip",
            ))

        if show_iso and mode == "probability" and P_full.shape[1] == 2:
            # Binary: the decision boundary is the P(class 1) = 0.5 isosurface.
            fig.add_trace(go.Isosurface(
                x=full[:, d0], y=full[:, d1], z=full[:, d2], value=V_full,
                isomin=0.5, isovalue=0.5, isomax=0.5, surface_count=1, opacity=0.32,
                colorscale=[[0, "#94a3b8"], [1, "#94a3b8"]], showscale=False,
                caps=dict(x_show=False, y_show=False, z_show=False), hoverinfo="skip",
                name="Decision boundary P = 0.5",
            ))

    # Observations.
    if show_points:
        for Xp, yp, is_test in [(X_train, y_train, False)] + (
            [(np.asarray(X_test, dtype=float), np.asarray(y_test).astype(int), True)]
            if X_test is not None and y_test is not None else []
        ):
            hover = _hover_class(Xp, yp, feature_names,
                                 np.full(len(yp), is_test, dtype=bool), "Class",
                                 dims=(d0, d1, d2))
            for c in sorted(pd.unique(yp)):
                m = yp == c
                label = class_names[int(c)] if class_names is not None and int(c) < len(class_names) else str(c)
                fig.add_trace(go.Scatter3d(
                    x=Xp[m, d0], y=Xp[m, d1], z=Xp[m, d2], mode="markers",
                    name=f"{'Test' if is_test else 'Train'} · {label}",
                    marker=dict(size=point_size * (1.15 if is_test else 1.0),
                                color=colors[int(c) % len(colors)], opacity=point_opacity,
                                symbol="diamond" if is_test else "circle",
                                line=dict(width=0.7, color="white")),
                    hovertext=[hover[i] for i in np.where(m)[0]],
                    hovertemplate="%{hovertext}<extra></extra>", legendgroup=f"cls{int(c)}",
                ))
        if show_centroids:
            for c in sorted(pd.unique(y_train)):
                m = y_train == c
                fig.add_trace(go.Scatter3d(
                    x=[float(X_train[m, d0].mean())], y=[float(X_train[m, d1].mean())],
                    z=[float(X_train[m, d2].mean())], mode="markers", showlegend=False,
                    marker=dict(size=point_size * 2.6, color=colors[int(c) % len(colors)],
                                symbol="x", line=dict(width=3, color="#111827")),
                    hovertemplate=f"Centroid of class {c}<extra></extra>"))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"), height=height,
        scene=_scene_layout(feature_names, (d0, d1, d2), camera),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.5, xanchor="center",
                    font=dict(size=11)),
        margin=dict(l=10, r=10, t=95, b=10),
        uirevision=f"rev3d-{title}",
    )
    return fig


# ---------------------------------------------------------------------------
# Regression: 3D observations + regression/prediction surface + error stems
# ---------------------------------------------------------------------------

def regression_surface_3d(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    dims: Sequence[int] = (0, 1),
    y_pred: Optional[np.ndarray] = None,
    n_grid: int = 30,
    ref_values: Optional[np.ndarray] = None,
    surface_opacity: float = 0.55,
    colorscale: str = "Viridis",
    show_errors: bool = True,
    max_error_lines: int = 80,
    title: str = "3D regression surface",
    height: int = 640,
    camera: Optional[dict] = None,
    colors: Optional[Sequence[str]] = None,
) -> go.Figure:
    """3D scatter of observations + the model's prediction surface.

    The surface varies two chosen features across a mesh while all other
    features are held at their reference (median) value.  Vertical error stems
    connect each observation to the *full model* prediction (when provided).
    """
    colors = colors or PALETTE
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    d0, d1 = int(dims[0]), int(dims[1])
    if ref_values is None:
        ref_values = np.median(X, axis=0)
    ref_values = np.asarray(ref_values, dtype=float).copy()

    xs = np.linspace(X[:, d0].min(), X[:, d0].max(), n_grid)
    ys = np.linspace(X[:, d1].min(), X[:, d1].max(), n_grid)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    grid = np.tile(ref_values, (gx.size, 1))
    grid[:, d0] = gx.ravel()
    grid[:, d1] = gy.ravel()
    zz = np.asarray(predict_fn(grid), dtype=float).reshape(gx.shape)

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=gx, y=gy, z=zz, colorscale=colorscale, opacity=surface_opacity, showscale=True,
        colorbar=dict(title="Predicted target"), name="Prediction surface",
        contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1.5)),
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter3d(
        x=X[:, d0], y=X[:, d1], z=y, mode="markers", name="Actual observations",
        marker=dict(size=4.5, color=y, colorscale="Turbo", opacity=0.92,
                    line=dict(width=0.5, color="white"), showscale=False),
        hovertemplate=f"{feature_names[d0]}: %{{x:.3f}}<br>{feature_names[d1]}: %{{y:.3f}}"
                      f"<br>Actual target: %{{z:.3f}}<extra></extra>",
    ))
    if show_errors and y_pred is not None:
        y_pred = np.asarray(y_pred, dtype=float).ravel()
        idx = np.arange(len(y))
        if len(idx) > max_error_lines:
            idx = np.random.RandomState(0).choice(len(y), max_error_lines, replace=False)
        ex, ey, ez0, ez1 = [], [], [], []
        for i in idx:
            ex += [X[i, d0], X[i, d0], None]
            ey += [X[i, d1], X[i, d1], None]
            ez0 += [y[i], y_pred[i], None]
            ez1 += [y_pred[i], y_pred[i], None]
        fig.add_trace(go.Scatter3d(
            x=ex, y=ey, z=ez0, mode="lines", name="Prediction errors (residuals)",
            line=dict(color="#dc2626", width=3), hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter3d(
            x=ex, y=ey, z=ez1, mode="lines", name="Predicted values", showlegend=False,
            line=dict(color="#dc2626", width=3), hoverinfo="skip",
        ))
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"), height=height,
        scene=_scene_layout(feature_names, (d0, d1, 0), camera),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.5, xanchor="center",
                    font=dict(size=11)),
        margin=dict(l=10, r=10, t=95, b=10),
        uirevision=f"revreg3d-{title}",
    )
    return fig


# ---------------------------------------------------------------------------
# 3D density + 3D class distribution (true 3D bars)
# ---------------------------------------------------------------------------

def binned_density_3d(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, bins: int = 10,
    colorscale: str = "Viridis", opacity: float = 0.75,
    title: str = "3D binned density", height: int = 620,
    axis_names: Sequence[str] = ("X", "Y", "Z"),
) -> go.Figure:
    """Represent the 3D point density by placing markers at bin centres.

    Marker size and colour are proportional to the number of observations in
    each real 3D histogram bin (not a scatter of the raw points).
    """
    H, edges = np.histogramdd(np.column_stack([x, y, z]), bins=bins)
    centers = [(e[:-1] + e[1:]) / 2 for e in edges]
    cx, cy, cz = np.meshgrid(*centers, indexing="ij")
    counts = H.ravel()
    keep = counts > 0
    counts = counts[keep]
    if counts.size == 0:
        counts = np.array([0])
    sizes = 4 + 22 * np.sqrt(counts / counts.max())
    customdata = np.column_stack([counts, cx.ravel()[keep], cy.ravel()[keep], cz.ravel()[keep]])
    fig = go.Figure(go.Scatter3d(
        x=customdata[:, 1], y=customdata[:, 2], z=customdata[:, 3], mode="markers",
        marker=dict(size=sizes, color=counts, colorscale=colorscale, opacity=opacity,
                    showscale=True, colorbar=dict(title="Count per bin"),
                    line=dict(width=0.5, color="white")),
        customdata=customdata,
        hovertemplate=f"{axis_names[0]}: %{{customdata[1]:.3f}}<br>{axis_names[1]}: "
                      f"%{{customdata[2]:.3f}}<br>{axis_names[2]}: %{{customdata[3]:.3f}}"
                      f"<br>Points in bin: %{{customdata[0]:.0f}}<extra></extra>",
        name="Binned density",
    ))
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"), height=height,
        scene=_scene_layout(axis_names, (0, 1, 2)),
        margin=dict(l=10, r=10, t=90, b=10),
    )
    return fig


def _cuboid(origin, size, color: str) -> go.Mesh3d:
    x0, y0, z0 = origin
    dx, dy, dz = size
    x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ])
    i = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7]
    j = [1, 2, 4, 2, 5, 1, 3, 6, 2, 0, 7, 3, 5, 6, 0, 6, 7, 1, 7, 4, 2, 4, 5, 3]
    k = [2, 4, 5, 5, 6, 5, 6, 7, 6, 7, 4, 7, 6, 7, 4, 7, 4, 5, 4, 5, 3, 5, 1, 0]
    return go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=i, j=j, k=k,
                     color=color, opacity=0.9, flatshading=True, hoverinfo="skip",
                     showlegend=False)


def class_distribution_3d(
    counts: Sequence[int], names: Sequence[str], title: str = "3D class distribution",
    height: int = 560, colors: Optional[Sequence[str]] = None,
) -> go.Figure:
    """3D bar chart of class counts (real cuboids, actual counts)."""
    colors = colors or PALETTE
    fig = go.Figure()
    for i, (name, count) in enumerate(zip(names, counts)):
        color = colors[i % len(colors)]
        fig.add_trace(_cuboid((i - 0.3, -0.3, 0), (0.6, 0.6, float(count)), color))
        fig.add_trace(go.Scatter3d(
            x=[i], y=[0], z=[float(count)], mode="text", text=[f"{name}<br>{int(count)}"],
            textfont=dict(size=12, color="#111827"), showlegend=False, hoverinfo="skip",
        ))
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"), height=height,
        scene=dict(xaxis=dict(title="Class", tickmode="array", tickvals=list(range(len(names))),
                              ticktext=[str(n) for n in names]),
                   yaxis=dict(title="", showticklabels=False, range=[-0.6, 0.6]),
                   zaxis=dict(title="Count"), aspectmode="cube", camera=DEFAULT_CAMERA),
        margin=dict(l=10, r=10, t=90, b=10),
    )
    return fig


def camera_reset() -> dict:
    return dict(DEFAULT_CAMERA)
