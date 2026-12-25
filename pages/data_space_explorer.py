"""Data Space Explorer — interactive 2D/3D exploration of any dataset.

This page is completely independent of model training: every view is built
from the actual observations stored in the shared dataset manager.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils.state_manager import (
    get_data_bundle,
    p_checkbox,
    p_multiselect,
    p_number_input,
    p_radio,
    p_selectbox,
    p_slider,
    p_state,
)
from utils.ui import (
    PLOTLY_CONFIG,
    callout,
    metric_row,
    page_header,
    render_chart,
    section,
    show_dataframe,
)
from utils import visualization_2d as v2
from utils import visualization_3d as v3
from utils.ui import is_dark

COLORSCALES = ["Viridis", "Plasma", "Turbo", "Cividis", "Inferno", "RdYlBu_r"]


# ---------------------------------------------------------------------------
# Cached dimensionality-reduction helpers
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _compute_projection(
    X: np.ndarray,
    method: str,
    n_components: int,
    perplexity: float,
    learning_rate: float,
    max_iter: int,
    random_state: int,
) -> dict:
    result: dict = {"method": method, "explained_variance": None, "loadings": None}
    if method == "PCA":
        pca = PCA(n_components=n_components, random_state=random_state)
        result["coords"] = pca.fit_transform(X)
        result["explained_variance"] = pca.explained_variance_ratio_
        result["loadings"] = pca.components_
    elif method == "t-SNE":
        max_perp = max(5.0, (len(X) - 1) / 3.0)
        perp = float(min(perplexity, max_perp))
        kwargs = dict(n_components=n_components, perplexity=perp, learning_rate=learning_rate,
                      max_iter=int(max_iter), random_state=int(random_state))
        try:
            tsne = TSNE(init="pca", **kwargs)
            result["coords"] = tsne.fit_transform(X)
        except Exception:
            tsne = TSNE(init="random", **kwargs)
            result["coords"] = tsne.fit_transform(X)
    elif method == "UMAP":
        import umap  # type: ignore
        reducer = umap.UMAP(n_components=n_components, random_state=int(random_state),
                            n_neighbors=15, min_dist=0.1)
        result["coords"] = reducer.fit_transform(X)
    return result


def _sample_indices(n: int, size: int, random_state: int, strat: Optional[pd.Series] = None) -> np.ndarray:
    size = int(max(10, min(size, n)))
    if size >= n:
        return np.arange(n)
    rng = np.random.RandomState(random_state)
    if strat is not None and strat.nunique() > 1:
        try:
            idx, _ = train_test_split(np.arange(n), train_size=size, random_state=random_state,
                                      stratify=strat.to_numpy())
            return np.sort(idx)
        except Exception:
            pass
    return np.sort(rng.choice(n, size=size, replace=False))


def _train_test_mask(n: int, test_size: float, random_state: int,
                     strat: Optional[pd.Series]) -> np.ndarray:
    """Boolean mask where True = test observation (real split of row indices)."""
    if n < 10:
        return np.zeros(n, dtype=bool)
    strat_arg = None
    if strat is not None and strat.nunique() > 1:
        counts = strat.value_counts()
        if counts.min() >= 2 and test_size * n >= len(counts):
            strat_arg = strat.to_numpy()
    try:
        _, te = train_test_split(np.arange(n), test_size=test_size, random_state=random_state,
                                 stratify=strat_arg)
    except Exception:
        _, te = train_test_split(np.arange(n), test_size=test_size, random_state=random_state)
    mask = np.zeros(n, dtype=bool)
    mask[te] = True
    return mask


# ---------------------------------------------------------------------------
# Small shared widget helpers
# ---------------------------------------------------------------------------

def _color_settings(prefix: str, is_clf: bool, num_features: list, target: str,
                    cols: Optional[list] = None) -> tuple[str, str, Optional[str]]:
    """Color-mode widgets. Returns (mode, color_type, color_col)."""
    if is_clf:
        modes = ["Class labels", "Continuous feature", "Single color"]
        default = "Class labels"
    else:
        modes = ["Target (continuous)", "Feature (continuous)", "Single color"]
        default = "Target (continuous)"
    mode = p_selectbox("Color by", modes, key=f"{prefix}_color_mode", default=default)
    mapping = {
        "Class labels": ("class", target),
        "Continuous feature": ("continuous", None),
        "Single color": ("none", None),
        "Target (continuous)": ("continuous", target),
        "Feature (continuous)": ("continuous", None),
    }
    color_type, color_col = mapping[mode]
    if mode in ("Continuous feature", "Feature (continuous)"):
        color_col = p_selectbox("Color feature", num_features, key=f"{prefix}_color_feature",
                                default=num_features[0])
    return mode, color_type, color_col


def _display_options(prefix: str, is_clf: bool, default_size: float = 8.0,
                     max_size: float = 24.0) -> dict:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        size = p_slider("Point size", 2.0, max_size, key=f"{prefix}_pt_size",
                        default=min(default_size, max_size), step=0.5)
    with c2:
        opacity = p_slider("Opacity", 0.1, 1.0, key=f"{prefix}_opacity", default=0.8, step=0.05)
    with c3:
        colorscale = p_selectbox("Color scale", COLORSCALES, key=f"{prefix}_colorscale",
                                 default="Viridis")
    with c4:
        pass
    return {"size": size, "opacity": opacity, "colorscale": colorscale}


# ---------------------------------------------------------------------------
# 2D tab
# ---------------------------------------------------------------------------

def _tab_2d(bundle: dict, df_full: pd.DataFrame, num_features: list) -> None:
    is_clf = bundle["task"] == "Classification"
    target = bundle["target"]
    n = len(df_full)
    if len(num_features) < 1:
        st.warning("This dataset has no numerical features to plot.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x_col = p_selectbox("X-axis feature", num_features, key="dse2_x", default=num_features[0])
    with c2:
        y_default = num_features[1] if len(num_features) > 1 else num_features[0]
        y_col = p_selectbox("Y-axis feature", num_features, key="dse2_y", default=y_default)
    with c3:
        mode, color_type, color_col = _color_settings("dse2", is_clf, num_features, target)
    with c4:
        if color_type == "class":
            classes = bundle["classes"] or sorted(df_full[target].astype(str).unique())
            visible = p_multiselect("Classes to show", classes, key="dse2_classes", default=classes)
        else:
            visible = None

    with st.expander("Display options", expanded=False):
        opts = _display_options("dse2", is_clf)
        o1, o2, o3, o4 = st.columns(4)
        with o1:
            show_centroids = p_checkbox("Class centroids", key="dse2_centroids", default=False)
        with o2:
            show_density = p_checkbox("Density contours", key="dse2_density", default=False)
        with o3:
            show_split = p_checkbox("Highlight training / test split", key="dse2_split", default=False)
        with o4:
            highlight = p_selectbox(
                "Highlight observation", [None] + list(range(len(df_full))), key="dse2_highlight",
                default=None,
                format_func=lambda i: "None" if i is None else
                f"Row #{i} · {target}={df_full[target].iloc[i]}",
            )
        reset2d = st.button("Reset zoom / remount chart", key="dse2_reset")

    df = df_full
    classes_to_show = None
    if color_type == "class":
        labels = df[target].astype(str)
        keep = labels.isin(visible)
        df = df.loc[keep].reset_index(drop=True)
        classes_to_show = visible
        if len(df) != len(df_full):
            # Row positions changed after filtering; an old highlight index would be misleading.
            highlight = None
    else:
        classes_to_show = None

    train_mask = None
    if show_split:
        strat = df[target].astype(str) if is_clf else None
        train_mask = _train_test_mask(len(df), st.session_state.data_config["test_size"],
                                      st.session_state.data_config["random_state"], strat)

    color_labels = df[target].astype(str) if color_type == "class" else None
    if color_type == "class":
        ccmap = v2.class_color_map(sorted(color_labels.unique()))
    else:
        ccmap = None

    fig, _ = v2.scatter_2d(
        df, x_col, y_col, target_col=target,
        color_type=color_type, color_col=color_col, classes_to_show=classes_to_show,
        train_mask=train_mask, point_size=opts["size"], opacity=opts["opacity"],
        colorscale=opts["colorscale"], show_centroids=show_centroids,
        show_density=show_density, highlight_idx=highlight,
        extra_hover_cols=num_features,
        title=f"2D data space · {x_col} vs {y_col}",
        height=600,
    )
    render_chart(fig, key=f"dse2_{x_col}_{y_col}_{mode}_{color_col}_{bool(reset2d)}")
    st.caption(
        f"Showing **{len(df)}** of {n} observations · hover any point for all feature values · "
        "drag to zoom, double-click to reset, click-drag to pan with the pan tool."
    )

    left, right = st.columns([1.15, 1])
    with left:
        if is_clf:
            counts = df[target].astype(str).value_counts()
            try:
                counts = counts.reindex(sorted(counts.index))
            except Exception:
                pass
            fig_bar = v2.class_distribution_chart(counts.to_dict(), title="Class distribution (shown rows)",
                                                  height=300)
        else:
            fig_bar = v2.feature_histogram(df, target, None, title=f"Distribution of target `{target}`",
                                           height=300)
        render_chart(fig_bar, key="dse2_dist")
    with right:
        if highlight is not None and 0 <= int(highlight) < len(df):
            row = df.iloc[int(highlight)]
            detail = pd.DataFrame({"Value": [row[c] for c in df.columns]},
                                  index=list(df.columns))
            st.markdown(f"**Selected observation — row #{int(highlight)}**")
            show_dataframe(detail)
        else:
            st.markdown("**Selected observation**")
            st.info("Pick a row in *Display options → Highlight observation* to mark it with a star "
                    "and inspect all of its feature values here.")


# ---------------------------------------------------------------------------
# 3D tab
# ---------------------------------------------------------------------------

def _tab_3d(bundle: dict, df_full: pd.DataFrame, num_features: list) -> None:
    is_clf = bundle["task"] == "Classification"
    target = bundle["target"]
    if len(num_features) < 2:
        st.warning("At least two numerical features are needed for a 3D feature space.")
        return
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        x_col = p_selectbox("X-axis feature", num_features, key="dse3_x", default=num_features[0])
    with c2:
        y_col = p_selectbox("Y-axis feature", num_features, key="dse3_y", default=num_features[1])
    with c3:
        z_default = num_features[2] if len(num_features) > 2 else num_features[-1]
        z_col = p_selectbox("Z-axis feature", num_features, key="dse3_z", default=z_default)
    with c4:
        mode, color_type, color_col = _color_settings("dse3", is_clf, num_features, target)

    with st.expander("Display options", expanded=False):
        opts = _display_options("dse3", is_clf, default_size=5.0, max_size=14.0)
        o1, o2, o3, o4, o5 = st.columns(5)
        with o1:
            show_centroids = p_checkbox("Class centroids", key="dse3_centroids", default=False)
        with o2:
            show_split = p_checkbox("Training / test distinction", key="dse3_split", default=False)
        with o3:
            if color_type == "class":
                classes = bundle["classes"] or sorted(df_full[target].astype(str).unique())
                visible = p_multiselect("Classes to show", classes, key="dse3_classes", default=classes)
            else:
                visible = None
        with o4:
            highlight = p_selectbox(
                "Highlight observation", [None] + list(range(len(df_full))), key="dse3_highlight",
                default=None,
                format_func=lambda i: "None" if i is None else
                f"Row #{i} · {target}={df_full[target].iloc[i]}",
            )
        with o5:
            st.write("")
            reset3d = st.button("Reset camera", key="dse3_reset")
            if reset3d:
                st.session_state["dse3_reset_n"] = st.session_state.get("dse3_reset_n", 0) + 1

    df = df_full
    if color_type == "class":
        labels = df[target].astype(str)
        df = df.loc[labels.isin(visible)].reset_index(drop=True)
        if len(df) != len(df_full):
            highlight = None
    train_mask = None
    if show_split:
        strat = df[target].astype(str) if is_clf else None
        train_mask = _train_test_mask(len(df), st.session_state.data_config["test_size"],
                                      st.session_state.data_config["random_state"], strat)

    fig = v3.scatter_3d(
        df, x_col, y_col, z_col, target_col=target, color_type=color_type, color_col=color_col,
        classes_to_show=visible if color_type == "class" else None,
        train_mask=train_mask, point_size=opts["size"], opacity=opts["opacity"],
        colorscale=opts["colorscale"], show_centroids=show_centroids,
        highlight_idx=highlight, extra_hover_cols=num_features,
        title=f"3D data space · {x_col}, {y_col}, {z_col}", height=680,
    )
    reset_n = st.session_state.get("dse3_reset_n", 0)
    render_chart(fig, key=f"dse3_{x_col}_{y_col}_{z_col}_{mode}_{color_col}_{reset_n}")
    st.caption(
        f"**{len(df)}** observations in real 3D feature space · drag to rotate · scroll to zoom · "
        "right-drag (or shift-drag) to pan · hover for all feature values."
    )

    if highlight is not None and 0 <= int(highlight) < len(df):
        row = df.iloc[int(highlight)]
        detail = pd.DataFrame({"Value": [row[c] for c in df.columns]}, index=list(df.columns))
        with st.expander(f"Selected observation — row #{int(highlight)}", expanded=True):
            show_dataframe(detail)


# ---------------------------------------------------------------------------
# Dimensionality reduction tab
# ---------------------------------------------------------------------------

def _tab_reduction(bundle: dict, num_features: list) -> None:
    target = bundle["target"]
    is_clf = bundle["task"] == "Classification"
    X = bundle["X"]
    n = len(X)

    st.markdown(
        "Project the **original feature space** (all selected features) into 2 or 3 dimensions. "
        "The projections are computed from real data — no model is trained."
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        method = p_selectbox("Method", ["PCA", "t-SNE", "UMAP"], key="dr_method", default="PCA")
    with c2:
        dims = p_selectbox("Dimensions", ["2D", "3D"], key="dr_dims", default="2D")
    with c3:
        scaling = p_selectbox("Scaling before projection", ["standard", "none"], key="dr_scaling",
                              default="standard")
    with c4:
        max_sample = p_slider("Max rows for projection", 100, max(100, min(3000, n)),
                              key="dr_sample", default=min(n, 800), step=50)

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        features = p_multiselect("Features used", num_features, key="dr_features", default=num_features)
    with c6:
        random_state = p_number_input("Random state", key="dr_rs", default=42, step=1)
    with c7:
        perplexity = 30.0
        learning_rate = 200.0
        max_iter = 750
        if method == "t-SNE":
            perplexity = p_slider("Perplexity", 5.0, 50.0, key="dr_perplexity", default=30.0, step=1.0)
    with c8:
        if method == "t-SNE":
            max_iter = p_slider("Iterations", 250, 2000, key="dr_iter", default=750, step=50)
    if method == "t-SNE":
        cc1, cc2 = st.columns(2)
        with cc1:
            learning_rate = p_selectbox("Learning rate", ["auto", 50.0, 100.0, 200.0, 500.0],
                                        key="dr_lr", default="auto")
    if method == "UMAP":
        try:
            import umap  # noqa: F401
            st.success("UMAP is installed.")
        except Exception:
            st.info("UMAP is not installed. Run `pip install umap-learn` to enable it — PCA and t-SNE "
                    "remain fully available.")

    if not features:
        st.warning("Select at least one feature for the projection.")
        return
    if method == "t-SNE" and len(features) < 2:
        st.warning("t-SNE needs at least two features.")
        return

    strat = bundle["y"] if is_clf else None
    if method == "t-SNE":
        idx = _sample_indices(n, int(max_sample), int(random_state),
                              strat=pd.Series(bundle["y"]) if strat is not None else None)
    else:
        idx = _sample_indices(n, int(max_sample), int(random_state),
                              strat=pd.Series(bundle["y"]) if strat is not None else None)
    Xf = X[idx][:, [num_features.index(f) for f in features]]
    if scaling == "standard":
        Xf = StandardScaler().fit_transform(Xf)
    n_components = 2 if dims == "2D" else 3
    n_components = min(n_components, Xf.shape[1], len(idx))

    if method == "UMAP":
        try:
            import umap  # noqa: F401
        except Exception:
            callout("UMAP is not installed in this environment. Install `umap-learn` to use it.", "info")
            return

    try:
        with st.spinner(f"Computing {method} {dims} projection on {len(idx)} rows …"):
            res = _compute_projection(
                np.ascontiguousarray(Xf), method, n_components, float(perplexity),
                float(learning_rate) if learning_rate != "auto" else -1.0, int(max_iter),
                int(random_state),
            )
    except Exception as exc:
        st.error(f"{method} projection failed: {exc}")
        return

    coords = np.asarray(res["coords"])
    axis_prefix = "PC" if method == "PCA" else ("TSNE" if method == "t-SNE" else "UMAP")
    labels_ = [f"{axis_prefix}{i + 1}" for i in range(coords.shape[1])]

    # Frame for plotting (projection coordinates + original columns for hover/color)
    plot_df = pd.DataFrame(coords, columns=labels_)
    full_df = bundle["df"].iloc[idx].reset_index(drop=True)
    for c in bundle["features"]:
        plot_df[c] = full_df[c].to_numpy()
    plot_df[target] = full_df[target].to_numpy()

    # Color controls
    c1, c2, c3 = st.columns(3)
    with c1:
        mode_options = ["Class labels", "Continuous feature", "Single color"] if is_clf else \
            ["Target (continuous)", "Feature (continuous)", "Single color"]
        mode = p_selectbox("Color by", mode_options, key="dr_color_mode", default=mode_options[0])
    color_col = target
    color_type = "class" if (is_clf and mode == "Class labels") else (
        "none" if mode == "Single color" else "continuous")
    if mode in ("Continuous feature", "Feature (continuous)"):
        with c2:
            color_col = p_selectbox("Color feature", num_features, key="dr_color_feature",
                                    default=num_features[0])
    with c3:
        colorscale = p_selectbox("Color scale", COLORSCALES, key="dr_colorscale", default="Viridis")
    with st.expander("Display options", expanded=False):
        o1, o2, o3 = st.columns(3)
        with o1:
            pt_size = p_slider("Point size", 2.0, 16.0, key="dr_pt_size", default=6.0, step=0.5)
        with o2:
            opacity = p_slider("Opacity", 0.1, 1.0, key="dr_opacity", default=0.82, step=0.05)
        with o3:
            highlight = p_selectbox("Highlight sample", [None] + list(range(len(idx))),
                                    key="dr_highlight", default=None,
                                    format_func=lambda i: "None" if i is None else
                                    f"Sample #{i} · {target}={plot_df[target].iloc[i]}")

    if method == "PCA" and res.get("explained_variance") is not None:
        evr = np.asarray(res["explained_variance"])
        axis_labels = [f"{labels_[i]} ({evr[i] * 100:.1f}% var)" for i in range(len(labels_))]
        st.success(
            f"PCA explained variance: " + " · ".join(
                f"{labels_[i]} = {evr[i] * 100:.2f}%" for i in range(len(evr))
            ) + f" — total {evr.sum() * 100:.2f}% retained in {len(evr)} component(s)."
        )
    else:
        axis_labels = labels_
        st.info(f"{method} axes have no physical units — distances reflect {method}'s own objective "
                "(t-SNE preserves local neighbourhoods; UMAP balances local and global structure).")

    title = f"{method} {dims} projection · {len(idx)} rows · {len(features)} features"
    if dims == "2D":
        fig, _ = v2.scatter_2d(
            plot_df, labels_[0], labels_[1], target_col=target, color_type=color_type,
            color_col=color_col, point_size=pt_size, opacity=opacity, colorscale=colorscale,
            highlight_idx=highlight, extra_hover_cols=features,
            title=title, height=600,
        )
        fig.update_xaxes(title_text=axis_labels[0])
        fig.update_yaxes(title_text=axis_labels[1])
        render_chart(fig, key=f"dr_{method}_2d")
    else:
        fig = v3.scatter_3d(
            plot_df, labels_[0], labels_[1], labels_[2], target_col=target, color_type=color_type,
            color_col=color_col, point_size=pt_size, opacity=opacity, colorscale=colorscale,
            highlight_idx=highlight, extra_hover_cols=features, title=title, height=680,
        )
        scene = fig.layout.scene
        new_scene = dict(
            xaxis=dict(title=dict(text=axis_labels[0])),
            yaxis=dict(title=dict(text=axis_labels[1])),
            zaxis=dict(title=dict(text=axis_labels[2])),
        )
        fig.update_layout(scene=new_scene, uirevision=f"{method}{title}")
        render_chart(fig, key=f"dr_{method}_3d")
    st.caption(
        f"Reduced-dimension view computed from **{len(features)} original features** "
        f"({', '.join(features[:6])}{'…' if len(features) > 6 else ''}); hover shows all original values."
    )

    if method == "PCA" and res.get("loadings") is not None:
        loadings = np.asarray(res["loadings"])
        rows = []
        for comp in range(loadings.shape[0]):
            order = np.argsort(np.abs(loadings[comp]))[::-1][:6]
            top = ", ".join(f"{features[j]} ({loadings[comp, j]:+.2f})" for j in order)
            rows.append({"Component": axis_labels[comp], "Explained variance": f"{evr[comp] * 100:.2f}%",
                         "Strongest loadings": top})
        with st.expander("PCA loadings & scree plot", expanded=False):
            lc, rc = st.columns([1.1, 1])
            with lc:
                show_dataframe(pd.DataFrame(rows))
            with rc:
                scree = go.Figure()
                scree.add_trace(go.Bar(x=labels_, y=evr * 100, name="Individual", marker_color=v2.PALETTE[0]))
                scree.add_trace(go.Scatter(x=labels_, y=np.cumsum(evr) * 100, mode="lines+markers",
                                           name="Cumulative", line=dict(color=v2.PALETTE[1], width=3),
                                           yaxis="y2"))
                scree.update_layout(
                    title="Scree plot", height=360, yaxis=dict(title="Explained variance (%)"),
                    yaxis2=dict(title="Cumulative (%)", overlaying="y", side="right", range=[0, 105]),
                    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0.5, xanchor="center"),
                )
                render_chart(scree, key="dr_scree")


# ---------------------------------------------------------------------------
# Distributions tab
# ---------------------------------------------------------------------------

def _tab_distributions(bundle: dict, df_full: pd.DataFrame, num_features: list) -> None:
    target = bundle["target"]
    is_clf = bundle["task"] == "Classification"
    if not num_features:
        st.warning("No numerical features available.")
        return
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        feature = p_selectbox("Feature", num_features, key="dist_feature", default=num_features[0])
    with c2:
        kind = p_selectbox("Plot type", ["Histogram", "Box plot", "Violin plot"], key="dist_kind",
                           default="Histogram")
    with c3:
        color_mode = p_selectbox("Color by", ["Class", "Single color"] if is_clf else ["Single color"],
                                 key="dist_color", default="Class" if is_clf else "Single color") \
            if is_clf else "Single color"

    class_colors = None
    if color_mode == "Class":
        labels = df_full[target].astype(str)
        class_colors = v2.class_color_map(sorted(labels.unique()))
        if kind == "Histogram":
            fig = v2.feature_histogram(df_full, feature, target, class_colors=class_colors, nbins=35,
                                       title=f"Distribution of {feature} by {target}")
        else:
            fig = v2.grouped_box_or_violin(df_full, feature, target, kind="box" if kind == "Box plot" else "violin",
                                           class_colors=class_colors)
    else:
        fig = v2.feature_histogram(df_full, feature, None, title=f"Distribution of {feature}")
    render_chart(fig, key=f"dist_{feature}_{kind}")

    left, right = st.columns(2)
    with left:
        if is_clf:
            counts = df_full[target].astype(str).value_counts()
            fig_bar = v2.class_distribution_chart(counts.to_dict(), title="Class distribution", height=340)
        else:
            fig_bar = v2.feature_histogram(df_full, target, None, title=f"Target distribution · {target}",
                                           height=340)
        render_chart(fig_bar, key="dist_bar")
    with right:
        # Summary statistics by class / overall
        if is_clf:
            stats = df_full.groupby(df_full[target].astype(str))[feature].agg(
                ["count", "mean", "std", "min", "median", "max"]).round(3)
            st.markdown(f"**`{feature}` statistics by class**")
            show_dataframe(stats.reset_index().rename(columns={target: "Class"}))
        else:
            desc = df_full[num_features].describe().T[["mean", "std", "min", "50%", "max"]].round(3)
            st.markdown("**Descriptive statistics (numeric features)**")
            show_dataframe(desc.reset_index().rename(columns={"index": "Feature"}))

    section("3D class distribution", "Real 3D bars: each bar is the count of observations in a class "
            "(for regression targets the target is split into quartile bins).")
    if is_clf:
        counts = df_full[target].astype(str).value_counts()
        try:
            counts = counts.reindex(sorted(counts.index))
        except Exception:
            pass
        fig3 = v3.class_distribution_3d(counts.values.tolist(), [str(c) for c in counts.index],
                                        title="3D class distribution", height=520)
    else:
        y = pd.to_numeric(df_full[target], errors="coerce").dropna()
        qc, edges = np.histogram(y, bins=4)
        names = [f"Q{i + 1}\n[{edges[i]:.1f}, {edges[i + 1]:.1f}]" for i in range(4)]
        fig3 = v3.class_distribution_3d(qc.tolist(), names, title="3D target distribution (quartiles)",
                                        height=520)
    render_chart(fig3, key="dist_3d_bars")


# ---------------------------------------------------------------------------
# Relationships tab
# ---------------------------------------------------------------------------

def _tab_relationships(bundle: dict, df_full: pd.DataFrame, num_features: list) -> None:
    target = bundle["target"]
    is_clf = bundle["task"] == "Classification"
    if len(num_features) < 2:
        st.warning("At least two numerical features are required for relationship views.")
        return

    c1, c2 = st.columns([2, 2])
    with c1:
        default_feats = num_features[: min(4, len(num_features))]
        pair_feats = p_multiselect("Features in the scatter matrix (2–5)", num_features,
                                   key="rel_splom_features", default=default_feats)
    with c2:
        max_feats = 5
    if len(pair_feats) >= 2:
        labels = df_full[target].astype(str)
        ccmap = v2.class_color_map(sorted(labels.unique())) if is_clf else None
        sam = _sample_indices(len(df_full), 700, 42, strat=pd.Series(labels) if is_clf else None)
        sub = df_full.iloc[sam]
        fig_splom = v2.pairwise_splom(sub, pair_feats[:max_feats], target, class_colors=ccmap)
        render_chart(fig_splom, key="rel_splom")
    else:
        st.info("Select at least two features for the pairwise scatter matrix.")

    section("Two-feature relationship", "Scatter with an actual least-squares trend line for the selected pair.")
    c3, c4, c5 = st.columns(3)
    with c3:
        x_col = p_selectbox("X feature", num_features, key="rel_x", default=num_features[0])
    with c4:
        y_col = p_selectbox("Y feature", num_features, key="rel_y",
                            default=num_features[1] if len(num_features) > 1 else num_features[0])
    with c5:
        color_by_class = p_checkbox("Color by class / target", key="rel_color", default=is_clf)
    fig, _ = v2.scatter_2d(
        df_full, x_col, y_col, target_col=target,
        color_type="class" if (color_by_class and is_clf) else "none",
        point_size=7, opacity=0.75, title=f"{x_col} vs {y_col} with trend line", height=480,
    )
    # Actual OLS trend line on the displayed pairs.
    xv = df_full[x_col].to_numpy(dtype=float)
    yv = df_full[y_col].to_numpy(dtype=float)
    ok = np.isfinite(xv) & np.isfinite(yv)
    if ok.sum() >= 2 and np.std(xv[ok]) > 0:
        slope, intercept = np.polyfit(xv[ok], yv[ok], 1)
        xl = np.linspace(xv[ok].min(), xv[ok].max(), 100)
        corr = float(np.corrcoef(xv[ok], yv[ok])[0, 1])
        fig.add_trace(go.Scatter(x=xl, y=slope * xl + intercept, mode="lines",
                                 name=f"OLS fit: y = {slope:.3f}x + {intercept:.3f}",
                                 line=dict(color="#111827", width=3, dash="dash")))
        st.caption(f"Pearson correlation r = **{corr:.3f}** · slope = {slope:.3f} · intercept = {intercept:.3f}")
    render_chart(fig, key=f"rel_scatter_{x_col}_{y_col}_{color_by_class}")

    section("Correlation heatmap", "Pearson correlation between numeric features (and the numeric target).")
    corr_cols = num_features + ([target] if not is_clf else [])
    fig_corr = v2.correlation_heatmap(df_full, corr_cols, title="Correlation heatmap", height=600)
    render_chart(fig_corr, key="rel_corr")


# ---------------------------------------------------------------------------
# 3D density tab
# ---------------------------------------------------------------------------

def _tab_density(bundle: dict, df_full: pd.DataFrame, num_features: list) -> None:
    target = bundle["target"]
    is_clf = bundle["task"] == "Classification"
    if len(num_features) < 3:
        st.warning("Three numerical features are required for 3D density views.")
        return
    c1, c2, c3 = st.columns(3)
    with c1:
        x_col = p_selectbox("X feature", num_features, key="dens_x", default=num_features[0])
    with c2:
        y_col = p_selectbox("Y feature", num_features, key="dens_y", default=num_features[1])
    with c3:
        z_default = num_features[2] if len(num_features) > 2 else num_features[-1]
        z_col = p_selectbox("Z feature", num_features, key="dens_z", default=z_default)
    d1, d2, d3 = st.columns(3)
    with d1:
        bins = p_slider("Histogram bins per axis", 4, 20, key="dens_bins", default=10)
    with d2:
        colorscale = p_selectbox("Color scale", COLORSCALES, key="dens_colorscale", default="Viridis")
    with d3:
        opacity = p_slider("Marker opacity", 0.2, 1.0, key="dens_opacity", default=0.75, step=0.05)

    fig = v3.binned_density_3d(
        df_full[x_col].to_numpy(dtype=float), df_full[y_col].to_numpy(dtype=float),
        df_full[z_col].to_numpy(dtype=float), bins=int(bins), colorscale=colorscale,
        opacity=opacity, title=f"3D binned density · {x_col}, {y_col}, {z_col}", height=640,
        axis_names=(x_col, y_col, z_col),
    )
    render_chart(fig, key=f"dens_3d_{x_col}_{y_col}_{z_col}_{bins}")
    st.caption("Each marker sits at the centre of a real 3D histogram bin; marker size and colour are "
               "proportional to the number of observations in that bin.")

    section("3D binned feature–target surface",
            "Average target value per 2D feature bin, drawn as a genuine 3D surface.")
    t1, t2, t3 = st.columns(3)
    with t1:
        sx = p_selectbox("Surface X feature", num_features, key="surf_x", default=num_features[0])
    with t2:
        sy = p_selectbox("Surface Y feature", num_features, key="surf_y", default=num_features[1])
    with t3:
        sbins = p_slider("Bins per axis", 6, 24, key="surf_bins", default=14)

    xv = df_full[sx].to_numpy(dtype=float)
    yv = df_full[sy].to_numpy(dtype=float)
    if is_clf:
        zv = bundle["y"].astype(float)
        z_title = "Mean class index"
    else:
        zv = pd.to_numeric(df_full[target], errors="coerce").to_numpy(dtype=float)
        z_title = f"Mean {target}"
    ok = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(zv)
    if ok.sum() >= 10:
        xb = np.linspace(xv[ok].min(), xv[ok].max(), int(sbins) + 1)
        yb = np.linspace(yv[ok].min(), yv[ok].max(), int(sbins) + 1)
        ix = np.clip(np.digitize(xv[ok], xb) - 1, 0, int(sbins) - 1)
        iy = np.clip(np.digitize(yv[ok], yb) - 1, 0, int(sbins) - 1)
        sums = np.zeros((int(sbins), int(sbins)))
        cnts = np.zeros((int(sbins), int(sbins)))
        np.add.at(sums, (ix, iy), zv[ok])
        np.add.at(cnts, (ix, iy), 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_z = sums / cnts
        mean_z[cnts < 3] = np.nan
        xc = (xb[:-1] + xb[1:]) / 2
        yc = (yb[:-1] + yb[1:]) / 2
        fig_s = go.Figure(go.Surface(
            x=xc, y=yc, z=mean_z.T, colorscale="Viridis", opacity=0.9,
            colorbar=dict(title=z_title), connectgaps=False,
            hovertemplate=f"{sx}: %{{x:.2f}}<br>{sy}: %{{y:.2f}}<br>{z_title}: %{{z:.3f}}<extra></extra>",
        ))
        fig_s.update_layout(
            title=f"3D surface · {z_title} over {sx} × {sy}", height=620,
            scene=dict(xaxis=dict(title=sx), yaxis=dict(title=sy), zaxis=dict(title=z_title),
                       aspectmode="cube", camera=v3.DEFAULT_CAMERA),
            margin=dict(l=10, r=10, t=80, b=10),
        )
        render_chart(fig_s, key=f"surf_{sx}_{sy}_{sbins}")
        st.caption("Cells with fewer than 3 observations are left empty so noise does not create a fake surface.")
    else:
        st.info("Not enough valid rows to build the binned surface.")


# ---------------------------------------------------------------------------
# Page render
# ---------------------------------------------------------------------------

def render() -> None:
    page_header(
        "Data Space Explorer",
        "Explore any dataset directly in 2D and 3D — no model training involved. Select two or three "
        "features, rotate and zoom real observations, reveal class structure with centroids and density "
        "contours, and project high-dimensional data with PCA, t-SNE or UMAP.",
        icon="🌌",
    )

    from utils.ui import dataset_bar

    bundle = dataset_bar("dse", task=None, show_config=False, show_header=True,
                         caption="Sample, split and features for the explorer are configured below; "
                                 "the dataset itself is shared with every page.")
    if bundle is None:
        return

    df_full = bundle["df"]
    target = bundle["target"]
    num_features = [c for c in bundle["features"] if pd.api.types.is_numeric_dtype(df_full[c])]
    if not num_features:
        st.error("The explorer needs at least one numerical feature. Load another dataset or configure "
                 "features in the Dataset Explorer.")
        return

    # --- Explorer-level sampling & split controls ---
    n = len(df_full)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1.4])
        with c1:
            sample_n = p_slider("Rows to display", min(50, n), n, key="dse_sample",
                                default=min(n, 2000), step=10 if n < 500 else 50,
                                help="Uniformly sub-sample large datasets for responsive interaction.")
        with c2:
            rs = p_number_input("Random state", key="dse_rs", default=42, step=1)
        with c3:
            test_size = p_slider("Test split size", 0.1, 0.5, key="dse_test_size", default=0.2, step=0.05)
        with c4:
            st.caption(f"Active: **{bundle['name']}** · {n} rows × {len(num_features)} numeric features · "
                       f"target `{target}`")

    # Persist the explorer split in the shared config so algorithm pages follow it.
    st.session_state.data_config["test_size"] = float(p_state("dse_test_size", test_size))
    st.session_state.data_config["random_state"] = int(p_state("dse_rs", rs))

    strat = bundle["y"] if bundle["task"] == "Classification" else None
    idx = _sample_indices(n, int(sample_n), int(rs),
                          strat=pd.Series(strat) if strat is not None else None)
    df_view = df_full.iloc[idx].reset_index(drop=True)
    st.caption(f"Displaying **{len(df_view)}** of {n} rows.  Features: "
               + ", ".join(f"`{f}`" for f in num_features[:10]) + (" …" if len(num_features) > 10 else ""))

    tabs = st.tabs(["2D Explorer", "3D Explorer", "Dimensionality Reduction", "Distributions",
                    "Relationships", "3D Density & Surfaces"], key="dse_tabs", default="2D Explorer")
    with tabs[0]:
        _tab_2d(bundle, df_view, num_features)
    with tabs[1]:
        _tab_3d(bundle, df_view, num_features)
    with tabs[2]:
        _tab_reduction(bundle, num_features)
    with tabs[3]:
        _tab_distributions(bundle, df_view, num_features)
    with tabs[4]:
        _tab_relationships(bundle, df_view, num_features)
    with tabs[5]:
        _tab_density(bundle, df_view, num_features)
