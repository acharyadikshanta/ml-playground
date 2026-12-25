"""Gradient Descent Playground — animate real optimization on a real cost surface.

Every number and point on this page comes from executing the gradient-descent
update rule on the active dataset:

    w <- w - alpha * dJ/dw,    b <- b - alpha * dJ/db
    J(w, b) = (1 / 2m) * sum((w*x_i + b - y_i)^2)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models.gradient_descent import (
    batch_gradient_descent,
    compute_cost,
    compute_gradients,
    mini_batch_gradient_descent,
    stochastic_gradient_descent,
)
from models.linear_regression import ManualLinearRegression
from utils.state_manager import (
    p_number_input, p_radio, p_selectbox, p_slider, p_state, split_bundle,
)
from utils.studio import training_panel
from utils.ui import (
    PLOTLY_CONFIG, apply_plot_theme, callout, dataset_bar, explanation, metric_row, page_header,
    render_chart, section, show_dataframe,
)
from utils import visualization_2d as v2

METHODS = ["Batch", "Stochastic (SGD)", "Mini-Batch"]
PALETTE = v2.PALETTE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_gd(kind: str, x: np.ndarray, y: np.ndarray, lr: float, iters: int,
            batch: int, w0: float, b0: float, rs: int):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if kind == "Batch":
            return batch_gradient_descent(x, y, w_init=w0, b_init=b0, learning_rate=lr,
                                          n_iterations=int(iters))
        if kind == "Stochastic (SGD)":
            return stochastic_gradient_descent(x, y, w_init=w0, b_init=b0, learning_rate=lr,
                                               n_iterations=int(iters), random_state=int(rs))
        return mini_batch_gradient_descent(x, y, w_init=w0, b_init=b0, learning_rate=lr,
                                           n_iterations=int(iters), batch_size=int(batch),
                                           random_state=int(rs))


def _finite(v) -> bool:
    return bool(v is not None and np.isfinite(v))


def _cost_grid(w_axis: np.ndarray, b_axis: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    W, B = np.meshgrid(w_axis, b_axis)
    # Vectorised J(w,b) = mean((w*x + b - y)^2)/2 over the grid.
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    pred = W[..., None] * x + B[..., None]
    Z = np.mean((pred - y) ** 2, axis=-1) / 2.0
    return Z


def _axis_ranges(res, ols_w: float, ols_b: float, x: np.ndarray, y: np.ndarray):
    w_vals = np.asarray(res.w_history, dtype=float)
    b_vals = np.asarray(res.b_history, dtype=float)
    w_fin = w_vals[np.isfinite(w_vals)]
    b_fin = b_vals[np.isfinite(b_vals)]
    w_span = max(abs(ols_w) * 3.0, float(np.std(w_fin)) * 3 if w_fin.size > 1 else 0.0, 2.0)
    b_span = max(abs(ols_b) * 3.0, float(np.std(y)), float(np.std(b_fin)) * 3 if b_fin.size > 1 else 0.0, 2.0)
    w_lo = min(ols_w - w_span, float(np.min(w_fin)) if w_fin.size else ols_w) - 0.2 * w_span
    w_hi = max(ols_w + w_span, float(np.max(w_fin)) if w_fin.size else ols_w) + 0.2 * w_span
    b_lo = min(ols_b - b_span, float(np.min(b_fin)) if b_fin.size else ols_b) - 0.2 * b_span
    b_hi = max(ols_b + b_span, float(np.max(b_fin)) if b_fin.size else ols_b) + 0.2 * b_span
    # Keep the surface readable even if the trajectory exploded.
    w_lo = max(w_lo, ols_w - 12 * w_span); w_hi = min(w_hi, ols_w + 12 * w_span)
    b_lo = max(b_lo, ols_b - 12 * b_span); b_hi = min(b_hi, ols_b + 12 * b_span)
    return np.linspace(w_lo, w_hi, 70), np.linspace(b_lo, b_hi, 70)


def _stable_lr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Largest eigenvalue of the MSE Hessian and the stability threshold 2/λmax."""
    m = len(x)
    H = np.array([[np.sum(x * x) / m, np.sum(x) / m],
                  [np.sum(x) / m, 1.0]])
    lam = float(np.linalg.eigvalsh(H).max())
    return lam, (2.0 / lam if lam > 0 else float("inf"))


# ---------------------------------------------------------------------------
# Plots for the current step
# ---------------------------------------------------------------------------

def _line_chart(st: dict, k: int) -> go.Figure:
    res = st["result"]
    x, y = st["x"], st["y"]
    w, b = res.w_history[k], res.b_history[k]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Training data",
                             marker=dict(size=6, color="#64748b", opacity=0.55)))
    xs = np.linspace(float(x.min()), float(x.max()), 120)
    fig.add_trace(go.Scatter(x=xs, y=w * xs + b, mode="lines", name=f"Current fit: ŷ = {w:.3f}x + {b:.3f}",
                             line=dict(color=PALETTE[1], width=4)))
    ols_w, ols_b = st["ols"]
    fig.add_trace(go.Scatter(x=xs, y=ols_w * xs + ols_b, mode="lines", name="OLS optimum",
                             line=dict(color="#111827", width=1.8, dash="dash")))
    fig.update_layout(title=f"Current regression line — {st['method']}, epoch {k}",
                      xaxis_title=st["feature"], yaxis_title=st["target"], height=430,
                      legend=dict(orientation="h", y=1.04, x=0.5, xanchor="center", yanchor="bottom"))
    return fig


def _cost_chart(st: dict, k: int) -> go.Figure:
    res = st["result"]
    costs = np.asarray(res.cost_history, dtype=float)
    epochs = np.arange(len(costs))
    fig = go.Figure()
    fin = np.isfinite(costs)
    fig.add_trace(go.Scatter(x=epochs[fin], y=costs[fin], mode="lines", name="Cost J(w,b)",
                             line=dict(color=PALETTE[0], width=3)))
    if _finite(costs[k]):
        fig.add_trace(go.Scatter(x=[k], y=[costs[k]], mode="markers", name=f"Epoch {k}",
                                 marker=dict(size=14, color=PALETTE[3], symbol="diamond",
                                             line=dict(width=1.5, color="white"))))
    fig.update_layout(title="Cost vs iteration (epoch)", xaxis_title="Iteration / epoch",
                      yaxis_title="Cost J(w,b) = ½·MSE", height=430,
                      legend=dict(orientation="h", y=1.04, x=0.5, xanchor="center", yanchor="bottom"))
    return fig


def _trajectory_chart(st: dict, k: int) -> go.Figure:
    res = st["result"]
    W, B = st["grid_w"], st["grid_b"]
    Z = st["grid_Z"]
    w_vals = np.asarray(res.w_history[: k + 1], dtype=float)
    b_vals = np.asarray(res.b_history[: k + 1], dtype=float)
    ok = np.isfinite(w_vals) & np.isfinite(b_vals)
    fig = go.Figure()
    fig.add_trace(go.Contour(x=W, y=B, z=Z, colorscale="Viridis", showscale=False, opacity=0.85,
                             contours=dict(coloring="heatmap", showlabels=False),
                             hovertemplate="w: %{x:.3f}<br>b: %{y:.3f}<br>J: %{z:.4f}<extra></extra>",
                             name="Cost contours"))
    fig.add_trace(go.Contour(x=W, y=B, z=Z, showscale=False, hoverinfo="skip", ncontours=16,
                             contours=dict(coloring="lines", showlabels=False),
                             line=dict(color="rgba(255,255,255,0.45)", width=1)))
    if ok.any():
        fig.add_trace(go.Scatter(x=w_vals[ok], y=b_vals[ok], mode="lines+markers", name="Trajectory",
                                 line=dict(color="#dc2626", width=2.5), marker=dict(size=5, color="#dc2626")))
        fig.add_trace(go.Scatter(x=[w_vals[ok][-1]], y=[b_vals[ok][-1]], mode="markers+text",
                                 text=["current"], textposition="top right", name="Current (w, b)",
                                 marker=dict(size=15, color="#facc15", symbol="star",
                                             line=dict(width=2, color="#111827"))))
    ols_w, ols_b = st["ols"]
    fig.add_trace(go.Scatter(x=[ols_w], y=[ols_b], mode="markers", name="Minimum (OLS)",
                             marker=dict(size=13, color="#16a34a", symbol="x", line=dict(width=3, color="white"))))
    fig.update_layout(title="Parameter-space trajectory over the cost contours", xaxis_title="Weight w",
                      yaxis_title="Bias b", height=470,
                      legend=dict(orientation="h", y=1.03, x=0.5, xanchor="center", yanchor="bottom"))
    return fig


def _cost_vs_weight_chart(st: dict, k: int) -> go.Figure:
    res = st["result"]
    w, b = res.w_history[k], res.b_history[k]
    w_grid = np.linspace(st["grid_w"][0], st["grid_w"][-1], 240)
    cost_w = np.mean((w_grid[:, None] * st["x"][None, :] + b - st["y"][None, :]) ** 2, axis=1) / 2.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w_grid, y=cost_w, mode="lines", name=f"J(w, b={b:.3f}) — slice at current b",
                             line=dict(color=PALETTE[0], width=3)))
    if _finite(res.cost_history[k]):
        fig.add_trace(go.Scatter(x=[w], y=[res.cost_history[k]], mode="markers+text",
                                 text=[f"  epoch {k}"], textposition="top right",
                                 marker=dict(size=14, color="#dc2626", symbol="diamond"), name="Current"))
    fig.add_vline(x=st["ols"][0], line_dash="dash", line_color="#16a34a",
                  annotation_text="w* (OLS)", annotation_position="top left")
    fig.update_layout(title="Cost vs weight (cross-section through the current bias)", xaxis_title="Weight w",
                      yaxis_title="Cost J(w, b_current)", height=430, showlegend=False)
    return fig


def _surface_3d_chart(st: dict, k: int) -> go.Figure:
    res = st["result"]
    W, B = st["grid_w"], st["grid_b"]
    Z = st["grid_Z"]
    w_vals = np.asarray(res.w_history[: k + 1], dtype=float)
    b_vals = np.asarray(res.b_history[: k + 1], dtype=float)
    c_vals = np.asarray(res.cost_history[: k + 1], dtype=float)
    ok = np.isfinite(w_vals) & np.isfinite(b_vals) & np.isfinite(c_vals)
    fig = go.Figure()
    fig.add_trace(go.Surface(x=W, y=B, z=Z, colorscale="Viridis", opacity=0.82, showscale=True,
                             colorbar=dict(title="Cost J(w,b)"), name="Cost surface",
                             contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1.2)),
                             hovertemplate="w: %{x:.3f}<br>b: %{y:.3f}<br>J: %{z:.4f}<extra></extra>"))
    if ok.any():
        fig.add_trace(go.Scatter3d(x=w_vals[ok], y=b_vals[ok], z=c_vals[ok], mode="lines+markers",
                                   name="Trajectory", line=dict(color="#dc2626", width=5),
                                   marker=dict(size=3.5, color="#dc2626")))
        fig.add_trace(go.Scatter3d(x=[w_vals[ok][-1]], y=[b_vals[ok][-1]], z=[c_vals[ok][-1]],
                                   mode="markers", name="Current (w, b, J)",
                                   marker=dict(size=9, color="#facc15", symbol="diamond",
                                               line=dict(width=2, color="#111827"))))
    ols_w, ols_b = st["ols"]
    ols_c = compute_cost(ols_w, ols_b, st["x"], st["y"])
    fig.add_trace(go.Scatter3d(x=[ols_w], y=[ols_b], z=[ols_c], mode="markers", name="Minimum (OLS)",
                               marker=dict(size=8, color="#16a34a", symbol="x", line=dict(width=3, color="white"))))
    fig.update_layout(
        title="3D cost surface J(w, b) with optimization trajectory", height=640,
        scene=dict(xaxis=dict(title="Weight w"), yaxis=dict(title="Bias b"),
                   zaxis=dict(title="Cost J(w,b)"), aspectmode="cube",
                   camera=dict(eye=dict(x=1.6, y=1.5, z=1.0))),
        margin=dict(l=10, r=10, t=70, b=10), uirevision=f"gd3d-{st['feature']}-{st['method']}",
        legend=dict(orientation="h", y=0.98, x=0.5, xanchor="center"),
    )
    return fig


# ---------------------------------------------------------------------------
# Step rendering + animation controls
# ---------------------------------------------------------------------------

def _grad_trace_line(costs: np.ndarray) -> float:
    return float(np.nanmin(costs)) if np.isfinite(costs).any() else float("nan")


def _render_step(state: dict, k: int, inside_fragment: bool) -> None:
    res = state["result"]
    total = len(res.cost_history) - 1
    costs = np.asarray(res.cost_history, dtype=float)
    w_hist = np.asarray(res.w_history, dtype=float)
    b_hist = np.asarray(res.b_history, dtype=float)
    w, b, cost = w_hist[k], b_hist[k], costs[k]

    grad_used = None
    if k >= 1 and k - 1 < len(res.epoch_gradients):
        grad_used = res.epoch_gradients[k - 1]
    with np.errstate(over="ignore", invalid="ignore"):
        gw_now, gb_now = compute_gradients(w, b, state["x"], state["y"]) if _finite(w) and _finite(b) else (np.nan, np.nan)
    lr = state["lr"]

    cards = [
        ("Epoch / step", f"{k} / {total}", "Current position along the optimization trajectory"),
        ("Current w", f"{w:.4f}", "Weight (slope)"),
        ("Current b", f"{b:.4f}", "Bias (intercept)"),
        ("Cost J(w, b)", f"{cost:.6g}" if _finite(cost) else "∞ / diverged", "½ · mean squared error on the training data"),
        ("Best cost seen", f"{_grad_trace_line(costs):.6g}" if _finite(_grad_trace_line(costs)) else "—"),
    ]
    metric_row(cards)
    if not _finite(w) or not _finite(b) or not _finite(cost):
        callout("The parameters diverged (cost became infinite/NaN). The learning rate is too large for "
                "this feature scale — press Reset and try a smaller learning rate.", "error")

    # ---- Parameter update panel ----
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("**Update that produced this state** *(real numbers from the run)*")
        if grad_used is None:
            st.markdown("- This is the initial state: `w₀`, `b₀` come from the sliders, no update applied yet.")
            prev_w = prev_b = w_prev = np.nan
        else:
            dw, db = grad_used
            prev_w, prev_b = w_hist[k - 1], b_hist[k - 1]
            st.latex(rf"\nabla J = \left(\frac{{\partial J}}{{\partial w}}, \frac{{\partial J}}{{\partial b}}\right) = ({dw:.5f},\ {db:.5f})")
            st.latex(rf"w_{{{k}}} = {prev_w:.5f} - {lr:g} \times ({dw:.5f}) = {prev_w - lr * dw:.5f}")
            st.latex(rf"b_{{{k}}} = {prev_b:.5f} - {lr:g} \times ({db:.5f}) = {prev_b - lr * db:.5f}")
            if state["method"] != "Batch":
                st.caption("For Stochastic / Mini-Batch the displayed gradient is the last mini-batch gradient "
                           "used during that epoch (each epoch = one full pass over the data).")
    with p2:
        st.markdown("**Gradient at the current state** *(full training batch)*")
        if _finite(gw_now):
            st.latex(rf"\frac{{\partial J}}{{\partial w}} = \frac{{1}}{{m}}\sum_i (\hat y_i - y_i)x_i = {gw_now:.5f}")
            st.latex(rf"\frac{{\partial J}}{{\partial b}} = \frac{{1}}{{m}}\sum_i (\hat y_i - y_i) = {gb_now:.5f}")
            st.markdown(
                f"One more **Batch** step with α = {lr:g} would move to "
                f"w = **{w - lr * gw_now:.5f}**, b = **{b - lr * gb_now:.5f}**."
            )
        else:
            st.markdown("Gradient is undefined (diverged parameters).")
        mse_now = 2 * cost if _finite(cost) else float("inf")
        st.markdown(f"Full-batch MSE at this state = **2·J = {mse_now:.6g}** (this is the cost without the ½ factor).")

    if inside_fragment:
        def _frag_chart(fig: go.Figure, key: str) -> None:
            st.plotly_chart(apply_plot_theme(fig), width="stretch", theme=None, key=key,
                            config=PLOTLY_CONFIG)

        _frag_chart(_line_chart(state, k), "gd_fig_line")
        c1, c2 = st.columns(2)
        with c1:
            _frag_chart(_cost_chart(state, k), "gd_fig_cost")
        with c2:
            _frag_chart(_cost_vs_weight_chart(state, k), "gd_fig_cw")
        _frag_chart(_trajectory_chart(state, k), "gd_fig_traj")
        _frag_chart(_surface_3d_chart(state, k), "gd_fig_surf")
    else:
        render_chart(_line_chart(state, k), key="gd_fig_line")
        c1, c2 = st.columns(2)
        with c1:
            render_chart(_cost_chart(state, k), key="gd_fig_cost")
        with c2:
            render_chart(_cost_vs_weight_chart(state, k), key="gd_fig_cw")
        render_chart(_trajectory_chart(state, k), key="gd_fig_traj")
        render_chart(_surface_3d_chart(state, k), key="gd_fig_surf")


def _cb_play() -> None:
    st_ = st.session_state.get("gd_state")
    if not st_:
        return
    total = len(st_["result"].cost_history) - 1
    step = int(st.session_state.get("gd_step", total))
    if step >= total:
        st.session_state.gd_step = 0
    st.session_state.gd_playing = True


def _cb_pause() -> None:
    st.session_state.gd_playing = False


def _cb_reset() -> None:
    st.session_state.gd_playing = False
    st.session_state.gd_step = 0


def _cb_end() -> None:
    st.session_state.gd_playing = False
    st_ = st.session_state.get("gd_state")
    if st_:
        st.session_state.gd_step = len(st_["result"].cost_history) - 1


def _cb_step(delta: int) -> None:
    st_ = st.session_state.get("gd_state")
    if not st_:
        return
    total = len(st_["result"].cost_history) - 1
    st.session_state.gd_playing = False
    st.session_state.gd_step = int(np.clip(int(st.session_state.get("gd_step", 0)) + delta, 0, total))


def _player() -> None:
    st_ = st.session_state.get("gd_state")
    if not st_:
        return
    res = st_["result"]
    total = len(res.cost_history) - 1
    step = int(np.clip(int(st.session_state.get("gd_step", total)), 0, total))
    st.session_state.gd_step = step
    playing = bool(st.session_state.get("gd_playing", False))
    speed = int(p_state("gd_speed", 8))

    # ---- animation control bar (updates the state via callbacks) ----
    c1, c2, c3, c4, c5, c6 = st.columns([1.1, 0.9, 0.9, 0.9, 0.9, 1.6])
    with c1:
        if playing:
            st.button("⏸ Pause", key="gd_btn_play", width="stretch", type="primary", on_click=_cb_pause)
        elif step >= total:
            st.button("↻ Replay", key="gd_btn_play", width="stretch", type="primary", on_click=_cb_play)
        elif step == 0:
            st.button("▶ Start", key="gd_btn_play", width="stretch", type="primary", on_click=_cb_play)
        else:
            st.button("▶ Resume", key="gd_btn_play", width="stretch", type="primary", on_click=_cb_play)
    with c2:
        st.button("⏭ Single Step", key="gd_btn_step", width="stretch", on_click=_cb_step, args=(1,))
    with c3:
        st.button("⏮ Back", key="gd_btn_back", width="stretch", on_click=_cb_step, args=(-1,))
    with c4:
        st.button("⟲ Reset", key="gd_btn_reset", width="stretch", on_click=_cb_reset)
    with c5:
        st.button("⏩ Jump to end", key="gd_btn_end", width="stretch", on_click=_cb_end)
    with c6:
        p_slider("Animation speed (steps / second)", 1, 20, key="gd_speed", default=8)

    if playing:
        # Auto-advance one step per fragment tick.
        if step < total:
            st.session_state.gd_step = step + 1
            step += 1
        else:
            st.session_state.gd_playing = False
        st.caption(f"▶ Playing at {speed} steps/second — press **Pause** to stop, or scrub with Single Step.")
    elif step >= total:
        st.caption("Finished. Press **Replay** to animate from the initial parameters, or **Reset** and "
                   "step through manually.")

    _render_step(st_, step, inside_fragment=True)


def render() -> None:
    page_header(
        "Gradient Descent",
        "The optimization engine behind most of machine learning. Watch real gradient-descent updates "
        "move (w, b) downhill on the cost surface for Batch, Stochastic and Mini-Batch variants — "
        "step by step, with the actual gradients shown at every iteration.",
        icon="⚡",
    )

    bundle_in = dataset_bar("gd", task="Regression",
                            caption="Gradient descent fits ŷ = w·x + b on one chosen feature of the "
                                    "shared regression split (training rows only).")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return

    section("1 · Data and hyperparameters")
    with st.container(border=True):
        fn = split["feature_names"]
        c0, c1, c2, c3 = st.columns([1.5, 1.3, 1, 1])
        with c0:
            feature = p_selectbox("Feature to fit (x)", fn, key="gd_feature", default=fn[0])
        with c1:
            method = p_radio("Gradient descent variant", METHODS, key="gd_method", horizontal=True, default="Batch")
        with c2:
            lr = p_slider("Learning rate α", 0.0001, 1.0, key="gd_lr", default=0.01, step=0.0001)
        with c3:
            iters = p_slider("Iterations (epochs)", 1, 500, key="gd_iters", default=100, step=1)

        d1, d2, d3, d4, d5 = st.columns(5)
        with d1:
            batch_size = p_slider("Mini-batch size", 1, 128, key="gd_bs", default=32, step=1,
                                  disabled=(method != "Mini-Batch"))
        with d2:
            w_init = p_slider("Initial weight w₀", -10.0, 10.0, key="gd_w_init", default=0.0, step=0.1)
        with d3:
            b_init = p_slider("Initial bias b₀", -10.0, 10.0, key="gd_b_init", default=0.0, step=0.1)
        with d4:
            rs = p_number_input("Random state", key="gd_rs", default=42, step=1,
                                help="Used to shuffle samples for SGD / Mini-Batch.")
        with d5:
            st.caption("")

        j = fn.index(feature)
        x_tr = np.asarray(split["X_train"][:, j], dtype=float)
        y_tr = np.asarray(split["y_train"], dtype=float).ravel()
        lam, lr_max = _stable_lr(x_tr, y_tr)
        st.caption(
            f"Training rows: **{len(x_tr)}** · target `{split['bundle']['target']}` · feature scale: "
            f"std(x) = {np.std(x_tr):.3f}.  Hessian eigenvalue λmax = **{lam:.4f}** → gradient descent is "
            f"guaranteed to converge for α < 2/λmax = **{lr_max:.5f}** (Batch)."
        )

    def _train_state(kind: str = method, lr_: float = float(lr), iters_: int = int(iters),
                     batch_: int = int(batch_size), w0: float = float(w_init), b0: float = float(b_init),
                     rs_: int = int(rs)) -> dict:
        res = _run_gd(kind, x_tr, y_tr, lr_, iters_, batch_, w0, b0, rs_)
        ols = ManualLinearRegression(fit_intercept=True).fit(x_tr.reshape(-1, 1), y_tr)
        ols_w, ols_b = float(ols.coef_[0]), float(ols.intercept_)
        w_axis, b_axis = _axis_ranges(res, ols_w, ols_b, x_tr, y_tr)
        Z = _cost_grid(w_axis, b_axis, x_tr, y_tr)
        return {
            "result": res, "x": x_tr, "y": y_tr, "feature": feature,
            "target": split["bundle"]["target"], "method": kind, "lr": lr_, "iters": iters_,
            "batch": batch_, "w0": w0, "b0": b0, "rs": rs_,
            "ols": (ols_w, ols_b), "grid_w": w_axis, "grid_b": b_axis, "grid_Z": Z,
            "lam": lam, "lr_max": lr_max, "n_train": len(x_tr),
        }

    clicked = training_panel("gd_train", "Run gradient descent",
                             note="SGD and Mini-Batch use random shuffles (random state above); Batch GD is deterministic.")
    if clicked or "gd_state" not in st.session_state:
        try:
            st.session_state.gd_state = _train_state()
            st.session_state.gd_step = len(st.session_state.gd_state["result"].cost_history) - 1
            st.session_state.gd_playing = False
        except Exception as exc:
            st.error(f"Gradient descent failed: {exc}")
            return

    st_ = st.session_state.gd_state
    res = st_["result"]
    final_cost = res.cost_history[-1]
    ols_w, ols_b = st_["ols"]
    ols_cost = compute_cost(ols_w, ols_b, st_["x"], st_["y"])
    opt_cost = float(np.nanmin(res.cost_history)) if np.isfinite(res.cost_history).any() else float("nan")
    metric_row([
        ("Variant", st_["method"]),
        ("Parameter updates", f"{res.n_updates:,}"),
        ("Final cost J", f"{final_cost:.6g}" if _finite(final_cost) else "∞ / diverged"),
        ("OLS minimum cost", f"{ols_cost:.6g}"),
        ("Best cost reached", f"{opt_cost:.6g}" if _finite(opt_cost) else "—"),
        ("Converged", "Yes" if res.converged else ("Diverged" if not _finite(final_cost) else "Not yet")),
    ])

    section("2 · Animation and live optimization state",
            "Press Start / Replay to animate the real trajectory. You can also step manually.")
    _player()

    section("3 · Compare and experiment", "Run extra experiments on the same data without losing your main run.")
    tab_cmp, tab_lr = st.tabs(["⚖️ Batch vs SGD vs Mini-Batch", "🎚️ Learning-rate experiments"])
    with tab_cmp:
        st.markdown("Run all three variants with the **same** initial parameters, learning rate, epochs "
                    "and data, then compare how each one descends.")
        if st.button("Run comparison", key="gd_compare", type="primary"):
            with st.spinner("Running Batch, SGD and Mini-Batch …"):
                rows, curves = [], {}
                for kind in METHODS:
                    r = _run_gd(kind, x_tr, y_tr, float(lr), int(iters), int(batch_size),
                                float(w_init), float(b_init), int(rs))
                    c = np.asarray(r.cost_history, dtype=float)
                    fin = bool(np.isfinite(c).all() and np.isfinite(r.w) and np.isfinite(r.b))
                    rows.append({
                        "Variant": kind, "Parameter updates": r.n_updates,
                        "Epochs": len(c) - 1,
                        "Final cost J": float(c[-1]) if np.isfinite(c[-1]) else np.inf,
                        "Best cost J": float(np.nanmin(c)) if np.isfinite(c).any() else np.inf,
                        "Final w": r.w if np.isfinite(r.w) else np.nan,
                        "Final b": r.b if np.isfinite(r.b) else np.nan,
                        "Finite / converged": "yes" if fin else "diverged",
                    })
                    curves[kind] = c
            st.session_state.gd_compare_res = {"rows": rows, "curves": curves,
                                           "cfg": (feature, float(lr), int(iters), int(batch_size), float(w_init), float(b_init), int(rs))}
        if st.session_state.get("gd_compare_res"):
            data = st.session_state.gd_compare_res
            fig = go.Figure()
            for i, (kind, c) in enumerate(data["curves"].items()):
                ep = np.arange(len(c))
                m = np.isfinite(c)
                fig.add_trace(go.Scatter(x=ep[m], y=c[m], mode="lines+markers", name=kind,
                                         line=dict(color=PALETTE[i % len(PALETTE)], width=2.5),
                                         marker=dict(size=4)))
            fig.update_layout(title="Cost curves of the three variants (identical settings)",
                              xaxis_title="Epoch", yaxis_title="Cost J(w,b)", height=460,
                              legend=dict(orientation="h", y=1.03, x=0.5, xanchor="center"))
            render_chart(fig, key="gd_cmp_curves")
            df = pd.DataFrame(data["rows"])
            for col in ("Final cost J", "Best cost J", "Final w", "Final b"):
                df[col] = pd.to_numeric(df[col], errors="coerce").round(5)
            show_dataframe(df)
            st.caption("Batch GD takes one smooth but expensive step per epoch (full dataset per update). "
                       "SGD takes one noisy step per training example, Mini-Batch one step per small batch — "
                       "far more parameter updates for the same number of epochs, with more oscillation.")
        else:
            st.info("Press **Run comparison** to compute all three variants.")

    with tab_lr:
        st.markdown(
            "Each run below uses **Batch** gradient descent from the same w₀, b₀ for the same number of "
            "iterations, changing only the learning rate α. Then try the automatically chosen "
            "**too small / good / too large** presets derived from 2/λmax."
        )
        lr_choices = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0]
        from utils.state_manager import p_multiselect
        chosen = p_multiselect("Learning rates to compare", lr_choices, key="gd_lr_exp",
                               default=[0.001, 0.01, 0.1, 1.0])
        b1, b2, _ = st.columns([1.2, 1.2, 2])
        with b1:
            run_lr = st.button("Run learning-rate experiments", key="gd_lr_run", type="primary", width="stretch")
        with b2:
            run_auto = st.button("Run auto presets (too small / good / too large)", key="gd_lr_auto",
                                 width="stretch",
                                 help="Uses α = 0.05/λmax, 1/λmax and 2.5/λmax from the Hessian of the MSE cost.")
        if run_lr:
            lrs = sorted(float(v) for v in chosen)
            out = {}
            for v in lrs:
                r = _run_gd("Batch", x_tr, y_tr, v, int(iters), 1, float(w_init), float(b_init), int(rs))
                out[v] = r
            st.session_state.gd_lr_res = {"kind": "chosen", "lrs": lrs, "results": out,
                                          "feature": feature, "iters": int(iters)}
        if run_auto:
            presets = {
                f"too small · α = 0.05/λmax = {0.05 / lam:.5g}": 0.05 / lam,
                f"just right · α = 1/λmax = {1 / lam:.5g}": 1.0 / lam,
                f"too large · α = 2.5/λmax = {2.5 / lam:.5g}": 2.5 / lam,
            }
            out = {}
            for label, v in presets.items():
                out[label] = _run_gd("Batch", x_tr, y_tr, float(v), int(iters), 1,
                                     float(w_init), float(b_init), int(rs))
                out[label].lr_value = float(v)
            st.session_state.gd_lr_res = {"kind": "auto", "lrs": list(presets.values()),
                                          "results": out, "feature": feature, "iters": int(iters),
                                          "lam": lam}
        lr_res = st.session_state.get("gd_lr_res")
        if lr_res:
            if lr_res.get("feature") != feature:
                st.info("The stored learning-rate experiment was run on a different feature. Re-run the "
                        "experiment to refresh it for the current selection.")
            fig = go.Figure()
            rows = []
            use_log = len(lr_res["lrs"]) > 1
            for i, (key, r) in enumerate(lr_res["results"].items()):
                c = np.asarray(r.cost_history, dtype=float)
                ep = np.arange(len(c))
                m = np.isfinite(c)
                name = key if lr_res["kind"] == "auto" else f"α = {key:g}"
                fig.add_trace(go.Scatter(x=ep[m], y=c[m], mode="lines", name=name,
                                         line=dict(color=PALETTE[i % len(PALETTE)], width=2.5)))
                rows.append({
                    "Run": name,
                    "α": lr_res["lrs"][i],
                    "Final cost J": float(c[-1]) if np.isfinite(c[-1]) else np.inf,
                    "Best cost J": float(np.nanmin(c)) if np.isfinite(c).any() else np.inf,
                    "Epochs completed": len(c) - 1,
                    "Final w": r.w, "Final b": r.b,
                    "Outcome": ("diverged" if not (np.isfinite(r.w) and np.isfinite(r.b) and np.isfinite(c[-1]))
                                else ("converged" if r.converged else "still decreasing / oscillating")),
                })
            fig.update_layout(title="Cost curves for different learning rates", xaxis_title="Epoch",
                              yaxis_title="Cost J(w,b)", height=480,
                              legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
            render_chart(fig, key="gd_lr_curves")
            if use_log:
                fig2 = go.Figure()
                for i, (key, r) in enumerate(lr_res["results"].items()):
                    c = np.asarray(r.cost_history, dtype=float)
                    ep = np.arange(len(c))
                    m = np.isfinite(c) & (c > 0)
                    name = key if lr_res["kind"] == "auto" else f"α = {key:g}"
                    fig2.add_trace(go.Scatter(x=ep[m], y=c[m], mode="lines", name=name,
                                              line=dict(color=PALETTE[i % len(PALETTE)], width=2.5)))
                fig2.update_layout(title="Same curves on a logarithmic cost axis (makes convergence speed "
                                         "comparable)", xaxis_title="Epoch", yaxis_title="Cost J (log scale)",
                                   yaxis_type="log", height=420, showlegend=False)
                render_chart(fig2, key="gd_lr_curves_log")
            df = pd.DataFrame(rows)
            for col in ("α", "Final cost J", "Best cost J", "Final w", "Final b"):
                df[col] = pd.to_numeric(df[col], errors="coerce").round(6)
            show_dataframe(df)
            if lr_res["kind"] == "auto":
                st.markdown(
                    f"- **Too small (0.05/λmax):** the cost decreases monotonically but very slowly — "
                    f"after {lr_res['iters']} iterations it is still far from the minimum.\n"
                    f"- **Just right (1/λmax):** for a quadratic cost this is the optimal fixed step; it "
                    f"jumps straight to the minimum in one step along each eigen-direction.\n"
                    f"- **Too large (2.5/λmax):** each step overshoots the valley and the cost oscillates "
                    f"and explodes (α > 2/λmax is unstable).\n- Here λmax = **{lam:.4f}**, so the stability "
                    f"limit is α < **{lr_max:.5f}**."
                )
        else:
            st.info("Choose learning rates and press **Run learning-rate experiments**, or run the automatic "
                    "presets.")

    explanation(r"""
### Gradient Descent — the mathematics on this page

**Model.** $\hat{y}_i = w x_i + b$ for one feature.

**Cost (half mean-squared error).**
$$J(w,b) = \frac{1}{2m}\sum_{i=1}^{m}\big(w x_i + b - y_i\big)^2$$

**Gradients** (derived by the chain rule):
$$\frac{\partial J}{\partial w} = \frac{1}{m}\sum_{i=1}^{m}\big(\hat{y}_i - y_i\big)x_i,
\qquad
\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\big(\hat{y}_i - y_i\big)$$
The gradient points uphill; moving **against** it reduces the cost.

**Update rule** with learning rate $\alpha$:
$$w \leftarrow w - \alpha\,\frac{\partial J}{\partial w}, \qquad
b \leftarrow b - \alpha\,\frac{\partial J}{\partial b}$$

**Three variants** (one *epoch* = one pass over the training data):
| Variant | Gradient computed on | Updates per epoch |
|---|---|---|
| Batch GD | all $m$ examples | 1 |
| Stochastic GD | 1 random example | $m$ |
| Mini-Batch GD | a random batch of size $B$ | $\lceil m/B \rceil$ |

Batch GD gives the exact gradient (smooth, deterministic curves). SGD and Mini-Batch use noisy
estimates — one example or one batch — so they are much cheaper per update but jitter around the minimum.

**Why the two curves look like parabolas.** For fixed $b$, $J$ is a convex quadratic in $w$;
for fixed $w$ it is a convex quadratic in $b$. Over $(w,b)$ it is a convex paraboloid
$J(w,b) = \tfrac12 [w\ b]\,H\,[w\ b]^\top + \dots$ with Hessian
$$H = \frac1m \begin{bmatrix}\sum x_i^2 & \sum x_i \\ \sum x_i & m\end{bmatrix}$$
Its largest eigenvalue $\lambda_{\max}$ controls the algorithm: gradient descent converges for
$0 < \alpha < 2/\lambda_{\max}$. Small $\alpha$ → many tiny steps; $\alpha \approx 1/\lambda_{\max}$ →
fastest stable convergence; $\alpha > 2/\lambda_{\max}$ → each step overshoots the minimum and the
parameters/cost diverge. Feature scaling changes $\lambda_{\max}$ — that is why unscaled features may need
a very small learning rate.

**The minimum** is the ordinary least-squares solution where both partial derivatives are zero.
For one feature: $w^* = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sum (x_i-\bar x)^2}$, $b^* = \bar y - w^*\bar x$.
""")


if __name__ == "__main__":
    render()
