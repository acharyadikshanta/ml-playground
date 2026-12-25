"""Linear Regression — fit a line, inspect residuals and compare with scikit-learn."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

from models.linear_regression import ManualLinearRegression
from utils.metrics import regression_metrics
from utils.state_manager import p_checkbox, p_selectbox, p_slider, split_bundle
from utils.studio import (
    auto_train, data_signature, fit_model, render_results, stale_notice, training_panel, _signature,
)
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2


def _manual_cost(w: float, b: float, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((w * x + b - y) ** 2) / 2.0)


def _manual_section(split: dict, key_prefix: str = "lr") -> dict:
    """Manual w/b panel for a single chosen feature. Returns state used by views."""
    b = split["bundle"]
    task_names = b["feature_names"]
    Xtr, Xte = split["X_train"], split["X_test"]
    ytr, yte = split["y_train"], split["y_test"]
    feat = p_selectbox("Feature used for the manual line", task_names, key="lr_manual_feature",
                       default=task_names[0])
    j = task_names.index(feat)
    x_tr, x_te = Xtr[:, j], Xte[:, j]
    ols = ManualLinearRegression(fit_intercept=True).fit(x_tr.reshape(-1, 1), ytr)
    best_w, best_b = float(ols.coef_[0]), float(ols.intercept_)
    span = max(2.0, float(np.nanmax(np.abs(np.r_[best_w, x_tr]))) if len(x_tr) else 2.0)
    w_lim = float(max(10.0, round(span * 2)))
    b_lim = float(max(10.0, round(float(np.nanmax(np.abs(ytr))) + 5)))
    c1, c2, c3 = st.columns([1.3, 1.3, 1])
    with c1:
        w = p_slider("Slope (w)", -w_lim, w_lim, key="lr_w", default=1.0, step=0.1)
    with c2:
        intercept = p_slider("Intercept (b)", -b_lim, b_lim, key="lr_b", default=0.0, step=0.1)
    with c3:
        show_resid = p_checkbox("Show residual lines", key="lr_resid", default=True)
    y_pred = w * x_te + intercept
    m = regression_metrics(yte, y_pred)
    cost = _manual_cost(w, intercept, x_tr, ytr)
    best_cost = _manual_cost(best_w, best_b, x_tr, ytr)
    return {
        "feat": feat, "j": j, "x_tr": x_tr, "x_te": x_te, "y_tr": ytr, "y_te": yte,
        "w": float(w), "b": float(intercept), "best_w": best_w, "best_b": best_b,
        "show_resid": bool(show_resid), "metrics": m, "cost": cost, "best_cost": best_cost,
        "train_metrics": regression_metrics(ytr, w * x_tr + intercept),
    }


def _manual_view(split: dict, man: dict, key_prefix: str) -> None:
    x_te, y_te = man["x_te"], man["y_te"]
    x_tr, y_tr = man["x_tr"], man["y_tr"]
    w, b = man["w"], man["b"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_tr, y=y_tr, mode="markers", name="Training data",
                             marker=dict(size=7, color="#94a3b8", opacity=0.6)))
    fig.add_trace(go.Scatter(x=x_te, y=y_te, mode="markers", name="Test data",
                             marker=dict(size=9, color=v2.PALETTE[0], opacity=0.9,
                                         line=dict(width=0.8, color="white"))))
    xs = np.linspace(float(min(x_tr.min(), x_te.min())), float(max(x_tr.max(), x_te.max())), 150)
    fig.add_trace(go.Scatter(x=xs, y=w * xs + b, mode="lines", name=f"Your line: ŷ = {w:.2f}x + {b:.2f}",
                             line=dict(color=v2.PALETTE[1], width=4)))
    fig.add_trace(go.Scatter(x=xs, y=man["best_w"] * xs + man["best_b"], mode="lines",
                             name=f"Least-squares fit: ŷ = {man['best_w']:.3f}x + {man['best_b']:.3f}",
                             line=dict(color="#111827", width=2.5, dash="dash")))
    if man["show_resid"]:
        ex, ey = [], []
        for xi, yi in zip(x_te, y_te):
            ex += [xi, xi, None]
            ey += [yi, w * xi + b, None]
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", name="Residuals (test)",
                                 line=dict(color="#dc2626", width=1.5), opacity=0.7, hoverinfo="skip"))
    fig.update_layout(title=f"Manual line on '{man['feat']}' — drag the sliders to move it",
                      xaxis_title=man["feat"], yaxis_title=split["bundle"]["target"], height=540,
                      legend=dict(orientation="h", y=1.04, x=0.5, xanchor="center", yanchor="bottom"))
    render_chart(fig, key=f"{key_prefix}_manual_plot")


def _cost_view(split: dict, man: dict) -> None:
    x_tr, y_tr = man["x_tr"], man["y_tr"]
    fig = go.Figure()
    c1, c2 = st.columns(2)
    with c1:
        a = max(0.2, abs(man["best_w"]) * 3 + 1)
        ws = np.linspace(man["best_w"] - a, man["best_w"] + a, 240)
        costs = [_manual_cost(wv, man["b"], x_tr, y_tr) for wv in ws]
        fig.add_trace(go.Scatter(x=ws, y=costs, mode="lines", name=f"Cost J(w, b={man['b']:.2f})",
                                 line=dict(color=v2.PALETTE[0], width=3)))
        fig.add_trace(go.Scatter(x=[man["w"]], y=[man["cost"]], mode="markers+text",
                                 text=[f"  your w = {man['w']:.2f}"], textposition="top center",
                                 marker=dict(size=13, color="#dc2626", symbol="diamond"),
                                 name="Current position"))
        fig.add_trace(go.Scatter(x=[man["best_w"]], y=[man["best_cost"]], mode="markers",
                                 marker=dict(size=11, color="#16a34a", symbol="star"),
                                 name="Minimum (OLS)"))
        fig.update_layout(title="Cost vs weight (bias fixed)", xaxis_title="w (slope)",
                          yaxis_title="MSE cost  J(w, b)", height=400)
        render_chart(fig, key="lr_cost_w")
    with c2:
        bb = np.linspace(man["best_b"] - 10, man["best_b"] + 10, 240)
        costs = [_manual_cost(man["w"], bv, x_tr, y_tr) for bv in bb]
        fig2 = go.Figure(go.Scatter(x=bb, y=costs, mode="lines", name="Cost", line=dict(color=v2.PALETTE[2], width=3)))
        fig2.add_trace(go.Scatter(x=[man["b"]], y=[man["cost"]], mode="markers",
                                  marker=dict(size=13, color="#dc2626", symbol="diamond"), name="Current"))
        fig2.add_trace(go.Scatter(x=[man["best_b"]], y=[man["best_cost"]], mode="markers",
                                  marker=dict(size=11, color="#111827", symbol="star"), name="Minimum (OLS)"))
        fig2.update_layout(title="Cost vs intercept (slope fixed)", xaxis_title="b (intercept)",
                           yaxis_title="MSE cost  J(w, b)", height=400)
        render_chart(fig2, key="lr_cost_b")
    st.caption("Both curves are parabolas: for a fixed bias the cost is a convex quadratic in w, and vice "
               "versa. The minimum sits where the gradient is zero — the least-squares solution.")


def render() -> None:
    page_header(
        "Linear Regression",
        "Fit a straight line (or hyperplane) that minimises the squared error between predictions and "
        "the actual target. Start with a manual line, compare it with the least-squares solution and "
        "scikit-learn, then explore the full model in 2D and 3D.",
        icon="📈",
    )

    bundle_in = dataset_bar("lr", task="Regression",
                            caption="Regression datasets only — the selector follows the shared dataset.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return

    section("Manual line", "Two parameters, one feature: move the line and watch the residuals and the cost.")
    with st.container(border=True):
        man = _manual_section(split)
        metric_row([
            ("Your MAE (test)", f"{man['metrics']['mae']:.3f}"),
            ("Your MSE (test)", f"{man['metrics']['mse']:.3f}"),
            ("Your RMSE (test)", f"{man['metrics']['rmse']:.3f}"),
            ("Your R² (test)", f"{man['metrics']['r2']:.3f}"),
            ("Cost J(w,b) (train)", f"{man['cost']:.3f}", None, None),
        ])
        st.caption(
            f"Least-squares optimum for `{man['feat']}`: w = **{man['best_w']:.4f}**, "
            f"b = **{man['best_b']:.4f}** with cost **{man['best_cost']:.4f}**.  "
            f"MRR: residuals = y − ŷ; cost J(w,b) = (1/2m) Σ (ŷᵢ − yᵢ)²."
        )

    section("Model on all features", "scikit-learn LinearRegression trained on every selected feature, "
                                     "configured with the shared split and scaling settings.")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            fit_intercept = p_checkbox("Fit intercept", key="lr_fit_intercept_v2", default=True)
        with c2:
            use_manual = p_checkbox("Use manual normal-equation implementation", key="lr_manual", default=False,
                                    help="Compare scikit-learn with our from-scratch closed-form solver on the "
                                         "same training data.")
        with c3:
            pass

    hyper = f"fit_intercept={fit_intercept}|manual={use_manual}"
    full_sig = _signature(data_signature(split), hyper)

    def train():
        if use_manual:
            est = ManualLinearRegression(fit_intercept=bool(fit_intercept))
        else:
            est = LinearRegression(fit_intercept=bool(fit_intercept))
        fit_model("lr", "ManualLinearRegression" if use_manual else "LinearRegression", est,
                  task="Regression", split=split, hyper=hyper,
                  extras={"target": split["bundle"]["target"]})

    clicked = training_panel("lr_train", "Train model",
                             note="The trained model above uses all selected features; the manual line "
                                  "uses the single feature chosen in the previous panel.")
    if clicked or st.session_state.get("lr_bundle") is None or \
            st.session_state.get("lr_ds_sig") != data_signature(split):
        try:
            train()
            st.session_state["lr_ds_sig"] = data_signature(split)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["lr_bundle"]
    stale_notice(bundle, full_sig)
    est = bundle.estimator
    coef = np.asarray(est.coef_).ravel()
    terms = " + ".join(f"{c:.3f}·{n}" for c, n in zip(coef, bundle.feature_names))
    st.markdown(f"**Fitted equation:** ŷ = {float(np.ravel(est.intercept_)[0]):.3f} + {terms}")
    with st.expander("Coefficients (weights) and interpretation", expanded=False):
        tbl = pd.DataFrame({"Feature": bundle.feature_names, "Coefficient": coef}).round(4)
        tbl.loc[len(tbl)] = ["intercept", float(np.ravel(est.intercept_)[0])]
        show_dataframe(tbl)
        render_chart(v2.coefficient_bar(coef, bundle.feature_names, float(np.ravel(est.intercept_)[0])),
                     key="lr_coef")

    section("Results", "Metrics on the test split, followed by the 2D/3D Visualization Studio.")
    render_results(bundle, "lr", metrics_cards=False, extra_tabs=[
        ("📏 Manual line vs least squares", lambda: _manual_view(split, man, "lr")),
        ("🧮 Cost vs weight", lambda: _cost_view(split, man)),
        ("⚖️ Manual vs scikit-learn", lambda: _compare_view(split, man, bundle)),
        ("📉 Residuals & learning curve", lambda: _all_residuals(bundle, "lr")),
    ])

    explanation(r"""
### Linear Regression

**Model.** With features $x_1,\dots,x_d$ and parameters $w$ (slope / weights) and $b$ (intercept / bias):
$$\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b = w^\top x + b$$
For a single feature this is the familiar line $\hat{y} = w x + b$: **w** is how much $\hat{y}$ changes when $x$ increases by 1, **b** is the prediction when $x = 0$.

**Residual.** $e_i = y_i - \hat{y}_i$ is the signed vertical distance from observation $i$ to the line (positive = under-prediction).

**Cost function — Mean Squared Error.**
$$J(w,b) = \frac{1}{2m}\sum_{i=1}^{m}\left(\hat{y}_i - y_i\right)^2 = \frac{1}{2m}\sum_{i=1}^{m}\left(w x_i + b - y_i\right)^2$$
Minimising $J$ is **ordinary least squares (OLS)**: large errors are penalised quadratically,
so the line prefers many small residuals over one huge one. The factor $\frac12$ makes the derivative clean.

**Closed-form solution (normal equations).** Setting the gradients to zero gives
$$\frac{\partial J}{\partial w} = \frac{1}{m}\sum_i (\hat{y}_i - y_i)x_i = 0, \qquad
\frac{\partial J}{\partial b} = \frac{1}{m}\sum_i (\hat{y}_i - y_i) = 0$$
$$\Rightarrow \quad w = \frac{\sum_i (x_i-\bar{x})(y_i-\bar{y})}{\sum_i (x_i-\bar{x})^2}, \qquad b = \bar{y} - w\bar{x}$$
With several features the same conditions give the normal equations $\theta = (X^\top X)^{-1} X^\top y$.

**Evaluation metrics** (lower is better except $R^2$):
- **MAE** = $\frac1m\sum |y_i-\hat{y}_i|$ — average absolute error, same units as $y$, robust to outliers.
- **MSE** = $\frac1m\sum (y_i-\hat{y}_i)^2$ — squared units, punishes large errors strongly.
- **RMSE** = $\sqrt{\text{MSE}}$ — back in target units, still sensitive to large errors.
- **$R^2$** = $1 - \frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}$ — fraction of the target's variance explained (1 = perfect, 0 = no better than predicting the mean, negative = worse).

**Assumptions worth checking in the residual plots.** Linearity (no curve in residuals), constant
variance (no funnel shape), and roughly symmetric residuals. Correlated features inflate coefficient
variance (multicollinearity) even though predictions may stay accurate.
""")


# ---------------------------------------------------------------------------
# Extra views
# ---------------------------------------------------------------------------

def _compare_view(split: dict, man: dict, bundle) -> None:
    """Side-by-side: manual line, OLS on the same feature, sklearn 1-feature, sklearn all-features."""
    feat, j = man["feat"], man["j"]
    Xtr, Xte, ytr, yte = split["X_train"], split["X_test"], split["y_train"], split["y_test"]
    x_tr, x_te = Xtr[:, j].reshape(-1, 1), Xte[:, j].reshape(-1, 1)
    manual_norm = ManualLinearRegression(fit_intercept=True).fit(x_tr, split["y_train"])
    sk_single = LinearRegression().fit(x_tr, split["y_train"])
    rows = []

    def add(name, model, X_eval, scale=None, w=None, b=None):
        Xs = X_eval if scale is None else scale.transform(X_eval)
        yp = model.predict(Xs)
        m = regression_metrics(yte, yp)
        coef = np.asarray(model.coef_).ravel()
        rows.append({
            "Approach": name,
            "Slope w (1 feature)": w if w is not None else (float(coef[0]) if len(coef) == 1 else "—"),
            "Intercept b": b if b is not None else (float(np.ravel(model.intercept_)[0]) if len(coef) == 1 else "—"),
            "MAE": m["mae"], "MSE": m["mse"], "RMSE": m["rmse"], "R²": m["r2"],
        })

    yp = man["w"] * x_te.ravel() + man["b"]
    m = regression_metrics(yte, yp)
    rows.append({"Approach": "Your manual sliders", "Slope w (1 feature)": man["w"], "Intercept b": man["b"],
                 "MAE": m["mae"], "MSE": m["mse"], "RMSE": m["rmse"], "R²": m["r2"]})
    add("Manual OLS (normal equations, 1 feature)", manual_norm, x_te, w=float(manual_norm.coef_[0]),
        b=float(manual_norm.intercept_))
    add("scikit-learn LinearRegression (1 feature)", sk_single, x_te, w=float(sk_single.coef_[0]),
        b=float(sk_single.intercept_))
    df = pd.DataFrame(rows)
    num = df.select_dtypes(include="number").columns
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").round(4)
    show_dataframe(df)
    st.caption("Same train/test split for every row. The manual OLS and scikit-learn on one feature should "
               "agree to numerical precision — they solve the same least-squares problem. The full model "
               "uses all features and is the one plotted in the 2D/3D studio.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Manual OLS test R²", f"{regression_metrics(yte, manual_norm.predict(x_te))['r2']:.4f}")
    with c2:
        st.metric("scikit-learn (1 feature) test R²", f"{regression_metrics(yte, sk_single.predict(x_te))['r2']:.4f}")
    with c3:
        st.metric("Full model test R²", f"{bundle.metrics['r2']:.4f}")
    # Grouped bar of test metrics
    fig = go.Figure()
    metric_names = ["MAE", "MSE", "RMSE"]
    for i, r in enumerate(rows):
        vals = [r["MAE"], r["MSE"], r["RMSE"]]
        fig.add_trace(go.Bar(x=metric_names, y=vals, name=r["Approach"], marker_color=v2.PALETTE[i % len(v2.PALETTE)]))
    fig.update_layout(title="Error comparison on the test set (lower is better)", barmode="group", height=400,
                      yaxis_title="Error")
    render_chart(fig, key="lr_compare_bars")


def _all_residuals(bundle, key_prefix: str) -> None:
    from utils.studio import residual_plot, residual_histogram, learning_curve_figure
    c1, c2 = st.columns(2)
    with c1:
        render_chart(residual_plot(bundle.y_test, bundle.y_pred_test, "Full model — test residuals"),
                     key=f"{key_prefix}_resid_test")
    with c2:
        render_chart(residual_histogram(bundle.y_test, bundle.y_pred_test, "Full model — residual distribution"),
                     key=f"{key_prefix}_resid_hist")
    fig = learning_curve_figure(bundle, key_prefix, cv=5)
    if fig is not None:
        render_chart(fig, key=f"{key_prefix}_lc")
