"""XGBoost — gradient boosting explained through losses, rounds and decision regions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from utils.state_manager import p_number_input, p_selectbox, p_slider, split_bundle
from utils.studio import (
    data_signature, fit_model, render_results, stale_notice, standard_diagnostics,
    training_panel, _signature,
)
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2


def _xgb_params(est_like: dict, n_classes: int, rs: int = 42) -> dict:
    return dict(
        n_estimators=int(est_like["n_estimators"]), learning_rate=float(est_like["learning_rate"]),
        max_depth=int(est_like["max_depth"]), subsample=float(est_like["subsample"]),
        colsample_bytree=float(est_like["colsample_bytree"]), min_child_weight=float(est_like["min_child_weight"]),
        gamma=float(est_like["gamma"]), reg_alpha=float(est_like["reg_alpha"]), reg_lambda=float(est_like["reg_lambda"]),
        objective="binary:logistic" if n_classes == 2 else "multi:softprob",
        eval_metric="logloss" if n_classes == 2 else "mlogloss",
        random_state=int(rs), n_jobs=4, verbosity=0, tree_method="hist",
    )


def _meta(bundle) -> dict:
    return bundle.extras["xgb_params"]


# ---------------------------------------------------------------------------
# Boosting progression round by round
# ---------------------------------------------------------------------------

def _use_best_round(bundle, best_round: int, key_prefix: str) -> None:
    est = bundle.estimator
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    rng = int(best_round)
    try:
        yp = est.predict(Xte, iteration_range=(0, rng))
    except Exception as exc:
        st.info(f"This XGBoost version does not support per-round prediction ({exc}).")
        return
    from sklearn.metrics import accuracy_score
    acc = accuracy_score(bundle.y_test, yp)
    metric_row([
        ("Boosted rounds selected", f"{rng} / {est.n_estimators}"),
        ("Test accuracy at this round", f"{acc:.4f}"),
        ("Test accuracy with all rounds", f"{bundle.metrics['accuracy']:.4f}"),
    ])
    st.caption("The loss curves above were computed on a validation split carved out of the **training** data, so "
               "choosing a stopping round from them does not peek at the test set. The accuracy card then applies "
               "that round choice to the test set through `iteration_range` — no retraining.")


def _progression_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    split = bundle.extras["split"]
    scaler = split.get("scaler")
    Xtr = split["X_train_scaled"] if scaler is not None else split["X_train"]
    Xte = split["X_test_scaled"] if scaler is not None else split["X_test"]
    total = int(est.n_estimators)
    c1, c2 = st.columns([1.6, 1])
    with c1:
        st.markdown("**How the ensemble improves as trees are added.** The model above is a sum of trees "
                    "$\\hat{y} = \\sum_{k=1}^{K} \\eta\\, f_k(x)$. Predicting with only the first $k$ trees "
                    "(`iteration_range=(0, k)`) shows the actual contribution of each boosting round.")
    with c2:
        step = p_slider("Round step", 1, max(1, total // 4), key="xgb_prog_step", default=max(1, total // 50),
                        step=1)
    rounds = sorted(set(list(range(int(step), total + 1, int(step))) + [total]))
    from sklearn.metrics import accuracy_score, log_loss
    rows = []
    for k in rounds:
        try:
            yp = est.predict(Xte, iteration_range=(0, k))
            pp = est.predict_proba(Xte, iteration_range=(0, k))
        except Exception as exc:
            st.info(f"Per-round prediction is not available in this XGBoost version: {exc}")
            return
        rows.append({"Boosting round": k, "Train accuracy": accuracy_score(bundle.y_train, est.predict(Xtr, iteration_range=(0, k))),
                     "Test accuracy": accuracy_score(bundle.y_test, yp),
                     "Test log-loss": log_loss(bundle.y_test, np.clip(pp, 1e-7, 1), labels=list(range(len(bundle.class_names))))})
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Boosting round"], y=df["Test accuracy"], mode="lines+markers", name="Test accuracy",
                             line=dict(color=v2.PALETTE[0], width=3)))
    fig.add_trace(go.Scatter(x=df["Boosting round"], y=df["Train accuracy"], mode="lines", name="Train accuracy",
                             line=dict(color=v2.PALETTE[2], width=2.5, dash="dot")))
    fig.update_layout(title="Accuracy after k boosting rounds (test set)", xaxis_title="Number of trees k",
                      yaxis_title="Accuracy", height=420,
                      legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
    render_chart(fig, key=f"{key_prefix}_xgb_prog_acc")
    fig2 = go.Figure(go.Scatter(x=df["Boosting round"], y=df["Test log-loss"], mode="lines+markers",
                                line=dict(color=v2.PALETTE[3], width=3), name="Test log-loss"))
    fig2.update_layout(title="Test log-loss after k boosting rounds (lower is better)", xaxis_title="Number of trees k",
                       yaxis_title="Log-loss", height=360, showlegend=False)
    render_chart(fig2, key=f"{key_prefix}_xgb_prog_loss")

    # Decision regions at a few rounds on two chosen features
    fn = bundle.feature_names
    d1, d2, d3 = st.columns([1.2, 1.2, 1])
    with d1:
        fx = p_selectbox("Region feature X", fn, key="xgb_prog_fx", default=fn[0])
    with d2:
        fy = p_selectbox("Region feature Y", fn, key="xgb_prog_fy", default=fn[1] if len(fn) > 1 else fn[0])
    with d3:
        n_panels = p_slider("Number of snapshots", 2, 4, key="xgb_prog_panels", default=4, step=1)
    ix, iy = fn.index(fx), fn.index(fy)
    if total >= int(n_panels):
        ks = sorted(set(np.linspace(1, total, int(n_panels)).round().astype(int).tolist()))
    else:
        ks = list(range(1, total + 1))
    ref = np.median(bundle.X_train, axis=0)

    def make_predict(k: int):
        def _pred(X_raw):
            Xs = scaler.transform(np.asarray(X_raw, dtype=float)) if scaler is not None else np.asarray(X_raw, dtype=float)
            return est.predict(Xs, iteration_range=(0, k))
        return _pred

    st.markdown(f"**Decision regions after k = {', '.join(str(k) for k in ks)} trees** (features `{fx}` vs `{fy}`, "
                "all other features held at their training median). Early trees capture the coarse structure; "
                "later trees bend the boundary where residuals remain.")
    cols = st.columns(2)
    for i, k in enumerate(ks):
        with cols[i % 2]:
            figk = v2.decision_slice_2d(make_predict(k), bundle.X_train, bundle.y_train, bundle.X_test,
                                        bundle.y_test, ix, iy, fn, [str(c) for c in bundle.class_names],
                                        mode="regions", n_grid=32, ref_values=ref, point_size=4,
                                        title=f"After {k} boosting round{'s' if k > 1 else ''}", height=360)
            render_chart(figk, key=f"{key_prefix}_xgb_prog_regions_{k}")


# ---------------------------------------------------------------------------
# Train vs validation loss during boosting
# ---------------------------------------------------------------------------

def _loss_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    split = bundle.extras["split"]
    scaler = split.get("scaler")
    Xtr = split["X_train_scaled"] if scaler is not None else split["X_train"]
    Xte = split["X_test_scaled"] if scaler is not None else split["X_test"]
    meta = _meta(bundle)
    n_classes = len(bundle.class_names)
    c1, c2, c3 = st.columns([1.3, 1.6, 0.9])
    with c1:
        lr_default = [v for v in (0.03, 0.1, 0.3) if v <= meta["learning_rate"] * 3 + 0.3][:3]
        from utils.state_manager import p_multiselect
        lrs = p_multiselect("Learning rates η to compare", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5],
                            key="xgb_loss_lrs", default=[0.05, 0.1, 0.3],
                            help="Each curve trains a fresh booster with this η for the same number of rounds and "
                                 "records loss on a validation split carved from the training data.")
    with c2:
        st.markdown("**Training vs validation loss per boosting round.** A validation split (stratified 20%) is "
                    "held out of the *training* data; the test split is never touched. Watch where validation loss "
                    "stops falling — that is where early stopping would cut the ensemble.")
    with c3:
        run = st.button("Run loss experiment", key="xgb_exp", type="primary", width="stretch")
    from sklearn.metrics import log_loss, accuracy_score
    val_rows = []
    curves = {}
    cache_key = f"xgb_loss_{bundle.signature}_{'-'.join(str(v) for v in sorted(lrs))}"
    if run or cache_key not in st.session_state:
        if not lrs:
            st.warning("Choose at least one learning rate.")
            return
        try:
            X_fit, X_val, y_fit, y_val = train_test_split(
                Xtr, bundle.y_train, test_size=0.2, random_state=42,
                stratify=bundle.y_train if np.bincount(bundle.y_train.astype(int)).min() >= 2 else None)
        except Exception:
            X_fit, X_val, y_fit, y_val = train_test_split(Xtr, bundle.y_train, test_size=0.2, random_state=42)
        with st.spinner("Boosting and recording train/validation loss …"):
            for lr in sorted(float(v) for v in lrs):
                params = _xgb_params(meta, n_classes)
                params.update(learning_rate=lr)
                m = XGBClassifier(**params)
                m.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_val, y_val)], verbose=False)
                ev = m.evals_result()
                metric_name = "logloss" if n_classes == 2 else "mlogloss"
                tr = ev["validation_0"][metric_name]
                va = ev["validation_1"][metric_name]
                best = int(np.argmin(va)) + 1
                curves[lr] = {"train": tr, "val": va, "best": best}
                val_rows.append({
                    "Learning rate η": lr, "Rounds": len(tr), "Train loss (final)": tr[-1], "Val loss (final)": va[-1],
                    "Best val loss": min(va), "Best round": best,
                    "Val accuracy at best round": accuracy_score(y_val, m.predict(X_val, iteration_range=(0, best))),
                    "Val accuracy at final round": accuracy_score(y_val, m.predict(X_val)),
                    "Test accuracy at best round": accuracy_score(bundle.y_test, m.predict(Xte, iteration_range=(0, best))),
                    "Test accuracy (full model above)": bundle.metrics["accuracy"],
                })
            st.session_state[cache_key] = {"curves": curves, "rows": val_rows, "n_train_fit": len(X_fit), "n_val": len(X_val)}
    res = st.session_state[cache_key]
    curves, rows = res["curves"], res["rows"]
    ep = np.arange(1, len(next(iter(curves.values()))["train"]) + 1)
    fig = go.Figure()
    for i, (lr, c) in enumerate(curves.items()):
        col = v2.PALETTE[i % len(v2.PALETTE)]
        fig.add_trace(go.Scatter(x=ep[: len(c["train"])], y=c["train"], mode="lines", name=f"Train loss · η={lr:g}",
                                 line=dict(color=col, width=2.5)))
        fig.add_trace(go.Scatter(x=ep[: len(c["val"])], y=c["val"], mode="lines", name=f"Validation loss · η={lr:g}",
                                 line=dict(color=col, width=2.5, dash="dash")))
        fig.add_trace(go.Scatter(x=[c["best"]], y=[min(c["val"])], mode="markers", showlegend=False,
                                 marker=dict(size=11, color=col, symbol="star", line=dict(width=1.5, color="#111827")),
                                 hovertemplate=f"η={lr:g}: best validation loss at round {c['best']}<extra></extra>"))
    fig.update_layout(title="Training loss (solid) vs validation loss (dashed) per boosting round",
                      xaxis_title="Boosting round (trees added)", yaxis_title="Log-loss", height=470,
                      legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
    render_chart(fig, key=f"{key_prefix}_xgb_loss_curves")
    df = pd.DataFrame(rows)
    show_dataframe(df.round(5))
    st.caption(f"Validation split: {res['n_val']} rows held out of the {res['n_train_fit'] + res['n_val']} training rows. "
               "Larger η drops the loss faster per round but can overshoot and overfit sooner; smaller η needs more "
               "rounds for the same fit and usually generalises a little better. The star marks the round with the "
               "lowest validation loss — early stopping keeps the model at that round. The last column lets you compare "
               "the validation-selected round against the full model shown on this page (trained on all training rows "
               "for the number of rounds you chose).")
    if len(rows) == 1:
        c = rows[0]
        st.markdown(f"- **Best round:** {c['Best round']} of {c['Rounds']} with validation loss {c['Best val loss']:.4f}.\n"
                    f"- **At that round:** validation accuracy {c['Val accuracy at best round']:.4f}, test accuracy "
                    f"{c['Test accuracy at best round']:.4f}.\n"
                    f"- **At the final round:** validation accuracy {c['Val accuracy at final round']:.4f}.")


def render() -> None:
    page_header(
        "XGBoost",
        "Extreme Gradient Boosting builds trees one after another, each fitted to the residual errors of the "
        "current ensemble using gradient and Hessian information, with regularisation on leaf weights. Watch the "
        "loss fall, the regions sharpen and the accuracy climb round by round.",
        icon="⚡",
    )

    bundle_in = dataset_bar("xgb", task="Classification",
                            caption="The active dataset is shared with every other page.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    n_classes = len(split["bundle"]["classes"] or [])
    if n_classes < 2:
        st.warning("XGBoost needs a classification target with at least two classes.")
        return
    try:
        from xgboost import XGBClassifier  # noqa: F401
    except Exception as exc:
        st.error(f"XGBoost is not installed or failed to import: {exc}")
        return

    section("Hyperparameters", "Boosting rounds and learning rate, tree complexity, row/column sampling and "
                               "leaf-weight regularisation.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n_estimators = p_slider("Boosting rounds (n_estimators)", 1, 600, key="xgb_n_estimators", default=150,
                                    step=5)
        with c2:
            eta = p_slider("Learning rate (η / eta)", 0.005, 1.0, key="xgb_eta", default=0.1, step=0.005,
                           help="Shrinkage applied to every tree's output. Small η → each tree contributes less, "
                                "needs more rounds, generalises better. Large η → faster fitting, higher overfitting risk.")
        with c3:
            max_depth = p_slider("Max tree depth", 1, 12, key="xgb_max_depth", default=4, step=1,
                                 help="Depth of each boosted tree (each tree is usually shallow — depth 3–6).")
        with c4:
            subsample = p_slider("Row subsample", 0.1, 1.0, key="xgb_subsample", default=1.0, step=0.05,
                                 help="Fraction of training rows sampled for growing each tree (< 1 adds randomness, "
                                      "like stochastic gradient boosting).")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            colsample = p_slider("Column subsample", 0.1, 1.0, key="xgb_colsample", default=1.0, step=0.05,
                                 help="Fraction of features considered when building each tree.")
        with d2:
            reg_lambda = p_slider("L2 on leaf weights (lambda)", 0.0, 20.0, key="xgb_lambda", default=1.0, step=0.1,
                                  help="Shrinks leaf weights towards zero: larger λ = more conservative, smoother model.")
        with d3:
            reg_alpha = p_slider("L1 on leaf weights (alpha)", 0.0, 20.0, key="xgb_alpha", default=0.0, step=0.1,
                                 help="Lasso-style sparsity on leaf weights (many leaves driven to zero).")
        with d4:
            gamma = p_slider("Min split loss (gamma)", 0.0, 10.0, key="xgb_gamma", default=0.0, step=0.1,
                             help="A split is only made if its loss reduction (gain) exceeds gamma — a pre-pruning knob.")
        e1, e2, e3 = st.columns(3)
        with e1:
            min_child_weight = p_slider("Min child weight", 0.1, 20.0, key="xgb_min_child_weight", default=1.0,
                                        step=0.1, help="Minimum sum of Hessians (roughly, sample weight) in a child.")
        with e2:
            p_number_input("Random state", key="xgb_rs", default=42, step=1)
        with e3:
            rs = int(st.session_state.get("p_xgb_rs", 42))
            st.caption("XGBoost fits one shallow tree per round; column/row subsampling and leaf-weight penalties "
                       "are its main defences against overfitting.")

    xgb_params = dict(n_estimators=int(n_estimators), learning_rate=float(eta), max_depth=int(max_depth),
                      subsample=float(subsample), colsample_bytree=float(colsample),
                      min_child_weight=float(min_child_weight), gamma=float(gamma), reg_alpha=float(reg_alpha),
                      reg_lambda=float(reg_lambda))
    hyper = f"{xgb_params}|rs={rs}"
    full_sig = _signature(data_signature(split), hyper)

    def train():
        params = _xgb_params(xgb_params, n_classes, rs=rs)
        model = XGBClassifier(**params)
        fit_model("xgb", "XGBoost", model, task="Classification", split=split, hyper=hyper,
                  extras={"target": split["bundle"]["target"], "xgb_params": xgb_params})

    clicked = training_panel("xgb_train", "Train XGBoost",
                             note="Gradient boosting with second-order (Newton) approximations: every tree is fitted to "
                                  "the gradients and Hessians of the loss at the current ensemble prediction.")
    if clicked or st.session_state.get("xgb_bundle") is None or \
            st.session_state.get("xgb_ds_sig") != data_signature(split):
        try:
            with st.spinner("Boosting trees …"):
                train()
            st.session_state["xgb_ds_sig"] = data_signature(split)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["xgb_bundle"]
    stale_notice(bundle, full_sig)
    est = bundle.estimator
    train_acc = float(np.mean(bundle.y_pred_train == bundle.y_train))
    metric_row([
        ("Test accuracy", f"{bundle.metrics['accuracy']:.4f}"),
        ("Train accuracy", f"{train_acc:.4f}"),
        ("Boosting rounds", f"{est.n_estimators}"),
        ("Learning rate η", f"{est.learning_rate:g}"),
        ("Fit time", f"{bundle.fit_time * 1000:.0f} ms"),
    ])
    if train_acc > bundle.metrics["accuracy"] + 0.05:
        callout("Training accuracy is noticeably higher than test accuracy. Lower the learning rate or number of "
                "rounds, start with colsample < 1 and subsample < 1, or increase lambda / alpha / min_child_weight.", "info")

    section("Results", "Metrics on the test split, then the 2D/3D Visualization Studio, the boosting progress view "
                       "and the train/validation loss experiment.")
    render_results(bundle, "xgb", extra_tabs=[
        ("📈 Boosting progression", lambda: _progression_tab(bundle, "xgb")),
        ("📉 Train vs validation loss", lambda: _loss_tab(bundle, "xgb")),
    ] + standard_diagnostics(bundle, "xgb", include=("importance", "confusion", "roc", "learning")))

    explanation(r"""
### XGBoost (Extreme Gradient Boosting)

**The model — an additive ensemble of trees.**
$$\hat{y}_i = \sum_{k=1}^{K} \eta\, f_k(x_i), \qquad f_k \in \mathcal{F}$$
where each $f_k$ is a regression tree with $T$ leaves and leaf weights $w_1,\dots,w_T$, and $K$ = `n_estimators`,
$\eta$ = `learning_rate`. Trees are added **sequentially**: $f_k$ is chosen to correct the mistakes made by
$f_1+\dots+f_{k-1}$.

**Regularised objective.**
$$\mathcal{L} = \sum_{i=1}^{n} l\big(y_i, \hat{y}_i\big) + \sum_{k=1}^{K}\Omega(f_k),
\qquad \Omega(f) = \gamma T + \tfrac12\lambda\lVert w\rVert^2 + \alpha\lVert w\rVert_1$$
$l$ is the loss (log-loss for classification: $l = -\log p_{y_i}$), $\Omega$ penalises complex trees —
$\gamma$ per leaf (pre-pruning), $\lambda$ (L2) and $\alpha$ (L1) on leaf weights.

**Second-order Taylor expansion.** At round $k$ with current prediction $\hat{y}^{(k-1)}$:
$$\mathcal{L}^{(k)} \approx \sum_{i}\Big[\,l(y_i, \hat{y}^{(k-1)}_i) + g_i f_k(x_i) + \tfrac12 h_i f_k(x_i)^2 \Big] + \Omega(f_k)$$
where the **gradient** and **Hessian** of the loss per observation are
$$g_i = \frac{\partial l}{\partial \hat{y}}\Big|_{\hat{y}^{(k-1)}}, \qquad h_i = \frac{\partial^2 l}{\partial \hat{y}^2}\Big|_{\hat{y}^{(k-1)}}$$
For logistic loss with $p_i = \sigma(\hat{y}_i)$: $g_i = p_i - y_i$ and $h_i = p_i(1-p_i)$. For
multiclass softmax, each class $c$ has $g_{i,c} = p_{i,c} - \mathbb{1}[y_i = c]$ and $h_{i,c} = p_{i,c}(1-p_{i,c})$.
Unlike plain gradient boosting (which uses only $g_i$), the Hessian gives a Newton step — a per-leaf
optimal weight and a curvature-aware split score.

**Optimal leaf weight and split gain.** For a leaf containing the set $I$ of observations, minimising the
quadratic objective plus $\frac12\lambda w^2$ gives
$$w^* = -\frac{\sum_{i\in I} g_i}{\sum_{i\in I} h_i + \lambda} = -\frac{G}{H+\lambda}$$
and the reduction in loss obtained by splitting a node into left/right children is
$$\text{Gain} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma$$
A split is only kept if $\text{Gain} > 0$. This is the exact quantity the tree builder maximises at every node
(`gain`-based feature importance sums it per feature).

**Sequential boosting, shrinkage and subsampling.**
- Each new tree is scaled by $\eta$ before being added: $\hat{y}^{(k)} = \hat{y}^{(k-1)} + \eta f_k(x)$.
  Small $\eta$ (e.g. 0.01–0.1) means each tree only nudges the prediction → more rounds needed, usually
  better generalisation; large $\eta$ learns faster but risks oscillation and overfitting.
- `subsample` < 1 draws a random fraction of rows per tree, `colsample_bytree` < 1 a random fraction of
  features — both add randomness and decorrelate trees.
- `min_child_weight` is the minimum Hessian sum $\sum h_i$ in a child; large values avoid splits that rely
  on very few (or very uncertain) observations.
- `max_depth` limits tree size (boosted trees are typically shallow, 3–6).

**Why boosted trees beat single trees.** A single deep tree has low bias, high variance. Boosting starts
from a very simple model (e.g. a constant) and adds weak learners sequentially, each focused on what is
still wrong. With enough rounds and small $\eta$, the additive model can represent complex, non-linear
functions while the regularisation terms keep variance under control. The price: trees are fitted
**sequentially** (harder to parallelise than bagging) and overfitting is controlled mainly by
`n_estimators`, `learning_rate` and the regularisation terms — hence the validation-loss curve and
early stopping shown in the loss tab.

**Reading the boosting loss curves.** In the *Train vs validation loss* tab the model is fitted on a
subset of the training split with a validation fold. Training loss decreases almost monotonically; validation
loss falls quickly and then flattens or turns upward. The round with the lowest validation loss is the
early-stopping point. Accuracy and log-loss can move at different times because log-loss also cares about
**confidence** (calibration) of the probabilities.
""")


if __name__ == "__main__":
    render()
