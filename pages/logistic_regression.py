"""Logistic Regression Playground - probabilities, decision boundaries and thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.models import make_logistic_regression
from utils.state_manager import (
    get_data_bundle, p_checkbox, p_number_input, p_selectbox, p_slider, p_state, split_bundle,
)
from utils.studio import (
    apply_live_threshold, auto_train, data_signature, fit_model, render_results, stale_notice,
    standard_diagnostics, training_panel, _signature,
)
from utils.ui import callout, dataset_bar, explanation, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2
from utils.visualization import sigmoid_curve


def _sigmoid_view(bundle, key_prefix: str) -> None:
    col1, col2 = st.columns([1.15, 1])
    with col1:
        st.markdown("**Sigmoid function** - turns any real score into a probability in (0, 1)")
        z = np.linspace(-8, 8, 300)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=z, y=1 / (1 + np.exp(-z)), mode="lines", name="σ(z)",
                                 line=dict(color=v2.PALETTE[0], width=3)))
        fig.add_hline(y=0.5, line_dash="dash", line_color="#64748b")
        if bundle.is_binary and bundle.threshold is not None:
            t = float(bundle.threshold)
            fig.add_hline(y=t, line_dash="dot", line_color="#dc2626",
                          annotation_text=f"threshold = {t:.2f}", annotation_position="bottom right")
            zt = float(np.log(t / (1 - t))) if 0 < t < 1 else 0.0
            fig.add_vline(x=zt, line_dash="dot", line_color="#dc2626")
        fig.update_layout(title="σ(z) = 1 / (1 + e⁻ᶻ)", xaxis_title="z = wᵀx + b", yaxis_title="Probability",
                          height=380, showlegend=False)
        render_chart(fig, key=f"{key_prefix}_sigmoid")
    with col2:
        st.markdown("**Predicted probabilities on the test set**")
        if bundle.proba_test is None:
            st.info("No probabilities available.")
        elif bundle.is_binary:
            p = bundle.proba_test[:, 1]
            fig = go.Figure()
            for k, name in enumerate(bundle.class_names):
                mask = bundle.y_test == k
                vals = p[mask] if k == 1 else 1 - p[mask]
                fig.add_trace(go.Histogram(x=vals, name=f"Actual {name}", opacity=0.6,
                                           marker_color=v2.PALETTE[k % len(v2.PALETTE)],
                                           histnorm="probability"))
            if bundle.threshold is not None:
                fig.add_vline(x=float(bundle.threshold), line_dash="dash", line_color="#111827",
                              annotation_text="threshold")
            fig.update_layout(title="How confident is the model? (correct class probability)",
                              xaxis_title="Predicted probability of the actual class",
                              yaxis_title="Share of test rows", barmode="overlay", height=380,
                              legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
            render_chart(fig, key=f"{key_prefix}_probhist")
            acc = float(np.mean((p >= (bundle.threshold or 0.5)) == bundle.y_test))
            st.caption("Probabilities near 0.5 are uncertain predictions. The dashed line marks the "
                       "decision threshold.")
        else:
            df = pd.DataFrame(bundle.proba_test, columns=[str(c) for c in bundle.class_names]).head(200)
            st.dataframe(df.round(3), width="stretch", height=300)

    st.markdown("**Learned coefficients (log-odds weights)**")
    est = bundle.estimator
    if hasattr(est, "coef_"):
        coef = np.asarray(est.coef_)
        intercept = np.asarray(getattr(est, "intercept_", [0.0])).ravel()
        coef_rows = coef.reshape(1, -1) if coef.ndim == 1 else coef
        rows = []
        if len(bundle.class_names) == 2 and coef_rows.shape[0] == 1:
            pairs = [(str(bundle.class_names[1]), coef_rows[0], float(intercept[0]))]
        else:
            pairs = []
            for k, name in enumerate(bundle.class_names):
                if k >= coef_rows.shape[0]:
                    break
                b_k = float(intercept[k]) if k < len(intercept) else float(intercept[0])
                pairs.append((str(name), coef_rows[k], b_k))
        for class_name, w, b_k in pairs:
            rows.append({"Class": class_name, "Intercept (b)": b_k,
                         **{f: float(v) for f, v in zip(bundle.feature_names, w)}})
        show_dataframe(pd.DataFrame(rows).round(4))
        st.caption("A coefficient is the change in **log-odds** of the class per one-unit increase in the "
                   "feature, holding the others fixed. Positive → pushes probability up; negative → down.")
        if bundle.is_binary or coef.ndim == 1:
            w = coef_rows[0]
            c1, c2 = st.columns([1.1, 1])
            with c1:
                render_chart(v2.coefficient_bar(w, bundle.feature_names, float(intercept.ravel()[0])),
                             key=f"{key_prefix}_coef")
            with c2:
                fig = go.Figure(go.Bar(x=bundle.feature_names, y=np.exp(w), marker_color=v2.PALETTE[2],
                                       text=[f"{v:.2f}×" for v in np.exp(w)], textposition="outside"))
                fig.update_layout(title="Odds ratio per +1 feature unit", yaxis_title="Odds multiplier",
                                  height=380)
                fig.update_xaxes(tickangle=-30)
                render_chart(fig, key=f"{key_prefix}_odds")


def _threshold_view(bundle, key_prefix: str) -> None:
    if not bundle.is_binary or bundle.proba_test is None:
        st.info("The decision threshold only applies to binary classification. This dataset has "
                f"{len(bundle.class_names)} classes, so argmax probability is used.")
        return
    p = bundle.proba_test[:, 1]
    fig, best_t = v2.threshold_metrics_plot(bundle.y_test, p, current_threshold=bundle.threshold or 0.5)
    render_chart(fig, key=f"{key_prefix}_thr_curve")
    st.caption(f"Drag the **Classification threshold** slider above to move the star. The F1-optimal "
               f"threshold on this test set is **{best_t:.2f}**.")
    rows = []
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        yp = (p >= t).astype(int)
        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
        rows.append({"Threshold": t, "Accuracy": accuracy_score(bundle.y_test, yp),
                     "Precision": precision_score(bundle.y_test, yp, zero_division=0),
                     "Recall": recall_score(bundle.y_test, yp, zero_division=0),
                     "F1": f1_score(bundle.y_test, yp, zero_division=0),
                     "Predicted positives": int(yp.sum())})
    table = pd.DataFrame(rows).round(3)
    show_dataframe(table)


def render() -> None:
    page_header(
        "Logistic Regression",
        "A linear classifier that turns a weighted sum of features into class probabilities with the "
        "sigmoid function. Tune regularisation and the decision threshold, then inspect the boundary, "
        "probability landscape and confusion matrix.",
    )

    bundle_in = dataset_bar("logreg", task="Classification",
                            caption="The active dataset is shared with every other page.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    n_classes = len(split["bundle"]["classes"] or [])
    if n_classes < 2:
        st.warning("Logistic Regression needs a classification target with at least two classes.")
        return

    section("Hyperparameters", "Regularisation, optimiser and the binary decision threshold.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            penalty = p_selectbox("Penalty (regularisation)", ["l2", "l1", "elasticnet", "none"],
                                  key="logreg_penalty", default="l2")
        with c2:
            solver_opts = {"l1": ["liblinear", "saga"],
                           "l2": ["lbfgs", "liblinear", "saga", "newton-cg"],
                           "elasticnet": ["saga"], "none": ["lbfgs"]}[penalty]
            solver = p_selectbox("Solver", solver_opts, key="logreg_solver", default=solver_opts[0],
                                 help="Solver compatible with the chosen penalty is selected automatically.")
        with c3:
            C = p_slider("C - inverse regularisation strength", 0.01, 10.0, key="logreg_C", default=1.0,
                         step=0.01, help="Small C = strong regularisation (simpler boundary); large C = weak.")
        with c4:
            max_iter = p_slider("Max iterations", 100, 2000, key="logreg_max_iter", default=500, step=50)
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            threshold = p_slider("Classification threshold", 0.01, 0.99, key="logreg_threshold", default=0.5,
                                 step=0.01, help="Only applies to binary problems with probabilities.",
                                 disabled=(n_classes != 2))
        with d2:
            fit_intercept = p_checkbox("Fit intercept", key="logreg_fit_intercept", default=True)
        with d3:
            class_weight = p_selectbox("Class weight", ["none", "balanced"], key="logreg_class_weight",
                                       default="none", help="'balanced' re-weights classes inversely to frequency.")
        with d4:
            l1_ratio = 0.5
            if penalty == "elasticnet":
                l1_ratio = p_slider("Elastic-Net mixing (l1_ratio)", 0.0, 1.0, key="logreg_l1_ratio",
                                    default=0.5, step=0.05)
            else:
                st.caption("Elastic-Net mixes L1 + L2 (only active when penalty = elasticnet).")

    hyper = (f"penalty={penalty}|C={C}|solver={solver}|max_iter={max_iter}|thr={threshold}|"
             f"intercept={fit_intercept}|cw={class_weight}|l1r={l1_ratio}")
    full_sig = _signature(data_signature(split), hyper)

    def train() -> None:
        model = make_logistic_regression(
            penalty=penalty, C=float(C), solver=solver, max_iter=int(max_iter),
            random_state=int(st.session_state.data_config["random_state"]),
            fit_intercept=bool(fit_intercept),
            class_weight=None if class_weight == "none" else class_weight,
            l1_ratio=float(l1_ratio),
        )
        fit_model("logreg", "Logistic Regression", model, task="Classification", split=split,
                  threshold=float(threshold), hyper=hyper,
                  extras={"target": split["bundle"]["target"]})

    clicked = training_panel("logreg_train", "Train model",
                             note="Training uses **all** selected features. 2D/3D views slice the trained "
                                  "model over the features you choose.")
    if clicked or st.session_state.get("logreg_bundle") is None or \
            st.session_state.get("logreg_ds_sig") != data_signature(split):
        try:
            train()
            st.session_state["logreg_ds_sig"] = data_signature(split)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["logreg_bundle"]
    if bundle.is_binary:
        apply_live_threshold(bundle, float(threshold))
    stale_notice(bundle, full_sig, "logreg")
    if bundle.estimator.n_iter_[0] >= int(max_iter):
        callout("The optimiser hit `max_iter` before converging - increase Max iterations for a more "
                "accurate fit.", "warning")

    section("Results", "Metrics on the held-out test split, then the interactive Visualization Studio.")
    render_results(bundle, "logreg", extra_tabs=[
        ("Sigmoid, probabilities & coefficients", lambda: _sigmoid_view(bundle, "logreg")),
        ("Threshold explorer", lambda: _threshold_view(bundle, "logreg")),
    ] + standard_diagnostics(bundle, "logreg", include=("confusion", "learning")))

    explanation(r"""
### Logistic Regression

**1. Linear score (log-odds).** For input $x \in \mathbb{R}^d$:
$$z = w^\top x + b = w_1 x_1 + \dots + w_d x_d + b$$

**2. Sigmoid - score to probability.**
$$\sigma(z) = \frac{1}{1 + e^{-z}} \in (0,1), \qquad P(y = 1 \mid x) = \sigma(z)$$

**3. Decision rule.** With threshold $t$ (default 0.5):
$$\hat{y} = \begin{cases} 1 & \text{if } \sigma(z) \ge t \\ 0 & \text{otherwise} \end{cases}$$

**4. Cross-entropy loss (binary).** This is the function training minimises:
$$J(w,b) = -\frac{1}{n}\sum_{i=1}^{n}\Big[ y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i) \Big] + \frac{\lambda}{2}\|w\|_2^2$$
where $\hat{p}_i = \sigma(w^\top x_i + b)$ and $\lambda = 1/C$ in scikit-learn ($L_2$ penalty).
Because $\sigma$ is non-linear, the loss is convex but has **no closed-form solution** - it is solved iteratively (lbfgs, saga, liblinear ...).

**5. Multiclass.** The multinomial model computes one score per class and normalises with softmax
$P(y=k\mid x) = e^{z_k} / \sum_j e^{z_j}$; the predicted class is the argmax. Binary thresholding does not apply.

**6. Regularisation.**
- **L2** shrinks all coefficients smoothly and keeps them non-zero.
- **L1** drives some coefficients exactly to 0 → automatic feature selection (sparse model).
- **Elastic-Net** mixes L1 and L2.
- **C** = inverse regularisation strength: smaller C → stronger penalty → simpler, more conservative boundary; larger C → fits the training data more closely (risk of overfitting).

**7. Threshold vs accuracy.** Threshold 0.5 maximises accuracy only when classes are balanced and
probabilities are calibrated. Moving the threshold trades **precision** against **recall**:
lower threshold → more positive predictions → higher recall, lower precision.
""")
