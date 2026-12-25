"""Support Vector Machine — margins, support vectors, kernels and decision regions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

from utils.state_manager import p_number_input, p_selectbox, p_slider, split_bundle
from utils.studio import (
    data_signature, fit_model, render_results, stale_notice, standard_diagnostics,
    training_panel, _signature,
)
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2


class ProbSVC:
    """SVC wrapper that keeps an uncalibrated ``svc_`` (margins, support vectors)
    and a calibrated twin ``cal_`` for probabilities.

    ``SVC(probability=True)`` is deprecated in scikit-learn 1.9 and also disables
    the fast libsvm path; this wrapper fits the plain SVC for predictions and
    margins, plus a ``CalibratedClassifierCV`` (sigmoid, same kernel/C) for
    probability estimates used by the 2D/3D probability views.
    """

    def __init__(self, C: float = 1.0, kernel: str = "rbf", gamma="scale", degree: int = 3,
                 coef0: float = 0.0, random_state: int = 42):
        self.C = float(C)
        self.kernel = kernel
        self.gamma = gamma
        self.degree = int(degree)
        self.coef0 = float(coef0)
        self.random_state = int(random_state)

    def _params(self):
        return dict(C=self.C, kernel=self.kernel, gamma=self.gamma, degree=self.degree,
                    coef0=self.coef0, random_state=self.random_state)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.svc_ = SVC(**self._params()).fit(X, y)
        self.classes_ = self.svc_.classes_
        self.cal_ = None
        try:
            cv = int(min(3, np.min(np.bincount(y.astype(int)))))
            if cv >= 2:
                self.cal_ = CalibratedClassifierCV(SVC(**self._params()), method="sigmoid", cv=cv,
                                                   ensemble=False)
                self.cal_.fit(X, y)
        except Exception:
            self.cal_ = None
        return self

    def predict(self, X):
        return self.svc_.predict(X)

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict_proba(self, X):
        if self.cal_ is not None:
            return self.cal_.predict_proba(X)
        d = np.asarray(self.svc_.decision_function(X), dtype=float)
        if d.ndim == 1:
            p = 1.0 / (1.0 + np.exp(-np.clip(d, -50, 50)))
            return np.column_stack([1 - p, p])
        d = d - d.max(axis=1, keepdims=True)
        e = np.exp(d)
        return e / e.sum(axis=1, keepdims=True)

    # Forwarded attributes used by the margin inspection tab
    @property
    def support_vectors_(self):
        return self.svc_.support_vectors_

    @property
    def n_support_(self):
        return self.svc_.n_support_

    @property
    def dual_coef_(self):
        return self.svc_.dual_coef_

    @property
    def intercept_(self):
        return self.svc_.intercept_

    @property
    def coef_(self):
        return self.svc_.coef_


def _svc_parts(bundle):
    est = bundle.estimator
    svc = getattr(est, "svc_", est)
    return est, svc


def _margin_view(bundle, key_prefix: str) -> None:
    est, svc = _svc_parts(bundle)
    fn = bundle.feature_names
    cnames = [str(c) for c in bundle.class_names]
    if len(cnames) > 2:
        callout("Margin geometry (w·x + b = 0 with margins at ±1) is shown for binary problems. "
                "This dataset is multiclass, so the chart below shows the one-vs-rest decision value of "
                "the selected class over the 2D slice, with its support vectors.", "info")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        fx = p_selectbox("Plot feature X", fn, key="svm_m_fx", default=fn[0])
    with c2:
        fy = p_selectbox("Plot feature Y", fn, key="svm_m_fy", default=fn[1] if len(fn) > 1 else fn[0])
    with c3:
        pclass = p_selectbox("Class (for multiclass decision value)", cnames, key="svm_m_class",
                             default=cnames[1] if len(cnames) > 1 else cnames[0],
                             disabled=(len(cnames) == 2))
    with c4:
        p_slider("Grid resolution", 20, 90, key="svm_m_grid", default=45, step=5)
    ix, iy = fn.index(fx), fn.index(fy)
    ref = np.median(bundle.X_train, axis=0)
    grid_n = int(st.session_state.get("p_svm_m_grid", 45))
    scaler = bundle.extras["split"].get("scaler")

    xs = np.linspace(bundle.X_train[:, ix].min(), bundle.X_train[:, ix].max(), grid_n)
    ys = np.linspace(bundle.X_train[:, iy].min(), bundle.X_train[:, iy].max(), grid_n)
    XX, YY = np.meshgrid(xs, ys)
    Xg = np.tile(ref, (XX.size, 1))
    Xg[:, ix] = XX.ravel()
    Xg[:, iy] = YY.ravel()
    Xs = scaler.transform(Xg) if scaler is not None else Xg
    D = np.asarray(svc.decision_function(Xs), dtype=float)

    fig = go.Figure()
    if D.ndim == 1:
        Z = D.reshape(XX.shape)
        cls_for_c = 1
    else:
        cls_for_c = cnames.index(pclass) if pclass in cnames else 1
        Z = D[:, cls_for_c].reshape(XX.shape)
    # support vectors (support_ in the training set index space)
    try:
        sv_global = np.asarray(svc.support_)
    except Exception:
        sv_global = np.array([], dtype=int)
    # support_ indexes into the training rows the SVC was fitted on -> which is X_train (scaled space)
    support_raw = bundle.X_train[sv_global] if sv_global.size else np.empty((0, len(fn)))
    # support vectors live in the scaled space; bring them back to raw for plotting
    if scaler is not None and len(support_raw):
        support_scaled = scaler.transform(support_raw)
    else:
        support_scaled = support_raw

    # Scatter: all training points
    for c in range(len(cnames)):
        m = bundle.y_train == c
        fig.add_trace(go.Scatter(x=bundle.X_train[m, ix], y=bundle.X_train[m, iy], mode="markers",
                                 name=f"Train · {cnames[c]}",
                                 marker=dict(size=7, color=v2.PALETTE[c % len(v2.PALETTE)], opacity=0.35),
                                 customdata=bundle.X_train[m][:, [ix, iy]],
                                 hovertemplate=f"class {cnames[c]}<br>{fx}: %{{x:.3f}}<br>{fy}: %{{y:.3f}}<extra></extra>"))
    # Support vectors (which class? use the sign of dual coef / n_support)
    if len(support_raw):
        # figure out label for each support vector using a nearest check: use svc support classes when available
        try:
            sv_labels = np.repeat(np.arange(len(cnames)), np.asarray(svc.n_support_, dtype=int))
        except Exception:
            sv_labels = np.full(len(support_raw), -1)
        for c in range(len(cnames)):
            m = sv_labels == c
            if m.any():
                fig.add_trace(go.Scatter(x=support_raw[m, ix], y=support_raw[m, iy], mode="markers",
                                         name=f"Support vectors · {cnames[c]}",
                                         marker=dict(size=13, color=v2.PALETTE[c % len(v2.PALETTE)],
                                                     symbol="circle-open", line=dict(width=2.5)),
                                         hovertemplate=f"support vector<br>{fx}: %{{x:.3f}}<br>{fy}: %{{y:.3f}}<extra></extra>"))
    # Contours of the decision value
    fig.add_trace(go.Contour(x=xs, y=ys, z=Z, showscale=False, opacity=0.45, ncontours=18,
                             colorscale="RdBu", contours=dict(coloring="heatmap", showlabels=False),
                             hoverinfo="skip", name="decision value"))
    if D.ndim == 1:
        fig.add_trace(go.Contour(x=xs, y=ys, z=Z, showscale=False, ncontours=1, contours=dict(type="constraint",
                                                                                             operation="=", value=0.0,
                                                                                             coloring="lines"),
                                 line=dict(color="#111827", width=3.5), hoverinfo="skip", name="Decision boundary f(x)=0"))
        for lvl, dash, nm in ((1.0, "dash", "Margin f(x)=+1"), (-1.0, "dash", "Margin f(x)=−1")):
            fig.add_trace(go.Contour(x=xs, y=ys, z=Z, showscale=False, ncontours=1,
                                     contours=dict(type="constraint", operation="=", value=lvl, coloring="lines"),
                                     line=dict(color="#111827", width=2, dash="dash"), hoverinfo="skip", name=nm))
    else:
        fig.add_trace(go.Contour(x=xs, y=ys, z=Z, showscale=False, ncontours=1,
                                 contours=dict(type="constraint", operation="=", value=0.0, coloring="lines"),
                                 line=dict(color="#111827", width=3), hoverinfo="skip",
                                 name=f"One-vs-rest boundary for {cnames[cls_for_c]}"))
    fig.update_layout(title=f"Margins and support vectors on '{fx}' vs '{fy}'"
                            + ("" if len(fn) == 2 else " (other features held at their training median)"),
                      xaxis_title=fx, yaxis_title=fy, height=580,
                      legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"))
    render_chart(fig, key=f"{key_prefix}_svm_margin")

    n_sv = int(len(support_raw))
    metric_row([
        ("Support vectors", f"{n_sv} / {len(bundle.X_train)}"),
        ("Support vector share", f"{100 * n_sv / max(1, len(bundle.X_train)):.1f}%"),
        ("Regularisation C", f"{est.C:g}"),
        ("Kernel", str(est.kernel)),
        ("Margin width", f"2 / ‖w‖ = {2.0 / max(np.linalg.norm(svc.coef_), 1e-12):.4f}" if
         (D.ndim == 1 and getattr(svc, "coef_", None) is not None) else "n/a (non-linear / multiclass)"),
    ])
    if len(cnames) == 2:
        st.caption("The **decision boundary** is where w·x + b = 0; the two **dashed lines** are the margins "
                   "w·x + b = ±1. The **circled** points are the support vectors — the observations that lie on "
                   "or inside the margin and alone determine the boundary. Points beyond the margin do not "
                   "affect the solution, which is why SVM is robust to far-away points.")
    sv_counts = pd.DataFrame({"Class": cnames,
                              "Support vectors": [int(x) for x in np.asarray(svc.n_support_).ravel()]})
    show_dataframe(sv_counts)


def _kernel_compare(bundle, key_prefix: str) -> None:
    split = bundle.extras.get("split")
    est, _ = _svc_parts(bundle)
    Xtr = split["X_train_scaled"] if split.get("scaler") is not None else split["X_train"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    st.markdown("Train a fresh SVC on the same scaled training split for each kernel and C value, and "
                "score the same test split. This is the practical way to choose a kernel and its "
                "regularisation: there is no closed-form rule for C / γ.")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        which = p_selectbox("Experiment", ["Kernels (fixed C and γ)", "C sweep for each kernel"], key="svm_exp_kind",
                            default="Kernels (fixed C and γ)")
    with c2:
        run = st.button("Run kernel comparison", key="svm_kernel_compare", type="primary", width="stretch")
    if run or "svm_cmp_res" not in st.session_state or st.session_state["svm_cmp_res"].get("kind") != which:
        rows = []
        kernels = ["linear", "poly", "rbf", "sigmoid"]
        with st.spinner("Training comparison models …"):
            if which.startswith("Kernels"):
                for k in kernels:
                    m = SVC(C=float(est.C), kernel=k, gamma=est.gamma, degree=int(est.degree),
                            coef0=float(est.coef0), random_state=42).fit(Xtr, bundle.y_train)
                    yp = m.predict(Xte)
                    rows.append({"Kernel": k, "C": float(est.C), "γ": str(est.gamma), "degree": int(est.degree),
                                 "Train accuracy": accuracy_score(bundle.y_train, m.predict(Xtr)),
                                 "Test accuracy": accuracy_score(bundle.y_test, yp),
                                 "Support vectors": int(np.asarray(m.n_support_).sum())})
            else:
                for k in kernels:
                    for C in (0.01, 0.1, 1.0, 10.0, 100.0):
                        m = SVC(C=C, kernel=k, gamma=est.gamma, degree=int(est.degree), coef0=float(est.coef0),
                                random_state=42).fit(Xtr, bundle.y_train)
                        yp = m.predict(Xte)
                        rows.append({"Kernel": k, "C": C, "γ": str(est.gamma), "degree": int(est.degree),
                                     "Train accuracy": accuracy_score(bundle.y_train, m.predict(Xtr)),
                                     "Test accuracy": accuracy_score(bundle.y_test, yp),
                                     "Support vectors": int(np.asarray(m.n_support_).sum())})
        st.session_state["svm_cmp_res"] = {"kind": which, "rows": rows}
    rows = st.session_state["svm_cmp_res"]["rows"]
    df = pd.DataFrame(rows)
    fig = go.Figure()
    if which.startswith("Kernels"):
        fig.add_trace(go.Bar(x=df["Kernel"], y=df["Test accuracy"], name="Test accuracy",
                             marker_color=v2.PALETTE[0], text=df["Test accuracy"].round(3), textposition="outside"))
        fig.add_trace(go.Bar(x=df["Kernel"], y=df["Train accuracy"], name="Train accuracy",
                             marker_color=v2.PALETTE[2], opacity=0.75))
        fig.update_layout(barmode="group", title="Test vs train accuracy by kernel", yaxis_title="Accuracy",
                          yaxis_range=[0, 1.08], height=400)
        render_chart(fig, key=f"{key_prefix}_svm_kernel_bar")
    else:
        for i, k in enumerate(df["Kernel"].unique()):
            sub = df[df["Kernel"] == k]
            fig.add_trace(go.Scatter(x=sub["C"], y=sub["Test accuracy"], mode="lines+markers", name=k,
                                     line=dict(color=v2.PALETTE[i % len(v2.PALETTE)], width=2.5)))
        fig.update_layout(title="Test accuracy vs C for each kernel", xaxis_title="C (log scale)",
                          xaxis_type="log", yaxis_title="Test accuracy", height=430,
                          legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
        render_chart(fig, key=f"{key_prefix}_svm_c_curve")
    show_dataframe(df.round(4))
    st.caption("**Reading the table.** Linear: straight boundary in the (scaled) feature space — fast, "
               "interpretable, underfits non-linear data. RBF: similarity to support vectors, controlled by γ "
               "(large γ = wiggly, local boundary; small γ = smooth, almost linear). Polynomial: degree d "
               "interactions, controlled by degree and coef0. Sigmoid: tanh kernel, rarely the best on tabular "
               "data. Small C = wide margin, more regularisation, more support vectors; large C = narrow "
               "margin, fits training data tightly, can overfit.")


def render() -> None:
    page_header(
        "Support Vector Machine",
        "Find the boundary with the widest possible margin. Explore how the kernel, C, γ and the "
        "polynomial degree reshape the decision surface, where the support vectors sit, and what the "
        "margin looks like in 2D and 3D.",
        icon="🛡️",
    )

    bundle_in = dataset_bar("svm", task="Classification",
                            caption="The active dataset is shared with every other page.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    if len(split["bundle"]["classes"] or []) < 2:
        st.warning("SVM needs a classification target with at least two classes.")
        return

    section("Hyperparameters", "Kernel choice, regularisation C, kernel-specific γ / degree / coef0.")
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            kernel = p_selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"], key="svm_kernel", default="rbf")
        with c2:
            C = p_slider("Regularisation C", 0.01, 100.0, key="svm_C", default=1.0, step=0.05,
                         help="Small C → wide margin, stronger regularisation. Large C → narrow margin, "
                              "penalises misclassifications heavily.")
        with c3:
            gamma_mode = p_selectbox("γ (gamma)", ["scale", "auto", "custom"], key="svm_gamma_mode", default="scale",
                                     disabled=(kernel == "linear"),
                                     help="Kernel coefficient for rbf, poly and sigmoid. 'scale' = 1/(d·Var(X)); "
                                          "'auto' = 1/d.")
        with c4:
            gamma_val = p_slider("Custom γ value", 0.001, 10.0, key="svm_gamma", default=0.1, step=0.01,
                                 disabled=(kernel == "linear" or gamma_mode != "custom"))
        with c5:
            degree = p_slider("Polynomial degree", 2, 6, key="svm_degree", default=3, step=1,
                              disabled=(kernel != "poly"))
        d1, d2, _ = st.columns([1, 1, 2])
        with d1:
            coef0 = p_slider("coef0", 0.0, 5.0, key="svm_coef0", default=0.0, step=0.1,
                             disabled=(kernel not in ("poly", "sigmoid")))
        with d2:
            p_number_input("Random state", key="svm_rs", default=42, step=1)
        with _:
            st.caption("Training always happens in the shared **scaled** feature space. Kernels linear/poly/"
                       "sigmoid use `coef0`; γ is only used by rbf/poly/sigmoid.")
        gamma = gamma_mode if gamma_mode != "custom" else float(gamma_val)

    hyper = f"kernel={kernel}|C={C}|gamma={gamma}|degree={degree}|coef0={coef0}"
    full_sig = _signature(data_signature(split), hyper)

    def train():
        model = ProbSVC(C=float(C), kernel=kernel, gamma=gamma, degree=int(degree), coef0=float(coef0))
        fit_model("svm", f"SVC ({kernel})", model, task="Classification", split=split, hyper=hyper,
                  extras={"target": split["bundle"]["target"], "kernel": kernel})

    clicked = training_panel("svm_train", "Train SVM",
                             note="SVM training solves a convex quadratic programme — deterministic for a fixed "
                                  "random state. The calibrated probabilities are fitted on the same training split.")
    if clicked or st.session_state.get("svm_bundle") is None or \
            st.session_state.get("svm_ds_sig") != data_signature(split):
        try:
            with st.spinner("Training SVM …"):
                train()
            st.session_state["svm_ds_sig"] = data_signature(split)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["svm_bundle"]
    stale_notice(bundle, full_sig)
    est, svc = _svc_parts(bundle)
    if bundle.metrics["accuracy"] < 0.5:
        callout("This kernel/parameter combination scores below chance on the test split — try another kernel "
                "(rbf or linear), a different C, or check γ.", "warning")

    section("Results", "Metrics on the test split, then the 2D/3D Visualization Studio and SVM-specific views.")
    render_results(bundle, "svm", extra_tabs=[
        ("🎯 Margins & support vectors", lambda: _margin_view(bundle, "svm")),
        ("🧪 Kernel & C comparison", lambda: _kernel_compare(bundle, "svm")),
    ] + standard_diagnostics(bundle, "svm", include=("confusion", "roc", "learning")))

    explanation(r"""
### Support Vector Machine

**The maximum-margin idea.** A linear SVM looks for the hyperplane
$$w^\top x + b = 0$$
that separates the two classes with the **largest margin** — the widest "street" around the boundary that
contains no training points. The margin width is $\frac{2}{\lVert w\rVert}$, so maximising the margin is
minimising $\tfrac12\lVert w\rVert^2$.

**Hard margin.** Requires every point to be correctly classified and outside the margin:
$$\min_{w,b}\ \tfrac12\lVert w\rVert^2 \quad\text{subject to}\quad y_i\,(w^\top x_i + b)\ge 1\ \ \forall i$$
with labels $y_i\in\{-1,+1\}$. This only works for perfectly separable data and is very sensitive to
outliers.

**Soft margin.** Allows violations through slack variables $\xi_i \ge 0$:
$$\min_{w,b,\xi}\ \tfrac12\lVert w\rVert^2 + C\sum_i \xi_i \quad\text{subject to}\quad y_i(w^\top x_i+b)\ge 1-\xi_i,\ \ \xi_i\ge 0$$
Equivalently (hinge loss form, $m$ training points):
$$\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_{i=1}^{m}\max\!\big(0,\ 1 - y_i(w^\top x_i + b)\big)$$
- **C** controls the trade-off: small C → wide margin, more tolerated violations (more regularisation);
  large C → narrow margin, nearly hard-margin behaviour, risk of overfitting.
- **Support vectors** are the points with $\xi_i > 0$ or on the margin ($y_i(w^\top x_i+b)=1$). Removing any
  other point leaves the boundary unchanged — the SVM solution is *sparse*.
- Points with $0< y_i f(x_i) <1$ are margin violators (inside the street); $y_i f(x_i) < 0$ are
  misclassified.

**The kernel trick.** Real data are rarely linearly separable. Replace the inner product $x_i^\top x_j$ by a
kernel $K(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$ that computes similarity in a higher-dimensional feature
space without ever building $\phi(x)$ explicitly. The dual problem only ever needs $K$:
$$\max_{\alpha}\ \sum_i \alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_j y_i y_j K(x_i, x_j)
\quad\text{s.t.}\quad 0\le\alpha_i\le C,\ \ \sum_i \alpha_i y_i = 0$$
The decision function becomes $f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$.

| Kernel | $K(x, x')$ | Notes |
|---|---|---|
| Linear | $x^\top x'$ | Equivalent to a linear SVM; $w = \sum_i \alpha_i y_i x_i$ |
| Polynomial | $(\gamma\, x^\top x' + r)^d$ | Degree $d$ and `coef0` $r$; captures feature interactions |
| RBF | $\exp(-\gamma\lVert x-x'\rVert^2)$ | Infinite-dimensional; smooth local boundaries, γ sets the radius of influence |
| Sigmoid | $\tanh(\gamma\, x^\top x' + r)$ | Related to a two-layer neural network; often poor on tabular data |

**γ (gamma).** For the RBF kernel, a large γ means each support vector influences only its immediate
neighbourhood → wiggly boundaries around points (overfitting). A small γ makes the influence far-reaching →
smooth, almost linear boundary (underfitting). `scale` = $1/(d\cdot\text{Var}(X))$ and `auto` = $1/d$
adapt γ to the data.

**Multiclass.** SVMs are binary; scikit-learn uses one-vs-one (a classifier for every pair of classes, then
a vote). The 2D/3D studio's regions show the final voted prediction; the margin tab shows the one-vs-rest
decision value of the chosen class.

**Probabilities.** Plain SVC outputs signed distances, not probabilities. The page fits a calibrated twin
(sigmoid / Platt scaling on cross-validated decision values) so the probability views are meaningful.
""")


if __name__ == "__main__":
    render()
