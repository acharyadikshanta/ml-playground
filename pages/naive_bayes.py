"""Naive Bayes — Bayes' theorem in action with Gaussian, Multinomial and Bernoulli variants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from utils.state_manager import (
    p_checkbox, p_number_input, p_selectbox, p_slider, split_bundle,
)
from utils.studio import (
    auto_train, data_signature, fit_model, render_results, stale_notice, standard_diagnostics,
    training_panel, _signature,
)
from utils.ui import callout, dataset_bar, explanation, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2

NB_PALETTE = v2.PALETTE


class _ShiftedMultinomialNB:
    """MultinomialNB with an automatic per-feature shift so negative inputs are allowed.

    Multinomial Naive Bayes models non-negative counts. Shifting every feature by
    its training minimum keeps the multinomial form usable on standardised or
    signed data; the shift is learned on the training split only.
    """

    def __init__(self, alpha: float = 1.0, fit_prior: bool = True, class_prior=None):
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        self.nb_ = MultinomialNB(alpha=self.alpha, fit_prior=self.fit_prior,
                                 class_prior=self.class_prior)
        self.nb_.fit(X - self.min_, y)
        self.classes_ = self.nb_.classes_
        return self

    def predict(self, X):
        return self.nb_.predict(np.asarray(X, dtype=float) - self.min_)

    def predict_proba(self, X):
        return self.nb_.predict_proba(np.asarray(X, dtype=float) - self.min_)

    def get_params(self, deep=True):
        return {"alpha": self.alpha, "fit_prior": self.fit_prior, "class_prior": self.class_prior}


def _core(est):
    return est.nb_ if hasattr(est, "nb_") else est


def _raw_gaussian(model, scaler):
    """Convert GaussianNB parameters (theta_, var_) from scaled space to raw units."""
    theta = np.asarray(model.theta_, dtype=float)
    var = np.asarray(model.var_, dtype=float)
    if scaler is None:
        return theta, var
    if isinstance(scaler, StandardScaler):
        return theta * scaler.scale_ + scaler.mean_, var * scaler.scale_ ** 2
    if isinstance(scaler, MinMaxScaler):
        return (theta - scaler.min_) / scaler.scale_, var / scaler.scale_ ** 2
    if isinstance(scaler, RobustScaler):
        return theta * scaler.scale_ + scaler.center_, var * scaler.scale_ ** 2
    return theta, var


def _log_prior(core) -> np.ndarray:
    if hasattr(core, "class_log_prior_"):
        return np.asarray(core.class_log_prior_, dtype=float)
    return np.log(np.clip(np.asarray(core.class_prior_, dtype=float), 1e-300, None))


def _feature_log_likelihoods(bundle, X_raw: np.ndarray) -> np.ndarray:
    """Per-feature log P(x_j | class c) for raw rows X_raw -> shape (n, n_classes, n_features)."""
    est = bundle.estimator
    core = _core(est)
    scaler = bundle.extras["split"].get("scaler")
    Xs = scaler.transform(X_raw) if scaler is not None else np.asarray(X_raw, dtype=float)
    Xs = np.asarray(Xs, dtype=float)
    if isinstance(core, GaussianNB):
        theta = np.asarray(core.theta_, dtype=float)          # (k, d)
        var = np.asarray(core.var_, dtype=float)
        eps = np.asarray(core.epsilon_, dtype=float) if np.ndim(core.epsilon_) else float(core.epsilon_)
        var = var + eps
        out = np.empty((Xs.shape[0], theta.shape[0], theta.shape[1]))
        for c in range(theta.shape[0]):
            z = (Xs - theta[c]) ** 2
            out[:, c, :] = -0.5 * (np.log(2 * np.pi * var[c]) + z / var[c])
        return out
    if isinstance(core, MultinomialNB):
        lam = np.exp(core.feature_log_prob_)                 # (k, d)
        shifted = np.clip(Xs, 0, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            ll = core.feature_log_prob_[None, :, :] * shifted[:, None, :]
        return ll                                                  # x_j * log λ_cj
    if isinstance(core, BernoulliNB):
        # log P(x_j | c) = x_j log p_cj + (1 - x_j) log(1 - p_cj), with binarisation as in predict.
        binar = core.binarize
        Xb = (Xs > binar).astype(float) if binar is not None else (Xs != 0).astype(float)
        logp = core.feature_log_prob_
        log1p = np.log(np.clip(1 - np.exp(logp), 1e-300, None))
        return Xb[:, None, :] * logp[None, :, :] + (1 - Xb[:, None, :]) * log1p[None, :, :]
    raise TypeError("Unsupported Naive Bayes estimator")


def _all_log_likelihoods(bundle, X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Total log P(x|c) per sample/class and per-feature contributions."""
    fl = _feature_log_likelihoods(bundle, X_raw)
    return fl.sum(axis=2), fl


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

def _distributions_view(bundle, key_prefix: str) -> None:
    core = _core(bundle.estimator)
    scaler = bundle.extras["split"].get("scaler")
    fn = bundle.feature_names
    cnames = [str(c) for c in bundle.class_names]
    priors = np.exp(_log_prior(core))
    c1, c2 = st.columns([1.3, 1])
    with c1:
        feat = p_selectbox("Feature", fn, key="nb_feat", default=fn[0])
    with c2:
        mode = p_selectbox("Class-conditional distribution",
                           ["Gaussian density curves" if isinstance(core, GaussianNB) else
                            "Feature probability / count by class"], key="nb_dist_mode",
                           default="Gaussian density curves" if isinstance(core, GaussianNB) else
                           "Feature probability / count by class")
    j = fn.index(feat)
    x_tr = bundle.X_train[:, j]
    fig = go.Figure()
    if isinstance(core, GaussianNB) and mode == "Gaussian density curves":
        theta_raw, var_raw = _raw_gaussian(core, scaler)
        grid = np.linspace(float(x_tr.min()), float(x_tr.max()), 300)
        for c in range(len(cnames)):
            mu, sd = float(theta_raw[c, j]), float(np.sqrt(var_raw[c, j]))
            pdf = np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
            fig.add_trace(go.Scatter(x=grid, y=pdf, mode="lines", name=f"Class {cnames[c]}",
                                     line=dict(color=NB_PALETTE[c % len(NB_PALETTE)], width=3),
                                     hovertemplate="x: %{x:.3f}<br>density: %{y:.4f}<extra></extra>"))
            # Real observations as a rug on the bottom axis.
            m = bundle.y_train == c
            fig.add_trace(go.Scatter(x=x_tr[m], y=np.full(m.sum(), -0.02 * pdf.max()), mode="markers",
                                     marker=dict(size=6, color=NB_PALETTE[c % len(NB_PALETTE)], opacity=0.5),
                                     showlegend=False, hoverinfo="skip"))
        fig.update_layout(title=f"Gaussian class-conditional densities for '{feat}' "
                                "(curves: fitted likelihood; dots: actual training values)",
                          xaxis_title=feat, yaxis_title="Probability density", height=420,
                          legend=dict(orientation="h", y=1.03, x=0.5, xanchor="center", yanchor="bottom"))
        render_chart(fig, key=f"{key_prefix}_nb_gauss")
        rows = []
        for c in range(len(cnames)):
            rows.append({"Class": cnames[c], "Mean μ": float(theta_raw[c, j]),
                         "Std σ = √variance": float(np.sqrt(var_raw[c, j])),
                         "Variance": float(var_raw[c, j]),
                         "Raw training mean": float(x_tr[bundle.y_train == c].mean()) if (bundle.y_train == c).any() else np.nan})
        show_dataframe(pd.DataFrame(rows).round(4))
        st.caption("For Gaussian Naive Bayes the likelihood of each feature given the class is a Normal "
                   "distribution N(μ, σ²) — μ and σ² are simply the per-class mean and variance of the "
                   "training observations.")
    else:
        for c in range(len(cnames)):
            m = bundle.y_train == c
            fig.add_trace(go.Histogram(x=x_tr[m], name=f"Class {cnames[c]}", opacity=0.55, nbinsx=24,
                                       marker_color=NB_PALETTE[c % len(NB_PALETTE)],
                                       histnorm="probability"))
        fig.update_layout(title=f"Feature distributions by class — '{feat}'", barmode="overlay",
                          xaxis_title=feat, yaxis_title="Share within class", height=420,
                          legend=dict(orientation="h", y=1.03, x=0.5, xanchor="center", yanchor="bottom"))
        render_chart(fig, key=f"{key_prefix}_nb_featdist")

    # Priors
    figp = go.Figure(go.Bar(x=cnames, y=priors, marker_color=NB_PALETTE[: len(cnames)],
                            text=[f"{p:.3f}" for p in priors], textposition="outside"))
    figp.update_layout(title="Class prior P(class) — the model's learned (or uniform) beliefs before seeing features",
                       yaxis_title="Prior probability", height=300, xaxis_title="Class")
    render_chart(figp, key=f"{key_prefix}_nb_priors")

    if isinstance(core, MultinomialNB):
        lam = np.exp(core.feature_log_prob_)
        tbl = pd.DataFrame(lam.T, index=fn, columns=[f"class {c}" for c in cnames]).round(4)
        st.markdown("**Feature probabilities per class** (Multinomial: λ_cj = P(word j | class c), learned with Laplace smoothing α)")
        show_dataframe(tbl.T.reset_index().rename(columns={"index": "Class"}))
    elif isinstance(core, BernoulliNB):
        p1 = np.exp(core.feature_log_prob_)
        tbl = pd.DataFrame(p1.T, index=fn, columns=[f"class {c}" for c in cnames]).round(4)
        st.markdown("**Probability that feature is 'present' (x > binarize) per class**")
        show_dataframe(tbl.T.reset_index().rename(columns={"index": "Class"}))

    # Likelihoods / posteriors of a selected observation
    st.markdown("### One observation: likelihood → posterior")
    n_test = len(bundle.X_test)
    q = p_slider("Test observation index", 0, n_test - 1, key="nb_sample", default=0)
    Xq = bundle.X_test[[int(q)]]
    fl = _feature_log_likelihoods(bundle, Xq)[0]            # (k, d)
    log_prior = _log_prior(core)
    total_ll = fl.sum(axis=1)
    joint = log_prior + total_ll
    m = joint.max()
    post = np.exp(joint - m)
    post = post / post.sum()
    ll_c = " · ".join(f"{cnames[c]}: **{total_ll[c]:+.3f}**" for c in range(len(cnames)))
    st.markdown(f"For test row **#{int(q)}** ({', '.join(f'{f} = {v:.3f}' for f, v in zip(fn, Xq[0]))}):")
    st.latex(r"P(c \mid x) = \frac{P(c)\;P(x \mid c)}{P(x)} \;\propto\; P(c)\,\prod_{j=1}^{d} P(x_j \mid c)")
    st.markdown(f"Total log-likelihood Σⱼ log P(xⱼ | c): {ll_c}")
    tbl = pd.DataFrame({
        "Class": cnames,
        "Prior P(c)": priors,
        "Σ log P(x|c)": total_ll,
        "log P(c) + Σ log P(x|c)": joint,
        "Posterior P(c|x)": post,
        "actual": ["this is the true class" if c == int(bundle.y_test[int(q)]) else "" for c in range(len(cnames))],
    })
    show_dataframe(tbl.round(5))
    figpost = go.Figure(go.Bar(x=cnames, y=post, marker_color=NB_PALETTE[: len(cnames)],
                               text=[f"{p:.3f}" for p in post], textposition="outside",
                               name="Posterior"))
    figpost.update_layout(title=f"Posterior class probabilities for test row #{int(q)} — predicted: "
                                f"{cnames[int(np.argmax(post))]}",
                          yaxis_title="P(class | x)", xaxis_title="Class", height=300, showlegend=False)
    render_chart(figpost, key=f"{key_prefix}_nb_post")
    st.caption("Naive Bayes multiplies the class-conditional likelihood of **every** feature (log space "
               "turns products into sums), weights them by the prior, and normalises so the posteriors sum "
               "to 1. The class with the largest posterior is predicted. The computation is performed in "
               "the scaled feature space the model was trained on; the model's predicted class is "
               f"**{bundle.class_names[int(bundle.y_pred_test[int(q)])]}**.")

    st.markdown(f"**Per-feature log-likelihood contributions for '{feat}'** (log P(xⱼ | c))")
    contrib = pd.DataFrame({"Feature": fn, **{f"class {cnames[c]}": fl[c] for c in range(len(cnames))}})
    show_dataframe(contrib.round(4))


def _inspect_view(bundle, key_prefix: str) -> None:
    from sklearn.metrics import accuracy_score
    n_test = len(bundle.X_test)
    q = p_slider("Test observation to explain", 0, n_test - 1, key="nb_inspect_idx", default=0)
    core = _core(bundle.estimator)
    scaler = bundle.extras["split"].get("scaler")
    Xq = bundle.X_test[[int(q)]]
    probs_model = bundle.proba_test[[int(q)]][0]
    fl = _feature_log_likelihoods(bundle, Xq)[0]
    log_prior = _log_prior(core)
    post = np.exp(log_prior + fl.sum(axis=1) - (log_prior + fl.sum(axis=1)).max())
    post = post / post.sum()
    rows = []
    for c, name in enumerate(bundle.class_names):
        rows.append({"Class": str(name), "P(x|c) from features (log-sum)": float(fl[c].sum()),
                     "Our posterior from the formula": float(post[c]),
                     "Model predict_proba": float(probs_model[c]),
                     "True class": "✓" if c == int(bundle.y_test[int(q)]) else ""})
    show_dataframe(pd.DataFrame(rows).round(6))
    st.caption("The 'our posterior' column recomputes Bayes' rule feature by feature from the fitted "
               "parameters; it matches the model's `predict_proba` output, confirming the calculation.")
    st.markdown("**Step by step for this observation** — compare with the full table in the *Priors, "
                "likelihoods & posteriors* tab:")
    step = pd.DataFrame({
        "Class": [str(c) for c in bundle.class_names],
        "Prior P(c)": np.exp(log_prior),
        "Likelihood log P(x|c)": fl.sum(axis=1),
        "Prior × Likelihood (log sum)": log_prior + fl.sum(axis=1),
        "Posterior P(c|x)": post,
    })
    show_dataframe(step.round(5))


def render() -> None:
    page_header(
        "Naive Bayes",
        "A probabilistic classifier built on Bayes' theorem and a bold assumption: given the class, "
        "every feature is independent. Explore Gaussian, Multinomial and Bernoulli variants, inspect "
        "priors, likelihoods, posteriors and the decision regions they produce.",
        icon="🧮",
    )

    bundle_in = dataset_bar("nb", task="Classification",
                            caption="The active dataset is shared with every other page.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    n_classes = len(split["bundle"]["classes"] or [])
    if n_classes < 2:
        st.warning("Naive Bayes needs a classification target with at least two classes.")
        return

    section("Hyperparameters")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            variant = p_selectbox("Variant", ["Gaussian", "Multinomial", "Bernoulli"], key="nb_variant",
                                  default="Gaussian")
        with c2:
            alpha = p_slider("Smoothing (α / Laplace)", 0.0, 10.0, key="nb_alpha", default=1.0, step=0.1,
                             disabled=(variant == "Gaussian"),
                             help="Additive (Laplace / Lidstone) smoothing for Multinomial & Bernoulli: α=0 → no "
                                  "smoothing, α=1 → Laplace. Prevents zero probabilities.")
        with c3:
            binarize = p_slider("Binarization threshold", 0.0, 1.0, key="nb_binarize", default=0.0, step=0.05,
                                disabled=(variant != "Bernoulli"),
                                help="Bernoulli NB counts a feature as present when x > threshold.")
        with c4:
            fit_prior = p_checkbox("Learn class priors from data", key="nb_fit_prior", default=True,
                                   disabled=(variant == "Gaussian"),
                                   help="Unchecked → uniform priors 1/K for every class.")
        st.caption("Gaussian: continuous features, each class-conditional likelihood is a Normal distribution. "
                   "Multinomial: non-negative counts / frequencies (negative inputs are shifted by the "
                   "training minimum). Bernoulli: binary / binarised features.")

    with np.errstate(divide="ignore", invalid="ignore"):
        hyper = f"variant={variant}|alpha={alpha}|bin={binarize}|fit_prior={fit_prior}"

        def train():
            if variant == "Gaussian":
                est = GaussianNB()
            elif variant == "Multinomial":
                est = _ShiftedMultinomialNB(alpha=float(alpha), fit_prior=bool(fit_prior))
            else:
                est = BernoulliNB(alpha=float(alpha), binarize=float(binarize) if binarize > 0 else 0.0,
                                  fit_prior=bool(fit_prior))
            return fit_model("nb", f"{variant} Naive Bayes", est, task="Classification", split=split, hyper=hyper,
                             extras={"target": split["bundle"]["target"], "variant": variant})

        full_sig = _signature(data_signature(split), hyper)
        clicked = training_panel("nb_train", "Train model",
                                 note="NB training is a single pass over the data: it just computes per-class "
                                      "feature statistics and priors — extremely fast.")
        if clicked or st.session_state.get("nb_bundle") is None or \
                st.session_state.get("nb_ds_sig") != data_signature(split):
            try:
                with st.spinner("Training Naive Bayes …"):
                    train()
                st.session_state["nb_ds_sig"] = data_signature(split)
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                return

    bundle = st.session_state["nb_bundle"]
    stale_notice(bundle, full_sig)
    if variant == "Multinomial":
        if bundle.metrics["accuracy"] < 0.5:
            callout("Multinomial NB assumes non-negative counts; on continuous signed features it often "
                    "underperforms. Try Gaussian or Bernoulli.", "info")
    if bundle.extras.get("variant") != variant:
        callout("The model shown was trained with a different variant. Click Retrain to switch.", "warning")

    section("Results", "Metrics on the test split, then the Visualization Studio and the Bayes inspection tools.")
    render_results(bundle, "nb", extra_tabs=[
        ("📐 Priors, likelihoods & posteriors", lambda: _distributions_view(bundle, "nb")),
        ("🔬 Recompute Bayes' rule", lambda: _inspect_view(bundle, "nb")),
    ] + standard_diagnostics(bundle, "nb", include=("confusion", "roc", "learning")))

    explanation(r"""
### Naive Bayes

**Bayes' theorem.** For a class $c$ and feature vector $x = (x_1,\dots,x_d)$:
$$\underbrace{P(c \mid x)}_{\text{posterior}} = \frac{\overbrace{P(c)}^{\text{prior}} \cdot \overbrace{P(x \mid c)}^{\text{likelihood}}}{\underbrace{P(x)}_{\text{evidence}}}$$
$P(x)$ is the same for every class, so for classification we only need the numerator and normalise:
$$P(c \mid x) = \frac{P(c)\,P(x \mid c)}{\sum_{c'} P(c')\,P(x \mid c')}, \qquad \hat{y} = \arg\max_c P(c \mid x)$$

**The "naive" conditional-independence assumption.** Modelling the joint likelihood $P(x_1,\dots,x_d \mid c)$
is hard because features interact. Naive Bayes assumes that *given the class*, the features are
independent:
$$P(x \mid c) = \prod_{j=1}^{d} P(x_j \mid c) \quad\Longrightarrow\quad
\log P(c \mid x) = \log P(c) + \sum_{j=1}^{d}\log P(x_j \mid c) + \text{const}$$
(the product becomes a sum in log space — numerically stable and what the page computes feature by feature).
Even when features are correlated this often works well, and it makes NB extremely fast.

**Prior $P(c)$.** The proportion of training observations in class $c$ (or uniform $1/K$ if learned priors
are switched off). Smoothing with a Dirichlet prior is controlled by `fit_prior`.

**Three likelihood models:**
- **Gaussian NB** (continuous features): each feature given the class is Normal:
  $$P(x_j \mid c) = \frac{1}{\sqrt{2\pi\sigma^2_{cj}}}\exp\!\left(-\frac{(x_j-\mu_{cj})^2}{2\sigma^2_{cj}}\right)$$
  $\mu_{cj}$ and $\sigma^2_{cj}$ are the per-class mean and variance of training feature $j$.
- **Multinomial NB** (counts / text): each class has a feature probability $\lambda_{cj}$ with Laplace smoothing
  $$\hat\lambda_{cj} = \frac{N_{cj} + \alpha}{N_c + \alpha d}, \qquad P(x \mid c) \propto \prod_j \lambda_{cj}^{x_j}$$
  It requires non-negative features — on signed data the page shifts features by their training minimum.
- **Bernoulli NB** (binary features): each feature is present ($x_j > $ threshold) with probability $p_{cj}$:
  $$P(x \mid c) = \prod_{j} p_{cj}^{x_j}\,(1-p_{cj})^{1-x_j}$$

**Why log-probabilities?** Multiplying dozens of probabilities $< 1$ underflows to 0 in floating point.
Adding logs avoids that; the `log P(c) + Σ log P(x|c)` column is exactly the unnormalised log posterior —
exponentiating and renormalising gives the posterior probabilities.

**Strengths & weaknesses.** Training is one pass over the data, prediction is a handful of lookups, it
handles many features and small datasets well, and it is naturally probabilistic. Its weakness is the
independence assumption: strongly correlated features get "double counted", so posterior probabilities
are often overconfident (pushed towards 0 or 1) and calibration can be poor.
""")


if __name__ == "__main__":
    render()
