"""Random Forest — bagging, random feature selection, voting, OOB and confidence."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from utils.state_manager import p_checkbox, p_number_input, p_selectbox, p_slider, split_bundle
from utils.studio import (
    data_signature, fit_model, render_results, stale_notice, standard_diagnostics,
    training_panel, _signature,
)
from utils.tree_viz import render_tree, tree_stats
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2

MF_OPTIONS = ["sqrt", "log2", "None (all features)"]


def _mf_value(label: str):
    return None if label.startswith("None") else label


def _tree_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    trees = est.estimators_
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    n_trees = len(trees)
    c1, c2 = st.columns([1.4, 1])
    with c1:
        idx = p_slider("Inspect tree number", 0, n_trees - 1, key="rf_tree_idx", default=0, step=1)
    with c2:
        show_tree = p_checkbox("Draw the complete selected tree", key="rf_tree_view", default=False)

    # per-tree test accuracy and agreement with the ensemble
    accs = np.array([accuracy_score(bundle.y_test, t.predict(Xte)) for t in trees])
    agree = np.array([np.mean(t.predict(Xte) == bundle.y_pred_test) for t in trees])
    sel = int(idx)
    P = np.stack([t.predict_proba(Xte) for t in trees])            # (n_trees, n_test, n_classes)
    votes_sel = P[sel].argmax(axis=1)
    conf = P[:, np.arange(len(bundle.y_test)), bundle.y_pred_test]   # share voting the predicted class
    conf_mean, conf_std = conf.mean(axis=0), conf.std(axis=0)
    metric_row([
        ("Average tree test accuracy", f"{accs.mean():.3f} ± {accs.std():.3f}"),
        ("Best / worst tree", f"{accs.max():.3f} / {accs.min():.3f}"),
        ("Ensemble test accuracy", f"{bundle.metrics['accuracy']:.3f}"),
        (f"Tree #{sel} accuracy", f"{accs[sel]:.3f}"),
        (f"Tree #{sel} agreement with forest", f"{agree[sel] * 100:.1f}%"),
        ("Mean confidence (vote share)", f"{conf_mean.mean() * 100:.1f}%"),
    ])
    st.caption("The forest's prediction is the **majority vote** (equivalently the average predicted probability) "
               "of all trees. A single tree is worse than the ensemble on average — averaging many decorrelated "
               "trees cancels their individual errors. That is why an individual tree can disagree with the forest "
               "on some rows.")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Histogram(x=accs, nbinsx=20, marker_color=v2.PALETTE[0], opacity=0.85))
        fig.add_vline(x=bundle.metrics["accuracy"], line_color="#16a34a", line_width=3,
                      annotation_text=f"forest = {bundle.metrics['accuracy']:.3f}")
        fig.add_vline(x=float(accs[sel]), line_color="#dc2626", line_dash="dash", line_width=2,
                      annotation_text=f"tree #{sel} = {accs[sel]:.3f}")
        fig.update_layout(title="Test accuracy of every tree in the forest", xaxis_title="Test accuracy",
                          yaxis_title="Number of trees", height=380, showlegend=False)
        render_chart(fig, key=f"{key_prefix}_tree_acc_hist")
    with c2:
        fig2 = go.Figure(go.Histogram(x=conf_mean, nbinsx=20, marker_color=v2.PALETTE[2], opacity=0.85))
        fig2.update_layout(title="Forest confidence per test observation (share of trees agreeing with the forest)",
                           xaxis_title="Vote share for the predicted class", yaxis_title="Test observations",
                           height=380, showlegend=False)
        render_chart(fig2, key=f"{key_prefix}_confidence_hist")

    # Rows where the selected tree disagrees with the forest
    disagree = np.where(votes_sel != bundle.y_pred_test)[0]
    st.markdown(f"**Test observations where tree #{sel} disagrees with the forest ({len(disagree)} of {len(bundle.y_test)})**")
    if len(disagree):
        rows = []
        for i in disagree[:25]:
            rows.append({
                "Test row": int(i), "True class": str(bundle.class_names[int(bundle.y_test[i])]),
                f"Tree #{sel} vote": str(bundle.class_names[int(votes_sel[i])]),
                "Forest prediction": str(bundle.class_names[int(bundle.y_pred_test[i])]),
                "Forest confidence": float(conf_mean[i]),
                "Trees agreeing with forest": f"{int(round(conf_mean[i] * n_trees))} / {n_trees}",
            })
        show_dataframe(pd.DataFrame(rows).round(4))
    else:
        st.info(f"On this test split tree #{sel} agrees with the forest on every observation.")

    if show_tree:
        t = trees[sel]
        s = tree_stats(t)
        st.markdown(f"**Complete tree #{sel}** — depth {s['depth']}, {s['leaves']} leaves, {s['nodes']} nodes. "
                    f"(RF trees are grown on a bootstrap sample with random feature subsets at each split, so many "
                    f"are deep and bushy.)")
        render_tree(t, bundle.feature_names, bundle.class_names, key=f"{key_prefix}_rf_single_tree",
                    task="Classification", height=700)
    else:
        st.caption("Tick **Draw the complete selected tree** to render that tree with pan & zoom (every node is drawn).")


def _estimators_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    split = bundle.extras["split"]
    Xtr = split["X_train_scaled"] if split.get("scaler") is not None else split["X_train"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    st.markdown("**How many trees are enough?** Fit random forests with an increasing number of trees on the same "
                "training split and compare out-of-bag (OOB) score and test accuracy. The OOB score is a free "
                "validation estimate: each tree is scored only on the ~37% of training rows that were **not** in "
                "its bootstrap sample.")
    c1, c2 = st.columns([1.5, 1])
    with c1:
        max_n = p_slider("Largest forest size to test", 10, 400, key="rf_est_max", default=200, step=10)
        step = int(max(1, max_n // 10))
        grid = sorted(set([1] + list(range(step, int(max_n) + 1, step))))
        grid = [g for g in grid if g <= int(max_n)]
    with c2:
        run = st.button("Run n_estimators experiment", key="rf_est_exp", type="primary", width="stretch")
    cache_key = f"rf_est_res_{data_signature(split)}_{est.criterion}_{est.max_depth}_{est.max_features}_{est.min_samples_leaf}_{est.bootstrap}_{max_n}"
    if run or cache_key not in st.session_state:
        rows = []
        jobs = -1 if len(Xtr) >= 5000 else 1
        with st.spinner("Growing forests of increasing size …"):
            for n in grid:
                m = RandomForestClassifier(
                    n_estimators=int(n), criterion=est.criterion, max_depth=est.max_depth,
                    min_samples_split=est.min_samples_split, min_samples_leaf=est.min_samples_leaf,
                    max_features=est.max_features, bootstrap=est.bootstrap,
                    oob_score=bool(est.bootstrap), random_state=est.random_state, n_jobs=jobs)
                m.fit(Xtr, bundle.y_train)
                rows.append({
                    "n_estimators": int(n),
                    "Train accuracy": accuracy_score(bundle.y_train, m.predict(Xtr)),
                    "Test accuracy": accuracy_score(bundle.y_test, m.predict(Xte)),
                    "OOB score": float(m.oob_score_) if est.bootstrap and getattr(m, "oob_score_", None) is not None else np.nan,
                })
        st.session_state[cache_key] = rows
    df = pd.DataFrame(st.session_state[cache_key])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["n_estimators"], y=df["Test accuracy"], mode="lines+markers", name="Test accuracy",
                             line=dict(color=v2.PALETTE[0], width=3)))
    if df["OOB score"].notna().any():
        fig.add_trace(go.Scatter(x=df["n_estimators"], y=df["OOB score"], mode="lines+markers", name="OOB score",
                                 line=dict(color=v2.PALETTE[1], width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=df["n_estimators"], y=df["Train accuracy"], mode="lines+markers",
                             name="Train accuracy", line=dict(color=v2.PALETTE[2], width=2, dash="dot")))
    fig.add_vline(x=int(est.n_estimators), line_dash="dash", line_color="#16a34a",
                  annotation_text=f"current = {est.n_estimators}")
    fig.update_layout(title="Accuracy vs number of trees", xaxis_title="n_estimators", yaxis_title="Score",
                      height=440, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
    render_chart(fig, key=f"{key_prefix}_rf_est_curve")
    show_dataframe(df.round(4))
    st.caption("More trees never hurt accuracy in expectation — the averaging variance shrinks monotonically — "
               "but returns flatten quickly, while training and prediction time grow linearly. The usual advice "
               "is the smallest number beyond which the OOB/test curve is flat (often 100–300 trees).")


def _importance_tab(bundle, key_prefix: str) -> None:
    from sklearn.inspection import permutation_importance
    est = bundle.estimator
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    n_rep = p_slider("Permutation repeats", 3, 20, key="rf_perm_n", default=8, step=1)
    cache_key = f"rf_perm_{bundle.signature}_{n_rep}"
    if cache_key not in st.session_state:
        with st.spinner("Permuting each feature on the test split …"):
            pi = permutation_importance(est, Xte, bundle.y_test, n_repeats=int(n_rep), random_state=42,
                                        scoring="accuracy", n_jobs=-1)
        st.session_state[cache_key] = {"mean": pi.importances_mean, "std": pi.importances_std}
    res = st.session_state[cache_key]
    imp = bundle.importances()
    order = np.argsort(res["mean"])
    fig = go.Figure(go.Bar(x=res["mean"][order], y=np.asarray(bundle.feature_names)[order], orientation="h",
                           error_x=dict(type="data", array=res["std"][order]),
                           marker_color=v2.PALETTE[0],
                           text=[f"{v:+.4f}" for v in res["mean"][order]], textposition="outside"))
    fig.update_layout(title=f"Permutation importance on the test set (drop in accuracy, mean of {n_rep} shuffles)",
                      xaxis_title="Drop in test accuracy when the feature is shuffled", yaxis_title="",
                      height=max(320, 34 * len(bundle.feature_names) + 120))
    render_chart(fig, key=f"{key_prefix}_rf_perm")
    if imp is not None and len(imp) == len(bundle.feature_names):
        df = pd.DataFrame({"Feature": bundle.feature_names, "Impurity importance (native)": imp,
                           "Permutation importance (test accuracy drop)": res["mean"],
                           "Permutation std": res["std"]})
        df = df.sort_values("Permutation importance (test accuracy drop)", ascending=False)
        show_dataframe(df.round(4))
        st.caption("**Impurity importance** comes for free from the forest: it sums weighted impurity decreases over all "
                   "splits and is measured on the training data — it favours continuous and high-cardinality features. "
                   "**Permutation importance** shuffles one feature's values in the test set and measures how much "
                   "test accuracy drops; a value near 0 (or negative) means the forest barely relies on that feature "
                   "for generalisation. Rankings often differ — trust permutation importance when they do.")
    else:
        show_dataframe(pd.DataFrame({"Feature": bundle.feature_names, "Permutation importance": res["mean"],
                                     "Std": res["std"]}).round(4))


def _importance_tab(bundle, key_prefix: str) -> None:
    from sklearn.inspection import permutation_importance
    est = bundle.estimator
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    n_rep = p_slider("Permutation repeats", 3, 20, key="rf_perm_n", default=8, step=1)
    cache_key = f"rf_perm_{bundle.signature}_{n_rep}"
    if cache_key not in st.session_state:
        with st.spinner("Permuting each feature on the test split …"):
            pi = permutation_importance(est, Xte, bundle.y_test, n_repeats=int(n_rep), random_state=42,
                                        scoring=lambda e, X_, y_: accuracy_score(y_, e.predict(X_)), n_jobs=1)
        st.session_state[cache_key] = {"mean": pi.importances_mean, "std": pi.importances_std}
    res = st.session_state[cache_key]
    imp = bundle.importances()
    order = np.argsort(res["mean"])
    fig = go.Figure(go.Bar(x=res["mean"][order], y=np.asarray(bundle.feature_names)[order], orientation="h",
                           error_x=dict(type="data", array=res["std"][order]),
                           marker_color=v2.PALETTE[0],
                           text=[f"{v:+.4f}" for v in res["mean"][order]], textposition="outside"))
    fig.update_layout(title=f"Permutation importance on the test set (drop in accuracy, mean of {n_rep} shuffles)",
                      xaxis_title="Drop in test accuracy when the feature is shuffled", yaxis_title="",
                      height=max(320, 34 * len(bundle.feature_names) + 120))
    render_chart(fig, key=f"{key_prefix}_rf_perm")
    if imp is not None and len(imp) == len(bundle.feature_names):
        df = pd.DataFrame({"Feature": bundle.feature_names, "Impurity importance (native)": imp,
                           "Permutation importance (test accuracy drop)": res["mean"],
                           "Permutation std": res["std"]})
        df = df.sort_values("Permutation importance (test accuracy drop)", ascending=False)
        show_dataframe(df.round(4))
        st.caption("**Impurity importance** comes for free from the forest: it sums weighted impurity decreases over all "
                   "splits and is measured on the training data — it favours continuous and high-cardinality features. "
                   "**Permutation importance** shuffles one feature's values in the test set and measures how much "
                   "test accuracy drops; a value near 0 (or negative) means the forest barely relies on that feature "
                   "for generalisation. Rankings often differ — trust permutation importance when they do.")
    else:
        show_dataframe(pd.DataFrame({"Feature": bundle.feature_names, "Permutation importance": res["mean"],
                                     "Std": res["std"]}).round(4))


def render() -> None:
    page_header(
        "Random Forest",
        "An ensemble of decision trees, each trained on a random bootstrap sample and allowed to consider only a "
        "random subset of features at every split. The forest votes. Explore how many trees and how much "
        "randomness produce the best accuracy and confidence.",
        icon="🌲",
    )

    bundle_in = dataset_bar("rf", task="Classification",
                            caption="The active dataset is shared with every other page.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    n_classes = len(split["bundle"]["classes"] or [])
    if n_classes < 2:
        st.warning("Random Forest needs a classification target with at least two classes.")
        return

    section("Hyperparameters", "Size of the ensemble, how each tree is grown, and how much randomness to inject.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n_estimators = p_slider("Number of trees (n_estimators)", 1, 500, key="rf_n_estimators", default=100,
                                    step=5)
        with c2:
            criterion = p_selectbox("Split criterion", ["gini", "entropy", "log_loss"], key="rf_criterion",
                                    default="gini")
        with c3:
            max_depth = p_slider("Max depth per tree (0 = unlimited)", 0, 30, key="rf_max_depth", default=0, step=1)
        with c4:
            max_features = p_selectbox("Features per split (max_features)", MF_OPTIONS, key="rf_max_features",
                                       default="sqrt",
                                       help="sqrt = √d features considered at each split — the standard source of "
                                            "tree decorrelation. Without it, the forest becomes bagging.")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            min_samples_split = p_slider("Min samples to split", 2, 40, key="rf_min_samples_split", default=2, step=1)
        with d2:
            min_samples_leaf = p_slider("Min samples per leaf", 1, 30, key="rf_min_samples_leaf", default=1, step=1)
        with d3:
            bootstrap = p_checkbox("Bootstrap samples (bagging)", key="rf_bootstrap", default=True,
                                   help="Each tree is trained on N rows drawn with replacement from the training set. "
                                        "Without bootstrap every tree sees the same data and only feature randomness "
                                        "remains.")
        with d4:
            oob = p_checkbox("Compute out-of-bag score", key="rf_oob", default=True, disabled=not bootstrap,
                             help="Score each row using only the trees that did not see it in their bootstrap sample.")
        e1, e2 = st.columns([1, 3])
        with e1:
            p_number_input("Random state", key="rf_rs", default=42, step=1)

    mf = _mf_value(max_features)
    md = int(max_depth) if int(max_depth) > 0 else None
    oob_flag = bool(oob and bootstrap)
    rs = int(st.session_state.get("p_rf_rs", 42))
    hyper = (f"n={n_estimators}|crit={criterion}|md={md}|mss={min_samples_split}|msl={min_samples_leaf}|"
             f"mf={mf}|boot={bootstrap}|oob={oob_flag}|rs={rs}")
    full_sig = _signature(data_signature(split), hyper)

    def train():
        model = RandomForestClassifier(
            n_estimators=int(n_estimators), criterion=criterion, max_depth=md,
            min_samples_split=int(min_samples_split), min_samples_leaf=int(min_samples_leaf),
            max_features=mf, bootstrap=bool(bootstrap), oob_score=oob_flag, random_state=rs,
            n_jobs=(-1 if len(split["X_train"]) >= 5000 else 1))
        fit_model("rf", "Random Forest", model, task="Classification", split=split, hyper=hyper,
                  extras={"target": split["bundle"]["target"]})

    clicked = training_panel("rf_train", "Train random forest",
                             note="Each tree is grown on its own bootstrap sample and feature subsets — training "
                                  "happens in parallel across CPU cores.")
    if clicked or st.session_state.get("rf_bundle") is None or \
            st.session_state.get("rf_ds_sig") != data_signature(split):
        try:
            with st.spinner("Growing the forest …"):
                train()
                st.session_state["rf_ds_sig"] = data_signature(split)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["rf_bundle"]
    stale_notice(bundle, full_sig)
    est = bundle.estimator
    oob_score = getattr(est, "oob_score_", None)
    metric_row([
        ("OOB score", f"{oob_score:.4f}" if oob_score is not None else "not computed (bootstrap off)"),
        ("Test accuracy", f"{bundle.metrics['accuracy']:.4f}"),
        ("Trees", f"{len(est.estimators_)}"),
        ("Avg. tree depth", f"{np.mean([t.get_depth() for t in est.estimators_]):.1f}"),
        ("Features per split", str(est.max_features if est.max_features is not None else "all")),
    ])
    if oob_score is not None:
        st.caption(f"**Out-of-bag score = {oob_score:.4f}** vs test accuracy {bundle.metrics['accuracy']:.4f}. "
                   "OOB is computed on the training split only (each row predicted by the trees that never saw it), "
                   "so it is an almost-free estimate of generalisation and is usually close to — but not exactly — "
                   "the test score.")

    section("Results", "Metrics on the test split, then the 2D/3D Visualization Studio, the individual-tree "
                       "inspector and the n_estimators experiment.")
    render_results(bundle, "rf", extra_tabs=[
        ("🌳 Individual trees & ensemble", lambda: _tree_tab(bundle, "rf")),
        ("📊 n_estimators & OOB experiment", lambda: _estimators_tab(bundle, "rf")),
        ("🎯 Impurity vs permutation importance", lambda: _importance_tab(bundle, "rf")),
    ] + standard_diagnostics(bundle, "rf", include=("importance", "confusion", "roc", "learning")))

    explanation(r"""
### Random Forest

**The problem with one tree.** A single decision tree has low bias but very high variance: perturbing the
training data slightly can change the whole structure. Averaging many *independent* trees would cut the
variance by a factor of $B$:
$$\text{Var}\!\left(\frac1B\sum_{b=1}^{B} T_b\right) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2$$
where $\sigma^2$ is the variance of one tree and $\rho$ the correlation between trees. Increasing $B$ kills
the second term; the only way to lower the first is to **decorrelate** the trees. Random Forest does
exactly that.

**Bagging (bootstrap aggregating).** For $b = 1,\dots,B$:
1. Draw a bootstrap sample of size $N$ from the training set **with replacement**. On average each tree
   sees $\approx 63.2\%$ of the rows; the leftover $\approx 36.8\%$ are that tree's **out-of-bag (OOB)** rows.
2. Grow a decision tree on that sample — normally deep and unpruned.
3. **Random feature selection:** at every split only a random subset of $m$ of the $d$ features is
   considered (default $m=\sqrt{d}$ for classification). If the data has one very strong feature, every
   tree would otherwise split on it first and the trees would be nearly identical ($\rho \approx 1$).
   Restricting the candidate features forces diversity.
4. The tree grows fully (no pruning) — individual trees overfit, but their *average* does not.

**Prediction — majority vote.**
$$\hat{y}(x) = \arg\max_{c}\ \sum_{b=1}^{B} \mathbb{1}\!\left[T_b(x)=c\right]
\qquad\text{or equivalently}\qquad
\hat{p}(x)_c = \frac1B\sum_{b=1}^{B} \hat{p}_{b,c}(x)$$
Scikit-learn averages the class probabilities of the trees and takes the argmax — soft voting. The
fraction of trees voting for the winning class is the forest's **confidence** (the vote share). It is not
a calibrated probability, but it is a useful ranking of certainty.

**Out-of-bag error.** Each training row $i$ is predicted only by the trees whose bootstrap sample excluded
it; those predictions form the OOB prediction $\hat{y}^{\text{oob}}_i$. The OOB score is the accuracy of
these predictions over the training set:
$$\text{OOB} = \frac1N\sum_{i=1}^{N}\mathbb{1}\!\left[\hat{y}^{\text{oob}}_i = y_i\right]$$
It requires no separate validation split and is nearly unbiased, though slightly pessimistic when
`max_features` is large.

**Feature importance.** The default (impurity-based) importance sums the weighted impurity decreases of
every split that uses feature $j$, averaged over trees and normalised to 1. It is fast but biased toward
high-cardinality features and computed on training data. **Permutation importance** (the last tab) shuffles
one feature's values in the test set and measures the drop in accuracy, which is a more honest measure of
each feature's contribution to generalisation.

**Important hyperparameters.**
- `n_estimators` — more trees = lower variance, diminishing returns, more compute. Won't overfit by itself.
- `max_depth`, `min_samples_leaf`, `min_samples_split` — constrain individual trees (more regularisation).
- `max_features` — smaller = more decorrelation and randomness, lower correlation $\rho$, slightly higher
  individual-tree bias.
- `bootstrap=False` — turns off bagging; each tree sees all rows (still with random features).
- `criterion` — gini/entropy/log_loss for split quality.

**Decision regions.** Each tree partitions the space into rectangles; the forest averages hundreds of them,
so its boundary is a smooth-looking staircase that can approximate curved/non-linear boundaries far
better than one tree.
""")


if __name__ == "__main__":
    render()
