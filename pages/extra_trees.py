"""Extra Trees — extremely randomised trees and a head-to-head comparison with Random Forest."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score

from utils.state_manager import p_checkbox, p_number_input, p_selectbox, p_slider, split_bundle
from utils.studio import (
    Predictor, data_signature, fit_model, render_results, stale_notice, standard_diagnostics,
    training_panel, _signature,
)
from utils.tree_viz import render_tree
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2

MF_OPTIONS = ["sqrt", "log2", "None (all features)"]


def _mf_value(label: str):
    return None if label.startswith("None") else label


def _circle(px: float, py: float, r: float, n: int = 60):
    t = np.linspace(0, 2 * np.pi, n)
    return px + r * np.cos(t), py + r * np.sin(t)


def _trees_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    trees = est.estimators_
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    c1, c2 = st.columns([1.4, 1])
    with c1:
        idx = p_slider("Inspect tree number", 0, len(trees) - 1, key="et_tree_idx", default=0, step=1)
    with c2:
        show_tree = p_checkbox("Draw the complete selected tree", key="et_tree_view", default=False)
    sel = int(idx)
    accs = np.array([accuracy_score(bundle.y_test, t.predict(Xte)) for t in trees])
    P = np.stack([t.predict_proba(Xte) for t in trees])            # (trees, n_test, classes)
    n_trees = len(trees)
    conf = P[:, np.arange(len(bundle.y_test)), bundle.y_pred_test].mean(axis=0)
    metric_row([
        ("Average tree test accuracy", f"{accs.mean():.3f} ± {accs.std():.3f}"),
        ("Best / worst tree", f"{accs.max():.3f} / {accs.min():.3f}"),
        ("Ensemble test accuracy", f"{bundle.metrics['accuracy']:.3f}"),
        (f"Tree #{sel} accuracy", f"{accs[sel]:.3f}"),
        ("Mean vote share for prediction", f"{conf.mean() * 100:.1f}%"),
    ])
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Histogram(x=accs, nbinsx=20, marker_color=v2.PALETTE[0], opacity=0.85))
        fig.add_vline(x=bundle.metrics["accuracy"], line_color="#16a34a", line_width=3,
                      annotation_text=f"forest = {bundle.metrics['accuracy']:.3f}")
        fig.add_vline(x=float(accs[sel]), line_color="#dc2626", line_dash="dash", line_width=2,
                      annotation_text=f"tree #{sel} = {accs[sel]:.3f}")
        fig.update_layout(title="Test accuracy of every tree", xaxis_title="Test accuracy",
                          yaxis_title="Number of trees", height=370, showlegend=False)
        render_chart(fig, key=f"{key_prefix}_et_tree_hist")
    with c2:
        fig2 = go.Figure(go.Histogram(x=conf, nbinsx=20, marker_color=v2.PALETTE[2], opacity=0.85))
        fig2.update_layout(title="Ensemble confidence per test observation", xaxis_title="Average probability of the predicted class",
                           yaxis_title="Test observations", height=370, showlegend=False)
        render_chart(fig2, key=f"{key_prefix}_et_conf_hist")
    st.caption("Extra Trees pick a **random threshold** for each candidate feature before choosing the best of them, "
               "and by default do **not** bootstrap. The individual trees are therefore even more varied than Random "
               "Forest trees; the ensemble averages many high-variance, low-bias trees.")
    if show_tree:
        render_tree(trees[sel], bundle.feature_names, bundle.class_names, key=f"{key_prefix}_et_single_tree",
                    task="Classification", height=700)
        st.caption(f"Complete tree #{sel} (every node drawn; scroll to zoom, drag to pan).")


def _compare_tab(bundle, key_prefix: str) -> None:
    et = bundle.estimator
    split = bundle.extras.get("split")
    if split is None:
        st.info("Split information is unavailable.")
        return
    Xtr = split["X_train_scaled"] if split.get("scaler") is not None else split["X_train"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    fn = bundle.feature_names
    c1, c2 = st.columns([1.5, 1])
    with c1:
        st.markdown("**Random Forest vs Extra Trees, same settings.** Both ensembles get the same number of trees, "
                    "criterion, depth/leaf limits, `max_features` and bootstrap flag; the only difference is how "
                    "thresholds are chosen (RF: best threshold per feature; ET: one random threshold per feature) "
                    "plus ET's extra randomness in feature draws.")
        fx = p_selectbox("Boundary comparison feature X", fn, key="et_fx", default=fn[0])
        fy = p_selectbox("Boundary comparison feature Y", fn, key="et_fy",
                         default=fn[1] if len(fn) > 1 else fn[0])
    with c2:
        run = st.button("Compare Random Forest vs Extra Trees", key="et_compare_exp", type="primary",
                        width="stretch")
    ix, iy = fn.index(fx), fn.index(fy)
    cache = f"et_vs_rf_{data_signature(split)}_{et.n_estimators}_{et.criterion}_{et.max_depth}_{et.max_features}_{et.min_samples_leaf}_{et.bootstrap}_{et.min_samples_split}_{fx}_{fy}"
    if run or cache not in st.session_state:
        with st.spinner("Training Random Forest and Extra Trees side by side …"):
            common = dict(n_estimators=int(et.n_estimators), criterion=et.criterion, max_depth=et.max_depth,
                          min_samples_split=int(et.min_samples_split), min_samples_leaf=int(et.min_samples_leaf),
                          max_features=et.max_features, bootstrap=bool(et.bootstrap),
                          oob_score=bool(et.bootstrap), random_state=et.random_state, n_jobs=1)
            rf = RandomForestClassifier(**common)
            t0 = time.perf_counter(); rf.fit(Xtr, bundle.y_train); rf_fit = time.perf_counter() - t0
            t0 = time.perf_counter(); rf_pred = rf.predict(Xte); rf_pt = time.perf_counter() - t0
            et_new = ExtraTreesClassifier(**common)
            t0 = time.perf_counter(); et_new.fit(Xtr, bundle.y_train); et_fit = time.perf_counter() - t0
            t0 = time.perf_counter(); et_pred = et_new.predict(Xte); et_pt = time.perf_counter() - t0
        rows = []
        for name, m, fit_t, pt, yp in (("Random Forest", rf, rf_fit, rf_pt, rf_pred),
                                       ("Extra Trees", et_new, et_fit, et_pt, et_pred)):
            oob = getattr(m, "oob_score_", None)
            rows.append({
                "Model": name,
                "Train accuracy": accuracy_score(bundle.y_train, m.predict(Xtr)),
                "Test accuracy": accuracy_score(bundle.y_test, yp),
                "OOB score": float(oob) if oob is not None else np.nan,
                "Fit time (s)": fit_t,
                "Predict time (ms)": pt * 1000,
                "Avg. tree depth": float(np.mean([t.get_depth() for t in m.estimators_])),
                "Avg. leaves / tree": float(np.mean([t.get_n_leaves() for t in m.estimators_])),
            })
        st.session_state[cache] = {"rows": rows, "rf": rf, "et": et_new, "ix": ix, "iy": iy}
    res = st.session_state[cache]
    df = pd.DataFrame(res["rows"])
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for i, r in enumerate(res["rows"]):
            fig.add_trace(go.Bar(x=["Train accuracy", "Test accuracy", "OOB score"],
                                 y=[r["Train accuracy"], r["Test accuracy"], r["OOB score"]],
                                 name=r["Model"], marker_color=v2.PALETTE[i % len(v2.PALETTE)]))
        fig.update_layout(barmode="group", title="Accuracy comparison", yaxis_title="Score", yaxis_range=[0, 1.05],
                          height=390, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
        render_chart(fig, key=f"{key_prefix}_et_vs_rf_acc")
    with c2:
        fig2 = go.Figure()
        for i, r in enumerate(res["rows"]):
            fig2.add_trace(go.Bar(x=["Fit time (s)", "Predict time (ms)"],
                                  y=[r["Fit time (s)"], r["Predict time (ms)"]],
                                  name=r["Model"], marker_color=v2.PALETTE[i % len(v2.PALETTE)]))
        fig2.update_layout(barmode="group", title="Speed comparison (lower is better)", yaxis_title="Time",
                           height=390, showlegend=False)
        render_chart(fig2, key=f"{key_prefix}_et_vs_rf_speed")
    show_dataframe(df.round(4))

    # Side-by-side decision regions on the selected feature pair (others held at the training median of the bundle's raw data)
    preds = {"Random Forest": Predictor(res["rf"], split.get("scaler"), task="Classification",
                                        n_classes=len(bundle.class_names)),
             "Extra Trees": Predictor(res["et"], split.get("scaler"), task="Classification",
                                      n_classes=len(bundle.class_names))}
    ref = np.median(bundle.X_train, axis=0)
    cols = st.columns(2)
    for col, (name, pred) in zip(cols, preds.items()):
        with col:
            fig = v2.decision_slice_2d(pred.predict, bundle.X_train, bundle.y_train, bundle.X_test, bundle.y_test,
                                       ix, iy, fn, [str(c) for c in bundle.class_names], mode="regions",
                                       n_grid=36, ref_values=ref, point_size=5,
                                       title=f"{name} — decision regions on '{fx}' vs '{fy}'", height=430)
            render_chart(fig, key=f"{key_prefix}_et_vs_rf_regions_{name.split()[0]}")
    note = p_selectbox("Show classification result detail for", ["Summary only", "Random Forest", "Extra Trees"],
                       key="et_vs_detail", default="Summary only")
    if note != "Summary only":
        r = next(x for x in res["rows"] if x["Model"] == note)
        from sklearn.metrics import classification_report
        yp = res["rf"].predict(Xte) if note == "Random Forest" else res["et"].predict(Xte)
        rep = classification_report(bundle.y_test, yp, target_names=[str(c) for c in bundle.class_names],
                                    output_dict=True, zero_division=0)
        show_dataframe(pd.DataFrame(rep).T.round(3))
    st.caption("Both ensembles are trained on the identical scaled training split and scored on the same test split. "
               "Random Forest usually edges ahead on accuracy; Extra Trees is typically faster to train (random thresholds "
               "need no sorting/search) and has lower variance per tree, but can underfit if the data has many irrelevant "
               "features or needs precise splits. The boundary panels above show the full-feature models sliced to the two "
               "chosen features (others held at the training median).")


def render() -> None:
    page_header(
        "Extra Trees",
        "Extremely Randomised Trees: like a Random Forest, but each split threshold is drawn at random instead of "
        "searched. More randomness per tree, lower variance, faster training — compare it directly with Random Forest.",
        icon="🎲",
    )

    bundle_in = dataset_bar("et", task="Classification",
                            caption="The active dataset is shared with every other page.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    if len(split["bundle"]["classes"] or []) < 2:
        st.warning("Extra Trees needs a classification target with at least two classes.")
        return

    section("Hyperparameters", "Ensemble size, split quality and the limits that shape each tree.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n_estimators = p_slider("Number of trees (n_estimators)", 1, 500, key="et_n_estimators", default=100,
                                    step=5)
        with c2:
            criterion = p_selectbox("Split criterion", ["gini", "entropy", "log_loss"], key="et_criterion",
                                    default="gini")
        with c3:
            max_depth = p_slider("Max depth per tree (0 = unlimited)", 0, 30, key="et_max_depth", default=0, step=1)
        with c4:
            max_features = p_selectbox("Features per split (max_features)", MF_OPTIONS, key="et_max_features",
                                       default="sqrt")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            min_samples_split = p_slider("Min samples to split", 2, 40, key="et_min_samples_split", default=2, step=1)
        with d2:
            min_samples_leaf = p_slider("Min samples per leaf", 1, 30, key="et_min_samples_leaf", default=1, step=1)
        with d3:
            bootstrap = p_checkbox("Bootstrap samples", key="et_bootstrap", default=False,
                                   help="Extra Trees typically do NOT bootstrap: every tree sees the whole training "
                                        "set, and randomness comes from random thresholds + random feature subsets.")
        with d4:
            oob = p_checkbox("Compute out-of-bag score", key="et_oob", default=True, disabled=not bootstrap,
                             help="OOB is only defined when bootstrap is on.")
        e1, e2 = st.columns([1, 3])
        with e1:
            p_number_input("Random state", key="et_rs", default=42, step=1)

    mf = _mf_value(max_features)
    md = int(max_depth) if int(max_depth) > 0 else None
    oob_flag = bool(oob and bootstrap)
    rs = int(st.session_state.get("p_et_rs", 42))
    hyper = (f"n={n_estimators}|crit={criterion}|md={md}|mss={min_samples_split}|msl={min_samples_leaf}|"
             f"mf={mf}|boot={bootstrap}|oob={oob_flag}|rs={rs}")
    full_sig = _signature(data_signature(split), hyper)

    def train():
        model = ExtraTreesClassifier(
            n_estimators=int(n_estimators), criterion=criterion, max_depth=md,
            min_samples_split=int(min_samples_split), min_samples_leaf=int(min_samples_leaf),
            max_features=mf, bootstrap=bool(bootstrap), oob_score=oob_flag, random_state=rs,
            n_jobs=(-1 if len(split["X_train"]) >= 5000 else 1))
        fit_model("et", "Extra Trees", model, task="Classification", split=split, hyper=hyper,
                  extras={"target": split["bundle"]["target"]})

    clicked = training_panel("et_train", "Train Extra Trees",
                             note="No threshold search per feature: each candidate feature gets one random threshold, "
                                  "then the best of those candidates is used — much cheaper than Random Forest.")
    if clicked or st.session_state.get("et_bundle") is None or \
            st.session_state.get("et_ds_sig") != data_signature(split):
        try:
            with st.spinner("Growing the Extra Trees ensemble …"):
                train()
                st.session_state["et_ds_sig"] = data_signature(split)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["et_bundle"]
    stale_notice(bundle, full_sig)
    est = bundle.estimator
    oob_score = getattr(est, "oob_score_", None)
    metric_row([
        ("OOB score", f"{oob_score:.4f}" if oob_score is not None else "not computed (bootstrap off)"),
        ("Test accuracy", f"{bundle.metrics['accuracy']:.4f}"),
        ("Trees", f"{len(est.estimators_)}"),
        ("Avg. tree depth", f"{np.mean([t.get_depth() for t in est.estimators_]):.1f}"),
        ("Bootstrap", "on" if est.bootstrap else "off (default for ET)"),
    ])
    if oob_score is not None:
        st.caption(f"**Out-of-bag score = {oob_score:.4f}** vs test accuracy {bundle.metrics['accuracy']:.4f} "
                   "(each training row scored only by trees that did not see it in their bootstrap sample).")

    section("Results", "Metrics on the test split, then the 2D/3D Visualization Studio, the individual-tree "
                       "inspector and the Random Forest vs Extra Trees comparison.")
    render_results(bundle, "et", extra_tabs=[
        ("⚖️ Random Forest vs Extra Trees", lambda: _compare_tab(bundle, "et")),
        ("🌳 Individual trees & ensemble", lambda: _trees_tab(bundle, "et")),
    ] + standard_diagnostics(bundle, "et", include=("importance", "confusion", "roc", "learning")))

    explanation(r"""
### Extra Trees (Extremely Randomised Trees)

**Same ensemble idea as Random Forest.** Extra Trees (Geurts, Ernst & Wehenkel, 2006) is a forest of
unpruned decision trees whose predictions are combined by majority vote / averaged class probabilities:
$$\hat{y}(x) = \arg\max_c \sum_{b=1}^{B}\mathbb{1}\!\left[T_b(x) = c\right]$$
It differs from Random Forest in **two** places, both pushing randomness further:

1. **Random thresholds.** In a Random Forest, each candidate feature is sorted and the *best* threshold
   (maximising impurity decrease) is chosen; then the best feature among the random subset wins. In Extra
   Trees, for each of the $m$ candidate features a **single random threshold** is drawn uniformly between
   the feature's minimum and maximum in the node, and the best of those $m$ random splits is used:
   $$s^* = \arg\min_{j \in \mathcal{F},\ t \sim U(x_j^{\min}, x_j^{\max})}\ \text{Impurity}(j, t)$$
   No sorting, no threshold sweep — much faster per node.
2. **No bootstrap by default.** Every tree is grown on the *entire* training set. Diversity comes purely
   from random thresholds and random feature subsets, not from resampling. (Bootstrap and OOB can still be
   enabled — the checkbox does exactly that.)

**Why it works.** A decision tree is unstable: change a threshold slightly and the predictions change.
Extra Trees randomise *harder*, so each individual tree has **higher variance** but **lower bias** than an
RF tree, and trees are less correlated ($\rho$ is smaller). In the variance formula
$$\text{Var}\!\left(\frac1B\sum_b T_b\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$
lower correlation $\rho$ is valuable, so the averaged Extra Trees ensemble often matches or beats Random
Forest, and it usually trains faster.

**When to prefer which.**
- **Extra Trees** — faster training, slightly stronger variance reduction, good when features are noisy or
  many; can underperform on datasets where only a few precise thresholds carry the signal (the random
  thresholds add bias).
- **Random Forest** — tends to be slightly more accurate on clean, lower-dimensional tabular data and
  supports OOB estimates natively (with bootstrap); the `bootstrap` checkbox lets you switch ET to that mode too.

**Feature importance.** As in Random Forest, impurity-based importance is the (averaged, normalised) total
weighted impurity decrease attributed to each feature across all splits. With random thresholds the
impurity decreases are noisier, but averaged over hundreds of trees the ranking stabilises and is
comparable to RF's — check whether both ensembles agree on the most important features.

**Decision boundaries.** Averaging many trees that each partition the space into rectangles produces a
smooth-looking boundary that can be non-linear and locally adaptive; comparing the two boundary panels in
the comparison tab shows how the extra randomness changes the shape of the regions.
""")


if __name__ == "__main__":
    render()
