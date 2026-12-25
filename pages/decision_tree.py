"""Decision Tree — recursive partitioning, complete tree view, complexity and importance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from utils.state_manager import p_checkbox, p_number_input, p_selectbox, p_slider, split_bundle
from utils.studio import (
    data_signature, fit_model, render_results, stale_notice, standard_diagnostics,
    training_panel, _signature,
)
from utils.tree_viz import render_tree, tree_stats
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2


def _tree_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    stats = tree_stats(est)
    metric_row([
        ("Total nodes", f"{stats['nodes']}"),
        ("Internal (split) nodes", f"{stats['internal']}"),
        ("Leaves (terminal)", f"{stats['leaves']}"),
        ("Actual depth", f"{stats['depth']}"),
        ("Criterion", str(est.criterion)),
        ("Splitter", str(est.splitter)),
    ])
    st.markdown("**Every node and branch of the fitted tree is drawn below — nothing is truncated.** "
                "Each box shows the split rule (or the leaf prediction), impurity, number of training samples, "
                "the class distribution and the predicted class. Background colour = majority class, shaded by "
                "impurity (darker = purer).")
    ok = render_tree(est, bundle.feature_names, bundle.class_names, key=f"{key_prefix}_tree",
                     task="Classification", height=700)
    if ok:
        with st.expander("Why is this the whole tree?  ·  tree statistics & DOT source", expanded=False):
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown(
                    "- **Root node** (top): contains all training samples; the first split is chosen to reduce "
                    "impurity the most.\n"
                    "- **Internal nodes**: each applies a threshold test `feature ≤ threshold`; the left branch "
                    "is True, the right is False.\n"
                    "- **Leaf nodes**: no further split; every observation reaching the leaf is predicted as the "
                    "majority class shown in `class = …`.\n"
                    f"- Scikit-learn also stops when a node has fewer than `min_samples_split={est.min_samples_split}` "
                    f"samples, a child would have fewer than `min_samples_leaf={est.min_samples_leaf}` samples, or the "
                    f"best split does not reduce impurity by at least `min_impurity_decrease={est.min_impurity_decrease}`."
                )
            with c2:
                st.markdown("The graph is laid out from the sklearn tree structure; you can zoom with the mouse wheel, "
                            "drag to pan, double-click to reset. Hovering is not needed for values — they are "
                            "printed on every node. The same algorithm powers the individual-tree tabs on the "
                            "Random Forest and Extra Trees pages, and the boosted trees on XGBoost.")
    # Feature importance quick view
    imp = bundle.importances()
    if imp is not None:
        render_chart(v2.importance_bar(imp, bundle.feature_names, title="Impurity-based feature importance"),
                     key=f"{key_prefix}_tree_imp")


def _complexity_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    split = bundle.extras.get("split")
    Xtr = split["X_train_scaled"] if split.get("scaler") is not None else split["X_train"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    st.markdown("**Depth / complexity experiment.** Fit a fresh decision tree at every depth limit on the same "
                "training split and score the same test split. Watch the training accuracy rise to 100% while "
                "the test accuracy peaks and then flattens or falls — the classic overfitting signature of a tree.")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        max_d = p_slider("Maximum depth to explore", 2, 20, key="dt_depth_max", default=12, step=1)
    with c2:
        run = st.button("Run depth experiment", key="dt_depth_exp", type="primary", width="stretch")
    cache_key = f"dt_depth_res_{data_signature(split)}_{max_d}_{est.criterion}_{est.splitter}_{est.min_samples_leaf}"
    if run or cache_key not in st.session_state:
        with st.spinner("Growing trees of increasing depth …"):
            rows = []
            for d in range(1, int(max_d) + 1):
                m = DecisionTreeClassifier(
                    criterion=est.criterion, splitter=est.splitter, max_depth=d,
                    min_samples_split=est.min_samples_split, min_samples_leaf=est.min_samples_leaf,
                    max_features=est.max_features, max_leaf_nodes=est.max_leaf_nodes,
                    min_impurity_decrease=est.min_impurity_decrease, class_weight=est.class_weight,
                    random_state=42)
                m.fit(Xtr, bundle.y_train)
                s = tree_stats(m)
                rows.append({
                    "Max depth": d, "Actual depth": s["depth"], "Leaves": s["leaves"], "Nodes": s["nodes"],
                    "Train accuracy": accuracy_score(bundle.y_train, m.predict(Xtr)),
                    "Test accuracy": accuracy_score(bundle.y_test, m.predict(Xte)),
                })
        st.session_state[cache_key] = rows
    df = pd.DataFrame(st.session_state[cache_key])
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["Max depth"], y=df["Train accuracy"], mode="lines+markers",
                                 name="Train accuracy", line=dict(color=v2.PALETTE[2], width=2.5)))
        fig.add_trace(go.Scatter(x=df["Max depth"], y=df["Test accuracy"], mode="lines+markers",
                                 name="Test accuracy", line=dict(color=v2.PALETTE[0], width=3)))
        cur = st.session_state.get("p_dt_max_depth")
        if cur is not None:
            fig.add_vline(x=float(cur), line_dash="dash", line_color="#16a34a",
                          annotation_text=f"current max_depth = {cur}")
        fig.update_layout(title="Accuracy vs maximum depth", xaxis_title="max_depth", yaxis_title="Accuracy",
                          height=420, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
        render_chart(fig, key=f"{key_prefix}_depth_acc")
    with c2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df["Leaves"], y=df["Train accuracy"], mode="lines+markers",
                                  name="Train accuracy", line=dict(color=v2.PALETTE[2], width=2.5)))
        fig2.add_trace(go.Scatter(x=df["Leaves"], y=df["Test accuracy"], mode="lines+markers",
                                  name="Test accuracy", line=dict(color=v2.PALETTE[0], width=3)))
        fig2.update_layout(title="Accuracy vs number of leaves (model complexity)", xaxis_title="Leaves",
                           yaxis_title="Accuracy", height=420, showlegend=False)
        render_chart(fig2, key=f"{key_prefix}_leaves_acc")
    show_dataframe(df.round(4))
    best = df.loc[df["Test accuracy"].idxmax()]
    overfit = df[df["Train accuracy"] >= 0.999]
    st.caption(
        f"Best test accuracy in this sweep: **{best['Test accuracy']:.3f}** at max_depth = **{int(best['Max depth'])}** "
        f"({int(best['Leaves'])} leaves). "
        + (f"A depth of {int(overfit.iloc[0]['Max depth'])} already reaches 100% training accuracy."
           if len(overfit) else "")
        + " Choose depth by cross-validation / validation data, not by the test set."
    )


def render() -> None:
    page_header(
        "Decision Tree",
        "A flow-chart of if/else questions learned from the data. Inspect the complete tree, change how splits "
        "are chosen and constrained, and see how depth controls the bias–variance trade-off.",
        icon="🌳",
    )

    bundle_in = dataset_bar("dt", task="Classification",
                            caption="The active dataset is shared with every other page.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    if len(split["bundle"]["classes"] or []) < 2:
        st.warning("Decision trees need a classification target with at least two classes.")
        return

    section("Hyperparameters", "Splitting criterion, splitter and the pre-pruning constraints that control tree size.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            criterion = p_selectbox("Split quality criterion", ["gini", "entropy", "log_loss"], key="dt_criterion",
                                    default="gini",
                                    help="gini = 1 − Σ p² (default, cheaper). entropy = −Σ p log₂ p. Both measure "
                                         "impurity of a node; log_loss is the same as entropy.")
        with c2:
            splitter = p_selectbox("Splitter", ["best", "random"], key="dt_splitter", default="best",
                                   help="best: evaluates every feature/threshold and picks the best. random: picks a "
                                        "random threshold per feature (faster, more random trees).")
        with c3:
            max_depth = p_slider("Max depth (0 = unlimited)", 0, 25, key="dt_max_depth", default=4, step=1,
                                 help="Maximum number of splits along any root-to-leaf path. Smaller = simpler, "
                                      "less overfitting.")
        with c4:
            min_samples_split = p_slider("Min samples to split a node", 2, 40, key="dt_min_samples_split",
                                         default=2, step=1)
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            min_samples_leaf = p_slider("Min samples per leaf", 1, 30, key="dt_min_samples_leaf", default=1, step=1)
        with d2:
            max_features = p_selectbox("Max features per split", ["None (all features)", "sqrt", "log2"],
                                       key="dt_max_features", default="None (all features)",
                                       help="Restricting the features considered at each split adds randomness "
                                            "(the idea behind Random Forests).")
        with d3:
            max_leaf_nodes = p_slider("Max leaf nodes (0 = unlimited)", 0, 60, key="dt_max_leaf_nodes", default=0,
                                      step=1, help="Grows the tree best-first instead of depth-first once a limit is set.")
        with d4:
            min_impurity = p_slider("Min impurity decrease", 0.0, 0.05, key="dt_min_impurity", default=0.0,
                                    step=0.001, help="A split is only accepted if it reduces impurity by at least this "
                                                     "fraction (weighted by sample proportion). Prunes tiny gains.")
        e1, e2, e3 = st.columns([1, 1, 2])
        with e1:
            class_weight = p_selectbox("Class weight", ["None", "balanced"], key="dt_class_weight", default="None",
                                       help="balanced re-weights classes inversely to their frequency — useful on "
                                            "imbalanced data.")
        with e2:
            p_number_input("Random state", key="dt_rs", default=42, step=1)
        with e3:
            rs = int(st.session_state.get("p_dt_rs", 42))
            st.caption("A single tree is highly interpretable but unstable: small data changes can produce a very "
                       "different tree. That variance is what Random Forests and Extra Trees average away.")

    mf = {"None (all features)": None, "sqrt": "sqrt", "log2": "log2"}[max_features]
    mln = int(max_leaf_nodes) if int(max_leaf_nodes) > 0 else None
    md = int(max_depth) if int(max_depth) > 0 else None
    hyper = (f"criterion={criterion}|splitter={splitter}|max_depth={md}|mss={min_samples_split}|"
             f"msl={min_samples_leaf}|mf={mf}|mln={mln}|mid={min_impurity}|cw={class_weight}|rs={rs}")
    full_sig = _signature(data_signature(split), hyper)

    def train():
        model = DecisionTreeClassifier(
            criterion=criterion, splitter=splitter, max_depth=md, min_samples_split=int(min_samples_split),
            min_samples_leaf=int(min_samples_leaf), max_features=mf, max_leaf_nodes=mln,
            min_impurity_decrease=float(min_impurity),
            class_weight=None if class_weight == "None" else class_weight, random_state=rs)
        fit_model("dt", f"DecisionTree ({criterion})", model, task="Classification", split=split, hyper=hyper,
                  extras={"target": split["bundle"]["target"]})

    clicked = training_panel("dt_train", "Train decision tree",
                             note="Greedy recursive partitioning: at each node the feature/threshold with the largest "
                                  "impurity decrease is chosen; there is no global optimisation and no backtracking.")
    if clicked or st.session_state.get("dt_bundle") is None or \
            st.session_state.get("dt_ds_sig") != data_signature(split):
        try:
            train()
            st.session_state["dt_ds_sig"] = data_signature(split)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["dt_bundle"]
    stale_notice(bundle, full_sig)
    stats = tree_stats(bundle.estimator)
    if stats["leaves"] == 1:
        callout("The tree stopped at the root (a single leaf) — no split improved the criterion under the current "
                "constraints. Increase max depth, lower min samples / min impurity decrease.", "warning")
    if stats["nodes"] > 400:
        callout(f"This tree has {stats['nodes']} nodes. The complete tree is still drawn (nothing truncated) — "
                "use the mouse wheel to zoom into regions, or limit max_depth / raise min_samples_leaf for a "
                "more readable tree.", "info")

    section("Results", "Metrics on the test split, then the 2D/3D Visualization Studio, the complete tree and the "
                       "complexity experiment.")
    render_results(bundle, "dt", extra_tabs=[
        ("🌳 Complete decision tree", lambda: _tree_tab(bundle, "dt")),
        ("📈 Depth & complexity experiment", lambda: _complexity_tab(bundle, "dt")),
    ] + standard_diagnostics(bundle, "dt", include=("confusion", "roc", "learning")))

    explanation(r"""
### Decision Tree

**What it is.** A decision tree recursively partitions the feature space into axis-aligned boxes. Each
**internal node** tests one feature against a threshold (`x_j ≤ t`); each **leaf** assigns a prediction.
The path from the root to a leaf is a human-readable rule: `if x_j ≤ t1 and x_k ≤ t2 then class = A`.

**Impurity measures.** For a node with class proportions $p_1,\dots,p_K$:
- **Gini impurity:** $G = 1 - \sum_{k=1}^{K} p_k^2$ — probability that two random draws from the node have
  different labels. Range $[0, 1-1/K]$; 0 for a pure node.
- **Entropy:** $H = -\sum_{k=1}^{K} p_k \log_2 p_k$ — expected information (bits) needed to describe a label.
  Range $[0, \log_2 K]$; 0 for a pure node.
- **log_loss** is entropy with natural logarithms (same splits, different numeric scale).

**Information gain of a split.** If a parent node with $N$ samples and impurity $I$ is split into children
with $N_L, N_R$ samples and impurities $I_L, I_R$:
$$\Delta I = I - \frac{N_L}{N}\,I_L - \frac{N_R}{N}\,I_R$$
The tree searches every feature and every midpoint between sorted values for the split that maximises
$\Delta I$, weights each child by its share of samples, then recurses on each child independently
(**recursive partitioning / greedy top-down induction**). It never revisits an earlier split, so the
result is not guaranteed to be the globally smallest tree.

**Stopping rules / pre-pruning.**
- `max_depth` — maximum root-to-leaf length.
- `min_samples_split` — don't split a node with fewer samples than this.
- `min_samples_leaf` — every leaf must keep at least this many samples (smooths the boundary).
- `max_features` — only consider a random subset of features at each split (`sqrt`, `log2`), adding
  diversity. This is the ingredient Random Forests build on.
- `max_leaf_nodes` — grow best-first until the number of leaves reaches the limit.
- `min_impurity_decrease` — reject splits whose weighted impurity drop is below the threshold.
- `class_weight="balanced"` — multiply each class's samples by $N/(K\cdot N_k)$ so minority classes count more.

**Overfitting and the complexity curve.** With unlimited depth a tree keeps splitting until every leaf is
pure — it memorises the training data, producing tiny boxes that follow noise. The depth experiment
shows training accuracy reaching 100% while test accuracy stagnates or declines. More leaves = higher
variance; fewer leaves = higher bias.

**Feature importance.** `feature_importances_` is the total weighted impurity decrease contributed by each
feature, normalised to sum to 1. It is computed on the training data and is biased towards
high-cardinality / continuous features.

**Decision boundary.** Each split is perpendicular to one feature axis, so the regions in the 2D/3D studio
are rectangles (staircase shapes) — the direct visual consequence of threshold tests on one feature at a time.
""")


if __name__ == "__main__":
    render()
