"""K-Nearest Neighbors — distance, neighbours, voting and decision regions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

from utils.state_manager import p_number_input, p_selectbox, p_slider, split_bundle
from utils.studio import (
    auto_train, data_signature, fit_model, render_results, stale_notice, standard_diagnostics,
    training_panel, _signature,
)
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2


def _vote_table(bundle, q: int) -> tuple[pd.DataFrame, float]:
    """Return the actual K neighbours (as found by the fitted model) for test row q."""
    est = bundle.estimator
    split = bundle.extras["split"]
    scaler = split.get("scaler")
    Xq = bundle.X_test[[q]]
    if scaler is not None:
        Xq = scaler.transform(Xq)
    dist, idx = est.kneighbors(Xq, return_distance=True)
    dist, idx = np.asarray(dist[0], dtype=float), np.asarray(idx[0], dtype=int)
    if est.weights == "distance":
        w = 1.0 / np.maximum(dist, 1e-12)
        w[dist <= 1e-12] = 1e6
    else:
        w = np.ones_like(dist)
    rows = []
    for rank, (d, i, wi) in enumerate(zip(dist, idx, w), start=1):
        cls = int(bundle.y_train[i])
        rows.append({"Rank": rank, "Training row": int(i), "Distance": float(d),
                     "Class": str(bundle.class_names[cls]), "Weight": float(wi),
                     "Vote share": float(wi / w.sum())})
    return pd.DataFrame(rows), float(dist.max())


def _inspector(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    n_test = len(bundle.X_test)
    if n_test == 0:
        st.info("No test observations.")
        return
    c1, c2, c3 = st.columns([1.4, 1, 1])
    with c1:
        q = p_slider("Test observation index", 0, n_test - 1, key="knn_query_idx", default=0)
    fn = bundle.feature_names
    with c2:
        fx = p_selectbox("Plot feature X", fn, key="knn_q_fx", default=fn[0])
    with c3:
        fy = p_selectbox("Plot feature Y", fn, key="knn_q_fy", default=fn[1] if len(fn) > 1 else fn[0])
    ix, iy = fn.index(fx), fn.index(fy)

    table, radius = _vote_table(bundle, int(q))
    pred = int(bundle.y_pred_test[int(q)])
    actual = int(bundle.y_test[int(q)])
    votes = table.groupby("Class")["Weight"].sum().reindex([str(c) for c in bundle.class_names]).fillna(0.0)
    metric_row([
        ("Query observation", f"test row #{int(q)}"),
        ("True class", str(bundle.class_names[actual])),
        ("Predicted class", str(bundle.class_names[pred]),
         None, "✓ correct" if pred == actual else "✗ wrong"),
        ("K", str(est.n_neighbors)),
        ("Distance to K-th neighbour", f"{table['Distance'].iloc[-1]:.4f}"),
    ])

    # --- 2D view of the neighbourhood ---
    k_colors = v2.PALETTE
    fig = go.Figure()
    for c in range(len(bundle.class_names)):
        m = bundle.y_train == c
        fig.add_trace(go.Scatter(x=bundle.X_train[m, ix], y=bundle.X_train[m, iy], mode="markers",
                                 name=f"Train · {bundle.class_names[c]}",
                                 marker=dict(size=7, color=k_colors[c % len(k_colors)], opacity=0.35)))
    nb_idx = table["Training row"].to_numpy(dtype=int)
    for i, (_, row) in enumerate(table.iterrows()):
        ti = int(row["Training row"])
        c = int(bundle.y_train[ti])
        fig.add_trace(go.Scatter(
            x=[bundle.X_test[q, ix], bundle.X_train[ti, ix]], y=[bundle.X_test[q, iy], bundle.X_train[ti, iy]],
            mode="lines", line=dict(color=k_colors[c % len(k_colors)], width=2.5), opacity=0.8,
            showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=[bundle.X_train[ti, ix]], y=[bundle.X_train[ti, iy]], mode="markers+text",
            text=[f"#{i + 1}"], textposition="top center", textfont=dict(size=11, color="#111827"),
            marker=dict(size=17, color=k_colors[c % len(k_colors)], symbol="star",
                        line=dict(width=2, color="#111827")),
            name=f"Neighbour #{i + 1} · {bundle.class_names[c]}",
            hovertemplate=f"Neighbour #{i + 1}<br>train row {ti}<br>distance {row['Distance']:.4f}"
                          f"<br>class {row['Class']}<extra></extra>",
            legendgroup="neighbours", showlegend=(i == 0), legendgrouptitle_text="Neighbours"))
    fig.add_trace(go.Scatter(x=[bundle.X_test[q, ix]], y=[bundle.X_test[q, iy]], mode="markers",
                             name="Query observation",
                             marker=dict(size=19, color="#facc15", symbol="diamond",
                                         line=dict(width=2.5, color="#111827"))))
    # Visual radius: farthest plotted neighbour in the 2D projection.
    if radius > 0:
        dx = bundle.X_train[nb_idx, ix] - bundle.X_test[q, ix]
        dy = bundle.X_train[nb_idx, iy] - bundle.X_test[q, iy]
        r2d = float(np.max(np.hypot(dx, dy)))
        theta = np.linspace(0, 2 * np.pi, 120)
        fig.add_trace(go.Scatter(x=bundle.X_test[q, ix] + r2d * np.cos(theta),
                                 y=bundle.X_test[q, iy] + r2d * np.sin(theta), mode="lines",
                                 name="Neighbourhood radius (2D projection)",
                                 line=dict(color="#111827", dash="dot", width=2), hoverinfo="skip"))
    fig.update_layout(title=f"K = {est.n_neighbors} neighbours of test row #{int(q)}",
                      xaxis_title=fx, yaxis_title=fy, height=560,
                      legend=dict(orientation="h", y=1.03, x=0.5, xanchor="center", yanchor="bottom"))
    render_chart(fig, key=f"{key_prefix}_knn_inspector")
    st.caption("Neighbours are found by the **trained model** in the full scaled feature space; this chart "
               "places them on the two chosen features. The dotted circle is the plotted 2D distance to "
               "the farthest neighbour (a visual aid, not the model's distance).")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown("**Neighbours and their votes**")
        show_dataframe(table.round(4))
    with c2:
        st.markdown("**Weighted vote per class**")
        figv = go.Figure(go.Bar(x=[str(c) for c in votes.index], y=votes.values,
                                marker_color=[k_colors[i % len(k_colors)] for i in range(len(votes))],
                                text=[f"{v:.3f}" for v in votes.values], textposition="outside"))
        figv.update_layout(title=f"Vote weights ({est.weights})", yaxis_title="Total weight", height=340,
                           xaxis_title="Class")
        render_chart(figv, key=f"{key_prefix}_knn_votes")
        total = float(votes.sum())
        st.caption(f"Predicted class = **{votes.idxmax()}** with {votes.max() / max(total, 1e-12) * 100:.1f}% "
                   f"of the vote weight. "
                   + ("Each neighbour counts equally." if est.weights == "uniform" else
                      "Closer neighbours vote louder with weight 1 / distance."))


def _k_compare(bundle, key_prefix: str) -> None:
    split = bundle.extras.get("split")
    if split is None:
        st.info("Split information is unavailable.")
        return
    c1, c2 = st.columns([1.5, 1])
    with c1:
        st.markdown("Train a fresh KNN for every K below on the same scaled training split and score it on "
                    "the same test split. This shows the bias–variance trade-off of K.")
    with c2:
        run = st.button("Run K comparison", key="knn_k_compare", type="primary", width="stretch")
    est = bundle.estimator
    Xtr = split["X_train_scaled"] if split.get("scaler") is not None else split["X_train"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    if run or "knn_k_results" not in st.session_state:
        n = len(Xtr)
        ks = sorted({min(k, n - 1) for k in (1, 3, 5, 7, 9, 11, 15, 21, 25, 35) if k < n})
        with st.spinner("Training KNN for each K …"):
            rows = []
            for k in ks:
                m = KNeighborsClassifier(n_neighbors=int(k), metric=est.metric, weights=est.weights,
                                         algorithm=est.algorithm, p=est.p)
                m.fit(Xtr, bundle.y_train)
                yp = m.predict(Xte)
                rows.append({"K": int(k), "Test accuracy": accuracy_score(bundle.y_test, yp),
                             "Test F1 (weighted)": f1_score(bundle.y_test, yp, average="weighted"),
                             "Train accuracy": accuracy_score(bundle.y_train, m.predict(Xtr))})
        st.session_state["knn_k_results"] = rows
    rows = st.session_state["knn_k_results"]
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["K"], y=df["Test accuracy"], mode="lines+markers", name="Test accuracy",
                             line=dict(color=v2.PALETTE[0], width=3)))
    fig.add_trace(go.Scatter(x=df["K"], y=df["Train accuracy"], mode="lines+markers", name="Training accuracy",
                             line=dict(color=v2.PALETTE[1], width=2.5, dash="dot")))
    fig.add_vline(x=int(est.n_neighbors), line_dash="dash", line_color="#16a34a",
                  annotation_text=f"current K = {est.n_neighbors}")
    fig.update_layout(title="Accuracy vs K (same data, same metric and weights)", xaxis_title="K (number of neighbours)",
                      yaxis_title="Accuracy", height=430,
                      legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", yanchor="bottom"))
    render_chart(fig, key=f"{key_prefix}_k_curve")
    show_dataframe(df.round(4))
    best = df.loc[df["Test accuracy"].idxmax()]
    st.caption(f"Best test accuracy in this sweep: K = **{int(best['K'])}** ({best['Test accuracy']:.3f}). "
               "Small K → flexible, low bias, high variance (jagged boundaries, sensitive to noise). "
               "Large K → smooth boundaries, high bias, may wash out small classes. Always choose K on "
               "validation data, not the test set.")


def render() -> None:
    page_header(
        "K-Nearest Neighbors",
        "A lazy learner: to classify a new observation it finds the K closest training points and lets "
        "them vote. Explore how K, the distance metric and neighbour weighting reshape the decision "
        "boundary, and inspect the actual neighbours of any test observation.",
        icon="🔍",
    )

    bundle_in = dataset_bar("knn", task="Classification",
                            caption="The active dataset is shared with every other page.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    if len(split["bundle"]["classes"] or []) < 2:
        st.warning("KNN needs a classification target with at least two classes.")
        return
    n_train = len(split["X_train"])

    section("Hyperparameters", "The neighbourhood size K, how distance is measured, and how neighbours vote.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            k = p_slider("Number of neighbors (K)", 1, max(2, min(50, n_train - 1)), key="knn_k", default=5, step=1)
        with c2:
            metric = p_selectbox("Distance metric", ["euclidean", "manhattan", "minkowski", "chebyshev"],
                                 key="knn_metric", default="euclidean")
        with c3:
            weights = p_selectbox("Vote weights", ["uniform", "distance"], key="knn_weights", default="uniform",
                                  help="uniform: every neighbour has one vote. distance: vote weight = 1 / distance.")
        with c4:
            algorithm = p_selectbox("Algorithm (search structure)", ["auto", "ball_tree", "kd_tree", "brute"],
                                    key="knn_algorithm", default="auto",
                                    help="Only changes how neighbours are searched, not the result (brute is exact).")
        d1, d2, d3 = st.columns([1, 1, 2])
        with d1:
            p = p_slider("Minkowski power p", 1, 5, key="knn_p", default=2,
                         disabled=(metric != "minkowski"),
                         help="p=1 → Manhattan, p=2 → Euclidean. Only used when metric = minkowski.")
        with d2:
            n_jobs = -1
        with d3:
            st.caption(f"Training rows available: **{n_train}**. K cannot exceed the number of training rows. "
                       "Features are scaled with the shared scaling setting — distance-based methods are "
                       "very sensitive to feature scale.")

    hyper = f"k={k}|metric={metric}|weights={weights}|algo={algorithm}|p={p}"
    full_sig = _signature(data_signature(split), hyper)

    def train():
        model = KNeighborsClassifier(n_neighbors=int(k), metric=metric, weights=weights,
                                     algorithm=algorithm, p=int(p), n_jobs=n_jobs)
        fit_model("knn", "K-Nearest Neighbors", model, task="Classification", split=split, hyper=hyper,
                  extras={"target": split["bundle"]["target"]})

    clicked = training_panel("knn_train", "Train model",
                             note="KNN stores the training data; 'training' just builds the search index. "
                                  "Predictions are computed on demand from the nearest neighbours.")
    if clicked or st.session_state.get("knn_bundle") is None or \
            st.session_state.get("knn_ds_sig") != data_signature(split):
        try:
            train()
            st.session_state["knn_ds_sig"] = data_signature(split)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["knn_bundle"]
    stale_notice(bundle, full_sig)

    section("Results", "Metrics on the held-out test split, followed by the 2D/3D Visualization Studio.")
    render_results(bundle, "knn", extra_tabs=[
        ("🔎 Nearest-neighbour inspector", lambda: _inspector(bundle, "knn")),
        ("📊 Compare K values", lambda: _k_compare(bundle, "knn")),
    ] + standard_diagnostics(bundle, "knn", include=("confusion", "roc", "learning")))

    explanation(r"""
### K-Nearest Neighbors

**Idea.** KNN has no equation to fit and no parameters to learn during training. It memorises the
training set and, at prediction time, looks up the **K most similar training observations**.

**1. Distance.** The similarity between a query $x$ and a training point $x^{(i)}$ is a distance —
by default Euclidean:
$$d(x, x^{(i)}) = \sqrt{\sum_{j=1}^{d}\left(x_j - x^{(i)}_j\right)^2}$$
**Manhattan** distance sums absolute differences $\sum_j |x_j - x^{(i)}_j|$. **Minkowski** generalises both:
$$d_p(x, x^{(i)}) = \left(\sum_{j=1}^{d}\left|x_j - x^{(i)}_j\right|^p\right)^{1/p}, \qquad p=1 \text{ Manhattan},\ p=2 \text{ Euclidean}.$$
**Chebyshev** is the $p \to \infty$ limit: the largest absolute difference along any feature.
Because every feature contributes to the sum, **features must be on comparable scales** — a feature
measured in thousands dominates one measured in tenths. That is why scaling is applied first.

**2. Neighbours.** Sort all training points by distance and keep the K closest.

**3. Voting.** Each neighbour casts a vote for its class:
- **uniform:** each of the K neighbours gets weight 1; the majority class wins.
- **distance:** neighbour $i$ gets weight $w_i = 1 / d(x, x^{(i)})$ — closer neighbours decide.
$$\hat{y} = \arg\max_{c}\ \sum_{i \in \mathcal{N}_K(x)} w_i \cdot \mathbb{1}\!\left[y^{(i)} = c\right]$$

**Choosing K.**
- **Small K** (e.g. 1): the boundary hugs every training point → low bias, very high variance, overfits noise; one mislabelled neighbour can flip a prediction.
- **Large K**: boundaries are smooth and stable → lower variance, higher bias; small classes can be outvoted; at $K = n$ every prediction is the global majority class.

**Decision boundary.** Predictions are piecewise constant, so boundaries are non-linear and follow the
shape of the data. With 2 features KNN regions are unions of Voronoi cells; you can see the "staircase"
razor edges in the 2D studio and the real prediction slices in 3D.

**Search algorithms.** `kd_tree` and `ball_tree` speed up exact neighbour search in low-to-moderate
dimensions; `brute` compares against every training point. They return the **same neighbours** — the
choice only affects speed. `auto` lets scikit-learn decide. For high-dimensional data, tree methods
degrade toward brute force.

**Weights 'distance'.** When a query coincides with a training point ($d = 0$) that point receives
essentially all the weight — the prediction is the label of that exact training point.
""")


if __name__ == "__main__":
    render()
