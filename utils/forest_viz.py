"""Real Random Forest / tree-ensemble diagnostics and prediction animations.

Everything in this module is computed from the fitted trees themselves:
tree scores, depths, leaf sample counts, root splits, a selected observation's
actual root-to-leaf route, and the running vote/probability average as trees
are added one at a time.  No frame is hand-authored or mocked.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import accuracy_score, r2_score

from utils.visualization_2d import PALETTE
from utils.tree_viz import tree_decision_path


def _class_names(class_names: Optional[Sequence]) -> list[str]:
    if class_names is None:
        return []
    return [str(c) for c in class_names]


def _align_tree_proba(tree, p: np.ndarray, classes: Sequence) -> np.ndarray:
    """Map a tree's ``predict_proba`` columns onto the forest's class order."""
    classes = np.asarray(classes)
    p = np.asarray(p, dtype=float).ravel()
    out = np.zeros(len(classes), dtype=float)
    tree_classes = np.asarray(getattr(tree, "classes_", classes)).ravel()
    if len(p) == len(tree_classes):
        for tc, prob in zip(tree_classes, p):
            loc = np.where(classes == tc)[0]
            if len(loc):
                out[int(loc[0])] = prob
            elif 0 <= int(tc) < len(classes):
                out[int(tc)] = prob
    elif len(p) == len(classes):
        out[:] = p
    return out


def leaf_probabilities(tree, leaf: int) -> np.ndarray:
    """Class distribution in a leaf, normalised to sum to one."""
    v = np.asarray(tree.tree_.value[leaf], dtype=float).ravel()
    s = float(v.sum())
    return v / s if s > 0 else v


def tree_leaf_info(tree, x_scaled: Sequence[float]) -> dict:
    """Actual leaf, class distribution, sample count and prediction for one row."""
    nodes, edges, leaf = tree_decision_path(tree, x_scaled)
    value = np.asarray(tree.tree_.value[leaf], dtype=float).ravel()
    total = float(value.sum())
    proba = value / total if total > 0 else value
    return {
        "nodes": nodes,
        "edges": edges,
        "leaf": int(leaf),
        "samples": int(tree.tree_.n_node_samples[leaf]),
        "value": value,
        "proba": proba,
        "prediction": int(np.argmax(proba)) if len(proba) else -1,
        "depth": int(len(nodes) - 1),
    }


def tree_path_rows(tree, x_scaled: Sequence[float], feature_names: Sequence[str],
                   class_names: Optional[Sequence] = None,
                   task: str = "Classification") -> list[dict]:
    """Human-readable, real split decisions along one observation's path."""
    x = np.asarray(x_scaled, dtype=float).ravel()
    t = tree.tree_
    names = list(feature_names)
    cn = _class_names(class_names)
    nodes, _edges, leaf = tree_decision_path(tree, x)
    rows = []
    for step_i, node in enumerate(nodes):
        left = int(t.children_left[node])
        right = int(t.children_right[node])
        is_leaf = left == -1 or right == -1
        value = np.asarray(t.value[node], dtype=float).ravel()
        total = float(value.sum())
        if task == "Classification" and len(value) > 1:
            pred = cn[int(np.argmax(value))] if cn and int(np.argmax(value)) < len(cn) else str(int(np.argmax(value)))
            dist = ", ".join(
                f"{cn[k] if k < len(cn) else k}: {value[k] / total * 100:.1f}%"
                for k in range(len(value))
            ) if total > 0 else ""
        else:
            pred = f"{value[0]:.4f}" if len(value) else "-"
            dist = pred
        if is_leaf:
            rule = "LEAF → predict " + pred
            went = "stop"
        else:
            f_idx = int(t.feature[node])
            fname = names[f_idx] if f_idx < len(names) else f"x{f_idx}"
            thr = float(t.threshold[node])
            go_left = x[f_idx] <= thr
            rule = f"{fname} ≤ {thr:.4f} ?"
            went = "True → left" if go_left else "False → right"
            rule += f"  (x = {x[f_idx]:.4f})"
        rows.append({
            "Step": step_i,
            "Node": int(node),
            "Rule": rule,
            "Decision": went,
            "Samples in node": int(t.n_node_samples[node]),
            "Impurity": float(t.impurity[node]),
            "Class distribution": dist,
            "Prediction": pred,
        })
    return rows


def forest_tree_stats(est, X_eval: np.ndarray, y_eval: np.ndarray, task: str = "Classification",
                      feature_names: Optional[Sequence[str]] = None) -> list[dict]:
    """Per-tree test score, depth, leaves, leaf sample counts and root split."""
    X_eval = np.asarray(X_eval, dtype=float)
    y_eval = np.asarray(y_eval)
    names = list(feature_names or [])
    rows = []
    for i, tree in enumerate(est.estimators_):
        t = tree.tree_
        leaf_mask = t.children_left == -1
        leaf_samples = np.asarray(t.n_node_samples, dtype=float)[leaf_mask]
        if task == "Classification":
            score = float(accuracy_score(y_eval, tree.predict(X_eval)))
        else:
            score = float(r2_score(y_eval, tree.predict(X_eval)))
        if t.children_left[0] == -1:
            root_feature = "constant root (leaf)"
            root_threshold = np.nan
        else:
            f_idx = int(t.feature[0])
            root_feature = names[f_idx] if f_idx < len(names) else f"x{f_idx}"
            root_threshold = float(t.threshold[0])
        rows.append({
            "Tree": i,
            "Test score": score,
            "Depth": int(tree.get_depth()),
            "Leaves": int(tree.get_n_leaves()),
            "Nodes": int(t.node_count),
            "Min leaf samples": int(leaf_samples.min()) if leaf_samples.size else 0,
            "Mean leaf samples": float(leaf_samples.mean()) if leaf_samples.size else 0.0,
            "Max leaf samples": int(leaf_samples.max()) if leaf_samples.size else 0,
            "Root split feature": root_feature,
            "Root threshold": root_threshold,
        })
    return rows


def forest_overview_figure(est, X_eval: np.ndarray, y_eval: np.ndarray, selected_tree: int = 0,
                           forest_score: Optional[float] = None,
                           task: str = "Classification",
                           feature_names: Optional[Sequence[str]] = None,
                           class_names: Optional[Sequence] = None) -> go.Figure:
    """Two-panel overview of every real tree: score over index, depth vs score."""
    stats = forest_tree_stats(est, X_eval, y_eval, task=task, feature_names=feature_names)
    df = pd.DataFrame(stats)
    sel = int(np.clip(int(selected_tree), 0, len(df) - 1)) if len(df) else 0
    if forest_score is None:
        forest_score = float(df["Test score"].mean()) if len(df) else np.nan
    score_name = "accuracy" if task == "Classification" else "R²"
    sizes = 8 + 16 * np.sqrt(df["Leaves"].to_numpy(dtype=float) / max(1.0, float(df["Leaves"].max())))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=False,
                        specs=[[{"type": "xy"}], [{"type": "xy"}]],
                        row_heights=[0.56, 0.44], vertical_spacing=0.16,
                        subplot_titles=(
                            f"Every tree in the fitted forest: test {score_name} (marker size ∝ leaves, colour = depth)",
                            f"Depth vs test {score_name} (marker size ∝ leaves; star = selected tree #{sel})",
                        ))
    hover = [
        f"Tree #{int(r.Tree)}<br>Test {score_name}: {r['Test score']:.4f}<br>Depth: {int(r.Depth)}"
        f"<br>Leaves: {int(r.Leaves)} · nodes: {int(r.Nodes)}"
        f"<br>Leaf samples: min {int(r['Min leaf samples'])} / mean {r['Mean leaf samples']:.1f} / "
        f"max {int(r['Max leaf samples'])}<br>Root split: {r['Root split feature']}"
        + (f" ≤ {r['Root threshold']:.4f}" if np.isfinite(r["Root threshold"]) else "")
        for _, r in df.iterrows()
    ]
    fig.add_trace(go.Scatter(
        x=df["Tree"], y=df["Test score"], mode="markers", name="Tree",
        marker=dict(size=sizes, color=df["Depth"], colorscale="Viridis", showscale=True,
                    colorbar=dict(title="Tree depth", len=0.52, y=0.76),
                    line=dict(width=0.8, color="#0f172a")),
        hovertext=hover, hovertemplate="%{hovertext}<extra></extra>",
    ), row=1, col=1)
    if len(df):
        fig.add_trace(go.Scatter(
            x=[df.loc[sel, "Tree"]], y=[df.loc[sel, "Test score"]], mode="markers",
            name=f"Selected tree #{sel}",
            marker=dict(size=float(sizes[sel]) + 11, color="rgba(0,0,0,0)", symbol="star",
                        line=dict(color="#dc2626", width=2.8)),
            hoverinfo="skip",
        ), row=1, col=1)
    fig.add_hline(y=float(forest_score), line_dash="dash", line_color="#16a34a",
                  annotation_text=f"forest test {score_name} = {float(forest_score):.4f}",
                  annotation_position="top left", row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df["Depth"], y=df["Test score"], mode="markers", name="Depth vs score",
        marker=dict(size=sizes, color=df["Leaves"], colorscale="Turbo", showscale=True,
                    colorbar=dict(title="Leaves in tree", len=0.42, y=0.21),
                    line=dict(width=0.8, color="#0f172a")),
        hovertext=hover, hovertemplate="%{hovertext}<extra></extra>", showlegend=False,
    ), row=2, col=1)
    if len(df):
        fig.add_trace(go.Scatter(
            x=[df.loc[sel, "Depth"]], y=[df.loc[sel, "Test score"]], mode="markers",
            name=f"Selected tree #{sel}",
            marker=dict(size=float(sizes[sel]) + 11, color="rgba(0,0,0,0)", symbol="star",
                        line=dict(color="#dc2626", width=2.8)),
            hoverinfo="skip", showlegend=False,
        ), row=2, col=1)
    fig.update_xaxes(title_text="Tree index (fitted order)", row=1, col=1)
    fig.update_yaxes(title_text=f"Test {score_name}", row=1, col=1)
    fig.update_xaxes(title_text="Tree depth", row=2, col=1)
    fig.update_yaxes(title_text=f"Test {score_name}", row=2, col=1)
    fig.update_layout(height=690, showlegend=False,
                      margin=dict(l=65, r=35, t=80, b=50),
                      title=dict(text=f"Forest overview · {len(df)} fitted trees", x=0.5, xanchor="center"))
    return fig


def forest_prediction_steps(est, x_row: Sequence[float], task: str = "Classification") -> dict:
    """Running tree-by-tree aggregation for one observation.

    For classification, returns each tree's class probabilities, cumulative
    probability average, cumulative hard-vote share and the running forest
    prediction after each tree.  For regression, returns cumulative averages.
    The final classification probability average is checked against the
    estimator's own ``predict_proba`` output where available.
    """
    x = np.asarray(x_row, dtype=float).reshape(1, -1)
    trees = list(est.estimators_)
    n_trees = len(trees)
    out: dict = {"task": task, "n_trees": n_trees, "x": x}
    if task == "Classification":
        classes = np.asarray(getattr(est, "classes_", np.arange(len(trees[0].predict_proba(x)[0])))).ravel()
        k_classes = len(classes)
        P = np.zeros((n_trees, k_classes), dtype=float)
        hard = np.zeros((n_trees, k_classes), dtype=float)
        for i, tree in enumerate(trees):
            p = _align_tree_proba(tree, tree.predict_proba(x), classes)
            P[i] = p
            hard[i, int(np.argmax(p))] = 1.0
        cum_proba = np.cumsum(P, axis=0) / np.arange(1, n_trees + 1)[:, None]
        cum_hard = np.cumsum(hard, axis=0) / np.arange(1, n_trees + 1)[:, None]
        cum_pred = np.argmax(cum_proba, axis=1)
        out.update({
            "classes": classes, "per_tree_proba": P, "per_tree_hard_votes": hard,
            "cumulative_proba": cum_proba, "cumulative_hard_vote_share": cum_hard,
            "per_tree_pred": np.argmax(P, axis=1), "cumulative_pred": cum_pred,
            "final_proba": cum_proba[-1] if n_trees else np.array([]),
            "final_hard_vote_share": cum_hard[-1] if n_trees else np.array([]),
            "final_pred": int(cum_pred[-1]) if n_trees else -1,
        })
        try:
            out["estimator_proba"] = np.asarray(est.predict_proba(x), dtype=float).ravel()
            out["matches_estimator"] = bool(np.allclose(out["estimator_proba"], out["final_proba"], atol=1e-10))
        except Exception:
            out["estimator_proba"] = None
            out["matches_estimator"] = None
    else:
        vals = np.array([float(np.asarray(tree.predict(x)).ravel()[0]) for tree in trees], dtype=float)
        cum_mean = np.cumsum(vals) / np.arange(1, n_trees + 1)
        out.update({
            "per_tree_pred": vals, "cumulative_mean": cum_mean,
            "final_pred": float(cum_mean[-1]) if n_trees else float("nan"),
        })
        try:
            out["estimator_prediction"] = float(np.asarray(est.predict(x)).ravel()[0])
            out["matches_estimator"] = bool(np.allclose(out["estimator_prediction"], out["final_pred"], atol=1e-8))
        except Exception:
            out["estimator_prediction"] = None
            out["matches_estimator"] = None
    return out


def forest_animation_figure(steps: dict, k: int, class_names: Optional[Sequence] = None,
                            sample_label: str = "") -> go.Figure:
    """Frame for the first ``k`` trees (``k`` = 0 means no trees yet)."""
    k = int(np.clip(int(k), 0, int(steps["n_trees"])))
    task = steps["task"]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("Current aggregation over the first k trees",
                                        "Running value as trees are added"))
    if task == "Classification":
        cn = _class_names(class_names) or [str(c) for c in steps["classes"]]
        K = len(cn)
        if k > 0:
            probs = steps["cumulative_proba"][k - 1]
            pred = int(np.argmax(probs))
            colors = [PALETTE[c % len(PALETTE)] for c in range(K)]
            fig.add_trace(go.Bar(
                x=cn, y=probs, marker_color=colors, opacity=0.55,
                text=[f"{p:.3f}" for p in probs], textposition="outside",
                name="Mean probability", showlegend=False,
                hovertemplate="Class %{x}<br>Mean tree probability: %{y:.4f}<extra></extra>",
            ), row=1, col=1)
            # Outline the winning bar and mark the true class.
            fig.add_trace(go.Bar(
                x=[cn[pred]], y=[probs[pred]], marker_color=colors[pred],
                text=[f"predicted: {cn[pred]}"], textposition="inside",
                name="Forest prediction at k", showlegend=False,
                hovertemplate="Predicted class %{x}<extra></extra>",
            ), row=1, col=1)
            xs = np.arange(1, k + 1)
            for c in range(K):
                fig.add_trace(go.Scatter(
                    x=xs, y=steps["cumulative_proba"][:k, c], mode="lines+markers",
                    name=f"P({cn[c]}) · mean", line=dict(color=colors[c], width=2.6),
                    marker=dict(size=4),
                    hovertemplate=f"{cn[c]}: after %{{x}} trees = %{{y:.4f}}<extra></extra>",
                ), row=1, col=2)
            fig.add_trace(go.Scatter(
                x=[k], y=[probs[pred]], mode="markers", showlegend=False,
                marker=dict(size=14, color="#facc15", symbol="star", line=dict(width=2, color="#111827")),
                hovertemplate=f"after {k} trees: predict {cn[pred]} ({probs[pred]:.3f})<extra></extra>",
            ), row=1, col=2)
            fig.update_yaxes(range=[0, 1.08], title_text="Probability / vote share", row=1, col=1)
            fig.update_yaxes(range=[0, 1.05], title_text="Running mean probability", row=1, col=2)
            fig.update_xaxes(title_text="Class", row=1, col=1)
            fig.update_xaxes(title_text="Number of trees included (k)", row=1, col=2)
            fig.update_layout(title=dict(
                text=(f"Tree-by-tree forest prediction · {k} of {steps['n_trees']} trees · "
                      f"current forest prediction: {cn[pred]}" + (f" · {sample_label}" if sample_label else "")),
                x=0.5, xanchor="center"))
        else:
            fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper",
                               text="No trees aggregated yet - press <b>Start</b> to add trees one by one.",
                               showarrow=False, font=dict(size=15))
            fig.update_xaxes(visible=False, row=1, col=1)
            fig.update_yaxes(visible=False, row=1, col=1)
            fig.update_xaxes(visible=False, row=1, col=2)
            fig.update_yaxes(visible=False, row=1, col=2)
            fig.update_layout(title=dict(
                text=f"Tree-by-tree forest prediction · 0 of {steps['n_trees']} trees", x=0.5,
                xanchor="center"))
    else:
        if k > 0:
            xs = np.arange(1, k + 1)
            vals = steps["cumulative_mean"][:k]
            pred = float(vals[-1])
            fig.add_trace(go.Scatter(x=xs, y=vals, mode="lines+markers", name="Running mean prediction",
                                     line=dict(color=PALETTE[0], width=3), marker=dict(size=5)),
                          row=1, col=1)
            fig.add_trace(go.Scatter(x=xs, y=steps["per_tree_pred"][:k], mode="markers", name="Individual tree",
                                     marker=dict(size=6, color=PALETTE[1], opacity=0.55)), row=1, col=1)
            fig.add_trace(go.Scatter(x=[k], y=[pred], mode="markers+text", text=[f"  {pred:.3f}"],
                                     textposition="top right", showlegend=False,
                                     marker=dict(size=14, color="#facc15", symbol="star",
                                                 line=dict(width=2, color="#111827"))), row=1, col=1)
            fig.add_trace(go.Bar(x=["Current forest average"], y=[pred], marker_color=PALETTE[0],
                                 text=[f"{pred:.4f}"], textposition="outside", showlegend=False),
                          row=1, col=2)
            fig.update_yaxes(title_text="Prediction", row=1, col=1)
            fig.update_xaxes(title_text="Number of trees included (k)", row=1, col=1)
            fig.update_yaxes(title_text="Prediction", row=1, col=2)
            fig.update_layout(title=dict(
                text=(f"Tree-by-tree forest prediction · {k} of {steps['n_trees']} trees · "
                      f"current average: {pred:.4f}" + (f" · {sample_label}" if sample_label else "")),
                x=0.5, xanchor="center"))
        else:
            fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper",
                               text="No trees aggregated yet - press <b>Start</b> to add trees one by one.",
                               showarrow=False, font=dict(size=15))
            fig.update_xaxes(visible=False, row=1, col=1)
            fig.update_yaxes(visible=False, row=1, col=1)
            fig.update_xaxes(visible=False, row=1, col=2)
            fig.update_yaxes(visible=False, row=1, col=2)
    fig.update_layout(height=470, showlegend=True,
                      legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"),
                      margin=dict(l=60, r=30, t=95, b=70))
    return fig


def forest_frame_table(steps: dict, k: int, class_names: Optional[Sequence] = None) -> pd.DataFrame:
    """Table of the first ``k`` trees and the running forest aggregation."""
    k = int(np.clip(int(k), 0, int(steps["n_trees"])))
    cn = _class_names(class_names)
    rows = []
    if steps["task"] == "Classification":
        for i in range(k):
            row = {
                "Tree": i,
                "Tree probability (predicted class)": float(steps["per_tree_proba"][i, steps["per_tree_pred"][i]]),
                "Tree prediction": cn[steps["per_tree_pred"][i]] if cn else str(steps["per_tree_pred"][i]),
            }
            for c in range(steps["per_tree_proba"].shape[1]):
                name = cn[c] if c < len(cn) else str(c)
                row[f"Mean P({name})"] = float(steps["cumulative_proba"][i, c])
            pred = int(steps["cumulative_pred"][i])
            row["Forest prediction after k"] = cn[pred] if cn else str(pred)
            row["Winning probability"] = float(steps["cumulative_proba"][i, pred])
            rows.append(row)
        return pd.DataFrame(rows)
    for i in range(k):
        rows.append({
            "Tree": i,
            "Tree prediction": float(steps["per_tree_pred"][i]),
            "Running forest average": float(steps["cumulative_mean"][i]),
        })
    return pd.DataFrame(rows)
