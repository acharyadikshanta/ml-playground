"""Model Comparison Studio — train many algorithms on one identical split and compare them."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_recall_curve, precision_score,
    r2_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from models.torch_mlp import TorchMLPClassifier, TorchMLPRegressor
from utils.state_manager import (
    p_multiselect, p_number_input, p_selectbox, p_slider, split_bundle,
)
from utils.studio import _signature, data_signature
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2
from utils import visualization_3d as v3

CLS_MODELS = [
    "Logistic Regression", "K-Nearest Neighbors", "Naive Bayes", "Support Vector Machine",
    "Decision Tree", "Random Forest", "Extra Trees", "XGBoost", "MLP (PyTorch)",
]
REG_MODELS = [
    "Linear Regression", "Ridge Regression", "K-Nearest Neighbors", "Decision Tree",
    "Random Forest", "Extra Trees", "XGBoost", "MLP (PyTorch)",
]
CLS_METRICS = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
               "F1-score": "f1", "ROC-AUC": "roc_auc"}
REG_METRICS = {"R²": "r2", "MAE": "mae", "MSE": "mse", "RMSE": "rmse"}
LOWER_IS_BETTER = {"mae", "mse", "rmse"}
MLP_EPOCHS_DEFAULT = 40


def _slug(name: str) -> str:
    return name.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")


def _make_model(name: str, task: str, *, max_iter: int, k: int, dt_depth, rf_n: int, xgb_n: int,
                mlp_epochs: int, rs: int, n_classes: int):
    if task == "Classification":
        if name == "Logistic Regression":
            return LogisticRegression(max_iter=int(max_iter), random_state=rs)
        if name == "K-Nearest Neighbors":
            return KNeighborsClassifier(n_neighbors=int(k))
        if name == "Naive Bayes":
            return GaussianNB()
        if name == "Support Vector Machine":
            return SVC(probability=True, max_iter=int(max_iter), random_state=rs)
        if name == "Decision Tree":
            return DecisionTreeClassifier(max_depth=dt_depth, random_state=rs)
        if name == "Random Forest":
            return RandomForestClassifier(n_estimators=int(rf_n), max_depth=dt_depth, random_state=rs, n_jobs=1)
        if name == "Extra Trees":
            return ExtraTreesClassifier(n_estimators=int(rf_n), max_depth=dt_depth, random_state=rs, n_jobs=1)
        if name == "XGBoost":
            return XGBClassifier(
                n_estimators=int(xgb_n), max_depth=4, learning_rate=0.1, random_state=rs,
                objective="binary:logistic" if n_classes == 2 else "multi:softprob",
                eval_metric="logloss" if n_classes == 2 else "mlogloss",
                n_jobs=4, verbosity=0, tree_method="hist",
            )
        if name == "MLP (PyTorch)":
            return TorchMLPClassifier(hidden=(32, 16), activations=("relu", "relu"), dropout=(0.0, 0.0),
                                      lr=0.01, epochs=int(mlp_epochs), batch_size=32, optimizer="Adam",
                                      random_state=rs)
    else:
        if name == "Linear Regression":
            return LinearRegression()
        if name == "Ridge Regression":
            return Ridge(alpha=1.0)
        if name == "K-Nearest Neighbors":
            return KNeighborsRegressor(n_neighbors=int(k))
        if name == "Decision Tree":
            return DecisionTreeRegressor(max_depth=dt_depth, random_state=rs)
        if name == "Random Forest":
            return RandomForestRegressor(n_estimators=int(rf_n), max_depth=dt_depth, random_state=rs, n_jobs=1)
        if name == "Extra Trees":
            return ExtraTreesRegressor(n_estimators=int(rf_n), max_depth=dt_depth, random_state=rs, n_jobs=1)
        if name == "XGBoost":
            return XGBRegressor(n_estimators=int(xgb_n), max_depth=4, learning_rate=0.1, random_state=rs,
                                n_jobs=4, verbosity=0, tree_method="hist")
        if name == "MLP (PyTorch)":
            return TorchMLPRegressor(hidden=(32, 16), activations=("relu", "tanh"), dropout=(0.0, 0.0),
                                     lr=0.01, epochs=int(mlp_epochs), batch_size=32, optimizer="Adam",
                                     random_state=rs)
    raise ValueError(f"Unknown model {name}")


def _complexity(pipe: Pipeline, n_train: int, n_features: int) -> str:
    est = pipe.steps[-1][1]
    if hasattr(est, "parameters") and hasattr(est, "hidden_"):
        n_params = int(sum(p.numel() for p in est.parameters()))
        return f"{n_params:,} trainable parameters · {len(est.hidden)} hidden layers"
    if hasattr(est, "support_vectors_"):
        return f"{len(est.support_vectors_)} support vectors of {n_train} rows"
    if hasattr(est, "estimators_"):
        trees = list(est.estimators_)
        depths = [t.get_depth() for t in trees]
        leaves = [t.get_n_leaves() for t in trees]
        return f"{len(trees)} trees · avg depth {np.mean(depths):.1f} · avg {np.mean(leaves):.0f} leaves"
    if hasattr(est, "tree_"):
        return f"1 tree · depth {est.get_depth()} · {est.get_n_leaves()} leaves"
    if hasattr(est, "coef_"):
        coef = np.asarray(est.coef_)
        extra = f" · intercept {float(np.ravel(est.intercept_)[0]):+.3f}" if hasattr(est, "intercept_") else ""
        return f"{coef.size} coefficients{extra}"
    if hasattr(est, "theta_"):
        return f"Gaussian: {est.theta_.shape[0]} classes × {est.theta_.shape[1]} features"
    if hasattr(est, "feature_importances_"):
        return f"{len(est.feature_importances_)} feature importances"
    if hasattr(est, "kneighbors"):
        return f"lazy learner · stores all {n_train} training rows"
    return type(est).__name__


def _fit_predict_proba(pipe: Pipeline, X: np.ndarray):
    try:
        return np.asarray(pipe.predict_proba(X), dtype=float)
    except Exception:
        return None


def _train_all(split: dict, selected: list[str], task: str, *, scaling: str, max_iter: int, k: int,
               dt_depth, rf_n: int, xgb_n: int, mlp_epochs: int, rs: int) -> dict:
    X_train, X_test = split["X_train"], split["X_test"]
    y_train, y_test = split["y_train"], split["y_test"]
    class_names = list(split["bundle"].get("classes") or [])
    n_classes = len(class_names) if task == "Classification" else 0
    if task == "Classification":
        y_train = np.asarray(y_train).astype(int); y_test = np.asarray(y_test).astype(int)
    else:
        y_train = np.asarray(y_train, dtype=float).ravel(); y_test = np.asarray(y_test, dtype=float).ravel()
    scaler = None if scaling == "none" else (StandardScaler() if scaling == "standard" else MinMaxScaler())

    models, errors = {}, {}
    for name in selected:
        try:
            est = _make_model(name, task, max_iter=max_iter, k=k, dt_depth=dt_depth, rf_n=rf_n, xgb_n=xgb_n,
                              mlp_epochs=mlp_epochs, rs=rs, n_classes=n_classes)
            pipe = Pipeline([("scaler", scaler), ("model", est)]) if scaler is not None else Pipeline([("model", est)])
            t0 = time.perf_counter(); pipe.fit(X_train, y_train); fit_time = time.perf_counter() - t0
            t0 = time.perf_counter(); y_pred = np.asarray(pipe.predict(X_test)); pred_time = time.perf_counter() - t0
            entry = {"pipeline": pipe, "y_pred": y_pred.ravel(), "fit_time": fit_time, "pred_time": pred_time,
                     "complexity": _complexity(pipe, len(X_train), X_train.shape[1]), "metrics": {}, "proba": None}
            if task == "Classification":
                y_pred_i = y_pred.astype(int).ravel()
                avg = "binary" if n_classes == 2 else "weighted"
                proba = _fit_predict_proba(pipe, X_test)
                m = {
                    "accuracy": float(accuracy_score(y_test, y_pred_i)),
                    "precision": float(precision_score(y_test, y_pred_i, average=avg, zero_division=0)),
                    "recall": float(recall_score(y_test, y_pred_i, average=avg, zero_division=0)),
                    "f1": float(f1_score(y_test, y_pred_i, average=avg, zero_division=0)),
                    "roc_auc": np.nan,
                }
                if proba is not None:
                    try:
                        if n_classes == 2:
                            m["roc_auc"] = float(roc_auc_score(y_test, proba[:, 1]))
                        else:
                            m["roc_auc"] = float(roc_auc_score(y_test, proba, multi_class="ovr", average="weighted"))
                    except Exception:
                        m["roc_auc"] = np.nan
                entry.update({"y_pred": y_pred_i, "proba": proba, "metrics": m})
            else:
                y_pred_f = y_pred.astype(float).ravel()
                mse = float(mean_squared_error(y_test, y_pred_f))
                entry.update({"y_pred": y_pred_f, "metrics": {
                    "mae": float(mean_absolute_error(y_test, y_pred_f)), "mse": mse, "rmse": float(np.sqrt(mse)),
                    "r2": float(r2_score(y_test, y_pred_f)),
                }})
            models[name] = entry
        except Exception as exc:  # keep the other models going
            errors[name] = f"{type(exc).__name__}: {exc}"
    return {"models": models, "errors": errors, "task": task, "data_sig": data_signature(split),
            "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
            "feature_names": list(split["feature_names"]), "class_names": class_names,
            "n_classes": n_classes, "scaling": scaling, "selected": list(selected)}


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def _leaderboard_tab(res: dict, metric_label: str) -> None:
    task = res["task"]
    metric_map = CLS_METRICS if task == "Classification" else REG_METRICS
    models = res["models"]
    rows = []
    for name, e in models.items():
        r = {"Model": name}
        for label, mk in metric_map.items():
            r[label] = e["metrics"].get(mk, np.nan)
        r["Fit time (s)"] = e["fit_time"]
        r["Predict time (ms)"] = e["pred_time"] * 1000
        r["Complexity"] = e["complexity"]
        rows.append(r)
    df = pd.DataFrame(rows)
    show_dataframe(df.round(4))

    mk = metric_map[metric_label]
    lower = mk in LOWER_IS_BETTER
    ordered = sorted(models.items(), key=lambda kv: kv[1]["metrics"].get(mk, np.nan), reverse=not lower)
    names = [n for n, _ in ordered]
    vals = [e["metrics"].get(mk, np.nan) for _, e in ordered]
    best_name, best_e = ordered[0]
    best_val = best_e["metrics"].get(mk, np.nan)
    metric_row([
        ("Models compared", f"{len(models)}"),
        ("Training rows", f"{len(res['y_train']):,}"),
        ("Test rows", f"{len(res['y_test']):,}"),
        (f"Best {metric_label}", f"{best_name}"),
        (f"Best {metric_label} value", f"{best_val:.4f}" if np.isfinite(best_val) else "—"),
    ])
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color=[v2.PALETTE[1] if i == 0 else v2.PALETTE[0] for i in range(len(names))],
        text=[f"{v:.4f}" if np.isfinite(v) else "n/a" for v in vals], textposition="outside",
    ))
    fig.update_layout(title=f"{metric_label} by model ({'lower' if lower else 'higher'} is better; green = best)",
                      xaxis_title=metric_label, yaxis_title="", height=max(340, 46 * len(names) + 130),
                      margin=dict(l=160, r=60, t=70, b=50))
    render_chart(fig, key="comp_metric_bar")

    # winners per metric
    win_rows = []
    for label, mkey in metric_map.items():
        lower_m = mkey in LOWER_IS_BETTER
        valid = [(n, e["metrics"].get(mkey, np.nan)) for n, e in models.items() if np.isfinite(e["metrics"].get(mkey, np.nan))]
        if valid:
            w = sorted(valid, key=lambda kv: kv[1], reverse=not lower_m)[0]
            win_rows.append({"Metric": label, "Best model": w[0], "Value": w[1], "Direction": "lower is better" if lower_m else "higher is better"})
    if win_rows:
        show_dataframe(pd.DataFrame(win_rows).round(4))

    c1, c2 = st.columns(2)
    with c1:
        fig_t = go.Figure(go.Bar(x=[e["fit_time"] for e in models.values()], y=list(models.keys()), orientation="h",
                                 marker_color=v2.PALETTE[2], text=[f"{e['fit_time']:.3f}s" for e in models.values()],
                                 textposition="outside"))
        fig_t.update_layout(title="Training time (fit on the training split only)", xaxis_title="Seconds", height=380,
                            margin=dict(l=160, r=70, t=60, b=45))
        render_chart(fig_t, key="comp_fit_time")
    with c2:
        fig_p = go.Figure(go.Bar(x=[e["pred_time"] * 1000 for e in models.values()], y=list(models.keys()), orientation="h",
                                 marker_color=v2.PALETTE[3], text=[f"{e['pred_time']*1000:.1f} ms" for e in models.values()],
                                 textposition="outside"))
        fig_p.update_layout(title=f"Prediction time on {len(res['y_test'])} test rows", xaxis_title="Milliseconds",
                            height=380, margin=dict(l=160, r=70, t=60, b=45))
        render_chart(fig_p, key="comp_pred_time")
    st.caption("Fair-comparison protocol: every model is a scikit-learn `Pipeline` (optional scaler → estimator) fitted "
               "on the **same raw training rows** and scored on the **same test rows**. The scaler is fitted inside the "
               "pipeline on the training split only, so no information leaks from the test set. Shared hyperparameters "
               "keep the comparison about the algorithms; each model's own page lets you tune it freely.")


def _reg_slice_2d(pipe: Pipeline, res: dict, ix: int, iy: int, name: str) -> go.Figure:
    X_tr, X_te, fn = res["X_train"], res["X_test"], res["feature_names"]
    X_all = np.vstack([X_tr, X_te])
    ref = np.median(X_all, axis=0)
    xx, yy, grid, _ = v2.build_slice_grid_2d(X_all, ix, iy, 60, ref)
    Z = np.asarray(pipe.predict(grid), dtype=float).reshape(xx.shape)
    fig = go.Figure()
    fig.add_trace(go.Contour(x=xx[0], y=yy[:, 0], z=Z, colorscale="Viridis", opacity=0.72, showscale=True,
                             colorbar=dict(title="Predicted target"),
                             contours=dict(coloring="heatmap", showlabels=False)))
    fig.add_trace(go.Scatter(x=X_te[:, ix], y=X_te[:, iy], mode="markers", name="Test rows",
                             marker=dict(size=7, color=res["y_test"], colorscale="Turbo", showscale=False,
                                         line=dict(width=1, color="white")),
                             hovertemplate="Actual target: %{marker.color:.3f}<extra></extra>"))
    fig.update_layout(title=f"{name} — prediction slice '{fn[ix]}' vs '{fn[iy]}'", height=420,
                      margin=dict(l=70, r=30, t=70, b=55))
    fig.update_xaxes(title_text=fn[ix]); fig.update_yaxes(title_text=fn[iy])
    return fig


def _regions_2d_tab(res: dict, ix: int, iy: int) -> None:
    X_tr, X_te, fn = res["X_train"], res["X_test"], res["feature_names"]
    if X_tr.shape[1] < 2:
        st.info("Decision-region slices need at least two features.")
        return
    ref = np.median(np.vstack([X_tr, X_te]), axis=0)
    st.caption(f"Slices vary **{fn[ix]}** (x) and **{fn[iy]}** (y) across the data range while every other feature is "
               f"held at its training median. Each panel is the actual prediction of that full-feature model.")
    cols = st.columns(2)
    for i, (name, e) in enumerate(res["models"].items()):
        with cols[i % 2]:
            pipe = e["pipeline"]
            if res["task"] == "Classification":
                fig = v2.decision_slice_2d(pipe.predict, X_tr, res["y_train"], X_te, res["y_test"], ix, iy, fn,
                                           res["class_names"], mode="regions", n_grid=36, ref_values=ref,
                                           point_size=4.5, title=f"{name} — decision regions", height=420)
            else:
                fig = _reg_slice_2d(pipe, res, ix, iy, name)
            render_chart(fig, key=f"comp_regions2d_{_slug(name)}")
        if i % 2 == 1 and i + 1 < len(res["models"]):
            st.markdown("---")


def _views_3d_tab(res: dict, ix: int, iy: int, iz: int) -> None:
    X_tr, X_te, fn = res["X_train"], res["X_test"], res["feature_names"]
    if X_tr.shape[1] < 2:
        st.info("3D views need at least two features.")
        return
    ref = np.median(np.vstack([X_tr, X_te]), axis=0)
    if res["task"] == "Classification":
        st.caption(f"Each panel shows 3D data over **{fn[ix]}, {fn[iy]}, {fn[iz]}** with prediction planes at the median "
                   "of all other features — rotate, zoom and pan. Coloured planes are real model predictions.")
        cols = st.columns(2)
        for i, (name, e) in enumerate(res["models"].items()):
            with cols[i % 2]:
                fig = v3.prediction_regions_3d(e["pipeline"].predict, X_tr, res["y_train"], X_te, res["y_test"], fn,
                                               (ix, iy, iz), res["class_names"], mode="regions", n_grid=14,
                                               ref_values=ref, point_size=3.5, height=520,
                                               title=f"{name} — 3D decision planes")
                render_chart(fig, key=f"comp_regions3d_{_slug(name)}")
    else:
        st.caption(f"Each panel shows the model's **prediction surface** over **{fn[ix]}** and **{fn[iy]}** with the "
                   "remaining features (including the Z feature) held at their medians, plus the test observations and "
                   "their residual stems. Colours on the points are actual target values.")
        cols = st.columns(2)
        for i, (name, e) in enumerate(res["models"].items()):
            with cols[i % 2]:
                y_pred_te = np.asarray(e["pipeline"].predict(X_te), dtype=float).ravel()
                fig = v3.regression_surface_3d(e["pipeline"].predict, X_te, res["y_test"], fn, dims=(ix, iy),
                                               y_pred=y_pred_te, n_grid=22, ref_values=ref, show_errors=False,
                                               height=520, title=f"{name} — prediction surface")
                render_chart(fig, key=f"comp_surface3d_{_slug(name)}")


def _confusion_tab(res: dict) -> None:
    labels = [str(c) for c in res["class_names"]]
    cols = st.columns(2)
    st.caption("Rows = actual class, columns = predicted class. Cells show counts and the row-normalised percentage "
               "(recall per true class).")
    for i, (name, e) in enumerate(res["models"].items()):
        cm = confusion_matrix(res["y_test"], e["y_pred"], labels=list(range(len(labels))))
        row_sums = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100
        text = [[f"{cm[r, c]}" + (f"<br>{pct[r, c]:.0f}%" if row_sums[r, 0] else "") for c in range(cm.shape[1])]
                for r in range(cm.shape[0])]
        with cols[i % 2]:
            fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale="Blues", text=text, texttemplate="%{text}",
                                       hovertemplate="Actual %{y} → predicted %{x}: %{z}<extra></extra>",
                                       colorbar=dict(title="Count")))
            fig.update_layout(title=f"{name} — accuracy {e['metrics']['accuracy']:.3f}", height=360,
                              xaxis_title="Predicted label", yaxis_title="Actual label",
                              margin=dict(l=70, r=20, t=60, b=50))
            render_chart(fig, key=f"comp_cm_{_slug(name)}")


def _roc_tab(res: dict) -> None:
    y_test = res["y_test"]; n_classes = res["n_classes"]
    fig_roc, fig_pr = go.Figure(), go.Figure()
    any_curve = False
    for i, (name, e) in enumerate(res["models"].items()):
        proba = e.get("proba")
        if proba is None:
            continue
        col = v2.PALETTE[i % len(v2.PALETTE)]
        if n_classes == 2:
            score = proba[:, 1]
            fpr, tpr, _ = roc_curve(y_test, score)
            auc_v = roc_auc_score(y_test, score)
            prec, rec, _ = precision_recall_curve(y_test, score)
            ap = average_precision_score(y_test, score)
            mode = f"AUC={auc_v:.3f}"
        else:
            # one-vs-rest micro-average across all classes
            y_bin = np.eye(n_classes)[y_test].ravel()
            score = proba.ravel()
            fpr, tpr, _ = roc_curve(y_bin, score)
            auc_v = roc_auc_score(y_bin, score)
            prec, rec, _ = precision_recall_curve(y_bin, score)
            ap = average_precision_score(y_bin, score)
            mode = f"micro AUC={auc_v:.3f}"
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} ({mode})",
                                     line=dict(color=col, width=2.6)))
        fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"{name} (AP={ap:.3f})",
                                    line=dict(color=col, width=2.6)))
        any_curve = True
    if not any_curve:
        st.info("None of the selected models expose class probabilities, so ROC/PR curves are unavailable.")
        return
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (AUC=0.5)",
                                 line=dict(color="#94a3b8", dash="dash", width=1.5)))
    fig_roc.update_layout(title="ROC curves — true positive rate vs false positive rate at every threshold",
                          xaxis_title="False positive rate", yaxis_title="True positive rate", height=460,
                          legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
    fig_pr.update_layout(title="Precision–Recall curves", xaxis_title="Recall", yaxis_title="Precision", height=460,
                         legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
    render_chart(fig_roc, key="comp_roc")
    render_chart(fig_pr, key="comp_pr")
    st.caption("Binary datasets use the positive class; multiclass datasets use a micro-average over one-vs-rest "
               "binary problems (each class vs the rest). Curves that hug the top-left corner (ROC) and top-right "
               "corner (PR) indicate a model that separates the classes well at every threshold.")


def _reg_diagnostics_tab(res: dict) -> None:
    y_test = res["y_test"]
    lo = float(min(np.min(y_test), *(np.min(e["y_pred"]) for e in res["models"].values())))
    hi = float(max(np.max(y_test), *(np.max(e["y_pred"]) for e in res["models"].values())))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction (y = ŷ)",
                             line=dict(color="#94a3b8", dash="dash", width=1.5)))
    for i, (name, e) in enumerate(res["models"].items()):
        fig.add_trace(go.Scatter(x=y_test, y=e["y_pred"], mode="markers", name=f"{name} (R²={e['metrics']['r2']:.3f})",
                                 marker=dict(size=7, color=v2.PALETTE[i % len(v2.PALETTE)], opacity=0.75,
                                             line=dict(width=0.6, color="white")),
                                 hovertemplate="Actual %{x:.3f}<br>Predicted %{y:.3f}<extra></extra>"))
    fig.update_layout(title="Actual vs predicted on the test split (closer to the diagonal is better)",
                      xaxis_title="Actual target", yaxis_title="Predicted target", height=480,
                      legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
    render_chart(fig, key="comp_actual_pred")

    fig2 = go.Figure()
    for i, (name, e) in enumerate(res["models"].items()):
        fig2.add_trace(go.Box(y=y_test - e["y_pred"], name=name, marker_color=v2.PALETTE[i % len(v2.PALETTE)],
                              boxpoints="outliers", opacity=0.8))
    fig2.add_hline(y=0, line_color="#111827", line_width=1.5)
    fig2.update_layout(title="Residual distribution per model (y − ŷ); centred on zero and narrow is better",
                       yaxis_title="Residual", height=440, showlegend=False)
    fig2.update_xaxes(tickangle=-25)
    render_chart(fig2, key="comp_residuals")
    st.caption("Good regression predictions lie on the diagonal with residuals scattered randomly around zero. "
               "A curve or funnel shape in the residuals signals structure the model has not captured.")


def _importance_tab(res: dict) -> None:
    fn = res["feature_names"]
    rows, skipped = [], []
    for name, e in res["models"].items():
        est = e["pipeline"].steps[-1][1]
        imp = None
        kind = ""
        if hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_, dtype=float).ravel(); kind = "native impurity/gain importance"
        elif hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=float)
            imp = np.abs(coef).mean(axis=0) if coef.ndim == 2 else np.abs(coef).ravel()
            kind = "|coefficient| (linear weights)"
            if name == "Logistic Regression":
                kind = "mean |coefficient| over classes (linear weights)"
        if imp is not None and len(imp) == len(fn):
            rows.append({"Model": name, **{f: float(v) for f, v in zip(fn, imp)}})
            e["_imp"] = imp; e["_imp_kind"] = kind
        else:
            skipped.append(name)
    if not rows:
        st.info("None of the selected models expose native feature importance. " +
                ("For the PyTorch MLP use permutation importance on its own page." if skipped else ""))
        return
    show_dataframe(pd.DataFrame(rows).round(4))
    cols = st.columns(2)
    shown = [n for n in res["models"] if "_imp" in res["models"][n]]
    for i, name in enumerate(shown):
        e = res["models"][name]
        with cols[i % 2]:
            fig = v2.importance_bar(e["_imp"], fn, title=f"{name} — {e['_imp_kind']}", height=340)
            render_chart(fig, key=f"comp_imp_{_slug(name)}")
    st.caption("Importance values are on each model's own scale (tree importances sum to 1; coefficients are in "
               "scaled-feature units), so compare **rankings within a model** and agreement of top features across "
               "models rather than raw magnitudes. "
               + (f"No native importance for: {', '.join(skipped)}." if skipped else ""))


def render() -> None:
    page_header(
        "Model Comparison Studio",
        "Train several algorithms on the exact same dataset, features, target, split and preprocessing pipeline, then "
        "compare metrics, speed, complexity, decision regions, confusion matrices, ROC/PR curves and feature "
        "importance side by side.",
        icon="⚖️",
    )

    bundle = dataset_bar("comp", task=None, caption="All models below use this shared dataset and split.")
    if bundle is None:
        return
    split = split_bundle()
    if split is None:
        return
    df = st.session_state.dataset
    if bundle["task"] == "Classification" and len(bundle["classes"] or []) < 2:
        st.warning("Classification comparison needs a target with at least two classes.")
        return

    # Try to infer task from the current selection when the user switches task inside the page.
    task = bundle["task"]
    st.markdown(f"**Task detected from the active dataset: {task}** · target `{bundle['target']}` · "
                f"{len(bundle['features'])} feature(s) · {bundle['n_rows']:,} rows")
    override = p_selectbox("Treat this dataset as", ["Auto (from dataset selection)", "Classification", "Regression"],
                           key="comp_task_override", default="Auto (from dataset selection)",
                           help="Useful for custom CSVs whose target could be read either way. Auto uses the task "
                                "chosen in the Dataset Explorer / Dataset page.")
    if override != "Auto (from dataset selection)":
        task = override
    if task == "Classification":
        n_classes = int(bundle["n_classes"] or 0)
        if n_classes < 2:
            st.warning("Classification comparison needs a target with at least two classes.")
            return
    else:
        n_classes = 0

    model_options = CLS_MODELS if task == "Classification" else REG_MODELS
    # Sanitise persisted selection so a task switch never leaves invalid options in the multiselect.
    stored = [m for m in (st.session_state.get("p_comp_models") or []) if m in model_options]
    if not stored:
        stored = ["Random Forest", "Logistic Regression", "K-Nearest Neighbors", "Support Vector Machine"] \
            if task == "Classification" else ["Linear Regression", "Random Forest", "K-Nearest Neighbors", "Decision Tree"]
        stored = [m for m in stored if m in model_options]
    st.session_state["p_comp_models"] = stored

    section("Experiment controls", "Same split and preprocessing for every model; shared hyperparameters keep the "
                                    "comparison about the algorithms.")
    c1, c2 = st.columns([2.4, 1.6])
    with c1:
        selected = p_multiselect("Models to compare", model_options, key="comp_models", default=stored)
    with c2:
        scaling = p_selectbox("Preprocessing inside each pipeline", ["standard", "minmax", "none"], key="comp_scaling",
                              default="standard",
                              help="Fitted inside each Pipeline on the training rows only — identical for every model.")
    with st.container(border=True):
        h1, h2, h3, h4, h5, h6, h7 = st.columns(7)
        with h1:
            max_iter = p_slider("max_iter (LR / SVM)", 100, 2000, key="comp_max_iter", default=500, step=50)
        with h2:
            k = p_slider("KNN neighbors (k)", 1, 50, key="comp_knn_k", default=5, step=1)
        with h3:
            dt_depth = p_selectbox("Tree max depth", ["None (unlimited)", "2", "3", "5", "10", "20"], key="comp_dt_depth",
                                   default="None (unlimited)")
        with h4:
            rf_n = p_slider("Trees (RF / ET)", 10, 300, key="comp_rf_n_est", default=100, step=10)
        with h5:
            xgb_n = p_slider("XGBoost rounds", 10, 300, key="comp_xgb_n_est", default=100, step=10)
        with h6:
            mlp_epochs = p_slider("MLP epochs", 10, 150, key="comp_mlp_epochs", default=MLP_EPOCHS_DEFAULT, step=5)
        with h7:
            rs = int(p_number_input("Random state", key="comp_rs", default=42, step=1))
    dt_depth_v = None if str(dt_depth).startswith("None") else int(dt_depth)

    if not selected:
        st.warning("Select at least one model to compare.")
        return
    st.caption("Every selected model receives the identical pipeline (optional scaler → estimator); Naive Bayes also "
               "gets it, so preprocessing is exactly the same for all models.")

    hyper_sig = _signature(task, tuple(selected), scaling, int(max_iter), int(k), dt_depth_v, int(rf_n), int(xgb_n),
                           int(mlp_epochs), rs)
    ds_sig = data_signature(split)
    full_sig = _signature(ds_sig, hyper_sig)
    res = st.session_state.get("comparison_results")

    clicked = st.button("🚀  Train & compare all selected models", key="comp_train", type="primary", width="stretch")
    need = clicked or res is None or res.get("data_sig") != ds_sig or res.get("task") != task
    if need:
        with st.spinner(f"Training {len(selected)} models on {len(split['X_train']):,} training rows …"):
            res = _train_all(split, selected, task, scaling=scaling, max_iter=int(max_iter), k=int(k),
                             dt_depth=dt_depth_v, rf_n=int(rf_n), xgb_n=int(xgb_n), mlp_epochs=int(mlp_epochs), rs=rs)
            res["sig"] = full_sig
            st.session_state["comparison_results"] = res
    res = st.session_state.get("comparison_results")
    if res is None or not res.get("models"):
        errs = (res or {}).get("errors", {})
        st.error("No model could be trained. " + "; ".join(f"{k_}: {v}" for k_, v in errs.items()))
        return
    if res.get("errors"):
        for nm, msg in res["errors"].items():
            st.warning(f"{nm} failed to train and is excluded: {msg}")
    if res["sig"] != full_sig:
        st.info("The settings above differ from those used for the results shown. Click **Train & compare** to refresh "
                "the comparison; until then the table and charts describe the previous run.")

    task = res["task"]
    section("Results", "Leaderboard, side-by-side 2D/3D views and diagnostics computed on the identical test split.")
    fn = res["feature_names"]
    metric_map = CLS_METRICS if task == "Classification" else REG_METRICS
    c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.1, 1.25])
    with c1:
        fx = p_selectbox("2D/3D feature X", fn, key="comp_fx", default=fn[0])
    with c2:
        fy = p_selectbox("2D/3D feature Y", fn, key="comp_fy", default=fn[min(1, len(fn) - 1)])
    with c3:
        fz = p_selectbox("3D feature Z", fn, key="comp_fz", default=fn[min(2, len(fn) - 1)])
    with c4:
        metric_label = p_selectbox("Leaderboard metric to chart", list(metric_map.keys()), key="comp_metric",
                                   default=list(metric_map.keys())[0])
    ix, iy, iz = fn.index(fx), fn.index(fy), fn.index(fz)

    tab_specs = [("🏆 Leaderboard & timings", lambda: _leaderboard_tab(res, metric_label)),
                 ("🗺️ 2D decision slices", lambda: _regions_2d_tab(res, ix, iy)),
                 ("🧊 3D prediction views", lambda: _views_3d_tab(res, ix, iy, iz))]
    if task == "Classification":
        tab_specs += [("🔢 Confusion matrices", lambda: _confusion_tab(res)),
                      ("📈 ROC & PR curves", lambda: _roc_tab(res))]
    else:
        tab_specs += [("🎯 Actual vs predicted & residuals", lambda: _reg_diagnostics_tab(res))]
    tab_specs += [("⭐ Feature importance", lambda: _importance_tab(res))]
    tabs = st.tabs([label for label, _ in tab_specs])
    for tab, (_, fn_tab) in zip(tabs, tab_specs):
        with tab:
            fn_tab()

    explanation(r"""
### How the comparison is kept fair

**One split for everyone.** Every model is fitted on the same training rows and evaluated on the same test rows
(the split shown above / in the dataset bar). Differences in the table therefore come from the algorithms, not
from lucky splits.

**Pipelines prevent leakage.** Each model is wrapped as
$$\text{Pipeline}\big(\text{Scaler} \rightarrow \text{Estimator}\big)$$
and the scaler's mean and standard deviation are estimated **only on the training rows** when `pipeline.fit(X_train)`
runs; the same transformation is then applied to the test rows. Computing the scaler on all data first would leak
test information into training and inflate scores.

**Metric definitions.**
- **Accuracy** $= \frac{1}{n}\sum_i \mathbb{1}[\hat y_i = y_i]$ — fraction correct; can mislead when classes are imbalanced.
- **Precision** $= \frac{TP}{TP+FP}$ — of the rows predicted positive, how many are positive. Weighted by class support for multiclass.
- **Recall** $= \frac{TP}{TP+FN}$ — of the truly positive rows, how many were found.
- **F1** $= 2\,\frac{\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}$ — harmonic mean; rewards balance.
- **ROC-AUC** — probability that a randomly chosen positive is ranked above a randomly chosen negative by the model's
  score; 0.5 is random, 1.0 perfect. Multiclass: one-vs-rest, support-weighted average.
- **MAE** $= \frac1n\sum |y_i-\hat y_i|$ · **MSE** $= \frac1n\sum (y_i-\hat y_i)^2$ · **RMSE** $= \sqrt{\text{MSE}}$ ·
  **R²** $= 1 - \frac{\sum (y_i-\hat y_i)^2}{\sum (y_i-\bar y)^2}$.

**Complexity and speed.** Fit time measures `pipeline.fit` on the training split; predict time measures a single
`predict` call on the test split. The complexity column summarises model size: number of trees and their depth for
ensembles, support vectors for the SVM, coefficients for linear models and trainable parameters for the MLP. Tree
ensembles are parallel-friendly at prediction time but cost memory proportional to the number of trees; KNN and
Gaussian NB have near-zero training cost because they are lazy / closed-form.

**Reading the side-by-side plots.** The 2D slices and 3D planes are produced by each **full-feature** model while the
non-plotted features are held at their training median — they are slices of the model's real predictions, not
retrained models on two features. Linear models give straight boundaries, KNN and RBF-SVM give curved local
boundaries, single trees produce axis-aligned rectangles, forests smooth those rectangles, boosting adds them
sequentially, and the MLP learns smooth non-linear regions.

**No free lunch.** A model that wins on accuracy may be slower, less calibrated or harder to explain. Use the
leaderboard together with timings, ROC/PR, confusion matrices, residuals and importance before choosing a model.
""")

    callout("Tip: each algorithm page exposes far more controls (kernels, tree depth experiments, boosting losses, "
            "MLP architecture). Tune models there, then return here to compare your favourites on equal footing.", "info")


if __name__ == "__main__":
    render()
