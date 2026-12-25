"""Model Evaluation — read real classification and regression diagnostics like a analyst."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from utils.state_manager import p_number_input, p_selectbox, p_slider, p_state, split_bundle
from utils.studio import (
    apply_live_threshold, data_signature, fit_model, stale_notice, training_panel, _signature,
)
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2
from utils import visualization_3d as v3

CLS_ALGOS = ["Logistic Regression", "K-Nearest Neighbors", "Naive Bayes", "Support Vector Machine",
             "Decision Tree", "Random Forest", "Extra Trees", "XGBoost"]
REG_ALGOS = ["Linear Regression", "Ridge Regression", "K-Nearest Neighbors", "Decision Tree",
             "Random Forest", "Extra Trees", "XGBoost", "Support Vector Regression"]
DEPTH_OPTIONS = ["None (unlimited)", "2", "3", "5", "10", "20"]

CLS_EXPLAIN = [
    ("Accuracy", "accuracy", "Of all test predictions, the share that were correct. Simple, but misleading when one class "
                             "dominates — a model that always predicts the majority class can score high accuracy."),
    ("Precision", "precision", "When the model predicts a class, how often it is right. High precision = few false alarms. "
                                "For multiclass targets this is the support-weighted average over classes."),
    ("Recall", "recall", "Of the rows that truly belong to a class, how many the model found. High recall = few missed "
                          "cases. Weighted average over classes for multiclass targets."),
    ("F1-score", "f1", "Harmonic mean of precision and recall: 2·P·R/(P+R). High only when both precision and recall are "
                       "high; the go-to single number for imbalanced classes."),
    ("ROC-AUC", "roc_auc", "Probability that a random positive row gets a higher score than a random negative row. "
                           "0.5 = random ranking, 1.0 = perfect separation; threshold-independent."),
    ("Average precision", "average_precision", "Area under the precision–recall curve (binary). Unlike ROC-AUC it focuses "
                                                "on the positive class, so it reacts strongly to class imbalance."),
]
REG_EXPLAIN = [
    ("MAE", "mae", "Mean absolute error: the average size of the mistakes in the target's own units. Easy to interpret "
                   "and not dominated by a few large errors."),
    ("MSE", "mse", "Mean squared error: average of (y − ŷ)². Large errors count disproportionately more; the unit is the "
                   "target squared."),
    ("RMSE", "rmse", "Square root of MSE, back in the target's units. Roughly the 'typical' error size when residuals are "
                     "approximately symmetric."),
    ("R²", "r2", "Share of the target's variance explained by the model: 1 = perfect, 0 = no better than always predicting "
                 "the mean, negative = worse than the mean."),
]


def _build_regressor(algo: str, max_iter: int, k: int, depth, rf_n: int, rs: int):
    if algo == "Linear Regression":
        return LinearRegression()
    if algo == "Ridge Regression":
        return Ridge(alpha=1.0)
    if algo == "K-Nearest Neighbors":
        return KNeighborsRegressor(n_neighbors=int(k))
    if algo == "Decision Tree":
        return DecisionTreeRegressor(max_depth=depth, random_state=rs)
    if algo == "Random Forest":
        return RandomForestRegressor(n_estimators=int(rf_n), max_depth=depth, random_state=rs, n_jobs=1)
    if algo == "Extra Trees":
        return ExtraTreesRegressor(n_estimators=int(rf_n), max_depth=depth, random_state=rs, n_jobs=1)
    if algo == "XGBoost":
        return XGBRegressor(n_estimators=int(rf_n), learning_rate=0.1, random_state=rs, n_jobs=4, verbosity=0,
                            tree_method="hist")
    if algo == "Support Vector Regression":
        return SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")
    raise ValueError(algo)


def _build_classifier(algo: str, max_iter: int, k: int, depth, rf_n: int, rs: int, n_classes: int):
    if algo == "Logistic Regression":
        return LogisticRegression(max_iter=int(max_iter), random_state=rs)
    if algo == "K-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=int(k))
    if algo == "Naive Bayes":
        return GaussianNB()
    if algo == "Support Vector Machine":
        return SVC(probability=True, max_iter=int(max_iter), random_state=rs)
    if algo == "Decision Tree":
        return DecisionTreeClassifier(max_depth=depth, random_state=rs)
    if algo == "Random Forest":
        return RandomForestClassifier(n_estimators=int(rf_n), max_depth=depth, random_state=rs, n_jobs=1)
    if algo == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=int(rf_n), max_depth=depth, random_state=rs, n_jobs=1)
    if algo == "XGBoost":
        return XGBClassifier(
            n_estimators=int(rf_n), learning_rate=0.1, max_depth=4, random_state=rs, n_jobs=4, verbosity=0,
            tree_method="hist", objective="binary:logistic" if n_classes == 2 else "multi:softprob",
            eval_metric="logloss" if n_classes == 2 else "mlogloss",
        )
    raise ValueError(algo)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def _metric_guide_cls(bundle) -> None:
    m = bundle.metrics
    y_test, y_pred = bundle.y_test, bundle.y_pred_test
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(bundle.class_names))))
    rows = []
    for label, key, meaning in CLS_EXPLAIN:
        val = m.get(key)
        rows.append({"Metric": label, "Value": (float(val) if val is not None and np.isfinite(val) else np.nan),
                     "What it tells you": meaning})
    show_dataframe(pd.DataFrame(rows).round(4))

    st.markdown("**Per-class classification report** (precision / recall / F1 for each class, support = true rows):")
    rep = classification_report(y_test, y_pred, labels=list(range(len(bundle.class_names))),
                                target_names=[str(c) for c in bundle.class_names], output_dict=True, zero_division=0)
    rep_df = pd.DataFrame(rep).T
    rep_df.index = [str(i) for i in rep_df.index]
    show_dataframe(rep_df.round(3))

    n = len(bundle.class_names)
    if n == 2:
        tn, fp, fn, tp = cm.ravel()
        q = pd.DataFrame({
            "": ["Predicted 0", "Predicted 1"],
            f"Actual {bundle.class_names[0]} (0)": [f"TN = {tn}", f"FN = {fn}"],
            f"Actual {bundle.class_names[1]} (1)": [f"FP = {fp}", f"TP = {tp}"],
        }).set_index("")
    else:
        q = pd.DataFrame(cm, index=[f"Actual {c}" for c in bundle.class_names],
                         columns=[f"Predicted {c}" for c in bundle.class_names])
    st.markdown("**Confusion matrix (counts):**")
    show_dataframe(q)

    # Plain-language reading aids computed from the real numbers.
    acc = float(m.get("accuracy", 0.0)); prec = float(m.get("precision", 0.0))
    rec = float(m.get("recall", 0.0)); f1 = float(m.get("f1", 0.0))
    majority = float(np.bincount(y_test).max() / max(len(y_test), 1))
    notes = []
    if acc <= majority + 0.02:
        notes.append(f"Accuracy ({acc:.3f}) is barely above the majority-class baseline ({majority:.3f}) — the model is "
                     "hardly beating 'always predict the most common class'.")
    if prec - rec > 0.12:
        notes.append("Precision is clearly higher than recall: the model is conservative — when it predicts a class it is "
                     "usually right, but it misses many true cases. Lower the decision threshold to trade precision for recall.")
    elif rec - prec > 0.12:
        notes.append("Recall is clearly higher than precision: the model flags many cases but also raises many false alarms. "
                     "Raise the threshold to be stricter.")
    auc_v = m.get("roc_auc")
    if auc_v is not None and np.isfinite(auc_v):
        if auc_v >= 0.95:
            notes.append(f"ROC-AUC = {auc_v:.3f}: excellent class separation across all thresholds.")
        elif auc_v >= 0.8:
            notes.append(f"ROC-AUC = {auc_v:.3f}: good separation; there is some overlap between the classes' scores.")
        elif auc_v >= 0.65:
            notes.append(f"ROC-AUC = {auc_v:.3f}: modest separation — the scores of the classes overlap substantially.")
        else:
            notes.append(f"ROC-AUC = {auc_v:.3f}: weak separation — close to random ranking (0.5).")
    if abs(prec - rec) <= 0.12 and f1 >= 0.8:
        notes.append(f"F1 = {f1:.3f}: precision and recall are balanced and both high.")
    for note in notes:
        st.markdown(f"- {note}")


def _metric_guide_reg(bundle) -> None:
    m = bundle.metrics
    y_test, y_pred = bundle.y_test, bundle.y_pred_test
    rows = [{"Metric": label, "Value": float(m.get(key, np.nan)), "What it tells you": meaning}
            for label, key, meaning in REG_EXPLAIN]
    show_dataframe(pd.DataFrame(rows).round(4))
    resid = y_test - y_pred
    target_std = float(np.std(y_test)) or 1.0
    metric_row([
        ("Mean residual (bias)", f"{resid.mean():+.4f}"),
        ("Residual std", f"{resid.std():.4f}"),
        ("Largest absolute error", f"{np.abs(resid).max():.4f}"),
        ("RMSE / target std", f"{m['rmse'] / target_std:.3f}"),
        ("Test rows", f"{len(y_test):,}"),
    ])
    r2 = float(m["r2"])
    notes = []
    if r2 >= 0.9:
        notes.append(f"R² = {r2:.3f}: the model explains about {r2 * 100:.0f}% of the variance of the target — an excellent fit.")
    elif r2 >= 0.6:
        notes.append(f"R² = {r2:.3f}: the model explains about {r2 * 100:.0f}% of the variance — a useful fit, with room to improve.")
    elif r2 >= 0.0:
        notes.append(f"R² = {r2:.3f}: only a small share ({r2 * 100:.0f}%) of the variance is explained — check the residual "
                     "plots for missed structure.")
    else:
        notes.append(f"R² = {r2:.3f} is negative: on the test split the model is worse than always predicting the mean. "
                     "Consider a different algorithm, feature engineering or more data.")
    notes.append(f"RMSE = {m['rmse']:.4f}: typical prediction error is about {m['rmse']:.4f} target units; MAE = {m['mae']:.4f}.")
    if abs(resid.mean()) < 0.1 * resid.std():
        notes.append("The mean residual is close to zero — no obvious systematic over- or under-prediction.")
    else:
        notes.append(f"The mean residual is {resid.mean():+.4f}, not zero: the model systematically "
                     f"{'under-predicts' if resid.mean() > 0 else 'over-predicts'} on the test split.")
    for note in notes:
        st.markdown(f"- {note}")


def _cm_figure(bundle) -> go.Figure:
    labels = [str(c) for c in bundle.class_names]
    cm = confusion_matrix(bundle.y_test, bundle.y_pred_test, labels=list(range(len(labels))))
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100
    text = [[f"{cm[r, c]}" + (f"<br>{pct[r, c]:.0f}%" if row_sums[r, 0] else "") for c in range(cm.shape[1])]
            for r in range(cm.shape[0])]
    fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale="Blues", text=text, texttemplate="%{text}",
                               colorbar=dict(title="Count"),
                               hovertemplate="Actual %{y} → predicted %{x}<br>%{z} rows<extra></extra>"))
    fig.update_layout(title="Confusion matrix (rows = actual, columns = predicted; % = row share)", height=450,
                      xaxis_title="Predicted label", yaxis_title="Actual label",
                      margin=dict(l=80, r=30, t=70, b=60))
    return fig


def _reg_slice(predictor, split: dict, ix: int, iy: int, title: str) -> go.Figure:
    fn = split["feature_names"]
    X_tr, X_te = split["X_train"], split["X_test"]
    X_all = np.vstack([X_tr, X_te]); ref = np.median(X_all, axis=0)
    xx, yy, grid, _ = v2.build_slice_grid_2d(X_all, ix, iy, 60, ref)
    Z = np.asarray(predictor.predict(grid), dtype=float).reshape(xx.shape)
    fig = go.Figure()
    fig.add_trace(go.Contour(x=xx[0], y=yy[:, 0], z=Z, colorscale="Viridis", opacity=0.75, showscale=True,
                             colorbar=dict(title="Predicted target"), contours=dict(coloring="heatmap", showlabels=False)))
    fig.add_trace(go.Scatter(x=X_te[:, ix], y=X_te[:, iy], mode="markers", name="Test rows (colour = actual)",
                             marker=dict(size=8, color=split["y_test"], colorscale="Turbo", showscale=False,
                                         line=dict(width=1, color="white")),
                             hovertemplate="Actual target: %{marker.color:.3f}<extra></extra>"))
    fig.update_layout(title=title, height=430, xaxis_title=fn[ix], yaxis_title=fn[iy],
                      margin=dict(l=70, r=30, t=70, b=55))
    return fig


def _plots_tab(bundle, split: dict, ix: int, iy: int) -> None:
    fn = split["feature_names"]
    ref = np.median(np.vstack([split["X_train"], split["X_test"]]), axis=0)
    if bundle.task == "Classification":
        c1, c2 = st.columns(2)
        with c1:
            render_chart(_cm_figure(bundle), key="eval_cm")
        with c2:
            fig = v2.decision_slice_2d(bundle.predictor.predict, split["X_train"], bundle.y_train, split["X_test"],
                                       bundle.y_test, ix, iy, fn, [str(c) for c in bundle.class_names],
                                       mode="regions", n_grid=40, ref_values=ref, point_size=5.5, height=450,
                                       title=f"Decision regions on '{fn[ix]}' vs '{fn[iy]}'")
            render_chart(fig, key="eval_boundary")
        st.caption("The region map is the evaluated model's prediction for every point of the grid while all other "
                   "features are held at their training median. Test points are diamonds; misclassified points fall in "
                   "a region of a different colour.")
        n_classes = len(bundle.class_names)
        proba = bundle.proba_test
        if proba is None:
            st.info("This model does not expose probabilities, so ROC / PR curves cannot be drawn.")
            return
        if n_classes == 2:
            y_score = proba[:, 1]
            fpr, tpr, _ = roc_curve(bundle.y_test, y_score)
            auc_v = roc_auc_score(bundle.y_test, y_score)
            prec, rec, _ = precision_recall_curve(bundle.y_test, y_score)
            ap = average_precision_score(bundle.y_test, y_score)
            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {auc_v:.4f})",
                                         line=dict(color=v2.PALETTE[0], width=3)))
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (AUC = 0.5)",
                                         line=dict(color="#94a3b8", dash="dash")))
                fig.update_layout(title="ROC curve — TPR vs FPR at every threshold", xaxis_title="False positive rate",
                                  yaxis_title="True positive rate", height=420,
                                  legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
                render_chart(fig, key="eval_roc")
            with c2:
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"PR (AP = {ap:.4f})", line=dict(color=v2.PALETTE[1], width=3)))
                fig2.add_hline(y=float(np.mean(bundle.y_test)), line_dash="dash", line_color="#94a3b8",
                               annotation_text="positive rate (baseline)")
                fig2.update_layout(title="Precision–Recall curve", xaxis_title="Recall", yaxis_title="Precision",
                                   height=420, legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
                render_chart(fig2, key="eval_pr")
            fig3, best_t = v2.threshold_metrics_plot(bundle.y_test, y_score,
                                                     current_threshold=float(bundle.threshold if bundle.threshold is not None else 0.5))
            fig3.update_layout(height=420, title=f"Precision / recall / F1 vs decision threshold (current = "
                                                 f"{bundle.threshold if bundle.threshold is not None else 0.5:.2f}; "
                                                 f"best F1 at ≈ {best_t:.2f})")
            render_chart(fig3, key="eval_threshold_plot")
            st.caption("The star marks the metrics at the threshold chosen above. Moving the **Classification threshold** "
                       "slider changes the cut-off live (no retraining): lower → higher recall, lower precision; higher → "
                       "fewer false alarms but more missed positives. Use the curve to pick the trade-off your problem needs.")
        else:
            fig = go.Figure()
            for k, cname in enumerate([str(c) for c in bundle.class_names]):
                y_bin = (bundle.y_test == k).astype(int)
                if y_bin.min() == y_bin.max():
                    continue
                fpr, tpr, _ = roc_curve(y_bin, proba[:, k])
                auc_v = roc_auc_score(y_bin, proba[:, k])
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{cname} vs rest (AUC = {auc_v:.3f})",
                                         line=dict(color=v2.PALETTE[k % len(v2.PALETTE)], width=2.6)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#94a3b8", dash="dash")))
            fig.update_layout(title="One-vs-rest ROC curves per class", xaxis_title="False positive rate",
                              yaxis_title="True positive rate", height=440,
                              legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
            render_chart(fig, key="eval_roc_ovr")
            st.caption("With more than two classes the threshold slider does not apply (it only shifts a binary "
                       "positive/negative cut-off); each curve treats one class as positive and the other two as negative.")
    else:
        y_test, y_pred = bundle.y_test, bundle.y_pred_test
        c1, c2 = st.columns(2)
        with c1:
            lo = float(min(y_test.min(), y_pred.min())); hi = float(max(y_test.max(), y_pred.max()))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction (y = ŷ)",
                                     line=dict(color="#94a3b8", dash="dash")))
            fig.add_trace(go.Scatter(x=y_test, y=y_pred, mode="markers", name="Test rows",
                                     marker=dict(size=8, color=v2.PALETTE[0], opacity=0.8, line=dict(width=0.7, color="white")),
                                     hovertemplate="Actual %{x:.3f}<br>Predicted %{y:.3f}<extra></extra>"))
            fig.update_layout(title=f"Actual vs predicted (R² = {bundle.metrics['r2']:.3f})", xaxis_title="Actual target",
                              yaxis_title="Predicted target", height=430, showlegend=False)
            render_chart(fig, key="eval_actual_pred")
        with c2:
            fig2 = go.Figure(go.Scatter(x=y_pred, y=y_test - y_pred, mode="markers", name="Residuals",
                                        marker=dict(size=8, color=v2.PALETTE[3], opacity=0.8, line=dict(width=0.7, color="white")),
                                        hovertemplate="Predicted %{x:.3f}<br>Residual %{y:+.3f}<extra></extra>"))
            fig2.add_hline(y=0, line_color="#111827", line_width=1.5)
            fig2.update_layout(title="Residuals vs fitted values (want random scatter around 0)",
                               xaxis_title="Predicted target", yaxis_title="Residual (y − ŷ)", height=430, showlegend=False)
            render_chart(fig2, key="eval_resid_fitted")
        c3, c4 = st.columns(2)
        with c3:
            resid = y_test - y_pred
            fig3 = go.Figure(go.Histogram(x=resid, nbinsx=22, marker_color=v2.PALETTE[1], opacity=0.8, name="Residuals"))
            fig3.add_vline(x=0, line_color="#111827", line_width=1.5)
            fig3.add_vline(x=float(resid.mean()), line_color="#dc2626", line_dash="dash",
                           annotation_text=f"mean = {resid.mean():+.3f}")
            fig3.update_layout(title="Residual distribution", xaxis_title="Residual (y − ŷ)", yaxis_title="Count",
                               height=400, showlegend=False)
            render_chart(fig3, key="eval_resid_hist")
        with c4:
            fig4 = _reg_slice(bundle.predictor, split, ix, iy, f"Prediction slice on '{fn[ix]}' vs '{fn[iy]}'")
            fig4.update_layout(height=400)
            render_chart(fig4, key="eval_reg_slice")
        st.caption("A good regression model leaves residuals that look like random noise centred on zero with constant "
                   "spread. A curve in residuals vs fitted means the model misses non-linear structure; a funnel shape "
                   "means errors grow with the prediction; a non-zero mean residual signals systematic bias.")


def _view_3d_tab(bundle, split: dict, ix: int, iy: int, iz: int) -> None:
    fn = split["feature_names"]
    X_tr, X_te = split["X_train"], split["X_test"]
    ref = np.median(np.vstack([X_tr, X_te]), axis=0)
    if bundle.task == "Classification":
        fig = v3.prediction_regions_3d(bundle.predictor.predict, X_tr, bundle.y_train, X_te, bundle.y_test, fn,
                                       (ix, iy, iz), [str(c) for c in bundle.class_names], mode="regions", n_grid=16,
                                       ref_values=ref, point_size=4.5, height=600,
                                       title=f"{bundle.name} — 3D decision planes ({fn[ix]}, {fn[iy]}, {fn[iz]})")
        render_chart(fig, key="eval_3d_cls")
        st.caption("Coloured planes show the model's actual predictions across the three chosen features at the median "
                   "of every other feature. The binary threshold is respected. Rotate, zoom and pan; hover for values.")
    else:
        fig = v3.regression_surface_3d(bundle.predictor.predict, X_te, bundle.y_test, fn, dims=(ix, iy),
                                       y_pred=bundle.predictor.predict(X_te), n_grid=26, ref_values=ref,
                                       show_errors=True, max_error_lines=60, height=600,
                                       title=f"{bundle.name} — prediction surface & residual stems ({fn[ix]}, {fn[iy]})")
        render_chart(fig, key="eval_3d_reg")
        st.caption(f"The surface varies `{fn[ix]}` and `{fn[iy]}` while the other features (including `{fn[iz]}`) are held "
                   "at their medians; red stems connect test points to the model's full-feature predictions.")


def render() -> None:
    page_header(
        "Model Evaluation",
        "Evaluate a model the way an analyst does: pick a dataset and algorithm, train it on the shared split, then read "
        "the metrics, confusion matrix, threshold trade-offs, ROC/PR curves and residual diagnostics with plain-language "
        "explanations of what every number means.",
        icon="📏",
    )

    bundle_in = dataset_bar("eval", task=None, caption="Evaluation always uses the active shared dataset, split and scaling.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    task = split["bundle"]["task"]
    class_names = list(split["bundle"].get("classes") or [])
    n_classes = len(class_names) if task == "Classification" else 0
    if task == "Classification" and n_classes < 2:
        st.warning("Classification evaluation needs a target with at least two classes.")
        return
    fn = list(split["feature_names"])

    section("Model & experiment", "Choose the algorithm and its key hyperparameters; the split settings come from the "
                                  "dataset bar above.")
    with st.container(border=True):
        a1, a2, a3, a4 = st.columns([1.3, 1.1, 1.1, 1.1])
        with a1:
            if task == "Classification":
                algo = p_selectbox("Classifier", CLS_ALGOS, key="eval_cls_algo", default="Logistic Regression")
            else:
                algo = p_selectbox("Regressor", REG_ALGOS, key="eval_reg_algo", default="Linear Regression")
        with a2:
            f1_label = p_selectbox("2D slice feature X", fn, key="eval_feat1", default=fn[0])
        with a3:
            f2_default = fn[min(1, len(fn) - 1)]
            f2_label = p_selectbox("2D slice feature Y", fn, key="eval_feat2", default=f2_default)
        with a4:
            f3_default = fn[min(2, len(fn) - 1)]
            f3_label = p_selectbox("3D view feature Z", fn, key="eval_feat3", default=f3_default)
        b1, b2, b3, b4, b5, b6 = st.columns(6)
        with b1:
            max_iter = p_slider("max_iter (LR / SVM)", 100, 2000, key="eval_max_iter", default=500, step=50)
        with b2:
            k = p_slider("KNN neighbors (k)", 1, 50, key="eval_knn_k", default=5, step=1)
        with b3:
            depth_label = p_selectbox("Tree max depth", DEPTH_OPTIONS, key="eval_dt_depth", default="None (unlimited)")
        with b4:
            rf_n = p_slider("Trees / rounds (RF, ET, XGB)", 10, 300, key="eval_rf_n_est", default=100, step=10)
        with b5:
            if task == "Classification":
                threshold = float(p_slider("Classification threshold (prob ≥ t → class 1)", 0.0, 1.0,
                                           key="eval_threshold", default=0.5, step=0.01,
                                           help="Applied live to the positive-class probability — no retraining. Applies "
                                                "to binary targets only."))
            else:
                threshold = float(p_state("eval_threshold", 0.5))
                st.caption("Threshold applies to binary classification only.")
        with b6:
            rs = int(p_number_input("Random state", key="eval_rs", default=42, step=1))
    depth = None if depth_label.startswith("None") else int(depth_label)
    ix, iy, iz = fn.index(f1_label), fn.index(f2_label), fn.index(f3_label)

    hyper = (f"{task}|{algo}|max_iter={int(max_iter)}|k={int(k)}|depth={depth}|rf={int(rf_n)}|rs={rs}")
    full_sig = _signature(data_signature(split), hyper)
    ds_sig = data_signature(split)

    clicked = training_panel("eval_train", "Train & evaluate",
                             note="The model is trained on the scaled training split and scored on the untouched test "
                                  "split using the shared dataset configuration.")
    cur = st.session_state.get("eval_bundle")
    need = (bool(clicked) or cur is None or st.session_state.get("eval_ds_sig") != ds_sig
            or cur.extras.get("algo") != algo or cur.task != task)
    if need:
        try:
            with st.spinner(f"Training {algo} and computing diagnostics …"):
                if task == "Classification":
                    est = _build_classifier(algo, max_iter, k, depth, rf_n, rs, n_classes)
                else:
                    est = _build_regressor(algo, max_iter, k, depth, rf_n, rs)
                fit_model("eval", algo, est, task=task, split=split, hyper=hyper,
                          threshold=threshold if task == "Classification" else None,
                          extras={"target": split["bundle"]["target"], "algo": algo})
            st.session_state["eval_ds_sig"] = ds_sig
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["eval_bundle"]
    stale_notice(bundle, full_sig)
    if bundle.task == "Classification" and bundle.is_binary and bundle.proba_test is not None:
        cur_t = 0.5 if bundle.threshold is None else float(bundle.threshold)
        if abs(cur_t - threshold) > 1e-9:
            bundle = apply_live_threshold(bundle, threshold)
    train_acc = float(np.mean(bundle.y_pred_train == bundle.y_train)) if task == "Classification" else None

    section("Evaluation results", "All numbers are computed on the test split the model has never seen during training.")
    if task == "Classification":
        m = bundle.metrics
        items = [
            ("Accuracy", f"{m['accuracy']:.4f}"),
            ("Precision", f"{m['precision']:.4f}"),
            ("Recall", f"{m['recall']:.4f}"),
            ("F1-score", f"{m['f1']:.4f}"),
            ("ROC-AUC", f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None and np.isfinite(m["roc_auc"]) else "—"),
            ("Threshold", f"{threshold:.2f}" if bundle.is_binary else "n/a (multiclass)"),
        ]
        metric_row(items)
        st.caption(f"Model: **{algo}** · test rows {len(bundle.y_test):,} · train rows {len(bundle.y_train):,} · "
                   f"train accuracy {train_acc:.4f} · fit {bundle.fit_time * 1000:.1f} ms · "
                   f"predict {bundle.predict_time * 1000:.1f} ms. "
                   + ("Binary metrics use the positive class (class 1); threshold applies live."
                      if bundle.is_binary else "Precision/recall/F1 are support-weighted averages over classes."))
        if bundle.is_binary and bundle.proba_test is not None and abs(threshold - 0.5) > 1e-9:
            callout(f"Live threshold = {threshold:.2f}: the cards, confusion matrix, decision regions and 3D planes all "
                    "reflect this cut-off on P(class 1) without retraining the model.", "info")
    else:
        m = bundle.metrics
        metric_row([
            ("MAE", f"{m['mae']:.4f}"),
            ("MSE", f"{m['mse']:.4f}"),
            ("RMSE", f"{m['rmse']:.4f}"),
            ("R²", f"{m['r2']:.4f}"),
            ("Test rows", f"{len(bundle.y_test):,}"),
            ("Fit time", f"{bundle.fit_time * 1000:.1f} ms"),
        ])
        st.caption(f"Model: **{algo}** · target `{bundle.extras.get('target', 'target')}` · train rows "
                   f"{len(bundle.y_train):,} · test rows {len(bundle.y_test):,} · features {len(fn)}.")
    if train_acc is not None and task == "Classification" and train_acc - bundle.metrics["accuracy"] > 0.08:
        callout(f"Training accuracy ({train_acc:.3f}) is much higher than test accuracy "
                f"({bundle.metrics['accuracy']:.3f}): the model is overfitting. Try a simpler model, stronger "
                "regularisation or more data.", "warning")

    tabs = st.tabs(["📋 Metrics & plain-language guide", "🎯 Diagnostic plots", "🧊 3D view"])
    with tabs[0]:
        if task == "Classification":
            _metric_guide_cls(bundle)
        else:
            _metric_guide_reg(bundle)
    with tabs[1]:
        _plots_tab(bundle, split, ix, iy)
    with tabs[2]:
        _view_3d_tab(bundle, split, ix, iy, iz)

    explanation(r"""
### Reading evaluation metrics correctly

**Always evaluate on held-out data.** Every number on this page comes from the test split, which was not used to fit
the model (nor the scaler). A model that only performs well on its training rows has memorised, not learned.

### Classification

**Confusion matrix.** For binary problems with positive class 1:
|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | TN (true negative) | FP (false positive, false alarm) |
| **Actual 1** | FN (false negative, missed case) | TP (true positive) |

$$\text{Accuracy} = \frac{TP+TN}{TP+TN+FP+FN}, \qquad
\text{Precision} = \frac{TP}{TP+FP}, \qquad
\text{Recall (TPR)} = \frac{TP}{TP+FN}$$
$$\text{F1} = 2\cdot\frac{\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}},
\qquad \text{FPR} = \frac{FP}{FP+TN}.$$

- **Accuracy** answers "how often is the prediction right?" — optimistic on imbalanced data.
- **Precision** answers "when the model says positive, how often is it right?" — matters when false alarms are costly.
- **Recall** answers "how many real positives did the model catch?" — matters when misses are costly (disease, fraud).
- **F1** balances the two; it is high only when both are high.
- **ROC curve** plots TPR vs FPR while sweeping the decision threshold; **AUC** is the probability that a random
  positive is scored higher than a random negative. It evaluates *ranking* quality independently of any threshold.
- **Precision–Recall curve** plots precision vs recall; its area (**average precision**) is more informative than
  ROC-AUC when positives are rare.
- **Threshold.** A probabilistic classifier outputs $p = P(y=1\mid x)$ and predicts class 1 when $p \ge t$. Lowering
  $t$ catches more positives (recall ↑) but raises false alarms (precision ↓); raising $t$ does the opposite. The
  threshold changes predictions, **not** ROC-AUC (which integrates over all thresholds).

### Regression

Let $e_i = y_i - \hat y_i$ be the residual for test row $i$:
$$\text{MAE} = \frac1n\sum_i |e_i|, \qquad \text{MSE} = \frac1n\sum_i e_i^2, \qquad \text{RMSE} = \sqrt{\text{MSE}},$$
$$R^2 = 1 - \frac{\sum_i (y_i-\hat y_i)^2}{\sum_i (y_i-\bar y)^2}.$$

- **MAE** and **RMSE** are in the target's units; RMSE punishes large errors more because errors are squared.
- **R²** compares the model's squared error to that of always predicting the mean $\bar y$: 1 is perfect, 0 is no
  better than the mean, negative means worse.
- **Residual plots** reveal what aggregate numbers hide: curvature (missed non-linearity), funnels (changing variance),
  clusters (unmodelled groups), or a shifted centre (systematic bias).

**Overfitting check.** Compare training performance with test performance. A large train–test gap means high variance
(try simpler models, regularisation, pruning, dropout, more data); poor scores on both sides mean high bias
(try richer models or better features).
""")

    callout("Each algorithm page contains its own tuned diagnostics (tree structure, boosting losses, MLP forward pass, "
            "gradient-descent trajectories). Use Model Comparison to rank several models on this same split.", "info")


if __name__ == "__main__":
    render()
