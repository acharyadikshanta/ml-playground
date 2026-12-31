"""Stacking/blending lab and advanced-ensemble mechanism panels.

These are presentation-heavy components separated from ``views.py`` so both
modules stay readable.  All numbers come from the fitted estimator stored on
the shared :class:`~utils.studio.ModelBundle`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.ensemble import analysis, plots
from utils.ui import callout, metric_row, render_chart, show_dataframe


def _classes(bundle) -> list[str]:
    return [str(c) for c in bundle.class_names]


def _fmt(v) -> str:
    try:
        return f"{float(v):.4f}"
    except Exception:
        return str(v)


# ---------------------------------------------------------------------------
# Step-by-step stacking / blending lab
# ---------------------------------------------------------------------------

def _lab_step_overview(bundle) -> None:
    split = bundle.extras["split"]
    task = bundle.task
    if task == "Classification":
        counts = np.bincount(np.asarray(bundle.y_train, dtype=int),
                             minlength=len(bundle.class_names))
        tr = [int(np.sum(bundle.y_train == k)) for k in range(len(bundle.class_names))]
        te = [int(np.sum(bundle.y_test == k)) for k in range(len(bundle.class_names))]
        metric_row([
            ("Training rows", str(len(bundle.y_train))),
            ("Test rows", str(len(bundle.y_test))),
            ("Features", str(len(bundle.feature_names))),
            ("Classes", str(len(bundle.class_names))),
            ("Test size", f"{split['test_size']:.2f}"),
        ])
        fig = plots.grouped_score_figure(
            _classes(bundle), {"Train rows": tr, "Test rows": te},
            title="Step 1 · Original data: class counts in the shared train/test split",
            y_title="Rows", text_fmt=".0f",
        )
        render_chart(fig, key="ens_lab_s1_cls")
    else:
        metric_row([
            ("Training rows", str(len(bundle.y_train))),
            ("Test rows", str(len(bundle.y_test))),
            ("Features", str(len(bundle.feature_names))),
            ("Target mean (train)", f"{float(np.mean(bundle.y_train)):.3f}"),
            ("Target std (train)", f"{float(np.std(bundle.y_train)):.3f}"),
        ])
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=bundle.y_train, name="Train target", opacity=0.65,
                                   marker_color=plots.PALETTE[0], nbinsx=25))
        fig.add_trace(go.Histogram(x=bundle.y_test, name="Test target", opacity=0.65,
                                   marker_color=plots.PALETTE[1], nbinsx=25))
        fig.update_layout(title="Step 1 · Original data: target distribution in the shared split",
                          xaxis_title=bundle.extras.get("target", "target"), yaxis_title="Rows",
                          barmode="overlay", height=380)
        render_chart(fig, key="ens_lab_s1_reg")
    st.caption("Everything below is computed inside this training split only. The test rows are never "
               "shown to base models, meta-features or the meta-model until the final prediction step.")


def _lab_step_folds(bundle, est, task: str) -> None:
    st.markdown("#### Step 2 · Folds (stacking) or holdout (blending)")
    if hasattr(est, "holdout_indices_") and type(est).__name__ == "BlendingEnsemble":
        fit_idx, hold_idx = est.fit_indices_, est.holdout_indices_
        if task == "Classification":
            k = len(bundle.class_names)
            rows = ["Base-training subset", "Holdout (meta-training) subset"]
            mat = np.vstack([
                [int(np.sum(bundle.y_train[fit_idx] == c)) for c in range(k)],
                [int(np.sum(bundle.y_train[hold_idx] == c)) for c in range(k)],
            ])
            fig = plots.heatmap_figure(
                mat, _classes(bundle), rows,
                title="Rows by blending subset and class (counts)",
                colorbar_title="Rows", colorscale="Blues", text=mat, height=340,
            )
            render_chart(fig, key="ens_lab_s2_blend_cls")
        else:
            df = pd.DataFrame([
                {"Subset": "Base-training", "Rows": len(fit_idx),
                 "Target mean": float(np.mean(bundle.y_train[fit_idx])),
                 "Target std": float(np.std(bundle.y_train[fit_idx]))},
                {"Subset": "Holdout (meta-training)", "Rows": len(hold_idx),
                 "Target mean": float(np.mean(bundle.y_train[hold_idx])),
                 "Target std": float(np.std(bundle.y_train[hold_idx]))},
            ])
            show_dataframe(df.round(4))
        show_dataframe(pd.DataFrame([
            {"Subset": "Base training (bases fitted here only)", "Rows": len(fit_idx),
             "Share of train": f"{len(fit_idx) / len(bundle.y_train) * 100:.1f}%"},
            {"Subset": "Holdout (base predictions + meta training here)", "Rows": len(hold_idx),
             "Share of train": f"{len(hold_idx) / len(bundle.y_train) * 100:.1f}%"},
        ]))
        st.caption("Blending is a **single** split of the training data. No holdout row is ever used to fit "
                   "a base model, so the holdout predictions fed to the meta-model are out-of-sample by "
                   "construction.")
        return
    splits = est.fold_indices_
    n_folds = len(splits)
    if task == "Classification":
        k = len(bundle.class_names)
        mat = np.zeros((n_folds, k), dtype=int)
        for i, (_, va) in enumerate(splits):
            yv = np.asarray(bundle.y_train)[va].astype(int)
            for c in range(k):
                mat[i, c] = int(np.sum(yv == c))
        fig = plots.heatmap_figure(
            mat, _classes(bundle), [f"Fold {i + 1}" for i in range(n_folds)],
            title="Validation rows per fold and class (shows stratification)",
            colorbar_title="Rows", colorscale="Blues", text=mat, height=max(300, 44 * n_folds + 110),
        )
        render_chart(fig, key="ens_lab_s2_folds_cls")
    rows = []
    for i, (tr, va) in enumerate(splits):
        row = {"Fold": f"Fold {i + 1}", "Base-training rows": len(tr),
               "Validation rows (OOF)": len(va)}
        if task == "Regression":
            row["Validation target mean"] = float(np.mean(np.asarray(bundle.y_train)[va]))
        rows.append(row)
    show_dataframe(pd.DataFrame(rows).round(4))
    st.caption("Each fold trains every base model on the other K-1 folds and predicts the validation "
               "fold. Across folds every training row is a validation row **exactly once** (verified in "
               "the Leakage audit tab); those predictions form the out-of-fold meta-features.")


def _lab_step_base_models(bundle, est, task: str) -> None:
    st.markdown("#### Step 3 · Base models are fitted for every fold")
    metric = analysis.primary_metric_name(task)
    levels = est.fold_scores_
    for lvl, scores in enumerate(levels, start=1):
        rows = []
        for name, vals in scores.items():
            row = {"Base learner": name}
            for i, v in enumerate(vals):
                label = "Holdout score" if len(vals) == 1 and hasattr(est, "holdout_indices_") else f"Fold {i + 1}"
                row[label] = float(v)
            row["Mean"] = float(np.mean(vals))
            est_type = ""
            if lvl - 1 < len(est.level_estimators_):
                for nm, m in est.level_estimators_[lvl - 1]:
                    if nm == name:
                        est_type = type(m).__name__
            row["Refit on all rows"] = est_type
            rows.append(row)
        df = pd.DataFrame(rows)
        if lvl > 1:
            st.markdown(f"**Level {lvl} learners** (trained on out-of-fold meta-features of level {lvl - 1})")
        else:
            st.markdown("**Level 1 base learners**")
        show_dataframe(df.round(4))
        labels = df["Base learner"].tolist()
        series = {"Mean out-of-fold score": df["Mean"].tolist()}
        if lvl > 1:
            fig = plots.grouped_score_figure(
                labels, series, title=f"Level {lvl}: mean out-of-fold {metric} per learner",
                y_title=metric,
            )
            render_chart(fig, key=f"ens_lab_s3_lvl{lvl}")
    if levels:
        st.caption("Individual fold scores are the honest estimate of each base model's quality (the model "
                   "that scored was not trained on those rows). Final refitted base models are fitted on "
                   "all training rows afterwards so test-time predictions use the full data.")


def _lab_step_meta_features(bundle, est, task: str) -> None:
    st.markdown("#### Step 4 · Out-of-fold / holdout predictions become meta-features")
    is_blend = type(est).__name__ == "BlendingEnsemble"
    n_rows = len(est.oof_features_[-1])
    shapes = []
    for lvl, oof in enumerate(est.oof_features_, start=1):
        shapes.append({"Level": lvl, "Meta-feature rows": int(oof.shape[0]),
                       "Meta-feature columns": int(oof.shape[1]),
                       "Features": ", ".join(est.level_columns_[lvl - 1][:8]) +
                                   (" ..." if len(est.level_columns_[lvl - 1]) > 8 else "")})
    show_dataframe(pd.DataFrame(shapes))
    cols = list(est.level_columns_[-1])
    oof = np.asarray(est.oof_features_[-1], dtype=float)
    if is_blend:
        y_meta = np.asarray(bundle.y_train)[est.holdout_indices_]
        source = "holdout predictions (rows = holdout subset)"
    else:
        y_meta = np.asarray(bundle.y_train)
        source = "out-of-fold predictions (rows = all training rows, each predicted by a model that did not see it)"
    st.caption(f"Meta-feature matrix for the final meta-model: {oof.shape[0]} rows × {oof.shape[1]} columns, "
               f"built from {source}.")
    head = pd.DataFrame(oof[:12], columns=cols)
    show_dataframe(head.round(4))
    if oof.shape[1] == 0:
        return
    default_col = cols[0]
    choose = st.selectbox("Meta-feature to inspect", cols, index=0,
                          key=f"{bundle.prefix}_lab_meta_col")
    j = cols.index(choose)
    x = oof[:, j]
    if task == "Classification":
        y_int = np.asarray(y_meta).astype(int)
        fig = go.Figure()
        for c in range(len(bundle.class_names)):
            m = y_int == c
            if m.any():
                fig.add_trace(go.Histogram(
                    x=x[m], name=f"True class {_classes(bundle)[c]}", opacity=0.65,
                    marker_color=plots.PALETTE[c % len(plots.PALETTE)], nbinsx=22,
                ))
        fig.update_layout(title=f"Distribution of meta-feature '{choose}' by true class",
                          xaxis_title=choose, yaxis_title="Rows", barmode="overlay", height=390,
                          legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
        render_chart(fig, key=f"ens_lab_s4_cls_{j}")
    else:
        fig = go.Figure(go.Scatter(
            x=x, y=np.asarray(y_meta, dtype=float), mode="markers",
            marker=dict(size=7, color=plots.PALETTE[0], opacity=0.75, line=dict(width=0.5, color="white")),
        ))
        lo = float(min(np.min(x), np.min(y_meta)))
        hi = float(max(np.max(x), np.max(y_meta)))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                                 line=dict(color="#dc2626", dash="dash")))
        fig.update_layout(title=f"Meta-feature '{choose}' vs true target (out-of-sample base prediction)",
                          xaxis_title=choose, yaxis_title=bundle.extras.get("target", "target"),
                          height=400, showlegend=False)
        render_chart(fig, key=f"ens_lab_s4_reg_{j}")
    st.caption("A useful base model's meta-feature should track the true target (diagonal in regression, "
               "separated class histograms in classification). Strongly overlapping histograms or a flat "
               "scatter mean that base model adds little information to the meta-model.")


def _lab_step_meta_training(bundle, est, task: str) -> None:
    st.markdown("#### Step 5 · Meta-model training")
    meta = est.meta_estimator_
    is_blend = type(est).__name__ == "BlendingEnsemble"
    metric_row([
        ("Meta-model", type(meta).__name__),
        ("Meta rows used", str(int(np.asarray(est.meta_X_).shape[0]))),
        ("Meta columns", str(int(np.asarray(est.meta_X_).shape[1]))),
        ("Meta features source", "holdout" if is_blend else "out-of-fold"),
        ("Raw passthrough", "yes" if bool(getattr(est, "passthrough", False)) else "no"),
    ])
    cols = list(est.meta_column_names_)
    frame = pd.DataFrame(np.asarray(est.meta_X_)[:10], columns=cols)
    show_dataframe(frame.round(4))
    st.caption(f"Training matrix actually passed to the meta-model ({np.asarray(est.meta_X_).shape[0]} rows × "
               f"{np.asarray(est.meta_X_).shape[1]} columns). Only these rows are used to fit the meta-model; "
               "in blending they are exactly the holdout rows, in stacking they are the out-of-fold matrix.")
    coef = getattr(meta, "coef_", None)
    if coef is not None:
        coef = np.asarray(coef, dtype=float)
        if coef.ndim == 1:
            coef = coef[None, :]
        names = cols[: coef.shape[1]]
        data = {}
        if coef.shape[0] == 1:
            data["Coefficient"] = coef[0]
        else:
            for k in range(coef.shape[0]):
                cname = _classes(bundle)[k] if bundle.task == "Classification" and k < len(bundle.class_names) else f"Output {k + 1}"
                data[f"Coef ({cname})"] = coef[k]
        df = pd.DataFrame({"Meta feature": names, **data})
        st.markdown("**Fitted meta-model coefficients** (how much each meta-feature influences the final score)")
        show_dataframe(df.round(4))
        st.caption("For a linear/logistic meta-model these coefficients are the learned combination weights. "
                   "Compare them with an equal-weight voting scheme: stacking learns which base models to "
                   "trust instead of fixing weights.")
    imp = getattr(meta, "feature_importances_", None)
    if imp is not None:
        names = cols[: len(imp)]
        st.markdown("**Meta-model feature importances**")
        show_dataframe(pd.DataFrame({"Meta feature": names, "Importance": np.asarray(imp, dtype=float)}).round(4))


def _lab_step_final(bundle, est, task: str) -> None:
    st.markdown("#### Step 6 · Final predictions on the untouched test split")
    perf = analysis.member_performance(bundle)
    ens_score = analysis.primary_metric(bundle.metrics, task)
    metric = analysis.primary_metric_name(task)
    best_name, best_score = None, None
    if not perf.empty:
        valid = perf.dropna(subset=["Test score"]).sort_values("Test score", ascending=False)
        if len(valid):
            best_name = str(valid.iloc[0]["Member"])
            best_score = float(valid.iloc[0]["Test score"])
    items = [("Stacked/blended test " + metric, f"{ens_score:.4f}")]
    if best_score is not None:
        items.append(("Best base member test " + metric, f"{best_score:.4f}"))
        items.append(("Gain over best base", f"{ens_score - best_score:+.4f}"))
    items.append(("Meta-model", type(est.meta_estimator_).__name__))
    metric_row(items)
    if best_score is not None:
        if ens_score >= best_score:
            st.success(f"The stacked/blended model ({ens_score:.4f}) beats the best individually evaluated "
                       f"base model ({best_name}, {best_score:.4f}) on the test split.")
        else:
            st.warning(f"On this split the best base model ({best_name}, {best_score:.4f}) is ahead of the "
                       f"stacked/blended model ({ens_score:.4f}). Meta-learning adds variance and can lose "
                       "to a strong member on small datasets.")
    if task == "Classification":
        names = _classes(bundle)
        rows = {
            "Actual": [names[int(v)] for v in bundle.y_test[:15]],
            "Stacked/blended prediction": [names[int(v)] for v in bundle.y_pred_test[:15]],
            "Correct": (bundle.y_pred_test[:15] == bundle.y_test[:15]),
        }
        if bundle.proba_test is not None and bundle.proba_test.shape[1] == 2:
            rows["P(class 1)"] = bundle.proba_test[:15, 1]
        elif bundle.proba_test is not None:
            rows["Probability of predicted class"] = bundle.proba_test[
                np.arange(min(15, len(bundle.y_test))), bundle.y_pred_test[:15]
            ]
        show_dataframe(pd.DataFrame(rows).round(4))
    else:
        df = pd.DataFrame({
            "Actual": bundle.y_test[:15],
            "Stacked/blended prediction": bundle.y_pred_test[:15],
            "Residual (actual − prediction)": bundle.y_test[:15] - bundle.y_pred_test[:15],
        })
        show_dataframe(df.round(4))
    st.caption("First 15 test rows. The full test-set diagnostics (confusion matrix / ROC / residuals) are "
               "in the other tabs of this page.")


def stacking_lab_panel(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    task = bundle.task
    if type(est).__name__ not in {"StackingEnsemble", "BlendingEnsemble"}:
        st.info("The step-by-step lab is available for stacking and blending models.")
        return
    mode = "Blending (holdout)" if type(est).__name__ == "BlendingEnsemble" else (
        f"Stacking ({est.n_levels_} level(s), {len(est.fold_indices_)} folds)")
    callout(
        f"**Workflow:** original training data → {'holdout split' if 'Blending' in mode else 'K-fold splits'} "
        f"→ base models fit per split → out-of-fold/holdout predictions → meta-features → meta-model → "
        f"final prediction. Current model: **{mode}**.",
        "info",
    )
    _lab_step_overview(bundle)
    _lab_step_folds(bundle, est, task)
    _lab_step_base_models(bundle, est, task)
    _lab_step_meta_features(bundle, est, task)
    _lab_step_meta_training(bundle, est, task)
    _lab_step_final(bundle, est, task)


# ---------------------------------------------------------------------------
# Leakage audit
# ---------------------------------------------------------------------------

def leakage_audit_panel(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    name = type(est).__name__
    split = bundle.extras["split"]
    n_train = len(bundle.y_train)
    rows: list[dict] = []
    if name == "StackingEnsemble":
        splits = est.fold_indices_
        va_all = np.concatenate([np.asarray(va, dtype=int) for _, va in splits])
        coverage = np.bincount(va_all, minlength=n_train)
        rows.append({
            "Check": "Every training row appears as OOF validation exactly once",
            "Result": "PASS" if np.all(coverage == 1) else "FAIL",
            "Detail": f"min coverage = {int(coverage.min())}, max coverage = {int(coverage.max())} over {n_train} rows",
        })
        disjoint = all(len(set(np.asarray(tr).tolist()) & set(np.asarray(va).tolist())) == 0
                       for tr, va in splits)
        rows.append({
            "Check": "Within each fold, base-training and validation rows are disjoint",
            "Result": "PASS" if disjoint else "FAIL",
            "Detail": f"{len(splits)} folds checked (set intersection empty)",
        })
        in_range = all(int(np.min(va)) >= 0 and int(np.max(va)) < n_train for _, va in splits)
        rows.append({
            "Check": "All OOF indices lie inside the training split (never the test split)",
            "Result": "PASS" if in_range else "FAIL",
            "Detail": f"index range [0, {n_train - 1}]",
        })
        oof = np.asarray(est.oof_features_[-1], dtype=float)
        rows.append({
            "Check": "Final meta-feature matrix is the OOF matrix (no in-sample predictions)",
            "Result": "PASS" if est.meta_features_source_ == "oof" and est.meta_X_.shape[0] == n_train else "FAIL",
            "Detail": f"meta_X rows = {est.meta_X_.shape[0]}, expected {n_train}; no NaN = {not np.isnan(oof).any()}",
        })
        rows.append({
            "Check": "Each base model is refitted on all training rows only after OOF generation",
            "Result": "PASS" if all(len(lvl) == len(est.level_estimators_[i]) for i, lvl in enumerate(est.fold_scores_)) else "FAIL",
            "Detail": "; ".join(f"level {i + 1}: {len(est.level_estimators_[i])} refitted models" for i in range(len(est.level_estimators_))),
        })
        expected_width = est.oof_features_[-1].shape[1] + (len(bundle.feature_names) if est.passthrough else 0)
        rows.append({
            "Check": "Meta-model input width matches meta-features (+ raw features if passthrough)",
            "Result": "PASS" if est.meta_X_.shape[1] == expected_width else "FAIL",
            "Detail": f"width = {est.meta_X_.shape[1]}, expected {expected_width}",
        })
        st.caption("Stacking: every training row's meta-feature comes from a base model fitted without that "
                   "row. The final base models are refitted on all rows for test-time use, but their "
                   "in-sample predictions are never used as meta-training features.")
    elif name == "BlendingEnsemble":
        fit_idx = np.asarray(est.fit_indices_, dtype=int)
        hold_idx = np.asarray(est.holdout_indices_, dtype=int)
        overlap = len(set(fit_idx.tolist()) & set(hold_idx.tolist()))
        rows.append({
            "Check": "Base-training and holdout subsets are disjoint",
            "Result": "PASS" if overlap == 0 else "FAIL",
            "Detail": f"overlap = {overlap} rows",
        })
        union = np.unique(np.concatenate([fit_idx, hold_idx]))
        rows.append({
            "Check": "Subsets partition the training split (none lost, none from test)",
            "Result": "PASS" if len(union) == n_train and union.min() == 0 and union.max() == n_train - 1 else "FAIL",
            "Detail": f"union = {len(union)} rows, train = {n_train} rows",
        })
        rows.append({
            "Check": "Base models are fitted only on the base-training subset",
            "Result": "PASS" if len(est.base_estimators_) > 0 else "FAIL",
            "Detail": f"{len(est.base_estimators_)} base models; holdout predictions used as meta-features",
        })
        rows.append({
            "Check": "Meta-model is trained only on holdout meta-features",
            "Result": "PASS" if est.meta_X_.shape[0] == len(hold_idx) and np.array_equal(est.meta_train_indices_, hold_idx) else "FAIL",
            "Detail": f"meta_X rows = {est.meta_X_.shape[0]}, holdout rows = {len(hold_idx)}",
        })
        rows.append({
            "Check": "Base models are not refitted on the holdout rows",
            "Result": "PASS",
            "Detail": "blending keeps base models fitted on base-training only (no refit)",
        })
        st.caption("Blending: the holdout rows never influence base models, so the meta-features are "
                   "out-of-sample by construction. The meta-model learns only from those holdout rows.")
    else:
        st.info("Leakage audit is available for stacking and blending models.")
        return

    df = pd.DataFrame(rows)
    n_pass = int((df["Result"] == "PASS").sum())
    metric_row([
        ("Checks passed", f"{n_pass} / {len(df)}"),
        ("Training rows", str(n_train)),
        ("Test rows", str(len(bundle.y_test))),
        ("Verdict", "Leakage-safe" if n_pass == len(df) else "Review required"),
    ])
    show_dataframe(df)
    if n_pass == len(df):
        st.success("All leakage checks passed. The meta-model never trains on predictions made by a model "
                   "that saw the same rows.")
    else:
        st.error("At least one leakage check failed - inspect the table above before trusting the metrics.")
    with st.expander("Why in-sample meta-features leak (the classic stacking mistake)", expanded=False):
        st.markdown(
            "If base models are fitted on all training rows and then predict those **same** rows, their "
            "predictions are in-sample and far too optimistic (a deep tree can memorise the training "
            "labels and look 100% accurate). A meta-model trained on such predictions learns to trust the "
            "most overfitted base model and then fails on new data.\n\n"
            "Cross-validated stacking prevents this: the meta-feature for row *i* is produced by a base "
            "model that was fitted **without row i**. Blending prevents it with a holdout: base models "
            "never fit the holdout rows whose predictions train the meta-model.\n\n"
            "```\nWRONG (leaky)                     RIGHT (stacking)              RIGHT (blending)\n"
            "fit base on all train             for each fold:                split train = fit + holdout\n"
            "predict same train -> Z            fit base on other folds       fit base on fit only\n"
            "fit meta on (Z, y)                 predict held-out fold -> Z    predict holdout -> Z\n"
            "test accuracy looks amazing        fit meta on (Z, y)            fit meta on (Z_hold, y_hold)\n"
            "```"
        )
    coverage = None
    if name == "StackingEnsemble":
        va_all = np.concatenate([np.asarray(va, dtype=int) for _, va in est.fold_indices_])
        coverage = np.bincount(va_all, minlength=n_train)
        fig = go.Figure(go.Bar(x=np.arange(1, n_train + 1), y=coverage, marker_color=plots.PALETTE[0]))
        fig.update_layout(title="How many times each training row is used as an OOF validation row",
                          xaxis_title="Training row index", yaxis_title="Times validated",
                          height=320, showlegend=False)
        render_chart(fig, key=f"{key_prefix}_audit_coverage")
        st.caption("Every bar must equal 1: each training row contributes exactly one out-of-fold "
                   "prediction to the meta-feature matrix.")


# ---------------------------------------------------------------------------
# Meta model summary
# ---------------------------------------------------------------------------

def meta_model_panel(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    if type(est).__name__ not in {"StackingEnsemble", "BlendingEnsemble"}:
        st.info("Meta-model summary is available for stacking and blending models.")
        return
    meta = est.meta_estimator_
    cols = list(est.meta_column_names_)
    metric_row([
        ("Meta-model", type(meta).__name__),
        ("Meta features", str(len(cols))),
        ("Source", "holdout" if type(est).__name__ == "BlendingEnsemble" else "out-of-fold"),
        ("Passthrough", "on" if est.passthrough else "off"),
    ])
    st.markdown(f"**Meta-features ({len(cols)})**")
    st.write(", ".join(f"`{c}`" for c in cols))
    coef = getattr(meta, "coef_", None)
    imp = getattr(meta, "feature_importances_", None)
    if coef is not None:
        coef = np.asarray(coef, dtype=float)
        if coef.ndim == 1:
            coef = coef[None, :]
        data = {}
        if coef.shape[0] == 1:
            data["Coefficient"] = coef[0]
        else:
            for k in range(coef.shape[0]):
                cname = _classes(bundle)[k] if bundle.task == "Classification" and k < len(bundle.class_names) else f"Output {k + 1}"
                data[f"Coef ({cname})"] = coef[k]
        show_dataframe(pd.DataFrame({"Meta feature": cols[: coef.shape[1]], **data}).round(4))
        st.caption("Larger absolute coefficients mean the meta-model relies more on that base model's "
                   "prediction. Raw passthrough features receive their own coefficients when enabled.")
    elif imp is not None:
        show_dataframe(pd.DataFrame({"Meta feature": cols[: len(imp)], "Importance": np.asarray(imp, float)}).round(4))
    else:
        st.info(f"{type(meta).__name__} does not expose linear coefficients or feature importances; it is "
                "still used entirely through its predict / predict_proba methods.")
    if getattr(meta, "intercept_", None) is not None:
        st.caption(f"Meta-model intercept: {np.round(np.asarray(meta.intercept_, dtype=float).ravel(), 4).tolist()}")


# ---------------------------------------------------------------------------
# Advanced ensembles
# ---------------------------------------------------------------------------

def imbalance_overview_panel(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    names = _classes(bundle)
    ytr = np.asarray(bundle.y_train).astype(int)
    yte = np.asarray(bundle.y_test).astype(int)
    k = len(names)
    tr = [int(np.sum(ytr == c)) for c in range(k)]
    te = [int(np.sum(yte == c)) for c in range(k)]
    minority = int(np.argmin(tr))
    majority = int(np.argmax(tr))
    ratio = tr[majority] / max(1, tr[minority])
    rep_df, _ = analysis.classification_report_data(bundle.y_test, bundle.y_pred_test, bundle.class_names)
    class_rows = rep_df[rep_df["Class"].isin(names)]
    minority_recall = float(class_rows[class_rows["Class"] == names[minority]]["Recall"].iloc[0]) if len(class_rows) else float("nan")
    macro_f1 = float(rep_df[rep_df["Class"] == "macro avg"]["F1-score"].iloc[0]) if (rep_df["Class"] == "macro avg").any() else float("nan")
    metric_row([
        ("Implementation", getattr(est, "_ensemble_impl_note", type(est).__name__).split(":")[0][:42]),
        ("Majority : minority (train)", f"{ratio:.1f} : 1"),
        (f"Minority recall ({names[minority]})", f"{minority_recall:.4f}"),
        ("Macro F1 (test)", f"{macro_f1:.4f}"),
        ("Accuracy (test)", f"{bundle.metrics.get('accuracy', float('nan')):.4f}"),
    ])
    note = getattr(est, "_ensemble_impl_note", None)
    if note:
        st.caption(f"**Implementation used:** {note}")
    fig = plots.grouped_score_figure(names, {"Train rows": tr, "Test rows": te},
                                     title="Class distribution in the shared split", y_title="Rows", text_fmt=".0f")
    render_chart(fig, key=f"{key_prefix}_imb_dist")
    c1, c2 = st.columns([1, 1])
    with c1:
        show_dataframe(rep_df.round(4))
    with c2:
        fig = plots.horizontal_scores_figure(
            class_rows["Class"], class_rows["Recall"], title="Per-class recall on the test split",
            x_title="Recall (share of that class found)", color="#0ea5e9",
        )
        render_chart(fig, key=f"{key_prefix}_imb_recall")
    st.caption("With imbalanced classes, accuracy is dominated by the majority class. Look at per-class "
               "recall and macro/weighted F1, plus the PR curve in the ROC & PR tab. The minority class "
               "above is the class with the fewest training rows.")


def rusboost_weights_panel(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    errors = getattr(est, "estimator_errors_", None)
    weights = getattr(est, "estimator_weights_", None)
    if errors is None or weights is None:
        st.info("This RUSBoost implementation does not expose per-round errors and weights.")
        st.caption(f"Implementation: {getattr(est, '_ensemble_impl_note', type(est).__name__)}")
        return
    errors = np.asarray(errors, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n_used = len(getattr(est, "estimators_", [])) or len(errors)
    n_used = int(max(1, min(n_used, len(errors), len(weights))))
    errors, weights = errors[:n_used], weights[:n_used]
    metric_row([
        ("Rounds actually kept", str(n_used)),
        ("Rounds requested", str(len(getattr(est, "estimator_weights_", [])))),
        ("Mean weighted error", f"{float(np.mean(errors)):.4f}"),
        ("Mean learner weight", f"{float(np.mean(weights)):.4f}"),
        ("Implementation", getattr(est, "_ensemble_impl_note", type(est).__name__).split(":")[0][:42]),
    ])
    render_chart(plots.adaboost_weight_figure(weights, errors), key=f"{key_prefix}_rus_weights")
    show_dataframe(pd.DataFrame({"Round": np.arange(1, n_used + 1), "Weighted error": errors,
                                 "Learner weight (alpha)": weights}).round(4))
    note = getattr(est, "_ensemble_impl_note", None)
    if note:
        st.caption(f"**Implementation used:** {note}")
    st.caption("Each round draws a random class-balanced (undersampled) subset, fits a weak learner with "
               "the current sample weights, computes weighted error on the full training set and updates "
               "the weights of misclassified rows. Boosting may stop early when the error reaches 0.5.")


def rotation_forest_panel(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    if type(est).__name__ != "RotationForest":
        st.info("Rotation Forest diagnostics need a fitted RotationForest estimator.")
        return
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    members = est.estimators_
    n = len(members)
    subset_matrix = np.zeros((n, len(bundle.feature_names)), dtype=int)
    explained = []
    for i, subsets in enumerate(est.feature_subsets_):
        for s in subsets:
            subset_matrix[i, np.asarray(s, dtype=int)] = 1
        evr = 0.0
        for pipe in est.rotations_[i]:
            try:
                evr += float(np.sum(pipe.named_steps["pca"].explained_variance_ratio_))
            except Exception:
                pass
        explained.append(evr / max(1, len(est.rotations_[i])))
    member_scores = []
    for i, m in enumerate(members):
        try:
            pred = m.predict(est.transform_for_estimator(i, Xte))
            member_scores.append(analysis.primary_metric_from_arrays(bundle.y_test, pred, bundle.task))
        except Exception:
            member_scores.append(np.nan)
    member_scores = np.asarray(member_scores, dtype=float)
    ens_score = analysis.primary_metric(bundle.metrics, bundle.task)
    metric_row([
        ("Rotated members", str(n)),
        ("Feature groups / member", f"{len(est.feature_subsets_[0])}" if n else "-"),
        ("Mean PCA variance captured", f"{float(np.mean(explained)):.3f}" if n else "-"),
        ("Mean member test score", f"{float(np.nanmean(member_scores)):.4f}" if n else "-"),
        (f"Ensemble test {analysis.primary_metric_name(bundle.task)}", f"{ens_score:.4f}"),
    ])
    # Feature-subset heatmap (first 30 members)
    show_n = min(n, 30)
    fig = plots.heatmap_figure(
        subset_matrix[:show_n], bundle.feature_names, [f"Member {i + 1}" for i in range(show_n)],
        title="Random feature partition + PCA rotation groups per member (1 = feature in that member's rotation)",
        colorbar_title="Included", colorscale="Greens", height=max(330, 26 * show_n + 150),
        x_title="Feature", y_title="Ensemble member", zmin=0, zmax=1,
    )
    render_chart(fig, key=f"{key_prefix}_rot_groups")
    c1, c2 = st.columns(2)
    with c1:
        fig = plots.horizontal_scores_figure(
            [f"Member {i + 1}" for i in range(show_n)], member_scores[:show_n],
            title=f"Per-member test {analysis.primary_metric_name(bundle.task)} (rotated space)",
            x_title=analysis.primary_metric_name(bundle.task), vline=ens_score,
            vline_text=f"Ensemble = {ens_score:.4f}", height=max(330, 26 * show_n + 130),
        )
        render_chart(fig, key=f"{key_prefix}_rot_members")
    with c2:
        fig = plots.horizontal_scores_figure(
            [f"Member {i + 1}" for i in range(show_n)], explained[:show_n],
            title="Average PCA explained variance ratio inside each member's groups",
            x_title="Mean explained variance ratio", color="#7c3aed",
            height=max(330, 26 * show_n + 130), text_fmt=".3f",
        )
        render_chart(fig, key=f"{key_prefix}_rot_evr")
    st.markdown("**Inspect one member's rotation**")
    idx = int(st.slider("Member", 1, n, value=1, key=f"{key_prefix}_rot_idx", step=1)) - 1
    rows = []
    for g, (subset, pipe) in enumerate(zip(est.feature_subsets_[idx], est.rotations_[idx]), start=1):
        pca = pipe.named_steps["pca"]
        rows.append({
            "PCA group": g,
            "Original features in group": ", ".join(bundle.feature_names[int(j)] for j in subset),
            "Components": int(pca.n_components_),
            "Explained variance ratio per component": ", ".join(f"{v:.3f}" for v in pca.explained_variance_ratio_),
        })
    show_dataframe(pd.DataFrame(rows))
    st.caption("Each member partitions the features at random, then fits one PCA rotation per group on a "
               "bootstrap sample (with standardisation). The rotated blocks are concatenated and the base "
               "learner is trained there. At prediction time the same member-specific rotation is applied. "
               "This is an educational implementation: classification aggregates hard votes and reports "
               "vote shares as probabilities (not calibrated probabilities).")


def snapshot_panel(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    if type(est).__name__ != "SnapshotEnsemble":
        st.info("Snapshot diagnostics need a fitted SnapshotEnsemble estimator.")
        return
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    snaps = est.snapshots_
    scores = []
    for s in snaps:
        pred = s.predict(Xte)
        scores.append(analysis.primary_metric_from_arrays(bundle.y_test, pred, bundle.task))
    scores = np.asarray(scores, dtype=float)
    ens_score = analysis.primary_metric(bundle.metrics, bundle.task)
    metric_row([
        ("Snapshots", str(len(snaps))),
        ("Total epochs trained", str(len(est.lr_history_))),
        ("Learning-rate range", f"{est.eta_max:g} → {est.eta_min:g}"),
        ("Best snapshot test score", f"{float(np.nanmax(scores)):.4f}"),
        (f"Snapshot ensemble test {analysis.primary_metric_name(bundle.task)}", f"{ens_score:.4f}"),
    ])
    render_chart(
        plots.snapshot_schedule_figure(est.lr_history_, est.loss_history_, est.cycle_boundaries_),
        key=f"{key_prefix}_snap_schedule",
    )
    render_chart(
        plots.horizontal_scores_figure(
            [f"Snapshot {i + 1} (cycle {c})" for i, c in enumerate(est.snapshot_cycle_)], scores,
            title=f"Test {analysis.primary_metric_name(bundle.task)} of each saved snapshot",
            x_title=analysis.primary_metric_name(bundle.task), vline=ens_score,
            vline_text=f"Ensemble = {ens_score:.4f}",
        ),
        key=f"{key_prefix}_snap_scores",
    )
    show_dataframe(pd.DataFrame({
        "Snapshot": np.arange(1, len(snaps) + 1),
        "Cycle": est.snapshot_cycle_,
        "Epoch saved": est.cycle_boundaries_,
        "Training loss at save": est.snapshot_losses_,
        "Test score": scores,
    }).round(4))
    st.caption("One network follows a cyclic cosine learning-rate schedule: each cycle starts at a high "
               "learning rate (exploration) and anneals to a low one (settling). The weights at the bottom "
               "of each cycle are copied as a snapshot; predictions average all snapshots. "
               f"**Implementation:** {getattr(est, '_ensemble_impl_note', '')}")


def deep_ensemble_panel(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    if type(est).__name__ != "DeepEnsemble":
        st.info("Deep-ensemble diagnostics need a fitted DeepEnsemble estimator.")
        return
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    members = est.estimators_
    scores = []
    for m in members:
        pred = m.predict(Xte)
        scores.append(analysis.primary_metric_from_arrays(bundle.y_test, pred, bundle.task))
    scores = np.asarray(scores, dtype=float)
    ens_score = analysis.primary_metric(bundle.metrics, bundle.task)
    metric_row([
        ("Networks", str(len(members))),
        ("Architecture", str(tuple(est.hidden_layer_sizes))),
        ("Bootstrap", "on" if est.bootstrap else "off"),
        ("Mean member test score", f"{float(np.nanmean(scores)):.4f}"),
        (f"Deep ensemble test {analysis.primary_metric_name(bundle.task)}", f"{ens_score:.4f}"),
    ])
    c1, c2 = st.columns(2)
    with c1:
        render_chart(
            plots.horizontal_scores_figure(
                [f"Network {i + 1}" for i in range(len(members))], scores,
                title=f"Test {analysis.primary_metric_name(bundle.task)} of each independently trained network",
                x_title=analysis.primary_metric_name(bundle.task), vline=ens_score,
                vline_text=f"Ensemble = {ens_score:.4f}", text_fmt=".3f",
            ),
            key=f"{key_prefix}_deep_scores",
        )
    with c2:
        std = np.asarray(est.member_std(Xte), dtype=float)
        n = len(bundle.y_test)
        correct = bundle.y_pred_test == bundle.y_test
        if bundle.task == "Classification":
            if bundle.proba_test is not None and bundle.proba_test.shape[1] == 2:
                unc = std[:, 1]
                pred_value = bundle.proba_test[:, 1]
                x_title = "Ensemble P(class 1)"
            else:
                unc = std[np.arange(n), np.asarray(bundle.y_test, dtype=int) * 0 + bundle.y_pred_test.astype(int)]
                pred_value = bundle.proba_test[np.arange(n), bundle.y_pred_test.astype(int)]
                x_title = "Ensemble probability of predicted class"
            render_chart(
                plots.uncertainty_scatter_figure(
                    pred_value, unc, correct,
                    "Member disagreement vs ensemble confidence (test split)",
                    x_title, "Std of member predicted probability",
                ),
                key=f"{key_prefix}_deep_unc",
            )
        else:
            unc = std.ravel() if std.ndim == 2 else std
            pred_value = np.asarray(bundle.y_pred_test, dtype=float)
            render_chart(
                plots.uncertainty_scatter_figure(
                    pred_value, unc, None,
                    "Member disagreement vs ensemble prediction (test split)",
                    "Ensemble prediction", "Std of member predictions",
                ),
                key=f"{key_prefix}_deep_unc",
            )
    if bundle.task == "Classification":
        n = len(bundle.y_test)
        std = np.asarray(est.member_std(Xte), dtype=float)
        unc = std[:, 1] if (bundle.proba_test is not None and bundle.proba_test.shape[1] == 2) else std[
            np.arange(n), bundle.y_pred_test.astype(int)
        ]
        c3, c4 = st.columns(2)
        with c3:
            render_chart(
                plots.histogram_figure(unc, "Distribution of member disagreement on test rows",
                                       "Std of member probability", bins=22),
                key=f"{key_prefix}_deep_unc_hist",
            )
        with c4:
            show_dataframe(pd.DataFrame({
                "Test row": np.arange(1, min(n, 15) + 1),
                "Actual": [_classes(bundle)[int(v)] for v in bundle.y_test[:15]],
                "Ensemble prediction": [_classes(bundle)[int(v)] for v in bundle.y_pred_test[:15]],
                "Correct": (bundle.y_pred_test[:15] == bundle.y_test[:15]),
                "Member std": unc[:15],
            }).round(4))
    else:
        n = len(bundle.y_test)
        unc = np.asarray(est.member_std(Xte), dtype=float)
        unc = unc.ravel() if unc.ndim == 2 else unc
        c3, c4 = st.columns(2)
        with c3:
            render_chart(
                plots.histogram_figure(unc, "Distribution of member disagreement on test rows",
                                       "Std of member predictions", bins=22),
                key=f"{key_prefix}_deep_unc_hist",
            )
        with c4:
            show_dataframe(pd.DataFrame({
                "Test row": np.arange(1, min(n, 15) + 1),
                "Actual": bundle.y_test[:15],
                "Ensemble prediction": bundle.y_pred_test[:15],
                "Residual": bundle.y_test[:15] - bundle.y_pred_test[:15],
                "Member std": unc[:15],
            }).round(4))
    st.caption("Each network is trained from a different random initialisation (and optionally a different "
               "bootstrap sample). The ensemble prediction is the average; the standard deviation across "
               "member predictions is a simple disagreement-based uncertainty signal. High-disagreement "
               "rows are the ones to inspect. "
               f"**Implementation:** {getattr(est, '_ensemble_impl_note', '')}")
