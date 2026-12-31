"""Ensemble Learning - Ensemble Comparison dashboard.

Trains every selected ensemble / single-model baseline on the exact same shared
split, then compares task-relevant metrics, timing, complexity, ensemble gain
over individual base learners and standalone baselines, confusion matrices and
reports, ROC/PR curves, residuals, and button-gated learning curves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import (
    average_precision_score,
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from utils.ensemble import analysis, plots
from utils.ensemble.algorithms import (
    FAMILY_ADVANCED,
    FAMILY_BAGGING,
    FAMILY_BOOSTING,
    FAMILY_STACKING,
    FAMILY_VOTING,
    MissingDependencyError,
    default_params,
    optional_dependency_status,
    techniques_for_family,
)
from utils.ensemble.views import concept_reference, optional_libraries_expander
from utils.state_manager import (
    p_checkbox,
    p_multiselect,
    p_selectbox,
    split_bundle,
)
from utils.studio import (
    render_chart,
    residual_histogram,
    residual_plot,
    scatter_actual_predicted,
    training_panel,
)
from utils.ui import callout, dataset_bar, metric_row, page_header, section, show_dataframe

CLS_METRICS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]
REG_METRICS = ["R²", "MAE", "MSE", "RMSE"]
LOWER_IS_BETTER = {"MAE", "MSE", "RMSE"}
FAMILIES = [FAMILY_VOTING, FAMILY_BAGGING, FAMILY_BOOSTING, FAMILY_STACKING, FAMILY_ADVANCED]
DEFAULT_CLS_KEYS = ["single_logistic", "single_tree", "soft_voting", "random_forest",
                    "adaboost", "gradient_boosting", "stacking"]
DEFAULT_REG_KEYS = ["single_ridge", "single_tree", "averaging", "random_forest",
                    "gradient_boosting", "stacking"]


# ---------------------------------------------------------------------------
# Model catalogue and training
# ---------------------------------------------------------------------------

def _model_options(task: str) -> tuple[list[str], dict]:
    options: list[str] = []
    lookup: dict[str, dict] = {}
    for key, label in analysis.single_option_labels(task).items():
        text = f"Single model · {label}"
        options.append(text)
        lookup[text] = {"kind": "single", "key": key, "name": label,
                        "family": "Single model (baseline)"}
    for family in FAMILIES:
        for spec in techniques_for_family(family, task):
            text = f"{family} · {spec.name}"
            options.append(text)
            lookup[text] = {"kind": "ensemble", "key": spec.key, "name": spec.name,
                            "family": family}
    return options, lookup


def _default_selection(task: str, options: list[str], lookup: dict) -> list[str]:
    keys = DEFAULT_CLS_KEYS if task == "Classification" else DEFAULT_REG_KEYS
    picked = []
    for key in keys:
        for opt in options:
            if lookup[opt]["key"] == key:
                picked.append(opt)
                break
    return picked or options[:4]


def _run_comparison(split: dict, selected: list[str], lookup: dict) -> dict:
    task = split["task"]
    bundles, info, failures = {}, {}, []
    for label in selected:
        meta = dict(lookup[label])
        prefix = f"ens_comp_{meta['kind']}_{meta['key']}"
        try:
            if meta["kind"] == "single":
                bundle = analysis.train_single(prefix, meta["key"], split)
            else:
                params = default_params(meta["key"], task)
                bundle = analysis.train_ensemble(prefix, meta["key"], params, split, name=meta["name"])
            bundles[label] = bundle
            info[label] = meta
        except MissingDependencyError as exc:
            failures.append({
                "Model": meta["name"], "Kind": meta["kind"] if meta["kind"] == "single" else "Ensemble",
                "Error": str(exc), "Install command": exc.install, "missing_library": exc.library,
            })
        except Exception as exc:  # keep the comparison running for the other models
            failures.append({
                "Model": meta["name"], "Kind": meta["kind"] if meta["kind"] == "single" else "Ensemble",
                "Error": str(exc), "Install command": "", "missing_library": "",
            })
    signature = analysis.ensemble_signature(split, "compare|" + "|".join(sorted(selected)))
    return {
        "bundles": bundles, "info": info, "failures": failures, "task": task,
        "data_hash": analysis.split_hash(split), "signature": signature,
        "selected": list(selected), "member_perf": {},
    }


def _beat_word(gain: float) -> str:
    if not np.isfinite(gain):
        return "n/a"
    if abs(gain) <= 1e-12:
        return "Tie"
    return "Yes" if gain > 0 else "No"


# ---------------------------------------------------------------------------
# Comparison table with per-model ensemble-gain analysis
# ---------------------------------------------------------------------------

def _member_performance(res: dict, label: str) -> pd.DataFrame:
    cache = res.setdefault("member_perf", {})
    if label in cache:
        return cache[label]
    bundle = res["bundles"][label]
    try:
        perf = analysis.member_performance(bundle, max_members=60)
    except Exception:
        perf = pd.DataFrame()
    cache[label] = perf
    return perf


def _build_table(res: dict) -> pd.DataFrame:
    task = res["task"]
    cls = task == "Classification"
    primary = "Accuracy" if cls else "R²"
    rows = []
    for label, bundle in res["bundles"].items():
        meta = res["info"][label]
        m = bundle.metrics
        row: dict = {
            "Model": meta["name"],
            "Kind": "Ensemble" if meta["kind"] == "ensemble" else "Single model",
            "Family": meta["family"],
        }
        row["Train score"] = analysis.primary_metric_from_arrays(bundle.y_train, bundle.y_pred_train, task)
        row["Test score"] = analysis.primary_metric(m, task)
        if cls:
            row.update({
                "Accuracy": m.get("accuracy", np.nan),
                "Precision": m.get("precision", np.nan),
                "Recall": m.get("recall", np.nan),
                "F1-score": m.get("f1", np.nan),
                "ROC-AUC": m.get("roc_auc", np.nan) if m.get("roc_auc") is not None else np.nan,
                "PR-AUC": m.get("average_precision", np.nan) if m.get("average_precision") is not None else np.nan,
            })
        else:
            row.update({
                "R²": m.get("r2", np.nan), "MAE": m.get("mae", np.nan),
                "MSE": m.get("mse", np.nan), "RMSE": m.get("rmse", np.nan),
            })
        row["Fit time (s)"] = bundle.fit_time
        row["Predict time (ms)"] = bundle.predict_time * 1000.0
        row["Complexity"] = analysis.describe_complexity(bundle.estimator)
        row["Implementation"] = bundle.extras.get("implementation", type(bundle.estimator).__name__)

        if meta["kind"] == "ensemble":
            perf = _member_performance(res, label)
            valid = perf.dropna(subset=["Test score"]) if "Test score" in perf.columns else pd.DataFrame()
            if len(valid):
                best = valid.sort_values("Test score", ascending=False).iloc[0]
                best_score = float(best["Test score"])
                gain = float(row[primary] - best_score)
                row["Best exposed member"] = best_score
                row["Best member name"] = str(best["Member"])
                row["Members evaluated"] = int(len(valid))
                row["Gain vs best member"] = gain
                row["Beats all exposed members"] = _beat_word(gain)
            else:
                row["Best exposed member"] = np.nan
                row["Best member name"] = "-"
                row["Members evaluated"] = 0
                row["Gain vs best member"] = np.nan
                row["Beats all exposed members"] = "n/a (not independently applicable)"
        else:
            row["Best exposed member"] = np.nan
            row["Best member name"] = "-"
            row["Members evaluated"] = 0
            row["Gain vs best member"] = np.nan
            row["Beats all exposed members"] = "n/a (single model)"
        rows.append(row)

    df = pd.DataFrame(rows)
    single = df[df["Kind"] == "Single model"]
    best_single = float(single["Test score"].max()) if len(single) else np.nan
    gains, beats = [], []
    for _, row in df.iterrows():
        if row["Kind"] == "Ensemble" and np.isfinite(best_single):
            gain = float(row["Test score"] - best_single)
            gains.append(gain)
            beats.append(_beat_word(gain))
        else:
            gains.append(np.nan)
            beats.append("n/a")
    df["Gain vs best single baseline"] = gains
    df["Beats best single baseline"] = beats
    return df


def _ranked(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    d = df.dropna(subset=[metric]).copy()
    ascending = metric in LOWER_IS_BETTER
    return d.sort_values(metric, ascending=ascending)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def _leaderboard_tab(res: dict) -> None:
    task = res["task"]
    cls = task == "Classification"
    metrics = CLS_METRICS if cls else REG_METRICS
    primary = "Accuracy" if cls else "R²"
    df = _build_table(res)

    c1, _ = st.columns([1, 2.2])
    with c1:
        rank_metric = p_selectbox("Rank models by metric", metrics, key="ens_comp_rank_metric",
                                  default=primary,
                                  help="Error metrics (MAE / MSE / RMSE) are ranked ascending; all other "
                                       "metrics descending.")
    ordered = _ranked(df, rank_metric)
    if ordered.empty:
        st.warning(f"No model has a numeric value for {rank_metric}.")
        return
    best = ordered.iloc[0]
    best_name = f"{best['Model']} ({best[rank_metric]:.4f})"
    ens = _ranked(df[df["Kind"] == "Ensemble"], rank_metric)
    singles = _ranked(df[df["Kind"] == "Single model"], rank_metric)
    best_ens = ens.iloc[0] if len(ens) else None
    best_single = singles.iloc[0] if len(singles) else None
    n_ens = int((df["Kind"] == "Ensemble").sum())
    n_single = int((df["Kind"] == "Single model").sum())

    single_best_val = float(singles["Test score"].max()) if len(singles) else np.nan
    n_beat_single = int(((df["Kind"] == "Ensemble") &
                         (df["Test score"] > single_best_val + 1e-12)).sum()) if np.isfinite(single_best_val) else None
    metric_row([
        ("Models compared", str(len(df))),
        (f"Best {rank_metric}", best_name),
        ("Best ensemble", f"{best_ens['Model']} ({best_ens[rank_metric]:.4f})" if best_ens is not None else "-"),
        ("Best single baseline",
         f"{best_single['Model']} ({best_single[primary]:.4f})" if best_single is not None else "none selected"),
        ("Ensembles beating best single",
         f"{n_beat_single} / {n_ens}" if n_beat_single is not None else "n/a"),
    ])

    # Direct answer: does the best ensemble beat the best single baseline / individual members?
    answer_bits = []
    if best_ens is not None and best_single is not None:
        gain = float(best_ens["Test score"] - best_single["Test score"])
        verdict = _beat_word(gain)
        if verdict == "Yes":
            answer_bits.append(
                f"**Ensemble vs standalone single baseline:** the best ensemble "
                f"**{best_ens['Model']}** scores {best_ens['Test score']:.4f} on the test split versus "
                f"{best_single['Test score']:.4f} for the best single baseline "
                f"**{best_single['Model']}** (gain {gain:+.4f})."
            )
        elif verdict == "Tie":
            answer_bits.append(
                f"**Ensemble vs standalone single baseline:** the best ensemble **{best_ens['Model']}** "
                f"ties the best single baseline **{best_single['Model']}** at {best_ens['Test score']:.4f}."
            )
        else:
            answer_bits.append(
                f"**Ensemble vs standalone single baseline:** on this split the best single baseline "
                f"**{best_single['Model']}** ({best_single['Test score']:.4f}) beats the best ensemble "
                f"**{best_ens['Model']}** ({best_ens['Test score']:.4f}) by {-gain:+.4f}."
            )
    elif best_ens is not None:
        answer_bits.append("Select at least one **Single model** baseline to measure ensemble gain over a "
                           "standalone model.")
    else:
        answer_bits.append("No ensemble is in the current results; only standalone baselines were trained.")

    ens_rows = df[df["Kind"] == "Ensemble"]
    exposed = ens_rows[ens_rows["Gain vs best member"].notna()].copy() if "Gain vs best member" in ens_rows else pd.DataFrame()
    if len(exposed):
        n_yes = int((exposed["Gain vs best member"] > 1e-12).sum())
        n_tie = int((exposed["Gain vs best member"].abs() <= 1e-12).sum())
        n_no = int((exposed["Gain vs best member"] < -1e-12).sum())
        if n_no == 0 and n_tie == 0:
            member_text = (f"**Ensemble vs individual base learners:** all {len(exposed)} ensembles with "
                           f"independently evaluable members beat their best exposed member.")
        else:
            losers = exposed[exposed["Gain vs best member"] < -1e-12].sort_values("Gain vs best member")
            loser_names = ", ".join(f"{r['Model']} ({r['Gain vs best member']:+.4f})"
                                    for _, r in losers.head(5).iterrows())
            member_text = (
                f"**Ensemble vs individual base learners:** {n_yes} of {len(exposed)} ensembles beat their "
                f"best exposed member, {n_tie} tied, {n_no} did not"
                + (f" — {loser_names}" if loser_names else "") + "."
            )
        not_evaluable = int((ens_rows["Gain vs best member"].isna()).sum())
        if not_evaluable:
            member_text += (f" {not_evaluable} ensemble(s) have no individually applicable members "
                            "(sequential boosting trees / rotated members), so that check is not applicable.")
        answer_bits.append(member_text)
    callout(" ".join(answer_bits), "info")

    display = ordered.copy()
    display.insert(0, "Rank", np.arange(1, len(display) + 1))
    show_dataframe(display.round(4))
    st.caption("Click any column header to sort the table yourself. 'Train score' / 'Test score' are the "
               "primary task metric; all other metrics and all gains are computed from the same fitted "
               "models on the same shared test split.")

    render_chart(
        plots.comparison_bar_figure(
            ordered, "Model", rank_metric,
            title=f"{rank_metric} by model on the shared test split "
                  f"({'lower' if rank_metric in LOWER_IS_BETTER else 'higher'} is better)",
            value_title=rank_metric,
        ),
        key="ens_comp_rank_bar",
    )

    c1, c2 = st.columns(2)
    with c1:
        if len(df) >= 2:
            render_chart(
                plots.train_test_scatter_figure(
                    df, "Model", "Train score", "Test score",
                    title="Train vs test primary score (dashed = no generalisation gap)",
                    train_title="Train score", test_title="Test score",
                ),
                key="ens_comp_train_test",
            )
        else:
            st.info("Train-vs-test view needs at least two models.")
    with c2:
        gain_df = df[(df["Kind"] == "Ensemble") & df["Gain vs best single baseline"].notna()]
        if len(gain_df):
            render_chart(
                plots.comparison_bar_figure(
                    gain_df, "Model", "Gain vs best single baseline",
                    title="Ensemble gain over the best selected single-model baseline",
                    value_title=f"{primary} gain (positive = ensemble wins)", color_by_sign=True,
                ),
                key="ens_comp_gain_bar",
            )
        else:
            st.info("Add a standalone single-model baseline and at least one ensemble to see gain-over-"
                    "baseline bars.")

    with st.expander("Ensemble vs individually evaluated base learners (detail)", expanded=False):
        if len(ens_rows):
            cols = [c for c in ["Model", "Test score", "Best exposed member", "Best member name",
                                "Members evaluated", "Gain vs best member", "Beats all exposed members"]
                    if c in ens_rows.columns]
            show_dataframe(ens_rows[cols].round(4))
            st.caption("Each exposed member is scored individually on the same scaled test split; 'Best "
                       "exposed member' is the highest of those scores. Boosting methods fit trees to "
                       "residuals, so their trees are not standalone target predictors and are marked "
                       "not applicable. Thresholded base classifiers may be evaluated at 0.5 for "
                       "probability, while the ensemble uses its own decision rule, so small differences "
                       "can be expected on binary tasks.")
        else:
            st.info("No ensemble is included in the current results.")

    with st.expander("Metric leaders (one winner per metric)", expanded=False):
        leader_rows = []
        for metric in metrics:
            d = _ranked(df, metric)
            if d.empty:
                continue
            r = d.iloc[0]
            leader_rows.append({
                "Metric": metric, "Best model": r["Model"], "Kind": r["Kind"], "Value": float(r[metric]),
                "Direction": "lower is better" if metric in LOWER_IS_BETTER else "higher is better",
            })
        if leader_rows:
            show_dataframe(pd.DataFrame(leader_rows).round(4))


def _timing_tab(res: dict) -> None:
    df = _build_table(res)
    df = df.sort_values("Fit time (s)", ascending=False)
    metric_row([
        ("Models timed", str(len(df))),
        ("Total fit time", f"{float(df['Fit time (s)'].sum()):.3f} s"),
        ("Slowest model", f"{df.iloc[0]['Model']} ({df.iloc[0]['Fit time (s)']:.3f} s)"),
        ("Fastest model", f"{df.iloc[-1]['Model']} ({df.iloc[-1]['Fit time (s)']:.3f} s)"),
        ("Test rows used for prediction timing", str(len(next(iter(res['bundles'].values())).y_test))),
    ])
    labels = df["Model"].tolist()
    render_chart(
        plots.timing_bar_figure(
            labels, df["Fit time (s)"].tolist(), (df["Predict time (ms)"] / 1000.0).tolist(),
            title="Measured training and prediction time (lower is better)",
        ),
        key="ens_comp_timing",
        config={"displaylogo": False},
    )
    # timing_bar_figure expects seconds for both and multiplies by 1000; passing ms/1000 recovers ms.
    table = df[["Model", "Kind", "Family", "Fit time (s)", "Predict time (ms)", "Complexity", "Implementation"]]
    show_dataframe(table.round(4))
    st.caption("Fit time is wall-clock time for the full training call on the training split (including "
               "internal cross-validation fits for stacking/Super Learner and every boosting round). "
               "Prediction time covers the shared test split plus training predictions generated inside "
               "the common evaluation harness. Timings depend on this machine and are for relative "
               "comparison, not absolute benchmarks.")

    labels = list(res["bundles"].keys())
    if not labels:
        return
    with st.expander("Inspect selected hyperparameters and implementation notes", expanded=False):
        pick = p_selectbox("Model", labels, key="ens_comp_param_model", default=labels[0])
        bundle = res["bundles"][pick]
        meta = res["info"][pick]
        st.markdown(f"**{meta['name']}** · {meta['kind']} · {meta['family']}")
        st.caption(f"Implementation: {bundle.extras.get('implementation', type(bundle.estimator).__name__)}")
        params = bundle.extras.get("params", {}) or {}
        if params:
            show_dataframe(analysis.param_table(params))
        else:
            st.code(type(bundle.estimator).__name__)
        st.caption("Comparison runs use the default hyperparameters for each technique. Open that "
                   "technique's dedicated page to tune its controls and see its mechanism visualisations.")


def _diagnostics_tab(res: dict) -> None:
    task = res["task"]
    labels = list(res["bundles"].keys())
    pick = p_selectbox("Model to inspect", labels, key="ens_comp_diag_model", default=labels[0])
    bundle = res["bundles"][pick]
    meta = res["info"][pick]
    if task == "Classification":
        names = [str(c) for c in bundle.class_names]
        cm = confusion_matrix(bundle.y_test, bundle.y_pred_test, labels=list(range(len(names))))
        norm = p_checkbox("Row-normalise confusion matrix (shows recall per true class)",
                          key="ens_comp_diag_norm", default=False)
        rep_df, rep_text = analysis.classification_report_data(bundle.y_test, bundle.y_pred_test, names)
        macro = rep_df[rep_df["Class"] == "macro avg"]
        weighted = rep_df[rep_df["Class"] == "weighted avg"]
        metric_row([
            ("Model", meta["name"]),
            ("Accuracy", f"{bundle.metrics.get('accuracy', float('nan')):.4f}"),
            ("Macro F1", f"{float(macro['F1-score'].iloc[0]):.4f}" if len(macro) else "-"),
            ("Weighted F1", f"{float(weighted['F1-score'].iloc[0]):.4f}" if len(weighted) else "-"),
            ("Test rows", str(len(bundle.y_test))),
        ])
        c1, c2 = st.columns([1.05, 1])
        with c1:
            render_chart(
                plots.confusion_heatmap_figure(
                    cm, names, title=f"Confusion matrix · {meta['name']} (shared test split)",
                    normalise=norm, height=440,
                ),
                key="ens_comp_cm",
            )
            st.caption("Rows = actual class, columns = predicted class. With row-normalisation the "
                       "diagonal shows per-class recall. Off-diagonal cells show which classes are "
                       "confused.")
        with c2:
            st.markdown("**Classification report (test split)**")
            show_dataframe(rep_df.round(4))
            with st.expander("Scikit-learn text report", expanded=False):
                st.code(rep_text)
    else:
        y_true, y_pred = bundle.y_test, bundle.y_pred_test
        target = bundle.extras.get("target", "target")
        metric_row([
            ("Model", meta["name"]),
            ("R²", f"{bundle.metrics.get('r2', float('nan')):.4f}"),
            ("MAE", f"{bundle.metrics.get('mae', float('nan')):.4f}"),
            ("RMSE", f"{bundle.metrics.get('rmse', float('nan')):.4f}"),
            ("Mean residual (bias)", f"{float(np.mean(y_true - y_pred)):+.4f}"),
        ])
        c1, c2 = st.columns(2)
        with c1:
            render_chart(
                scatter_actual_predicted(
                    y_true, y_pred, f"{meta['name']}: actual vs predicted ({target})",
                ),
                key="ens_comp_avp",
            )
        with c2:
            render_chart(
                residual_plot(y_true, y_pred, f"{meta['name']}: residuals vs predicted ({target})"),
                key="ens_comp_resid",
            )
        c3, _ = st.columns([1, 1])
        with c3:
            render_chart(
                residual_histogram(y_true, y_pred, f"{meta['name']}: test residual distribution"),
                key="ens_comp_res_hist",
            )
        st.caption("Points should hug the diagonal in actual-vs-predicted, residuals should scatter "
                   "around zero without a pattern, and the residual histogram should be roughly centred "
                   "on zero. A slope pattern or funnel suggests bias or heteroscedasticity.")


def _roc_pr_curves(bundle) -> dict | None:
    proba = bundle.proba_test
    if proba is None:
        return None
    y = np.asarray(bundle.y_test).astype(int)
    proba = np.asarray(proba, dtype=float)
    n_classes = proba.shape[1]
    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y, proba[:, 1])
        precision, recall, _ = precision_recall_curve(y, proba[:, 1])
        return {
            "fpr": fpr, "tpr": tpr, "auc": float(auc(fpr, tpr)),
            "recall": recall, "precision": precision,
            "ap": float(average_precision_score(y, proba[:, 1])),
            "macro": False, "base": float(np.mean(y == 1)),
        }
    grid = np.linspace(0.0, 1.0, 101)
    tprs, roc_aucs, precisions, aps = [], [], [], []
    for k in range(n_classes):
        y_bin = (y == k).astype(int)
        if y_bin.min() == y_bin.max():
            continue
        fpr, tpr, _ = roc_curve(y_bin, proba[:, k])
        tprs.append(np.interp(grid, fpr, tpr))
        roc_aucs.append(auc(fpr, tpr))
        precision, recall, _ = precision_recall_curve(y_bin, proba[:, k])
        order = np.argsort(recall)
        precisions.append(np.interp(grid, recall[order], precision[order]))
        aps.append(average_precision_score(y_bin, proba[:, k]))
    if not roc_aucs:
        return None
    return {
        "fpr": grid, "tpr": np.mean(tprs, axis=0), "auc": float(np.mean(roc_aucs)),
        "recall": grid, "precision": np.mean(precisions, axis=0),
        "ap": float(np.mean(aps)), "macro": True, "base": 1.0 / n_classes,
    }


def _roc_tab(res: dict) -> None:
    if res["task"] != "Classification":
        st.info("ROC and precision-recall curves are only available for classification tasks.")
        return
    curves, rows = {}, []
    for label, bundle in res["bundles"].items():
        c = _roc_pr_curves(bundle)
        if c is None:
            rows.append({"Model": res["info"][label]["name"], "AUC": np.nan, "AP": np.nan,
                         "Curve": "no predicted probabilities available"})
            continue
        curves[label] = c
        rows.append({
            "Model": res["info"][label]["name"], "AUC": c["auc"], "AP": c["ap"],
            "Curve": "macro one-vs-rest (interpolated)" if c["macro"] else "positive class",
        })
    show_dataframe(pd.DataFrame(rows).round(4))
    if not curves:
        st.info("None of the selected models expose predicted class probabilities, so ROC/PR curves cannot "
                "be drawn. Metrics that do not need probabilities are still shown in the leaderboard.")
        return
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC curve", "Precision-Recall curve"))
    first = next(iter(curves.values()))
    for i, (label, c) in enumerate(curves.items()):
        name = res["info"][label]["name"] + (" (macro OvR)" if c["macro"] else "")
        color = plots.PALETTE[i % len(plots.PALETTE)]
        fig.add_trace(
            go.Scatter(x=c["fpr"], y=c["tpr"], mode="lines", name=f"{name} · AUC {c['auc']:.3f}",
                       line=dict(color=color, width=2.6), legendgroup=label,
                       hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra>" + name + "</extra>"),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=c["recall"], y=c["precision"], mode="lines",
                       name=f"{name} · AP {c['ap']:.3f}", line=dict(color=color, width=2.6, dash="dot"),
                       legendgroup=label, showlegend=False,
                       hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}<extra>" + name + "</extra>"),
            row=1, col=2,
        )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (AUC 0.5)",
                   line=dict(color="#94a3b8", dash="dash", width=1.5), showlegend=False),
        row=1, col=1,
    )
    fig.add_hline(y=first["base"], line_dash="dash", line_color="#94a3b8", row=1, col=2,
                  annotation_text=f"baseline {first['base']:.2f}", annotation_position="bottom right")
    fig.update_xaxes(title_text="False positive rate (1 - specificity)", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="True positive rate (recall)", range=[0, 1.02], row=1, col=1)
    fig.update_xaxes(title_text="Recall", range=[0, 1], row=1, col=2)
    fig.update_yaxes(title_text="Precision", range=[0, 1.02], row=1, col=2)
    fig.update_layout(
        height=540, margin=dict(t=85, b=110, l=55, r=25),
        legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
    )
    render_chart(fig, key="ens_comp_roc_pr")
    st.caption("Binary tasks use the positive class (class 1) probability; multiclass tasks show the "
               "macro average of one-vs-rest curves (interpolated on a fixed grid). AUC = area under the "
               "ROC curve; AP = average precision (area under the precision-recall curve). The dashed "
               "horizontal line is the positive-class prevalence, the no-skill PR baseline.")


def _learning_curve_tab(res: dict) -> None:
    labels = list(res["bundles"].keys())
    defaults = labels[:3]
    selected = p_multiselect(
        "Models for learning curves", labels, key="ens_comp_lc_models", default=defaults,
        help="Each selected model is refitted on increasing subsets (20%, 40%, ... 100%) of the same "
             "training split and scored on the untouched shared test split.",
    )
    show_train = p_checkbox("Also show training-subset score curves (dashed)",
                            key="ens_comp_lc_show_train", default=False)
    if not selected:
        st.info("Select at least one model.")
        return
    cache_key = "ens_comp_lc_" + analysis.ensemble_signature(
        res["bundles"][labels[0]].extras["split"], "lc|" + "|".join(selected)
    )
    st.caption("Learning curves re-fit models several times, so they are computed only when requested.")
    if st.button("Compute learning curves", key="ens_comp_lc_run", type="primary"):
        split = res["bundles"][labels[0]].extras["split"]
        task = res["task"]
        curves, failures = {}, []
        with st.spinner("Refitting selected models on increasing training subsets ..."):
            for label in selected:
                meta = res["info"][label]
                try:
                    if meta["kind"] == "single":
                        template = analysis.build_single_estimator(
                            meta["key"], task, int(split.get("random_state", 42))
                        )
                    else:
                        template = analysis.build_unfitted(
                            meta["key"], task, default_params(meta["key"], task), split
                        )
                    out = analysis.learning_curve_for_template(template, split, n_points=5)
                    curves[label] = out["df"]
                except MissingDependencyError as exc:
                    failures.append(f"{meta['name']}: {exc} Install with `{exc.install}`.")
                except Exception as exc:
                    failures.append(f"{meta['name']}: {exc}")
        st.session_state[cache_key] = {"curves": curves, "failures": failures, "metric": out_metric(task)}
    cached = st.session_state.get(cache_key)
    if cached is None:
        return
    for msg in cached.get("failures", []):
        st.warning(msg + " This model was excluded from the learning-curve plot.")
    curves = cached.get("curves", {})
    if not curves:
        st.error("No learning curve could be computed for the selected models.")
        return
    metric_label = cached["metric"]
    fig = go.Figure()
    for i, (label, df_c) in enumerate(curves.items()):
        name = res["info"][label]["name"]
        color = plots.PALETTE[i % len(plots.PALETTE)]
        fig.add_trace(
            go.Scatter(x=df_c["Training rows"], y=df_c["Test score"], mode="lines+markers",
                       name=f"{name} · test", line=dict(color=color, width=3),
                       marker=dict(size=6))
        )
        if show_train:
            fig.add_trace(
                go.Scatter(x=df_c["Training rows"], y=df_c["Train score"], mode="lines+markers",
                           name=f"{name} · train", line=dict(color=color, width=2, dash="dash"),
                           marker=dict(size=4, symbol="circle-open"), opacity=0.75, showlegend=False)
            )
    fig.update_layout(
        title=f"Learning curves on the shared split (metric: {metric_label})",
        xaxis_title="Training rows used (subset of the shared training split)",
        yaxis_title=metric_label, height=470,
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
        margin=dict(t=65, b=95),
    )
    render_chart(fig, key="ens_comp_lc_plot")
    rows = []
    for label, df_c in curves.items():
        part = df_c.copy()
        part.insert(0, "Model", res["info"][label]["name"])
        rows.append(part)
    if rows:
        combined = pd.concat(rows, ignore_index=True)
        show_dataframe(combined.round(4))
    st.caption("A test curve that is still rising at the full training size suggests that more data "
               "would help. A large gap between train (dashed, if enabled) and test curves signals high "
               "variance/overfitting; both curves low signals high bias. Subsets are drawn with the same "
               "random state and stratified for classification; the test split never changes.")


def out_metric(task: str) -> str:
    return "Accuracy" if task == "Classification" else "R²"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def render() -> None:
    page_header(
        "Ensemble Comparison",
        "Put every ensemble family beside each other and beside standalone single-model baselines on "
        "one shared split. Compare task-relevant metrics, timing, complexity, whether ensembles beat "
        "their individual base learners, confusion matrices and reports, ROC/PR, residuals, and "
        "learning curves.",
    )
    bundle_in = dataset_bar(
        "ens_comp", task=None,
        caption="Every model below receives this exact same dataset, feature set, train/test split and "
                "preprocessing.",
    )
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    task = split["task"]
    cls = task == "Classification"
    suffix = task[:3]
    if cls and len(split["classes"]) < 2:
        st.warning("Classification comparison needs at least two classes.")
        return
    options, lookup = _model_options(task)
    defaults = _default_selection(task, options, lookup)

    section(
        "Choose models",
        "Ensembles from all five families are available alongside standalone single-model baselines. "
        "Comparison runs use each technique's default hyperparameters on the shared split.",
    )
    with st.container(border=True):
        selected = p_multiselect(
            "Models to compare", options, key=f"ens_comp_models_{suffix}", default=defaults,
            help="Every selected model is trained from scratch on the shared training split. Adding "
                 "many heavy ensembles (multi-level stacking, Super Learner, neural ensembles) increases "
                 "training time.",
        )
        if selected:
            n_ens = sum(1 for s in selected if lookup[s]["kind"] == "ensemble")
            n_single = len(selected) - n_ens
            st.caption(f"Selected: {len(selected)} model(s) — {n_ens} ensemble(s), {n_single} standalone "
                       f"single-model baseline(s). Shared split: {len(split['y_train']):,} training rows, "
                       f"{len(split['y_test']):,} test rows, scaling = {split.get('scaling', 'none')}.")
        else:
            st.warning("Select at least one model.")
            return
        st.caption("LightGBM and CatBoost appear in the list even when their optional libraries are not "
                   "installed; if selected they are reported as missing with an install command and the "
                   "rest of the comparison continues. No library is silently substituted.")

    st.caption("Tip: tune a technique's hyperparameters and explore its mechanism on its dedicated page. "
               "This dashboard intentionally fixes every model to its documented default so the "
               "comparison reflects the algorithms rather than per-model tuning.")
    clicked = bool(training_panel(
        "ens_comp_train", "Train & compare selected models",
        note="All models are trained sequentially on the shared split; metrics and charts below are "
             "recomputed from those fitted models only.",
    ))

    data_hash = analysis.split_hash(split)
    current_sig = analysis.ensemble_signature(split, "compare|" + "|".join(sorted(selected)))
    res = st.session_state.get("ens_comparison_results")
    need = (clicked or res is None or res.get("data_hash") != data_hash or res.get("task") != task)
    if need:
        with st.spinner(f"Training {len(selected)} model(s) on {len(split['y_train']):,} training rows ..."):
            res = _run_comparison(split, selected, lookup)
        st.session_state["ens_comparison_results"] = res
    elif res.get("signature") != current_sig:
        st.info("The model selection above has changed since the results below were trained. Click "
                "**Train & compare selected models** to refresh; until then the tables and charts "
                "describe the previously trained selection.")

    failures = res.get("failures", [])
    if failures:
        st.warning(f"{len(failures)} selected model(s) could not be trained and are excluded from the "
                   "comparison:")
        fail_df = pd.DataFrame(failures)[["Model", "Kind", "Error", "Install command"]]
        show_dataframe(fail_df)
        for item in failures:
            if item.get("missing_library"):
                st.error(
                    f"**{item['Model']}** needs the optional library `{item['missing_library']}`, which "
                    f"is not installed. Install it with:\n\n```bash\n{item['Install command']}\n```\n\n"
                    "Nothing was substituted for it."
                )

    if not res.get("bundles"):
        st.error("No selected model could be trained. Review the errors above." if failures
                 else "No model was trained.")
        return

    views = res["bundles"]
    first_bundle = next(iter(views.values()))
    # All bundles share the same split object and therefore the same test rows.
    section(
        "Comparison results",
        f"{len(views)} trained model(s) evaluated on the same {len(first_bundle.y_test)} test rows "
        f"({first_bundle.n_features} features; target: {first_bundle.extras.get('target', 'target')}).",
    )

    def tab_leaderboard():
        _leaderboard_tab(res)

    def tab_timing():
        _timing_tab(res)

    def tab_diag():
        _diagnostics_tab(res)

    def tab_roc():
        _roc_tab(res)

    def tab_lc():
        _learning_curve_tab(res)

    if cls:
        tab_specs = [
            ("Leaderboard & ensemble gain", tab_leaderboard),
            ("Timing & complexity", tab_timing),
            ("Confusion matrices & reports", tab_diag),
            ("ROC & PR curves", tab_roc),
            ("Learning curves", tab_lc),
        ]
    else:
        tab_specs = [
            ("Leaderboard & ensemble gain", tab_leaderboard),
            ("Timing & complexity", tab_timing),
            ("Actual vs predicted & residuals", tab_diag),
            ("Learning curves", tab_lc),
        ]
    tabs = st.tabs([label for label, _ in tab_specs])
    for tab, (_, fn) in zip(tabs, tab_specs):
        with tab:
            fn()

    if failures:
        st.caption("Failed models are listed above and excluded; all displayed numbers and charts come "
                   "from the successfully trained models.")
    concept_reference(["Bias-variance trade-off", "Single model vs Ensemble", "Ensemble learning",
                       "Voting vs Stacking vs Blending", "Class imbalance"])
    optional_libraries_expander()
