"""Shared Streamlit building blocks for the Ensemble Learning pages.

Only presentation/coordination lives here.  Algorithms are built in
``algorithms``, computed in ``analysis`` and drawn in ``plots``; this module
wires those pieces into reusable tabs (member comparison, mechanism views,
learning curves, explanations) so the six pages stay short and consistent.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from utils import visualization_2d as v2
from utils.ensemble import analysis, plots
from utils.ensemble.algorithms import (
    INSTALL_HINTS,
    MissingDependencyError,
    TECHNIQUES,
    implementation_note,
    optional_dependency_status,
)
from utils.ensemble.explanations import (
    COMPARISONS,
    CONCEPTS,
    explanation_for,
    explanation_markdown,
)
from utils.state_manager import p_radio, p_selectbox
from utils.studio import (
    Predictor,
    diagnostic_confusion,
    diagnostic_importance,
    diagnostic_roc_pr,
    fit_model,
    residual_histogram,
    residual_plot,
    scatter_actual_predicted,
)
from utils.ui import callout, metric_row, render_chart, show_dataframe


# ---------------------------------------------------------------------------
# Training and dependency feedback
# ---------------------------------------------------------------------------

def dependency_notice(exc_or_library) -> None:
    if isinstance(exc_or_library, MissingDependencyError):
        lib, hint, detail = exc_or_library.library, exc_or_library.install, str(exc_or_library)
    else:
        lib = str(exc_or_library)
        hint = INSTALL_HINTS.get(lib, f"pip install {lib}")
        detail = (f"The optional library '{lib}' is required for this technique but is not installed "
                  f"in the current environment.")
    st.error(
        f"{detail}\n\nInstall it with:\n\n```bash\n{hint}\n```\n\n"
        "Nothing was substituted or silently simplified. After installing, restart the app and retrain."
    )


def optional_libraries_expander() -> None:
    status = optional_dependency_status()
    with st.expander("Optional library status", expanded=False):
        rows = []
        for lib, hint in INSTALL_HINTS.items():
            ver = status.get(lib)
            rows.append({
                "Library": lib,
                "Installed version": ver if ver else "not installed",
                "Install command": hint,
                "Used by": {
                    "xgboost": "XGBoost",
                    "lightgbm": "LightGBM",
                    "catboost": "CatBoost",
                    "imblearn": "Balanced RF, EasyEnsemble, RUSBoost (educational fallbacks if absent)",
                }[lib],
            })
        show_dataframe(pd.DataFrame(rows))
        st.caption("Missing optional libraries raise an explicit message with install instructions. "
                   "Balanced RF / EasyEnsemble / RUSBoost use dedicated imbalanced-learn implementations "
                   "when available and clearly-labelled educational fallbacks otherwise.")


def train_with_feedback(
    prefix: str,
    key: str,
    params: dict,
    split: dict,
    *,
    clicked: bool = False,
    name: Optional[str] = None,
    extras: Optional[dict] = None,
    hyper: Optional[str] = None,
    spinner: Optional[str] = None,
):
    """Fit when needed (new content/params or button click) and report failures."""
    full_sig = analysis.cache_signature(key, params, split, hyper)
    bundle = st.session_state.get(f"{prefix}_bundle")
    if not clicked and bundle is not None and bundle.extras.get("ensemble_signature") == full_sig:
        return bundle
    try:
        with st.spinner(spinner or "Training ensemble on the active dataset ..."):
            bundle = analysis.train_ensemble(
                prefix, key, params, split, name=name, extras=extras, hyper=hyper
            )
        # Cache the freshly trained bundle so unrelated reruns (tab switches,
        # widget interactions) reuse it instead of refitting every time.
        st.session_state[f"{prefix}_bundle"] = bundle
        return bundle
    except MissingDependencyError as exc:
        dependency_notice(exc)
        return None
    except Exception as exc:
        st.error(f"Training failed: {exc}")
        return None


# ---------------------------------------------------------------------------
# Educational content
# ---------------------------------------------------------------------------

def explain_technique(key: str, expanded: bool = False) -> None:
    e = explanation_for(key)
    from utils.ui import explanation
    explanation(explanation_markdown(key), title=f"Mathematical reference — {e['title']}", expanded=expanded)


def technique_intuition(key: str) -> None:
    e = explanation_for(key)
    callout(f"**{e['title']}.** {e['what']}", "info")


def concept_reference(keys: Optional[Sequence[str]] = None) -> None:
    with st.expander("Concept glossary & comparison tables", expanded=False):
        st.markdown("#### Comparison tables")
        for title, body in COMPARISONS.items():
            st.markdown(f"**{title}**\n{body}")
        st.markdown("#### Glossary")
        use = list(keys) if keys is not None else list(CONCEPTS)
        for k in use:
            if k in CONCEPTS:
                st.markdown(f"**{k}.** {CONCEPTS[k]}")


# ---------------------------------------------------------------------------
# Learning curve (button-gated: ensembles are expensive to refit)
# ---------------------------------------------------------------------------

def learning_curve_panel(bundle, key_prefix: str, n_points: int = 5) -> None:
    split = bundle.extras.get("split")
    tech = bundle.extras.get("technique")
    if split is None or tech is None:
        st.info("Learning curve needs the shared split and technique metadata.")
        return
    cache_key = f"ens_lc_{bundle.extras.get('ensemble_signature', bundle.signature)}_{tech}_{n_points}"
    st.caption(
        "A learning curve re-fits the model on increasing subsets of the training split and scores it on "
        "the growing training subset and on the untouched test split. It is computed only when requested "
        "because ensembles can be expensive to refit several times."
    )
    if st.button("Compute learning curve", key=f"{key_prefix}_lc_run"):
        try:
            with st.spinner("Refitting the model on increasing training subsets ..."):
                if bundle.extras.get("single"):
                    template = analysis.build_single_estimator(
                        tech, split["task"], int(split.get("random_state", 42))
                    )
                    res = analysis.learning_curve_for_template(template, split, n_points=n_points)
                    res["key"] = tech
                else:
                    res = analysis.learning_curve_data(
                        tech, bundle.extras.get("params", {}), split, n_points=n_points
                    )
            st.session_state[cache_key] = res
        except MissingDependencyError as exc:
            dependency_notice(exc)
            return
        except Exception as exc:
            st.error(f"Learning curve could not be computed: {exc}")
            return
    res = st.session_state.get(cache_key)
    if res is None:
        return
    df = res["df"]
    render_chart(plots.learning_curve_figure(df, res["metric"]), key=f"{key_prefix}_lc_fig")
    show_dataframe(df.round(4))
    st.caption(
        "A large gap between the training curve and the test curve means high variance (overfitting); "
        "both curves low means high bias (underfitting). A test curve still rising at the full training "
        "size suggests that more data would help."
    )


# ---------------------------------------------------------------------------
# Member vs ensemble analysis
# ---------------------------------------------------------------------------

def _cached_member_perf(bundle, key_prefix: str) -> pd.DataFrame:
    cache_key = f"ens_member_perf_{key_prefix}_{bundle.extras.get('ensemble_signature', bundle.signature)}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = analysis.member_performance(bundle)
    return st.session_state[cache_key]


def member_table_panel(bundle, key_prefix: str) -> None:
    perf = _cached_member_perf(bundle, key_prefix)
    if perf.empty:
        st.info(
            "This technique does not expose individually applicable base members "
            "(for example boosting trees fit residuals, and Rotation Forest members need their own "
            "rotations). Use the dedicated progression or mechanism tabs on this page."
        )
        return
    task = bundle.task
    metric_label = analysis.primary_metric_name(task)
    ens_score = analysis.primary_metric(bundle.metrics, task)
    individual = perf.dropna(subset=["Test score"]).sort_values("Test score", ascending=False)
    n_better = int((individual["Test score"] > ens_score + 1e-12).sum())
    best = individual.iloc[0] if len(individual) else None
    metric_row([
        ("Ensemble test " + metric_label, f"{ens_score:.4f}"),
        ("Best single member", f"{best['Test score']:.4f}" if best is not None else "-"),
        ("Members evaluated", str(len(individual))),
        ("Members beating ensemble", f"{n_better} / {len(individual)}" if len(individual) else "-"),
    ])
    if best is not None:
        if ens_score >= float(best["Test score"]):
            st.success(
                f"The ensemble ({ens_score:.4f}) beats the best single exposed member "
                f"({best['Member']}, {float(best['Test score']):.4f}) on the shared test split."
            )
        else:
            st.warning(
                f"On this split the best single member ({best['Member']}, {float(best['Test score']):.4f}) "
                f"edges out the ensemble ({ens_score:.4f}). This can happen with noisy small test sets "
                "or weak/highly correlated base learners."
            )
    show_n = min(len(perf), 30)
    fig = plots.horizontal_scores_figure(
        perf["Member"].iloc[:show_n], perf["Test score"].iloc[:show_n],
        title=f"Per-member test {metric_label} (first {show_n} of {len(perf)})",
        x_title=f"Test {metric_label}", vline=ens_score, vline_text=f"Ensemble = {ens_score:.4f}",
    )
    render_chart(fig, key=f"{key_prefix}_member_bar")
    cols_to_show = [c for c in ["Member", "Train score", "Test score", "Note"] if c in perf.columns]
    show_dataframe(perf[cols_to_show].round(4))
    st.caption(
        "Each member is scored individually on the same scaled test split. For bagging/forests the "
        "ensemble aggregates all members so it usually beats the average member; stacking/blending "
        "combine members through a meta-model, so a single strong member can occasionally win."
    )
    with st.expander("Row-level predictions: actual, top members and ensemble", expanded=False):
        pred_df = analysis.member_prediction_table(bundle, max_rows=20)
        show_dataframe(pred_df.round(4))
        st.caption("First 20 test rows. Members are the highest-scoring exposed base models.")


def _grid_members(bundle, key_prefix: str, max_members: int = 4):
    perf = _cached_member_perf(bundle, key_prefix)
    members = dict(analysis.member_estimators(bundle.estimator))
    if not members:
        return []
    if not perf.empty and "Test score" in perf.columns:
        ordered = perf.dropna(subset=["Test score"]).sort_values("Test score", ascending=False)["Member"].tolist()
    else:
        ordered = list(members)
    chosen = [n for n in ordered if n in members][:max_members]
    return [(n, members[n]) for n in chosen]


def member_boundaries_panel(bundle, key_prefix: str) -> None:
    split = bundle.extras["split"]
    fn = bundle.feature_names
    task = bundle.task
    chosen = _grid_members(bundle, key_prefix, max_members=4)
    if not chosen:
        st.info("No individually applicable base members are exposed for this technique.")
        return
    if task == "Classification":
        if len(fn) < 2:
            st.info("Decision-region comparison needs at least two features.")
            return
        c1, c2, c3 = st.columns(3)
        with c1:
            xn = p_selectbox("X-axis feature", fn, key=f"{key_prefix}_mb_x", default=fn[0])
        with c2:
            yn = p_selectbox("Y-axis feature", fn, key=f"{key_prefix}_mb_y", default=fn[1])
        with c3:
            view = p_radio("Surface", ["Decision regions", "Probability of last class"],
                           key=f"{key_prefix}_mb_mode", default="Decision regions", horizontal=True)
        x_idx, y_idx = fn.index(xn), fn.index(yn)
        scaler = split.get("scaler")
        n_classes = len(bundle.class_names)
        class_names = [str(c) for c in bundle.class_names]
        mode = "regions" if view.startswith("Decision") else "probability"
        panels = []
        for name, m in chosen:
            panels.append((name, m, Predictor(m, scaler, task="Classification", n_classes=n_classes)))
        panels.append(("ENSEMBLE", bundle.estimator, bundle.predictor))
        cols = st.columns(2)
        for i, (name, m, pred) in enumerate(panels):
            with cols[i % 2]:
                if mode == "probability" and not hasattr(m, "predict_proba"):
                    st.info(f"{name} does not expose probabilities.")
                    continue
                fig = v2.decision_slice_2d(
                    pred.predict, bundle.X_train, bundle.y_train, bundle.X_test, bundle.y_test,
                    x_idx=x_idx, y_idx=y_idx, feature_names=fn, class_names=class_names, mode=mode,
                    proba_fn=pred.predict_proba if mode == "probability" else None,
                    proba_class=n_classes - 1, n_grid=65, point_size=6, opacity=0.42,
                    point_opacity=0.85, colorscale="Viridis", show_contours=True,
                    title=f"{name} · {fn[x_idx]} vs {fn[y_idx]}", height=430,
                )
                render_chart(fig, key=f"{key_prefix}_mb_fig_{i}")
        st.caption("The first panels are the best-scoring individual base members; the last is the full "
                   "ensemble (or meta-model). Other features are held at their training median. "
                   "Averaging/combining different boundaries produces the smoother ensemble boundary.")
    else:
        c1, c2 = st.columns([1.3, 1])
        with c1:
            xn = p_selectbox("Feature to sweep", fn, key=f"{key_prefix}_mb_fx", default=fn[0])
        with c2:
            mode = p_radio("View", ["Sweep members + ensemble", "Ensemble only"],
                           key=f"{key_prefix}_mb_rmode", default="Sweep members + ensemble", horizontal=True)
        x_idx = fn.index(xn)
        scaler = split.get("scaler")
        xs, member_lines, ens_lines = analysis.regression_member_curves(
            chosen, bundle.predictor.predict, bundle.X_train, bundle.X_test, bundle.y_test,
            fn, scaler, x_idx, n_grid=80,
        )
        series = {} if mode == "Ensemble only" else dict(member_lines)
        series.update(ens_lines)
        fig = v2.curve_figure(
            series, title=f"Regression response along {xn} (other features at training median) · "
                          f"target: {bundle.extras.get('target', 'target')}",
            x_title=xn, y_title=str(bundle.extras.get("target", "target")), height=430,
            x_values=xs,
        )
        render_chart(fig, key=f"{key_prefix}_mb_reg_curve")
        st.caption("Each line is a real model evaluated on a 1-D grid while all other features stay at "
                   "their training median. Averaging members smooths the individual wiggles.")


def diversity_panel(bundle, key_prefix: str) -> None:
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    cache_key = f"ens_div_{key_prefix}_{bundle.extras.get('ensemble_signature', bundle.signature)}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = analysis.tree_diversity_data(
            bundle.estimator, Xte, bundle.y_test, bundle.task, max_trees=40
        )
    div = st.session_state[cache_key]
    if div is None:
        st.info("Diversity analysis needs at least two individually applicable members.")
        return
    n = len(div["names"])
    metric_label = analysis.primary_metric_name(bundle.task)
    ens_score = analysis.primary_metric(bundle.metrics, bundle.task)
    off_diag = div["matrix"][~np.eye(n, dtype=bool)] if n > 1 else np.array([0.0])
    if div["kind"] == "classification":
        metric_row([
            ("Members compared", str(n)),
            ("Mean pairwise disagreement", f"{float(np.mean(off_diag)):.3f}"),
            ("Mean member test accuracy", f"{float(np.mean(div['scores'])):.4f}"),
            ("Ensemble test accuracy", f"{ens_score:.4f}"),
        ])
    else:
        metric_row([
            ("Members compared", str(n)),
            ("Mean pairwise correlation", f"{float(np.mean(off_diag)):.3f}"),
            ("Mean member test R²", f"{float(np.mean(div['scores'])):.4f}"),
            ("Ensemble test R²", f"{ens_score:.4f}"),
        ])
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig = plots.heatmap_figure(
            div["matrix"], div["names"], div["names"],
            title=div["matrix_label"] + " (first 40 members, test split)",
            colorbar_title=div["matrix_label"], colorscale="Viridis", height=480,
        )
        render_chart(fig, key=f"{key_prefix}_div_heat")
    with c2:
        fig = plots.horizontal_scores_figure(
            div["names"], div["scores"], title=f"Member test {metric_label}", x_title=metric_label,
            vline=ens_score, vline_text=f"Ensemble = {ens_score:.4f}", height=480,
        )
        render_chart(fig, key=f"{key_prefix}_div_scores")
    st.caption(
        "Diversity matters because the variance of an average is ρσ² + (1-ρ)σ²/B: more disagreement "
        "(lower correlation ρ for regression, higher disagreement for classification) lets the same "
        "number of members remove more variance. Members that always agree add cost but little benefit."
    )


def selection_panel(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    split = bundle.extras["split"]
    n_rows = len(bundle.y_train)
    data = analysis.selection_data(est, n_rows, max_trees=30)
    oob = analysis.oob_score(est)
    metric_row([
        ("Members inspected", str(data.get("n_trees_available") or 0)),
        ("Training rows", str(n_rows)),
        ("Out-of-bag score", f"{oob:.4f}" if oob is not None else "not computed"),
        ("Estimator", type(est).__name__),
    ])
    shown = False
    counts = data.get("sample_counts")
    if counts is not None and counts.size:
        z = counts.T
        if z.shape[0] > 80:
            idx = np.linspace(0, z.shape[0] - 1, 80).astype(int)
            z = z[idx]
        fig = plots.heatmap_figure(
            z, [f"member {i + 1}" for i in range(z.shape[1])],
            [f"train row {i + 1}" for i in range(z.shape[0])],
            title="Bootstrap membership: how many times each member's sample contains each training row",
            colorbar_title="Times drawn", colorscale="Blues", height=480,
            x_title="Ensemble member", y_title="Training row",
        )
        render_chart(fig, key=f"{key_prefix}_sel_rows")
        st.caption("Each column is one member. A count of 0 means that row is out-of-bag (not used) for "
                   "that member; counts above 1 are duplicate draws. With replacement, about 63.2% of rows "
                   "appear at least once per column.")
        shown = True
    else:
        st.caption("This estimator does not expose per-member row samples (for example mostly-subsampled "
                   "or deterministic boosting).")
    feats = data.get("feature_matrix")
    if feats is not None and feats.size:
        d = feats.shape[1]
        names = bundle.feature_names[:d] if d <= len(bundle.feature_names) else [f"f{j}" for j in range(d)]
        fig = plots.heatmap_figure(
            feats.astype(int), names, [f"member {i + 1}" for i in range(feats.shape[0])],
            title="Feature subsets seen by each member (1 = feature available to that member)",
            colorbar_title="Selected", colorscale="Greens", height=max(320, 26 * feats.shape[0] + 150),
            x_title="Feature", y_title="Ensemble member", zmin=0, zmax=1,
        )
        render_chart(fig, key=f"{key_prefix}_sel_cols")
        st.caption("For Random Forest only per-tree feature importances are exposed (feature selection "
                   "happens at each split); the **Feature importance** tab shows which features each tree "
                   "actually relies on.")
        shown = True
    if not shown:
        st.caption("No row/feature selection details are exposed by this estimator in this environment.")


# ---------------------------------------------------------------------------
# Boosting: staged progress, pseudo-residuals, AdaBoost reweighting
# ---------------------------------------------------------------------------

def boosting_progress_panel(bundle, key_prefix: str) -> None:
    cache_key = f"ens_prog_{key_prefix}_{bundle.extras.get('ensemble_signature', bundle.signature)}"
    if cache_key not in st.session_state:
        with st.spinner("Replaying boosting rounds ..."):
            st.session_state[cache_key] = analysis.boosting_progress(bundle)
    prog = st.session_state.get(cache_key)
    if not prog:
        st.info("Boosting progression is not available for this estimator.")
        return
    if prog.get("error"):
        st.info(prog["error"] + " You can still inspect the final model and residuals.")
        return
    df = prog["df"]
    total = int(prog["total_rounds"])
    task = bundle.task
    primary = "Accuracy" if task == "Classification" else "R²"
    loss = "Log-loss" if task == "Classification" else "RMSE"
    cols_primary = [f"Train {primary}", f"Test {primary}"]
    cols_loss = [f"Train {loss}", f"Test {loss}"]
    c1, c2 = st.columns(2)
    with c1:
        render_chart(
            plots.staged_curves_figure(df, cols_primary,
                                       f"{primary} while trees are added sequentially", primary),
            key=f"{key_prefix}_prog_primary",
        )
    with c2:
        render_chart(
            plots.staged_curves_figure(df, cols_loss,
                                       f"{loss} while trees are added sequentially", loss),
            key=f"{key_prefix}_prog_loss",
        )
    show_dataframe(df.round(4))
    st.caption("Each point re-evaluates the **same trained ensemble** using only its first k boosting "
               "rounds. The gap between train and test curves reveals when adding rounds starts to "
               "overfit; the loss curve is often more sensitive than accuracy/R².")

    if total > 1:
        k = st.slider("Inspect the ensemble after k rounds", 1, total, value=total,
                      key=f"{key_prefix}_prog_k", step=1)
    else:
        k = total
    st.markdown(f"**Mechanism view at round k = {k} / {total}**")
    try:
        stage_predict = analysis.boosting_stage_predict_raw(
            bundle.estimator, bundle.extras["split"].get("scaler"), task, k,
            len(bundle.class_names) if task == "Classification" else None,
        )
    except Exception:
        stage_predict = None
    fn = bundle.feature_names
    if task == "Classification" and len(fn) >= 2 and stage_predict is not None:
        c1, c2 = st.columns(2)
        with c1:
            xn = p_selectbox("X-axis feature", fn, key=f"{key_prefix}_prog_x", default=fn[0])
        with c2:
            yn = p_selectbox("Y-axis feature", fn, key=f"{key_prefix}_prog_y", default=fn[1])
        x_idx, y_idx = fn.index(xn), fn.index(yn)
        fig = v2.decision_slice_2d(
            stage_predict, bundle.X_train[:0], bundle.y_train[:0], bundle.X_test, bundle.y_test,
            x_idx=x_idx, y_idx=y_idx, feature_names=fn,
            class_names=[str(c) for c in bundle.class_names], mode="regions",
            n_grid=70, point_size=6, opacity=0.42, point_opacity=0.9, colorscale="Viridis",
            title=f"Decision regions after {k} of {total} rounds", height=440,
        )
        render_chart(fig, key=f"{key_prefix}_prog_boundary")
        st.caption("Decision regions of the partial ensemble (first k rounds). Early rounds capture the "
                   "coarse structure; later rounds carve out finer regions for hard examples.")
    elif task == "Regression" and stage_predict is not None:
        Xte_raw = bundle.X_test
        y_stage = np.asarray(stage_predict(Xte_raw), dtype=float).ravel()
        c1, c2 = st.columns(2)
        with c1:
            render_chart(scatter_actual_predicted(bundle.y_test, y_stage,
                                                  f"Test actual vs prediction after {k} rounds"),
                         key=f"{key_prefix}_prog_avp")
        with c2:
            render_chart(residual_plot(bundle.y_test, y_stage, f"Test residuals after {k} rounds"),
                         key=f"{key_prefix}_prog_resid")
    pseudo = analysis.pseudo_residuals_at_round(bundle, k)
    if pseudo is not None and not pseudo.empty:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig = go.Figure()
            for i, (split_name, color) in enumerate((("Train", plots.PALETTE[0]), ("Test", plots.PALETTE[1]))):
                sub = pseudo[pseudo["Split"] == split_name]
                fig.add_trace(go.Histogram(x=sub["Residual / pseudo-residual"], name=split_name,
                                           opacity=0.65, marker_color=color, nbinsx=28))
            fig.update_layout(title=f"Residual / pseudo-residual distribution after {k} rounds "
                                    "(actual − current prediction; classification uses 1 − p_true)",
                              xaxis_title="Residual / pseudo-residual", yaxis_title="Count",
                              barmode="overlay", height=400)
            render_chart(fig, key=f"{key_prefix}_prog_pseudo_hist")
        with c2:
            sub = pseudo[pseudo["Split"] == "Test"].head(12)
            show_dataframe(sub.round(4))
        st.caption("The next tree will be fitted to these pseudo-residuals (or, for AdaBoost, rows with "
                   "large errors receive more weight). As rounds proceed the training residuals shrink; "
                   "if test residuals stop shrinking, additional rounds are not helping.")
    st.caption(f"Final model uses {total} rounds. See the feature-importance diagnostics for what the "
               "ensemble learned overall.")


def adaboost_panel(bundle, key_prefix: str) -> None:
    data = analysis.adaboost_data(bundle)
    if data is None:
        st.info("AdaBoost reweighting diagnostics are only available for AdaBoost models.")
        return
    metric_row([
        ("Rounds stored", str(data["rounds"])),
        ("Mean learner weight", f"{float(np.mean(data['alphas'])):.4f}" if data["rounds"] else "-"),
        ("First / last training error", f"{data['errors'][0]:.4f} / {data['errors'][-1]:.4f}"
         if data["rounds"] and np.isfinite(data["errors"][-1]) else "-"),
        ("Task", bundle.task),
    ])
    if data["rounds"]:
        render_chart(plots.adaboost_weight_figure(data["alphas"], data["errors"]),
                     key=f"{key_prefix}_ada_weights")
        st.caption("High-error weak learners receive low weight α; learners close to random or with error "
                   "near 1/2 contribute little. Weighted error is measured on the training rows using the "
                   "weights that were active when that learner was fitted.")
    if data.get("sample_history") is not None:
        history = data["sample_history"]
        c1, c2 = st.columns([1.4, 1])
        with c1:
            render_chart(plots.weight_history_figure(history), key=f"{key_prefix}_ada_heat")
        with c2:
            rounds = history.shape[0] - 1
            if rounds > 0:
                t = st.slider("Show weights after reweighting step", 0, rounds, value=min(rounds, 5),
                              key=f"{key_prefix}_ada_step", step=1)
            else:
                t = 0
            w = history[t]
            top = np.argsort(w)[::-1][:10]
            rows = pd.DataFrame({
                "Training row": [int(i) + 1 for i in top],
                "True class": [str(bundle.class_names[int(bundle.y_train[i])]) for i in top],
                "Weight": [float(w[i]) for i in top],
                "Relative to uniform": [float(w[i] * len(w)) for i in top],
            })
            show_dataframe(rows.round(5))
        st.caption("Rows are training observations; columns are iterations (t=0 uniform). Bright streaks "
                   "are hard rows whose weights keep growing because the ensemble misclassifies them. "
                   "Noisy or mislabeled rows can dominate later learners - a classic AdaBoost weakness.")
        if bundle.task == "Classification" and data["rounds"] > 0:
            fn = bundle.feature_names
            if len(fn) >= 2:
                total = max(1, min(int(data["rounds"]), len(bundle.estimator.estimators_)))
                k = st.slider("Weighted-vote decision regions using first k weak learners", 1, total,
                              value=total, key=f"{key_prefix}_ada_k", step=1)
                predict_k = analysis.adaboost_weighted_vote_raw(
                    bundle.estimator, bundle.extras["split"].get("scaler"), k
                )
                c1, c2 = st.columns(2)
                with c1:
                    xn = p_selectbox("X-axis feature", fn, key=f"{key_prefix}_ada_x", default=fn[0])
                with c2:
                    yn = p_selectbox("Y-axis feature", fn, key=f"{key_prefix}_ada_y", default=fn[1])
                fig = v2.decision_slice_2d(
                    predict_k, bundle.X_train[:0], bundle.y_train[:0], bundle.X_test, bundle.y_test,
                    x_idx=fn.index(xn), y_idx=fn.index(yn), feature_names=fn,
                    class_names=[str(c) for c in bundle.class_names], mode="regions",
                    n_grid=70, point_size=6, opacity=0.42, point_opacity=0.9, colorscale="Viridis",
                    title=f"AdaBoost weighted vote of the first {k} weak learners", height=440,
                )
                render_chart(fig, key=f"{key_prefix}_ada_boundary")
    else:
        st.info("Sample-weight history is available for AdaBoost classification only; for regression "
                "AdaBoost.R2 adjusts weights internally without exposing the per-round history. The "
                "learner errors and weights above come from the fitted model.")
    st.caption("AdaBoost (SAMME) updates w_i ← w_i · exp(α_t · 1[h_t(x_i) ≠ y_i]) and renormalises. "
               "The final prediction is the weighted vote with weights α_t.")


def residuals_panel(bundle, key_prefix: str) -> None:
    if bundle.task != "Regression":
        st.info("Residual diagnostics are for regression tasks.")
        return
    metric_row([
        ("Test MAE", f"{bundle.metrics.get('mae', float('nan')):.4f}"),
        ("Test RMSE", f"{bundle.metrics.get('rmse', float('nan')):.4f}"),
        ("Test R²", f"{bundle.metrics.get('r2', float('nan')):.4f}"),
        ("Residual mean (bias)", f"{float(np.mean(bundle.y_test - bundle.y_pred_test)):.4f}"),
    ])
    c1, c2 = st.columns(2)
    with c1:
        render_chart(scatter_actual_predicted(bundle.y_test, bundle.y_pred_test,
                                              "Test set: actual vs ensemble prediction"),
                     key=f"{key_prefix}_res_avp")
    with c2:
        render_chart(residual_plot(bundle.y_test, bundle.y_pred_test, "Test residuals vs prediction"),
                     key=f"{key_prefix}_res_resid")
    c3, c4 = st.columns(2)
    with c3:
        render_chart(residual_histogram(bundle.y_test, bundle.y_pred_test, "Test residual distribution"),
                     key=f"{key_prefix}_res_hist")
    with c4:
        if bundle.proba_train is None:  # always true for regression; kept simple
            pass
        train_res = residual_histogram(bundle.y_train, bundle.y_pred_train,
                                       "Training residual distribution (compare spread)")
        render_chart(train_res, key=f"{key_prefix}_res_hist_tr")
    st.caption("Compare the test residual spread with the training residual spread: a much wider test "
               "spread suggests overfitting; a systematic curve or funnel in the residual plot suggests "
               "a missed nonlinearity or heteroscedastic noise.")


# ---------------------------------------------------------------------------
# Standard extra tabs for ensemble results
# ---------------------------------------------------------------------------

def ensemble_extra_tabs(
    bundle,
    key_prefix: str,
    *,
    include_learning: bool = True,
    include_importance: bool = True,
    include_confusion: bool = True,
    include_roc: bool = True,
) -> list[tuple[str, callable]]:
    tabs: list[tuple[str, callable]] = []
    if bundle.task == "Classification":
        if include_confusion:
            tabs.append(("Confusion matrix", lambda b=bundle, k=key_prefix: diagnostic_confusion(b, k)))
        if include_roc:
            tabs.append(("ROC & PR curves", lambda b=bundle, k=key_prefix: diagnostic_roc_pr(b, k)))
    if include_importance:
        tabs.append(("Feature importance", lambda b=bundle: diagnostic_importance(b)))
    if bundle.task == "Regression":
        tabs.append(("Residuals", lambda b=bundle, k=key_prefix: residuals_panel(b, k)))
    if include_learning:
        tabs.append(("Learning curve", lambda b=bundle, k=key_prefix: learning_curve_panel(b, k)))
    return tabs
