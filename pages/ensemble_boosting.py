"""Ensemble Learning - Boosting (AdaBoost, Gradient Boosting, HistGB, XGBoost, LightGBM, CatBoost)."""

from __future__ import annotations

import streamlit as st

from utils.ensemble import analysis
from utils.ensemble.algorithms import (
    FAMILY_BOOSTING,
    default_params,
    get_spec,
    optional_dependency_status,
    techniques_for_family,
)
from utils.ensemble.explanations import explanation_for
from utils.ensemble.views import (
    adaboost_panel,
    boosting_progress_panel,
    concept_reference,
    ensemble_extra_tabs,
    explain_technique,
    member_table_panel,
    optional_libraries_expander,
    residuals_panel,
    technique_intuition,
    train_with_feedback,
)
from utils.state_manager import (
    p_checkbox,
    p_number_input,
    p_selectbox,
    p_slider,
    split_bundle,
)
from utils.studio import render_results, training_panel
from utils.ui import callout, dataset_bar, metric_row, page_header, section


def _rs(task: str) -> int:
    return int(p_number_input("Random state", key=f"ens_boost_rs_{task[:3]}", default=42, step=1))


def _adaboost_controls(task: str, is_cls: bool) -> dict:
    defaults = default_params("adaboost", task)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n = p_slider("Boosting rounds (n_estimators)", 1, 300, key=f"ens_ad_n_{task[:3]}",
                         default=int(defaults["n_estimators"]), step=1)
        with c2:
            lr = p_slider("Learning rate (shrinkage)", 0.05, 2.0, key=f"ens_ad_lr_{task[:3]}",
                          default=float(defaults["learning_rate"]), step=0.05,
                          help="Scales each weak learner's weight. Lower values need more rounds.")
        with c3:
            depth = p_slider("Weak learner depth (1 = stump)", 1, 5, key=f"ens_ad_depth_{task[:3]}",
                             default=int(defaults["base_depth"]), step=1,
                             help="AdaBoost works best with weak learners: stumps or very shallow trees.")
        with c4:
            if is_cls:
                loss = "SAMME"
                st.caption("Algorithm: SAMME (discrete AdaBoost) for classification; error is reweighted "
                           "by alpha = log((1-e)/e) + log(K-1).")
            else:
                loss = p_selectbox("Regression loss", ["linear", "square", "exponential"],
                                   key=f"ens_ad_loss_{task[:3]}", default=str(defaults["loss"]),
                                   help="AdaBoost.R2 loss used to compute each learner's error and the "
                                        "sample-weight update.")
    return {"n_estimators": int(n), "learning_rate": float(lr), "base_depth": int(depth),
            "loss": loss, "random_state": _rs(task)}


def _gb_controls(task: str, key: str) -> dict:
    is_cls = task == "Classification"
    defaults = default_params(key, task)
    suffix = f"{key}_{task[:3]}"
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n = p_slider("Boosting rounds (n_estimators)", 10, 500, key=f"ens_gb_n_{suffix}",
                         default=int(defaults["n_estimators"]), step=10)
        with c2:
            lr = p_slider("Learning rate (shrinkage)", 0.01, 0.5, key=f"ens_gb_lr_{suffix}",
                          default=float(defaults["learning_rate"]), step=0.01,
                          help="Every tree's output is multiplied by this step size. Lower = slower but "
                               "usually better generalisation.")
        with c3:
            depth = p_slider("Tree max depth", 1, 10, key=f"ens_gb_depth_{suffix}",
                             default=int(defaults["max_depth"]), step=1,
                             help="Depth of each small regression tree. 2–4 captures interactions without "
                                  "letting a single tree dominate.")
        with c4:
            leaf = p_slider("Min samples per leaf", 1, 30, key=f"ens_gb_leaf_{suffix}",
                            default=int(defaults["min_samples_leaf"]), step=1)
        d1, d2, d3 = st.columns(3)
        with d1:
            subsample = p_slider("Row subsample per tree", 0.2, 1.0, key=f"ens_gb_sub_{suffix}",
                                 default=float(defaults["subsample"]), step=0.05,
                                 help="Fraction of rows drawn without replacement for each tree. Below 1.0 "
                                      "this is Stochastic Gradient Boosting.")
            if key == "stochastic_gradient_boosting" and subsample > 0.95:
                st.caption("The stochastic variant enforces subsample < 1.0; values above 0.95 are capped "
                           "at 0.95 so each tree really is stochastic.")
        with d2:
            if is_cls:
                loss = p_selectbox("Loss", ["log_loss", "exponential"], key=f"ens_gb_loss_{suffix}",
                                   default=str(defaults["loss"]),
                                   help="log_loss = deviance for probability estimates; exponential behaves "
                                        "like AdaBoost on the margin.")
            else:
                loss = p_selectbox("Loss", ["squared_error", "absolute_error", "huber", "quantile"],
                                   key=f"ens_gb_loss_{suffix}", default=str(defaults["loss"]),
                                   help="squared_error is sensitive to outliers; absolute_error / huber are "
                                        "robust; quantile fits a conditional quantile.")
        with d3:
            early = p_checkbox("Early stopping", key=f"ens_gb_es_{suffix}", default=False,
                               help="Hold out part of the training set internally and stop adding trees "
                                    "when validation loss does not improve.")
            patience = int(p_slider("Early-stopping patience", 1, 50, key=f"ens_gb_pat_{suffix}",
                                    default=int(defaults["patience"]), step=1,
                                    help="Rounds without improvement before stopping.")) if early else 10
    return {"n_estimators": int(n), "learning_rate": float(lr), "max_depth": int(depth),
            "min_samples_leaf": int(leaf), "subsample": float(subsample), "loss": loss,
            "early_stopping": bool(early), "patience": int(patience), "random_state": _rs(task)}


def _hist_controls(task: str) -> dict:
    is_cls = task == "Classification"
    defaults = default_params("hist_gradient_boosting", task)
    suffix = f"hist_{task[:3]}"
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n = p_slider("Max boosting iterations (max_iter)", 10, 500, key=f"ens_hgb_n_{suffix}",
                         default=int(defaults["max_iter"]), step=10)
        with c2:
            lr = p_slider("Learning rate", 0.01, 0.5, key=f"ens_hgb_lr_{suffix}",
                          default=float(defaults["learning_rate"]), step=0.01)
        with c3:
            leaves = p_slider("Max leaves per tree (max_leaf_nodes)", 2, 255, key=f"ens_hgb_leaves_{suffix}",
                              default=int(defaults["max_leaf_nodes"]), step=1,
                              help="Trees grow leaf-wise (best-first) up to this many leaves.")
        with c4:
            depth = p_slider("Max depth (0 = unlimited)", 0, 20, key=f"ens_hgb_depth_{suffix}",
                             default=0, step=1)
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            leaf = p_slider("Min samples per leaf", 1, 100, key=f"ens_hgb_msl_{suffix}",
                            default=int(defaults["min_samples_leaf"]), step=1)
        with d2:
            l2 = p_slider("L2 regularisation", 0.0, 10.0, key=f"ens_hgb_l2_{suffix}",
                          default=float(defaults["l2_regularization"]), step=0.1)
        with d3:
            loss_opts = ["log_loss"] if is_cls else ["squared_error", "absolute_error"]
            loss = p_selectbox("Loss", loss_opts, key=f"ens_hgb_loss_{suffix}",
                               default=str(defaults["loss"]))
        with d4:
            early = p_checkbox("Early stopping", key=f"ens_hgb_es_{suffix}", default=False,
                               help="Stop when the internal validation loss stops improving.")
            patience = int(p_slider("Patience", 1, 50, key=f"ens_hgb_pat_{suffix}",
                                    default=int(defaults["patience"]), step=1)) if early else 10
    return {"max_iter": int(n), "learning_rate": float(lr), "max_leaf_nodes": int(leaves),
            "max_depth": int(depth) if int(depth) > 0 else None, "min_samples_leaf": int(leaf),
            "l2_regularization": float(l2), "loss": loss, "early_stopping": bool(early),
            "patience": int(patience), "random_state": _rs(task)}


def _xgboost_controls(task: str) -> dict:
    defaults = default_params("xgboost", task)
    suffix = f"xgb_{task[:3]}"
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n = p_slider("Boosting rounds (n_estimators)", 10, 500, key=f"ens_xgb_n_{suffix}",
                         default=int(defaults["n_estimators"]), step=10)
        with c2:
            lr = p_slider("Learning rate", 0.01, 0.5, key=f"ens_xgb_lr_{suffix}",
                          default=float(defaults["learning_rate"]), step=0.01)
        with c3:
            depth = p_slider("Max tree depth", 1, 12, key=f"ens_xgb_depth_{suffix}",
                             default=int(defaults["max_depth"]), step=1)
        with c4:
            mcw = p_slider("Min child weight", 0.0, 10.0, key=f"ens_xgb_mcw_{suffix}",
                           default=float(defaults["min_child_weight"]), step=0.5,
                           help="Minimum sum of Hessian weights in a child; larger = more conservative splits.")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            sub = p_slider("Row subsample", 0.3, 1.0, key=f"ens_xgb_sub_{suffix}",
                           default=float(defaults["subsample"]), step=0.05)
        with d2:
            col = p_slider("Column subsample (colsample_bytree)", 0.3, 1.0, key=f"ens_xgb_col_{suffix}",
                           default=float(defaults["colsample_bytree"]), step=0.05)
        with d3:
            gamma = p_slider("Min split gain (gamma)", 0.0, 5.0, key=f"ens_xgb_gamma_{suffix}",
                             default=float(defaults["gamma"]), step=0.1)
        with d4:
            lam = p_slider("L2 leaf penalty (reg_lambda)", 0.0, 10.0, key=f"ens_xgb_lam_{suffix}",
                           default=float(defaults["reg_lambda"]), step=0.1)
        e1, _ = st.columns(2)
        with e1:
            alpha = p_slider("L1 leaf penalty (reg_alpha)", 0.0, 5.0, key=f"ens_xgb_alpha_{suffix}",
                             default=float(defaults["reg_alpha"]), step=0.1)
    return {"n_estimators": int(n), "learning_rate": float(lr), "max_depth": int(depth),
            "subsample": float(sub), "colsample_bytree": float(col), "min_child_weight": float(mcw),
            "gamma": float(gamma), "reg_alpha": float(alpha), "reg_lambda": float(lam),
            "random_state": _rs(task)}


def _lightgbm_controls(task: str) -> dict:
    defaults = default_params("lightgbm", task)
    suffix = f"lgbm_{task[:3]}"
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n = p_slider("Boosting rounds (n_estimators)", 10, 500, key=f"ens_lgbm_n_{suffix}",
                         default=int(defaults["n_estimators"]), step=10)
        with c2:
            lr = p_slider("Learning rate", 0.01, 0.5, key=f"ens_lgbm_lr_{suffix}",
                          default=float(defaults["learning_rate"]), step=0.01)
        with c3:
            leaves = p_slider("Max leaves (num_leaves)", 2, 255, key=f"ens_lgbm_leaves_{suffix}",
                              default=int(defaults["num_leaves"]), step=1)
        with c4:
            depth = p_slider("Max depth (0 = unlimited)", 0, 20, key=f"ens_lgbm_depth_{suffix}",
                             default=0, step=1)
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            sub = p_slider("Row subsample", 0.3, 1.0, key=f"ens_lgbm_sub_{suffix}",
                           default=float(defaults["subsample"]), step=0.05,
                           help="Below 1.0 enables row bagging on every iteration.")
        with d2:
            col = p_slider("Column subsample", 0.3, 1.0, key=f"ens_lgbm_col_{suffix}",
                           default=float(defaults["colsample_bytree"]), step=0.05)
        with d3:
            mcs = p_slider("Min samples per leaf", 1, 100, key=f"ens_lgbm_mcs_{suffix}",
                           default=int(defaults["min_child_samples"]), step=1)
        with d4:
            lam = p_slider("L2 regularisation", 0.0, 10.0, key=f"ens_lgbm_lam_{suffix}",
                           default=float(defaults["reg_lambda"]), step=0.1)
    return {"n_estimators": int(n), "learning_rate": float(lr), "num_leaves": int(leaves),
            "max_depth": int(depth) if int(depth) > 0 else None, "subsample": float(sub),
            "colsample_bytree": float(col), "reg_lambda": float(lam),
            "min_child_samples": int(mcs), "random_state": _rs(task)}


def _catboost_controls(task: str) -> dict:
    defaults = default_params("catboost", task)
    suffix = f"cat_{task[:3]}"
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            n = p_slider("Boosting iterations", 10, 500, key=f"ens_cat_n_{suffix}",
                         default=int(defaults["n_estimators"]), step=10)
        with c2:
            lr = p_slider("Learning rate", 0.01, 0.5, key=f"ens_cat_lr_{suffix}",
                          default=float(defaults["learning_rate"]), step=0.01)
        with c3:
            depth = p_slider("Symmetric tree depth", 1, 12, key=f"ens_cat_depth_{suffix}",
                             default=int(defaults["depth"]), step=1)
        with c4:
            l2 = p_slider("L2 leaf regularisation", 0.0, 20.0, key=f"ens_cat_l2_{suffix}",
                          default=float(defaults["l2_leaf_reg"]), step=0.5)
        with c5:
            rstr = p_slider("Split randomness", 0.0, 5.0, key=f"ens_cat_rs_{suffix}",
                            default=float(defaults["random_strength"]), step=0.1)
    return {"n_estimators": int(n), "learning_rate": float(lr), "depth": int(depth),
            "l2_leaf_reg": float(l2), "random_strength": float(rstr), "random_state": _rs(task)}


def render() -> None:
    page_header(
        "Boosting Ensembles",
        "Build a strong model from a sequence of weak learners: AdaBoost reweights hard examples, Gradient "
        "Boosting fits pseudo-residuals, and XGBoost / LightGBM / CatBoost add regularisation and "
        "engineering refinements. Watch the model improve round by round.",
    )
    bundle_in = dataset_bar(
        "ens_boost", task=None,
        caption="All boosting techniques work on classification and regression (except where noted).",
    )
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    task = split["task"]
    is_cls = task == "Classification"
    suffix_task = task[:3]
    specs = techniques_for_family(FAMILY_BOOSTING, task)
    status = optional_dependency_status()

    section("Technique & hyperparameters",
            "Only the hyperparameters relevant to the selected boosting algorithm are shown. Optional "
            "libraries are never silently substituted.")
    with st.container(border=True):
        labels = []
        for s in specs:
            mark = ""
            if s.optional_dep:
                mark = " (installed)" if status.get(s.optional_dep) else " (not installed)"
            labels.append(f"{s.name}{mark}")
        selected_label = p_selectbox("Technique", labels, key=f"ens_boost_tech_{suffix_task}",
                                     default=labels[0])
        spec = next(s for s, lab in zip(specs, labels) if lab == selected_label)
        key = spec.key
        if spec.optional_dep and not status.get(spec.optional_dep):
            callout(
                f"**{spec.name} requires the optional `{spec.optional_dep}` library, which is not "
                f"installed.** Install it with `pip install {spec.optional_dep}` (see Optional library "
                "status below). No simplified substitute is used.",
                "warning",
            )

    if key == "adaboost":
        params = _adaboost_controls(task, is_cls)
    elif key in {"gradient_boosting", "stochastic_gradient_boosting"}:
        params = _gb_controls(task, key)
    elif key == "hist_gradient_boosting":
        params = _hist_controls(task)
    elif key == "xgboost":
        params = _xgboost_controls(task)
    elif key == "lightgbm":
        params = _lightgbm_controls(task)
    elif key == "catboost":
        params = _catboost_controls(task)
    else:  # pragma: no cover - registry is closed
        st.error(f"Unhandled boosting technique: {key}")
        return

    clicked = bool(training_panel(
        "ens_boost_train", f"Train {spec.name}",
        note="Trees are added sequentially: each round depends on the ensemble built so far.",
    ))
    bundle = train_with_feedback("ens_boost", key, params, split, clicked=clicked,
                                 spinner=f"Training {spec.name} ...")
    if bundle is None:
        optional_libraries_expander()
        return
    technique_intuition(key)

    est = bundle.estimator
    rounds = analysis.trained_rounds(est)
    metric_row([
        ("Technique", spec.name),
        ("Rounds trained", str(rounds)),
        (f"Test {analysis.primary_metric_name(task)}", f"{analysis.primary_metric(bundle.metrics, task):.4f}"),
        (f"Train {analysis.primary_metric_name(task)}", f"{analysis.primary_metric_from_arrays(bundle.y_train, bundle.y_pred_train, task):.4f}"),
        ("Implementation", bundle.extras.get("implementation", "-")[:42]),
    ])
    gap = (analysis.primary_metric_from_arrays(bundle.y_train, bundle.y_pred_train, task)
           - analysis.primary_metric(bundle.metrics, task))
    if gap > 0.08:
        st.caption(f"Train score exceeds test score by {gap:.3f}: the ensemble may be overfitting. Try fewer "
                   "rounds, a lower learning rate, shallower trees or more regularisation.")
    else:
        st.caption("Train and test scores are close, indicating the boosting budget and regularisation are "
                   "reasonably matched to this dataset.")

    section("Results", "Staged progression and mechanism tabs are computed from the actual fitted "
                       "ensemble; the 2D/3D Studio and standard diagnostics are shared with every model page.")
    extra = [("Boosting progression & pseudo-residuals", lambda: boosting_progress_panel(bundle, "ens_boost"))]
    if key == "adaboost":
        extra.append(("AdaBoost adaptive reweighting", lambda: adaboost_panel(bundle, "ens_boost")))
        extra.append(("Weak learners vs ensemble", lambda: member_table_panel(bundle, "ens_boost")))
    extra += ensemble_extra_tabs(
        bundle, "ens_boost", include_importance=True, include_confusion=True, include_roc=True,
        include_learning=True,
    )
    render_results(bundle, "ens_boost", extra_tabs=extra)

    explain_technique(key)
    concept_reference(["Sequential learning", "Adaptive boosting (AdaBoost)", "Gradient boosting",
                       "Weak learner and strong learner", "Bias-variance trade-off"])
    optional_libraries_expander()
