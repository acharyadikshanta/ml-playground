"""Ensemble Learning - Bagging & Forests (bagging, pasting, subspaces, patches, RF, Extra Trees)."""

from __future__ import annotations

import streamlit as st

from utils.ensemble import analysis
from utils.ensemble.algorithms import (
    FAMILY_BAGGING,
    bagging_base_learner_names,
    default_params,
    get_spec,
    techniques_for_family,
)
from utils.ensemble.views import (
    concept_reference,
    diversity_panel,
    ensemble_extra_tabs,
    explain_technique,
    member_boundaries_panel,
    member_table_panel,
    selection_panel,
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


_BAGGING_KEYS = {"bagging", "pasting", "random_subspaces", "random_patches"}
_FOREST_KEYS = {"random_forest", "extra_trees"}


def _bagging_controls(key: str, task: str, is_cls: bool, rs_key: str) -> dict:
    defaults = default_params(key, task)
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            base = p_selectbox(
                "Base learner", bagging_base_learner_names(task),
                key=f"ens_bag_base_{task[:3]}_{key}", default=defaults["base_learner"],
                help="Bagging works best with unstable learners such as deep decision trees; stable "
                     "models such as linear/logistic regression gain little from resampling.",
            )
        with c2:
            n_estimators = p_slider("Number of models (n_estimators)", 1, 200,
                                    key=f"ens_bag_n_{task[:3]}_{key}", default=int(defaults["n_estimators"]),
                                    step=1)
        with c3:
            if base == "Decision Tree":
                max_depth = p_slider("Max depth per tree (0 = unlimited)", 0, 30,
                                     key=f"ens_bag_depth_{task[:3]}_{key}",
                                     default=int(defaults.get("max_depth") or 0), step=1)
            else:
                max_depth = 0
                st.caption("Depth only applies to decision-tree base learners.")
        d1, d2, d3 = st.columns(3)
        with d1:
            seed_depth = int(max_depth) if int(max_depth) > 0 else None
            if key in {"bagging", "pasting", "random_patches"}:
                max_samples = p_slider("Row fraction per model (max_samples)", 0.1, 1.0,
                                       key=f"ens_bag_ms_{task[:3]}_{key}",
                                       default=float(defaults["max_samples"]), step=0.05,
                                       help="Fraction of training rows given to each model. Lower values "
                                            "add diversity but also raise each model's bias.")
            else:
                max_samples = 1.0
                st.caption("Random Subspaces keeps **all rows** for every model; diversity comes only "
                           "from the random feature subset.")
        with d2:
            if key in {"random_subspaces", "random_patches"}:
                max_features = p_slider("Feature fraction per model (max_features)", 0.1, 1.0,
                                        key=f"ens_bag_mf_{task[:3]}_{key}",
                                        default=float(defaults["max_features"]), step=0.05,
                                        help="Fraction of features made available to each model "
                                             "(drawn without replacement).")
            else:
                max_features = 1.0
                st.caption("Bagging / Pasting uses **all features** for every model.")
        with d3:
            if key in {"bagging", "random_patches"}:
                oob = p_checkbox("Compute out-of-bag score", key=f"ens_bag_oob_{task[:3]}_{key}",
                                 default=True,
                                 help="Each training row is scored only by models whose bootstrap "
                                      "sample did not contain it.")
            else:
                oob = False
                st.caption("No out-of-bag score: subsets are drawn without replacement, so the OOB "
                           "argument does not apply.")
    return {
        "base_learner": base, "n_estimators": int(n_estimators), "max_samples": float(max_samples),
        "max_features": float(max_features), "max_depth": seed_depth, "bootstrap": key in {"bagging", "random_patches"},
        "oob": bool(oob), "random_state": int(st.session_state.get(rs_key, 42)),
    }


def _forest_controls(key: str, task: str, is_cls: bool, rs_key: str) -> dict:
    defaults = default_params(key, task)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n_estimators = p_slider("Number of trees (n_estimators)", 10, 500,
                                    key=f"ens_bag_n_{task[:3]}_{key}", default=int(defaults["n_estimators"]),
                                    step=10)
        with c2:
            crit_opts = ["gini", "entropy", "log_loss"] if is_cls else ["squared_error", "absolute_error", "friedman_mse"]
            criterion = p_selectbox("Split criterion", crit_opts, key=f"ens_bag_crit_{task[:3]}_{key}",
                                    default=defaults["criterion"])
        with c3:
            max_depth = p_slider("Max depth per tree (0 = unlimited)", 0, 40,
                                 key=f"ens_bag_depth_{task[:3]}_{key}",
                                 default=int(defaults.get("max_depth") or 0), step=1)
        with c4:
            mf_opts = ["sqrt", "log2", "0.5", "0.25", "1.0"]
            mf_default = "sqrt" if is_cls and key == "random_forest" else ("sqrt" if is_cls else "1.0")
            max_features = p_selectbox(
                "Features per split (max_features)", mf_opts, key=f"ens_bag_mf_{task[:3]}_{key}",
                default=mf_default,
                help="Fraction or rule for the number of features considered at every split. Smaller "
                     "means more decorrelation and randomness.",
            )
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            min_samples_split = p_slider("Min samples to split", 2, 40,
                                         key=f"ens_bag_mss_{task[:3]}_{key}",
                                         default=int(defaults["min_samples_split"]), step=1)
        with d2:
            min_samples_leaf = p_slider("Min samples per leaf", 1, 30,
                                        key=f"ens_bag_msl_{task[:3]}_{key}",
                                        default=int(defaults["min_samples_leaf"]), step=1)
        with d3:
            bootstrap = p_checkbox("Bootstrap rows (bagging)", key=f"ens_bag_boot_{task[:3]}_{key}",
                                   default=bool(defaults["bootstrap"]),
                                   help="With bootstrap on, each tree gets a bootstrap sample. Turning it "
                                        "off gives a forest without row resampling (standard for Extra Trees).")
        with d4:
            oob = p_checkbox("Out-of-bag score", key=f"ens_bag_oob_{task[:3]}_{key}",
                             default=bool(defaults["oob"] and defaults["bootstrap"]),
                             disabled=not bootstrap,
                             help="Only available when bootstrap is on. Uses trees that did not see a row.")
        if key == "random_forest" and bootstrap:
            max_samples = p_slider("Row fraction per tree (max_samples)", 0.3, 1.0,
                                   key=f"ens_bag_ms_{task[:3]}_{key}", default=1.0, step=0.05,
                                   help="Fraction of rows in each tree's bootstrap sample (sampled with "
                                        "replacement).")
        else:
            max_samples = 1.0
    return {
        "n_estimators": int(n_estimators), "criterion": criterion,
        "max_depth": int(max_depth) if int(max_depth) > 0 else 0,
        "min_samples_split": int(min_samples_split), "min_samples_leaf": int(min_samples_leaf),
        "max_features": max_features, "bootstrap": bool(bootstrap), "oob": bool(oob and bootstrap),
        "max_samples": float(max_samples), "random_state": int(st.session_state.get(rs_key, 42)),
    }


def render() -> None:
    page_header(
        "Bagging & Forests",
        "Reduce variance by training many models on random samples of rows and/or features, then averaging "
        "or voting. Covers Bagging, Pasting, Random Subspaces, Random Patches, Random Forest and Extra Trees.",
    )
    bundle_in = dataset_bar(
        "ens_bag", task=None,
        caption="Classification and regression are supported; preprocessing/scaling is shared with every page.",
    )
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    task = split["task"]
    is_cls = task == "Classification"
    specs = techniques_for_family(FAMILY_BAGGING, task)
    section("Technique & hyperparameters",
            "Only the controls that are relevant for the selected technique are shown.")
    with st.container(border=True):
        options = [s.name for s in specs]
        selected_label = p_selectbox("Technique", options, key=f"ens_bag_tech_{task[:3]}",
                                     default=options[0])
        spec = next(s for s in specs if s.name == selected_label)
        key = spec.key
        rs_key = f"ens_bag_rs_{task[:3]}"
        rs = int(p_number_input("Random state", key=rs_key, default=42, step=1))

    if key in _BAGGING_KEYS:
        params = _bagging_controls(key, task, is_cls, rs_key)
        params["random_state"] = rs
    else:
        params = _forest_controls(key, task, is_cls, rs_key)
        params["random_state"] = rs
    # avoid persisting stale random state from the controls helper before rs is read
    params["random_state"] = rs

    clicked = bool(training_panel(
        "ens_bag_train", f"Train {spec.name}",
        note="Models are trained independently on the shared training split; aggregation is voting for "
             "classification and averaging for regression.",
    ))
    bundle = train_with_feedback("ens_bag", key, params, split, clicked=clicked,
                                 spinner=f"Training {spec.name} ...")
    if bundle is None:
        return
    technique_intuition(key)

    est = bundle.estimator
    oob = analysis.oob_score(est)
    n_estimators = int(getattr(est, "n_estimators", 0))
    metric_row([
        ("Technique", spec.name),
        ("Ensemble members", str(n_estimators)),
        (f"Test {analysis.primary_metric_name(task)}", f"{analysis.primary_metric(bundle.metrics, task):.4f}"),
        ("Out-of-bag score", f"{oob:.4f}" if oob is not None else "not computed"),
        ("Implementation", bundle.extras.get("implementation", "-")[:42]),
    ])
    if oob is not None:
        callout(
            f"**Out-of-bag score = {oob:.4f}** vs test {analysis.primary_metric_name(task)} "
            f"{analysis.primary_metric(bundle.metrics, task):.4f}. OOB is computed on the training split "
            "only (each row predicted by members that never sampled it), so it is a nearly free validation "
            "estimate - usually close to, but not exactly, the test score.",
            "info",
        )
    elif key in {"pasting", "random_subspaces"}:
        st.caption("This sampling scheme has no built-in out-of-bag estimate; use the test split or "
                   "cross-validation to judge generalisation.")

    section("Results", "Shared metrics, 2D/3D Studio, sampling/feature-subset mechanisms, member "
                       "comparison, diversity and diagnostics.")
    extra = [
        ("Bootstrap & feature subsets", lambda: selection_panel(bundle, "ens_bag")),
        ("Members vs ensemble", lambda: member_table_panel(bundle, "ens_bag")),
        ("Decision boundaries: members vs ensemble" if is_cls else "Response curves: members vs ensemble",
         lambda: member_boundaries_panel(bundle, "ens_bag")),
        ("Diversity: disagreement / correlation", lambda: diversity_panel(bundle, "ens_bag")),
    ]
    extra += ensemble_extra_tabs(bundle, "ens_bag", include_importance=True, include_confusion=True,
                                 include_roc=True, include_learning=True)
    render_results(bundle, "ens_bag", extra_tabs=extra)

    explain_technique(key)
    concept_reference(["Bootstrap sampling", "Bootstrap aggregating (Bagging)", "Random feature selection",
                       "Bias-variance trade-off", "Single model vs Ensemble"])
