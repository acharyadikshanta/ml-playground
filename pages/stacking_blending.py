"""Ensemble Learning - Stacking & Blending Lab (stacking, multi-level, Super Learner, blending)."""

from __future__ import annotations

import streamlit as st

from utils.ensemble import analysis
from utils.ensemble.algorithms import (
    FAMILY_STACKING,
    base_learner_names,
    default_params,
    get_spec,
    meta_learner_names,
    techniques_for_family,
)
from utils.ensemble.lab_views import (
    leakage_audit_panel,
    meta_model_panel,
    stacking_lab_panel,
)
from utils.ensemble.views import (
    concept_reference,
    ensemble_extra_tabs,
    explain_technique,
    member_boundaries_panel,
    member_table_panel,
    technique_intuition,
    train_with_feedback,
)
from utils.state_manager import (
    p_checkbox,
    p_multiselect,
    p_number_input,
    p_selectbox,
    p_slider,
    split_bundle,
)
from utils.studio import render_results, training_panel
from utils.ui import callout, dataset_bar, metric_row, page_header, section


def _controls(key: str, task: str) -> dict:
    cls = task == "Classification"
    defaults = default_params(key, task)
    base_options = base_learner_names(task)
    meta_options = meta_learner_names(task)
    suffix = task[:3]
    with st.container(border=True):
        st.markdown("**Base learners & meta-learner**")
        c1, c2 = st.columns([1.35, 1])
        with c1:
            bases = p_multiselect(
                "Base learners (level 1)", base_options,
                key=f"ens_stack_bases_{suffix}_{key}",
                default=defaults["base_learners"],
                help="Each base learner is trained on the same folds. Choose at least two models; "
                     "diverse and individually competent learners make the best ensemble.",
            )
        with c2:
            meta = p_selectbox(
                "Meta-learner", meta_options,
                key=f"ens_stack_meta_{suffix}_{key}",
                default=defaults["meta_learner"],
                help="The model that learns how to combine base-model predictions. A simple, regularised "
                     "meta-model (logistic regression / ridge) is usually the safest default.",
            )
        level2 = None
        if key == "multi_level_stacking":
            level2 = p_multiselect(
                "Level 2 learners (trained on level-1 out-of-fold meta-features)", base_options,
                key=f"ens_stack_level2_{suffix}",
                default=defaults["level2_learners"],
                help="These learners consume the level-1 OOF predictions; the final meta-learner then "
                     "combines the level-2 out-of-fold predictions.",
            )
        st.markdown("**Validation protocol & options**")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            if key == "blending":
                cv = 1
                holdout_size = float(p_slider(
                    "Holdout fraction for meta-training", 0.10, 0.50,
                    key=f"ens_stack_hold_{suffix}", default=float(defaults["holdout_size"]), step=0.05,
                    help="Share of the TRAINING split reserved for meta-features. Base models never see "
                         "this part. Larger holdout = less base training data but more reliable meta-training.",
                ))
            else:
                holdout_size = 0.0
                cv = int(p_slider(
                    "Cross-validation folds (cv)", 2, 10,
                    key=f"ens_stack_cv_{suffix}", default=int(defaults["cv"]), step=1,
                    help="K folds produce K fits per base learner. With 5 folds every training row is an "
                         "out-of-fold validation row exactly once.",
                ))
        with d2:
            passthrough = p_checkbox(
                "Passthrough original features", key=f"ens_stack_pass_{suffix}_{key}",
                default=bool(defaults["passthrough"]),
                help="Append the raw input features to the meta-features, letting the meta-model use the "
                     "original features alongside base-model predictions.",
            )
        with d3:
            rs = int(p_number_input("Random state", key=f"ens_stack_rs_{suffix}",
                                    default=int(defaults["random_state"]), step=1))
        with d4:
            if key == "blending":
                st.caption("Single holdout split; no K-fold. Base models are **not** refitted on the "
                           "holdout rows.")
            else:
                st.caption("Base models are refitted on the full training split after out-of-fold "
                           "meta-features have been produced.")
    if key == "blending":
        return {"base_learners": list(bases), "meta_learner": meta, "holdout_size": holdout_size,
                "passthrough": bool(passthrough), "random_state": rs}
    out = {"base_learners": list(bases), "meta_learner": meta, "cv": cv,
           "passthrough": bool(passthrough), "random_state": rs}
    if key == "multi_level_stacking":
        out["level2_learners"] = list(level2 or [])
    return out


def render() -> None:
    page_header(
        "Stacking & Blending Lab",
        "Let a meta-model learn how to combine base models. Watch, step by step, how the training data is "
        "split into folds (or a holdout), how out-of-fold predictions become meta-features, and how the "
        "final prediction is produced without leakage.",
    )
    bundle_in = dataset_bar(
        "ens_stack", task=None,
        caption="Stacking and blending work for both classification and regression on the shared split.",
    )
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    task = split["task"]
    cls = task == "Classification"
    suffix = task[:3]
    specs = techniques_for_family(FAMILY_STACKING, task)
    if not specs:
        st.warning(f"No stacking/blending technique supports {task}.")
        return

    section(
        "Technique & hyperparameters",
        "Pick a protocol: K-fold stacking, multi-level stacking (stacked stackers), Super Learner "
        "(cross-validated stacking over a broad base library), or holdout blending. Only relevant "
        "controls are shown.",
    )
    with st.container(border=True):
        options = [s.name for s in specs]
        selected_label = p_selectbox("Technique", options, key=f"ens_stack_tech_{suffix}",
                                     default=options[0])
        spec = next(s for s in specs if s.name == selected_label)
        key = spec.key

    params = _controls(key, task)
    bases = params["base_learners"]
    if len(bases) < 2:
        st.warning("Select at least two base learners.")
        return
    if key == "multi_level_stacking" and len(params.get("level2_learners", [])) < 2:
        st.warning("Multi-level stacking needs at least two level-2 learners.")
        return
    if key == "blending":
        n_hold = int(round(params["holdout_size"] * len(split["y_train"])))
        if n_hold < (len(split["classes"]) if cls else 2):
            st.warning("Increase the holdout fraction: the current holdout is too small to train a "
                       "meta-model reliably.")
            return

    clicked = bool(training_panel(
        "ens_stack_train", f"Train {spec.name}",
        note="Fitting runs the full validation protocol from scratch on the training split; the test split "
             "is used only after fitting for evaluation.",
    ))
    bundle = train_with_feedback("ens_stack", key, params, split, clicked=clicked,
                                 spinner=f"Training {spec.name} ...")
    if bundle is None:
        return
    technique_intuition(key)

    est = bundle.estimator
    if key == "blending":
        protocol_bits = (f"holdout {params['holdout_size'] * 100:.0f}% "
                         f"({len(est.holdout_indices_)} rows)")
    else:
        protocol_bits = f"{len(est.fold_indices_)} folds"
        if getattr(est, "n_levels_", 1) > 1:
            protocol_bits += f" · {est.n_levels_} levels"
    metric_row([
        ("Technique", spec.name),
        ("Base learners", str(len(bases))),
        ("Meta-learner", params["meta_learner"]),
        ("Protocol", protocol_bits),
        (f"Test {analysis.primary_metric_name(task)}", f"{analysis.primary_metric(bundle.metrics, task):.4f}"),
    ])
    if key == "blending":
        callout(
            f"**Blending holdout:** {len(est.fit_indices_)} training rows fit the base models and "
            f"{len(est.holdout_indices_)} untouched holdout rows create the meta-features and train the "
            "meta-model. Because fewer rows train each base model, blending is cheaper than K-fold "
            "stacking but can underperform when data is scarce.",
            "info",
        )
    else:
        callout(
            f"**{len(est.fold_indices_)}-fold stacking:** every training row receives exactly one "
            "out-of-fold prediction per base learner. Those honest predictions form the meta-feature "
            "matrix; in-sample predictions are never used to train the meta-model. Base models are then "
            "refitted on all training rows for test-time predictions.",
            "info",
        )

    section(
        "Results & step-by-step lab",
        "The first tabs are the shared Studio. The lab tabs walk through original data → folds/holdout → "
        "base models → OOF/holdout predictions → meta-features → meta-model → final predictions. The "
        "Leakage audit verifies the protocol on the actual fitted object.",
    )

    extra = [
        ("Step-by-step lab", lambda: stacking_lab_panel(bundle, "ens_stack")),
        ("Leakage audit", lambda: leakage_audit_panel(bundle, "ens_stack")),
        ("Meta-model", lambda: meta_model_panel(bundle, "ens_stack")),
        ("Base learners vs ensemble", lambda: member_table_panel(bundle, "ens_stack")),
        ("Decision boundaries: base learners vs stack" if cls
         else "Response curves: base learners vs stack", lambda: member_boundaries_panel(bundle, "ens_stack")),
    ]
    extra += ensemble_extra_tabs(
        bundle, "ens_stack", include_importance=True, include_confusion=True,
        include_roc=True, include_learning=True,
    )
    render_results(bundle, "ens_stack", extra_tabs=extra)

    explain_technique(key)
    concept_reference(["Ensemble learning", "Meta-learning", "Out-of-fold predictions",
                       "Stacking vs Blending", "Voting vs Stacking vs Blending"])
