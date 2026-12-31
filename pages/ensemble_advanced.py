"""Ensemble Learning - Advanced Ensembles.

Random Forest with feature subsampling, Rotation Forest, class-imbalanced ensembles
(Balanced Random Forest, EasyEnsemble, RUSBoost), and neural ensembles (Snapshot
Ensemble, Deep Ensemble).
"""

from __future__ import annotations

import streamlit as st

from utils.ensemble import analysis
from utils.ensemble.algorithms import (
    FAMILY_ADVANCED,
    default_params,
    get_spec,
    optional_dependency_status,
    rotation_base_learner_names,
    techniques_for_family,
)
from utils.ensemble.lab_views import (
    deep_ensemble_panel,
    imbalance_overview_panel,
    rotation_forest_panel,
    rusboost_weights_panel,
    snapshot_panel,
)
from utils.ensemble.views import (
    concept_reference,
    diversity_panel,
    ensemble_extra_tabs,
    explain_technique,
    member_boundaries_panel,
    member_table_panel,
    optional_libraries_expander,
    selection_panel,
    technique_intuition,
    train_with_feedback,
)
from utils.state_manager import (
    p_checkbox,
    p_number_input,
    p_selectbox,
    p_slider,
    p_text_input,
    split_bundle,
)
from utils.studio import render_results, training_panel
from utils.ui import callout, dataset_bar, metric_row, page_header, section


def _rs(task: str, key: str) -> int:
    return int(p_number_input("Random state", key=f"ens_adv_rs_{task[:3]}_{key}", default=42, step=1))


def _rf_sub_controls(task: str) -> dict:
    defaults = default_params("rf_feature_subsampling", task)
    is_cls = task == "Classification"
    sfx = f"{task[:3]}"
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n = p_slider("Number of trees", 10, 500, key=f"ens_adv_rfs_n_{sfx}",
                         default=int(defaults["n_estimators"]), step=10)
        with c2:
            crit_opts = ["gini", "entropy", "log_loss"] if is_cls else ["squared_error", "absolute_error", "friedman_mse"]
            criterion = p_selectbox("Split criterion", crit_opts, key=f"ens_adv_rfs_crit_{sfx}",
                                    default=str(defaults["criterion"]))
        with c3:
            max_features = p_selectbox(
                "Features sampled per split (max_features)",
                ["sqrt", "log2", "0.25", "0.5", "0.75", "1.0"], key=f"ens_adv_rfs_mf_{sfx}",
                default=str(defaults["max_features"]),
                help="The random-feature mechanism: at each split only this fraction/rule of features is "
                     "considered. Lower values decorrelate trees more strongly.",
            )
        with c4:
            max_depth = p_slider("Max depth per tree (0 = unlimited)", 0, 40, key=f"ens_adv_rfs_depth_{sfx}",
                                 default=0, step=1)
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            max_samples = p_slider("Row fraction per tree (max_samples)", 0.3, 1.0,
                                   key=f"ens_adv_rfs_ms_{sfx}", default=float(defaults["max_samples"]), step=0.05)
        with d2:
            min_leaf = p_slider("Min samples per leaf", 1, 30, key=f"ens_adv_rfs_leaf_{sfx}",
                                default=int(defaults["min_samples_leaf"]), step=1)
        with d3:
            bootstrap = p_checkbox("Bootstrap rows per tree", key=f"ens_adv_rfs_boot_{sfx}",
                                   default=bool(defaults["bootstrap"]))
        with d4:
            oob = p_checkbox("Out-of-bag score", key=f"ens_adv_rfs_oob_{sfx}",
                             default=bool(defaults["oob"] and defaults["bootstrap"]),
                             disabled=not bootstrap)
    return {"n_estimators": int(n), "criterion": criterion, "max_depth": int(max_depth) if int(max_depth) > 0 else 0,
            "min_samples_split": 2, "min_samples_leaf": int(min_leaf), "max_features": max_features,
            "bootstrap": bool(bootstrap), "oob": bool(oob and bootstrap), "max_samples": float(max_samples),
            "random_state": _rs(task, "rfs")}


def _rotation_controls(task: str) -> dict:
    defaults = default_params("rotation_forest", task)
    sfx = task[:3]
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            base = p_selectbox("Base learner (on rotated features)", rotation_base_learner_names(task),
                               key=f"ens_adv_rot_base_{sfx}", default=str(defaults["base_learner"]),
                               help="Each member trains this learner on its own PCA-rotated feature space.")
        with c2:
            n = p_slider("Rotated members", 5, 100, key=f"ens_adv_rot_n_{sfx}",
                         default=int(defaults["n_estimators"]), step=1)
        with c3:
            n_feat = int(st.session_state.get("_ens_adv_nfeat", 10) or 10)
            max_groups = max(2, min(10, n_feat if n_feat >= 2 else 2))
            min_groups = 1 if max_groups <= 2 else 2
            groups = p_slider("Feature groups per member (K)", min_groups, max_groups, key=f"ens_adv_rot_k_{sfx}",
                              default=min(int(defaults["n_feature_subsets"]), max_groups), step=1,
                              help="Features are randomly partitioned into K groups; one PCA rotation is "
                                   "fitted per group on a bootstrap sample.")
        with c4:
            boot = p_slider("Bootstrap fraction used to fit rotations", 0.3, 1.0,
                            key=f"ens_adv_rot_boot_{sfx}", default=float(defaults["bootstrap_sample_size"]), step=0.05)
        d1, _ = st.columns(2)
        with d1:
            depth = p_slider("Max depth per base tree (0 = unlimited)", 0, 30, key=f"ens_adv_rot_depth_{sfx}",
                             default=0, step=1)
    return {"base_learner": base, "n_estimators": int(n), "n_feature_subsets": int(groups),
            "bootstrap_sample_size": float(boot), "max_depth": int(depth) if int(depth) > 0 else 0,
            "random_state": _rs(task, "rot")}


def _balanced_rf_controls(task: str) -> dict:
    defaults = default_params("balanced_random_forest", task)
    sfx = task[:3]
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n = p_slider("Number of trees", 10, 400, key=f"ens_adv_brf_n_{sfx}",
                         default=int(defaults["n_estimators"]), step=10)
        with c2:
            depth = p_slider("Max depth per tree (0 = unlimited)", 0, 40, key=f"ens_adv_brf_depth_{sfx}",
                             default=0, step=1)
        with c3:
            mf = p_selectbox("Features per split (max_features)", ["sqrt", "log2", "0.25", "0.5", "0.75", "1.0"],
                             key=f"ens_adv_brf_mf_{sfx}", default=str(defaults["max_features"]))
        with c4:
            leaf = p_slider("Min samples per leaf", 1, 30, key=f"ens_adv_brf_leaf_{sfx}",
                            default=int(defaults["min_samples_leaf"]), step=1)
    return {"n_estimators": int(n), "max_depth": int(depth) if int(depth) > 0 else 0,
            "max_features": mf, "min_samples_leaf": int(leaf), "random_state": _rs(task, "brf")}


def _easy_controls(task: str) -> dict:
    defaults = default_params("easy_ensemble", task)
    sfx = task[:3]
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            n = p_slider("Balanced bags (n_estimators)", 2, 30, key=f"ens_adv_easy_n_{sfx}",
                         default=int(defaults["n_estimators"]), step=1,
                         help="Each bag is a class-balanced subsample of the training data.")
        with c2:
            ada = p_slider("AdaBoost rounds per bag", 10, 150, key=f"ens_adv_easy_ada_{sfx}",
                           default=int(defaults["adaboost_estimators"]), step=10)
        with c3:
            depth = p_slider("AdaBoost weak-learner depth", 1, 5, key=f"ens_adv_easy_depth_{sfx}",
                             default=int(defaults["base_depth"]), step=1)
    return {"n_estimators": int(n), "adaboost_estimators": int(ada), "base_depth": int(depth),
            "random_state": _rs(task, "easy")}


def _rusboost_controls(task: str) -> dict:
    defaults = default_params("rusboost", task)
    sfx = task[:3]
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            n = p_slider("Boosting rounds (n_estimators)", 10, 200, key=f"ens_adv_rus_n_{sfx}",
                         default=int(defaults["n_estimators"]), step=10)
        with c2:
            lr = p_slider("Learning rate (shrinkage)", 0.1, 2.0, key=f"ens_adv_rus_lr_{sfx}",
                          default=float(defaults["learning_rate"]), step=0.1)
        with c3:
            depth = p_slider("Weak-learner depth", 1, 5, key=f"ens_adv_rus_depth_{sfx}",
                             default=int(defaults["base_depth"]), step=1)
    return {"n_estimators": int(n), "learning_rate": float(lr), "base_depth": int(depth),
            "random_state": _rs(task, "rus")}


def _layers_controls(task: str, prefix: str, defaults: dict, *, n_members: bool = False,
                     cycles: bool = False) -> dict:
    sfx = task[:3]
    default_layers = defaults["hidden_layer_sizes"]
    if isinstance(default_layers, (tuple, list)):
        default_layers = ",".join(str(int(v)) for v in default_layers)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            layers = p_text_input("Hidden layers (comma-separated neurons)", key=f"{prefix}_layers_{sfx}",
                                  default=str(default_layers),
                                  help="For example 32,16 means two hidden layers with 32 and 16 ReLU units.")
        with c2:
            if n_members:
                count = p_slider("Independent networks", 2, 10, key=f"{prefix}_count_{sfx}",
                                 default=int(defaults["n_members"]), step=1)
            else:
                count = p_slider("Cosine cycles (= snapshots)", 2, 10, key=f"{prefix}_count_{sfx}",
                                 default=int(defaults["n_cycles"]), step=1)
        with c3:
            if n_members:
                epochs = p_slider("Epochs per network", 10, 300, key=f"{prefix}_epochs_{sfx}",
                                  default=int(defaults["epochs"]), step=10)
            else:
                epochs = p_slider("Epochs per cycle", 2, 50, key=f"{prefix}_epochs_{sfx}",
                                  default=int(defaults["epochs_per_cycle"]), step=1)
        with c4:
            batch = p_slider("Batch size", 8, 128, key=f"{prefix}_batch_{sfx}",
                             default=int(defaults["batch_size"]), step=8)
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            if n_members:
                lr = p_selectbox("Adam learning rate", [0.0005, 0.001, 0.003, 0.01, 0.05],
                                 key=f"{prefix}_lr_{sfx}", default=float(defaults["learning_rate"]))
            else:
                eta_max = p_slider("Cycle max learning rate (η_max)", 0.005, 0.2,
                                   key=f"{prefix}_etamax_{sfx}", default=float(defaults["eta_max"]),
                                   step=0.005, format="%.3f")
                eta_min = p_slider("Cycle min learning rate (η_min)", 0.0001, 0.01,
                                   key=f"{prefix}_etamin_{sfx}", default=float(defaults["eta_min"]),
                                   step=0.0001, format="%.4f")
        with d2:
            alpha = p_selectbox("L2 weight decay (alpha)", [0.00001, 0.0001, 0.001, 0.01, 0.1],
                                key=f"{prefix}_alpha_{sfx}", default=float(defaults["alpha"]))
        with d3:
            if n_members:
                bootstrap = p_checkbox("Bootstrap sample per network", key=f"{prefix}_boot_{sfx}",
                                       default=bool(defaults["bootstrap"]))
            else:
                bootstrap = False
                st.caption("Snapshot training uses all training rows; diversity comes from the cyclic "
                           "learning-rate schedule.")
    out = {"hidden_layer_sizes": layers, "epochs": int(epochs), "alpha": float(alpha),
           "batch_size": int(batch), "random_state": _rs(task, prefix)}
    if n_members:
        out.update({"n_members": int(count), "learning_rate": float(lr), "bootstrap": bool(bootstrap)})
    else:
        out.update({"n_cycles": int(count), "epochs_per_cycle": int(epochs)})
        if "eta_max" in locals():
            out.update({"eta_max": float(eta_max), "eta_min": float(eta_min)})
        else:  # pragma: no cover - controls are always rendered
            out.update({"eta_max": float(defaults["eta_max"]), "eta_min": float(defaults["eta_min"])})
    return out


def _architecture_controls(task: str, key: str, split: dict) -> dict:
    st.session_state["_ens_adv_nfeat"] = split["X_train"].shape[1]
    if key == "rf_feature_subsampling":
        return _rf_sub_controls(task)
    if key == "rotation_forest":
        return _rotation_controls(task)
    if key == "balanced_random_forest":
        return _balanced_rf_controls(task)
    if key == "easy_ensemble":
        return _easy_controls(task)
    if key == "rusboost":
        return _rusboost_controls(task)
    if key == "snapshot_ensemble":
        params = _layers_controls(task, "ens_adv_snap", default_params(key, task), cycles=True)
        if params["eta_min"] >= params["eta_max"]:
            st.error("η_min must be smaller than η_max for the cosine cycle to anneal.")
            return None
        return params
    if key == "deep_ensemble":
        return _layers_controls(task, "ens_adv_deep", default_params(key, task), n_members=True)
    raise KeyError(key)


def _mechanism_tabs(bundle, key: str, task: str) -> list[tuple[str, callable]]:
    tabs: list[tuple[str, callable]] = []
    if key == "rf_feature_subsampling":
        tabs += [
            ("Feature subsampling & bootstrap", lambda: selection_panel(bundle, "ens_adv")),
            ("Members vs ensemble", lambda: member_table_panel(bundle, "ens_adv")),
            ("Diversity: disagreement / correlation", lambda: diversity_panel(bundle, "ens_adv")),
            ("Decision boundaries: members vs forest", lambda: member_boundaries_panel(bundle, "ens_adv")),
        ]
    elif key == "rotation_forest":
        tabs.append(("PCA rotation mechanism", lambda: rotation_forest_panel(bundle, "ens_adv")))
    elif key == "balanced_random_forest":
        tabs += [
            ("Class imbalance & per-class recall", lambda: imbalance_overview_panel(bundle, "ens_adv")),
            ("Members vs ensemble", lambda: member_table_panel(bundle, "ens_adv")),
            ("Diversity: disagreement / correlation", lambda: diversity_panel(bundle, "ens_adv")),
        ]
    elif key == "easy_ensemble":
        tabs += [
            ("Class imbalance & per-class recall", lambda: imbalance_overview_panel(bundle, "ens_adv")),
            ("Members vs ensemble", lambda: member_table_panel(bundle, "ens_adv")),
        ]
    elif key == "rusboost":
        tabs += [
            ("Class imbalance & per-class recall", lambda: imbalance_overview_panel(bundle, "ens_adv")),
            ("Boosting weights & errors", lambda: rusboost_weights_panel(bundle, "ens_adv")),
            ("Weak learners vs ensemble", lambda: member_table_panel(bundle, "ens_adv")),
        ]
    elif key == "snapshot_ensemble":
        tabs += [
            ("Cosine cycles & saved snapshots", lambda: snapshot_panel(bundle, "ens_adv")),
            ("Members vs ensemble", lambda: member_table_panel(bundle, "ens_adv")),
        ]
    elif key == "deep_ensemble":
        tabs += [
            ("Deep ensemble & uncertainty", lambda: deep_ensemble_panel(bundle, "ens_adv")),
            ("Members vs ensemble", lambda: member_table_panel(bundle, "ens_adv")),
        ]
    return tabs


def render() -> None:
    page_header(
        "Advanced Ensembles",
        "Explore ensembles beyond the core families: random-feature forests, PCA-rotated forests, "
        "class-balanced ensembles for imbalanced classification, and neural network ensembles with "
        "snapshot cycling and disagreement-based uncertainty.",
    )
    bundle_in = dataset_bar(
        "ens_adv", task=None,
        caption="Imbalance-focused methods (Balanced RF, EasyEnsemble, RUSBoost) appear only for "
                "classification; every other technique supports classification and regression.",
    )
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    task = split["task"]
    is_cls = task == "Classification"
    sfx = task[:3]
    specs = techniques_for_family(FAMILY_ADVANCED, task)
    status = optional_dependency_status()

    section(
        "Technique & hyperparameters",
        "Each card below exposes only the controls that matter for the selected method. Custom "
        "educational implementations are labelled explicitly; no optional library is silently "
        "substituted.",
    )
    with st.container(border=True):
        options = [s.name for s in specs]
        selected_label = p_selectbox("Technique", options, key=f"ens_adv_tech_{sfx}", default=options[0])
        spec = next(s for s in specs if s.name == selected_label)
        key = spec.key
        if key in {"balanced_random_forest", "easy_ensemble", "rusboost"}:
            st.caption("Uses imbalanced-learn when available; otherwise a clearly-labelled educational "
                       "fallback is used. The 'Implementation used' value below states which one ran.")
        if key in {"snapshot_ensemble", "deep_ensemble"}:
            st.caption("Educational neural ensemble built from scikit-learn MLPs; not a PyTorch "
                       "implementation. See the technique's mathematical reference and mechanism tab.")
    params = _architecture_controls(task, key, split)
    if params is None:
        return

    clicked = bool(training_panel(
        "ens_adv_train", f"Train {spec.name}",
        note="Trained on the shared scaled training split; the test split is used only for evaluation.",
    ))
    bundle = train_with_feedback("ens_adv", key, params, split, clicked=clicked,
                                 spinner=f"Training {spec.name} ...")
    if bundle is None:
        optional_libraries_expander()
        return
    technique_intuition(key)

    est = bundle.estimator
    impl = getattr(est, "_ensemble_impl_note", bundle.extras.get("implementation", "-"))
    metric_row([
        ("Technique", spec.name),
        ("Members / snapshots / networks",
         str(getattr(est, "n_estimators", len(getattr(est, "snapshots_", getattr(est, "estimators_", []))))
             if not (is_cls and key in {"easy_ensemble"}) else getattr(est, "n_estimators", "-"))),
        (f"Test {analysis.primary_metric_name(task)}", f"{analysis.primary_metric(bundle.metrics, task):.4f}"),
        (f"Train {analysis.primary_metric_name(task)}",
         f"{analysis.primary_metric_from_arrays(bundle.y_train, bundle.y_pred_train, task):.4f}"),
        ("Implementation", str(impl).split(":")[0][:44]),
    ])
    if key in {"rotation_forest", "snapshot_ensemble", "deep_ensemble"}:
        callout(
            f"**Implementation:** {impl}\n\n"
            f"**Complexity:** {analysis.describe_complexity(est)}",
            "warning" if "Educational" in str(impl) or "educational" in str(impl) else "info",
        )
    elif "Fallback" in str(impl) or "fallback" in str(impl).lower():
        callout(f"**Implementation:** {impl}", "warning")
    else:
        st.caption(f"**Implementation used:** {impl}  ·  **Complexity:** {analysis.describe_complexity(est)}")

    if key == "snapshot_ensemble":
        st.caption("Tip: open **Cosine cycles & saved snapshots** to see the learning-rate schedule, "
                   "training loss, and every saved snapshot's real test score.")
    elif key == "deep_ensemble":
        st.caption("Tip: open **Deep ensemble & uncertainty** to see each network's test score and how "
                   "member disagreement relates to errors.")
    elif key in {"balanced_random_forest", "easy_ensemble", "rusboost"}:
        st.caption("Because accuracy hides minority-class failures on imbalanced data, judge these models "
                   "with per-class recall, macro F1, PR curves and the confusion matrix as well.")

    section(
        "Results & mechanism views",
        "Every tab is computed from the fitted estimator and the shared split. Standard diagnostics "
        "(confusion/ROC, importance where available, learning curve) follow the mechanism tabs.",
    )
    extra = _mechanism_tabs(bundle, key, task)
    include_importance = key in {"rf_feature_subsampling", "balanced_random_forest"}
    extra += ensemble_extra_tabs(
        bundle, "ens_adv", include_importance=include_importance, include_confusion=True,
        include_roc=True, include_learning=True,
    )
    render_results(bundle, "ens_adv", extra_tabs=extra)

    explain_technique(key)
    concept_reference(["Ensemble learning", "Bootstrap sampling", "Random feature selection",
                       "Bias-variance trade-off", "Class imbalance"])
    optional_libraries_expander()

    with st.expander("Fitted hyperparameters & reproducibility", expanded=False):
        from utils.ui import show_dataframe
        show_dataframe(analysis.param_table(bundle.extras.get("params", params)))
