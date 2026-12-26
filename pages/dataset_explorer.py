"""Dataset Explorer - load, inspect and configure the shared dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.datasets import CLASSIFICATION_DATASETS, REGRESSION_DATASETS, load_uploaded_csv
from utils.state_manager import (
    activate_dataset_label,
    add_custom_dataset,
    builtin_label,
    current_dataset_label,
    get_data_bundle,
    get_data_config,
    get_dataset_options,
    infer_task,
    load_builtin_frame,
    p_multiselect,
    p_number_input,
    p_selectbox,
    p_set,
    p_slider,
    p_state,
    p_text_input,
    set_dataframe,
    split_bundle,
)
from utils.ui import callout, config_controls, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2
from utils.synthetic import (
    CLASSIFICATION_GENERATORS,
    PRESETS,
    REGRESSION_GENERATORS,
    equation_text,
    generate_dataset,
    store_generated,
)


def _flash(message: str) -> None:
    st.session_state["de_flash"] = message


def _sync_active_label() -> None:
    label = current_dataset_label()
    if label:
        p_set("de_active_dataset", label)


def _reset_column_editors(df: pd.DataFrame, target: str, features: list) -> None:
    """Prepare the persisted column-editor values for the active dataset."""
    st.session_state["p_de_active_target"] = target
    opts = [c for c in df.columns if c != target]
    st.session_state["p_de_active_features"] = [f for f in features if f in opts]
    task = st.session_state.get("task_type") or "Classification"
    st.session_state["p_de_active_task"] = task


def _load_builtin(task: str, name: str) -> None:
    try:
        df = load_builtin_frame(task, name)
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        return
    target = df.columns[-1]
    features = list(df.columns[:-1])
    set_dataframe(df, name, target, features, task, source="builtin")
    p_set("de_active_task", task)
    _sync_active_label()
    _flash(f"Loaded **{name}** ({len(df):,} rows × {len(features)} features).")


def _render_builtin_tab() -> None:
    task = p_selectbox("Task type", ["Classification", "Regression"], key="de_task", default="Classification")
    if task == "Regression":
        name = p_selectbox("Dataset", REGRESSION_DATASETS, key="de_reg", default=REGRESSION_DATASETS[0])
    else:
        name = p_selectbox("Dataset", CLASSIFICATION_DATASETS, key="de_clf", default=CLASSIFICATION_DATASETS[0])
    st.caption("Classification datasets: Iris, Breast Cancer, Wine, Digits, Make Moons, Make Circles, Synthetic "
               "Classification. Regression: Diabetes, Synthetic Linear, Synthetic Nonlinear. Make Moons / Circles / "
               "Synthetic are generated with a fixed seed so results are reproducible.")
    if st.button("Load dataset into the shared workspace", key="de_load_builtin", type="primary"):
        _load_builtin(task, name)
        st.rerun()


def _render_upload_tab() -> None:
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="de_uploader")
    if uploaded is None:
        st.caption("Upload a CSV with a header row. After uploading you pick the target column, the feature columns "
                   "and whether the task is classification or regression. The uploaded data then becomes the active "
                   "dataset for every page (and stays available in the dataset selector).")
        return
    df_up = load_uploaded_csv(uploaded)
    if df_up is None:
        st.error("Could not parse the CSV file. Please check the file format.")
        return
    st.success(f"Uploaded **{uploaded.name}** - {df_up.shape[0]:,} rows × {df_up.shape[1]} columns.")
    cols = list(df_up.columns)
    c1, c2, c3 = st.columns([1.3, 2.2, 1.1])
    with c1:
        target = st.selectbox("Target column", cols, index=len(cols) - 1, key="de_csv_target")
    feat_opts = [c for c in cols if c != target]
    with c2:
        features = st.multiselect("Feature columns", feat_opts, default=feat_opts, key="de_csv_features")
    inferred = infer_task(df_up[target])
    with c3:
        task = st.selectbox("Task type", ["Classification", "Regression"], index=["Classification", "Regression"].index(inferred),
                            key="de_csv_task")
    if st.button("Use this dataset everywhere", key="de_csv_use", type="primary"):
        if not features:
            st.error("Select at least one feature column.")
            return
        add_custom_dataset(df_up, uploaded.name, target, features, task)
        _sync_active_label()
        _flash(f"Registered **{uploaded.name}** as a shared custom dataset with {len(features)} feature(s).")
        st.rerun()


def _set_preset_values(name: str) -> None:
    preset = PRESETS[name]
    params = preset["params"]
    p_set("synth_task", preset["task"])
    p_set("synth_generator", preset["generator"])
    p_set("synth_n_samples", int(params.get("n_samples", 300)))
    p_set("synth_n_features", int(params.get("n_features", 2)))
    p_set("synth_random_state", int(params.get("random_state", 42)))
    p_set("synth_n_vis", int(params.get("n_vis_features", min(2, int(params.get("n_features", 2))))))
    for key in ("n_informative", "n_redundant", "n_repeated", "n_classes",
                "n_clusters_per_class", "n_centers", "n_targets"):
        if key in params:
            p_set(f"synth_{key}", int(params[key]))
    for key in ("class_sep", "flip_y", "cluster_std", "center_box", "noise", "factor", "bias"):
        if key in params:
            p_set(f"synth_{key}", float(params[key]))
    if "weights" in params:
        weights = params["weights"]
        if isinstance(weights, list):
            for i, w in enumerate(weights):
                p_set(f"synth_w_{i}", float(w))
        else:
            p_set("synth_weights", str(weights))
    if "weights" in params and "n_centers" in params:
        # Blob presets may also use class weights.
        pass
    # Keep the shared preset selector in sync with the chosen algorithm.
    p_set("synth_preset_select", name)


def _render_generated_preview() -> None:
    last = st.session_state.get("synth_last")
    meta = None
    name = None
    df_prev = None
    active_meta = st.session_state.get("dataset_metadata") or {}
    if isinstance(active_meta, dict) and active_meta.get("kind") == "synthetic":
        meta = active_meta
        name = st.session_state.get("dataset_name")
        df_prev = st.session_state.get("dataset")
    elif isinstance(last, dict):
        name = last.get("name")
        meta = last.get("metadata")
        entry = (st.session_state.get("custom_datasets") or {}).get(name)
        if entry is not None:
            df_prev = entry.get("df")
    if not isinstance(meta, dict) or not meta:
        return
    st.markdown("#### Generated dataset details")
    task = meta.get("task", "-")
    features = meta.get("feature_names") or []
    rows = len(df_prev) if df_prev is not None else "-"
    metric_row([
        ("Dataset", str(name or "-")),
        ("Task", task),
        ("Samples", f"{rows:,}" if isinstance(rows, int) else rows),
        ("Features", str(len(features))),
        ("Noise", str(meta.get("noise", "-"))),
        ("Random state", str(meta.get("random_state", "-"))),
    ])
    st.caption(
        f"Generator: **{meta.get('generator', '-')}** · target column: `{meta.get('target', '-')}` · "
        f"features: {', '.join(f'`{f}`' for f in features[:12])}"
        + (" ..." if len(features) > 12 else "")
    )
    if meta.get("visual_features"):
        st.caption("Default visualisation features: " + ", ".join(f"`{f}`" for f in meta["visual_features"]))
    if task == "Classification":
        counts = meta.get("class_counts") or {}
        if counts:
            show_dataframe(pd.DataFrame({
                "Class": list(counts.keys()),
                "Rows": list(counts.values()),
                "Share (%)": [round(v / max(sum(counts.values()), 1) * 100, 2) for v in counts.values()],
            }))
    else:
        coef = meta.get("true_coef") or []
        if coef:
            wdf = pd.DataFrame({"Feature": features[:len(coef)], "True coefficient": coef})
            show_dataframe(wdf.round(4))
            st.latex(r"y = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b + \epsilon")
            st.markdown(f"**True equation:** `{equation_text(meta)}` · intercept **b = {float(meta.get('intercept', 0.0)):.4f}**")
            st.caption("The noise term ε is drawn from a Gaussian with standard deviation equal to the configured "
                       "noise level; set noise to 0 for a deterministic target.")
    params = meta.get("params") or {}
    if params:
        with st.expander("Generator configuration", expanded=False):
            show_dataframe(pd.DataFrame({"Parameter": list(params.keys()),
                                         "Value": [str(v) for v in params.values()]}))
    if df_prev is not None:
        st.markdown("**Data preview (first 10 rows)**")
        show_dataframe(df_prev.head(10))


def _render_synthetic_tab() -> None:
    st.markdown("**Generate a dataset mathematically**")
    st.caption("The generated rows become a real pandas DataFrame in the shared dataset manager, so they work "
               "with every compatible algorithm, the Dataset Explorer and the Data Space Explorer.")
    preset_names = ["None"] + list(PRESETS.keys())
    c1, c2 = st.columns([1.5, 1])
    with c1:
        preset_name = p_selectbox("Algorithm preset", preset_names, key="synth_preset_select", default="None",
                                  help="Pre-fills real generator parameters for an algorithm. Everything stays editable.")
    with c2:
        st.write("")
        apply_preset = st.button("Load preset settings", key="synth_apply_preset", width="stretch",
                                 disabled=preset_name == "None")
    if apply_preset and preset_name != "None":
        _set_preset_values(preset_name)
        st.rerun()

    task = p_selectbox("Task type", ["Classification", "Regression"], key="synth_task", default="Classification")
    if task == "Classification":
        generator = p_selectbox("Generator", CLASSIFICATION_GENERATORS, key="synth_generator",
                                default="Make Classification")
        fixed_features = generator in ("Make Moons", "Make Circles")
        c1, c2, c3 = st.columns(3)
        with c1:
            n_samples = p_number_input("Number of samples", key="synth_n_samples", default=300,
                                       min_value=10, max_value=5000, step=10)
        with c2:
            if fixed_features:
                n_features = 2
                st.markdown("**Number of features**")
                st.caption("Fixed at 2 by this generator.")
            else:
                n_features = p_number_input("Number of features", key="synth_n_features", default=2,
                                            min_value=1, max_value=30, step=1)
        with c3:
            random_state = p_number_input("Random state", key="synth_random_state", default=42, step=1)
        params: dict = {"n_samples": int(n_samples), "n_features": int(n_features),
                        "random_state": int(random_state)}
        if generator == "Make Classification":
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                params["n_informative"] = p_number_input(
                    "Informative features", key="synth_n_informative", default=min(2, int(n_features)),
                    min_value=1, max_value=int(n_features), step=1)
            with c2:
                params["n_redundant"] = p_number_input(
                    "Redundant features", key="synth_n_redundant", default=0,
                    min_value=0, max_value=max(0, int(n_features) - 1), step=1)
            with c3:
                params["n_repeated"] = p_number_input(
                    "Repeated features", key="synth_n_repeated", default=0,
                    min_value=0, max_value=max(0, int(n_features) - 1), step=1)
            with c4:
                params["n_classes"] = p_number_input(
                    "Number of classes", key="synth_n_classes", default=2,
                    min_value=2, max_value=min(10, max(2, int(n_samples) // 2)), step=1)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                params["n_clusters_per_class"] = p_number_input(
                    "Clusters per class", key="synth_n_clusters_per_class", default=1,
                    min_value=1, max_value=5, step=1)
            with c2:
                params["class_sep"] = p_slider("Class separation", 0.1, 10.0, key="synth_class_sep",
                                               default=1.0, step=0.1)
            with c3:
                params["flip_y"] = p_slider("Label noise (flip_y)", 0.0, 0.5, key="synth_flip_y",
                                            default=0.01, step=0.01)
            with c4:
                params["weights"] = p_text_input(
                    "Class weights (comma-separated)", key="synth_weights", default="",
                    help=f"Optional relative weights for the {params['n_classes']} classes; blank = balanced.")
        elif generator == "Make Blobs":
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                params["n_centers"] = p_number_input(
                    "Number of centers / classes", key="synth_n_centers", default=3,
                    min_value=2, max_value=min(10, max(2, int(n_samples) // 5)), step=1)
            with c2:
                params["cluster_std"] = p_slider("Cluster standard deviation", 0.05, 5.0,
                                                 key="synth_cluster_std", default=1.0, step=0.05)
            with c3:
                params["center_box"] = p_slider("Cluster separation", 1.0, 20.0, key="synth_center_box",
                                                default=5.0, step=0.5,
                                                help="Centers are drawn inside [-separation, +separation].")
            with c4:
                params["weights"] = p_text_input(
                    "Class weights (comma-separated)", key="synth_weights", default="",
                    help=f"Optional sample shares for the {params['n_centers']} centers; blank = balanced.")
        elif generator == "Make Moons":
            c1, c2 = st.columns(2)
            with c1:
                params["noise"] = p_slider("Noise level", 0.0, 1.0, key="synth_noise", default=0.2, step=0.01)
            with c2:
                params["n_vis_features"] = 2
                st.markdown("**Classes / features**")
                st.caption("Two interleaving half-circles with 2 features and 2 classes.")
            params["n_vis_features"] = 2
        else:  # Make Circles
            c1, c2, c3 = st.columns(3)
            with c1:
                params["noise"] = p_slider("Noise level", 0.0, 1.0, key="synth_noise", default=0.1, step=0.01)
            with c2:
                params["factor"] = p_slider("Inner / outer radius factor", 0.1, 0.9, key="synth_factor",
                                            default=0.5, step=0.05)
            with c3:
                params["n_vis_features"] = 2
                st.markdown("**Classes / features**")
                st.caption("Two concentric circles with 2 features and 2 classes.")
        if not fixed_features:
            n_vis = p_number_input(
                "Features used for visualisation", key="synth_n_vis",
                default=min(2, int(n_features)), min_value=1, max_value=int(n_features), step=1,
                help="The first N feature columns recommended as the visualisation slice; all features still "
                     "remain in the dataset.")
            params["n_vis_features"] = int(n_vis)
        else:
            params["n_vis_features"] = 2
    else:
        generator = p_selectbox("Generator", REGRESSION_GENERATORS, key="synth_generator",
                                default="Make Regression")
        c1, c2, c3 = st.columns(3)
        with c1:
            n_samples = p_number_input("Number of samples", key="synth_n_samples", default=200,
                                       min_value=5, max_value=5000, step=10)
        with c2:
            max_feats = 8 if generator == "Custom Linear Regression" else 30
            n_features = p_number_input("Number of features", key="synth_n_features", default=1,
                                        min_value=1, max_value=max_feats, step=1)
        with c3:
            random_state = p_number_input("Random state", key="synth_random_state", default=42, step=1)
        params = {"n_samples": int(n_samples), "n_features": int(n_features),
                  "random_state": int(random_state)}
        if generator == "Make Regression":
            c1, c2, c3 = st.columns(3)
            with c1:
                params["n_informative"] = p_number_input(
                    "Informative features", key="synth_n_informative", default=int(n_features),
                    min_value=1, max_value=int(n_features), step=1)
            with c2:
                params["n_targets"] = p_number_input("Number of targets", key="synth_n_targets", default=1,
                                                     min_value=1, max_value=3, step=1)
            with c3:
                params["noise"] = p_number_input("Noise level (std of ε)", key="synth_noise", default=10.0,
                                                 min_value=0.0, max_value=1000.0, step=1.0)
            c1, c2 = st.columns(2)
            with c1:
                params["bias"] = p_number_input("Bias / intercept", key="synth_bias", default=0.0,
                                                min_value=-1000.0, max_value=1000.0, step=1.0)
            with c2:
                n_vis = p_number_input(
                    "Features used for visualisation", key="synth_n_vis", default=min(2, int(n_features)),
                    min_value=1, max_value=int(n_features), step=1)
                params["n_vis_features"] = int(n_vis)
            if int(params["n_targets"]) > 1:
                st.caption("Multiple targets are generated as separate target columns (`target_1`, `target_2`, ...); "
                           "`target_1` is the active target and the others remain available in the Dataset Explorer.")
        else:
            st.markdown("**Feature weights**")
            weights = []
            weight_cols = st.columns(min(4, int(n_features)))
            for i in range(int(n_features)):
                with weight_cols[i % len(weight_cols)]:
                    weights.append(p_number_input(f"w{i + 1}", key=f"synth_w_{i}", default=1.0,
                                                  min_value=-100.0, max_value=100.0, step=0.1))
            params["weights"] = [float(w) for w in weights]
            c1, c2, c3 = st.columns(3)
            with c1:
                params["bias"] = p_number_input("Bias / intercept", key="synth_bias", default=0.0,
                                                min_value=-1000.0, max_value=1000.0, step=0.1)
            with c2:
                params["noise"] = p_number_input("Noise level (std of ε)", key="synth_noise", default=1.0,
                                                 min_value=0.0, max_value=1000.0, step=0.1)
            with c3:
                n_vis = p_number_input(
                    "Features used for visualisation", key="synth_n_vis", default=min(2, int(n_features)),
                    min_value=1, max_value=int(n_features), step=1)
                params["n_vis_features"] = int(n_vis)
            terms = " + ".join(f"({float(w):g})·x{i + 1}" for i, w in enumerate(weights))
            st.caption(f"Target formula: y = {terms} + ({float(params['bias']):g}) + ε, "
                       "with xᵢ ~ Normal(0, 1) and ε ~ Normal(0, noise²).")

    if st.button("Generate dataset", key="synth_generate", type="primary"):
        try:
            spec = generate_dataset(task, generator, params)
            store_generated(spec)
            _sync_active_label()
            st.session_state["synth_last"] = {
                "name": spec["name"], "metadata": spec["metadata"], "task": spec["task"],
            }
            st.success(f"Generated **{spec['name']}** with {len(spec['df']):,} rows and "
                       f"{len(spec['features'])} feature(s). It is now the active shared dataset.")
        except Exception as exc:
            st.error(f"Could not generate dataset: {exc}")

    _render_generated_preview()


def _render_active_controls() -> dict | None:
    options = get_dataset_options()
    if not options:
        st.warning("No datasets available.")
        return None
    current = current_dataset_label()
    if current not in options:
        current = options[0]
        activate_dataset_label(current)
        current = current_dataset_label() or options[0]
    sel = p_selectbox("Active dataset (shared by every page)", options, key="de_active_dataset", default=current,
                      on_change=lambda: activate_dataset_label(st.session_state.get("p_de_active_dataset")))
    if sel != current:
        activate_dataset_label(sel)

    bundle = get_data_bundle()
    if bundle is None:
        st.warning("The active dataset has no usable target/feature columns.")
        return None
    df = st.session_state.dataset
    target = bundle["target"]
    features = bundle["features"]

    tag = (st.session_state.get("dataset_source"), st.session_state.get("dataset_name"), target, tuple(features))
    if st.session_state.get("_de_edit_tag") != tag:
        _reset_column_editors(df, target, features)
        st.session_state["_de_edit_tag"] = tag

    st.markdown("**Feature & target selection for the active dataset**")
    c1, c2, c3, c4 = st.columns([1.1, 1.9, 0.9, 0.9])
    with c1:
        new_target = p_selectbox("Target column", list(df.columns), key="de_active_target", default=target)
    feat_opts = [c for c in df.columns if c != new_target]
    stored_feats = [f for f in (p_state("de_active_features", features) or []) if f in feat_opts]
    if not stored_feats:
        stored_feats = [f for f in features if f in feat_opts] or feat_opts
    with c2:
        new_features = p_multiselect("Feature columns", feat_opts, key="de_active_features", default=stored_feats)
    with c3:
        new_task = p_selectbox("Task type", ["Classification", "Regression"], key="de_active_task",
                               default=st.session_state.get("task_type") or "Classification")
    with c4:
        st.write("")
        apply = st.button("Apply selection", key="de_apply_columns", type="primary", width="stretch")
    st.caption("Categorical features are encoded and missing feature values are median-imputed automatically before "
               "modelling. Changing the target/features/task here updates the shared dataset used by every page.")
    if apply:
        if not new_features:
            st.error("Select at least one feature column.")
        elif new_target in new_features:
            st.error("The target column cannot also be a feature.")
        else:
            source = st.session_state.get("dataset_source", "builtin")
            name = st.session_state.get("dataset_name") or "dataset"
            changed_columns = (new_target != target or list(new_features) != list(features))
            cols = [new_target] + list(new_features)
            work = df[cols].copy()
            if source == "custom":
                registry = st.session_state.get("custom_datasets", {})
                entry = registry.get(name)
                if entry is not None:
                    entry["df"] = work
                    entry["target"] = new_target
                    entry["features"] = list(new_features)
                    entry["task"] = new_task
                    new_meta = None if changed_columns else entry.get("metadata")
                    entry["metadata"] = new_meta
                else:
                    new_meta = None
                set_dataframe(work, name, new_target, list(new_features), new_task,
                              source="custom", metadata=new_meta)
            elif new_task != st.session_state.get("task_type") or new_target != target or \
                    list(new_features) != list(features):
                # Built-in with a modified selection: register as a custom dataset so it stays selectable.
                custom_name = f"{name} (custom)"
                add_custom_dataset(work, custom_name, new_target, list(new_features), new_task)
            _sync_active_label()
            st.session_state["_de_edit_tag"] = None
            _flash(f"Applied selection: target `{new_target}`, {len(new_features)} feature(s), task {new_task}.")
            st.rerun()
    return get_data_bundle()


def _explore(bundle: dict) -> None:
    df_all = st.session_state.dataset
    source = st.session_state.get("dataset_source", "builtin")
    meta = bundle.get("metadata") or {}
    if source == "custom" and meta.get("kind") == "synthetic":
        kind = f"Synthetic · {meta.get('generator', 'generator')}"
    elif source == "custom":
        kind = "Uploaded CSV / derived"
    else:
        kind = "Built-in"
    st.markdown(f"### Exploring `{bundle['name']}`")
    st.caption(f"{kind} · task **{bundle['task']}** · target `{bundle['target']}` · "
               f"{len(bundle['features'])} selected feature(s): {', '.join(bundle['features'])}")

    section("Overview", "Shape, data quality and selected columns.")
    n_missing = int(df_all.isna().sum().sum())
    n_dup = int(df_all.duplicated().sum())
    numeric_cols = list(df_all.select_dtypes(include=np.number).columns)
    cat_cols = [c for c in df_all.columns if c not in numeric_cols]
    metric_row([
        ("Rows", f"{len(df_all):,}"),
        ("Columns", f"{df_all.shape[1]}"),
        ("Numeric / categorical", f"{len(numeric_cols)} / {len(cat_cols)}"),
        ("Missing cells", f"{n_missing:,}"),
        ("Duplicate rows", f"{n_dup:,}"),
        ("Features used", f"{len(bundle['features'])}"),
    ])
    if n_missing == 0 and n_dup == 0:
        callout("The raw data is complete: no missing cells and no duplicate rows. Feature values that are missing "
                "or categorical are still prepared automatically for modelling (median imputation, ordinal encoding).",
                "success")
    elif n_missing:
        callout(f"{n_missing:,} missing cell(s) detected. Feature columns are median-imputed and non-numeric features "
                "are ordinal-encoded when the shared bundle is built; see *Data Preprocessing* to compare strategies.",
                "info")
    if n_dup:
        callout(f"{n_dup:,} exact duplicate row(s) detected. Duplicates leak between train and test splits - consider "
                "removing them (deduplication is demonstrated on the *Data Preprocessing* page).", "warning")

    with st.expander("First 10 rows", expanded=False):
        show_dataframe(df_all.head(10))
    c1, c2 = st.columns([1, 1])
    with c1:
        with st.expander("Column data types", expanded=False):
            show_dataframe(pd.DataFrame({"Column": df_all.columns, "Dtype": [str(d) for d in df_all.dtypes],
                                         "Missing": df_all.isna().sum().values,
                                         "Unique": [int(df_all[c].nunique(dropna=True)) for c in df_all.columns]}))
    with c2:
        with st.expander("Missing values per column", expanded=False):
            miss = df_all.isna().sum()
            if int(miss.sum()) == 0:
                st.write("No missing values in any column.")
            else:
                show_dataframe(pd.DataFrame({"Column": miss.index, "Missing": miss.values,
                                             "Percent": (miss.values / len(df_all) * 100).round(2)}))
    with st.expander("Descriptive statistics (numeric columns)", expanded=False):
        desc = df_all[numeric_cols].describe().T
        desc["skew"] = df_all[numeric_cols].skew()
        show_dataframe(desc.round(3))
    if cat_cols:
        with st.expander("Categorical column summary", expanded=False):
            rows = []
            for c in cat_cols:
                vc = df_all[c].value_counts()
                rows.append({"Column": c, "Unique values": int(df_all[c].nunique(dropna=True)),
                             "Most frequent": str(vc.index[0]) if len(vc) else "-",
                             "Most frequent count": int(vc.iloc[0]) if len(vc) else 0})
            show_dataframe(pd.DataFrame(rows))

    if meta.get("kind") == "synthetic":
        _render_generated_preview()

    section("Target distribution", f"`{bundle['target']}` as used by every model page.")
    tgt = df_all[bundle["target"]]
    if bundle["task"] == "Classification":
        render_chart(v2.class_distribution_chart(tgt.dropna().values, title=f"Class distribution of {bundle['target']}",
                                                 height=340), key="de_target_dist")
        vc = tgt.value_counts(normalize=True)
        if len(vc) >= 2:
            imbalance = float(vc.max() / max(vc.min(), 1e-12))
            if imbalance > 2.5:
                callout(f"Class imbalance: the largest class has {imbalance:.1f}× the rows of the smallest. Accuracy "
                        "alone can be misleading here - look at precision/recall/F1 and the confusion matrix, and see "
                        "SMOTE on the Data Preprocessing page.", "warning")
    else:
        render_chart(v2.feature_histogram(df_all, bundle["target"], nbins=35, title=f"Distribution of {bundle['target']}",
                                          height=340), key="de_target_dist")

    section("Correlations & outliers", "Linear relationships between numeric columns and IQR outlier hints.")
    if len(numeric_cols) >= 2:
        render_chart(v2.correlation_heatmap(df_all, numeric_cols, title="Correlation matrix (raw numeric columns)",
                                            height=min(620, 200 + 42 * len(numeric_cols))), key="de_corr")
        st.caption("Correlation r ∈ [−1, 1] measures linear association. Dark red/blue pairs are strong candidates "
                   "for redundancy; correlation does not imply causation and misses non-linear relationships.")
    else:
        st.info("Need at least two numeric columns for a correlation heatmap.")
    rows = []
    for c in numeric_cols:
        vals = df_all[c].dropna().astype(float).values
        if len(vals) < 4:
            continue
        q1, q3 = np.percentile(vals, [25, 75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = int(np.sum((vals < lo) | (vals > hi)))
        if out:
            rows.append({"Feature": c, "Q1": q1, "Q3": q3, "Lower fence": lo, "Upper fence": hi,
                         "Values outside": out, "Percent": round(out / len(vals) * 100, 2)})
    if rows:
        show_dataframe(pd.DataFrame(rows).round(3))
        st.caption("IQR rule: values below Q1 − 1.5·IQR or above Q3 + 1.5·IQR are flagged. Flags are hints, not "
                   "errors - some datasets legitimately contain extreme values.")
    else:
        st.caption("IQR outlier check: no values fall outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR].")

    section("Split & scaling preview", "These controls are the shared configuration used by every algorithm page.")
    config_controls("cfg")
    prev = split_bundle(bundle)
    if prev is None:
        st.info("The current configuration cannot be split (check that enough rows remain).")
        return
    metric_row([
        ("Training rows", f"{prev['n_train']:,}"),
        ("Test rows", f"{prev['n_test']:,}"),
        ("Features (model input)", f"{len(bundle['features'])}"),
        ("Test size", f"{prev['test_size']:.0%}"),
        ("Random state", f"{prev['random_state']}"),
        ("Scaling", str(prev["scaling"])),
    ])
    if bundle["task"] == "Classification":
        classes = list(bundle["classes"] or [])
        tr = np.bincount(np.asarray(prev["y_train"]).astype(int), minlength=len(classes))
        te = np.bincount(np.asarray(prev["y_test"]).astype(int), minlength=len(classes))
        tab = pd.DataFrame({"Class": [str(c) for c in classes], "Train rows": tr, "Test rows": te,
                            "Train share": (tr / max(len(prev["y_train"]), 1) * 100).round(1),
                            "Test share": (te / max(len(prev["y_test"]), 1) * 100).round(1)})
        show_dataframe(tab)
        st.caption("Stratified splitting keeps the class proportions in train and test approximately equal "
                   "(when every class has at least two rows)." if prev["stratify"]
                   else "Stratification is off (or not possible for this class distribution), so class proportions may "
                        "differ slightly between train and test.")
    else:
        st.caption(f"Target `{bundle['target']}` - train mean {np.mean(prev['y_train']):.3f}, test mean "
                   f"{np.mean(prev['y_test']):.3f}.")

    st.markdown("**Next steps:** open the *Data Space Explorer* to visualise this dataset in 2D/3D, pick any "
                "algorithm page to train on it, or use *Data Preprocessing* to build a cleaned, balanced dataset.")


def render() -> None:
    page_header(
        "Dataset Explorer",
        "The single place where datasets are loaded, inspected and configured. Whatever you pick here becomes the "
        "shared dataset used by every page: same target, same features, same split and scaling.",
    )

    flash = st.session_state.pop("de_flash", None)
    if flash:
        st.success(flash)

    tabs = st.tabs(["Active dataset & features", "Built-in datasets", "Upload CSV", "Generate synthetic"])
    with tabs[3]:
        with st.container(border=True):
            _render_synthetic_tab()
    with tabs[1]:
        with st.container(border=True):
            _render_builtin_tab()
    with tabs[2]:
        with st.container(border=True):
            _render_upload_tab()
    with tabs[0]:
        with st.container(border=True):
            bundle = _render_active_controls()

    if bundle is None:
        return
    _explore(bundle)


if __name__ == "__main__":
    render()
