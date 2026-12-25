"""Dataset Explorer — load, inspect and configure the shared dataset."""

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
    p_selectbox,
    p_set,
    p_state,
    set_dataframe,
    split_bundle,
)
from utils.ui import callout, config_controls, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2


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
    st.success(f"Uploaded **{uploaded.name}** — {df_up.shape[0]:,} rows × {df_up.shape[1]} columns.")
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
                set_dataframe(work, name, new_target, list(new_features), new_task, source="custom")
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
    kind = "Custom CSV / derived" if source == "custom" else "Built-in"
    st.markdown(f"### Exploring `{bundle['name']}`")
    st.caption(f"{kind} · task **{bundle['task']}** · target `{bundle['target']}` · "
               f"{len(bundle['features'])} selected feature(s): {', '.join(bundle['features'])}")

    # ---- Overview -------------------------------------------------------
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
        callout(f"{n_dup:,} exact duplicate row(s) detected. Duplicates leak between train and test splits — consider "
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
                             "Most frequent": str(vc.index[0]) if len(vc) else "—",
                             "Most frequent count": int(vc.iloc[0]) if len(vc) else 0})
            show_dataframe(pd.DataFrame(rows))

    # ---- Target ---------------------------------------------------------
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
                        "alone can be misleading here — look at precision/recall/F1 and the confusion matrix, and see "
                        "SMOTE on the Data Preprocessing page.", "warning")
    else:
        render_chart(v2.feature_histogram(df_all, bundle["target"], nbins=35, title=f"Distribution of {bundle['target']}",
                                          height=340), key="de_target_dist")

    # ---- Correlations & outliers ---------------------------------------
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
                   "errors — some datasets legitimately contain extreme values.")
    else:
        st.caption("IQR outlier check: no values fall outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR].")

    # ---- Shared split preview -------------------------------------------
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
        st.caption(f"Target `{bundle['target']}` — train mean {np.mean(prev['y_train']):.3f}, test mean "
                   f"{np.mean(prev['y_test']):.3f}.")

    st.markdown("**Next steps:** open the *Data Space Explorer* to visualise this dataset in 2D/3D, pick any "
                "algorithm page to train on it, or use *Data Preprocessing* to build a cleaned, balanced dataset.")


def render() -> None:
    page_header(
        "Dataset Explorer",
        "The single place where datasets are loaded, inspected and configured. Whatever you pick here becomes the "
        "shared dataset used by every page: same target, same features, same split and scaling.",
        icon="📁",
    )

    flash = st.session_state.pop("de_flash", None)
    if flash:
        st.success(flash)

    tabs = st.tabs(["📦 Active dataset & features", "🗂️ Built-in datasets", "⬆️ Upload CSV"])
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
