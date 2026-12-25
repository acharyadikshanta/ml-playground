"""Global state, dataset management and persistent-widget helpers.

This module is the single source of truth for:

* the shared dataset (built-in, uploaded CSV or derived) used by every page,
* the shared train/test/scaling configuration,
* lightweight persistence of page-level widget values across page switches.

Streamlit clears widget state when a widget disappears from the page, so every
interactive control on an algorithm page is mirrored into a ``p_*`` key through
the wrappers in this module.  Navigating away and back restores the values.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, RobustScaler

from utils.datasets import (
    CLASSIFICATION_DATASETS,
    REGRESSION_DATASETS,
    load_classification_dataset,
    load_regression_dataset,
    to_dataframe,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DATA_CONFIG: dict = {
    "test_size": 0.2,
    "random_state": 42,
    "scaling": "standard",
    "stratify": True,
    "max_samples": 0,  # 0 = use all rows
}

DEFAULT_STATE: dict = {
    "dataset": None,
    "dataset_name": None,
    "target_column": None,
    "feature_columns": None,
    "task_type": None,
    "dataset_source": "builtin",
    "custom_datasets": {},  # name -> {"df", "target", "features", "task"}
    "task_dataset_labels": {},  # task -> last active selector label for that task
    "data_config": dict(DEFAULT_DATA_CONFIG),
    "current_page": "Dashboard",
    "theme": "Light",
    "completed_topics": set(),
    "trained_models": {},
    "comparison_results": None,
    "preprocessing_config": {},
    "preprocessed_bundle": None,
    "dark_theme": False,
}


def init_state() -> None:
    """Populate session state defaults (idempotent)."""
    for key, value in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (dict, list, set)) else value
    if "data_config" in st.session_state and isinstance(st.session_state.data_config, dict):
        for k, v in DEFAULT_DATA_CONFIG.items():
            st.session_state.data_config.setdefault(k, v)
    # Make sure a first dataset is active so every page is usable immediately.
    if st.session_state.get("dataset") is None:
        try:
            label = None
            labels = st.session_state.get("task_dataset_labels") or {}
            for task in ("Classification", "Regression"):
                if labels.get(task) in get_dataset_options(task):
                    label = labels[task]
                    break
            if label is None:
                opts = get_dataset_options("Classification")
                label = opts[0] if opts else None
            if label:
                activate_dataset_label(label)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Task helpers
# ---------------------------------------------------------------------------

def infer_task(series: pd.Series) -> str:
    """Best-effort inference of task type from the target column."""
    s = series.dropna()
    if len(s) == 0:
        return "Classification"
    if pd.api.types.is_numeric_dtype(s):
        n_unique = int(s.nunique())
        if n_unique <= 12:
            return "Classification"
        if pd.api.types.is_float_dtype(s) or n_unique > 20:
            return "Regression"
        return "Classification"
    return "Classification"


def _coerce_feature_frame(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Return a numeric-only copy of the selected feature columns.

    Non-numeric columns are ordinal-encoded; missing values are median-imputed
    so that every algorithm receives a clean float matrix.
    """
    out = pd.DataFrame(index=df.index)
    for col in features:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            vals = s.astype(float)
        else:
            codes = s.astype("category").cat.codes.astype(float)
            vals = codes.replace(-1, np.nan)
        if vals.isna().any():
            median = vals.median()
            vals = vals.fillna(0.0 if pd.isna(median) else median)
        out[col] = vals
    return out


# ---------------------------------------------------------------------------
# Shared dataset registry
# ---------------------------------------------------------------------------

def load_builtin_frame(task: str, name: str) -> pd.DataFrame:
    if task == "Regression":
        X, y, feature_names, target_name, _ = load_regression_dataset(name)
    else:
        X, y, feature_names, target_name, _ = load_classification_dataset(name)
    return to_dataframe(X, feature_names, y, target_name)


def builtin_label(task: str, name: str) -> str:
    return f"{task} · {name}"


def get_dataset_options(task: Optional[str] = None) -> list[str]:
    """Labels for the shared dataset selector (built-ins + custom datasets)."""
    options: list[str] = []
    if task in (None, "Regression"):
        options += [builtin_label("Regression", n) for n in REGRESSION_DATASETS]
    if task in (None, "Classification"):
        options += [builtin_label("Classification", n) for n in CLASSIFICATION_DATASETS]
    for name, entry in st.session_state.get("custom_datasets", {}).items():
        if task is None or entry["task"] == task:
            options.append(f"Custom · {name}")
    return options


def current_dataset_label() -> Optional[str]:
    source = st.session_state.get("dataset_source")
    name = st.session_state.get("dataset_name")
    task = st.session_state.get("task_type")
    if not name:
        return None
    if source == "custom":
        return f"Custom · {name}"
    return builtin_label(task, name)


def activate_dataset_label(label: str) -> None:
    """Make a dataset (identified by its selector label) the shared dataset."""
    custom = st.session_state.get("custom_datasets", {})
    if label.startswith("Custom · "):
        name = label[len("Custom · "):]
        entry = custom.get(name)
        if entry is None:
            return
        set_dataframe(entry["df"], name, entry["target"], entry["features"],
                      entry["task"], source="custom")
        return
    if "·" in label:
        task_part, name = [p.strip() for p in label.split("·", 1)]
        task = "Regression" if task_part.lower().startswith("reg") else "Classification"
        try:
            df = load_builtin_frame(task, name)
        except Exception as exc:  # pragma: no cover
            st.error(f"Could not load dataset: {exc}")
            return
        target = df.columns[-1]
        features = list(df.columns[:-1])
        set_dataframe(df, name, target, features, task, source="builtin")


def set_dataframe(
    df: pd.DataFrame,
    name: str,
    target: str,
    features: list,
    task: str,
    source: str = "builtin",
) -> None:
    """Store the shared dataset selection in session state."""
    features = [f for f in features if f in df.columns and f != target]
    st.session_state.dataset = df.copy()
    st.session_state.dataset_name = name
    st.session_state.target_column = target
    st.session_state.feature_columns = features
    st.session_state.task_type = task
    st.session_state.dataset_source = source
    label = f"Custom · {name}" if source == "custom" else builtin_label(task, name)
    labels = st.session_state.get("task_dataset_labels")
    if not isinstance(labels, dict):
        labels = {}
        st.session_state.task_dataset_labels = labels
    labels[task] = label


def add_custom_dataset(
    df: pd.DataFrame, name: str, target: str, features: list, task: str
) -> None:
    """Register an uploaded/derived DataFrame and make it the shared dataset."""
    entry = {"df": df.copy(), "target": target, "features": list(features), "task": task}
    st.session_state.custom_datasets[name] = entry
    set_dataframe(df, name, target, features, task, source="custom")


def get_data_config() -> dict:
    # ``init_state()`` (called from app.main) normally creates this dict; create
    # it here too so pages/fragments executed without that sequence still work.
    cfg = st.session_state.get("data_config")
    if not isinstance(cfg, dict):
        cfg = dict(DEFAULT_DATA_CONFIG)
        st.session_state["data_config"] = cfg
    else:
        for k, v in DEFAULT_DATA_CONFIG.items():
            cfg.setdefault(k, v)
    return cfg


def get_data_bundle(include_raw_frame: bool = True) -> Optional[dict]:
    """Return a normalised view of the shared dataset for modelling pages.

    Keys
    ----
    name, task, target, features, df (selected columns + target),
    X (float ndarray), y (encoded for classification, float for regression),
    y_raw, classes (list of original class labels), n_classes, feature_names
    """
    df = st.session_state.get("dataset")
    target = st.session_state.get("target_column")
    if df is None or target is None or target not in df.columns:
        return None
    task = st.session_state.get("task_type") or infer_task(df[target])
    features = st.session_state.get("feature_columns") or [c for c in df.columns if c != target]
    if not features:
        return None

    clean = _coerce_feature_frame(df, features)
    X = clean.to_numpy(dtype=float)
    y_raw = df[target]

    if task == "Classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str)).astype(int)
        classes = [str(c) for c in le.classes_]
        le_obj = le
    else:
        y = pd.to_numeric(y_raw, errors="coerce").astype(float)
        y = y.fillna(y.median() if not y.dropna().empty else 0.0).to_numpy()
        classes = None
        le_obj = None

    bundle = {
        "name": st.session_state.get("dataset_name") or "dataset",
        "task": task,
        "target": target,
        "features": features,
        "feature_names": features,
        "X": X,
        "y": y,
        "y_raw": y_raw.to_numpy() if task == "Classification" else y,
        "classes": classes,
        "n_classes": len(classes) if classes is not None else 0,
        "label_encoder": le_obj,
        "df": df[features + [target]].copy() if include_raw_frame else df,
        "n_rows": len(X),
        "n_features": X.shape[1],
    }
    return bundle


def sample_rows(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    random_state: int,
    stratify: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sub-sample rows (stratified when requested) for large datasets."""
    n = X.shape[0]
    if not max_samples or max_samples <= 0 or max_samples >= n:
        return X, y
    rng_state = random_state
    strat = None
    if stratify:
        counts = np.bincount(y.astype(int))
        nonzero = counts[counts > 0]
        if len(nonzero) > 1 and max_samples >= len(nonzero) * 2 and nonzero.min() >= 2:
            strat = y
    try:
        Xs, _, ys, _ = train_test_split(
            X, y, train_size=max_samples, random_state=rng_state, stratify=strat
        )
    except Exception:
        idx = np.random.RandomState(rng_state).choice(n, size=max_samples, replace=False)
        Xs, ys = X[idx], y[idx]
    return Xs, ys


def split_bundle(
    bundle: Optional[dict] = None,
    test_size: Optional[float] = None,
    random_state: Optional[int] = None,
    scaling: Optional[str] = None,
    stratify: Optional[bool] = None,
    prefer_preprocessed: bool = False,
) -> Optional[dict]:
    """Split the shared dataset with the shared configuration.

    Returns train/test arrays (unscaled and scaled) plus metadata.  Scalers are
    always fitted on the training split only to prevent data leakage.
    """
    if bundle is None:
        bundle = get_data_bundle()
    if bundle is None:
        return None
    cfg = get_data_config()
    test_size = cfg["test_size"] if test_size is None else test_size
    random_state = cfg["random_state"] if random_state is None else random_state
    scaling = cfg["scaling"] if scaling is None else scaling
    stratify = cfg["stratify"] if stratify is None else stratify

    X, y = bundle["X"], bundle["y"]
    is_clf = bundle["task"] == "Classification"

    # Optional sampling for very large datasets.
    max_samples = int(cfg.get("max_samples") or 0)
    if max_samples > 0 and max_samples < len(X):
        X, y = sample_rows(X, y, max_samples, int(random_state), stratify=is_clf)

    strat_arg = None
    if stratify and is_clf:
        _, counts = np.unique(y, return_counts=True)
        if len(counts) > 1 and counts.min() >= 2:
            strat_arg = y
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(random_state), stratify=strat_arg
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(random_state)
        )

    scaler = None
    if scaling == "standard":
        scaler = StandardScaler()
    elif scaling == "minmax":
        scaler = MinMaxScaler()
    elif scaling == "robust":
        scaler = RobustScaler()
    if scaler is not None:
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
    else:
        X_train_s, X_test_s = X_train.copy(), X_test.copy()

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_s,
        "X_test_scaled": X_test_s,
        "scaler": scaler,
        "scaling": scaling,
        "test_size": test_size,
        "random_state": int(random_state),
        "stratify": bool(strat_arg is not None),
        "feature_names": bundle["feature_names"],
        "classes": bundle["classes"],
        "task": bundle["task"],
        "n_train": len(X_train),
        "n_test": len(X_test),
        "bundle": bundle,
    }


# ---------------------------------------------------------------------------
# Persistent widgets
#
# Streamlit removes widget state when a widget is not rendered on a run.  Each
# helper below mirrors the widget value into a plain ``p_<key>`` session key so
# that it survives navigating to another page and back.
# ---------------------------------------------------------------------------

def _prepare_widget(key: str, default: Any, options: Optional[list] = None,
                    on_change: Optional[Callable[[], None]] = None):
    """Sync persisted -> widget, return (store_key, w_key, callback)."""
    store_key = f"p_{key}"
    w_key = f"w_{key}"
    if store_key not in st.session_state:
        st.session_state[store_key] = default
    stored = st.session_state[store_key]
    if options is not None and stored not in options:
        stored = default if default in options else options[0]
        st.session_state[store_key] = stored
    # The persisted store is authoritative. Streamlit may have dropped the
    # widget key while another page was active, or a callback may have updated
    # the store explicitly; sync before the widget is instantiated.
    st.session_state[w_key] = stored

    def _sync() -> None:
        val = st.session_state.get(w_key, stored)
        if options is not None and val not in options:
            val = default if default in options else options[0]
        st.session_state[store_key] = val
        if on_change is not None:
            on_change()

    return store_key, w_key, _sync


def p_selectbox(label, options, key, default=None, index=None, on_change=None, **kwargs):
    options = list(options)
    if default is None:
        default = options[0] if options else None
    if index is None:
        index = options.index(default) if default in options else 0
    store_key, w_key, _sync = _prepare_widget(key, default, options, on_change)
    kwargs.pop("key", None)
    # The widget key already holds the persisted selection, so we do not pass
    # an index that could conflict with the session-state value.
    return st.selectbox(label, options, key=w_key, on_change=_sync, **kwargs)


def p_multiselect(label, options, key, default=None, on_change=None, **kwargs):
    options = list(options)
    default = list(default) if default is not None else []
    default = [o for o in default if o in options]
    store_key, w_key, _sync = _prepare_widget(key, default, None, on_change)
    kwargs.pop("key", None)
    return st.multiselect(label, options, key=w_key, on_change=_sync, **kwargs)


def p_slider(label, min_value, max_value, key, default=None, step=None, on_change=None, **kwargs):
    if default is None:
        default = min_value
    default = max(min_value, min(max_value, default))
    store_key, w_key, _sync = _prepare_widget(key, default, None, on_change)
    val = st.session_state[store_key]
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        val = default
    val = max(min_value, min(max_value, val))
    if isinstance(default, int) and isinstance(min_value, int) and isinstance(max_value, int):
        val = int(round(val))
    st.session_state[store_key] = val
    st.session_state[w_key] = val
    if step is not None:
        kwargs["step"] = step
    kwargs.pop("key", None)
    return st.slider(label, min_value=min_value, max_value=max_value, key=w_key,
                     on_change=_sync, **kwargs)


def p_number_input(label, key, default=None, min_value=None, max_value=None,
                   step=None, on_change=None, **kwargs):
    if default is None:
        default = 0
    store_key, w_key, _sync = _prepare_widget(key, default, None, on_change)
    val = st.session_state[store_key]
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        val = default
    if min_value is not None and val < min_value:
        val = min_value
    if max_value is not None and val > max_value:
        val = max_value
    st.session_state[store_key] = val
    st.session_state[w_key] = val
    if min_value is not None:
        kwargs["min_value"] = min_value
    if max_value is not None:
        kwargs["max_value"] = max_value
    if step is not None:
        kwargs["step"] = step
    kwargs.pop("key", None)
    return st.number_input(label, key=w_key, on_change=_sync, **kwargs)


def p_checkbox(label, key, default=False, on_change=None, **kwargs):
    store_key, w_key, _sync = _prepare_widget(key, bool(default), None, on_change)
    kwargs.pop("key", None)
    return st.checkbox(label, key=w_key, on_change=_sync, **kwargs)


def p_toggle(label, key, default=False, on_change=None, **kwargs):
    store_key, w_key, _sync = _prepare_widget(key, bool(default), None, on_change)
    kwargs.pop("key", None)
    return st.toggle(label, key=w_key, on_change=_sync, **kwargs)


def p_radio(label, options, key, default=None, horizontal=False, on_change=None, **kwargs):
    options = list(options)
    if default is None or default not in options:
        default = options[0]
    store_key, w_key, _sync = _prepare_widget(key, default, options, on_change)
    kwargs.pop("key", None)
    return st.radio(label, options, horizontal=horizontal, key=w_key,
                    on_change=_sync, **kwargs)


def p_text_input(label, key, default="", on_change=None, **kwargs):
    store_key, w_key, _sync = _prepare_widget(key, default, None, on_change)
    kwargs.pop("key", None)
    return st.text_input(label, key=w_key, on_change=_sync, **kwargs)


def p_state(key: str, default: Any = None) -> Any:
    """Read a persisted value (stored under ``p_<key>``)."""
    return st.session_state.get(f"p_{key}", default)


def p_set(key: str, value: Any) -> None:
    """Write a persisted value (without touching a widget key)."""
    st.session_state[f"p_{key}"] = value


def go_to(page: str) -> None:
    """Callback: switch the active page (used by navigation buttons/cards)."""
    st.session_state.current_page = page
