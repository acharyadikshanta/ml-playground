"""Data Preprocessing — a transparent, step-by-step preprocessing pipeline on the shared dataset."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR

from models.torch_mlp import TorchMLPClassifier, TorchMLPRegressor
from utils.state_manager import (
    get_data_config, p_checkbox, p_multiselect, p_number_input, p_selectbox, p_slider, split_bundle,
)
from utils.studio import _signature
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2

IMPUTE_OPTIONS = ["mean", "median", "most_frequent", "constant"]
ENCODE_OPTIONS = ["one-hot", "label (ordinal)"]
OUTLIER_OPTIONS = ["none", "clip (IQR)", "remove (IQR)", "z-score (|z|>3)"]
SCALE_OPTIONS = ["none", "standard", "minmax", "robust"]


def _array_digest(*arrays) -> str:
    h = hashlib.md5()
    for a in arrays:
        arr = np.ascontiguousarray(np.asarray(a, dtype=float))
        h.update(str(arr.shape).encode()); h.update(arr.tobytes())
    return h.hexdigest()[:12]


def _outlier_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        vals = df[c].dropna().astype(float).values
        if len(vals) < 4:
            continue
        q1, q3 = np.percentile(vals, [25, 75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out = int(np.sum((vals < lo) | (vals > hi)))
        rows.append({"Feature": c, "Q1": q1, "Q3": q3, "IQR": iqr, "Lower fence": lo, "Upper fence": hi,
                     "Outliers": out, "Percent": round(out / len(vals) * 100, 2)})
    return pd.DataFrame(rows)


def _run_pipeline(bundle: dict, task: str, *, drop_dups: bool, inject: bool, missing_frac: float, impute: str,
                  const: float, cat_cols: list[str], encoding: str, encode_target: bool, outlier: str,
                  scale: str, stratify: bool) -> dict:
    """Execute the preprocessing steps and return the prepared data plus a step log."""
    df = st.session_state.dataset.copy()
    target = bundle["target"]
    features = list(bundle["features"])
    X_raw = df[features].copy()
    y_raw = df[target].copy()
    keep_y = ~y_raw.isna()
    X_raw, y_raw = X_raw[keep_y].reset_index(drop=True), y_raw[keep_y].reset_index(drop=True)
    n_input = len(X_raw)
    numeric_cols = [c for c in features if pd.api.types.is_numeric_dtype(X_raw[c])]

    # 1) duplicate rows ------------------------------------------------------
    both = pd.concat([X_raw, y_raw.rename("__target__")], axis=1)
    n_dups = int(both.duplicated().sum())
    X_df, y_series = X_raw, y_raw.copy()
    if drop_dups and n_dups:
        keep = ~both.duplicated().values
        X_df = X_df.loc[keep].reset_index(drop=True)
        y_series = y_series.loc[keep].reset_index(drop=True)
    n_after_dups = len(X_df)

    # 2) missing-value injection (demo) --------------------------------------
    if inject and missing_frac > 0:
        arr = np.array(X_df.to_numpy(dtype=object), dtype=object, copy=True)
        n_mask = int(arr.size * missing_frac)
        if n_mask > 0:
            idx = np.random.default_rng(42).choice(arr.size, size=n_mask, replace=False)
            arr.flat[idx] = np.nan
        X_work = pd.DataFrame(arr, columns=X_df.columns)
        for c in numeric_cols:
            X_work[c] = pd.to_numeric(X_work[c], errors="coerce")
    else:
        X_work = X_df.copy()
    missing_injected = X_work.isna().sum()

    # 3) imputation -----------------------------------------------------------
    X_imp = X_work.copy()
    fill_values = {}
    for c in X_imp.columns:
        if not X_imp[c].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(X_imp[c]):
            imp = SimpleImputer(strategy=impute, fill_value=const if impute == "constant" else None)
            filled = imp.fit_transform(X_imp[[c]].astype(float)).ravel()
            fill_values[c] = float(imp.statistics_[0])
            X_imp[c] = filled
        else:
            mode = X_imp[c].mode(dropna=True)
            fill = mode.iloc[0] if len(mode) else "missing"
            fill_values[c] = str(fill)
            X_imp[c] = X_imp[c].fillna(fill)
    missing_after_impute = int(X_imp.isna().sum().sum())

    # 4) categorical encoding -------------------------------------------------
    X_imp = X_imp.reset_index(drop=True)
    enc_names: list[str] = []
    parts: list[np.ndarray] = []
    encoded_cols: list[str] = []
    auto_encoded: list[str] = []
    selected = [c for c in cat_cols if c in X_imp.columns]
    output_feature_names: list[str] = []
    for c in X_imp.columns:
        series = X_imp[c]
        is_cat = (c in selected) or (not pd.api.types.is_numeric_dtype(series))
        if not is_cat:
            parts.append(series.astype(float).to_numpy().reshape(-1, 1))
            enc_names.append(c)
            continue
        if c not in selected:
            auto_encoded.append(c)
            method = "label (ordinal)"
        else:
            method = encoding
        values = series.astype(str).fillna("missing")
        if method == "one-hot":
            cats = sorted(values.unique())
            block = np.zeros((len(values), len(cats)), dtype=float)
            for j, cat in enumerate(cats):
                block[:, j] = (values == cat).to_numpy(dtype=float)
                enc_names.append(f"{c}={cat}")
            parts.append(block)
        else:
            le = LabelEncoder().fit(values)
            parts.append(le.transform(values).astype(float).reshape(-1, 1))
            enc_names.append(c)
        encoded_cols.append(c)
    X_enc = np.hstack(parts) if parts else np.zeros((len(X_imp), 0))
    X_enc_df = pd.DataFrame(X_enc, columns=enc_names)
    y_values = y_series.to_numpy()

    # 5) outlier handling -----------------------------------------------------
    outlier_df = _outlier_table(X_enc_df, enc_names)
    X_out = X_enc.copy()
    n_removed = 0
    if outlier == "clip (IQR)" and len(outlier_df):
        for _, r in outlier_df.iterrows():
            j = enc_names.index(r["Feature"])
            X_out[:, j] = np.clip(X_out[:, j], r["Lower fence"], r["Upper fence"])
    elif outlier == "remove (IQR)" and len(outlier_df):
        keep_rows = np.ones(len(X_out), dtype=bool)
        for _, r in outlier_df.iterrows():
            j = enc_names.index(r["Feature"])
            keep_rows &= (X_out[:, j] >= r["Lower fence"]) & (X_out[:, j] <= r["Upper fence"])
        n_removed = int((~keep_rows).sum())
        X_out, y_values = X_out[keep_rows], y_values[keep_rows]
    elif outlier == "z-score (|z|>3)" and len(X_out):
        mu = X_out.mean(axis=0); sd = X_out.std(axis=0); sd[sd == 0] = 1.0
        keep_rows = np.all(np.abs((X_out - mu) / sd) <= 3.0, axis=1)
        n_removed = int((~keep_rows).sum())
        X_out, y_values = X_out[keep_rows], y_values[keep_rows]

    # 6) target encoding ------------------------------------------------------
    classes: list[str] = []
    if task == "Classification":
        le_y = LabelEncoder()
        y_enc = le_y.fit_transform(pd.Series(y_values).astype(str)).astype(int)
        classes = [str(c) for c in le_y.classes_]
    else:
        y_enc = pd.to_numeric(pd.Series(y_values), errors="coerce").astype(float).fillna(0.0).to_numpy()

    # 7) split + scaling (scaler fitted on training rows only) ----------------
    cfg = get_data_config()
    test_size = float(cfg.get("test_size", 0.2)); rs = int(cfg.get("random_state", 42))
    strat_arg = None
    if stratify and task == "Classification":
        _, cnt = np.unique(y_enc, return_counts=True)
        if len(cnt) > 1 and cnt.min() >= 2:
            strat_arg = y_enc
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_out, y_enc, test_size=test_size, random_state=rs, stratify=strat_arg)
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X_out, y_enc, test_size=test_size, random_state=rs)

    scaler = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}.get(scale)
    if scaler is not None:
        sc = scaler()
        X_train_s = sc.fit_transform(X_train)
        X_test_s = sc.transform(X_test)
    else:
        sc = None
        X_train_s, X_test_s = X_train.copy(), X_test.copy()

    return {
        "n_input": n_input, "n_dups": n_dups, "n_after_dups": n_after_dups,
        "missing_before": int(missing_injected.sum()), "missing_per_col": missing_injected,
        "missing_after_impute": missing_after_impute, "fill_values": fill_values,
        "X_imp": X_imp, "encoded_cols": encoded_cols, "auto_encoded": auto_encoded,
        "enc_names": enc_names, "X_enc": X_out, "n_removed": n_removed, "outlier_df": outlier_df,
        "classes": classes, "y_enc": y_enc, "y_series": pd.Series(y_values),
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "X_train_s": X_train_s, "X_test_s": X_test_s, "scaler": sc, "scale": scale,
        "stratified": strat_arg is not None, "test_size": test_size, "random_state": rs,
        "numeric_cols": [c for c in numeric_cols if c in X_imp.columns],
        "y_raw_series": y_series,
    }


def _distributions_tab(out: dict, task: str, feature: str) -> None:
    num_cols = out["numeric_cols"]
    if not num_cols:
        st.info("No numeric feature columns are available for distribution comparisons.")
        return
    feat = feature if feature in num_cols else num_cols[0]
    before_raw = out["X_imp"][feat].astype(float)
    if feat in out["enc_names"]:
        after = out["X_train_s"][:, out["enc_names"].index(feat)]
        after_label = "Preprocessed (scaled train split)"
    else:
        after = np.asarray([])
        after_label = "Encoded into several columns"
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Histogram(x=before_raw.values, nbinsx=35, marker_color=v2.PALETTE[0], opacity=0.8))
        fig.update_layout(title=f"Before — raw `{feat}` (after imputation)", xaxis_title=feat, yaxis_title="Count",
                          height=340, showlegend=False)
        render_chart(fig, key="prep_hist_before")
    with c2:
        if after.size:
            fig2 = go.Figure(go.Histogram(x=after, nbinsx=35, marker_color=v2.PALETTE[1], opacity=0.8))
            fig2.update_layout(title=f"After — {after_label}", xaxis_title=feat, yaxis_title="Count", height=340,
                               showlegend=False)
            render_chart(fig2, key="prep_hist_after")
        else:
            st.info("This column was expanded by one-hot encoding; pick a numeric feature to compare histograms.")
    figb = go.Figure()
    figb.add_trace(go.Box(y=before_raw.values, name="Before (raw values)", marker_color=v2.PALETTE[0],
                          boxpoints="outliers"))
    if after.size:
        figb.add_trace(go.Box(y=after, name=f"After ({out['scale']} scaled)" if out["scale"] != "none" else "After (unscaled)",
                              marker_color=v2.PALETTE[3], boxpoints="outliers"))
    figb.update_layout(title=f"Box plot before vs after — `{feat}`", height=380, showlegend=False, yaxis_title=feat)
    render_chart(figb, key="prep_box_compare")
    rows = [{"Version": "Before (imputed raw units)", "count": int(before_raw.count()), "mean": before_raw.mean(),
             "std": before_raw.std(), "min": before_raw.min(), "median": before_raw.median(), "max": before_raw.max()}]
    if after.size:
        rows.append({"Version": "After (model input)", "count": len(after), "mean": after.mean(), "std": after.std(),
                     "min": after.min(), "median": np.median(after), "max": after.max()})
    show_dataframe(pd.DataFrame(rows).round(4))
    st.caption("Scaling does not change the shape of a distribution — it shifts and rescales the axis: StandardScaler "
               "makes mean 0 and std 1, MinMax squeezes values into [0, 1], RobustScaler centres the median and divides "
               "by the IQR so outliers matter less. The model sees exactly the 'After' numbers.")


def _quality_tab(out: dict, frame: pd.DataFrame, raw_preview: pd.DataFrame) -> None:
    rows = [
        {"Step": "Rows loaded (target non-missing)", "Before": out["n_input"], "After": out["n_input"]},
        {"Step": "Duplicate rows detected", "Before": out["n_dups"], "After": out["n_dups"]},
        {"Step": "Rows after duplicate handling", "Before": out["n_input"], "After": out["n_after_dups"]},
        {"Step": "Missing cells (injected → after imputation)", "Before": out["missing_before"], "After": out["missing_after_impute"]},
        {"Step": "Rows removed as outliers", "Before": 0, "After": out["n_removed"]},
        {"Step": "Feature columns", "Before": len(raw_preview.columns), "After": len(out["enc_names"])},
    ]
    show_dataframe(pd.DataFrame(rows))
    chiplog = []
    for c, v in out["fill_values"].items():
        chiplog.append({"Column": c,
                        "Fill value": (f"{v:.4g}" if isinstance(v, (float, int)) else str(v))})
    if chiplog:
        st.markdown("**Imputation values learned from the data:**")
        show_dataframe(pd.DataFrame(chiplog))
    if out["encoded_cols"]:
        st.markdown(f"**Encoded columns ({len(out['encoded_cols'])}):** {', '.join(out['encoded_cols'])} → "
                    f"expanded to {len(out['enc_names'])} model input columns.")
    if out["auto_encoded"]:
        callout(f"Non-numeric columns not selected for encoding were automatically label-encoded: "
                f"{', '.join(out['auto_encoded'])}.", "info")
    with st.expander("Preview: processed training data (model input, first 8 rows)", expanded=True):
        show_dataframe(pd.DataFrame(out["X_train_s"], columns=out["enc_names"]).head(8))
    with st.expander("Preview: raw features before preprocessing (first 8 rows)", expanded=False):
        show_dataframe(raw_preview.head(8))
    st.markdown("**Outlier scan (IQR rule on the encoded features before outlier handling):**")
    if len(out["outlier_df"]):
        show_dataframe(out["outlier_df"].round(3))
    else:
        st.caption("No IQR outliers detected in any numeric feature.")


def _balance_tab(out: dict, task: str, smote_on: bool, balanced: tuple | None, classes: list[str]) -> None:
    if task != "Classification":
        st.info("Class balance and SMOTE apply to classification targets only.")
        return
    names = classes or [str(i) for i in np.unique(out["y_enc"])]

    def _counts(y):
        y = np.asarray(y).astype(int)
        return np.bincount(y, minlength=len(names))

    c_all = _counts(out["y_enc"]); c_tr = _counts(out["y_train"]); c_te = _counts(out["y_test"])
    tbl = pd.DataFrame({"Class": names, "Full dataset": c_all, "Train": c_tr, "Test": c_te,
                        "Train share %": (c_tr / max(c_tr.sum(), 1) * 100).round(1),
                        "Test share %": (c_te / max(c_te.sum(), 1) * 100).round(1)})
    show_dataframe(tbl)
    nonzero = c_tr[c_tr > 0]
    ratio = float(nonzero.max() / max(nonzero.min(), 1)) if len(nonzero) else 1.0
    metric_row([
        ("Classes", f"{len(nonzero)}"),
        ("Largest train class", f"{int(nonzero.max()) if len(nonzero) else 0}"),
        ("Smallest train class", f"{int(nonzero.min()) if len(nonzero) else 0}"),
        ("Imbalance ratio", f"{ratio:.2f} : 1"),
        ("Stratified split", "yes" if out["stratified"] else "no"),
    ])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=c_tr, name="Train before SMOTE", marker_color=v2.PALETTE[0],
                         text=c_tr, textposition="outside"))
    if smote_on and balanced is not None:
        c_bal = _counts(balanced[1])
        fig.add_trace(go.Bar(x=names, y=c_bal, name="Train after SMOTE", marker_color=v2.PALETTE[3],
                             text=c_bal, textposition="outside"))
    fig.update_layout(barmode="group", title="Training class distribution", xaxis_title="Class", yaxis_title="Rows",
                      height=380, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
    render_chart(fig, key="prep_smote_chart")
    if smote_on and balanced is not None:
        st.success(f"SMOTE created {len(balanced[1]) - len(out['y_train'])} synthetic minority-class training rows: "
                   f"{len(out['y_train'])} → {len(balanced[1])} training rows. The test split is untouched.")
        st.caption("Synthetic rows are interpolated between a minority-class point and its nearest minority-class "
                   "neighbours (SMOTE) on the **scaled training data only**. Never oversample before splitting and "
                   "never oversample the test set — that would fabricate test rows and inflate scores.")
    elif ratio > 1.5:
        callout(f"The training classes are imbalanced ({ratio:.2f} : 1). Enable **Apply SMOTE to training data** to "
                "balance them, and judge models with precision, recall, F1 and the confusion matrix — not accuracy alone.",
                "warning")
    else:
        st.caption("Classes are balanced. SMOTE is optional here; enabling it would equalise the training classes by "
                   "adding synthetic minority examples.")


def _scaling_tab(out: dict, task: str, classes: list[str]) -> None:
    raw_tr, raw_te = out["X_train"], out["X_test"]
    y_tr, y_te = out["y_train"], out["y_test"]
    sc = StandardScaler()
    sc_tr = sc.fit_transform(raw_tr); sc_te = sc.transform(raw_te)
    digest = _array_digest(raw_tr, raw_te, y_tr, y_te)
    key = f"prep_scale_res_{digest}_{task}"
    st.markdown("**Does scaling actually matter?** Each model below is trained twice on the *same* encoded train/test "
                "split: once on the raw feature values and once on StandardScaler-transformed values (scaler fitted on "
                "the training rows only). Distance-based, margin-based and gradient-based models are the sensitive ones.")
    clicked = st.button("Run scaling experiment", key="prep_scale_run", type="primary")
    if clicked or key in st.session_state:
        if clicked or key not in st.session_state:
            if task == "Classification":
                defs = [
                    ("K-Nearest Neighbors (k=5)", lambda: KNeighborsClassifier(n_neighbors=5)),
                    ("SVM (RBF kernel)", lambda: SVC(kernel="rbf", C=1.0, gamma="scale")),
                    ("Logistic Regression", lambda: LogisticRegression(max_iter=500)),
                    ("Random Forest (reference)", lambda: RandomForestClassifier(n_estimators=60, random_state=42, n_jobs=1)),
                    ("MLP (PyTorch, 25 epochs)", lambda: TorchMLPClassifier(hidden=(32, 16), activations=("relu", "relu"),
                                                                           lr=0.01, epochs=25, batch_size=32,
                                                                           optimizer="Adam", random_state=42)),
                ]
            else:
                defs = [
                    ("K-Nearest Neighbors (k=5)", lambda: KNeighborsRegressor(n_neighbors=5)),
                    ("SVM (RBF kernel)", lambda: SVR(kernel="rbf", C=1.0, gamma="scale")),
                    ("Ridge Regression", lambda: Ridge(alpha=1.0)),
                    ("Random Forest (reference)", lambda: RandomForestRegressor(n_estimators=60, random_state=42, n_jobs=1)),
                    ("MLP (PyTorch, 30 epochs)", lambda: TorchMLPRegressor(hidden=(32, 16), activations=("relu", "tanh"),
                                                                          lr=0.01, epochs=30, batch_size=32,
                                                                          optimizer="Adam", random_state=42)),
                ]
            rows = []
            with st.spinner("Training each model with and without scaling …"):
                for name, factory in defs:
                    try:
                        m_raw = factory().fit(raw_tr, y_tr); p_raw = np.asarray(m_raw.predict(raw_te))
                        m_sc = factory().fit(sc_tr, y_tr); p_sc = np.asarray(m_sc.predict(sc_te))
                        if task == "Classification":
                            metric_name = "Accuracy"
                            v_raw = accuracy_score(y_te, p_raw)
                            v_sc = accuracy_score(y_te, p_sc)
                        else:
                            metric_name = "R²"
                            v_raw = r2_score(y_te, p_raw)
                            v_sc = r2_score(y_te, p_sc)
                        rows.append({"Model": name, metric_name + " · unscaled": float(v_raw),
                                     metric_name + " · scaled": float(v_sc), "Change": float(v_sc - v_raw)})
                    except Exception as exc:  # keep the experiment going
                        rows.append({"Model": name, metric_name + " · unscaled": np.nan, metric_name + " · scaled": np.nan,
                                     "Change": np.nan, "Note": f"{type(exc).__name__}: {exc}"})
            st.session_state[key] = {"rows": rows, "metric": metric_name}
        res = st.session_state[key]
        df = pd.DataFrame(res["rows"])
        show_dataframe(df.round(4))
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df["Model"], y=df[res["metric"] + " · unscaled"], name="Without scaling",
                             marker_color=v2.PALETTE[3], text=[f"{v:.3f}" for v in df[res["metric"] + " · unscaled"]],
                             textposition="outside"))
        fig.add_trace(go.Bar(x=df["Model"], y=df[res["metric"] + " · scaled"], name="With StandardScaler",
                             marker_color=v2.PALETTE[1], text=[f"{v:.3f}" for v in df[res["metric"] + " · scaled"]],
                             textposition="outside"))
        fig.update_layout(barmode="group", title=f"{res['metric']} on the identical test split — unscaled vs scaled",
                          yaxis_title=res["metric"], height=430,
                          legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
        fig.update_xaxes(tickangle=-15)
        render_chart(fig, key="prep_scale_chart")
        st.caption("KNN measures Euclidean distances, so a feature in the thousands dominates one in [0, 1]; the RBF-SVM "
                   "uses distances inside its kernel; gradient-based optimisers (logistic regression with regularisation, "
                   "neural networks) converge far faster when all inputs are on the same scale. Trees split on thresholds "
                   "and are invariant to monotone rescalings — that is why Random Forest barely moves.")
    else:
        st.info("Press **Run scaling experiment** to train KNN, SVM, a linear model, Random Forest and a small PyTorch "
                "MLP with and without feature scaling on this preprocessed split.")


def render() -> None:
    page_header(
        "Data Preprocessing",
        "Walk through a real preprocessing pipeline — missing values, duplicates, categorical encoding, outlier "
        "handling, scaling, train/test splitting, class imbalance and SMOTE — with before/after evidence at every step.",
        icon="🧹",
    )

    bundle = dataset_bar("prep", task=None,
                         caption="The preprocessing pipeline below runs on the active shared dataset and split settings.")
    if bundle is None:
        return
    task = bundle["task"]
    df = st.session_state.dataset
    target = bundle["target"]
    features = list(bundle["features"])
    X_raw_df = df[features].copy()
    y_raw = df[target]
    categorical_cols = [c for c in features if not pd.api.types.is_numeric_dtype(X_raw_df[c])]
    numeric_cols = [c for c in features if pd.api.types.is_numeric_dtype(X_raw_df[c])]

    # ------------------------------------------------------------------ controls
    section("1 · Cleaning & imputation", "Demonstrate missing-value handling and duplicate removal on the real data.")
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.1, 1.2, 1.1, 1.2, 1.5])
        with c1:
            drop_dups = p_checkbox("Remove duplicate rows", key="prep_drop_dups", default=False,
                                   help="Duplicates are computed on the feature columns plus the target.")
        st.session_state.setdefault("p_prep_inject", False)
        st.session_state.setdefault("p_prep_missing_frac", 0.1)
        with c2:
            inject = p_checkbox("Inject missing values (demo)", key="prep_inject", default=False,
                                help="Randomly masks a fraction of feature cells with NaN so imputation can be observed.")
        with c3:
            if inject:
                missing_frac = p_slider("Fraction masked", 0.02, 0.40, key="prep_missing_frac", default=0.10, step=0.01)
            else:
                missing_frac = 0.0
                st.caption("Masking off — original data used.")
        with c4:
            impute = p_selectbox("Imputation strategy", IMPUTE_OPTIONS, key="prep_impute", default="mean",
                                 help="Numeric columns use the chosen statistic; categorical columns always use the "
                                      "most frequent value.")
        with c5:
            if impute == "constant":
                const = float(p_number_input("Constant fill value", key="prep_const", default=0.0, step=1.0))
            else:
                const = 0.0
                st.caption("Imputation is fitted on the data before the train/test split for this demonstration; in "
                           "production fit the imputer on the training split only.")

    section("2 · Encoding, outliers & scaling", "Turn raw columns into clean numeric model inputs.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if "p_prep_cat_cols" not in st.session_state:
                st.session_state["p_prep_cat_cols"] = list(categorical_cols)
            else:
                stored_cats = st.session_state.get("p_prep_cat_cols") or []
                st.session_state["p_prep_cat_cols"] = [c for c in stored_cats if c in features]
            cat_cols = p_multiselect("Columns to encode (categorical)", features, key="prep_cat_cols",
                                     default=list(categorical_cols),
                                     help="Detected categorical columns are pre-selected. Numeric columns can also be "
                                          "one-hot encoded if you treat them as categories.")
            if not categorical_cols:
                st.caption("This dataset has no text/categorical feature columns — upload a CSV with text columns in "
                           "Dataset Explorer to see one-hot vs label encoding on real categories.")
        with c2:
            encoding = p_selectbox("Encoding method", ENCODE_OPTIONS, key="prep_encoding", default="one-hot",
                                   help="One-hot: one 0/1 column per category. Label/ordinal: one integer code per category.")
        with c3:
            outlier = p_selectbox("Outlier handling", OUTLIER_OPTIONS, key="prep_outlier", default="none")
        with c4:
            scale = p_selectbox("Feature scaling", SCALE_OPTIONS, key="prep_scale", default="standard")
        d1, d2, d3 = st.columns([1, 1, 2.2])
        with d1:
            encode_target = p_checkbox("Encode target labels", key="prep_encode_target", default=True)
        with d2:
            stratify = p_checkbox("Stratify split", key="prep_stratify", default=True)
        with d3:
            st.caption("The split uses the shared *Test size* and *Random state* from the dataset bar above. Scaling is "
                       "fitted on the training rows only (no leakage) and applied to both splits.")

    out = _run_pipeline(bundle, task, drop_dups=bool(drop_dups), inject=bool(inject), missing_frac=float(missing_frac),
                        impute=impute, const=const, cat_cols=list(cat_cols), encoding=encoding,
                        encode_target=bool(encode_target), outlier=outlier, scale=scale, stratify=bool(stratify))

    # ------------------------------------------------------------------ SMOTE
    smote_on = False
    balanced = None
    if task == "Classification":
        with st.container(border=True):
            smote_on = p_checkbox("Apply SMOTE to the training data (class balancing)", key="prep_smote", default=False,
                                  help="Synthetic Minority Over-sampling Technique: the training split is resampled so "
                                       "every class has the same number of rows. The test split is never modified.")
            if smote_on:
                counts = np.bincount(np.asarray(out["y_train"]).astype(int))
                nonzero = counts[counts > 0]
                if len(nonzero) < 2 or nonzero.min() < 2:
                    st.warning("SMOTE needs at least two classes with two or more training rows each.")
                else:
                    try:
                        from imblearn.over_sampling import SMOTE
                        k_neigh = int(max(1, min(5, nonzero.min() - 1)))
                        X_bal, y_bal = SMOTE(random_state=42, k_neighbors=k_neigh).fit_resample(out["X_train_s"], out["y_train"])
                        balanced = (X_bal, y_bal)
                    except Exception as exc:
                        st.error(f"SMOTE failed on this dataset: {exc}")

    # Persist the prepared data for other pages / inspection.
    st.session_state["prep_X_train"] = out["X_train_s"]
    st.session_state["prep_X_test"] = out["X_test_s"]
    st.session_state["prep_y_train"] = out["y_train"]
    st.session_state["prep_y_test"] = out["y_test"]
    st.session_state["prep_feature_names"] = list(out["enc_names"])
    st.session_state["prep_task"] = task
    st.session_state["prep_class_names"] = list(out["classes"])
    st.session_state["prep_X_train_bal"] = balanced[0] if balanced is not None else None
    st.session_state["prep_y_train_bal"] = balanced[1] if balanced is not None else None
    st.session_state["prep_pipeline_summary"] = {
        "drop_duplicates": bool(drop_dups), "inject_missing": bool(inject), "missing_fraction": float(missing_frac),
        "impute": impute, "encode": encoding, "encoded_columns": list(cat_cols), "outlier": outlier,
        "encode_target": bool(encode_target), "scale": scale, "stratify": bool(stratify), "smote": bool(smote_on),
        "n_train": int(len(out["y_train"])), "n_test": int(len(out["y_test"])), "n_features": len(out["enc_names"]),
    }

    # ------------------------------------------------------------------ results
    section("3 · Before / after summary", "What changed, how many rows remain, and what the model actually receives.")
    metric_row([
        ("Rows (input → output)", f"{out['n_input']:,} → {len(out['y_train']) + len(out['y_test']):,}"),
        ("Missing cells", f"{out['missing_before']:,} → {out['missing_after_impute']}"),
        ("Duplicates found", f"{out['n_dups']:,}"),
        ("Rows removed as outliers", f"{out['n_removed']}"),
        ("Feature columns", f"{len(features)} → {len(out['enc_names'])}"),
        ("Train / test rows", f"{len(out['y_train'])} / {len(out['y_test'])}"),
        ("Scaler", str(out["scale"])),
    ])
    if balanced is not None:
        st.caption(f"SMOTE is active: balanced training set = {len(balanced[1])} rows × {balanced[0].shape[1]} features "
                   "(stored in `prep_X_train_bal`, `prep_y_train_bal`).")

    tabs = st.tabs(["📊 Distributions before / after", "🧼 Data quality & steps", "⚖️ Class balance & SMOTE",
                    "🎯 Scaling effects on models"])
    with tabs[0]:
        opts = out["numeric_cols"] or out["enc_names"]
        if "p_prep_feat" not in st.session_state and opts:
            st.session_state["p_prep_feat"] = opts[0]
        if opts:
            default_feat = st.session_state.get("p_prep_feat")
            if default_feat not in opts:
                st.session_state["p_prep_feat"] = opts[0]
            feature = p_selectbox("Feature to compare (raw vs processed)", opts, key="prep_feat", default=opts[0])
            _distributions_tab(out, task, feature)
        else:
            st.info("No numeric features available for distribution plots.")
    with tabs[1]:
        _quality_tab(out, out["X_imp"], X_raw_df)
    with tabs[2]:
        _balance_tab(out, task, bool(smote_on), balanced, list(out["classes"]))
    with tabs[3]:
        _scaling_tab(out, task, list(out["classes"]))

    explanation(r"""
### Data preprocessing, step by step

**1 · Duplicates.** Exact duplicate rows (same features *and* target) leak information: the same row can land in
both train and test. Removing them before splitting gives an honest estimate of generalisation.

**2 · Missing values & imputation.** For a numeric column with observed values $x_1,\dots,x_n$:
- Mean imputation: $\hat x = \bar x = \frac1n\sum_i x_i$
- Median imputation: the 50th percentile — robust to outliers
- Most frequent: the mode (used for categorical columns)
- Constant: a fixed user-chosen value (e.g. 0)

Imputation shrinks variance (all missing values collapse to one number), so also consider adding a
"was-missing" indicator for columns with many gaps. In a leakage-free pipeline the imputer is fitted on training data.

**3 · Categorical encoding.**
- **One-hot:** category $c$ of a feature with $K$ categories becomes $K$ binary columns $\mathbb{1}[x = c]$.
  No false ordering; increases dimensionality.
- **Label / ordinal:** each category becomes an integer $0,\dots,K-1$ using the sorted category order. Compact, but
  implies an order that may not exist — fine for trees, risky for linear/kernel models.

**4 · Outlier detection & handling.** With quartiles $Q_1, Q_3$ and $IQR = Q_3 - Q_1$, the Tukey fences are
$$[Q_1 - 1.5\,IQR,\quad Q_3 + 1.5\,IQR].$$
*Clip* pulls values onto the fence, *remove* drops rows having any value outside the fence, and the *z-score* rule
removes rows with $|z| = |x-\mu|/\sigma > 3$. Outliers may be real rare events — remove them only with a reason.

**5 · Target encoding.** Classification labels are mapped to integers $0,\dots,K-1$ with a `LabelEncoder`; the
original class names are kept for display.

**6 · Train/test split.** The model is scored on rows it never saw. With stratification,
$$\frac{\#\text{class } c \text{ in train}}{\#\text{train}} \approx \frac{\#\text{class } c \text{ in test}}{\#\text{test}}.$$

**7 · Feature scaling** (fitted on the training split only):
- Standard: $x' = (x - \mu)/\sigma$
- Min-max: $x' = (x - x_{\min})/(x_{\max} - x_{\min}) \in [0,1]$
- Robust: $x' = (x - \text{median})/IQR$

**8 · Class imbalance & SMOTE.** SMOTE (Chawla et al., 2002) creates synthetic minority-class examples: for each
minority point $x_i$ it picks one of its $k$ nearest minority neighbours $x_{nn}$ and draws
$$x_{\text{new}} = x_i + \lambda\,(x_{nn} - x_i), \qquad \lambda \sim U(0,1).$$
This is interpolation in feature space — which is why features should be **scaled first** and why SMOTE is applied
**only to the training split**. Common alternatives: class weights, random undersampling, or threshold tuning.
""")

    callout("The prepared splits are saved to session state (`prep_X_train`, `prep_X_test`, `prep_y_train`, "
            "`prep_y_test`, `prep_X_train_bal`, `prep_y_train_bal`). The Scaling effects tab shows directly which "
            "algorithms are sensitive to feature scaling on your data.", "info")


if __name__ == "__main__":
    render()
