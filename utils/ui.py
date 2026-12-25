"""Shared UI helpers: theme, page chrome, dataset bar and chart rendering."""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.state_manager import (
    activate_dataset_label,
    add_custom_dataset,
    current_dataset_label,
    get_data_bundle,
    get_dataset_options,
    get_data_config,
    infer_task,
    init_state,
    p_checkbox,
    p_multiselect,
    p_number_input,
    p_selectbox,
    p_set,
    p_slider,
    p_state,
)

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "ml_playground_chart"},
    "responsive": True,
}


def is_dark() -> bool:
    return st.session_state.get("theme", "Light") == "Dark"


def _css(theme: str) -> str:
    dark = theme == "Dark"
    bg = "#0e1117" if dark else "#f7f8fa"
    panel = "#161b22" if dark else "#ffffff"
    panel2 = "#1c2330" if dark else "#f1f3f6"
    border = "#2a3140" if dark else "#dde2ea"
    text = "#e6edf3" if dark else "#1c2430"
    muted = "#9aa7b8" if dark else "#5b6778"
    accent = "#4c8dff" if dark else "#2563eb"
    accent_soft = "#1e335a" if dark else "#e8f0fe"
    input_bg = "#0f141c" if dark else "#ffffff"
    return f"""
<style>
:root {{
  --mlp-bg: {bg};
  --mlp-panel: {panel};
  --mlp-panel2: {panel2};
  --mlp-border: {border};
  --mlp-text: {text};
  --mlp-muted: {muted};
  --mlp-accent: {accent};
  --mlp-accent-soft: {accent_soft};
}}
.stApp, [data-testid="stAppViewContainer"] {{ background: var(--mlp-bg); color: var(--mlp-text); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1500px; }}
[data-testid="stSidebar"] {{
  background: var(--mlp-panel); border-right: 1px solid var(--mlp-border);
}}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{ padding-top: 0.6rem; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3, [data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] h5, [data-testid="stMarkdownContainer"] h6,
[data-testid="stMarkdownContainer"] strong, [data-testid="stMarkdownContainer"] em,
[data-testid="stMarkdownContainer"] span {{ color: var(--mlp-text); }}
.stCaption, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: var(--mlp-muted) !important; }}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {{ color: var(--mlp-text) !important; font-weight: 500; }}

/* Metric cards */
[data-testid="stMetric"] {{
  background: var(--mlp-panel); border: 1px solid var(--mlp-border);
  border-radius: 10px; padding: 12px 14px 10px 14px;
  box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}}
[data-testid="stMetricLabel"] p {{ color: var(--mlp-muted) !important; font-size: 0.80rem !important; }}
[data-testid="stMetricValue"] {{ color: var(--mlp-text) !important; font-size: 1.55rem !important; font-weight: 650; }}
[data-testid="stMetricDelta"] {{ font-size: 0.8rem !important; }}

/* Buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 8px; border: 1px solid var(--mlp-border);
  background: var(--mlp-panel); color: var(--mlp-text); font-weight: 550;
  transition: border-color 0.15s ease, background 0.15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color: var(--mlp-accent); color: var(--mlp-accent); background: var(--mlp-panel);
}}
button[kind="primary"], button[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primary"] {{
  background: var(--mlp-accent) !important; border-color: var(--mlp-accent) !important;
  color: #ffffff !important;
}}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {{
  background: var(--mlp-accent) !important; color: #ffffff !important; filter: brightness(1.08);
}}
button[kind="primary"] p, button[kind="primary"] span, [data-testid="stBaseButton-primary"] p {{ color: #ffffff !important; }}

/* Tabs */
[data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--mlp-border); }}
button[data-baseweb="tab"] {{ padding: 8px 14px; background: transparent; }}
button[data-baseweb="tab"] p {{ color: var(--mlp-muted) !important; font-weight: 550; }}
button[data-baseweb="tab"][aria-selected="true"] p {{ color: var(--mlp-accent) !important; }}
[data-baseweb="tab-highlight"] {{ background-color: var(--mlp-accent); }}
[data-baseweb="tab-border"] {{ background-color: var(--mlp-border); }}

/* Expanders */
[data-testid="stExpander"] details {{
  background: var(--mlp-panel); border: 1px solid var(--mlp-border); border-radius: 10px;
}}
[data-testid="stExpander"] summary {{ font-weight: 550; }}
[data-testid="stExpander"] summary p {{ color: var(--mlp-text) !important; }}

/* Inputs */
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"], [data-testid="stTextInput"] input,
[data-testid="stFileUploaderDropzone"] {{
  background: {input_bg} !important; border-color: var(--mlp-border) !important; color: var(--mlp-text) !important;
}}
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea, [data-baseweb="select"] * {{ color: var(--mlp-text) !important; }}
[data-baseweb="select"] svg {{ fill: var(--mlp-muted); }}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] [data-baseweb="menu"] {{
  background: var(--mlp-panel) !important; color: var(--mlp-text) !important;
}}
[data-baseweb="popover"] li, [data-baseweb="popover"] [role="option"] {{ color: var(--mlp-text) !important; }}
[data-baseweb="popover"] [role="option"]:hover {{ background: var(--mlp-accent-soft) !important; }}
.stMultiSelect [data-baseweb="tag"] {{ background: var(--mlp-accent-soft) !important; }}
.stMultiSelect [data-baseweb="tag"] span {{ color: var(--mlp-accent) !important; }}
[data-testid="stSlider"] [role="slider"] {{ background: var(--mlp-accent) !important; }}
[data-testid="stCheckbox"] p, [data-testid="stToggle"] p, [data-testid="stRadio"] p {{ color: var(--mlp-text) !important; }}

/* Alerts */
[data-testid="stAlert"] {{ border-radius: 10px; }}
[data-testid="stAlert"] p {{ color: inherit !important; }}
[data-testid="stAlertContentInfo"] p {{ color: #1e429f !important; }}
[data-testid="stAlertContentWarning"] p {{ color: #8a5300 !important; }}
[data-testid="stAlertContentSuccess"] p {{ color: #0a5c36 !important; }}
[data-testid="stAlertContentError"] p {{ color: #a61b1b !important; }}

/* Dataframes & code */
[data-testid="stDataFrame"] {{ border: 1px solid var(--mlp-border); border-radius: 10px; }}
.stCode, [data-testid="stCode"] pre, code {{ background: var(--mlp-panel2) !important; color: var(--mlp-text) !important; }}
hr {{ border-color: var(--mlp-border) !important; }}

/* Page chrome */
.mlp-page-title {{ display:flex; align-items:center; gap:12px; margin: 0 0 2px 0; }}
.mlp-page-title .icon {{ font-size: 1.9rem; line-height: 1; }}
.mlp-page-title h1 {{
  font-size: 1.85rem !important; font-weight: 700 !important; margin: 0 !important;
  padding: 0 !important; letter-spacing: -0.02em; color: var(--mlp-text) !important;
}}
.mlp-page-subtitle {{ color: var(--mlp-muted) !important; font-size: 0.98rem; margin: 0 0 14px 0; max-width: 1000px; }}
.mlp-section-title {{
  display:flex; align-items:baseline; gap:10px; margin: 6px 0 2px 0;
}}
.mlp-section-title h3 {{
  font-size: 1.15rem !important; font-weight: 650 !important; margin: 0 !important; padding: 0 !important;
  color: var(--mlp-text) !important;
}}
.mlp-section-desc {{ color: var(--mlp-muted) !important; font-size: 0.9rem; margin: 0 0 10px 0; }}

/* Sidebar navigation */
.mlp-brand {{ display:flex; align-items:center; gap:10px; padding: 4px 2px 10px 2px; }}
.mlp-brand .logo {{
  width: 38px; height: 38px; border-radius: 10px; background: var(--mlp-accent);
  display:flex; align-items:center; justify-content:center; font-size: 1.25rem; color:#fff;
}}
.mlp-brand .name {{ font-weight: 700; font-size: 1.05rem; color: var(--mlp-text); line-height: 1.1; }}
.mlp-brand .tag {{ font-size: 0.72rem; color: var(--mlp-muted); text-transform: uppercase; letter-spacing: 0.08em; }}
.mlp-dataset-badge {{
  background: var(--mlp-panel2); border: 1px solid var(--mlp-border); border-radius: 10px;
  padding: 9px 11px; margin: 4px 0 8px 0; font-size: 0.80rem; color: var(--mlp-muted);
}}
.mlp-dataset-badge .ds-name {{ color: var(--mlp-text); font-weight: 600; font-size: 0.86rem; display:block; margin-bottom: 2px; }}
.mlp-dataset-badge .ds-meta {{ display:flex; gap:6px; flex-wrap:wrap; margin-top:5px; }}
.mlp-dataset-badge .chip {{
  background: var(--mlp-accent-soft); color: var(--mlp-accent) !important; border-radius: 6px;
  padding: 1px 6px; font-size: 0.70rem; font-weight: 600;
}}
[data-testid="stSidebar"] [data-testid="stExpander"] {{ margin-bottom: 2px; }}
[data-testid="stSidebar"] [data-testid="stExpander"] details {{
  background: transparent; border: 1px solid transparent; border-radius: 8px;
}}
[data-testid="stSidebar"] [data-testid="stExpander"] details[open] {{
  background: var(--mlp-panel2); border-color: var(--mlp-border);
}}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {{ padding: 6px 8px; }}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p {{ font-size: 0.86rem; font-weight: 600; }}
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {{ padding: 2px 6px 8px 6px; }}
[data-testid="stSidebar"] .stButton > button {{
  text-align: left; justify-content: flex-start; padding: 5px 10px; min-height: 34px;
  border-color: transparent; background: transparent; font-weight: 500; font-size: 0.86rem;
  box-shadow: none;
}}
[data-testid="stSidebar"] .stButton > button:hover {{
  background: var(--mlp-accent-soft); border-color: transparent; color: var(--mlp-accent);
}}
[data-testid="stSidebar"] .stButton > button p {{ text-align: left; width: 100%; }}
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{
  background: var(--mlp-accent) !important; border-color: var(--mlp-accent) !important;
}}
[data-testid="stSidebar"] .stButton > button[kind="primary"] p {{ color: #ffffff !important; }}
div[data-testid="stVerticalBlock"] {{ gap: 0.7rem; }}
@media (max-width: 900px) {{ .mlp-page-title h1 {{ font-size: 1.45rem !important; }} }}
</style>
"""


def apply_theme() -> None:
    """Inject the CSS for the currently selected theme."""
    st.markdown(_css(st.session_state.get("theme", "Light")), unsafe_allow_html=True)


def plotly_template() -> str:
    return "plotly_dark" if is_dark() else "plotly_white"


def apply_plot_theme(fig: go.Figure) -> go.Figure:
    """Make a Plotly figure match the active app theme."""
    dark = is_dark()
    grid = "#2a3140" if dark else "#e6e9f0"
    text = "#e6edf3" if dark else "#1c2430"
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text, family="Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"),
        title_font=dict(color=text, size=15),
        legend=dict(font=dict(color=text)),
        coloraxis_colorbar=dict(tickfont=dict(color=text), title_font=dict(color=text)),
    )
    try:
        fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid,
                         tickfont=dict(color=text), title_font=dict(color=text))
        fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid,
                         tickfont=dict(color=text), title_font=dict(color=text))
    except Exception:
        pass
    for scene in ("scene", "scene2", "scene3", "scene4"):
        if scene in fig.layout and fig.layout[scene] is not None:
            fig.update_layout(**{scene: dict(
                xaxis=dict(gridcolor=grid, backgroundcolor="rgba(0,0,0,0)", color=text,
                           tickfont=dict(color=text), title_font=dict(color=text)),
                yaxis=dict(gridcolor=grid, backgroundcolor="rgba(0,0,0,0)", color=text,
                           tickfont=dict(color=text), title_font=dict(color=text)),
                zaxis=dict(gridcolor=grid, backgroundcolor="rgba(0,0,0,0)", color=text,
                           tickfont=dict(color=text), title_font=dict(color=text)),
            )})
    return fig


def render_chart(fig: go.Figure, key: Optional[str] = None, config: Optional[dict] = None,
                 theme: bool = True) -> None:
    """Render a themed interactive Plotly chart."""
    if theme:
        fig = apply_plot_theme(fig)
    cfg = dict(PLOTLY_CONFIG)
    if config:
        cfg.update(config)
    kwargs = {"width": "stretch", "config": cfg, "theme": None}
    if key:
        kwargs["key"] = key
    st.plotly_chart(fig, **kwargs)


# ---------------------------------------------------------------------------
# Page chrome
# ---------------------------------------------------------------------------

def page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    icon_html = f'<span class="icon">{icon}</span>' if icon else ""
    st.markdown(
        f'<div class="mlp-page-title">{icon_html}<h1>{title}</h1></div>'
        f'<p class="mlp-page-subtitle">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def section(title: str, description: str = "", icon: str = "") -> None:
    icon_html = f"{icon}&nbsp;" if icon else ""
    desc = f'<p class="mlp-section-desc">{description}</p>' if description else ""
    st.markdown(
        f'<div class="mlp-section-title"><h3>{icon_html}{title}</h3></div>{desc}',
        unsafe_allow_html=True,
    )


def metric_row(items: Sequence, columns: Optional[int] = None) -> None:
    """Render metric cards.

    ``items`` is a sequence of ``(label, value)``, ``(label, value, help)`` or
    ``(label, value, help, delta)`` tuples (or dicts with those keys).
    """
    if not items:
        return
    n = columns or len(items)
    cols = st.columns(n)
    for i, item in enumerate(items):
        if isinstance(item, dict):
            label, value, help_ = item.get("label"), item.get("value"), item.get("help")
            delta = item.get("delta")
        else:
            label, value = item[0], item[1]
            help_ = item[2] if len(item) > 2 else None
            delta = item[3] if len(item) > 3 else None
        with cols[i % n]:
            st.metric(label, value, delta=delta, help=help_)


def callout(text: str, kind: str = "info") -> None:
    {"info": st.info, "success": st.success, "warning": st.warning, "error": st.error}[kind](text)


def explanation(markdown_text: str, title: str = "Mathematical reference", expanded: bool = False) -> None:
    with st.expander(title, expanded=expanded):
        st.markdown(markdown_text)


# ---------------------------------------------------------------------------
# Shared dataset bar
# ---------------------------------------------------------------------------

def _sync_config(key: str, field: str) -> None:
    get_data_config()[field] = st.session_state.get(f"p_cfg_{key}")
    # Mirror back to any page-level readers via persisted value (already stored
    # under p_cfg_<key> by the widget wrapper).


def config_controls(prefix: str = "cfg", compact: bool = True) -> dict:
    """Shared split/scaling controls bound to the global data_config."""
    cfg = get_data_config()
    if compact:
        c1, c2, c3, c4 = st.columns([1.1, 1, 1, 1])
    else:
        c1, c2, c3, c4 = st.columns(4)
    with c1:
        test_size = p_slider(
            "Test size", 0.1, 0.5, key="cfg_test_size",
            default=float(cfg.get("test_size", 0.2)),
            step=0.05, on_change=lambda: _sync_config("test_size", "test_size"),
        )
    with c2:
        random_state = p_number_input(
            "Random state", key="cfg_random_state",
            default=int(cfg.get("random_state", 42)), step=1,
            on_change=lambda: _sync_config("random_state", "random_state"),
        )
    with c3:
        scaling = p_selectbox(
            "Scaling", ["standard", "minmax", "robust", "none"], key="cfg_scaling",
            default=cfg.get("scaling", "standard"),
            on_change=lambda: _sync_config("scaling", "scaling"),
        )
    with c4:
        stratify = p_checkbox(
            "Stratify split", key="cfg_stratify",
            default=bool(cfg.get("stratify", True)),
            on_change=lambda: _sync_config("stratify", "stratify"),
        )
    # Keep the shared dict authoritative even if no callback fired this run.
    cfg["test_size"] = float(p_state("cfg_test_size", test_size))
    cfg["random_state"] = int(p_state("cfg_random_state", random_state))
    cfg["scaling"] = p_state("cfg_scaling", scaling)
    cfg["stratify"] = bool(p_state("cfg_stratify", stratify))
    return cfg


def _handle_upload(prefix: str) -> None:
    """Callback-free helper: process the CSV uploader and add as custom dataset."""
    uploaded = st.session_state.get(f"w_{prefix}_uploader")
    # file_uploader returns UploadedFile object which is stored in session state
    if uploaded is None:
        return
    try:
        df_up = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not parse CSV: {exc}")
        return
    if df_up.empty or df_up.shape[1] < 2:
        st.error("The CSV needs at least two columns (one feature and one target).")
        return
    cols = list(df_up.columns)
    tkey, fkey, taskkey, bkey = (f"{prefix}_up_target", f"{prefix}_up_features",
                                 f"{prefix}_up_task", f"{prefix}_up_add")
    target = st.selectbox("Target column", cols, key=tkey, index=len(cols) - 1)
    feature_opts = [c for c in cols if c != target]
    features = st.multiselect("Feature columns", feature_opts, default=feature_opts,
                              key=fkey, help="Categorical features are encoded; missing values are imputed.")
    inferred = infer_task(df_up[target])
    task = st.selectbox("Task type", ["Classification", "Regression"], key=taskkey,
                        index=["Classification", "Regression"].index(inferred))
    name = uploaded.name
    if st.button("Add to shared datasets & use", key=bkey, type="primary"):
        if not features:
            st.error("Select at least one feature column.")
            return
        add_custom_dataset(df_up, name, target, features, task)
        # The persisted store is authoritative; the widget wrapper re-syncs
        # the widget key before instantiation on the next run.
        p_set(f"{prefix}_dataset", f"Custom · {name}")
        st.rerun()


def dataset_bar(
    prefix: str,
    task: Optional[str] = None,
    show_config: bool = True,
    allow_upload: bool = True,
    show_header: bool = True,
    caption: str = "",
) -> Optional[dict]:
    """Render the shared dataset selector + split controls.

    Returns the normalised dataset bundle for the currently active dataset, or
    ``None`` if no dataset is available.
    """
    init_state()  # idempotent: guarantees data_config/dataset exist on every execution path
    options = get_dataset_options(task)
    if not options:
        st.warning("No datasets available.")
        return None

    current = current_dataset_label()
    with st.container(border=True):
        if show_header:
            st.markdown("**Dataset** &nbsp;·&nbsp; the same selection powers every page")
        c1, c2 = st.columns([2.2, 1.4])
        with c1:
            qkey = f"{prefix}_dataset"
            labels = st.session_state.get("task_dataset_labels") or {}
            if current in options:
                # The shared dataset is authoritative: keep this page's
                # selector in sync with it (even if it was last used on
                # another page with a different dataset).
                default_label = current
            else:
                default_label = labels.get(task) if task else None
                if default_label not in options:
                    default_label = p_state(qkey, options[0])
                if default_label not in options:
                    default_label = options[0]
                get_data_config()  # no-op to keep dict alive (ensured by init_state above)
                activate_dataset_label(default_label)
                current = default_label
            # ``_prepare_widget`` syncs the widget key from the persisted store,
            # so update the store before the widget is created.
            p_set(qkey, default_label)
            label = p_selectbox(
                "Active dataset", options, key=qkey, default=default_label,
                on_change=lambda: activate_dataset_label(st.session_state.get(f"p_{qkey}")),
                label_visibility="collapsed",
            )
            if label != current:
                activate_dataset_label(label)
            elif st.session_state.get("dataset") is None:
                activate_dataset_label(default_label)
        with c2:
            if allow_upload:
                with st.popover("Upload CSV", width="stretch"):
                    st.file_uploader("Upload a CSV file", type=["csv"], key=f"{prefix}_uploader")
                    _handle_upload(prefix)
    if caption:
        st.caption(caption)

    if show_config and task is not None:
        config_controls(prefix)
    elif show_config:
        # For task-agnostic pages (Data Space Explorer etc.) stratify is still relevant.
        config_controls(prefix)
    bundle = get_data_bundle()
    return bundle


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def show_dataframe(df: pd.DataFrame, height: Optional[int] = None, hide_index: bool = True) -> None:
    kwargs: dict[str, Any] = {"width": "stretch", "hide_index": hide_index}
    if height is not None:
        kwargs["height"] = height
    st.dataframe(df, **kwargs)


def format_number(value: Any, digits: int = 3) -> str:
    try:
        v = float(value)
        if not np.isfinite(v):
            return "—"
        if abs(v) >= 1000:
            return f"{v:,.2f}"
        return f"{v:.{digits}f}"
    except Exception:
        return str(value)


def label_badge(text: str, kind: str = "info") -> str:
    icons = {"info": "ℹ️", "success": "✅", "warning": "⚠️", "error": "⛔"}
    return f"{icons.get(kind, '')} {text}"
