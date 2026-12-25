"""Machine Learning Playground — application entry point.

A complete, interactive machine-learning laboratory: shared dataset manager,
grouped sidebar navigation, a dedicated interactive 2D/3D Data Space Explorer
and full algorithm pages with real, interactive visualizations.
"""

from __future__ import annotations

import streamlit as st

from utils.state_manager import go_to, init_state, p_radio, get_data_bundle, current_dataset_label

# Page modules --------------------------------------------------------------
from pages.dashboard import render as render_dashboard
from pages.dataset_explorer import render as render_dataset_explorer
from pages.data_space_explorer import render as render_data_space_explorer
from pages.linear_regression import render as render_linear_regression
from pages.gradient_descent import render as render_gradient_descent
from pages.logistic_regression import render as render_logistic_regression
from pages.knn import render as render_knn
from pages.naive_bayes import render as render_naive_bayes
from pages.svm import render as render_svm
from pages.decision_tree import render as render_decision_tree
from pages.random_forest import render as render_random_forest
from pages.extra_trees import render as render_extra_trees
from pages.xgboost_page import render as render_xgboost
from pages.mlp import render as render_mlp
from pages.model_comparison import render as render_model_comparison
from pages.preprocessing import render as render_preprocessing
from pages.evaluation import render as render_evaluation

PAGE_TITLE = "Machine Learning Playground"
PAGE_ICON = "🧠"

# Ordered navigation groups: (group label, icon, [(page title, icon, renderer)])
NAV_GROUPS = [
    ("Home", "🏠", [
        ("Dashboard", "🧭", render_dashboard),
        ("Dataset Explorer", "📁", render_dataset_explorer),
        ("Data Space Explorer", "🌌", render_data_space_explorer),
    ]),
    ("Supervised Learning", "📈", [
        ("Linear Regression", "📈", render_linear_regression),
        ("Logistic Regression", "📊", render_logistic_regression),
        ("K-Nearest Neighbors", "🔍", render_knn),
        ("Naive Bayes", "🧮", render_naive_bayes),
        ("Support Vector Machine", "🛡️", render_svm),
    ]),
    ("Tree-Based Learning", "🌳", [
        ("Decision Tree", "🌲", render_decision_tree),
        ("Random Forest", "🌳", render_random_forest),
        ("Extra Trees", "🎲", render_extra_trees),
        ("XGBoost", "🚀", render_xgboost),
    ]),
    ("Deep Learning", "🧠", [
        ("Multilayer Perceptron", "🧠", render_mlp),
    ]),
    ("Optimization", "⚡", [
        ("Gradient Descent", "⚡", render_gradient_descent),
    ]),
    ("Model Analysis", "🔬", [
        ("Model Comparison", "⚖️", render_model_comparison),
        ("Data Preprocessing", "🧹", render_preprocessing),
        ("Model Evaluation", "📏", render_evaluation),
    ]),
]

# Flat lookup: title -> (icon, renderer, group)
PAGES = {}
for _gname, _gicon, _pages in NAV_GROUPS:
    for _title, _icon, _fn in _pages:
        PAGES[_title] = (_icon, _fn, _gname)

# Titles used by older test scripts / external links.
PAGE_ALIASES = {
    "Gradient Descent Playground": "Gradient Descent",
}


def resolve_page(title: str) -> str:
    title = PAGE_ALIASES.get(title, title)
    return title if title in PAGES else "Dashboard"


def _render_brand_and_dataset() -> None:
    st.sidebar.markdown(
        """
        <div class="mlp-brand">
            <div class="logo">🧠</div>
            <div>
                <div class="name">ML Playground</div>
                <div class="tag">Interactive laboratory</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    bundle = get_data_bundle()
    if bundle is None:
        st.sidebar.markdown(
            '<div class="mlp-dataset-badge"><span class="ds-name">No dataset loaded</span>'
            "Pick one from Dataset Explorer.</div>",
            unsafe_allow_html=True,
        )
        return
    if bundle["task"] == "Classification":
        extra = f"{bundle['n_classes']} classes"
    else:
        extra = "continuous target"
    st.sidebar.markdown(
        f"""
        <div class="mlp-dataset-badge">
            <span class="ds-name">📦 {bundle['name']}</span>
            <div class="ds-meta">
                <span class="chip">{bundle['task']}</span>
                <span class="chip">{bundle['n_rows']} rows</span>
                <span class="chip">{bundle['n_features']} features</span>
            </div>
            <div style="margin-top:6px;">Target: <b>{bundle['target']}</b> · {extra}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(active_page: str) -> None:
    with st.sidebar:
        _render_brand_and_dataset()

        for group_name, group_icon, pages in NAV_GROUPS:
            active_in_group = any(title == active_page for title, _, _ in pages)
            with st.expander(f"{group_icon}  {group_name}", expanded=active_in_group):
                for title, icon, _ in pages:
                    st.button(
                        f"{icon}  {title}",
                        key=f"navbtn_{title}",
                        type="primary" if title == active_page else "secondary",
                        width="stretch",
                        on_click=go_to,
                        args=(title,),
                    )

        st.markdown("---")
        p_radio("Theme", ["Light", "Dark"], key="app_theme",
                default=st.session_state.get("theme", "Light"),
                horizontal=True,
                on_change=lambda: st.session_state.__setitem__(
                    "theme", st.session_state.get("p_app_theme", "Light")))
        st.session_state.theme = st.session_state.get("p_app_theme", st.session_state.get("theme", "Light"))
        st.session_state.dark_theme = st.session_state.theme == "Dark"
        st.caption("All models and trajectories are computed from real data — no mocked results.")


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()

    active_page = resolve_page(st.session_state.get("current_page", "Dashboard"))
    st.session_state.current_page = active_page

    # Theme must be resolved before CSS is injected.
    st.session_state.theme = st.session_state.get("p_app_theme", st.session_state.get("theme", "Light"))
    st.session_state.dark_theme = st.session_state.theme == "Dark"
    from utils.ui import apply_theme
    apply_theme()

    # Track visited pages for the dashboard learning progress.
    visited = st.session_state.get("visited_topics")
    if visited is None:
        visited = set(st.session_state.get("completed_topics", set()))
        st.session_state.visited_topics = visited
    visited.add(active_page)

    render_sidebar(active_page)

    icon, render_fn, _group = PAGES[active_page]
    try:
        render_fn()
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"An error occurred while rendering the '{active_page}' page: {exc}")
        st.exception(exc)


if __name__ == "__main__":
    main()
