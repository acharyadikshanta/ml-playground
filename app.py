"""Streamlit entry point for the Machine Learning Playground.

Handles shared bootstrap, the dataset/navigation sidebar and central page
routing through ``st.navigation``.
"""

from __future__ import annotations

import streamlit as st

from utils.state_manager import go_to, init_state, p_radio, get_data_bundle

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
from pages.neural_network_playground import render as render_neural_lab
from pages.model_comparison import render as render_model_comparison
from pages.preprocessing import render as render_preprocessing
from pages.evaluation import render as render_evaluation
from pages.ensemble_basics import render as render_ensemble_basics
from pages.ensemble_bagging import render as render_ensemble_bagging
from pages.ensemble_boosting import render as render_ensemble_boosting
from pages.stacking_blending import render as render_stacking_blending
from pages.ensemble_advanced import render as render_ensemble_advanced
from pages.ensemble_comparison import render as render_ensemble_comparison

PAGE_TITLE = "Machine Learning Playground"

# (group label, [(page title, renderer, url path)])
NAV_GROUPS = [
    ("Home", [
        ("Dashboard", render_dashboard, "dashboard"),
        ("Dataset Explorer", render_dataset_explorer, "dataset-explorer"),
        ("Data Space Explorer", render_data_space_explorer, "data-space-explorer"),
    ]),
    ("Supervised Learning", [
        ("Linear Regression", render_linear_regression, "linear-regression"),
        ("Logistic Regression", render_logistic_regression, "logistic-regression"),
        ("K-Nearest Neighbors (KNN)", render_knn, "knn"),
        ("Naive Bayes", render_naive_bayes, "naive-bayes"),
        ("Support Vector Machine (SVM)", render_svm, "svm"),
        ("XGBoost", render_xgboost, "xgboost"),
    ]),
    ("Tree-Based Learning", [
        ("Decision Tree", render_decision_tree, "decision-tree"),
        ("Random Forest", render_random_forest, "random-forest"),
        ("Extra Trees", render_extra_trees, "extra-trees"),
    ]),
    ("Ensemble Learning", [
        ("Voting & Averaging", render_ensemble_basics, "voting-averaging"),
        ("Bagging & Forests", render_ensemble_bagging, "bagging-forests"),
        ("Boosting Ensembles", render_ensemble_boosting, "boosting-ensembles"),
        ("Stacking & Blending Lab", render_stacking_blending, "stacking-blending"),
        ("Advanced Ensembles", render_ensemble_advanced, "advanced-ensembles"),
        ("Ensemble Comparison", render_ensemble_comparison, "ensemble-comparison"),
    ]),
    ("Deep Learning", [
        ("Multilayer Perceptron (MLP)", render_mlp, "mlp"),
        ("Neural Network Playground", render_neural_lab, "neural-network-playground"),
    ]),
    ("Optimization", [
        ("Gradient Descent", render_gradient_descent, "gradient-descent"),
    ]),
    ("Model Analysis", [
        ("Preprocessing", render_preprocessing, "preprocessing"),
        ("Model Comparison", render_model_comparison, "model-comparison"),
        ("Evaluation", render_evaluation, "evaluation"),
    ]),
]

PAGES = {}
for _gname, _pages in NAV_GROUPS:
    for _title, _fn, _url in _pages:
        PAGES[_title] = (_fn, _gname, _url)

# Old page titles kept for compatibility with older links/cards.
PAGE_ALIASES = {
    "Gradient Descent Playground": "Gradient Descent",
    "K-Nearest Neighbors": "K-Nearest Neighbors (KNN)",
    "Support Vector Machine": "Support Vector Machine (SVM)",
    "Multilayer Perceptron": "Multilayer Perceptron (MLP)",
    "Data Preprocessing": "Preprocessing",
    "Model Evaluation": "Evaluation",
}


def resolve_page(title: str) -> str:
    title = PAGE_ALIASES.get(title, title)
    return title if title in PAGES else "Dashboard"


def _render_brand_and_dataset() -> None:
    st.sidebar.markdown(
        """
        <div class="mlp-brand">
            <div class="logo">ML</div>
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
            <span class="ds-name">{bundle['name']}</span>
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

        for group_name, pages in NAV_GROUPS:
            active_in_group = any(title == active_page for title, _, _ in pages)
            with st.expander(group_name, expanded=active_in_group):
                for title, _, _ in pages:
                    st.button(
                        title,
                        key=f"navbtn_{title}",
                        type="primary" if title == active_page else "secondary",
                        width="stretch",
                        on_click=go_to,
                        args=(title,),
                    )

        st.markdown("---")
        p_radio(
            "Theme", ["Dark", "Light"], key="app_theme",
            default=st.session_state.get("theme", "Dark"),
            horizontal=True,
            on_change=lambda: st.session_state.__setitem__(
                "theme", st.session_state.get("p_app_theme", "Dark")),
        )
        st.session_state.theme = st.session_state.get(
            "p_app_theme", st.session_state.get("theme", "Dark"))
        st.session_state.dark_theme = st.session_state.theme == "Dark"
        st.caption("All models and trajectories are computed from the loaded data, with no mocked results.")


def _build_navigation():
    sections = {}
    page_objects = {}
    for group_name, pages in NAV_GROUPS:
        items = []
        for title, renderer, url_path in pages:
            page = st.Page(renderer, title=title, url_path=url_path)
            items.append(page)
            page_objects[title] = page
        sections[group_name] = items
    return sections, page_objects


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()

    # Theme must be resolved before CSS is injected.
    theme = st.session_state.get("p_app_theme", st.session_state.get("theme", "Dark"))
    if theme not in ("Dark", "Light"):
        theme = "Dark"
    st.session_state.theme = theme
    st.session_state.dark_theme = theme == "Dark"
    from utils.ui import apply_theme
    apply_theme()

    # Hidden st.navigation disables Streamlit's automatic pages/ sidebar while
    # giving every page a stable URL and a single registration.
    sections, page_objects = _build_navigation()
    current_page = st.navigation(sections, position="hidden")

    target = st.session_state.pop("nav_target", None)
    if target:
        target = resolve_page(target)
        if target != current_page.title:
            st.session_state.current_page = target
            st.switch_page(page_objects[target])

    active_page = current_page.title
    st.session_state.current_page = active_page

    visited = st.session_state.get("visited_topics")
    if visited is None:
        visited = set(st.session_state.get("completed_topics", set()))
        st.session_state.visited_topics = visited
    visited.add(active_page)

    render_sidebar(active_page)

    try:
        current_page.run()
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"An error occurred while rendering the '{active_page}' page: {exc}")
        st.exception(exc)


if __name__ == "__main__":
    main()
