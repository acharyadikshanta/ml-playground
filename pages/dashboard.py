"""Dashboard — overview, quick actions and learning progress."""

from __future__ import annotations

import streamlit as st

from utils.state_manager import get_data_bundle, go_to
from utils.ui import metric_row, page_header, section


def _go(page: str) -> None:
    go_to(page)


CATEGORY_INFO = {
    "Home": "Load datasets, inspect their structure, and explore observations in interactive 2D and 3D space.",
    "Supervised Learning": "Learn how classic models predict labels and continuous targets from features.",
    "Tree-Based Learning": "Recursive partitioning, bagging, extremely randomized trees and gradient boosting.",
    "Deep Learning": "Build a neural network layer by layer and watch backpropagation train it.",
    "Optimization": "See gradient descent move over a real cost surface, step by step.",
    "Model Analysis": "Compare models fairly, clean and prepare data, and evaluate the final result.",
}

GROUP_PAGES = {
    "Home": ["Dashboard", "Dataset Explorer", "Data Space Explorer"],
    "Supervised Learning": ["Linear Regression", "Logistic Regression", "K-Nearest Neighbors",
                            "Naive Bayes", "Support Vector Machine"],
    "Tree-Based Learning": ["Decision Tree", "Random Forest", "Extra Trees", "XGBoost"],
    "Deep Learning": ["Multilayer Perceptron"],
    "Optimization": ["Gradient Descent"],
    "Model Analysis": ["Model Comparison", "Data Preprocessing", "Model Evaluation"],
}

GROUP_ICONS = {
    "Home": "🏠", "Supervised Learning": "📈", "Tree-Based Learning": "🌳",
    "Deep Learning": "🧠", "Optimization": "⚡", "Model Analysis": "🔬",
}

PAGE_ICONS = {
    "Dashboard": "🧭", "Dataset Explorer": "📁", "Data Space Explorer": "🌌",
    "Linear Regression": "📈", "Logistic Regression": "📊", "K-Nearest Neighbors": "🔍",
    "Naive Bayes": "🧮", "Support Vector Machine": "🛡️", "Decision Tree": "🌲",
    "Random Forest": "🌳", "Extra Trees": "🎲", "XGBoost": "🚀",
    "Multilayer Perceptron": "🧠", "Gradient Descent": "⚡",
    "Model Comparison": "⚖️", "Data Preprocessing": "🧹", "Model Evaluation": "📏",
}


def render() -> None:
    page_header(
        "Machine Learning Playground",
        "An interactive laboratory for understanding machine learning by doing. Load one dataset, "
        "explore it in 2D and 3D, then train real models and watch how every hyperparameter changes "
        "the fit.",
        icon="🧠",
    )

    bundle = get_data_bundle()
    visited = st.session_state.get("visited_topics", set())
    n_models = len(st.session_state.get("trained_models", {}) or {})
    total_pages = sum(len(v) for v in GROUP_PAGES.values())

    if bundle is None:
        metric_row([
            ("Active dataset", "Not loaded"),
            ("Rows × features", "—"),
            ("Task", "—"),
            ("Models trained", str(n_models)),
            ("Pages visited", f"{len(visited & set(PAGE_ICONS))}/{total_pages}"),
        ])
    else:
        task_detail = (f"{bundle['n_classes']} classes" if bundle["task"] == "Classification"
                       else "regression")
        metric_row([
            ("Active dataset", bundle["name"]),
            ("Rows × features", f"{bundle['n_rows']} × {bundle['n_features']}"),
            ("Task", f"{bundle['task']} · {task_detail}"),
            ("Target column", bundle["target"]),
            ("Models trained", str(n_models)),
        ])

    # ------------------------------------------------------------------
    # Quick actions
    # ------------------------------------------------------------------
    section("Quick actions", "Jump straight into the three most-used workflows.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.button("📁  Choose a dataset", key="dash_go_de", width="stretch", type="primary",
                  on_click=_go, args=("Dataset Explorer",),
                  help="Load a built-in dataset or upload your own CSV.")
    with c2:
        st.button("🌌  Explore data space", key="dash_go_dse", width="stretch",
                  on_click=_go, args=("Data Space Explorer",),
                  help="Interactive 2D/3D scatter views, PCA and t-SNE.")
    with c3:
        st.button("⚖️  Compare models", key="dash_go_comp", width="stretch",
                  on_click=_go, args=("Model Comparison",),
                  help="Train several algorithms on the same split and compare them.")
    with c4:
        st.button("📏  Evaluate a model", key="dash_go_eval", width="stretch",
                  on_click=_go, args=("Model Evaluation",),
                  help="Metrics, confusion matrix, ROC, residuals and more.")

    # ------------------------------------------------------------------
    # Categories
    # ------------------------------------------------------------------
    section("Explore the laboratory", "Every page shares the same active dataset. Pick a topic to begin.")
    group_names = list(GROUP_PAGES.keys())
    for row_start in range(0, len(group_names), 3):
        cols = st.columns(3)
        for col, gname in zip(cols, group_names[row_start:row_start + 3]):
            with col:
                with st.container(border=True):
                    st.markdown(
                        f"#### {GROUP_ICONS[gname]} {gname}\n"
                        f"<span style='font-size:0.88rem'>{CATEGORY_INFO[gname]}</span>",
                        unsafe_allow_html=True,
                    )
                    for page in GROUP_PAGES[gname]:
                        is_active = st.session_state.get("current_page") == page
                        st.button(
                            f"{PAGE_ICONS[page]}  {page}",
                            key=f"dash_go_{page}",
                            width="stretch",
                            type="primary" if is_active else "secondary",
                            on_click=_go, args=(page,),
                        )

    # ------------------------------------------------------------------
    # Learning progress
    # ------------------------------------------------------------------
    section("Learning progress", "Pages you have opened in this session.")
    visited_count = sum(1 for p in PAGE_ICONS if p in visited)
    st.progress(visited_count / total_pages, text=f"{visited_count} of {total_pages} pages visited")
    cols = st.columns(3)
    ordered_pages = [p for pages in GROUP_PAGES.values() for p in pages if p != "Dashboard"]
    for i, page in enumerate(ordered_pages):
        mark = "✅" if page in visited else "⬜"
        cols[i % 3].markdown(
            f"{mark} &nbsp; {PAGE_ICONS[page]} &nbsp; **{page}**"
            + (" &nbsp;·&nbsp; current" if st.session_state.get("current_page") == page else "")
        )

    with st.expander("How this laboratory is organised", expanded=False):
        st.markdown(
            """
- **One shared dataset.** Whatever you pick in any Dataset selector becomes the active dataset for
  every page. The train/test split, random state and scaling are shared too, so comparisons stay fair.
- **Real visualizations.** Every scatter point is an observation; every boundary, surface, cost curve
  and optimization trajectory comes from actual model predictions or from the gradient-descent math.
- **2D and 3D everywhere.** Classification pages include a shared *Visualization Studio* with 2D
  decision slices and 3D prediction regions/probability surfaces. When a model uses more than three
  features, the extra features are held at reference values and this is stated on screen.
- **Nothing is hidden.** Metrics are computed from the test split, scalers are always fitted on the
  training data only, and every chart is interactive (hover, zoom, pan, export).
            """
        )
