"""Ensemble Learning - Voting & Averaging (hard, soft, weighted, regressors)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.ensemble import analysis, plots
from utils.ensemble.algorithms import (
    FAMILY_VOTING,
    base_learner_names,
    default_params,
    get_spec,
    techniques_for_family,
)
from utils.ensemble.custom import _safe_proba
from utils.ensemble.explanations import CONCEPTS
from utils.ensemble.views import (
    concept_reference,
    ensemble_extra_tabs,
    explain_technique,
    member_boundaries_panel,
    member_table_panel,
    technique_intuition,
    train_with_feedback,
)
from utils.state_manager import p_multiselect, p_number_input, p_selectbox, p_slider, split_bundle
from utils.studio import render_results, training_panel
from utils.ui import dataset_bar, metric_row, page_header, render_chart, section, show_dataframe


def _voting_mechanics_panel(bundle, key_prefix: str, params: dict, technique: str) -> None:
    est = bundle.estimator
    split = bundle.extras["split"]
    task = bundle.task
    names = [str(n) for n, _ in est.estimators]
    members = list(est.estimators_)
    scaler = split.get("scaler")
    Xte_raw = bundle.X_test
    Xte = split["X_test_scaled"] if scaler is not None else Xte_raw
    n_test = len(bundle.y_test)
    row = int(p_slider("Test observation to inspect", 0, n_test - 1, key=f"{key_prefix}_row",
                       default=0, step=1))
    x_row = Xte[row:row + 1]

    if task == "Classification":
        class_names = [str(c) for c in bundle.class_names]
        K = len(class_names)
        hard = technique in {"hard_voting", "max_voting"} or getattr(est, "voting", "hard") == "hard"
        if technique == "weighted_voting":
            weights = np.asarray(est.weights if getattr(est, "weights", None) is not None else np.ones(len(members)), float)
        elif technique == "soft_voting":
            weights = np.asarray(est.weights if getattr(est, "weights", None) is not None else np.ones(len(members)), float)
        else:
            weights = np.ones(len(members), dtype=float)
        total_w = float(weights.sum()) if weights.sum() > 0 else 1.0
        member_preds = np.array([int(np.asarray(m.predict(x_row)).ravel()[0]) for m in members])
        if hard:
            contrib = np.zeros((len(members), K), dtype=float)
            contrib[np.arange(len(members)), np.clip(member_preds, 0, K - 1)] = 1.0
            aggregate = contrib.sum(axis=0)
            winner = int(np.argmax(aggregate))
            confidence = float(aggregate[winner] / max(1, len(members)))
            x_title = "Votes cast"
            chart_title = "Votes cast by every base classifier for this observation"
        else:
            probs = np.vstack([_safe_proba(m, x_row, K)[0] for m in members])
            contrib = probs * weights[:, None] / total_w
            aggregate = contrib.sum(axis=0)
            winner = int(np.argmax(aggregate))
            confidence = float(aggregate[winner])
            x_title = "Normalised weighted probability contribution"
            chart_title = "Probability contribution of every base classifier for this observation"
        actual = int(bundle.y_test[row])
        pred = int(np.asarray(est.predict(x_row)).ravel()[0])
        metric_row([
            ("Actual class", class_names[actual]),
            ("Ensemble prediction", class_names[pred]),
            ("Correct?", "Yes" if pred == actual else "No"),
            ("Winner score / confidence", f"{confidence:.4f}"),
            ("Base learners", str(len(members))),
        ])
        rows = []
        for i, (name, m) in enumerate(zip(names, members)):
            r = {"Base learner": name, "Prediction": class_names[member_preds[i]],
                 "Weight": weights[i]}
            if not hard:
                for k in range(K):
                    r[f"P(class {class_names[k]})"] = float(probs[i, k])
            r["Share of total score"] = float(contrib[i, winner])
            rows.append(r)
        show_dataframe(pd.DataFrame(rows).round(4))
        fig = plots.voting_breakdown_figure(
            names, contrib, aggregate, class_names,
            title=f"{chart_title} (test row {row + 1})", x_title=x_title,
        )
        render_chart(fig, key=f"{key_prefix}_vote_breakdown")
        st.caption(
            "The final row is the ensemble score. **Hard voting** counts one vote per classifier and "
            "the class with most votes wins (ties go to the first class). **Soft / weighted voting** "
            "averages class probabilities, so a confident model can outweigh two uncertain ones. "
            f"Prediction for this row: **{class_names[pred]}**, actual: **{class_names[actual]}**."
        )
        # Agreement with the ensemble across all test rows.
        all_preds = np.vstack([np.asarray(m.predict(Xte)).astype(int).ravel() for m in members])
        agree = np.mean(all_preds == np.asarray(bundle.y_pred_test).reshape(1, -1), axis=1)
        render_chart(
            plots.horizontal_scores_figure(
                names, agree, title="How often each base classifier agrees with the ensemble (all test rows)",
                x_title="Agreement rate with ensemble", color=plots.PALETTE[2], text_fmt=".3f",
            ),
            key=f"{key_prefix}_vote_agree",
        )
        st.caption("A base model that rarely agrees with the ensemble is either contributing a useful "
                   "minority view on hard rows or mostly adding noise; check its individual score in the "
                   "Members vs ensemble tab.")
    else:
        target = bundle.extras.get("target", "target")
        weights = np.asarray(getattr(est, "weights", None) if getattr(est, "weights", None) is not None
                             else np.ones(len(members)), dtype=float)
        total_w = float(weights.sum())
        member_preds = np.array([float(np.asarray(m.predict(x_row)).ravel()[0]) for m in members])
        ens_pred = float(np.asarray(est.predict(x_row)).ravel()[0])
        actual = float(bundle.y_test[row])
        labels = [f"{n} (w={w:g})" for n, w in zip(names, weights)]
        metric_row([
            ("Actual target", f"{actual:.4f}"),
            ("Ensemble prediction", f"{ens_pred:.4f}"),
            ("Absolute error", f"{abs(ens_pred - actual):.4f}"),
            ("Weights sum", f"{total_w:.3f}"),
            ("Base learners", str(len(members))),
        ])
        show_dataframe(pd.DataFrame({
            "Base learner": names, "Weight": weights, "Prediction": member_preds,
            "Weighted contribution": member_preds * weights / total_w,
        }).round(4))
        fig = plots.horizontal_scores_figure(
            labels, member_preds, title=f"Member predictions vs ensemble average (test row {row + 1})",
            x_title=target, vline=ens_pred, vline_text=f"Ensemble = {ens_pred:.4f}",
        )
        render_chart(fig, key=f"{key_prefix}_avg_breakdown")
        st.caption("Averaging (VotingRegressor with equal weights) returns the arithmetic mean of member "
                   "predictions; weighted averaging multiplies each member by its weight and divides by "
                   "the sum of weights. The dashed line is the actual ensemble output for this row.")


def render() -> None:
    page_header(
        "Voting & Averaging Ensembles",
        "Combine several classifiers by counting votes (hard / max voting) or averaging probabilities "
        "(soft / weighted voting), and combine regressors by averaging their numeric predictions.",
    )
    bundle_in = dataset_bar(
        "ens_vote", task=None,
        caption="Works with any classification or regression dataset; the technique list adapts to the task.",
    )
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    task = split["task"]
    specs = techniques_for_family(FAMILY_VOTING, task)
    if not specs:
        st.warning("No voting/averaging technique supports this task.")
        return

    section("Technique & hyperparameters",
            "Voting uses classification datasets; Averaging uses regression datasets. Only relevant "
            "controls are shown for the selected technique.")
    with st.container(border=True):
        default_label = specs[0].name
        options = [s.name for s in specs]
        selected_label = p_selectbox("Technique", options, key=f"ens_vote_tech_{task[:3]}", default=default_label)
        spec = next(s for s in specs if s.name == selected_label)
        key = spec.key
        share_weights = True
        tech_label = f"{spec.family} · {spec.name}"

    default_bases = base_learner_names(task)[:3]
    task_suffix = "c" if task == "Classification" else "r"
    opts = base_learner_names(task)
    with st.container(border=True):
        bases = p_multiselect(
            "Base learners", opts, key=f"ens_vote_bases_{task_suffix}", default=default_bases,
            help="At least two different base learners. Diversity between model families makes voting "
                 "more effective than combining near-identical models.",
        )
        weights = None
        weighted = key in {"weighted_voting", "weighted_averaging"}
        if len(bases) >= 2:
            if weighted or (key in {"soft_voting", "averaging", "hard_voting"}):
                if weighted:
                    c = st.columns(min(4, len(bases)))
                    weights = []
                    for i, name in enumerate(bases):
                        with c[i % len(c)]:
                            w = st.number_input(
                                f"Weight · {name}", min_value=0.0, max_value=10.0, value=1.0,
                                step=0.25, key=f"ens_vote_w_{task_suffix}_{key}_{i}_{name}",
                                help="Non-negative influence; only relative sizes matter.",
                            )
                            weights.append(float(w))
                    st.caption("Weights are fixed by you, not learned from data. Larger weight = more "
                               "influence on the combined probability / prediction.")
                    if sum(weights) <= 0:
                        st.error("At least one weight must be positive.")
                        return
                else:
                    weights = None
        c1, c2 = st.columns([1, 3])
        with c1:
            rs = int(p_number_input("Random state", key=f"ens_vote_rs_{task_suffix}", default=42, step=1))

    if len(bases) < 2:
        st.warning("Select at least two base learners to build an ensemble.")
        return
    if key in {"hard_voting", "max_voting"}:
        bases = bases[:]
        if len(bases) % 2 == 0:
            st.caption("Tip: with an even number of binary classifiers, hard votes can tie; add one more "
                       "classifier or use soft voting.")
    params = {"base_learners": list(bases), "weights": weights if weighted else None, "random_state": rs}
    hyper = analysis.hyper_string(key, params)
    clicked = bool(training_panel(
        "ens_vote_train", "Train voting / averaging ensemble",
        note="Every base learner is trained on the same shared training split, then combined by the chosen rule.",
    ))
    bundle = train_with_feedback("ens_vote", key, params, split, clicked=clicked, spinner="Training base learners ...")
    if bundle is None:
        return
    technique_intuition(key)

    metric_row([
        ("Technique", get_spec(key).name),
        ("Base learners", f"{len(bases)}"),
        ("Rule", "weighted mean" if weighted else ("hard vote" if key in {"hard_voting", "max_voting"} else "mean")),
        ("Implementation", bundle.extras.get("implementation", "-")[:46]),
    ])
    section("Results", "Metrics on the shared test split, interactive 2D/3D views, voting mechanics, "
                       "member comparison and diagnostics.")

    def mechanics():
        _voting_mechanics_panel(bundle, "ens_vote", params, key)

    extra = [
        ("Voting mechanics", mechanics),
        ("Members vs ensemble", lambda: member_table_panel(bundle, "ens_vote")),
        ("Decision boundaries: members vs ensemble" if task == "Classification"
         else "Response curves: members vs ensemble",
         lambda: member_boundaries_panel(bundle, "ens_vote")),
    ]
    extra += ensemble_extra_tabs(
        bundle, "ens_vote", include_importance=False, include_learning=True,
        include_confusion=True, include_roc=True,
    )
    render_results(bundle, "ens_vote", extra_tabs=extra)

    explain_technique(key)
    concept_reference(["Ensemble learning", "Majority voting", "Weighted voting",
                       "Bias-variance trade-off", "Voting vs Stacking vs Blending"])
