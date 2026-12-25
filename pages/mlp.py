"""Multilayer Perceptron (PyTorch) — build, train and look inside a neural network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, log_loss

from models.torch_mlp import TorchMLPClassifier
from utils.state_manager import p_checkbox, p_number_input, p_selectbox, p_slider, split_bundle
from utils.studio import (
    data_signature, fit_model, render_results, stale_notice, standard_diagnostics,
    training_panel, _signature,
)
from utils.ui import callout, dataset_bar, explanation, metric_row, page_header, render_chart, section, show_dataframe
from utils import visualization_2d as v2

ACTIVATIONS = ["relu", "leaky_relu", "tanh", "sigmoid", "elu"]
ACT_LABEL = {"relu": "ReLU", "leaky_relu": "Leaky ReLU", "tanh": "Tanh", "sigmoid": "Sigmoid", "elu": "ELU"}
OPTIMIZERS = ["Adam", "SGD", "Momentum", "RMSprop"]
BATCH_SIZES = [16, 32, 64, 128, "full"]


def _arch_summary(est) -> str:
    parts = [f"{est.input_dim_} inputs"]
    for u, a, d in zip(est.hidden, est.activations, est.dropout):
        parts.append(f"Dense({u}, {ACT_LABEL.get(a, a)})" + (f" + Dropout({d:g})" if d > 0 else ""))
    parts.append(f"Dense({est.n_classes_}, softmax)")
    return " → ".join(parts)


def _n_params(est) -> int:
    return int(sum(p.numel() for p in est.parameters()))


# ---------------------------------------------------------------------------
# Architecture diagram + weights
# ---------------------------------------------------------------------------

def _diagram(bundle, max_nodes: int = 12) -> go.Figure:
    est = bundle.estimator
    arch = est.architecture()
    n_layers = len(arch) + 1                      # input + hidden + output
    sizes = [est.input_dim_] + [layer["out"] for layer in arch]
    in_names = bundle.feature_names
    out_names = [str(c) for c in bundle.class_names]
    max_per_layer = max(sizes)
    # Vertical positions (centered), show at most max_nodes per layer
    shown_idx = []
    for s in sizes:
        if s <= max_nodes:
            shown_idx.append(list(range(s)))
        else:
            k = max_nodes // 2
            shown_idx.append(list(range(k)) + list(range(s - (max_nodes - k), s)))
    pos = []
    for li, s in enumerate(sizes):
        idx = shown_idx[li]
        ys = np.linspace(0.5, -0.5, len(idx)) if len(idx) > 1 else np.array([0.0])
        pos.append({u: (float(li), float(y)) for u, y in zip(idx, ys)})

    fig = go.Figure()
    # Edges between every consecutive pair of layers (weights of the layer on the right)
    for li, layer in enumerate(arch):
        W = layer["weights"]                     # (out, in)
        b = layer["bias"]
        left, right = li, li + 1
        max_abs = float(np.abs(W).max()) or 1.0
        pairs = [(i, o) for o in shown_idx[right] for i in shown_idx[left]]
        pairs.sort(key=lambda p: -abs(float(W[p[1], p[0]])))
        top = max(90, 8 * len(pairs))
        for i, o in pairs[:top]:
            w = float(W[o, i])
            x0, y0 = pos[left][i]
            x1, y1 = pos[right][o]
            strength = abs(w) / max_abs
            col = "37,99,235" if w >= 0 else "220,38,38"
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", showlegend=False,
                                     line=dict(color=f"rgba({col},{0.15 + 0.6 * strength:.2f})",
                                               width=0.4 + 2.8 * strength),
                                     hovertemplate=f"{layer['name']}: w[{o},{i}] = {w:+.4f}<extra></extra>"))
    # Nodes
    for li, s in enumerate(sizes):
        idx = shown_idx[li]
        xs = [pos[li][u][0] for u in idx]
        ys = [pos[li][u][1] for u in idx]
        if li == 0:
            labels = [str(in_names[u]) if u < len(in_names) else f"x{u}" for u in idx]
            color = v2.PALETTE[2]
            hover = [f"Input: {lab}<br>(feature u{u})" for u, lab in zip(idx, labels)]
        elif li == n_layers - 1:
            labels = [out_names[u] if u < len(out_names) else f"class {u}" for u in idx]
            color = v2.PALETTE[3]
            bvec = arch[-1]["bias"]
            hover = [f"Output: {lab}<br>bias b = {bvec[u]:+.4f}" for u, lab in zip(idx, labels)]
        else:
            layer = arch[li - 1]
            labels = [str(u + 1) for u in idx]
            color = v2.PALETTE[0] if li % 2 == 1 else v2.PALETTE[1]
            bvec = layer["bias"]
            hover = [f"{layer['name']} · unit {u + 1}<br>bias b = {bvec[u]:+.4f}" for u in idx]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=labels, name=f"Layer {li}",
                                 textposition="middle right", textfont=dict(size=10, color="#334155"),
                                 marker=dict(size=18, color=color, line=dict(width=1.5, color="#0f172a")),
                                 hovertext=hover, hoverinfo="text", showlegend=False))
        total = sizes[li]
        if total > len(idx):
            fig.add_annotation(x=li, y=-0.62, text=f"{total - len(idx)} more", showarrow=False,
                               font=dict(size=10, color="#64748b"))
        header = ("Input layer" if li == 0 else
                  f"{arch[li - 1]['name']} · {ACT_LABEL.get(arch[li - 1]['activation'], arch[li - 1]['activation'])}"
                  + (f" · dropout {arch[li - 1]['dropout']:g}" if arch[li - 1]["dropout"] > 0 else "")
                  if li < n_layers - 1 else "Output layer · softmax")
        fig.add_annotation(x=li, y=0.66, text=f"<b>{header}</b><br>{total} units", showarrow=False,
                           font=dict(size=11, color="#0f172a"), align="center")
    fig.update_layout(title="Network architecture — node colour = layer, line colour = sign of weight (blue +, red −), "
                            "line thickness ∝ |weight|",
                      height=140 + 46 * max(len(x) for x in shown_idx), showlegend=False,
                      xaxis=dict(visible=False, range=[-0.45, n_layers - 0.55]),
                      yaxis=dict(visible=False, range=[-0.72, 0.86]),
                      margin=dict(l=20, r=20, t=70, b=20), plot_bgcolor="rgba(0,0,0,0)")
    return fig


def _architecture_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    arch = est.architecture()
    metric_row([
        ("Input features", f"{est.input_dim_}"),
        ("Hidden layers", f"{len(est.hidden)}"),
        ("Hidden units", " → ".join(str(h) for h in est.hidden)),
        ("Output classes", f"{est.n_classes_}"),
        ("Trainable parameters", f"{_n_params(est):,}"),
        ("Optimizer", f"{est.optimizer} · lr {est.lr:g} · wd {est.weight_decay:g}"),
    ])
    st.markdown(f"**Architecture:** `{_arch_summary(est)}`")
    render_chart(_diagram(bundle), key=f"{key_prefix}_mlp_arch")
    if max([est.input_dim_] + list(est.hidden) + [est.n_classes_]) > 12:
        st.caption("For readability the diagram shows at most 12 nodes per layer (the highest-index units are omitted "
                   "and labelled '… more'); the weights table below always covers the full layer.")
    c1, c2 = st.columns([1.2, 1.6])
    with c1:
        names = [f"Hidden {i + 1} ({l['in']} → {l['out']})" for i, l in enumerate(arch[:-1])] + \
                [f"Output ({arch[-1]['in']} → {arch[-1]['out']})"]
        choice = p_selectbox("Layer to inspect", names, key="mlp_layer_inspect", default=names[0])
    l = arch[names.index(choice)]
    with c2:
        st.caption(f"**{l['name']}** — activation: {ACT_LABEL.get(l['activation'], l['activation'])}, "
                   f"dropout: {l['dropout']:g}. `z = W·a_prev + b`, `a = g(z)`.")

    W, b = l["weights"], l["bias"]
    # Heatmap of weights if manageable, otherwise top entries
    if W.size <= 4000:
        row_labels = ([f"out {o + 1}" for o in range(W.shape[0])] if W.shape[0] > 1 else ["output"])
        li = arch.index(l)
        if li == 0 and W.shape[1] == len(bundle.feature_names):
            col_labels = [str(x) for x in bundle.feature_names]
        elif li == len(arch) - 1:
            col_labels = [f"previous unit {i + 1}" for i in range(W.shape[1])]
        else:
            col_labels = [f"in {i + 1}" for i in range(W.shape[1])]
        figw = go.Figure(go.Heatmap(z=W, x=col_labels, y=row_labels, colorscale="RdBu", zmid=0,
                                    colorbar=dict(title="weight w"),
                                    hovertemplate="%{y} ← %{x}<br>w = %{z:+.4f}<extra></extra>"))
        figw.update_layout(title=f"{l['name']} weight matrix W  (shape {W.shape[0]} × {W.shape[1]})",
                           height=min(620, 180 + 18 * W.shape[0]), xaxis_title="input to this layer",
                           yaxis_title="unit in this layer")
        render_chart(figw, key=f"{key_prefix}_mlp_W")
    else:
        st.info(f"The weight matrix is {W.shape[0]} × {W.shape[1]} = {W.size:,} entries — too large to draw; "
                "showing the 25 largest-magnitude weights instead.")
        flat = pd.DataFrame({"Output unit": np.repeat(np.arange(1, W.shape[0] + 1), W.shape[1]),
                             "Input unit": np.tile(np.arange(1, W.shape[1] + 1), W.shape[0]),
                             "Weight": W.ravel()})
        flat["|Weight|"] = flat["Weight"].abs()
        show_dataframe(flat.sort_values("|Weight|", ascending=False).head(25).drop(columns="|Weight|").round(4))
    st.markdown("**Bias vector b** (one bias per unit in this layer):")
    show_dataframe(pd.DataFrame({"Unit": np.arange(1, len(b) + 1), "Bias": b}).round(4))
    if l is arch[-1]:
        st.latex(r"P(y=c\mid x) = \frac{e^{z_c}}{\sum_{k} e^{z_k}}, \qquad z = W_{\text{out}}\,a_{\text{last}} + b_{\text{out}}")
    else:
        st.latex(r"z = W a_{\text{prev}} + b, \qquad a = g(z)")


# ---------------------------------------------------------------------------
# Training history
# ---------------------------------------------------------------------------

def _history_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    hist = getattr(est, "history_", None)
    if not hist or not hist.get("train_loss"):
        st.info("No training history was recorded.")
        return
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    best_epoch = int(np.argmin(hist["val_loss"])) + 1 if hist.get("val_loss") else None
    metric_row([
        ("Epochs run", f"{len(ep)}"),
        ("Final train loss", f"{hist['train_loss'][-1]:.4f}"),
        ("Final val loss", f"{hist['val_loss'][-1]:.4f}" if hist.get("val_loss") else "—"),
        ("Final train accuracy", f"{hist['train_acc'][-1]:.4f}"),
        ("Final val accuracy", f"{hist['val_acc'][-1]:.4f}" if hist.get("val_acc") else "—"),
        ("Best validation-loss epoch", f"{best_epoch}" if best_epoch else "—"),
    ])
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ep, y=hist["train_loss"], mode="lines", name="Training loss",
                                 line=dict(color=v2.PALETTE[0], width=2.6)))
        if hist.get("val_loss"):
            fig.add_trace(go.Scatter(x=ep, y=hist["val_loss"], mode="lines", name="Validation loss",
                                     line=dict(color=v2.PALETTE[1], width=2.6)))
            fig.add_vline(x=best_epoch, line_dash="dash", line_color="#16a34a",
                          annotation_text=f"min val loss @ {best_epoch}")
        fig.update_layout(title="Cross-entropy loss per epoch", xaxis_title="Epoch", yaxis_title="Loss",
                          height=400, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
        render_chart(fig, key=f"{key_prefix}_mlp_hist_loss")
    with c2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=ep, y=hist["train_acc"], mode="lines", name="Training accuracy",
                                  line=dict(color=v2.PALETTE[2], width=2.6)))
        if hist.get("val_acc"):
            fig2.add_trace(go.Scatter(x=ep, y=hist["val_acc"], mode="lines", name="Validation accuracy",
                                      line=dict(color=v2.PALETTE[3], width=2.6)))
        fig2.update_layout(title="Accuracy per epoch", xaxis_title="Epoch", yaxis_title="Accuracy",
                           height=400, showlegend=True, legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"))
        render_chart(fig2, key=f"{key_prefix}_mlp_hist_acc")
    st.caption("The curves come from a training run that held out 15% of the **training** split as a validation fold "
               "(stratified). The model evaluated on the test split is then retrained on the full training split with "
               "the same initialisation and number of epochs. A validation loss that turns upward while training loss "
               "keeps falling means overfitting — reduce epochs, add dropout or weight decay, or shrink the network.")
    if hist.get("val_loss") and len(hist["val_loss"]) > 5:
        gap = hist["val_acc"][-1] - hist["val_acc"][best_epoch - 1]
        if gap < -0.01:
            callout(f"Validation accuracy at the best-loss epoch ({hist['val_acc'][best_epoch - 1]:.3f}) is higher than "
                    f"at the final epoch ({hist['val_acc'][-1]:.3f}). Fewer epochs (around {best_epoch}) may generalise "
                    "better.", "info")
    best_acc = max(hist.get("val_acc") or [0.0])
    st.caption(f"Best validation accuracy seen: **{best_acc:.4f}** · test accuracy of the final model: "
               f"**{bundle.metrics['accuracy']:.4f}**.")


# ---------------------------------------------------------------------------
# Forward pass + backpropagation inspector
# ---------------------------------------------------------------------------

def _inspector_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    split = bundle.extras["split"]
    scaler = split.get("scaler")
    n_test = len(bundle.X_test)
    q = p_slider("Test observation index", 0, n_test - 1, key="mlp_sample", default=0)
    q = int(q)
    raw = bundle.X_test[[q]]
    xs = scaler.transform(raw) if scaler is not None else raw
    x_scaled = np.asarray(xs, dtype=float).ravel()
    y_true = int(bundle.y_test[q])
    trace = est.forward_trace(x_scaled)
    grad = est.sample_gradients(x_scaled, y_true)
    probs = trace[-1]["a"]
    pred = int(np.argmax(probs))
    metric_row([
        ("Observation", f"test row #{q}"),
        ("True class", str(bundle.class_names[y_true])),
        ("Predicted class", str(bundle.class_names[pred]), None, "✓ correct" if pred == y_true else "✗ wrong"),
        ("Model probability of prediction", f"{probs[pred]:.4f}"),
        ("Cross-entropy loss (this row)", f"{grad['loss']:.4f}"),
    ])

    st.markdown("**Forward pass, layer by layer** — every number is computed by pushing this single observation "
                "through the trained network.")
    rows = []
    for t in trace:
        z, a = t["z"], t["a"]
        rows.append({
            "Layer": t["name"], "Activation": ACT_LABEL.get(t["activation"], t["activation"]),
            "Units": len(a), "mean(z)": float(np.mean(z)), "std(z)": float(np.std(z)),
            "min(a)": float(np.min(a)), "max(a)": float(np.max(a)), "mean(a)": float(np.mean(a)),
            "mean(∂L/∂W)": None, "‖∇W‖": None, "‖∇b‖": None,
        })
    for r, g in zip(rows, grad["grads"]):
        r["mean(∂L/∂W)"] = None
        r["‖∇W‖"] = g["grad_w_norm"]
        r["‖∇b‖"] = g["grad_b_norm"]
    show_dataframe(pd.DataFrame(rows).round(4))

    c1, c2 = st.columns(2)
    with c1:
        vitems = [t for t in trace if t["name"] != "Output"]
        pick = p_selectbox("Layer to expand", [t["name"] for t in vitems], key="mlp_insp_layer",
                           default=vitems[0]["name"])
        t = next(x for x in vitems if x["name"] == pick)
        lim = min(len(t["a"]), 16)
        show_dataframe(pd.DataFrame({"Unit": np.arange(1, lim + 1), "z (pre-activation)": t["z"][:lim],
                                     "a = g(z) (activation)": t["a"][:lim]}).round(5))
        if len(t["a"]) > lim:
            st.caption(f"Showing the first {lim} of {len(t['a'])} units.")
    with c2:
        fig = go.Figure(go.Bar(x=[str(c) for c in bundle.class_names], y=probs,
                               marker_color=[v2.PALETTE[2] if i == pred else v2.PALETTE[0] for i in range(len(probs))],
                               text=[f"{p:.4f}" for p in probs], textposition="outside"))
        fig.update_layout(title=f"Output layer: softmax probabilities (true: {bundle.class_names[y_true]})",
                          xaxis_title="Class", yaxis_title="Probability", yaxis_range=[0, 1.08], height=320,
                          showlegend=False)
        render_chart(fig, key=f"{key_prefix}_mlp_forward_probs")
    st.latex(r"z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}, \qquad a^{[l]} = g^{[l]}\!\left(z^{[l]}\right), \qquad "
             r"a^{[L]} = \mathrm{softmax}\!\left(z^{[L]}\right)")
    st.caption("The forward pass is just a chain of matrix multiplications and element-wise activations; the input "
               "layer is the (scaled) feature vector, the output layer gives class probabilities.")

    st.markdown("**Backward pass (backpropagation) for this observation** — gradients of the cross-entropy loss "
                "with respect to every layer's weights and biases, computed by PyTorch autograd.")
    grows = []
    for g, layer in zip(grad["grads"], est.architecture()):
        W = layer["weights"]
        grows.append({"Layer": g["name"], "Parameters (W, b)": f"{W.size} weights, {W.shape[0]} biases",
                      "‖∂L/∂W‖": g["grad_w_norm"], "‖∂L/∂b‖": g["grad_b_norm"],
                      "max |∂L/∂W|": float(np.abs(g["grad_w"]).max()),
                      "Would change by (lr · ‖∇W‖)": float(est.lr * g["grad_w_norm"])})
    show_dataframe(pd.DataFrame(grows).round(5))
    st.latex(r"\delta^{[L]} = \frac{\partial L}{\partial z^{[L]}} = \hat{p} - y, \qquad "
             r"\delta^{[l]} = \left(W^{[l+1]\top}\delta^{[l+1]}\right) \odot g'^{[l]}\!\left(z^{[l]}\right)")
    st.latex(r"\frac{\partial L}{\partial W^{[l]}} = \delta^{[l]}\,a^{[l-1]\top}, \qquad "
             r"\frac{\partial L}{\partial b^{[l]}} = \delta^{[l]}, \qquad "
             r"W^{[l]} \leftarrow W^{[l]} - \eta\,\frac{\partial L}{\partial W^{[l]}}")
    st.caption("Chain rule from the output back to the input: the error signal δ at each layer is the error of the "
               "next layer pulled back through its weights and multiplied element-wise by the local activation "
               "derivative. A gradient of ∂L/∂W tells you: increasing this weight slightly increases the loss by "
               "that amount. The optimizer then moves every weight a small step **downhill** (Adam additionally "
               "scales each step by a running average of gradient magnitudes; weight decay adds λW to the gradient).")


def _sensitivity_tab(bundle, key_prefix: str) -> None:
    est = bundle.estimator
    split = bundle.extras["split"]
    Xte = split["X_test_scaled"] if split.get("scaler") is not None else split["X_test"]
    n_rep = p_slider("Permutation repeats", 3, 20, key="mlp_perm_n", default=6, step=1)
    cache = f"mlp_perm_{bundle.signature}_{n_rep}"
    if cache not in st.session_state:
        with st.spinner("Shuffling each feature on the test split …"):
            pi = permutation_importance(est, Xte, bundle.y_test, n_repeats=int(n_rep), random_state=42,
                                        scoring=lambda e, X_, y_: accuracy_score(y_, e.predict(X_)), n_jobs=1)
        st.session_state[cache] = {"mean": pi.importances_mean, "std": pi.importances_std}
    res = st.session_state[cache]
    order = np.argsort(res["mean"])
    fig = go.Figure(go.Bar(x=res["mean"][order], y=np.asarray(bundle.feature_names)[order], orientation="h",
                           error_x=dict(type="data", array=res["std"][order]), marker_color=v2.PALETTE[0],
                           text=[f"{v:+.4f}" for v in res["mean"][order]], textposition="outside"))
    fig.update_layout(title=f"Permutation importance on the test set (accuracy drop, mean of {n_rep} shuffles)",
                      xaxis_title="Drop in test accuracy when the feature is shuffled", yaxis_title="",
                      height=max(320, 34 * len(bundle.feature_names) + 120))
    render_chart(fig, key=f"{key_prefix}_mlp_perm")
    show_dataframe(pd.DataFrame({"Feature": bundle.feature_names, "Permutation importance": res["mean"],
                                 "Std": res["std"]}).sort_values("Permutation importance", ascending=False).round(4))
    st.caption("A neural network has no built-in feature importance (its knowledge is spread over all weights). "
               "Permutation importance measures how much test accuracy drops when one feature's values are shuffled: "
               "features the network genuinely relies on cause a large drop; a value near zero means the network "
               "could ignore that feature without losing accuracy.")


def render() -> None:
    page_header(
        "Multilayer Perceptron",
        "A feed-forward neural network in PyTorch: layers of weighted sums followed by non-linear activations, "
        "trained by backpropagation and gradient-based optimisers. Build the architecture, watch the loss curves, "
        "inspect the weights and follow one observation through the forward and backward pass.",
        icon="🧠",
    )

    bundle_in = dataset_bar("mlp", task="Classification",
                            caption="The active dataset is shared with every other page. Features are fed to the "
                                    "network with the shared scaling setting.")
    if bundle_in is None:
        return
    split = split_bundle()
    if split is None:
        return
    n_classes = len(split["bundle"]["classes"] or [])
    if n_classes < 2:
        st.warning("The MLP needs a classification target with at least two classes.")
        return

    section("1 · Network architecture", "Hidden layers, units per layer, activation functions and dropout.")
    with st.container(border=True):
        n_layers = p_slider("Number of hidden layers", 1, 5, key="mlp_n_layers", default=2, step=1)
        hidden, activations, dropouts = [], [], []
        cols = st.columns(int(n_layers))
        for i in range(int(n_layers)):
            with cols[i]:
                st.markdown(f"**Hidden layer {i + 1}**")
                units = p_slider("Units", 2, 128, key=f"mlp_units_{i}", default=(32 if i == 0 else 16), step=2)
                act = p_selectbox("Activation", ACTIVATIONS, key=f"mlp_act_{i}", default="relu",
                                  format_func=lambda a: ACT_LABEL.get(a, a))
                drop = p_slider("Dropout", 0.0, 0.5, key=f"mlp_drop_{i}", default=0.0, step=0.05,
                                help="During training, randomly zeroes this fraction of the layer's outputs — a "
                                     "regulariser. Dropout is automatically switched off for evaluation.")
                hidden.append(int(units)); activations.append(act); dropouts.append(float(drop))
        st.caption(f"Input: **{len(split['feature_names'])}** features → hidden: "
                   + " → ".join(str(h) for h in hidden) + f" → output: **{n_classes}** classes "
                   f"({', '.join(str(c) for c in split['bundle']['classes'])}).")

    section("2 · Training hyperparameters", "Optimiser, learning rate, batch size, epochs and regularisation.")
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            epochs = p_slider("Epochs", 10, 300, key="mlp_epochs", default=60, step=5,
                              help="One epoch = one full pass over the training data in mini-batches.")
        with c2:
            lr = p_slider("Learning rate", 0.0001, 0.2, key="mlp_lr", default=0.01, step=0.0001,
                          help="Step size of each optimiser update. Too large → loss oscillates/diverges; too small → slow.")
        with c3:
            bs = p_selectbox("Batch size", BATCH_SIZES, key="mlp_bs", default=32,
                             help="Number of examples per gradient update. 'full' = one update per epoch (batch GD).")
        with c4:
            opt = p_selectbox("Optimizer", OPTIMIZERS, key="mlp_opt", default="Adam",
                              help="Adam: adaptive per-parameter steps (fast, robust default). SGD: plain gradient descent. "
                                   "Momentum: SGD with momentum 0.9. RMSprop: adaptive by squared-gradient average.")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            weight_decay = p_slider("Weight decay (L2)", 0.0, 0.05, key="mlp_wd", default=0.0, step=0.001,
                                    help="Adds λ·W to every weight's gradient, pulling weights towards zero (L2 "
                                         "regularisation).")
        with d2:
            p_number_input("Random state", key="mlp_rs", default=42, step=1)
        with d3:
            st.caption("")
        with d4:
            st.caption("")
        rs = int(st.session_state.get("p_mlp_rs", 42))

    bs_val = len(split["X_train"]) if bs == "full" else int(bs)
    hyper = (f"hidden={hidden}|acts={activations}|drop={dropouts}|lr={lr}|epochs={epochs}|bs={bs_val}|"
             f"opt={opt}|wd={weight_decay}|rs={rs}")
    full_sig = _signature(data_signature(split), hyper)

    def train():
        model = TorchMLPClassifier(hidden=tuple(hidden), activations=tuple(activations), dropout=tuple(dropouts),
                                   lr=float(lr), epochs=int(epochs), batch_size=int(bs_val), optimizer=opt,
                                   weight_decay=float(weight_decay), random_state=rs)
        fit_model("mlp", "PyTorch MLP", model, task="Classification", split=split, hyper=hyper,
                  extras={"target": split["bundle"]["target"], "arch": _arch_summary(model)
                          if hasattr(model, "input_dim_") else str(hidden)})

    clicked = training_panel("mlp_train", "Train neural network",
                             note="Training runs twice: once holding out a validation fold to record the loss/accuracy "
                                  "curves, then once on the full training split for the model that is evaluated on the test set.")
    if clicked or st.session_state.get("mlp_bundle") is None or \
            st.session_state.get("mlp_ds_sig") != data_signature(split):
        try:
            with st.spinner("Training the PyTorch network …"):
                train()
            st.session_state["mlp_ds_sig"] = data_signature(split)
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            return

    bundle = st.session_state["mlp_bundle"]
    stale_notice(bundle, full_sig)
    est = bundle.estimator
    hist = est.history_
    metric_row([
        ("Test accuracy", f"{bundle.metrics['accuracy']:.4f}"),
        ("Train accuracy (all train rows)", f"{accuracy_score(bundle.y_train, bundle.y_pred_train):.4f}"),
        ("Trainable parameters", f"{_n_params(est):,}"),
        ("Final train loss", f"{hist['train_loss'][-1]:.4f}"),
        ("Final validation loss", f"{hist['val_loss'][-1]:.4f}" if hist.get("val_loss") else "—"),
        ("Training time", f"{est.fit_time_:.2f} s"),
    ])
    st.markdown(f"**Trained network:** `{_arch_summary(est)}` · optimizer **{est.optimizer}**, lr {est.lr:g}, "
                f"batch {bs_val}, {est.epochs} epochs" + (f", weight decay {est.weight_decay:g}" if est.weight_decay > 0 else ""))
    if est.optimizer == "SGD" and bundle.metrics["accuracy"] < 0.7:
        callout("Plain SGD with this learning rate/epoch budget can converge slowly. Try Adam, a larger learning rate, "
                "or more epochs.", "info")

    section("3 · Results", "Metrics on the test split, the 2D/3D Visualization Studio, then the architecture diagram, "
                           "training history and the forward/backward-pass inspector.")
    render_results(bundle, "mlp", extra_tabs=[
        ("🧠 Architecture, weights & biases", lambda: _architecture_tab(bundle, "mlp")),
        ("📈 Training history", lambda: _history_tab(bundle, "mlp")),
        ("🔬 Forward pass & backprop", lambda: _inspector_tab(bundle, "mlp")),
        ("🎯 Feature sensitivity", lambda: _sensitivity_tab(bundle, "mlp")),
    ] + standard_diagnostics(bundle, "mlp", include=("confusion", "roc")))

    explanation(r"""
### Multilayer Perceptron (feed-forward neural network)

**Architecture.** Layers of units, each computing a weighted sum of the previous layer's activations plus a
bias, then applying a non-linear activation:
$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}, \qquad a^{[l]} = g^{[l]}\!\left(z^{[l]}\right), \qquad a^{[0]} = x$$
$W^{[l]}$ has shape (units in layer $l$) × (units in layer $l-1$), $b^{[l]}$ is a vector with one bias per unit.
For the input layer $a^{[0]}$ is the feature vector (the scaled features on this page).

**Activations.**
- **ReLU** $g(z)=\max(0,z)$ — cheap, no vanishing gradient for positive inputs; the standard default.
- **Leaky ReLU** $g(z)=\max(0.01z, z)$ — keeps a small gradient for negative inputs (avoids dead units).
- **Tanh** $g(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}} \in (-1,1)$ — zero-centred, saturates at both ends.
- **Sigmoid** $g(z)=\frac{1}{1+e^{-z}} \in (0,1)$ — saturates easily; rarely used in hidden layers nowadays.
- **ELU** — smooth version of ReLU for negative inputs.

**Output layer and loss.** The last layer has one logit $z_k$ per class. Softmax converts logits to
probabilities:
$$\hat{p}_k = \mathrm{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$
Training minimises the **cross-entropy** (negative log-likelihood) over the training set:
$$L = -\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K} y_{ik}\,\log \hat{p}_{ik}
= \frac{1}{N}\sum_{i=1}^{N}\left(-z_{y_i} + \log\sum_{j} e^{z_j}\right)$$
which in PyTorch is `nn.CrossEntropyLoss()` applied to the raw logits (it fuses softmax + log).

**Backpropagation.** The gradient of the loss with respect to every weight is computed by the chain rule,
starting from the output error. For a single observation with one-hot target $y$:
$$\delta^{[L]} = \frac{\partial L}{\partial z^{[L]}} = \hat{p} - y$$
$$\delta^{[l]} = \left(W^{[l+1]\top}\delta^{[l+1]}\right)\odot g'^{[l]}\!\left(z^{[l]}\right)$$
$$\frac{\partial L}{\partial W^{[l]}} = \delta^{[l]}\,a^{[l-1]\top}, \qquad
\frac{\partial L}{\partial b^{[l]}} = \delta^{[l]}$$
The *Forward pass & backprop* tab shows these gradients for one real test observation: `‖∂L/∂W‖` per layer is
the length of the gradient vector — how strongly the loss would respond to changing that layer's weights.

**Optimisers** (all perform $W \leftarrow W - \eta\,\nabla_W L$ with different step rules):
- **SGD:** plain gradient descent on mini-batches.
- **Momentum:** $v \leftarrow \beta v + \nabla_W L$, $W \leftarrow W - \eta v$ with $\beta = 0.9$ — smooths noisy
  zig-zags and accelerates along consistent directions.
- **RMSprop:** divides the step by a running average of squared gradients, giving each weight its own
  adaptive learning rate.
- **Adam:** keeps running averages of both the gradient (first moment) and its square (second moment) with
  bias correction and takes a step proportional to $\hat{m}/(\sqrt{\hat{v}}+\epsilon)$ — fast and robust.

**Epochs and batches.** One **epoch** is one pass over the training data. With mini-batch size $B$ the
optimiser performs $\lceil N/B\rceil$ updates per epoch. Small batches give many noisy updates (faster early
progress, more noise); full batch gives one exact gradient per epoch. Each epoch here is evaluated on the
training data and on a held-out validation fold to produce the loss/accuracy curves.

**Regularisation.**
- **Dropout** $p$: at each training step, randomly zero a fraction $p$ of a layer's activations (and rescale
  the rest). This prevents units from co-adapting. Dropout is disabled at evaluation.
- **Weight decay** $\lambda$: adds $\lambda W$ to the gradient, equivalent to an L2 penalty $\frac{\lambda}{2}\|W\|^2$ —
  it keeps weights small and smooths the learned function.
- **Early stopping:** stop when validation loss stops improving (see *Training history*).
- Smaller networks / fewer epochs reduce capacity and overfitting.

**Why non-linear activations matter.** Without them a stack of linear layers collapses into a single linear
map. The activation makes each layer bend the space, so an MLP with one hidden layer can approximate any
continuous function (universal approximation) and the 2D/3D studio's decision regions show smooth, curved
boundaries rather than straight lines.

**Decision boundary.** For two chosen features the studio holds the remaining features at a reference value
and colours every point of the grid with the network's prediction — the MLP is always trained on **all**
selected features, not only the two plotted ones.
""")


if __name__ == "__main__":
    render()
