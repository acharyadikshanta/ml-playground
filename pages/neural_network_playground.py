"""Neural Network Playground / Laboratory.

Build a network, edit its real weights, walk through forward propagation and
backpropagation number by number, and train it on small preset datasets.
Every displayed value is computed by ``models.neural_lab.NeuralNetwork``
(no mocked frames); the UI only renders that engine's outputs.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from models.neural_lab import (
    ACTIVATION_EXPLANATIONS, ACTIVATION_FORMULAS, ACTIVATION_LABELS, ACTIVATION_NAMES,
    DERIVATIVE_FORMULAS, INIT_LABELS, INIT_NOTES, INITIALIZATIONS, LOSS_FORMULAS,
    LOSS_LABELS, LOSS_NAMES, NeuralNetwork, activation_curve, activation_derivative,
    forward_step_list, loss_value, neuron_terms, preset_datasets, softmax_terms,
)
from utils.ui import callout, explanation, metric_row, page_header, render_chart, section, show_dataframe

ACT_BY_LABEL = {v: k for k, v in ACTIVATION_LABELS.items()}
INIT_BY_LABEL = {v: k for k, v in INIT_LABELS.items()}
LOSS_BY_LABEL = {v: k for k, v in LOSS_LABELS.items()}
P = "nnlab"


def _f(v, nd=4):
    try:
        return f"{float(v):+.{nd}f}"
    except Exception:
        return str(v)


def _g(v, nd=4):
    return f"{float(v):.{nd}f}"


# --------------------------------------------------------------------------
# Session / architecture helpers
# --------------------------------------------------------------------------

def _version_inc():
    st.session_state[f"{P}_version"] = int(st.session_state.get(f"{P}_version", 0)) + 1


def _get_version():
    return int(st.session_state.get(f"{P}_version", 0))


def _clear_training():
    st.session_state[f"{P}_history"] = []
    st.session_state[f"{P}_last_update"] = None
    st.session_state[f"{P}_grad_check"] = None


def _apply_pending():
    pend = st.session_state.pop(f"{P}_pending", None)
    if not pend:
        return
    for key, val in pend.items():
        st.session_state[f"{P}_{key}"] = val


def _queue_preset(name: str):
    ds = preset_datasets()[name]
    X, Y = ds["X"], ds["Y"]
    pend = {
        "n_inputs": int(X.shape[1]), "n_outputs": int(ds["output_size"]),
        "n_hidden": 1, "hidden_size_0": 4, "hidden_size_1": 2,
        "hidden_size_2": 2, "hidden_size_3": 2,
        "output_act": ACTIVATION_LABELS[ds["output_activation"]],
        "train_dataset": name, "train_dataset_sel": name,
        "loss": LOSS_LABELS[ds["task"]], "train_loss": LOSS_LABELS[ds["task"]],
        "manual_x": [float(v) for v in X[1 if len(X) > 1 else 0]],
        "manual_y": [float(v) for v in Y[1 if len(X) > 1 else 0]],
        "forward_step": 0,
    }
    # Also write the actual input-widget keys, otherwise existing widget state wins over defaults.
    # Use the second sample when available: the first logic-gate sample is all zeros,
    # which puts ReLU neurons exactly on the z=0 kink (undefined derivative).
    si = 1 if len(X) > 1 else 0
    for j, v in enumerate(X[si]):
        pend[f"in_{j}"] = float(v)
    for j, v in enumerate(Y[si]):
        pend[f"y_{j}"] = float(v)
    st.session_state[f"{P}_pending"] = pend
    st.session_state[f"{P}_preset_name"] = name
    st.rerun()


def _ensure_net(desired_sig, init_key, seed):
    net = st.session_state.get(f"{P}_net")
    if net is None or net.signature() != desired_sig:
        n_in, hidden, acts, n_out, out_act = desired_sig
        net = NeuralNetwork(n_in, hidden, acts, n_out, out_act, init=init_key, seed=int(seed))
        st.session_state[f"{P}_net"] = net
        _clear_training()
        st.session_state.setdefault(f"{P}_forward_step", 0)
        _version_inc()
    return net


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _diagram(net: NeuralNetwork, trace: dict, sel_layer: int, sel_neuron: int) -> go.Figure:
    sizes = net.layer_sizes
    acts = trace["input"]
    layer_vals = [trace["input"]] + [l["a"] for l in trace["layers"]]
    max_n = max(sizes)
    pos = []
    for li, s in enumerate(sizes):
        ys = np.linspace(max_n / 2, -max_n / 2, s) if s > 1 else np.array([0.0])
        if s > 1:
            ys = ys - ys.mean()
        pos.append({u: (float(li), float(y)) for u, y in enumerate(ys)})

    fig = go.Figure()
    total_pairs = sum(sizes[i] * sizes[i + 1] for i in range(len(sizes) - 1))
    cap = 260
    for li in range(net.n_layers):
        W = net.weights[li]
        mx = float(np.max(np.abs(W))) if W.size else 1.0
        mx = mx or 1.0
        pairs = [(i, o) for o in range(sizes[li + 1]) for i in range(sizes[li])]
        pairs.sort(key=lambda p: -abs(float(W[p[1], p[0]])))
        # Keep every edge connected to the selected neuron, plus strongest others.
        sel_pairs = [p for p in pairs if p[1] == sel_neuron and li == sel_layer]
        rest = [p for p in pairs if p not in sel_pairs]
        shown = sel_pairs + rest[: max(0, cap - len(sel_pairs))]
        for i, o in shown:
            w = float(W[o, i])
            strength = min(1.0, abs(w) / mx)
            col = "59,130,246" if w >= 0 else "239,68,68"
            x0, y0 = pos[li][i]
            x1, y1 = pos[li + 1][o]
            on_sel = li == sel_layer and o == sel_neuron
            fig.add_trace(go.Scatter(
                x=[x0, x1], y=[y0, y1], mode="lines", showlegend=False,
                line=dict(color=f"rgba({col},{0.75 if on_sel else 0.12 + 0.55 * strength:.2f})",
                          width=3.4 if on_sel else 0.5 + 2.6 * strength),
                hovertemplate=(f"{net.layer_name(li)} → neuron {o + 1}: w = {w:+.4f}"
                               f"<br>input a = {float(layer_vals[li][i]):+.4f} "
                               f"× w = {float(layer_vals[li][i]) * w:+.4f}<extra></extra>")))
    if total_pairs > cap:
        fig.add_annotation(text=f"Showing strongest {cap} connections (+ all into selected neuron); hover a highlighted input for its weight.",
                           xref="paper", yref="paper", x=0.01, y=-0.02, showarrow=False, font=dict(size=11))

    layer_colors = ["#2563eb"] + ["#7c3aed"] * len(net.hidden_sizes) + ["#ea580c"]
    for li, s in enumerate(sizes):
        xs = [pos[li][u][0] for u in range(s)]
        ys = [pos[li][u][1] for u in range(s)]
        vals = layer_vals[li]
        texts = [f"{float(v):.2f}" for v in vals]
        if li == 0:
            hover = [f"Input {u + 1}: x = {float(v):+.4f}" for u, v in enumerate(vals)]
        else:
            lay = trace["layers"][li - 1]
            hover = [f"{lay['name']} neuron {u + 1} ({ACTIVATION_LABELS[lay['activation']]})"
                     f"<br>z = {float(lay['z'][u]):+.4f} → a = {float(lay['a'][u]):+.4f}"
                     f"<br>bias b = {float(lay['b'][u]):+.4f}" for u in range(s)]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers+text", text=texts, textposition="middle center",
            textfont=dict(size=10, color="#ffffff"), hovertext=hover, hoverinfo="text",
            showlegend=False,
            marker=dict(size=34, color=layer_colors[li], line=dict(width=1.6, color="#0f172a"),
                        symbol="diamond" if li == len(sizes) - 1 else "circle")))
    # selected neuron star
    if sel_layer >= 0:
        sx, sy = pos[sel_layer + 1][sel_neuron]
        fig.add_trace(go.Scatter(x=[sx], y=[sy], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=52, symbol="star", color="rgba(250,204,21,0.95)",
                                             line=dict(width=2, color="#111827"))))
    titles = ["Input"] + net.hidden_activations + [net.output_activation]
    for li in range(len(sizes)):
        lab = "Input" if li == 0 else (f"Hidden {li}" if li <= len(net.hidden_sizes) else "Output")
        act = "" if li == 0 else f" · {ACTIVATION_LABELS[net.layer_activation(li - 1)]}"
        fig.add_annotation(x=float(li), y=max_n / 2 + 1.4, text=f"<b>{lab}</b><br>{sizes[li]} neurons{act}",
                           showarrow=False, font=dict(size=12))
    fig.update_xaxes(visible=False, range=[-0.6, len(sizes) - 0.4])
    fig.update_yaxes(visible=False)
    fig.update_layout(height=500, margin=dict(l=20, r=20, t=50, b=35),
                      paper_bgcolor="rgba(0,0,0,0)",
                      title=dict(text="Network diagram — blue edges = positive weights, red = negative; thickness ∝ |w|; numbers inside nodes are activations a",
                                 x=0.5, xanchor="center", font=dict(size=13)))
    return fig


def _activation_fig(act_name: str) -> go.Figure:
    z, a, d = activation_curve(act_name)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=(f"{ACTIVATION_LABELS[act_name]}: f(z)", "Derivative f′(z)"))
    fig.add_trace(go.Scatter(x=z, y=a, mode="lines", name="f(z)",
                             line=dict(color="#2563eb", width=2.5)), row=1, col=1)
    if d is not None:
        fig.add_trace(go.Scatter(x=z, y=d, mode="lines", name="f′(z)",
                                 line=dict(color="#dc2626", width=2.5)), row=2, col=1)
    fig.add_hline(y=0, line_color="#94a3b8", line_width=1)
    fig.add_vline(x=0, line_color="#94a3b8", line_width=1)
    fig.update_xaxes(title_text="z (weighted sum)")
    fig.update_yaxes(title_text="a = f(z)", row=1, col=1)
    fig.update_yaxes(title_text="f′(z)", row=2, col=1)
    fig.update_layout(height=420, showlegend=False, margin=dict(l=55, r=25, t=60, b=45))
    return fig


def _boundary_fig(net: NeuralNetwork, X, Y, loss_name: str):
    if net.input_size != 2:
        return None
    lo = np.minimum(X.min(axis=0), -3) - 0.4
    hi = np.maximum(X.max(axis=0), 3) + 0.4
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 70), np.linspace(lo[1], hi[1], 70))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    P = net.predict(grid)
    if P.shape[1] == 1:
        Z = P[:, 0].reshape(gx.shape)
        ztitle, zlab = Z, "predicted probability / value"
    else:
        Z = np.argmax(P, axis=1).reshape(gx.shape)
        ztitle, zlab = Z, "predicted class (argmax)"
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=gx[0], y=gy[:, 0], z=ztitle, colorscale="Viridis",
                             colorbar=dict(title=zlab), hovertemplate="x=%{x:.2f}, y=%{y:.2f}, pred=%{z:.3f}<extra></extra>"))
    if Y.shape[1] == 1:
        lab = (Y.ravel() >= 0.5).astype(int)
        names = ["class 0", "class 1"]
    else:
        lab = np.argmax(Y, axis=1)
        names = [f"class {i}" for i in range(Y.shape[1])]
    for c in sorted(set(lab.tolist())):
        m = lab == c
        fig.add_trace(go.Scatter(x=X[m, 0], y=X[m, 1], mode="markers", name=names[c],
                                 marker=dict(size=8, line=dict(width=1, color="#111827"))))
    fig.update_xaxes(title_text="input 1")
    fig.update_yaxes(title_text="input 2")
    fig.update_layout(height=430, title="Decision boundary / prediction surface on the 2D grid (real forward passes)",
                      margin=dict(l=55, r=25, t=55, b=45))
    return fig


# --------------------------------------------------------------------------
# Inspector / explanations
# --------------------------------------------------------------------------

def _fmt_terms(net, trace, li, ni):
    t = neuron_terms(net, trace, li, ni)
    act = t["activation"]
    lines = []
    if len(t["inputs"]):
        prod_str = " + ".join(f"({float(a):+.4f} × {float(w):+.4f})" for a, w in zip(t["inputs"], t["weights"]))
        vals_str = " + ".join(f"{float(p):+.4f}" for p in t["products"])
        lines.append(f"z = (Σ a_prev·w) + b = {prod_str} + ({t['bias']:+.4f})")
        lines.append(f"z = {vals_str} + ({t['bias']:+.4f}) = **{_g(t['z'])}**")
    lines.append(f"Activation: **{ACTIVATION_LABELS[act]}** — {ACTIVATION_FORMULAS[act]}")
    if act == "softmax":
        stt = softmax_terms(trace["layers"][li]["z"])
        ex_strs = [f"e^({float(zv):+.4f}−{stt['max']:.4f}) = {float(e):.4f}" for zv, e in zip(stt["z"], stt["exp"])]
        lines.append("Softmax (stable, subtract max z): " + "; ".join(ex_strs) +
                     f"  →  denominator Σ = {stt['denominator']:.4f}")
        lines.append(f"a_{ni + 1} = {float(stt['exp'][ni]):.4f} / {stt['denominator']:.4f} = **{_g(t['a'])}**")
    elif act == "sigmoid":
        lines.append(f"a = 1 / (1 + e^(−({_g(t['z'])}))) = **{_g(t['a'])}**")
    else:
        lines.append(f"a = {ACTIVATION_LABELS[act]}({ _g(t['z'])}) = **{_g(t['a'])}**")
    if act != "softmax":
        d = float(activation_derivative(np.array([t["z"]]), np.array([t["a"]]), act)[0])
        lines.append(f"Derivative at this point: f′(z) = **{_g(d)}**  ({DERIVATIVE_FORMULAS[act]})")
    return t, lines


def _neuron_options(net: NeuralNetwork):
    opts = []
    for u in range(net.input_size):
        opts.append((f"Input · neuron {u + 1}", -1, u))
    for li in range(net.n_layers):
        for u in range(net.layer_sizes[li + 1]):
            opts.append((f"{net.layer_name(li)} · neuron {u + 1}", li, u))
    return opts


def _compat_warning(net, loss_name):
    msgs = []
    out = net.output_activation
    if loss_name == "bce" and out not in ("sigmoid", "softmax"):
        msgs.append(f"Binary Cross-Entropy expects outputs in (0, 1); the output activation is {ACTIVATION_LABELS[out]}. "
                    "Loss is still computed on clipped activations, but picked 'Sigmoid' is the meaningful pairing.")
    if loss_name == "cce" and out != "softmax":
        msgs.append(f"Categorical Cross-Entropy is normally paired with Softmax; output activation is {ACTIVATION_LABELS[out]}. "
                    "The loss uses clipped activations.")
    if loss_name == "cce" and net.output_size == 1:
        msgs.append("CCE with a single output neuron and a one-hot-ish target of [0] or [1] degenerates; use BCE for binary targets.")
    if loss_name == "bce" and net.output_size > 1:
        msgs.append("BCE here is multi-label BCE (mean over outputs); for single-label multiclass use CCE + Softmax.")
    return msgs


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

def render() -> None:
    _apply_pending()
    page_header(
        "Neural Network Laboratory",
        "Construct a network, change real weights, and watch every z = Wx + b, activation, "
        "gradient and update being computed from the current parameters.",
    )

    # ---- Architecture configuration (determines desired signature) ----
    ss = st.session_state
    ss.setdefault(f"{P}_n_inputs", 2)
    ss.setdefault(f"{P}_n_outputs", 1)
    ss.setdefault(f"{P}_n_hidden", 1)
    for i in range(4):
        ss.setdefault(f"{P}_hidden_size_{i}", 4 if i == 0 else 2)
        ss.setdefault(f"{P}_hidden_act_{i}", "ReLU")
    ss.setdefault(f"{P}_output_act", "Sigmoid")
    ss.setdefault(f"{P}_init", INIT_LABELS["xavier"])
    ss.setdefault(f"{P}_seed", 42)

    tab_arch, tab_fwd, tab_back, tab_w, tab_train, tab_dash = st.tabs(
        ["Architecture & Diagram", "Forward Propagation", "Backpropagation",
         "Weights & Biases", "Training", "Math Dashboard"])

    # ================= ARCHITECTURE =================
    with tab_arch:
        section("Architecture builder", "Change sizes or activations and the network rebuilds immediately (re-initialised with the method/seed below).")
        c_left, c_mid, c_right = st.columns([1.05, 2.3, 1.15])
        with c_left:
            n_in = st.number_input("Input layer size", 1, 8, step=1, key=f"{P}_n_inputs")
            n_out = st.number_input("Output layer size", 1, 6, step=1, key=f"{P}_n_outputs")
            n_hidden = st.number_input("Number of hidden layers", 0, 4, step=1, key=f"{P}_n_hidden")
            hidden_sizes, hidden_acts = [], []
            for i in range(int(n_hidden)):
                with st.expander(f"Hidden layer {i + 1}", expanded=True):
                    sz = st.number_input("Neurons", 1, 12, step=1, key=f"{P}_hidden_size_{i}")
                    act = st.selectbox("Activation", list(ACTIVATION_LABELS.values()),
                                       key=f"{P}_hidden_act_{i}")
                hidden_sizes.append(int(sz))
                hidden_acts.append(ACT_BY_LABEL[act])
            out_act = st.selectbox("Output activation", list(ACTIVATION_LABELS.values()), key=f"{P}_output_act")
            init_label = st.selectbox("Weight initialization", list(INIT_LABELS.values()), key=f"{P}_init")
            seed = st.number_input("Random seed", 0, 10 ** 6, step=1, key=f"{P}_seed")
            init_key = INIT_BY_LABEL[init_label]
            st.caption(INIT_NOTES[init_key] + " Biases start at 0 for every method.")
            bc1, bc2 = st.columns(2)
            with bc1:
                if st.button("Reinitialize weights", key=f"{P}_reinit", width="stretch", type="primary"):
                    net0 = ss.get(f"{P}_net")
                    desired = (int(n_in), hidden_sizes, hidden_acts, int(n_out), ACT_BY_LABEL[out_act])
                    tmp = NeuralNetwork(*desired, init=init_key, seed=int(seed))
                    ss[f"{P}_net"] = tmp
                    _clear_training(); _version_inc(); st.rerun()
            with bc2:
                if st.button("Randomize weights", key=f"{P}_randomize", width="stretch"):
                    net0 = ss.get(f"{P}_net")
                    if net0 is not None:
                        cur = int(ss.get(f"{P}_rand_calls", 0)) + 1
                        ss[f"{P}_rand_calls"] = cur
                        net0.randomize(seed=int(seed) + 1000 * cur)
                        _clear_training(); _version_inc(); st.rerun()

        desired_sig = (int(n_in), tuple(hidden_sizes), tuple(hidden_acts), int(n_out), ACT_BY_LABEL[out_act])
        net = _ensure_net(desired_sig, init_key, int(seed))

        # Manual inputs/targets live in the centre-top of this tab.
        with c_mid:
            st.markdown("**Custom input & target**")
            mx = ss.get(f"{P}_manual_x") or []
            my = ss.get(f"{P}_manual_y") or []
            xi_cols = st.columns(max(1, int(n_in)))
            x_manual = []
            for j in range(int(n_in)):
                ss.setdefault(f"{P}_in_{j}", float(mx[j]) if j < len(mx) else (1.0 if j == 0 else 0.0))
                with xi_cols[j]:
                    x_manual.append(float(st.number_input(f"x{j + 1}", -10.0, 10.0,
                                                          step=0.1, key=f"{P}_in_{j}")))
            yi_cols = st.columns(max(1, int(n_out)))
            y_manual = []
            for j in range(int(n_out)):
                ss.setdefault(f"{P}_y_{j}", float(my[j]) if j < len(my) else (1.0 if j == 0 else 0.0))
                with yi_cols[j]:
                    y_manual.append(float(st.number_input(f"target y{j + 1}", -10.0, 10.0,
                                                          step=0.1, key=f"{P}_y_{j}")))
            st.caption("Load a preset (below) to fill these with a real example, then edit any value — forward/backprop recompute instantly.")

        x_arr = np.array(x_manual, dtype=float)
        y_arr = np.array(y_manual, dtype=float)
        trace = net.forward(x_arr)
        metric_row([
            ("Architecture", " → ".join(str(s) for s in net.layer_sizes)),
            ("Trainable parameters", f"{net.n_parameters()}"),
            ("Initialization", INIT_LABELS[net.init]),
            ("Output", ", ".join(_g(v, 3) for v in trace["output"])),
        ])

        with c_left:
            st.markdown("---")
            st.markdown("**Preset datasets**")
            st.caption("Sets input/output sizes, output activation, hidden layer (4 neurons) and the manual input/target to the first sample.")
            for pname in preset_datasets():
                if st.button(pname, key=f"{P}_preset_{pname}", width="stretch"):
                    _queue_preset(pname)
            st.caption("Zero initialization is included on purpose: trains nothing (symmetry), which is itself informative — gradients are identical for neurons in a layer.")

        # Diagram + inspector need selection state; render selector in right col.
        opts = _neuron_options(net)
        labels = [o[0] for o in opts]
        default_idx = next((i for i, o in enumerate(opts) if o[0].startswith("Hidden 1")), 0)
        saved = ss.get(f"{P}_sel_label")
        if saved in labels:
            default_idx = labels.index(saved)
        with c_mid:
            render_chart(_diagram(net, trace,
                                  opts[default_idx][1], opts[default_idx][2]), key=f"{P}_diagram_{_get_version()}_{default_idx}")
            explanation(
                "**Why z = Wx + b?** Each neuron forms a weighted sum of everything it received: "
                "inputs are scaled by learned weights (how much each source matters, and in which direction) "
                "and the bias shifts the result before the activation bends it. Blue edges are positive weights, "
                "red negative; thickness is |w|. Hover any edge/node for exact values.",
                title="How to read the diagram", expanded=False)

        with c_right:
            st.markdown("**Neuron inspector**")
            sel_label = st.selectbox("Select a neuron", labels, index=default_idx, key=f"{P}_sel")
            ss[f"{P}_sel_label"] = sel_label
            _lab, sel_layer, sel_neuron = opts[labels.index(sel_label)]
            if sel_layer < 0:
                st.markdown(f"**Input {sel_neuron + 1}**")
                st.write(f"x{sel_neuron + 1} = **{_g(x_arr[sel_neuron])}** — fed unchanged into the first layer; "
                         "column weights of Hidden 1 (or Output) multiply it.")
                if net.n_layers:
                    col = net.weights[0][:, sel_neuron]
                    st.caption("Weights from this input: " + ", ".join(_f(v) for v in col))
                callout("Input neurons have no z, bias or activation — they are the data. Everything learnable happens in the layers after them.")
            else:
                t, lines = _fmt_terms(net, trace, sel_layer, sel_neuron)
                st.markdown(f"**{sel_label}**")
                for ln in lines:
                    st.markdown("- " + ln)
                st.caption(ACTIVATION_EXPLANATIONS[t["activation"]])
                tbl = pd.DataFrame({
                    "source": [f"a_prev[{j + 1}]" for j in range(len(t["inputs"]))] + ["bias"],
                    "value": [float(v) for v in t["inputs"]] + [t["bias"]],
                    "weight": [float(v) for v in t["weights"]] + [1.0],
                    "product": [float(v) for v in t["products"]] + [t["bias"]],
                })
                show_dataframe(tbl.round(4))
                ss[f"{P}_sel_layer"] = int(sel_layer)
                ss[f"{P}_sel_neuron"] = int(sel_neuron)

        # Activation explorer (uses selected neuron z when relevant)
        st.markdown("---")
        section("Activation function explorer", "Formula, substituted calculation at the selected neuron, and f / f′ curves.")
        ac1, ac2 = st.columns([1.5, 1.0])
        with ac1:
            render_chart(_activation_fig(ss.get(f"{P}_sel_layer") is not None and net.layer_activation(ss[f"{P}_sel_layer"])
                                         if False else ACT_BY_LABEL[st.selectbox(
                                             "Activation to inspect", list(ACTIVATION_LABELS.values()),
                                             key=f"{P}_act_explore")]), key=f"{P}_actfig")
        with ac2:
            act_name = ACT_BY_LABEL[ss[f"{P}_act_explore"]]
            st.markdown(f"**{ACTIVATION_LABELS[act_name]}**")
            st.latex(ACTIVATION_FORMULAS[act_name].replace("σ", r"\sigma").replace("Σ", r"\sum"))
            st.caption(f"Derivative: {DERIVATIVE_FORMULAS[act_name]}")
            st.caption(ACTIVATION_EXPLANATIONS[act_name])
            if sel_layer >= 0:
                lay = trace["layers"][sel_layer]
                zsel = float(lay["z"][sel_neuron])
                if lay["activation"] == act_name and act_name == "softmax":
                    stt = softmax_terms(lay["z"])
                    rows = [{"neuron": i + 1, "z_i": float(lay["z"][i]),
                             "e^(z_i − max)": float(stt["exp"][i]), "a_i = e/Σe": float(stt["probs"][i])}
                            for i in range(len(lay["z"]))]
                    st.caption(f"Selected neuron output layer z-vector, max = {stt['max']:+.4f}, denominator = {stt['denominator']:.4f} (softmax acts on the whole vector):")
                    show_dataframe(pd.DataFrame(rows).round(4))
                else:
                    aval = float(np.asarray(__import__("models.neural_lab", fromlist=["apply_activation"]).apply_activation(np.array([zsel]), act_name))[0]) if act_name != "softmax" else float("nan")
                    st.markdown(f"At selected neuron ({sel_label}): z = **{_g(zsel)}** → "
                                f"f(z) = **{_g(aval) if act_name == 'softmax' else aval:.4f}**"
                                + ("" if act_name == "softmax" else f", f′(z) = **{float(activation_derivative(np.array([zsel]), np.array([aval]), act_name)[0]):.4f}**"))
                    if lay["activation"] != act_name:
                        st.caption(f"Note: this neuron actually uses {ACTIVATION_LABELS[lay['activation']]} (a = {_g(lay['a'][sel_neuron])}); the explorer shows the chosen function at the same z.")

    # ================= FORWARD =================
    with tab_fwd:
        section("Forward propagation — step by step", "z = W·a_prev + b, then a = f(z), for every neuron, from the real current weights.")
        steps = forward_step_list(net)
        total_steps = len(steps)
        cur = int(np.clip(int(ss.get(f"{P}_forward_step", total_steps)), 0, total_steps))
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("Next step", key=f"{P}_fwd_next", width="stretch", type="primary"):
                ss[f"{P}_forward_step"] = min(total_steps, cur + 1); st.rerun()
        with b2:
            if st.button("Previous step", key=f"{P}_fwd_prev", width="stretch"):
                ss[f"{P}_forward_step"] = max(0, cur - 1); st.rerun()
        with b3:
            if st.button("Run forward propagation (all)", key=f"{P}_fwd_all", width="stretch"):
                ss[f"{P}_forward_step"] = total_steps; st.rerun()
        with b4:
            if st.button("Reset", key=f"{P}_fwd_reset", width="stretch"):
                ss[f"{P}_forward_step"] = 0; st.rerun()
        shown = st.slider("Steps revealed", 0, total_steps, value=cur, step=1, key=f"{P}_forward_slider")
        ss[f"{P}_forward_step"] = int(shown)
        st.progress(shown / total_steps if total_steps else 1.0,
                    text=f"Step {shown} of {total_steps} neuron computations")
        if shown == 0:
            st.info("Press **Next step** to compute the first neuron.")
        for si in range(int(shown)):
            li, ni = steps[si]
            _t, lines = _fmt_terms(net, trace, li, ni)
            marker = "▶" if si == shown - 1 else "•"
            with st.expander(f"{marker} Step {si + 1}: {net.layer_name(li)} neuron {ni + 1} "
                             f"({ACTIVATION_LABELS[_t['activation']]})", expanded=(si == shown - 1)):
                for ln in lines:
                    st.markdown("- " + ln)
        st.markdown("---")
        st.markdown("**Final prediction**")
        ptbl = pd.DataFrame({"output neuron": [f"a[{i + 1}]" for i in range(net.output_size)],
                             "prediction": [float(v) for v in trace["output"]],
                             "target (manual)": [float(v) for v in y_arr]})
        show_dataframe(ptbl.round(4))
        if net.output_activation == "softmax":
            st.caption(f"Softmax outputs sum to {float(trace['output'].sum()):.6f} (probabilities). Predicted class: {int(np.argmax(trace['output'])) + 1}.")

        # Layer summary table
        st.markdown("**Per-layer activations**")
        rows = []
        rows.append({"layer": "Input", "activation": "—", "z": "—", "a (values)": ", ".join(_g(v, 3) for v in x_arr)})
        for lay in trace["layers"]:
            rows.append({"layer": lay["name"], "activation": ACTIVATION_LABELS[lay["activation"]],
                         "z": ", ".join(_g(v, 3) for v in lay["z"]),
                         "a (values)": ", ".join(_g(v, 3) for v in lay["a"])})
        show_dataframe(pd.DataFrame(rows))

    # ================= BACKPROP =================
    with tab_back:
        section("Backpropagation laboratory", "Actual gradients for the manual input/target above, with the chain rule substituted numerically.")
        _loss_opts = list(LOSS_LABELS.values())
        _loss_default = LOSS_LABELS["cce"] if (net.output_activation == "softmax" or net.output_size > 1) else LOSS_LABELS["bce"]
        ss.setdefault(f"{P}_loss", _loss_default)
        loss_label = st.selectbox("Loss function", _loss_opts, key=f"{P}_loss")
        loss_name = LOSS_BY_LABEL[loss_label]
        lr = st.slider("Learning rate", 0.001, 2.0, float(ss.get(f"{P}_lr", 0.1)), step=0.005, key=f"{P}_lr")
        st.caption(LOSS_FORMULAS[loss_name])
        for m in _compat_warning(net, loss_name):
            callout(m, "warning")
        try:
            bp = net.backward(x_arr, y_arr, loss_name)
        except Exception as exc:
            bp = None
            callout(f"Cannot backpropagate with the current target: {exc}", "error")
        if bp is not None:
            st.metric("Loss L", f"{bp['loss']:.6f}")
            pv = pd.DataFrame({"output": [f"a[{i + 1}]" for i in range(net.output_size)],
                               "prediction a": [float(v) for v in bp["prediction"]],
                               "target y": [float(v) for v in bp["target"]],
                               "error (a − y)": [float(a) - float(y) for a, y in zip(bp["prediction"], bp["target"])]})
            st.markdown("**1–3 · Prediction, target, loss**")
            show_dataframe(pv.round(4))
            st.latex(r"\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a}\;\times\;\frac{\partial a}{\partial z}\;\times\;\frac{\partial z}{\partial w}")
            rows = []
            for li in range(net.n_layers):
                rows.append({
                    "layer": net.layer_name(li),
                    "activation": ACTIVATION_LABELS[net.layer_activation(li)],
                    "‖∂L/∂a‖": float(np.linalg.norm(bp["dL_da"][li])),
                    "‖∂L/∂z‖": float(np.linalg.norm(bp["dL_dz"][li])),
                    "‖∂L/∂W‖": float(np.linalg.norm(bp["grad_W"][li])),
                    "‖∂L/∂b‖": float(np.linalg.norm(bp["grad_b"][li])),
                    "∂L/∂z (values)": ", ".join(_g(v, 3) for v in bp["dL_dz"][li]),
                })
            st.markdown("**4–7 · Errors and gradients per layer (error flows right-to-left)**")
            show_dataframe(pd.DataFrame(rows).round(4))
            st.caption("Hidden-layer ∂L/∂a comes from the next layer: ∂L/∂a_prev = W_nextᵀ · ∂L/∂z_next.")

            # Chain rule for selected neuron
            sel_layer = int(ss.get(f"{P}_sel_layer", net.n_layers - 1 if net.n_layers else 0))
            sel_neuron = int(ss.get(f"{P}_sel_neuron", 0))
            if 0 <= sel_layer < net.n_layers and sel_neuron < net.layer_sizes[sel_layer + 1]:
                lay = trace["layers"][sel_layer]
                zsel = float(lay["z"][sel_neuron]); asel = float(lay["a"][sel_neuron] if False else lay["a"][sel_neuron])
                dlda = float(bp["dL_da"][sel_layer][sel_neuron]); dldz = float(bp["dL_dz"][sel_layer][sel_neuron])
                st.markdown(f"**Chain rule at {net.layer_name(sel_layer)} neuron {sel_neuron + 1}** "
                            f"(z = {_g(zsel)}, a = {_g(asel)})")
                if lay["activation"] == "softmax":
                    st.markdown(f"- ∂L/∂a = **{_g(dlda)}**; softmax Jacobian mixes all outputs: ∂L/∂z_i = a_i·(∂L/∂a_i − Σ_j ∂L/∂a_j·a_j) = **{_g(dldz)}**")
                    st.caption("For softmax + CCE this collapses exactly to a − y. Verify in the table above: (a − y) vs ∂L/∂z.")
                else:
                    fprime = float(activation_derivative(np.array([zsel]), np.array([asel]), lay["activation"])[0])
                    st.markdown(f"- ∂L/∂a = **{_g(dlda)}**")
                    st.markdown(f"- ∂a/∂z = f′(z) = **{_g(fprime)}** ({DERIVATIVE_FORMULAS[lay['activation']]})")
                    st.markdown(f"- ∂L/∂z = ({_g(dlda)}) × ({_g(fprime)}) = **{_g(dldz)}**")
                st.markdown("- ∂z/∂w_j = a_prev_j and ∂z/∂b = 1, so:")
                grow = []
                for j, ap in enumerate(lay["a_prev"]):
                    grow.append({"weight": f"w[{sel_neuron + 1},{j + 1}]", "∂z/∂w = a_prev": float(ap),
                                 "∂L/∂w = ∂L/∂z × a_prev": float(dldz * float(ap)),
                                 "w now": float(net.weights[sel_layer][sel_neuron, j]),
                                 "w after update (lr)": float(net.weights[sel_layer][sel_neuron, j] - lr * dldz * float(ap))})
                grow.append({"weight": "bias b", "∂z/∂b = 1": 1.0, "∂L/∂b = ∂L/∂z": float(dldz),
                             "b now": float(net.biases[sel_layer][sel_neuron]),
                             "b after update (lr)": float(net.biases[sel_layer][sel_neuron] - lr * dldz)})
                show_dataframe(pd.DataFrame(grow).round(4))

            c1, c2, c3 = st.columns(3)
            with c1:
                if st.button("Apply one update (on this sample)", key=f"{P}_bp_apply", width="stretch", type="primary"):
                    beforeW = [w.copy() for w in net.weights]; beforeB = [b.copy() for b in net.biases]
                    info = net.apply_gradients(bp["grad_W"], bp["grad_b"], lr)
                    ss[f"{P}_last_update"] = {"beforeW": beforeW, "beforeB": beforeB,
                                              "loss_before": bp["loss"], "lr": lr, "info": info,
                                              "loss_after": loss_value(net.forward(x_arr)["output"], y_arr, loss_name)}
                    _version_inc(); st.rerun()
            with c2:
                if st.button("Run gradient check", key=f"{P}_gradcheck", width="stretch"):
                    if net.n_parameters() > 3000:
                        callout("Network too large for an exhaustive central-difference check (3,000-parameter cap for interactivity).", "warning")
                    else:
                        ss[f"{P}_grad_check"] = net.gradient_check(x_arr, y_arr, loss_name)
                        st.rerun()
            with c3:
                if st.button("Undo last update", key=f"{P}_bp_undo", width="stretch"):
                    lu = ss.get(f"{P}_last_update")
                    if lu:
                        net.weights = [w.copy() for w in lu["beforeW"]]
                        net.biases = [b.copy() for b in lu["beforeB"]]
                        ss[f"{P}_last_update"] = None
                        _version_inc(); st.rerun()
                    else:
                        st.info("No update to undo.")
            lu = ss.get(f"{P}_last_update")
            if lu:
                st.markdown(f"**Last update:** loss {_g(lu['loss_before'], 5)} → {_g(lu['loss_after'], 5)} at lr = {lu['lr']}. "
                            "Largest |Δ| per layer —")
                show_dataframe(pd.DataFrame(lu["info"]["per_layer_max_abs_delta"],
                                            columns=["max |ΔW|", "max |Δb|"]).round(5))
            gc = ss.get(f"{P}_grad_check")
            if gc:
                if gc["passed"]:
                    callout(f"Gradient check PASSED — max |analytic − numeric| = {gc['max_abs_error']:.2e} over all {net.n_parameters()} parameters (central differences, ε=1e-5).", "success")
                else:
                    callout(f"Gradient check FAILED — max error {gc['max_abs_error']:.2e}. Worst: {gc['worst']}. "
                            "This can legitimately happen at ReLU kinks (z≈0) or clipped-loss boundaries; check the selected z values.", "error")
            explanation(
                "Backpropagation is the chain rule applied backwards: start from ∂L/∂a at the output, "
                "multiply by f′(z) to get ∂L/∂z, then ∂L/∂W = ∂L/∂z ⊗ a_prev and ∂L/∂b = ∂L/∂z. "
                "Errors for earlier layers come from Wᵀ·∂L/∂z of the next layer. Gradient descent then moves "
                "each parameter opposite its gradient: w ← w − lr·∂L/∂w (watch 'w after update' above).",
                title="Why gradients flow backwards", expanded=False)

    # ================= WEIGHTS =================
    with tab_w:
        section("Weight & bias inspector", "Edit any matrix cell — forward/backprop/dashboards recompute from the new values immediately.")
        ver = _get_version()
        for li in range(net.n_layers):
            W, b = net.weights[li], net.biases[li]
            with st.expander(f"{net.layer_name(li)} — W {W.shape} ({W.size} weights), b ({b.size},) · "
                             f"{ACTIVATION_LABELS[net.layer_activation(li)]} · {W.size + b.size} parameters", expanded=(li == 0)):
                st.caption(f"z (out × 1) = W ({W.shape}) · a_prev ({net.layer_sizes[li]},) + b ({b.size},). "
                           "Row j of W holds the weights feeding neuron j+1; column i multiplies a_prev[i].")
                in_names = ([f"x{j + 1}" for j in range(net.input_size)] if li == 0 else
                            [f"a{j + 1}" for j in range(net.layer_sizes[li])])
                wdf = pd.DataFrame(W, columns=in_names)
                wdf.insert(0, "neuron", [f"n{j + 1}" for j in range(W.shape[0])])
                edited = st.data_editor(wdf, key=f"{P}_W_{li}_{ver}", num_rows="fixed", width="stretch",
                                        hide_index=True, disabled=["neuron"])
                newW = edited[in_names].to_numpy(dtype=float) if all(c in edited.columns for c in in_names) else W
                if not np.allclose(newW, W):
                    try:
                        net.set_layer_params(li, newW, b)
                        st.caption("✓ Weight edit applied — all downstream calculations updated.")
                    except Exception as exc:
                        st.error(str(exc))
                bdf = pd.DataFrame({"neuron": [f"n{j + 1}" for j in range(len(b))], "b": b})
                edited_b = st.data_editor(bdf, key=f"{P}_b_{li}_{ver}", num_rows="fixed", width="stretch",
                                          hide_index=True, disabled=["neuron"])
                if "b" in edited_b.columns:
                    newb = edited_b["b"].to_numpy(dtype=float)
                    if not np.allclose(newb, b):
                        try:
                            net.set_layer_params(li, net.weights[li], newb)
                            st.caption("✓ Bias edit applied.")
                        except Exception as exc:
                            st.error(str(exc))
                st.caption(f"‖W‖_F = {float(np.linalg.norm(net.weights[li])):.4f} · b = [{', '.join(_g(v, 3) for v in net.biases[li])}]")
        st.markdown("Tip: set a layer to **Zero** initialization + Reinitialize, then try training — neurons in a layer receive identical gradients and stay tied (symmetry problem).")

    # ================= TRAINING =================
    with tab_train:
        section("Training", "Real gradient descent (SGD / mini-batch SGD) on the actual network above — pause by training epoch-by-epoch.")
        presets = preset_datasets()
        ds_names = list(presets.keys())
        cur_ds = ss.get(f"{P}_train_dataset", "XOR gate")
        ss.setdefault(f"{P}_train_dataset_sel", cur_ds if cur_ds in ds_names else "XOR gate")
        ds_name = st.selectbox("Training dataset", ds_names, key=f"{P}_train_dataset_sel")
        ss[f"{P}_train_dataset"] = ds_name
        ds = presets[ds_name]
        Xd, Yd = ds["X"], ds["Y"]
        st.caption(ds["description"] + f"  ·  X {Xd.shape}, Y {Yd.shape}")
        dims_ok = (net.input_size == Xd.shape[1] and net.output_size == Yd.shape[1])
        if not dims_ok:
            callout(f"Architecture mismatch: dataset needs {Xd.shape[1]} inputs → {Yd.shape[1]} outputs, network is {net.input_size} → {net.output_size}. "
                    f"Press “Load {ds_name} preset” in the Architecture tab (or use a matching preset).", "warning")
        ss.setdefault(f"{P}_train_loss", LOSS_LABELS[ds["task"]])
        tloss_label = st.selectbox("Training loss", list(LOSS_LABELS.values()), key=f"{P}_train_loss")
        tloss = LOSS_BY_LABEL[tloss_label]
        for m in _compat_warning(net, tloss):
            callout(m, "warning")
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            tlr = st.slider("Learning rate", 0.001, 2.0, float(ss.get(f"{P}_train_lr", 0.3)), step=0.005, key=f"{P}_train_lr")
        with tc2:
            epochs_req = int(st.number_input("Epochs (for batch run)", 1, 2000, 100, step=10, key=f"{P}_epochs_n"))
        with tc3:
            opt_label = st.selectbox("Optimizer / batching", ["Mini-batch SGD", "Full-batch SGD", "Per-sample SGD (online)"],
                                     key=f"{P}_optimizer")
            bs_map = {"Mini-batch SGD": max(1, min(8, len(Xd) // 2 or 1)), "Full-batch SGD": len(Xd), "Per-sample SGD (online)": 1}
            batch_size = bs_map[opt_label]
        st.caption(f"Batch size = {batch_size} · step-by-step mode trains one epoch per click, so you can pause/inspect between epochs.")
        hist: list[dict] = ss.get(f"{P}_history") or []
        rng = np.random.default_rng(int(ss.get(f"{P}_train_rng", 12345)))
        ss[f"{P}_train_rng"] = int(rng.integers(0, 2 ** 31 - 1))  # advance deterministically across reruns

        bc1, bc2, bc3 = st.columns(3)
        train_now = False
        n_epochs = 0
        with bc1:
            if st.button("Train 1 epoch (pause / step)", key=f"{P}_train1", disabled=not dims_ok, width="stretch"):
                train_now, n_epochs = True, 1
        with bc2:
            if st.button(f"Train {epochs_req} epochs", key=f"{P}_trainN", disabled=not dims_ok, width="stretch", type="primary"):
                train_now, n_epochs = True, int(epochs_req)
        with bc3:
            if st.button("Reset training history", key=f"{P}_train_reset", width="stretch"):
                _clear_training(); _version_inc(); st.rerun()
        if train_now:
            start_epoch = len(hist)
            for ep in range(n_epochs):
                r = net.train_epoch(Xd, Yd, float(tlr), int(batch_size), tloss, rng)
                hist.append({"epoch": start_epoch + ep + 1, "loss": r["loss"],
                             "accuracy": r["accuracy"], "weight_change": r["weight_change_norm"]})
            ss[f"{P}_history"] = hist
            _version_inc()
            st.rerun()

        if hist:
            hdf = pd.DataFrame(hist)
            metric_row([("Epochs trained", str(len(hist))),
                        ("Latest loss", f"{hist[-1]['loss']:.5f}"),
                        ("Latest accuracy", "—" if hist[-1]["accuracy"] is None else f"{hist[-1]['accuracy']:.3f}"),
                        ("Last ‖Δparams‖", f"{hist[-1]['weight_change']:.4f}")])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hdf["epoch"], y=hdf["loss"], mode="lines+markers", name="loss"))
            fig.update_layout(title="Training loss over epochs", height=330, margin=dict(l=55, r=25, t=50, b=40))
            fig.update_xaxes(title_text="epoch"); fig.update_yaxes(title_text="loss")
            render_chart(fig, key=f"{P}_loss_curve_{_get_version()}")
            if hdf["accuracy"].notna().any():
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=hdf["epoch"], y=hdf["accuracy"], mode="lines+markers", name="accuracy"))
                fig2.update_layout(title="Accuracy over epochs", height=300, margin=dict(l=55, r=25, t=50, b=40),
                                   yaxis=dict(range=[0, 1.02]))
                fig2.update_xaxes(title_text="epoch"); fig2.update_yaxes(title_text="accuracy")
                render_chart(fig2, key=f"{P}_acc_curve_{_get_version()}")
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=hdf["epoch"], y=hdf["weight_change"], mode="lines", name="‖Δ‖ per epoch"))
            fig3.update_layout(title="Parameter change per epoch (‖ΔW,Δb‖)", height=300, margin=dict(l=55, r=25, t=50, b=40))
            fig3.update_xaxes(title_text="epoch"); fig3.update_yaxes(title_text="‖Δparams‖")
            render_chart(fig3, key=f"{P}_wchange_{_get_version()}")
        else:
            st.info("No epochs trained yet — weights are at their initialized/edited values.")

        if dims_ok:
            preds = net.predict(Xd)
            prow = []
            for i in range(len(Xd)):
                prow.append({"sample": i + 1,
                             "inputs": ", ".join(_g(v, 2) for v in Xd[i]),
                             "actual": ", ".join(_g(v, 3) for v in np.atleast_1d(Yd[i])),
                             "predicted": ", ".join(_g(v, 3) for v in np.atleast_1d(preds[i]))})
            st.markdown("**Prediction vs actual (current weights)**")
            show_dataframe(pd.DataFrame(prow))
            bfig = _boundary_fig(net, Xd, Yd, tloss)
            if bfig is not None:
                render_chart(bfig, key=f"{P}_boundary_{_get_version()}")

    # ================= DASHBOARD =================
    with tab_dash:
        section("Mathematical visualization dashboard", "Everything below is computed from the current weights/gradients — change a weight and these move.")
        loss_name_d = LOSS_BY_LABEL.get(ss.get(f"{P}_loss", LOSS_LABELS["bce"]), "bce")
        try:
            bp_now = net.backward(x_arr, y_arr, loss_name_d)
            grad_ok = True
        except Exception:
            bp_now, grad_ok = None, False

        dc1, dc2 = st.columns(2)
        with dc1:
            allw = np.concatenate([w.ravel() for w in net.weights])
            allb = np.concatenate([b.ravel() for b in net.biases])
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=allw, nbinsx=30, name="weights"))
            fig.update_layout(title=f"Weight distribution (n={allw.size})", height=330, margin=dict(l=50, r=25, t=50, b=40))
            fig.update_xaxes(title_text="w"); fig.update_yaxes(title_text="count")
            render_chart(fig, key=f"{P}_whist_{_get_version()}")
        with dc2:
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=allb, nbinsx=max(1, min(20, allb.size)), name="biases"))
            fig.update_layout(title=f"Bias distribution (n={allb.size})", height=330, margin=dict(l=50, r=25, t=50, b=40))
            fig.update_xaxes(title_text="b"); fig.update_yaxes(title_text="count")
            render_chart(fig, key=f"{P}_bhist_{_get_version()}")

        dc3, dc4 = st.columns(2)
        with dc3:
            if grad_ok:
                labels_g = [net.layer_name(i) for i in range(net.n_layers)]
                fig = go.Figure()
                fig.add_trace(go.Bar(x=labels_g, y=[float(np.linalg.norm(g)) for g in bp_now["grad_W"]], name="‖∂L/∂W‖"))
                fig.add_trace(go.Bar(x=labels_g, y=[float(np.linalg.norm(g)) for g in bp_now["grad_b"]], name="‖∂L/∂b‖"))
                fig.update_layout(barmode="group", title=f"Gradient magnitudes for current input (loss: {LOSS_LABELS[loss_name_d]}, L={bp_now['loss']:.4f})",
                                  height=340, margin=dict(l=50, r=25, t=55, b=40))
                fig.update_yaxes(title_text="gradient norm")
                render_chart(fig, key=f"{P}_gradmag_{_get_version()}")
            else:
                st.info("Gradient chart unavailable for the current manual target.")
        with dc4:
            # Layer-wise activation distribution for current input
            fig = go.Figure()
            for lay in trace["layers"]:
                fig.add_trace(go.Box(y=lay["a"], name=lay["name"], boxpoints="all", jitter=0.4))
            fig.add_trace(go.Box(y=trace["input"], name="Input", boxpoints="all", jitter=0.4))
            fig.update_layout(title="Layer-wise activation values (current input)", height=340,
                              margin=dict(l=50, r=25, t=55, b=40))
            fig.update_yaxes(title_text="a")
            render_chart(fig, key=f"{P}_actdist_{_get_version()}")

        hist = ss.get(f"{P}_history") or []
        if hist:
            hdf = pd.DataFrame(hist)
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Loss", "‖Δparams‖ per epoch"))
            fig.add_trace(go.Scatter(x=hdf["epoch"], y=hdf["loss"], mode="lines+markers"), row=1, col=1)
            fig.add_trace(go.Scatter(x=hdf["epoch"], y=hdf["weight_change"], mode="lines+markers"), row=1, col=2)
            fig.update_layout(height=330, showlegend=False, margin=dict(l=50, r=25, t=55, b=40),
                              title="Training history")
            render_chart(fig, key=f"{P}_histdash_{_get_version()}")
        # Decision boundary for the currently selected training dataset if 2D
        ds = preset_datasets().get(ss.get(f"{P}_train_dataset", ""))
        if ds is not None and net.input_size == 2 and ds["X"].shape[1] == 2:
            bfig = _boundary_fig(net, ds["X"], ds["Y"], "bce")
            if bfig is not None:
                render_chart(bfig, key=f"{P}_boundary_dash_{_get_version()}")
        else:
            st.caption("Decision-boundary chart appears here when the network has 2 inputs (grid of real forward passes).")

        explanation(
            "All dashboard charts are recomputed from the live parameters each run: weight/bias histograms from W and b; "
            "gradient magnitudes from a fresh backpropagation on the manual input/target; activation distributions from the "
            "forward trace; loss/parameter-change curves from the recorded training epochs. Nothing is cached from a previous architecture.",
            title="What updates these charts?", expanded=False)
