"""Full decision-tree visualisation with pan and zoom.

The tree is exported to Graphviz DOT (every node and branch is included),
laid out with ``dot`` and rendered as an inline SVG in a small pan/zoom
viewer. If Graphviz is not available, a Plotly fallback draws the same layout.
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
from typing import Optional, Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from utils.visualization_2d import PALETTE

_DOT_CANDIDATES = [
    shutil.which("dot"),
    r"C:\Program Files\Graphviz\bin\dot.exe",
    r"C:\Program Files (x86)\Graphviz\bin\dot.exe",
    "/usr/bin/dot",
    "/usr/local/bin/dot",
]


def find_dot() -> Optional[str]:
    for c in _DOT_CANDIDATES:
        if c and shutil.which(c) or (c and __import__("os").path.isfile(c)):
            return c
    return None


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _blend(color: str, t: float, base: str = "#ffffff") -> str:
    """Blend ``color`` towards ``base``; t=0 -> color, t=1 -> base."""
    r1, g1, b1 = _hex_to_rgb(color)
    r2, g2, b2 = _hex_to_rgb(base)
    r, g, b = (round(a + (c - a) * t) for a, c in ((r1, r2), (g1, g2), (b1, b2)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _esc(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def _node_value_text(value: np.ndarray, class_names: Sequence, task: str) -> tuple[str, str]:
    v = np.asarray(value).ravel()
    if task == "Classification" or len(v) == len(class_names):
        total = float(v.sum())
        parts = []
        for c, name in zip(v, class_names):
            parts.append(f"{name}: {int(round(c))}" + (f" ({c / total * 100:.1f}%)" if total > 0 else ""))
        pred = class_names[int(np.argmax(v))] if len(v) else "?"
        return "[" + ", ".join(parts) + "]", str(pred)
    return f"[{v[0]:.3f}]", f"{v[0]:.3f}"


def export_tree_dot(est, feature_names: Sequence[str], class_names: Sequence[str], task: str = "Classification",
                    show_ids: bool = True, title: str = "",
                    path_nodes: Optional[Sequence[int]] = None,
                    path_edges: Optional[Sequence[tuple[int, int]]] = None) -> str:
    """Full DOT source for a fitted sklearn tree estimator (nothing truncated).

    ``path_nodes`` / ``path_edges`` optionally highlight the root-to-leaf route
    taken by a real observation (used by the Random Forest sample inspector).
    """
    tree = est.tree_
    n = tree.node_count
    pnodes = {int(v) for v in (path_nodes or [])}
    pedges = {(int(a), int(b)) for a, b in (path_edges or [])}
    lines = [
        "digraph Tree {",
        'graph [ranksep=0.42, nodesep=0.22, splines=ortho, bgcolor="transparent"' +
        (f', label="{_esc(title)}", labelloc="t", fontsize=16, fontname="Helvetica"' if title else "") + "];",
        'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, penwidth=1.2, margin="0.12,0.07"];',
        'edge [penwidth=1.1, color="#64748b", arrowsize=0.6, fontname="Helvetica", fontsize=9];',
    ]
    for i in range(n):
        left, right = int(tree.children_left[i]), int(tree.children_right[i])
        is_leaf = left == -1 and right == -1
        imp = float(tree.impurity[i])
        samples = int(tree.n_node_samples[i])
        value = tree.value[i]
        val_txt, pred = _node_value_text(value, class_names, task)
        label_lines = []
        on_path = i in pnodes
        if not is_leaf:
            f_idx = int(tree.feature[i])
            fname = feature_names[f_idx] if f_idx < len(feature_names) else f"x{f_idx}"
            thr = float(tree.threshold[i])
            label_lines.append(f"{fname} ≤ {thr:.4f}")
        else:
            label_lines.append(("LEAF >> selected sample predicts " if on_path else "LEAF → predict ") + pred)
        label_lines.append(f"impurity = {imp:.4f}" if task == "Classification" else f"mse = {imp:.4f}")
        label_lines.append(f"samples = {samples}")
        label_lines.append(f"value = {val_txt}")
        if is_leaf and task == "Classification":
            label_lines.append(f"class = {pred}")
        if on_path:
            label_lines.append(">> selected sample path")
        label = "\n".join(label_lines)
        # colour by predicted class, shade by impurity (purer = stronger)
        if task == "Classification" and len(class_names):
            pred_idx = int(np.argmax(value)) if len(value) == len(class_names) else 0
            base = PALETTE[pred_idx % len(PALETTE)]
            shade = float(np.clip(imp, 0.0, 1.0))
            fill = _blend(base, 0.35 + 0.55 * shade)
            border = _blend(base, 0.15)
        else:
            fill, border = "#e0f2fe", "#0369a1"
        if is_leaf and on_path:
            fill = "#fde68a"
        attrs = [f'label="{_esc(label)}"', f'fillcolor="{fill}"', f'color="{border}"']
        if on_path:
            attrs += ['penwidth=3.4', 'color="#b45309"']
        lines.append(f'n{i} [{", ".join(attrs)}];')
        if not is_leaf:
            for child, branch in ((left, "True"), (right, "False")):
                if (i, child) in pedges:
                    lines.append(
                        f'n{i} -> n{child} [label="{branch}", color="#b45309", '
                        f'fontcolor="#b45309", penwidth=3.4];'
                    )
                else:
                    lines.append(f'n{i} -> n{child} [label="{branch}"];')
    lines.append("}")
    return "\n".join(lines)


def tree_decision_path(est, x_row: Sequence[float]) -> tuple[list[int], list[tuple[int, int]], int]:
    """Return ``(nodes, edges, leaf)`` for one observation in a fitted tree.

    The observation must already be in the same feature space the tree was
    fitted on (i.e. scaled when the estimator was trained on scaled features).
    """
    tree = est.tree_
    x = np.asarray(x_row, dtype=float).ravel()
    nodes = [0]
    edges: list[tuple[int, int]] = []
    node = 0
    while True:
        left = int(tree.children_left[node])
        right = int(tree.children_right[node])
        if left == -1 or right == -1:
            break
        feat = int(tree.feature[node])
        threshold = float(tree.threshold[node])
        # scikit-learn sends x[feature] <= threshold to the left child.
        child = left if x[feat] <= threshold else right
        edges.append((node, child))
        nodes.append(child)
        node = child
    return nodes, edges, node


def dot_to_svg(dot_source: str, timeout: int = 60) -> Optional[str]:
    dot = find_dot()
    if not dot:
        return None
    try:
        proc = subprocess.run([dot, "-Tsvg"], input=dot_source.encode("utf-8"),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        if proc.returncode != 0:
            return None
        svg = proc.stdout.decode("utf-8", errors="replace")
        idx = svg.find("<svg")
        return svg[idx:] if idx >= 0 else None
    except Exception:
        return None


_VIEWER_CSS = """
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Segoe UI', system-ui, sans-serif; background: transparent; }
.tree-wrap { position: relative; width: 100%; height: HEIGHTpx; overflow: hidden;
  border: 1px solid var(--tree-border, rgba(148,163,184,0.45)); border-radius: 12px;
  background: var(--tree-bg, #ffffff); cursor: grab; }
.tree-wrap.dragging { cursor: grabbing; }
.tree-wrap svg { position: absolute; left: 0; top: 0; width: 100%; height: 100%; user-select: none; }
.tree-bar { position: absolute; right: 10px; top: 10px; display: flex; gap: 6px; z-index: 5; }
.tree-bar button { border: 1px solid rgba(100,116,139,0.45); background: rgba(255,255,255,0.92);
  color: #0f172a; border-radius: 8px; padding: 4px 9px; font-size: 13px; font-weight: 600;
  cursor: pointer; box-shadow: 0 1px 3px rgba(15,23,42,0.12); }
.tree-bar button:hover { background: #e2e8f0; }
.tree-hint { position: absolute; left: 10px; bottom: 8px; font-size: 11.5px; color: #64748b;
  background: rgba(255,255,255,0.85); padding: 2px 8px; border-radius: 6px; pointer-events: none; }
"""

_VIEWER_JS = """
(function() {
  const wrap = document.getElementById('tree-wrap');
  const svg = wrap.querySelector('svg');
  if (!svg) return;
  function parseVB() {
    const vb = svg.getAttribute('viewBox');
    if (!vb) {
      const w = parseFloat(svg.getAttribute('width')) || 800;
      const h = parseFloat(svg.getAttribute('height')) || 600;
      return [0, 0, w, h];
    }
    const p = vb.split(/[ ,]+/).map(parseFloat);
    return [p[0], p[1], p[2], p[3]];
  }
  const orig = parseVB();
  let vb = orig.slice();
  function apply() {
    svg.setAttribute('viewBox', vb.join(' '));
    svg.setAttribute('width', '100%');
    svg.setAttribute('height', '100%');
    svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
  }
  apply();
  function reset() { vb = orig.slice(); apply(); }
  function zoom(factor, cx, cy) {
    if (cx === undefined) { cx = vb[0] + vb[2] / 2; cy = vb[1] + vb[3] / 2; }
    const nw = Math.max(orig[2] / 40, Math.min(orig[2] * 3, vb[2] * factor));
    const nh = nw * (orig[3] / orig[2]);
    const rx = (cx - vb[0]) / vb[2], ry = (cy - vb[1]) / vb[3];
    vb[0] = cx - rx * nw; vb[1] = cy - ry * nh; vb[2] = nw; vb[3] = nh;
    apply();
  }
  function fitHeight() {
    // Fit the whole tree width to the container and show it fully (no crop).
    reset();
  }
  wrap.addEventListener('wheel', function(e) {
    e.preventDefault();
    const rect = wrap.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width, py = (e.clientY - rect.top) / rect.height;
    // account for preserveAspectRatio meet
    const sw = vb[2], sh = vb[3];
    const scale = Math.min(rect.width / sw, rect.height / sh);
    const dw = sw * scale, dh = sh * scale;
    const ox = (rect.width - dw) / 2, oy = (rect.height - dh) / 2;
    const sx = vb[0] + Math.max(0, Math.min(1, (e.clientX - rect.left - ox) / dw)) * sw;
    const sy = vb[1] + Math.max(0, Math.min(1, (e.clientY - rect.top - oy) / dh)) * sh;
    zoom(e.deltaY > 0 ? 1.12 : 1 / 1.12, sx, sy);
  }, {passive: false});
  let drag = null;
  wrap.addEventListener('mousedown', function(e) {
    if (e.target.tagName === 'BUTTON') return;
    drag = {x: e.clientX, y: e.clientY, vb: vb.slice()};
    wrap.classList.add('dragging');
  });
  window.addEventListener('mousemove', function(e) {
    if (!drag) return;
    const rect = wrap.getBoundingClientRect();
    const dx = (e.clientX - drag.x) / rect.width * drag.vb[2];
    const dy = (e.clientY - drag.y) / rect.height * drag.vb[3];
    vb = [drag.vb[0] - dx, drag.vb[1] - dy, drag.vb[2], drag.vb[3]];
    apply();
  });
  window.addEventListener('mouseup', function() { drag = null; wrap.classList.remove('dragging'); });
  wrap.addEventListener('dblclick', function(e) { if (e.target.tagName !== 'BUTTON') reset(); });
  wrap.querySelector('[data-act="in"]').addEventListener('click', function() { zoom(1 / 1.25); });
  wrap.querySelector('[data-act="out"]').addEventListener('click', function() { zoom(1.25); });
  wrap.querySelector('[data-act="reset"]').addEventListener('click', reset);
})();
"""


def _viewer_html(svg: str, height: int, dark: bool = False) -> str:
    bg = "#0f172a" if dark else "#ffffff"
    border = "rgba(148,163,184,0.35)" if dark else "rgba(148,163,184,0.45)"
    css = (_VIEWER_CSS.replace("HEIGHT", str(int(height)))
           .replace("var(--tree-bg, #ffffff)", bg)
           .replace("var(--tree-border, rgba(148,163,184,0.45))", border))
    # Graphviz adds a white background polygon; make it transparent for dark mode.
    svg = svg.replace('fill="white"', 'fill="transparent"')
    svg = svg.replace('stroke="white"', 'stroke="transparent"')
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{css}</style></head>
<body><div class="tree-wrap" id="tree-wrap">
<div class="tree-bar">
  <button data-act="in" title="Zoom in">+</button>
  <button data-act="out" title="Zoom out">-</button>
  <button data-act="reset" title="Reset view">Reset</button>
</div>
{svg}
<div class="tree-hint">Scroll to zoom · drag to pan · double-click to reset - all nodes shown, nothing truncated</div>
</div><script>{_VIEWER_JS}</script></body></html>"""


def _tree_layout_plotly(est, feature_names, class_names, task: str,
                        path_nodes: Optional[Sequence[int]] = None,
                        path_edges: Optional[Sequence[tuple[int, int]]] = None) -> go.Figure:
    tree = est.tree_
    n = tree.node_count
    pnodes = {int(v) for v in (path_nodes or [])}
    pedges = {(int(a), int(b)) for a, b in (path_edges or [])}
    pos = {}
    order = [0]
    depth = {0: 0}
    while order:
        nxt = []
        for i in order:
            l, r = int(tree.children_left[i]), int(tree.children_right[i])
            if l != -1:
                depth[l] = depth[i] + 1
                depth[r] = depth[i] + 1
                nxt += [l, r]
        order = nxt
    # Leaf-order x positions
    leaf_x = [0]
    y = {i: -depth[i] for i in range(n)}

    def assign(i):
        l, r = int(tree.children_left[i]), int(tree.children_right[i])
        if l == -1:
            pos[i] = (leaf_x[0], y[i])
            leaf_x[0] += 1
            return pos[i][0]
        xl = assign(l)
        xr = assign(r)
        x = (xl + xr) / 2.0
        pos[i] = (x, y[i])
        return x

    assign(0)
    fig = go.Figure()
    for i in range(n):
        l, r = int(tree.children_left[i]), int(tree.children_right[i])
        for c in (l, r):
            if c != -1:
                on_path = (i, c) in pedges
                fig.add_trace(go.Scatter(x=[pos[i][0], pos[c][0]], y=[pos[i][1], pos[c][1]], mode="lines",
                                         line=dict(color="#b45309" if on_path else "#94a3b8",
                                                   width=3.2 if on_path else 1.4),
                                         hoverinfo="skip", showlegend=False))
    xs, ys, texts, colors = [], [], [], []
    for i in range(n):
        l = int(tree.children_left[i])
        f_idx = int(tree.feature[i])
        thr = float(tree.threshold[i])
        val_txt, pred = _node_value_text(tree.value[i], class_names, task)
        if l != -1:
            txt = (f"{feature_names[f_idx] if f_idx < len(feature_names) else 'x'} ≤ {thr:.3f}<br>"
                   f"impurity {tree.impurity[i]:.3f} · samples {int(tree.n_node_samples[i])}<br>value {val_txt}")
        else:
            txt = (f"LEAF → {pred}<br>impurity {tree.impurity[i]:.3f} · samples {int(tree.n_node_samples[i])}"
                   f"<br>value {val_txt}")
        xs.append(pos[i][0]); ys.append(pos[i][1]); texts.append(txt)
        pred_idx = int(np.argmax(tree.value[i])) if task == "Classification" and len(class_names) else 0
        colors.append("#facc15" if i in pnodes else PALETTE[pred_idx % len(PALETTE)])
    border = ["#b45309" if i in pnodes else "#0f172a" for i in range(n)]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=[""] * n, hovertext=texts, hoverinfo="text",
                             marker=dict(size=[28 if i in pnodes else 20 for i in range(n)], color=colors,
                                         line=dict(width=[3 if i in pnodes else 1.5 for i in range(n)], color=border),
                                         symbol="square")))
    fig.update_layout(title="Decision tree - zoom & pan with the toolbar, hover a node for its statistics",
                      height=620, xaxis=dict(showticklabels=False, title=""), yaxis=dict(showticklabels=False, title=""),
                      showlegend=False, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def render_tree(est, feature_names: Sequence[str], class_names: Sequence[str], key: str,
                task: str = "Classification", height: int = 680, title: str = "",
                path_nodes: Optional[Sequence[int]] = None,
                path_edges: Optional[Sequence[tuple[int, int]]] = None) -> bool:
    """Render the complete tree with pan/zoom. Returns True if Graphviz SVG was used.

    ``path_nodes`` / ``path_edges`` highlight a selected observation's route.
    """
    dot = export_tree_dot(est, feature_names, class_names, task=task, title=title,
                          path_nodes=path_nodes, path_edges=path_edges)
    svg = dot_to_svg(dot)
    if svg is not None:
        dark = False
        try:
            from utils.ui import is_dark
            dark = bool(is_dark())
        except Exception:
            pass
        st.iframe(_viewer_html(svg, height, dark=dark), width="stretch", height=height + 6)
        return True
    fig = _tree_layout_plotly(est, feature_names, class_names, task,
                              path_nodes=path_nodes, path_edges=path_edges)
    st.plotly_chart(fig, width="stretch", theme=None, key=key)
    st.caption("Graphviz was not found on this machine, so the complete tree is drawn with Plotly instead. "
               "Zoom with the toolbar and hover nodes for details.")
    return False


def tree_stats(est) -> dict:
    t = est.tree_
    n = int(t.node_count)
    internal = int(np.sum(t.children_left != -1))
    leaves = n - internal
    # depth via longest path
    depth = np.zeros(n, dtype=int)
    stack = [0]
    while stack:
        i = stack.pop()
        l, r = int(t.children_left[i]), int(t.children_right[i])
        if l != -1:
            depth[l] = depth[i] + 1
            depth[r] = depth[i] + 1
            stack += [l, r]
    return {"nodes": n, "internal": internal, "leaves": leaves, "depth": int(depth.max()) if n else 0}
