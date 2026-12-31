"""Pure-NumPy neural-network engine for the Neural Network Laboratory.

This module is deliberately independent of Streamlit/PyTorch so that every
number shown in the UI can be traced back to an explicit matrix operation:

    z = W @ a_prev + b
    a = f(z)

Backpropagation uses the chain rule in the form

    dL/dz  = activation Jacobian-vector product of dL/da
    dL/dW  = outer(dL/dz, a_prev)
    dL/db  = dL/dz
    dL/da_prev = W^T @ dL/dz

For elementwise activations the Jacobian-vector product is simply
``dL/da * f'(z)``.  For softmax it is the full Jacobian product
``a * (dL/da - sum(dL/da * a))``, which correctly yields ``a - y`` for
softmax + categorical cross-entropy without special-casing.

Loss definitions (per sample, then averaged over a batch):
  * BCE: -mean_outputs( y*log(a) + (1-y)*log(1-a) )
  * CCE: -sum_outputs( y*log(a) )                 (y one-hot)
  * MSE:  mean_outputs( (a-y)^2 )
"""

from __future__ import annotations

import copy
import math
from typing import Optional, Sequence

import numpy as np

EPS = 1e-12
LEAKY_ALPHA = 0.01
ELU_ALPHA = 1.0

ACTIVATION_NAMES = ["linear", "sigmoid", "tanh", "relu", "leaky_relu", "elu", "gelu", "softmax"]
ACTIVATION_LABELS = {
    "linear": "Linear", "sigmoid": "Sigmoid", "tanh": "Tanh", "relu": "ReLU",
    "leaky_relu": "Leaky ReLU", "elu": "ELU", "gelu": "GELU", "softmax": "Softmax",
}
ACTIVATION_FORMULAS = {
    "linear": "f(z) = z",
    "sigmoid": "σ(z) = 1 / (1 + e^(−z))",
    "tanh": "tanh(z) = (e^z − e^(−z)) / (e^z + e^(−z))",
    "relu": "ReLU(z) = max(0, z)",
    "leaky_relu": "LeakyReLU(z) = z if z > 0, else 0.01·z",
    "elu": "ELU(z) = z if z > 0, else α·(e^z − 1),  α = 1",
    "gelu": "GELU(z) = z·Φ(z),  Φ = standard-normal CDF",
    "softmax": "softmax(z)_i = e^(z_i) / Σ_j e^(z_j)  (across the whole vector)",
}
ACTIVATION_EXPLANATIONS = {
    "linear": "Passes z through unchanged. Stacked linear layers collapse into a single linear map.",
    "sigmoid": "Squashes any real z into (0, 1), so outputs read like probabilities. Large |z| saturates and gradients vanish.",
    "tanh": "Squashes z into (−1, 1) and is zero-centred, which often trains better than sigmoid, but still saturates for large |z|.",
    "relu": "Keeps positive inputs and zeroes negatives. Cheap and avoids saturation for z > 0, but neurons stuck at z ≤ 0 stop learning ('dead ReLU').",
    "leaky_relu": "Like ReLU for z > 0, but negative inputs leak a small slope (0.01·z) so neurons can recover from the dead region.",
    "elu": "Positive part is linear; negatives saturate smoothly at −α, pushing mean activations toward zero while keeping a gradient for z < 0.",
    "gelu": "Smooth, probabilistic gating: z·Φ(z). Used in transformers; near-linear for large positive z and smoothly near zero for negative z.",
    "softmax": "Turns a logit vector into probabilities that sum to 1 across the output neurons. Each output depends on ALL logits, not just its own z.",
}
DERIVATIVE_FORMULAS = {
    "linear": "f′(z) = 1",
    "sigmoid": "f′(z) = a·(1 − a)",
    "tanh": "f′(z) = 1 − a²",
    "relu": "f′(z) = 1 if z > 0 else 0",
    "leaky_relu": "f′(z) = 1 if z > 0 else 0.01",
    "elu": "f′(z) = 1 if z > 0 else a + α  (= α·e^z)",
    "gelu": "f′(z) = Φ(z) + z·φ(z),  φ = standard-normal PDF",
    "softmax": "∂a_i/∂z_j = a_i·(δ_ij − a_j)  (full Jacobian, not elementwise)",
}

INITIALIZATIONS = ["xavier", "he", "random", "zero"]
INIT_LABELS = {
    "xavier": "Xavier / Glorot", "he": "He", "random": "Random (N(0, 0.5²))", "zero": "Zero",
}
LOSS_NAMES = ["cce", "bce", "mse"]
LOSS_LABELS = {
    "cce": "Categorical Cross-Entropy", "bce": "Binary Cross-Entropy", "mse": "Mean Squared Error",
}
LOSS_FORMULAS = {
    "cce": "L = −Σ_i y_i·log(a_i)",
    "bce": "L = −mean( y·log(a) + (1−y)·log(1−a) )",
    "mse": "L = mean( (a − y)² )",
}


# --------------------------------------------------------------------------
# Activations
# --------------------------------------------------------------------------

def _phi(z):
    """Standard-normal CDF via erf (vectorised through math.erf on arrays)."""
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def _phi_pdf(z):
    z = np.asarray(z, dtype=float)
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def softmax(z):
    """Numerically stable softmax over the whole vector."""
    z = np.asarray(z, dtype=float)
    m = float(np.max(z)) if z.size else 0.0
    e = np.exp(z - m)
    return e / e.sum()


def apply_activation(z, name: str):
    z = np.asarray(z, dtype=float)
    if name == "linear":
        return z.copy()
    if name == "sigmoid":
        return sigmoid(z)
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "leaky_relu":
        return np.where(z > 0, z, LEAKY_ALPHA * z)
    if name == "elu":
        return np.where(z > 0, z, ELU_ALPHA * (np.exp(np.clip(z, -30, 30)) - 1.0))
    if name == "gelu":
        return z * _phi(z)
    if name == "softmax":
        return softmax(z)
    raise ValueError(f"Unknown activation {name!r}")


def activation_derivative(z, a, name: str):
    """Elementwise f′(z). Returns None for softmax (needs the Jacobian)."""
    z = np.asarray(z, dtype=float)
    a = np.asarray(a, dtype=float)
    if name == "linear":
        return np.ones_like(z)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a * a
    if name == "relu":
        return np.where(z > 0, 1.0, 0.0)
    if name == "leaky_relu":
        return np.where(z > 0, 1.0, LEAKY_ALPHA)
    if name == "elu":
        return np.where(z > 0, 1.0, a + ELU_ALPHA)
    if name == "gelu":
        return _phi(z) + z * _phi_pdf(z)
    if name == "softmax":
        return None
    raise ValueError(f"Unknown activation {name!r}")


def activation_jvp(z, a, name: str, dL_da):
    """Return dL/dz given dL/da, using the full Jacobian for softmax."""
    dL_da = np.asarray(dL_da, dtype=float)
    if name == "softmax":
        a = np.asarray(a, dtype=float)
        return a * (dL_da - float(np.dot(dL_da, a)))
    deriv = activation_derivative(z, a, name)
    return dL_da * deriv


def activation_curve(name: str, n: int = 161, lo: float = -6.0, hi: float = 6.0):
    z = np.linspace(lo, hi, n)
    if name == "softmax":
        # A single-neuron softmax is degenerate; show the 2-logit case
        # softmax([z, 0])[0] so the curve is still mathematically meaningful.
        a = np.array([float(softmax(np.array([v, 0.0]))[0]) for v in z])
        d = a * (1.0 - a)
        return z, a, d
    a = apply_activation(z, name)
    return z, a, activation_derivative(z, a, name)


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------

def loss_value(a, y, loss_name: str) -> float:
    a = np.asarray(a, dtype=float)
    y = np.asarray(y, dtype=float)
    if loss_name == "bce":
        ac = np.clip(a, EPS, 1 - EPS)
        return float(-np.mean(y * np.log(ac) + (1 - y) * np.log(1 - ac)))
    if loss_name == "cce":
        ac = np.clip(a, EPS, 1.0)
        return float(-np.sum(y * np.log(ac)))
    if loss_name == "mse":
        return float(np.mean((a - y) ** 2))
    raise ValueError(f"Unknown loss {loss_name!r}")


def loss_grad_a(a, y, loss_name: str) -> np.ndarray:
    """dL/da for one sample under the definitions in the module docstring."""
    a = np.asarray(a, dtype=float)
    y = np.asarray(y, dtype=float)
    if loss_name == "bce":
        ac = np.clip(a, EPS, 1 - EPS)
        # Derivative of the *clipped* loss: exactly zero where clipping is active,
        # so analytic gradients match numerical gradients of loss_value everywhere.
        inside = ((a > EPS) & (a < 1 - EPS)).astype(float)
        return inside * (ac - y) / (ac * (1 - ac)) / max(1, len(a))
    if loss_name == "cce":
        ac = np.clip(a, EPS, 1.0)
        inside = ((a > EPS) & (a < 1.0)).astype(float)
        return inside * (-y / ac)
    if loss_name == "mse":
        return 2.0 * (a - y) / max(1, len(a))
    raise ValueError(f"Unknown loss {loss_name!r}")


def to_one_hot(labels, n_classes: int) -> np.ndarray:
    labels = np.asarray(labels).astype(int).ravel()
    out = np.zeros((len(labels), int(n_classes)))
    out[np.arange(len(labels)), labels] = 1.0
    return out


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------

INIT_NOTES = {
    "xavier": "Uniform in ±sqrt(6/(fan_in+fan_out)): keeps activation variance roughly constant across layers.",
    "he": "Normal with std sqrt(2/fan_in): designed for ReLU-family activations.",
    "random": "Normal with std 0.5 regardless of fan-in: large layers can saturate or explode - compare with Xavier/He.",
    "zero": "All weights zero: every neuron in a layer is identical and receives identical gradients (symmetry never breaks). Biases are still learnable.",
}


class NeuralNetwork:
    """Fully-connected network with explicit W (out × in) and b per layer."""

    def __init__(self, input_size: int, hidden_sizes: Sequence[int],
                 hidden_activations: Sequence[str], output_size: int,
                 output_activation: str = "softmax", init: str = "xavier",
                 seed: int = 42):
        self.input_size = int(input_size)
        self.hidden_sizes = [int(s) for s in hidden_sizes]
        self.hidden_activations = list(hidden_activations)
        self.output_size = int(output_size)
        self.output_activation = output_activation
        self.init = init
        self.seed = int(seed)
        sizes = [self.input_size] + self.hidden_sizes + [self.output_size]
        if len(self.hidden_activations) != len(self.hidden_sizes):
            raise ValueError("Need exactly one activation per hidden layer.")
        for act in self.hidden_activations + [output_activation]:
            if act not in ACTIVATION_NAMES:
                raise ValueError(f"Unknown activation {act!r}")
        self.layer_sizes = sizes
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.reinitialize(init=init, seed=seed)

    # -- construction ------------------------------------------------------
    def signature(self) -> tuple:
        return (self.input_size, tuple(self.hidden_sizes), tuple(self.hidden_activations),
                self.output_size, self.output_activation)

    def reinitialize(self, init: Optional[str] = None, seed: Optional[int] = None) -> None:
        init = self.init if init is None else init
        seed = self.seed if seed is None else int(seed)
        self.init, self.seed = init, seed
        rng = np.random.default_rng(seed)
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            if init == "zero":
                W = np.zeros((fan_out, fan_in))
            elif init == "xavier":
                lim = math.sqrt(6.0 / (fan_in + fan_out))
                W = rng.uniform(-lim, lim, size=(fan_out, fan_in))
            elif init == "he":
                W = rng.standard_normal((fan_out, fan_in)) * math.sqrt(2.0 / fan_in)
            elif init == "random":
                W = rng.standard_normal((fan_out, fan_in)) * 0.5
            else:
                raise ValueError(f"Unknown initialization {init!r}")
            self.weights.append(np.asarray(W, dtype=float))
            self.biases.append(np.zeros(fan_out, dtype=float))

    def randomize(self, seed: Optional[int] = None) -> None:
        """Re-draw weights with the current init method (zero stays zero-sized)."""
        use = "xavier" if self.init == "zero" else self.init
        self.reinitialize(init=use, seed=self.seed + 1 if seed is None else seed)

    def clone(self) -> "NeuralNetwork":
        net = NeuralNetwork.__new__(NeuralNetwork)
        net.input_size = self.input_size
        net.hidden_sizes = list(self.hidden_sizes)
        net.hidden_activations = list(self.hidden_activations)
        net.output_size = self.output_size
        net.output_activation = self.output_activation
        net.init = self.init
        net.seed = self.seed
        net.layer_sizes = list(self.layer_sizes)
        net.weights = [w.copy() for w in self.weights]
        net.biases = [b.copy() for b in self.biases]
        return net

    @property
    def n_layers(self) -> int:
        return len(self.weights)

    def layer_name(self, idx: int) -> str:
        if idx < len(self.hidden_sizes):
            return f"Hidden {idx + 1}"
        return "Output"

    def layer_activation(self, idx: int) -> str:
        return self.hidden_activations[idx] if idx < len(self.hidden_sizes) else self.output_activation

    def n_parameters(self) -> int:
        return int(sum(w.size + b.size for w, b in zip(self.weights, self.biases)))

    def all_parameters(self) -> list[np.ndarray]:
        out = []
        for w, b in zip(self.weights, self.biases):
            out += [w, b]
        return out

    def set_layer_params(self, idx: int, W, b) -> None:
        W = np.asarray(W, dtype=float)
        b = np.asarray(b, dtype=float).ravel()
        exp = (self.layer_sizes[idx + 1], self.layer_sizes[idx])
        if W.shape != exp or b.shape != (exp[0],):
            raise ValueError(f"Layer {idx + 1}: expected W {exp}, b ({exp[0]},), got {W.shape}, {b.shape}")
        if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))):
            raise ValueError("Weights and biases must be finite numbers.")
        self.weights[idx] = W.copy()
        self.biases[idx] = b.copy()

    # -- forward ------------------------------------------------------------
    def forward(self, x) -> dict:
        """Full forward pass for one observation. Returns a trace dict."""
        a_prev = np.asarray(x, dtype=float).ravel()
        if a_prev.size != self.input_size:
            raise ValueError(f"Expected {self.input_size} inputs, got {a_prev.size}")
        layers = []
        for li, (W, b) in enumerate(zip(self.weights, self.biases)):
            act = self.layer_activation(li)
            z = W @ a_prev + b
            a = apply_activation(z, act)
            layers.append({
                "layer": li, "name": self.layer_name(li), "activation": act,
                "a_prev": a_prev.copy(), "W": W, "b": b.copy(), "z": z, "a": a,
            })
            a_prev = a
        return {"input": np.asarray(x, dtype=float).ravel().copy(), "layers": layers, "output": a_prev}

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        single = X.ndim == 1
        if single:
            X = X.reshape(1, -1)
        h = X
        for li, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ W.T + b
            if self.layer_activation(li) == "softmax":
                m = z.max(axis=1, keepdims=True)
                e = np.exp(z - m)
                h = e / e.sum(axis=1, keepdims=True)
            else:
                h = apply_activation(z, self.layer_activation(li))
        return h[0] if single else h

    # -- backward -----------------------------------------------------------
    def backward(self, x, y, loss_name: str = "cce") -> dict:
        """Gradients and every intermediate derivative for one sample."""
        y = np.asarray(y, dtype=float).ravel()
        if y.size != self.output_size:
            raise ValueError(f"Expected target of size {self.output_size}, got {y.size}")
        trace = self.forward(x)
        a_out = trace["output"]
        loss = loss_value(a_out, y, loss_name)
        dL_da = loss_grad_a(a_out, y, loss_name)

        grad_W: list[Optional[np.ndarray]] = [None] * self.n_layers
        grad_b: list[Optional[np.ndarray]] = [None] * self.n_layers
        dL_dz_list: list[Optional[np.ndarray]] = [None] * self.n_layers
        dL_da_list: list[Optional[np.ndarray]] = [None] * self.n_layers

        delta = None
        for li in reversed(range(self.n_layers)):
            layer = trace["layers"][li]
            if li == self.n_layers - 1:
                cur_dL_da = dL_da
            else:
                cur_dL_da = self.weights[li + 1].T @ delta
            dL_da_list[li] = cur_dL_da
            delta = activation_jvp(layer["z"], layer["a"], layer["activation"], cur_dL_da)
            dL_dz_list[li] = delta
            grad_W[li] = np.outer(delta, layer["a_prev"])
            grad_b[li] = delta.copy()
        return {
            "loss": loss, "prediction": a_out, "target": y,
            "trace": trace, "grad_W": grad_W, "grad_b": grad_b,
            "dL_da": dL_da_list, "dL_dz": dL_dz_list,
            "grad_norm": float(math.sqrt(sum(float(np.sum(g * g)) for g in grad_W + grad_b))),
        }

    def apply_gradients(self, grad_W, grad_b, lr: float) -> dict:
        """One gradient-descent step; returns max/mean |Δ| per parameter set."""
        deltas = []
        for li in range(self.n_layers):
            dW = -float(lr) * np.asarray(grad_W[li], dtype=float)
            db = -float(lr) * np.asarray(grad_b[li], dtype=float)
            self.weights[li] = self.weights[li] + dW
            self.biases[li] = self.biases[li] + db
            deltas.append((float(np.max(np.abs(dW))) if dW.size else 0.0,
                           float(np.max(np.abs(db))) if db.size else 0.0))
        return {"per_layer_max_abs_delta": deltas}

    def batch_gradients(self, X, Y, loss_name: str) -> dict:
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if X.ndim == 1:
            X, Y = X.reshape(1, -1), Y.reshape(1, -1)
        n = len(X)
        gW = [np.zeros_like(w) for w in self.weights]
        gb = [np.zeros_like(b) for b in self.biases]
        total_loss = 0.0
        for xi, yi in zip(X, Y):
            r = self.backward(xi, yi, loss_name)
            total_loss += r["loss"]
            for li in range(self.n_layers):
                gW[li] += r["grad_W"][li]
                gb[li] += r["grad_b"][li]
        return {"grad_W": [g / n for g in gW], "grad_b": [g / n for g in gb],
                "loss": total_loss / max(1, n)}

    # -- training -----------------------------------------------------------
    def accuracy(self, X, Y, loss_name: str) -> Optional[float]:
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        P = self.predict(X)
        if loss_name == "mse":
            return None
        if loss_name == "bce" or P.shape[1] == 1:
            return float(np.mean((P >= 0.5).astype(float).ravel() == (Y >= 0.5).astype(float).ravel()))
        return float(np.mean(np.argmax(P, axis=1) == np.argmax(Y, axis=1)))

    def train_epoch(self, X, Y, lr: float, batch_size: int, loss_name: str,
                    rng: np.random.Generator) -> dict:
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        n = len(X)
        bs = int(np.clip(int(batch_size), 1, max(1, n)))
        before = [p.copy() for p in self.all_parameters()]
        order = rng.permutation(n)
        for s in range(0, n, bs):
            idx = order[s:s + bs]
            g = self.batch_gradients(X[idx], Y[idx], loss_name)
            self.apply_gradients(g["grad_W"], g["grad_b"], lr)
        after = self.all_parameters()
        change = float(math.sqrt(sum(float(np.sum((a - b) ** 2)) for a, b in zip(after, before))))
        total_loss = float(np.mean([loss_value(p, y, loss_name) for p, y in zip(self.predict(X), Y)]))
        return {"loss": total_loss, "accuracy": self.accuracy(X, Y, loss_name),
                "weight_change_norm": change}

    def gradient_check(self, x, y, loss_name: str, eps: float = 1e-5) -> dict:
        """Central-difference check of every analytic gradient (one sample)."""
        res = self.backward(x, y, loss_name)
        max_abs, max_rel, worst = 0.0, 0.0, ""
        for li in range(self.n_layers):
            for kind, arr, grad in (("W", self.weights[li], res["grad_W"][li]),
                                    ("b", self.biases[li], res["grad_b"][li])):
                it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
                while not it.finished:
                    idx = it.multi_index
                    orig = float(arr[idx])
                    arr[idx] = orig + eps
                    lp = loss_value(self.forward(x)["output"], y, loss_name)
                    arr[idx] = orig - eps
                    lm = loss_value(self.forward(x)["output"], y, loss_name)
                    arr[idx] = orig
                    numeric = (lp - lm) / (2 * eps)
                    analytic = float(grad[idx])
                    ae = abs(analytic - numeric)
                    re = ae / max(1e-8, abs(analytic) + abs(numeric))
                    if ae > max_abs:
                        max_abs, worst = ae, f"layer {li + 1} {kind}{idx}: analytic={analytic:.6g}, numeric={numeric:.6g}"
                    max_rel = max(max_rel, re)
                    it.iternext()
        return {"max_abs_error": float(max_abs), "max_rel_error": float(max_rel),
                "worst": worst, "loss": res["loss"],
                "passed": bool(max_abs < 1e-4)}


# --------------------------------------------------------------------------
# Breakdowns & preset data
# --------------------------------------------------------------------------

def neuron_terms(net: NeuralNetwork, trace: dict, layer_idx: int, neuron_idx: int) -> dict:
    """Structured arithmetic for one neuron: inputs, weights, products, bias."""
    layer = trace["layers"][layer_idx]
    a_prev, W, b = layer["a_prev"], layer["W"], layer["b"]
    products = a_prev * W[neuron_idx]
    return {
        "layer": layer_idx, "name": layer["name"], "neuron": int(neuron_idx),
        "activation": layer["activation"], "inputs": a_prev.copy(),
        "weights": W[neuron_idx].copy(), "products": products,
        "bias": float(b[neuron_idx]), "z": float(layer["z"][neuron_idx]),
        "a": float(layer["a"][neuron_idx]),
    }


def softmax_terms(z) -> dict:
    z = np.asarray(z, dtype=float)
    m = float(np.max(z)) if z.size else 0.0
    shifted = z - m
    exps = np.exp(shifted)
    denom = float(exps.sum())
    return {"z": z, "max": m, "shifted": shifted, "exp": exps, "denominator": denom,
            "probs": exps / denom}


def _preset_logic(X, y):
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float).reshape(-1, 1)


def preset_datasets():
    """Deterministic small datasets. Returns {name: dict(X, Y, task, ...)}."""
    logic_X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    out = {}
    X, y = _preset_logic(logic_X, [0, 0, 0, 1]); out["AND gate"] = {"X": X, "Y": y, "task": "bce", "output_size": 1, "output_activation": "sigmoid", "description": "AND: output 1 only when both inputs are 1."}
    X, y = _preset_logic(logic_X, [0, 1, 1, 1]); out["OR gate"] = {"X": X, "Y": y, "task": "bce", "output_size": 1, "output_activation": "sigmoid", "description": "OR: output 1 when at least one input is 1."}
    X, y = _preset_logic(logic_X, [0, 1, 1, 0]); out["XOR gate"] = {"X": X, "Y": y, "task": "bce", "output_size": 1, "output_activation": "sigmoid", "description": "XOR needs a hidden layer: no single straight line separates the classes."}

    rng = np.random.default_rng(7)
    n = 24
    Xb = np.vstack([rng.normal([-1.2, -1.2], 0.55, size=(n, 2)),
                    rng.normal([1.2, 1.2], 0.55, size=(n, 2))])
    yb = np.array([0] * n + [1] * n, dtype=float).reshape(-1, 1)
    out["Binary classification (2D clusters)"] = {
        "X": Xb, "Y": yb, "task": "bce", "output_size": 1, "output_activation": "sigmoid",
        "description": "Two Gaussian clusters in 2D; one sigmoid output neuron."}

    centers = [(-1.6, -1.2), (1.5, -1.0), (0.0, 1.6)]
    Xm = np.vstack([rng.normal(c, 0.5, size=(18, 2)) for c in centers])
    ym = to_one_hot(np.repeat([0, 1, 2], 18), 3)
    out["Multiclass classification (3 clusters)"] = {
        "X": Xm, "Y": ym, "task": "cce", "output_size": 3, "output_activation": "softmax",
        "description": "Three clusters in 2D; softmax over 3 outputs with categorical cross-entropy."}
    return out


def forward_step_list(net: NeuralNetwork):
    """Ordered (layer, neuron) steps for the step-by-step forward walk."""
    steps = []
    for li in range(net.n_layers):
        for ni in range(net.layer_sizes[li + 1]):
            steps.append((li, ni))
    return steps
