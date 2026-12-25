"""Manual Gradient Descent implementations for simple linear regression.

Implements Batch, Stochastic, and Mini-Batch Gradient Descent from scratch
using NumPy. Each optimizer records the full parameter trajectory so the
Gradient Descent Playground page can animate the optimization visually.

The cost function for simple linear regression is:

    J(w, b) = (1 / (2 * m)) * sum((w * x_i + b - y_i) ** 2)

with gradients:

    dJ/dw = (1 / m) * sum((w * x_i + b - y_i) * x_i)
    dJ/db = (1 / m) * sum((w * x_i + b - y_i))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import numpy as np


@dataclass
class GDResult:
    """Result of a gradient descent run."""
    w: float
    b: float
    cost_history: list = field(default_factory=list)
    w_history: list = field(default_factory=list)
    b_history: list = field(default_factory=list)
    gradient_history: list = field(default_factory=list)
    # Gradient aligned with ``cost_history``: ``epoch_gradients[k]`` is the
    # gradient used in the update that produced state ``k + 1``.  For Batch GD
    # this equals ``gradient_history``; for SGD / Mini-Batch it is the last
    # mini-batch gradient used during that epoch.
    epoch_gradients: list = field(default_factory=list)
    n_iterations: int = 0
    n_updates: int = 0
    converged: bool = False


def compute_cost(w: float, b: float, X: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error cost (with the 1/(2m) factor)."""
    m = X.shape[0]
    y_pred = w * X + b
    return float(np.sum((y_pred - y) ** 2) / (2.0 * m))


def compute_gradients(w: float, b: float, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Gradients of the cost w.r.t. w and b."""
    m = X.shape[0]
    y_pred = w * X + b
    error = y_pred - y
    dw = float(np.sum(error * X) / m)
    db = float(np.sum(error) / m)
    return dw, db


def predict(w: float, b: float, X: np.ndarray) -> np.ndarray:
    return w * X + b


# ---------------------------------------------------------------------------
# Batch Gradient Descent
# ---------------------------------------------------------------------------

def batch_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    w_init: float = 0.0,
    b_init: float = 0.0,
    learning_rate: float = 0.01,
    n_iterations: int = 1000,
    tol: float = 1e-7,
) -> GDResult:
    """Batch Gradient Descent: uses the full dataset for every gradient step."""
    w, b = w_init, b_init
    cost_history = [compute_cost(w, b, X, y)]
    w_history = [w]
    b_history = [b]
    gradient_history = []
    epoch_gradients = []
    converged = False
    steps_done = 0

    for i in range(n_iterations):
        dw, db = compute_gradients(w, b, X, y)
        gradient_history.append((dw, db))
        epoch_gradients.append((dw, db))
        w -= learning_rate * dw
        b -= learning_rate * db
        steps_done += 1
        cost = compute_cost(w, b, X, y)
        cost_history.append(cost)
        w_history.append(w)
        b_history.append(b)
        if not (np.isfinite(w) and np.isfinite(b) and np.isfinite(cost)):
            converged = False
            break
        if len(cost_history) > 1 and abs(cost_history[-2] - cost_history[-1]) < tol:
            converged = True
            break

    return GDResult(
        w=w, b=b, cost_history=cost_history, w_history=w_history,
        b_history=b_history, gradient_history=gradient_history,
        epoch_gradients=epoch_gradients,
        n_iterations=steps_done, n_updates=steps_done, converged=converged,
    )


# ---------------------------------------------------------------------------
# Stochastic Gradient Descent
# ---------------------------------------------------------------------------

def stochastic_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    w_init: float = 0.0,
    b_init: float = 0.0,
    learning_rate: float = 0.01,
    n_iterations: int = 1000,
    random_state: Optional[int] = None,
) -> GDResult:
    """Stochastic Gradient Descent: one sample per gradient step.

    n_iterations here refers to the number of passes (epochs) over the data.
    """
    if random_state is not None:
        np.random.seed(random_state)

    w, b = w_init, b_init
    m = X.shape[0]
    cost_history = [compute_cost(w, b, X, y)]
    w_history = [w]
    b_history = [b]
    gradient_history = []
    epoch_gradients = []

    n_updates = 0
    for epoch in range(n_iterations):
        indices = np.random.permutation(m)
        last = (0.0, 0.0)
        for idx in indices:
            xi = X[idx]
            yi = y[idx]
            y_pred = w * xi + b
            error = y_pred - yi
            dw = float(error * xi)
            db = float(error)
            gradient_history.append((dw, db))
            last = (dw, db)
            w -= learning_rate * dw
            b -= learning_rate * db
            n_updates += 1
        epoch_gradients.append(last)
        cost_history.append(compute_cost(w, b, X, y))
        w_history.append(w)
        b_history.append(b)
        if not (np.isfinite(w) and np.isfinite(b) and np.isfinite(cost_history[-1])):
            break

    return GDResult(
        w=w, b=b, cost_history=cost_history, w_history=w_history,
        b_history=b_history, gradient_history=gradient_history,
        epoch_gradients=epoch_gradients,
        n_iterations=n_updates, n_updates=n_updates, converged=False,
    )


# ---------------------------------------------------------------------------
# Mini-Batch Gradient Descent
# ---------------------------------------------------------------------------

def mini_batch_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    w_init: float = 0.0,
    b_init: float = 0.0,
    learning_rate: float = 0.01,
    n_iterations: int = 1000,
    batch_size: int = 32,
    random_state: Optional[int] = None,
) -> GDResult:
    """Mini-Batch Gradient Descent: small batches per gradient step."""
    if random_state is not None:
        np.random.seed(random_state)

    w, b = w_init, b_init
    m = X.shape[0]
    batch_size = max(1, min(batch_size, m))
    cost_history = [compute_cost(w, b, X, y)]
    w_history = [w]
    b_history = [b]
    gradient_history = []
    epoch_gradients = []

    n_updates = 0
    for epoch in range(n_iterations):
        indices = np.random.permutation(m)
        last = (0.0, 0.0)
        for start in range(0, m, batch_size):
            batch_idx = indices[start:start + batch_size]
            Xb = X[batch_idx]
            yb = y[batch_idx]
            y_pred = w * Xb + b
            error = y_pred - yb
            mb = Xb.shape[0]
            dw = float(np.sum(error * Xb) / mb)
            db = float(np.sum(error) / mb)
            gradient_history.append((dw, db))
            last = (dw, db)
            w -= learning_rate * dw
            b -= learning_rate * db
            n_updates += 1
        epoch_gradients.append(last)
        cost_history.append(compute_cost(w, b, X, y))
        w_history.append(w)
        b_history.append(b)
        if not (np.isfinite(w) and np.isfinite(b) and np.isfinite(cost_history[-1])):
            break

    return GDResult(
        w=w, b=b, cost_history=cost_history, w_history=w_history,
        b_history=b_history, gradient_history=gradient_history,
        epoch_gradients=epoch_gradients,
        n_iterations=n_updates, n_updates=n_updates, converged=False,
    )


# ---------------------------------------------------------------------------
# Learning-rate experiment helper
# ---------------------------------------------------------------------------

def run_learning_rate_experiments(
    X: np.ndarray,
    y: np.ndarray,
    learning_rates: list,
    w_init: float = 0.0,
    b_init: float = 0.0,
    n_iterations: int = 1000,
) -> dict:
    """Run Batch GD for several learning rates and return results keyed by lr."""
    results = {}
    for lr in learning_rates:
        results[lr] = batch_gradient_descent(
            X, y, w_init=w_init, b_init=b_init,
            learning_rate=lr, n_iterations=n_iterations,
        )
    return results
