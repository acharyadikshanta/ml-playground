"""PyTorch Multilayer Perceptron wrapped with a scikit-learn-like API.

The wrapper exposes ``fit`` / ``predict`` / ``predict_proba`` so the MLP page can
reuse the shared :class:`utils.studio.Predictor` / ``fit_model`` plumbing and the
2D/3D Visualization Studio.  Training uses real mini-batch gradient descent on
the cross-entropy loss in PyTorch, records the per-epoch loss/accuracy history
(evaluated on a validation fold carved out of the training data) and keeps the
trained weights so layer-by-layer forward passes and gradients can be inspected.
"""

from __future__ import annotations

import os
import time
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

# Tiny networks train faster single-threaded; avoids thread-pool overhead in the app process.
try:
    torch.set_num_threads(1)
except Exception:  # pragma: no cover
    pass

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "elu": nn.ELU,
}


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Fully-connected MLP for classification trained with PyTorch."""

    def __init__(self, hidden=(32, 16), activations=("relu", "relu"), dropout=(0.0, 0.0),
                 lr: float = 0.01, epochs: int = 150, batch_size: int = 32,
                 optimizer: str = "Adam", weight_decay: float = 0.0, random_state: int = 42,
                 validation_fraction: float = 0.15):
        # Store constructor arguments unchanged (no type conversion here) so that
        # scikit-learn's clone()/get_params() round-trip validates.
        self.hidden = hidden
        self.activations = activations
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.weight_decay = weight_decay
        self.random_state = random_state
        self.validation_fraction = validation_fraction

    # -- sklearn compatibility ------------------------------------------------
    def get_params(self, deep: bool = True) -> dict:
        return {
            "hidden": self.hidden, "activations": self.activations,
            "dropout": self.dropout, "lr": self.lr, "epochs": self.epochs,
            "batch_size": self.batch_size, "optimizer": self.optimizer,
            "weight_decay": self.weight_decay, "random_state": self.random_state,
            "validation_fraction": self.validation_fraction,
        }

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    # -- network -------------------------------------------------------------
    def _build(self, input_dim: int, n_classes: int) -> None:
        blocks = []
        prev = input_dim
        for units, act, drop in zip(self.hidden, self.activations, self.dropout):
            layers = [nn.Linear(prev, int(units))]
            act_cls = _ACTIVATIONS.get(str(act), nn.ReLU)
            layers.append(act_cls())
            if drop and float(drop) > 0:
                layers.append(nn.Dropout(float(drop)))
            blocks.append(nn.Sequential(*layers))
            prev = int(units)
        self.hidden_ = nn.ModuleList(blocks)
        self.out_ = nn.Linear(prev, n_classes)
        self.input_dim_ = input_dim
        self.n_classes_ = n_classes

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for block in self.hidden_:
            h = block(h)
        return self.out_(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward(x)

    def train(self, mode: bool = True):
        """Switch dropout on/off for the sub-modules (this wrapper is not an nn.Module)."""
        if hasattr(self, "hidden_"):
            self.hidden_.train(bool(mode))
            self.out_.train(bool(mode))
        return self

    def eval(self):
        return self.train(False)

    def _make_optimizer(self):
        params = list(self.parameters())
        name = self.optimizer.lower()
        if name == "sgd":
            return torch.optim.SGD(params, lr=self.lr, weight_decay=self.weight_decay)
        if name in ("momentum", "sgd_momentum", "sgd+momentum"):
            return torch.optim.SGD(params, lr=self.lr, momentum=0.9, weight_decay=self.weight_decay)
        if name == "rmsprop":
            return torch.optim.RMSprop(params, lr=self.lr, weight_decay=self.weight_decay)
        return torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)

    def parameters(self):
        for p in self.hidden_.parameters():
            yield p
        yield from self.out_.parameters()

    def named_parameters(self):
        for name, p in self.hidden_.named_parameters():
            yield f"hidden.{name}", p
        for name, p in self.out_.named_parameters():
            yield f"out.{name}", p

    def zero_grad(self, set_to_none: bool = True):
        self.hidden_.zero_grad(set_to_none=set_to_none)
        self.out_.zero_grad(set_to_none=set_to_none)

    # -- training -------------------------------------------------------------
    def _train_loop(self, X_t: torch.Tensor, y_t: torch.Tensor, X_val: Optional[torch.Tensor],
                    y_val: Optional[torch.Tensor], record: bool) -> dict:
        hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        criterion = nn.CrossEntropyLoss()
        opt = self._make_optimizer()
        n = len(X_t)
        bs = n if self.batch_size in (0, None) or self.batch_size >= n else int(self.batch_size)
        gen = torch.Generator().manual_seed(self.random_state)
        for epoch in range(self.epochs):
            self.train()
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, bs):
                idx = perm[start:start + bs]
                xb, yb = X_t[idx], y_t[idx]
                opt.zero_grad()
                logits = self._forward(xb)
                loss = criterion(logits, yb)
                loss.backward()
                opt.step()
            if record:
                self.eval()
                with torch.no_grad():
                    tr_logits = self._forward(X_t)
                    hist["train_loss"].append(float(criterion(tr_logits, y_t).item()))
                    hist["train_acc"].append(float((tr_logits.argmax(1) == y_t).float().mean().item()))
                    if X_val is not None and len(X_val):
                        va_logits = self._forward(X_val)
                        hist["val_loss"].append(float(criterion(va_logits, y_val).item()))
                        hist["val_acc"].append(float((va_logits.argmax(1) == y_val).float().mean().item()))
        return hist

    def fit(self, X, y):
        from sklearn.model_selection import train_test_split
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.int64).ravel()
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        # map labels to 0..K-1 (the state manager already encodes to 0..K-1)
        if not np.array_equal(self.classes_, np.arange(n_classes)):
            y = np.searchsorted(self.classes_, y).astype(np.int64)
            self.classes_ = np.arange(n_classes)
        self.input_dim_ = X.shape[1]
        t0 = time.perf_counter()

        X_fit, X_val, y_fit, y_val = X, None, y, None
        if self.validation_fraction and self.validation_fraction > 0 and len(X) >= 20 and n_classes >= 2:
            counts = np.bincount(y, minlength=n_classes)
            strat = y if counts.min() >= 2 else None
            try:
                X_fit, X_val, y_fit, y_val = train_test_split(
                    X, y, test_size=self.validation_fraction, random_state=self.random_state, stratify=strat)
            except Exception:
                X_fit, X_val, y_fit, y_val = X, None, y, None

        # 1) Training run with a validation fold -> honest loss/accuracy curves
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        self._build(self.input_dim_, n_classes)
        if X_val is not None:
            hist = self._train_loop(torch.from_numpy(X_fit), torch.from_numpy(y_fit),
                                    torch.from_numpy(X_val), torch.from_numpy(y_val), record=True)
        else:
            hist = self._train_loop(torch.from_numpy(X_fit), torch.from_numpy(y_fit), None, None, record=True)
            hist["val_loss"], hist["val_acc"] = [], []

        # 2) Final model on the full training split, same epochs / seed
        torch.manual_seed(self.random_state)
        self._build(self.input_dim_, n_classes)
        self._train_loop(torch.from_numpy(X), torch.from_numpy(y), None, None, record=False)

        self.history_ = hist
        self.fit_time_ = time.perf_counter() - t0
        self.eval()
        return self

    # -- inference ------------------------------------------------------------
    def _logits(self, X) -> torch.Tensor:
        arr = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            self.eval()
            return self._forward(torch.from_numpy(arr))

    def predict_proba(self, X) -> np.ndarray:
        logits = self._logits(X)
        return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, X) -> np.ndarray:
        logits = self._logits(X)
        return logits.argmax(dim=1).cpu().numpy().astype(int)

    def decision_function(self, X) -> np.ndarray:
        logits = self._logits(X).cpu().numpy()
        if logits.shape[1] == 2:
            return logits[:, 1] - logits[:, 0]
        return logits

    # -- introspection ----------------------------------------------------------
    def architecture(self) -> list[dict]:
        """Layer-by-layer description with parameter counts."""
        out = []
        prev = self.input_dim_
        for i, block in enumerate(self.hidden_):
            lin = block[0]
            out.append({
                "name": f"Hidden {i + 1}", "in": prev, "out": int(lin.out_features),
                "activation": self.activations[i], "dropout": self.dropout[i],
                "weights": lin.weight.detach().cpu().numpy().copy(),
                "bias": lin.bias.detach().cpu().numpy().copy(),
            })
            prev = int(lin.out_features)
        out.append({
            "name": "Output", "in": prev, "out": int(self.out_.out_features),
            "activation": "softmax (via CrossEntropyLoss)", "dropout": 0.0,
            "weights": self.out_.weight.detach().cpu().numpy().copy(),
            "bias": self.out_.bias.detach().cpu().numpy().copy(),
        })
        return out

    def forward_trace(self, x_row: np.ndarray) -> list[dict]:
        """Run one observation through the network, returning every layer's values."""
        self.eval()
        trace = []
        with torch.no_grad():
            h = torch.from_numpy(np.asarray(x_row, dtype=np.float32).reshape(1, -1))
            for i, block in enumerate(self.hidden_):
                lin = block[0]
                z = lin(h)
                a = block[1](z)
                trace.append({"name": f"Hidden {i + 1}", "z": z[0].cpu().numpy(), "a": a[0].cpu().numpy(),
                              "activation": self.activations[i]})
                h = a
            logits = self.out_(h)
            p = torch.softmax(logits, dim=1)
            trace.append({"name": "Output", "z": logits[0].cpu().numpy(), "a": p[0].cpu().numpy(),
                          "activation": "softmax"})
        return trace

    def sample_gradients(self, x_row: np.ndarray, y_label: int) -> dict:
        """Loss and per-layer gradient norms for a single observation (real autograd)."""
        self.eval()
        self.zero_grad(set_to_none=True)
        x = torch.from_numpy(np.asarray(x_row, dtype=np.float32).reshape(1, -1))
        y = torch.tensor([int(y_label)], dtype=torch.long)
        logits = self._forward(x)
        loss = nn.CrossEntropyLoss()(logits, y)
        loss.backward()
        grads = []
        for i, block in enumerate(self.hidden_):
            lin = block[0]
            grads.append({"name": f"Hidden {i + 1}",
                          "grad_w_norm": float(lin.weight.grad.norm().item()),
                          "grad_b_norm": float(lin.bias.grad.norm().item()),
                          "grad_w": lin.weight.grad.detach().cpu().numpy().copy()})
        grads.append({"name": "Output", "grad_w_norm": float(self.out_.weight.grad.norm().item()),
                      "grad_b_norm": float(self.out_.bias.grad.norm().item()),
                      "grad_w": self.out_.weight.grad.detach().cpu().numpy().copy()})
        self.zero_grad(set_to_none=True)
        return {"loss": float(loss.item()), "grads": grads, "probs": torch.softmax(logits, dim=1)[0].detach().cpu().numpy()}


class TorchMLPRegressor(RegressorMixin, TorchMLPClassifier):
    """Fully-connected MLP for regression trained with PyTorch (MSE loss, one output unit)."""

    predict_proba = None
    decision_function = None

    def _build(self, input_dim: int, n_outputs: int = 1) -> None:
        blocks = []
        prev = input_dim
        for units, act, drop in zip(self.hidden, self.activations, self.dropout):
            layers = [nn.Linear(prev, int(units))]
            layers.append(_ACTIVATIONS.get(str(act), nn.ReLU)())
            if drop and float(drop) > 0:
                layers.append(nn.Dropout(float(drop)))
            blocks.append(nn.Sequential(*layers))
            prev = int(units)
        self.hidden_ = nn.ModuleList(blocks)
        self.out_ = nn.Linear(prev, 1)
        self.input_dim_ = input_dim
        self.n_outputs_ = 1

    def _train_loop(self, X_t, y_t, X_val, y_val, record: bool) -> dict:
        hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        criterion = nn.MSELoss()
        opt = self._make_optimizer()
        n = len(X_t)
        bs = n if self.batch_size in (0, None) or self.batch_size >= n else int(self.batch_size)
        gen = torch.Generator().manual_seed(self.random_state)
        for _epoch in range(self.epochs):
            self.train()
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, bs):
                idx = perm[start:start + bs]
                xb, yb = X_t[idx], y_t[idx]
                opt.zero_grad()
                pred = self._forward(xb).squeeze(1)
                loss = criterion(pred, yb)
                loss.backward()
                opt.step()
            if record:
                self.eval()
                with torch.no_grad():
                    hist["train_loss"].append(float(criterion(self._forward(X_t).squeeze(1), y_t).item()))
                    if X_val is not None and len(X_val):
                        hist["val_loss"].append(float(criterion(self._forward(X_val).squeeze(1), y_val).item()))
        return hist

    def fit(self, X, y):
        from sklearn.model_selection import train_test_split
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        self.input_dim_ = X.shape[1]
        t0 = time.perf_counter()
        # Standardise the target so the MSE gradient is well scaled; predictions
        # are mapped back to the original target units in ``predict``.
        self.y_mean_ = float(np.mean(y))
        self.y_std_ = float(np.std(y)) or 1.0
        y = ((y - self.y_mean_) / self.y_std_).astype(np.float32)
        X_fit, X_val, y_fit, y_val = X, None, y, None
        if self.validation_fraction and self.validation_fraction > 0 and len(X) >= 20:
            X_fit, X_val, y_fit, y_val = train_test_split(
                X, y, test_size=self.validation_fraction, random_state=self.random_state)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        self._build(self.input_dim_, 1)
        hist = None
        if X_val is not None:
            hist = self._train_loop(torch.from_numpy(X_fit), torch.from_numpy(y_fit),
                                    torch.from_numpy(X_val), torch.from_numpy(y_val), record=True)
        torch.manual_seed(self.random_state)
        self._build(self.input_dim_, 1)
        self._train_loop(torch.from_numpy(X), torch.from_numpy(y), None, None, record=False)
        self.history_ = hist or {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        self.fit_time_ = time.perf_counter() - t0
        self.eval()
        return self

    def predict(self, X) -> np.ndarray:
        logits = self._logits(X)
        return (logits.cpu().numpy().ravel().astype(float) * self.y_std_) + self.y_mean_
