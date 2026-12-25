"""Manual (from-scratch) Linear Regression implementation using NumPy.

Provides a simple Ordinary Least Squares linear regression with an optional
intercept, used to compare against Scikit-learn's implementation on the
Linear Regression page.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class ManualLinearRegression:
    """Ordinary Least Squares Linear Regression implemented from scratch.

    Solves the normal equations: theta = (X^T X)^{-1} X^T y
    """

    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[float] = None
        self._X_mean: Optional[np.ndarray] = None
        self._y_mean: Optional[float] = None

    def _prepare_X(self, X: np.ndarray) -> np.ndarray:
        if self.fit_intercept:
            ones = np.ones((X.shape[0], 1))
            return np.hstack([ones, X])
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ManualLinearRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        if self.fit_intercept:
            self._X_mean = X.mean(axis=0)
            self._y_mean = float(y.mean())
            Xc = X - self._X_mean
            yc = y - self._y_mean
            Xc = self._prepare_X(Xc)
        else:
            Xc = self._prepare_X(X)
            yc = y

        # Normal equations with a small ridge for numerical stability.
        XtX = Xc.T @ Xc
        XtX = XtX + 1e-10 * np.eye(XtX.shape[0])
        Xty = Xc.T @ yc
        theta = np.linalg.solve(XtX, Xty)

        if self.fit_intercept:
            self.intercept_ = float(theta[0])
            self.coef_ = theta[1:]
            # Convert from centered to un-centered parameters.
            self.intercept_ = self._y_mean - float(self._X_mean @ self.coef_)
        else:
            self.intercept_ = 0.0
            self.coef_ = theta

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.coef_ is None:
            raise ValueError("Model has not been fitted yet.")
        return X @ self.coef_ + (self.intercept_ or 0.0)

    def mse(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        return float(np.mean((y_pred - y) ** 2))

    def r2_score(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot == 0:
            return 0.0
        return 1.0 - ss_res / ss_tot

    def get_params(self) -> Tuple[Optional[np.ndarray], Optional[float]]:
        return self.coef_, self.intercept_
