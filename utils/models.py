"""Model construction helpers that use current scikit-learn APIs.

scikit-learn 1.8 deprecated ``LogisticRegression(penalty=...)`` and 1.9
deprecated ``SVC(probability=True)``. These helpers pick the supported
construction for the installed version so the app works without deprecation
warnings and stays compatible with the next releases.
"""

from __future__ import annotations

import numpy as np
from sklearn import __version__ as _sklearn_version
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def _sklearn_at_least(major: int, minor: int) -> bool:
    try:
        parts = _sklearn_version.split(".")
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except Exception:
        return False


def make_logistic_regression(
    *,
    penalty: str = "l2",
    C: float = 1.0,
    solver: str = "lbfgs",
    max_iter: int = 500,
    random_state: int = 42,
    fit_intercept: bool = True,
    class_weight=None,
    l1_ratio: float = 0.5,
) -> LogisticRegression:
    """Build a LogisticRegression using the non-deprecated API when available."""
    common = dict(
        solver=solver,
        max_iter=int(max_iter),
        random_state=int(random_state),
        fit_intercept=bool(fit_intercept),
        class_weight=class_weight,
    )

    if _sklearn_at_least(1, 8):
        # ``penalty`` is deprecated since 1.8: express it via l1_ratio / C.
        if penalty == "none":
            return LogisticRegression(C=np.inf, **common)
        l1_ratio = 0.0 if penalty == "l2" else 1.0 if penalty == "l1" else float(l1_ratio)
        return LogisticRegression(C=C, l1_ratio=l1_ratio, **common)

    # Older scikit-learn releases.
    if penalty == "none":
        return LogisticRegression(penalty=None, C=C, **common)
    kwargs = dict(penalty=penalty, C=C, **common)
    if penalty == "elasticnet":
        kwargs["l1_ratio"] = float(l1_ratio)
    return LogisticRegression(**kwargs)


def make_svc(*, probability: bool = False, cv: int = 3, **kwargs):
    """Build an SVC, wrapping it in a calibrator when probabilities are needed.

    ``SVC(probability=True)`` is deprecated since scikit-learn 1.9.
    """
    base = SVC(**kwargs)
    if not probability:
        return base
    return CalibratedClassifierCV(
        base, method="sigmoid", cv=cv, ensemble=False
    )
