"""Fingerprint -> strategy selection (zero-update, in-context adaptation at test time).

Training data is a performance matrix: for each task, the cost of every strategy.
Targets are log-regrets  r(task, s) = log cost(s) - min_s' log cost(s')  (0 = best).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from .netlist import GATE_TYPES
from .probes import FEATURE_NAMES

DESIGN_FEATURES = ["d_log_gates", "d_depth", "d_log_pi", "d_log_po"] + [f"d_frac_{t}" for t in GATE_TYPES]
INF_REGRET = 5.0      # regret assigned to failed / non-equivalent strategies


def design_features(nl) -> dict[str, float]:
    n = max(1, len(nl.gates))
    tc = nl.type_counts()
    f = {"d_log_gates": math.log(n), "d_depth": nl.depth(),
         "d_log_pi": math.log(max(1, len(nl.inputs))), "d_log_po": math.log(max(1, len(nl.outputs)))}
    for t in GATE_TYPES:
        f[f"d_frac_{t}"] = tc[t] / n
    return f


@dataclass
class TaskData:
    key: str
    group: str                      # estimator id (for leave-one-estimator-out)
    x: np.ndarray                   # task feature vector
    regret: np.ndarray              # per-strategy log regret (len = n strategies)
    best_cost: float


def regrets(costs: list[float]) -> tuple[np.ndarray, float]:
    finite = [c for c in costs if math.isfinite(c) and c > 0]
    best = min(finite)
    r = np.array([math.log(c) - math.log(best) if (math.isfinite(c) and c > 0) else INF_REGRET
                  for c in costs])
    return np.minimum(r, INF_REGRET), best


def feature_vector(fp_features: dict, d_features: dict, feature_names: list[str] | None = None) -> np.ndarray:
    names = FEATURE_NAMES if feature_names is None else feature_names   # [] = design features only
    v = [fp_features.get(n, 0.0) for n in names] + [d_features.get(n, 0.0) for n in DESIGN_FEATURES]
    return np.nan_to_num(np.array(v, dtype=float), nan=0.0, posinf=20.0, neginf=-20.0)


class FixedSelector:
    """Baseline: the strategy with the lowest mean regret on the training tasks."""

    def fit(self, tasks: list[TaskData]):
        self.mean = np.mean([t.regret for t in tasks], axis=0)
        return self

    def rank(self, x: np.ndarray) -> np.ndarray:
        return np.argsort(self.mean)


class KNNSelector:
    """Non-parametric in-context selector: average regret vectors of k nearest tasks."""

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, tasks: list[TaskData]):
        self.scaler = StandardScaler().fit(np.stack([t.x for t in tasks]))
        self.X = self.scaler.transform(np.stack([t.x for t in tasks]))
        self.R = np.stack([t.regret for t in tasks])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        d = np.linalg.norm(self.X - self.scaler.transform(x[None])[0], axis=1)
        idx = np.argsort(d)[: self.k]
        w = 1.0 / (d[idx] + 1e-6)
        return (self.R[idx] * w[:, None]).sum(0) / w.sum()

    def rank(self, x: np.ndarray) -> np.ndarray:
        return np.argsort(self.predict(x))


class GBSelector:
    """Gradient-boosted regressor of regret on [task features, strategy one-hot]."""

    def __init__(self, n_strategies: int, **kw):
        self.S = n_strategies
        self.kw = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31,
                   "min_samples_leaf": 5, "l2_regularization": 0.1, **kw}

    def _design(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        eye = np.eye(self.S)
        return np.concatenate([np.repeat(X, self.S, axis=0), np.tile(eye, (n, 1))], axis=1)

    def fit(self, tasks: list[TaskData]):
        X = np.stack([t.x for t in tasks])
        y = np.concatenate([t.regret for t in tasks])
        self.model = HistGradientBoostingRegressor(**self.kw).fit(self._design(X), y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(self._design(x[None]))

    def rank(self, x: np.ndarray) -> np.ndarray:
        return np.argsort(self.predict(x))
