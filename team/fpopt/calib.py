"""Feedback-driven genlib areas for the generic space (no fingerprint).

Without a prior the mapper sees unit areas, i.e. it minimises the gate count, whatever the estimator
charges.  Here the real estimator decides.  The same AIG is rendered with several area vectors and a
price model is fitted on the rendered netlists:

    cost  ~  c0  +  sum_t p_t * n_t  +  q * depth          (n_t = gates of type t, ridge least squares)

The fitted prices p_t become the next areas (a geometric step from the best areas so far), that render is
one more data point, and the loop repeats.  Only the areas change; the AIG, the cells and the rest of the
recipe stay.  render / cost are passed in, so the loop runs without ABC in the tests.

random_areas_search is the control with the same number of renders: log-normal perturbations of the best
areas, no model.  A gain of calibrate_areas over it is the gain of the feedback model, not of trying more
area vectors.
"""
from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

AREA_MIN, AREA_MAX = 1e-3, 1e3


@dataclass
class CalibResult:
    recipe: object                     # the recipe with the best areas (input recipe if nothing rendered)
    netlist: object | None
    cost: float
    history: list = field(default_factory=list)   # [kind, areas, counts, depth, cost]; kind base|init|model|rand
    prices: dict = field(default_factory=dict)    # last fitted p_t (calibrate_areas only)


def features(nl, types) -> tuple[dict[str, int], int]:
    tc = nl.type_counts()
    return {t: tc.get(t, 0) for t in types}, nl.depth()


def fit_prices(rows, types, ridge: float = 1e-3) -> tuple[dict[str, float], float, float]:
    """rows: (counts, depth, cost).  -> (p_t, q, c0) of cost ~ c0 + sum p_t n_t + q depth.
    Columns are standardised for the ridge term; a type whose count never varies gets price nan
    (no information: the caller keeps its current area)."""
    X = np.array([[c[t] for t in types] + [d] for c, d, _ in rows], dtype=float)
    y = np.array([v for _, _, v in rows], dtype=float)
    mu, sd = X.mean(0), X.std(0)
    live = sd > 1e-12
    Z = (X[:, live] - mu[live]) / sd[live]
    k = Z.shape[1]
    A = np.hstack([np.ones((len(y), 1)), Z])
    reg = np.diag([0.0] + [ridge * len(y)] * k)
    beta = np.linalg.solve(A.T @ A + reg, A.T @ y)
    coef = np.full(X.shape[1], math.nan)
    coef[live] = beta[1:] / sd[live]
    c0 = beta[0] - float(np.nansum(np.where(live, coef * mu, 0.0)))
    p = {t: float(coef[i]) for i, t in enumerate(types)}
    q = float(coef[-1]) if live[-1] else 0.0
    return p, q, c0


def areas_from_prices(prices: dict[str, float], current: dict[str, float], floor_frac: float = 0.05) -> dict[str, float]:
    """Fitted prices -> mapper areas, on the scale of ``current`` (mean of the known types kept).
    Unknown (nan) types keep their current area; non-positive prices are floored at floor_frac x max."""
    known = {t: v for t, v in prices.items() if math.isfinite(v)}
    if not known or max(known.values()) <= 0:
        return dict(current)
    floor = floor_frac * max(known.values())
    raw = {t: max(v, floor) for t, v in known.items()}
    scale = sum(current[t] for t in raw) / sum(raw.values())
    out = dict(current)
    for t, v in raw.items():
        out[t] = min(AREA_MAX, max(AREA_MIN, v * scale))
    return out


def _blend(a: dict[str, float], b: dict[str, float], step: float) -> dict[str, float]:
    """Geometric step from a towards b (step 1 = b)."""
    return {t: math.exp((1 - step) * math.log(a[t]) + step * math.log(b[t])) for t in a}


def _jitter(a: dict[str, float], rng: random.Random, sigma: float, types) -> dict[str, float]:
    out = dict(a)
    for t in types:
        out[t] = min(AREA_MAX, max(AREA_MIN, a[t] * math.exp(rng.gauss(0.0, sigma))))
    return out


class _Runner:
    def __init__(self, recipe, render: Callable, cost: Callable, types, deadline: Callable[[], bool]):
        self.recipe, self.render, self.cost, self.types, self.deadline = recipe, render, cost, types, deadline
        self.rows, self.history, self.seen, self.shapes = [], [], set(), set()
        self.new_shape = True          # the last render gave type counts not seen before
        self.best = CalibResult(recipe, None, math.inf)

    def key(self, areas):
        return tuple(round(math.log(areas[t]), 3) for t in self.types)

    def eval(self, areas: dict[str, float], kind: str) -> float:
        self.seen.add(self.key(areas))
        r = dataclasses.replace(self.recipe, areas=dict(areas))
        try:
            nl = self.render(r)
        except Exception:
            nl = None
        if nl is None or not nl.gates:
            self.history.append([kind, dict(areas), None, None, math.inf])
            return math.inf
        c = float(self.cost(nl))
        counts, depth = features(nl, self.types)
        self.history.append([kind, dict(areas), counts, depth, c])
        shape = (tuple(counts[t] for t in self.types), depth)
        self.new_shape = shape not in self.shapes
        self.shapes.add(shape)
        if math.isfinite(c) and c > 0 and self.new_shape:      # a repeated netlist adds no information
            self.rows.append((counts, depth, c))
            if c < self.best.cost:
                self.best = CalibResult(r, nl, c)
        return c


def _types(recipe) -> list[str]:
    return sorted(t for t in recipe.areas if t in recipe.cellmap)


def calibrate_areas(recipe, render: Callable, cost: Callable, rng: random.Random, iters: int = 8,
                    n_init: int | None = None, sigma: float = 0.5, step: float = 0.7, ridge: float = 1e-3,
                    deadline: Callable[[], bool] = lambda: False) -> CalibResult:
    """recipe: start recipe (its areas are the base point).  render(recipe) -> netlist | None,
    cost(netlist) -> float.  n_init random area vectors around the base (default: types + 2), then
    ``iters`` model steps.  -> the best rendered state; history keeps every render."""
    types = _types(recipe)
    run = _Runner(recipe, render, cost, types, deadline)
    base = dict(recipe.areas)
    run.eval(base, "base")
    for _ in range(len(types) + 2 if n_init is None else n_init):
        if deadline():
            break
        run.eval(_jitter(base, rng, sigma, types), "init")
    prices: dict = {}
    for _ in range(iters):
        if deadline() or len(run.rows) < 3:
            break
        prices, _, _ = fit_prices(run.rows, types, ridge)
        cur = dict(run.best.recipe.areas)
        cand = _blend(cur, areas_from_prices(prices, cur), step)
        kind = "model"
        if run.key(cand) in run.seen or not run.new_shape:
            # the model proposes a point it has tried, or its last proposal mapped to a netlist seen
            # before: no new information that way, so explore around the best instead
            cand, kind = _jitter(cur, rng, sigma, types), "explore"
        run.eval(cand, kind)
    out = run.best
    out.history, out.prices = run.history, prices
    return out


def random_areas_search(recipe, render: Callable, cost: Callable, rng: random.Random, n: int,
                        sigma: float = 0.5, deadline: Callable[[], bool] = lambda: False) -> CalibResult:
    """Control: the base plus ``n`` log-normal perturbations of the best areas so far (no model)."""
    types = _types(recipe)
    run = _Runner(recipe, render, cost, types, deadline)
    run.eval(dict(recipe.areas), "base")
    for _ in range(n):
        if deadline():
            break
        run.eval(_jitter(dict(run.best.recipe.areas), rng, sigma, types), "rand")
    out = run.best
    out.history = run.history
    return out
