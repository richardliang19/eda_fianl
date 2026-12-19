"""Common, strictly online scheduling for recorded and live incumbent traces."""

import math
import numpy as np
from statistics import median

INF = float("inf")


def forecast(history, quantum, remaining):
    # A freeze-thaw GP per observed trajectory, with a constant latent
    # asymptote and covariance obtained by mixing decaying exponentials.
    # Use dimensionless log-cost changes and time measured in quanta.
    obs = [(t / quantum, math.log(c)) for t, c in history if 0 < c < INF]
    if not obs:
        return INF, 0.0
    t, y = np.array(obs[-36:]).T
    dt = t - t[0]
    limit = dt[-1] + min(5.0, remaining / quantum)
    # Prior scale in log cost. Ridge regularization accounts for step changes.
    K = 0.05**2 + 0.12**2 / (1 + dt[:, None] + dt[None, :])
    K += np.eye(len(dt)) * 0.005**2
    k = 0.05**2 + 0.12**2 / (1 + dt + limit)
    w = np.linalg.solve(K, k)
    mu = y[0] + float(w @ (y - y[0]))
    var = 0.05**2 + 0.12**2 / (1 + 2 * limit) - float(w @ k)
    # Bound extrapolation on abrupt drops. An incumbent cannot get worse.
    return min(y[-1], max(y[-1] - 0.12, mu)), math.sqrt(max(var, 1e-10))


def pick(policy, H, q, left, step, locked=None):
    order = list(H)
    if policy == "rr":
        return order[step % len(order)]
    if locked in H:
        return locked
    if policy == "single":
        return order[0]
    # Delay elimination of expensive, still warming branches for one extra pull.
    for n in order:
        if not H[n] or (H[n][-1][1] == INF and len(H[n]) < 2):
            return n
    costs = {n: h[-1][1] for n, h in H.items()}
    best = min(costs.values())
    if best == INF:
        return order[step % len(order)]
    if policy == "greedy":
        return min(costs, key=costs.get)
    if policy == "bet":

        def projection(n):
            obs = [(t, c) for t, c in H[n] if c < INF]
            if not obs:
                return INF
            t, v = obs[-1]
            if len(obs) == 1:
                return math.log(v)
            # Robust slope on log active time, capped on discontinuous drops.
            slopes = [math.log(c / v) / math.log((t + q) / (s + q)) for s, c in obs[:-1] if t > s]
            return math.log(v) - min(0.12, median(slopes) * math.log1p(left / (t + q)))

        return min(order, key=projection)
    assert policy == "gp"

    def ei(n):
        mu, sigma = forecast(H[n], q, left)
        if not math.isfinite(mu):
            return -1.0
        z = (math.log(best) - mu) / sigma
        return sigma * (
            z * 0.5 * math.erfc(-z / math.sqrt(2)) + math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
        )

    return max(order, key=ei)
