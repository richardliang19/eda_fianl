"""Synthetic cost-estimator population (the HSP analogue of hidden partner utilities).

A synthetic estimator is a random, sparse combination of netlist cost terms built from
the library's numeric attributes, followed by constraint penalties whose thresholds are
derived from the module name (mirroring how the contest encodes specs in the name):

    f(N) = offset + scale * g( sum_k w_k * phi_k(N) ) + sum_j mu_j * hinge(psi_j(N) - tau_j)^p

Cost terms phi_k:
    attr_sum      sum of one library attribute over all cells            (area / leakage)
    delay         critical-path arrival time, gate delay = intrinsic attr + load attr * fanout
    type_count    weighted gate count per type (e.g. an inverter penalty)
    switching     sum of activity 2p(1-p) * attr (independent signal-probability propagation)
    fanout        sum of max(0, fanout - F)^2                           (congestion-like)
    gates         plain gate count
Penalties psi_j: delay and gate count above a module-dependent threshold.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass

from .lib import Library
from .netlist import CONST0, CONST1, GATE_TYPES, Netlist, parse_verilog

TERMS = ("attr_sum", "delay", "type_count", "switching", "fanout", "gates")


def _module_unit(module: str, salt: str) -> float:
    """Deterministic pseudo-random number in [0,1) from the module name."""
    h = hashlib.sha1(f"{salt}|{module}".encode()).hexdigest()
    return int(h[:8], 16) / 2 ** 32


def sample_spec(seed: int, lib: Library) -> dict:
    rng = random.Random(seed)
    n_attr = len(lib.attr_names)
    k = rng.choice([1, 1, 2, 2, 3])
    terms = rng.sample(TERMS, k)
    w = {t: rng.uniform(0.2, 1.0) for t in terms}
    spec = {
        "seed": seed,
        "terms": w,
        "attr": rng.randrange(n_attr),                 # attribute used by attr_sum
        "delay_attr": rng.randrange(n_attr),           # intrinsic delay attribute
        "load_attr": rng.randrange(n_attr),            # load-sensitivity attribute
        "load_coef": rng.choice([0.0, 0.05, 0.2, 0.5]),
        "sw_attr": rng.randrange(n_attr),
        "type_w": {t: rng.choice([1.0, 1.0, 0.5, 2.0, 5.0]) for t in GATE_TYPES},
        "fanout_F": rng.choice([2, 4, 8]),
        "transform": rng.choice(["id", "id", "log1p", "sqrt"]),
        "offset": rng.choice([0.0, 1.0, 1.0]),
        "scale": 10 ** rng.uniform(-3, 1),
        "pen_delay": rng.random() < 0.5,
        "pen_gates": rng.random() < 0.25,
        "pen_mu": 10 ** rng.uniform(-1, 1),
        "pen_pow": rng.choice([1, 2]),
        "tau_delay_mult": rng.uniform(0.3, 1.5),       # threshold relative to a reference
        "tau_gates_mult": rng.uniform(0.5, 1.5),
        "inv_penalty": rng.random() < 0.15,            # mimic estimators that punish NOT
    }
    if spec["inv_penalty"]:
        spec["type_w"]["not"] = 1e6
        spec["terms"].setdefault("type_count", 1.0)
    return spec


class SyntheticEstimator:
    """Drop-in replacement for :class:`fpopt.estimator.Estimator`."""

    def __init__(self, spec: dict, lib: Library):
        self.spec, self.lib = spec, lib
        self.name = f"syn_{spec['seed']}"
        self.n_calls = self.n_queries = 0
        self.time_spent = 0.0
        self.anomalies: list[str] = []
        self.cache: dict[str, float] = {}
        an = lib.attr_names
        def col(i):
            vals = [c.attrs[an[i]] for c in lib.cells]
            m = max(abs(v) for v in vals) or 1.0
            return {c.name: abs(c.attrs[an[i]]) / m for c in lib.cells}   # normalised to [0,1]
        self._attr = col(spec["attr"])
        self._dly = col(spec["delay_attr"])
        self._load = col(spec["load_attr"])
        self._sw = col(spec["sw_attr"])

    # -------------------------------------------------------------------- terms
    def _terms(self, nl: Netlist) -> dict[str, float]:
        s = self.spec
        fo = {}
        for g in nl.gates:
            for i in g.ins:
                fo[i] = fo.get(i, 0) + 1
        order = nl.topo_gates()
        arr = {n: 0.0 for n in nl.inputs}
        prob = {n: 0.5 for n in nl.inputs}
        arr[CONST0] = arr[CONST1] = 0.0
        prob[CONST0], prob[CONST1] = 0.0, 1.0
        attr_sum = sw = type_cnt = fan = 0.0
        for g in order:
            c = g.cell
            d = 0.1 + self._dly[c] + s["load_coef"] * self._load[c] * fo.get(g.out, 0)
            arr[g.out] = d + max((arr.get(i, 0.0) for i in g.ins), default=0.0)
            p = [prob.get(i, 0.5) for i in g.ins]
            t = g.type
            if t == "and":
                q = p[0] * p[1]
            elif t == "or":
                q = 1 - (1 - p[0]) * (1 - p[1])
            elif t == "nand":
                q = 1 - p[0] * p[1]
            elif t == "nor":
                q = (1 - p[0]) * (1 - p[1])
            elif t == "xor":
                q = p[0] * (1 - p[1]) + p[1] * (1 - p[0])
            elif t == "xnor":
                q = 1 - (p[0] * (1 - p[1]) + p[1] * (1 - p[0]))
            elif t == "not":
                q = 1 - p[0]
            else:
                q = p[0]
            prob[g.out] = q
            attr_sum += 0.1 + self._attr[c]
            sw += 2 * q * (1 - q) * (0.1 + self._sw[c])
            type_cnt += s["type_w"][t]
            fan += max(0, fo.get(g.out, 0) - s["fanout_F"]) ** 2
        delay = max((arr.get(o, 0.0) for o in nl.outputs), default=0.0)
        return {"attr_sum": attr_sum, "delay": delay, "type_count": type_cnt,
                "switching": sw, "fanout": fan, "gates": float(len(nl.gates))}

    def cost(self, nl: Netlist) -> float:
        self.n_queries += 1
        self.n_calls += 1
        s = self.spec
        phi = self._terms(nl)
        base = sum(w * phi[t] for t, w in s["terms"].items())
        base = {"id": base, "log1p": math.log1p(base), "sqrt": math.sqrt(max(base, 0.0))}[s["transform"]]
        cost = s["offset"] + s["scale"] * base
        # constraint penalties: thresholds derived from module name (spec encoded in name)
        u = _module_unit(nl.module, str(s["seed"]))
        if s["pen_delay"]:
            tau = s["tau_delay_mult"] * (4 + 60 * u)          # in normalised delay units
            cost += s["pen_mu"] * max(0.0, phi["delay"] - tau) ** s["pen_pow"]
        if s["pen_gates"]:
            tau = s["tau_gates_mult"] * (20 + 4000 * u)
            cost += s["pen_mu"] * 1e-2 * max(0.0, phi["gates"] - tau) ** s["pen_pow"]
        return max(cost, 1e-6)

    def cost_text(self, verilog: str) -> float:
        return self.cost(parse_verilog(verilog, self.lib.cell_types))


def save_specs(specs: list[dict], path: str) -> None:
    with open(path, "w") as f:
        json.dump(specs, f)


def load_specs(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)
