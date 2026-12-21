"""Greedy local descent used after every re-render of the joint search, and the structural hash that
avoids doing it twice.

A freshly mapped netlist has none of the local edits the current state has collected, so comparing
the two raw costs rejects nearly every AIG action.  Polishing the candidate first compares local
optimum with local optimum."""
from __future__ import annotations

import math
import random
import time
from collections import OrderedDict

from .netlist import Netlist, undriven_nets


CHECK = 20          # evaluations between two looks at whether the target is still in reach
STAGED_CHECK = 10   # the same with staged=True


def structure_key(nl: Netlist, cells: bool = True) -> int:
    """Hash of the netlist that ignores net / instance names, gate order and pin order: the hash of
    every gate's fan-in cone, refined once by its readers (so fanout trees and clones count).  cells=False ignores the cell choice too."""
    topo = nl.topo_gates()
    h = {n: hash(("pi", n)) for n in nl.inputs}
    for g in topo:
        h[g.out] = hash((g.type, g.cell if cells else None, tuple(sorted(h.get(i, hash(i)) for i in g.ins))))
    fo: dict[str, list[int]] = {}
    for g in topo:
        for i in g.ins:
            fo.setdefault(i, []).append(h[g.out])
    body = sorted(hash((h[g.out], tuple(sorted(fo.get(g.out, ()))))) for g in topo)
    return hash((tuple((o, h.get(o)) for o in nl.outputs), tuple(body)))


class PolishCache:
    """raw structure key -> (polished netlist, cost, ...), oldest dropped beyond ``max_gates`` in total."""

    def __init__(self, max_gates: int = 400_000):
        self.d: OrderedDict = OrderedDict()
        self.size, self.max_gates = 0, max_gates

    def get(self, key):
        return self.d.get(key)

    def put(self, key, nl: Netlist, cost: float, *more) -> None:
        if key in self.d:
            return
        self.d[key] = (nl, cost, *more)
        self.size += len(nl.gates)
        while self.size > self.max_gates and len(self.d) > 1:
            _, old = self.d.popitem(last=False)
            self.size -= len(old[0].gates)


def set_type(nl: Netlist, t: str, cell: str) -> Netlist | None:
    """Every gate of type ``t`` gets ``cell``; None if that changes nothing."""
    if not any(g.type == t and g.cell != cell for g in nl.gates):
        return None
    out = nl.copy()
    for g in out.gates:
        if g.type == t:
            g.cell = cell
    return out


def retype(nl: Netlist, lib, rng: random.Random) -> Netlist | None:
    """set_type with a random type and cell that changes something."""
    opts = [(t, c.name) for t in sorted({g.type for g in nl.gates}) for c in lib.by_type[t]]
    rng.shuffle(opts)
    return next((x for x in (set_type(nl, t, c) for t, c in opts) if x is not None), None)


def type_descent(nl: Netlist, cost: float, lib, est, rng: random.Random, stop=lambda: False) -> tuple[Netlist, float, int]:
    """Coordinate descent over the cell of each gate type: all (type, cell) pairs in random order until
    none improves.  Only tens of evaluations, so it is done once for the start state."""
    opts = [(t, c.name) for t in sorted({g.type for g in nl.gates}) for c in lib.by_type[t]]
    evals = since = 0
    rng.shuffle(opts)
    while since < len(opts):
        for t, c in opts:
            if stop() or since >= len(opts):
                return nl, cost, evals
            since += 1
            cand = set_type(nl, t, c)
            if cand is None:
                continue
            x = est.cost(cand)
            evals += 1
            if x < cost * (1 - 1e-9):
                nl, cost, since = cand, x, 0
    return nl, cost, evals


def greedy_polish(nl: Netlist, cost: float, ops, edit, est, rng: random.Random, stop=lambda: False,
                  patience: int = 40, max_evals: int = 200, confirm=None,
                  target: float | None = None, staged: bool = False,
                  t_end: float | None = None) -> tuple[Netlist, float, int]:
    """Descent with random local edits; only improvements are kept, so the result is never worse.

    edit(nl, op, k) -> new netlist | None; confirm(nl, op) -> bool is asked only for an improving
    edit (e.g. the proof of a probable one).  The number of sites k of an op grows on success and
    shrinks on failure.  An op without any site is set aside until the netlist changes.
    target: cost the result has to reach to be of use.  Every CHECK evaluations the descent is given
    up when even a constant rate (gains shrink in reality) would not get there within max_evals.
    staged: look every STAGED_CHECK evaluations, with the better of the recent and the average rate, and
    count only the evaluations that fit before t_end (perf_counter time) at the speed seen so far: on a
    large circuit the time limit allows far fewer than max_evals.
    Returns (netlist, cost, number of evaluations)."""
    n = max(1, len(nl.gates))
    k0, kmax = max(1.0, n / 50), max(1.0, n / 10)
    size = {op: k0 for op in ops}
    idle: set[str] = set()
    fails = evals = 0
    last = first = cost
    check, t_begin = STAGED_CHECK if staged else CHECK, time.perf_counter()
    while fails < patience and evals < max_evals and not stop():
        live = [o for o in ops if o not in idle]
        if not live:
            break
        op = rng.choice(live)
        k = max(1, int(round(size[op] * rng.uniform(0.5, 1.5))))
        cand = edit(nl, op, k)
        if cand is None:
            idle.add(op)
            continue
        c = est.cost(cand) if not undriven_nets(cand) else math.inf
        evals += 1
        if c < cost * (1 - 1e-9) and (confirm is None or confirm(cand, op)):
            nl, cost, fails = cand, c, 0
            size[op] = min(kmax, size[op] * 2)
            idle.clear()
        else:
            fails += 1
            size[op] = max(1.0, size[op] * 0.4)
        if target is not None and evals % check == 0:
            need, rate = math.log(cost) - math.log(target), (math.log(last) - math.log(cost)) / check
            more = max_evals - evals
            if staged:
                rate = max(rate, (math.log(first) - math.log(cost)) / evals)
                if t_end is not None:
                    now = time.perf_counter()
                    more = min(more, (t_end - now) * evals / max(now - t_begin, 1e-9))
            if need > rate * more and need > 0:
                break
            last = cost
    return nl, cost, evals


def new_stats() -> dict:
    """Polish counters of the joint log (gain in log cost; skips: raw netlist seen before)."""
    return {"n": 0, "evals": 0, "gain": 0.0, "seconds": 0.0, "skip_same": 0, "skip_seen": 0}


def timed(stats: dict, cost0: float, run):
    """Run a polish and book it in ``stats``."""
    t = time.perf_counter()
    nl, c, ev = run()
    stats["n"] += 1
    stats["evals"] += ev
    stats["gain"] += math.log(cost0) - math.log(c)
    stats["seconds"] += time.perf_counter() - t
    return nl, c
