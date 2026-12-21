"""Gate-level local search on a *mapped* netlist (inner level of the two-level search).

The AIG-level search (search.py) changes structure through ABC and remaps the whole
circuit each step.  This module instead edits the mapped netlist directly with small,
function-preserving moves, so one step = one estimator call and no ABC run:

* cell     re-size a few gates to another library cell of the same type
* typeall  re-size every gate of one type
* absorb   g -> NOT  becomes  complement(g)          (and+not -> nand, xor+not -> xnor, ...)
* split    g  becomes  complement(g) -> NOT          (inverse of absorb)
* bufins   move part of a net's fanout behind a new buffer
* bufdel   remove a buffer
* dblinv   remove a NOT -> NOT pair
* inv2g    NOT(a) becomes NAND(a,a) or NOR(a,a)          (optional, see EXTRA_MOVES)

Optional *macro* moves (callables, e.g. ABC timing-driven buffering, fpopt/liberty.py) are
treated like any other move.  Moves are drawn uniformly or by a bandit (MoveBandit) whose
reward is the log-cost improvement per second of the move, so slow macros must pay off.

Sites are drawn either uniformly or biased toward gates on the longest paths
(criticality = longest path through the gate / circuit depth), which targets
timing-style estimators.  The number of sites edited per move adapts per move kind
(grow on acceptance, shrink on rejection), so large circuits get large steps early and
fine steps late.  Acceptance is simulated annealing on log cost.
"""
from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass, field

from .estimator import Estimator
from .lib import Library
from .netlist import Gate, Netlist, undriven_nets

COMP = {"and": "nand", "nand": "and", "or": "nor", "nor": "or",
        "xor": "xnor", "xnor": "xor", "buf": "not", "not": "buf"}
MOVES = ("cell", "typeall", "absorb", "split", "bufins", "bufdel", "dblinv")
EXTRA_MOVES = ("inv2g", "dup", "rotate")
ASSOC = ("and", "or", "xor")
_uid = itertools.count()


class MoveBandit:
    """Adaptive move selection: p(m) = floor + (1 - n*floor) * v(m) / sum(v).

    v(m) is an exponential moving average of the reward of move m (non-stationary: the
    useful moves change as the netlist changes).  Equal values give the uniform choice."""

    def __init__(self, moves, floor: float = 0.05, decay: float = 0.9):
        self.moves = tuple(moves)
        self.floor = min(floor, 1.0 / len(self.moves))
        self.decay = decay
        self.v = {m: 0.0 for m in self.moves}

    def update(self, move: str, reward: float) -> None:
        self.v[move] = self.decay * self.v[move] + (1 - self.decay) * max(0.0, reward)

    def probs(self) -> dict[str, float]:
        n, tot = len(self.moves), sum(self.v.values())
        if tot <= 0:
            return {m: 1.0 / n for m in self.moves}
        free = 1.0 - n * self.floor
        return {m: self.floor + free * self.v[m] / tot for m in self.moves}

    def choose(self, rng: random.Random) -> str:
        p = self.probs()
        return rng.choices(self.moves, weights=[p[m] for m in self.moves])[0]


@dataclass
class GateSearchLog:
    steps: list[tuple[float, str, int, float, bool]] = field(default_factory=list)  # (t, move, k, cost, acc)
    best_trace: list[tuple[float, float]] = field(default_factory=list)
    move_stats: dict[str, list[int]] = field(default_factory=dict)                  # move -> [tries, improvements]
    bandit_trace: list[tuple[float, dict[str, float]]] = field(default_factory=list)  # (t, move probs)


def criticality(nl: Netlist) -> dict[str, float]:
    """gate name -> (longest PI->PO path through the gate) / depth, in (0, 1]."""
    topo = nl.topo_gates()
    lv: dict[str, int] = {}
    for g in topo:
        lv[g.out] = 1 + max((lv.get(i, 0) for i in g.ins), default=0)
    rl: dict[str, int] = {}                       # gates from this net (inclusive) to a PO
    fo = nl.fanout_map()
    for g in reversed(topo):
        rl[g.out] = 1 + max((rl.get(s.out, 0) for s in fo.get(g.out, [])), default=0)
    depth = max(lv.values(), default=1)
    return {g.name: (lv[g.out] + rl[g.out] - 1) / depth for g in topo}


def sweep_dangling(nl: Netlist) -> None:
    """Remove gates whose output is unused and not a primary output (in place)."""
    pos = set(nl.outputs)
    while True:
        used = {i for g in nl.gates for i in g.ins} | pos
        keep = [g for g in nl.gates if g.out in used]
        if len(keep) == len(nl.gates):
            return
        nl.gates = keep


def _rewire(sinks: list[Gate], old: str, new: str) -> None:
    for s in sinks:
        s.ins = [new if i == old else i for i in s.ins]


def apply_move(nl: Netlist, move: str, k: int, lib: Library, ref_cell: dict[str, str],
               rng: random.Random, crit: dict[str, float] | None) -> Netlist | None:
    """Return a modified copy (function preserving) or None if no site applies."""
    out = nl.copy()
    pos, pis = set(out.outputs), set(out.inputs)
    fo = out.fanout_map()
    drv = out.driver_map()

    def pick(cands: list[Gate], n: int) -> list[Gate]:
        if not cands:
            return []
        n = min(n, len(cands))
        if crit is None:
            return rng.sample(cands, n)
        w = [0.02 + crit.get(g.name, 0.0) ** 8 for g in cands]       # strongly favour critical gates
        chosen, seen = [], set()
        for g in rng.choices(cands, weights=w, k=3 * n):
            if g.name not in seen:
                seen.add(g.name)
                chosen.append(g)
                if len(chosen) == n:
                    break
        return chosen

    touched: set[str] = set()                     # nets already edited in this move
    changed = 0
    if move == "cell":
        for g in pick([g for g in out.gates if len(lib.by_type[g.type]) > 1], k):
            g.cell = rng.choice([c.name for c in lib.by_type[g.type] if c.name != g.cell])
            changed += 1
    elif move == "typeall":
        types = [t for t in {g.type for g in out.gates} if len(lib.by_type[t]) > 1]
        if types:
            t = rng.choice(types)
            c = rng.choice([c.name for c in lib.by_type[t]])
            for g in out.gates:
                if g.type == t and g.cell != c:
                    g.cell = c
                    changed += 1
    elif move == "absorb":
        cands = [n for n in out.gates if n.type == "not" and n.ins[0] in drv
                 and drv[n.ins[0]].type in COMP and n.ins[0] not in pos
                 and len(fo.get(n.ins[0], [])) == 1]
        dead = set()
        for n in pick(cands, k):
            g = drv[n.ins[0]]
            if {g.out, n.out} & touched:
                continue
            touched |= {g.out, n.out}
            g.type = COMP[g.type]
            g.cell = ref_cell[g.type]
            g.out = n.out
            dead.add(id(n))
            changed += 1
        out.gates = [g for g in out.gates if id(g) not in dead]
    elif move == "split":
        new = []
        for g in pick([g for g in out.gates if g.type in COMP and g.type not in ("buf", "not")], k):
            t = f"_gs{next(_uid)}"
            new.append(Gate(t + "i", "not", g.out, [t], ref_cell["not"]))
            g.type, g.cell, g.out = COMP[g.type], ref_cell[COMP[g.type]], t
            changed += 1
        out.gates += new
    elif move == "bufins":
        nets = [n for n, s in fo.items() if len(s) >= 2 and not n.startswith("1'b")]
        if crit is not None:
            gates = pick([drv[n] for n in nets if n in drv], k)
            nets = [g.out for g in gates]
        else:
            nets = rng.sample(nets, min(k, len(nets)))
        for net in nets:
            sinks = fo[net]
            sub = rng.sample(sinks, rng.randint(1, len(sinks) - 1)) if len(sinks) > 2 else sinks[:1]
            t = f"_gs{next(_uid)}"
            _rewire(sub, net, t)
            out.gates.append(Gate(t + "b", "buf", t, [net], ref_cell["buf"]))
            changed += 1
    elif move == "bufdel":
        dead = set()
        for b in pick([g for g in out.gates if g.type == "buf" and g.out not in pos], k):
            if b.out in touched or b.ins[0] in touched:
                continue
            touched |= {b.out, b.ins[0]}
            _rewire(fo.get(b.out, []), b.out, b.ins[0])
            dead.add(id(b))
            changed += 1
        out.gates = [g for g in out.gates if id(g) not in dead]
    elif move == "dup":                           # clone a gate, give the clone part of its fanout
        cands = [g for g in out.gates if g.type not in ("buf",)
                 and len(fo.get(g.out, [])) + (g.out in pos) >= 2]
        for g in pick(cands, k):
            sinks = fo.get(g.out, [])
            if g.out in touched or not sinks:
                continue
            touched.add(g.out)
            n_move = len(sinks) if g.out in pos else rng.randint(1, len(sinks) - 1)
            t = f"_gs{next(_uid)}"
            _rewire(rng.sample(sinks, n_move), g.out, t)
            out.gates.append(Gate(t + "d", g.type, t, list(g.ins), g.cell))
            changed += 1
    elif move == "rotate":                        # T(T(x,y),z) -> T(x,T(y,z)), T associative
        cands = []
        for g in out.gates:
            if g.type in ASSOC:
                for i, net in enumerate(g.ins):
                    h = drv.get(net)
                    if h is not None and h.type == g.type and net not in pos and len(fo.get(net, [])) == 1:
                        cands.append((g, i, h))
        rng.shuffle(cands)
        for g, i, h in cands[:k]:
            if {g.out, h.out} & touched:
                continue
            touched |= {g.out, h.out}
            z = g.ins[1 - i]
            x, y = (h.ins if rng.random() < 0.5 else h.ins[::-1])
            h.ins = [y, z]
            g.ins = [x, h.out]
            changed += 1
    elif move == "inv2g":
        for g in pick([g for g in out.gates if g.type == "not"], k):
            kind = rng.choice(("nand", "nor"))
            g.type, g.ins, g.cell = kind, [g.ins[0], g.ins[0]], ref_cell[kind]
            changed += 1
    elif move == "dblinv":
        cands = [n2 for n2 in out.gates if n2.type == "not" and n2.out not in pos
                 and n2.ins[0] in drv and drv[n2.ins[0]].type == "not"]
        for n2 in pick(cands, k):
            if {n2.ins[0], n2.out} & touched:     # input may have been rewired by an earlier site
                continue
            n1 = drv.get(n2.ins[0])
            if n1 is None or n1.type != "not" or n1.out in touched:
                continue
            touched |= {n1.out, n2.out}
            _rewire(fo.get(n2.out, []), n2.out, n1.ins[0])
            changed += 1
        sweep_dangling(out)
    if changed == 0:
        return None
    if move in ("absorb", "bufdel", "dblinv"):
        sweep_dangling(out)
    return out


# Local moves with a deterministic "every site" meaning (a fixpoint): absorb (every NOT folded into
# its single-fanout complementable driver), bufdel (every non-PO buffer), dblinv (every NOT->NOT
# pair) and split (every complementable non-buf/not gate split once; split creates new sites, so it
# is one pass over the gates present at the start, not a fixpoint).  Not sweepable: cell / bufins /
# dup / rotate / inv2g have a random choice per site (cell, partition, direction, kind), dup and
# rotate never reach a fixpoint, and the "all gates of one type" versions already exist as the
# typeall / fanout / invpolicy recipe knobs.
SWEEPABLE = ("absorb", "split", "bufdel", "dblinv")


def sweep(nl: Netlist, op: str, lib: Library, ref_cell: dict[str, str],
          rng: random.Random | None = None) -> Netlist | None:
    """Apply local move ``op`` at every applicable site (function preserving).  Sites are
    re-derived after each pass, until none applies or a cap (number of gates) is hit.  The site
    order only matters for conflicts inside one pass; a fixed-seed rng makes it deterministic so
    a recipe replays exactly.  Returns a new netlist, or None if no site applied."""
    if op not in SWEEPABLE:
        raise ValueError(f"{op!r} is not sweepable, choose from {SWEEPABLE}")
    rng = rng or random.Random(0)
    cur, applied = nl, False
    for _ in range(max(1, len(nl.gates))):
        nxt = apply_move(cur, op, max(1, len(cur.gates)), lib, ref_cell, rng, None)
        if nxt is None:
            break
        cur, applied = nxt, True
        if op == "split":
            break
    return cur if applied else None


def gate_search(start: Netlist, start_cost: float, lib: Library, ref_cell: dict[str, str],
                est: Estimator, time_budget: float, seed: int = 0,
                t0: float = 0.005, t_end: float = 0.0002, moves: tuple[str, ...] = MOVES,
                selector: str = "uniform", macros: dict | None = None,
                bandit_floor: float = 0.05) -> tuple[Netlist, float, GateSearchLog]:
    """Simulated annealing on the mapped netlist; returns (best netlist, cost, log).

    moves    : built-in move names (MOVES + EXTRA_MOVES)
    macros   : name -> f(netlist, rng) -> netlist | None, extra (usually slow) moves
    selector : "uniform" (rng.choice) or "bandit" (MoveBandit, reward = log gain per second)
    """
    rng = random.Random(seed)
    macros = macros or {}
    all_moves = tuple(moves) + tuple(m for m in macros if m not in moves)
    log = GateSearchLog(move_stats={m: [0, 0] for m in all_moves})
    bandit = MoveBandit(all_moves, floor=bandit_floor) if selector == "bandit" else None
    n = max(1, len(start.gates))
    kmax = max(1, n // 10)
    ksize = {m: max(1, n // 50) for m in all_moves}   # adaptive step size per move kind
    cur, cur_cost = start, start_cost
    best, best_cost = start, start_cost
    crit = criticality(cur)
    tstart = time.perf_counter()
    while True:
        el = time.perf_counter() - tstart
        if el > time_budget:
            break
        temp = t0 * (t_end / t0) ** (el / time_budget)
        mv = bandit.choose(rng) if bandit else rng.choice(all_moves)
        ts = time.perf_counter()
        if mv in macros:
            k = 1
            cand = macros[mv](cur, rng)
        else:
            k = max(1, int(round(ksize[mv] * rng.uniform(0.5, 1.5))))
            cand = apply_move(cur, mv, k, lib, ref_cell, rng, crit if rng.random() < 0.5 else None)
        if cand is None or undriven_nets(cand):        # malformed results are never scored
            if bandit:
                bandit.update(mv, 0.0)
            continue
        cost = est.cost(cand)
        log.move_stats[mv][0] += 1
        if not math.isfinite(cost):
            ksize[mv] = max(1.0, ksize[mv] * 0.5)
            if bandit:
                bandit.update(mv, 0.0)
            continue
        delta = math.log(cost) - math.log(cur_cost)
        if bandit:
            bandit.update(mv, max(0.0, -delta) / max(time.perf_counter() - ts, 1e-3))
            if len(log.steps) % 50 == 0:
                log.bandit_trace.append((time.perf_counter() - tstart, bandit.probs()))
        accept = delta < 0 or rng.random() < math.exp(-delta / max(temp, 1e-12))
        if delta < -1e-9:
            log.move_stats[mv][1] += 1
        ksize[mv] = min(kmax, ksize[mv] * 1.5) if delta < -1e-9 else max(1.0, ksize[mv] * 0.8)
        log.steps.append((time.perf_counter() - tstart, mv, k, cost, accept))
        if accept:
            cur, cur_cost = cand, cost
            if mv not in ("cell", "typeall"):
                crit = criticality(cur)
        if cost < best_cost * (1 - 1e-9):
            best, best_cost = cand, cost
            log.best_trace.append((time.perf_counter() - tstart, cost))
    if bandit:
        log.bandit_trace.append((time.perf_counter() - tstart, bandit.probs()))
    return best, best_cost, log
