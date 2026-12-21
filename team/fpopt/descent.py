"""Exhaustive final descent on one netlist: every single-site edit is tried until none improves.

The random moves of the search rarely test one given gate/cell pair, so its result is usually not
even 1-optimal.  All edits here preserve the function by construction."""
from __future__ import annotations

import math
import random
from collections import Counter

from .gatesearch import ASSOC, COMP, sweep_dangling
from .lib import Library
from .netlist import Gate, Netlist, undriven_nets
from .polish import set_type

SITE_OPS = ("cell", "absorb", "split", "bufins", "bufdel", "dblinv", "dup", "rotate", "inv2g")


def common_cells(nl: Netlist, cellmap: dict[str, str]) -> dict[str, str]:
    """Cell of new gates: the one the netlist uses most for that type, else the recipe's."""
    cnt: dict[str, Counter] = {}
    for g in nl.gates:
        cnt.setdefault(g.type, Counter())[g.cell] += 1
    return {**cellmap, **{t: min(c, key=lambda x: (-c[x], x)) for t, c in cnt.items()}}


def site_edits(nl: Netlist, ops, lib: Library, rng: random.Random, max_sinks: int = 4) -> list[tuple]:
    """Every single-site edit (op, net, parameter); ``net`` names the edited gate's output.  bufins
    and dup get single sinks (at most ``max_sinks`` random ones) and one random half."""
    drv, fo, pos = nl.driver_map(), nl.fanout_map(), set(nl.outputs)
    out: list[tuple] = []
    on = set(ops)

    def parts(net, whole):
        n = len(fo.get(net, ()))
        p = [(i,) for i in rng.sample(range(n), min(n, max_sinks))] if n > 1 or whole else []
        if n > 3:
            p.append(tuple(sorted(rng.sample(range(n), n // 2))))
        return p
    for g in nl.gates:
        n = g.out
        if "cell" in on:
            out += [("cell", n, c.name) for c in lib.by_type[g.type] if c.name != g.cell]
        if "split" in on and g.type in COMP and g.type not in ("buf", "not"):
            out.append(("split", n, None))
        if g.type == "not":
            d = drv.get(g.ins[0])
            if d is not None and "absorb" in on and d.type in COMP and d.out not in pos and len(fo[d.out]) == 1:
                out.append(("absorb", n, None))
            if d is not None and "dblinv" in on and d.type == "not" and n not in pos:
                out.append(("dblinv", n, None))
            if "inv2g" in on:
                out += [("inv2g", n, "nand"), ("inv2g", n, "nor")]
        if g.type == "buf" and "bufdel" in on and n not in pos:
            out.append(("bufdel", n, None))
        if g.type != "buf" and "dup" in on and len(fo.get(n, ())) + (n in pos) >= 2:
            out += [("dup", n, p) for p in parts(n, n in pos)]
        if "rotate" in on and g.type in ASSOC:
            for i, net in enumerate(g.ins):
                h = drv.get(net)
                if h is not None and h.type == g.type and net not in pos and len(fo[net]) == 1:
                    out += [("rotate", n, (i, j)) for j in (0, 1)]
    if "bufins" in on:
        for n, s in fo.items():
            if len(s) >= 2 and not n.startswith("1'b"):
                out += [("bufins", n, p) for p in parts(n, False)]
    return out


def _fresh(drv, nl: Netlist) -> str:
    i = len(drv)
    taken = set(nl.inputs)
    while f"_fd{i}" in drv or f"_fd{i}" in taken:
        i += 1
    return f"_fd{i}"


def apply_site(nl: Netlist, edit: tuple, cells: dict[str, str]) -> Netlist | None:
    """A copy with one edit applied, or None if it does not fit the netlist (any more).
    ("type", gate type, cell) re-sizes a whole type."""
    op, net, p = edit
    if op == "type":
        return set_type(nl, net, p)
    out = nl.copy()
    drv, fo, pos = out.driver_map(), out.fanout_map(), set(out.outputs)
    g = drv.get(net)
    sinks = fo.get(net, [])
    if op == "bufins":
        if len(sinks) < 2 or max(p) >= len(sinks) or len(p) >= len(sinks):
            return None
        t = _fresh(drv, out)
        _move([sinks[i] for i in p], net, t)
        out.gates.append(Gate(t + "b", "buf", t, [net], cells["buf"]))
        return out
    if g is None:
        return None
    if op == "cell":
        g.cell = p
        return out
    if op == "split":
        if g.type not in COMP or g.type in ("buf", "not"):
            return None
        t = _fresh(drv, out)
        out.gates.append(Gate(t + "i", "not", net, [t], cells["not"]))
        g.type, g.out = COMP[g.type], t
        g.cell = cells[g.type]
        return out
    if op == "dup":
        if g.type == "buf" or not sinks or max(p) >= len(sinks) or (len(p) >= len(sinks) and net not in pos):
            return None
        moved = [sinks[i] for i in p]
        if net not in pos and all(any(s is m for m in moved) for s in sinks):
            return None                          # the original would be left without a reader
        t = _fresh(drv, out)
        _move(moved, net, t)
        out.gates.append(Gate(t + "d", g.type, t, list(g.ins), g.cell))
        return out
    if op == "bufdel":
        if g.type != "buf" or net in pos:
            return None
        _move(sinks, net, g.ins[0])
        out.gates = [x for x in out.gates if x is not g]
        return out
    if op == "rotate":
        i, j = p
        h = drv.get(g.ins[i]) if i < len(g.ins) else None
        if h is None or g.type not in ASSOC or h.type != g.type or h.out in pos or len(fo[h.out]) != 1:
            return None
        z, x, y = g.ins[1 - i], h.ins[j], h.ins[1 - j]
        h.ins, g.ins = [y, z], [x, h.out]
        return out
    if g.type != "not":
        return None
    if op == "inv2g":
        g.type, g.ins, g.cell = p, [g.ins[0], g.ins[0]], cells[p]
        return out
    d = drv.get(g.ins[0])
    if d is None:
        return None
    if op == "absorb":
        if d.type not in COMP or d.out in pos or len(fo[d.out]) != 1:
            return None
        d.type, d.out = COMP[d.type], net
        d.cell = cells[d.type]
        out.gates = [x for x in out.gates if x is not g]
        return out
    if op == "dblinv":
        if d.type != "not" or net in pos:
            return None
        _move(sinks, net, d.ins[0])
        sweep_dangling(out)
        return out
    raise ValueError(op)


def _move(sinks, old: str, new: str) -> None:
    for s in sinks:
        s.ins = [new if i == old else i for i in s.ins]


def final_descent(nl: Netlist, cost: float, ops, lib: Library, cellmap: dict[str, str], est,
                  rng: random.Random, stop, on_improve=None, max_pair_fails: int | None = None) -> tuple[Netlist, float, dict]:
    """First-improvement descent over site_edits in random order until one full pass improves
    nothing, then random pairs of edits on neighbouring gates, until stop().  Never worse than the
    input.  ``max_pair_fails`` ends the pair phase early (tests).  Returns (netlist, cost, info)."""
    ops = tuple(o for o in SITE_OPS if o in ops)
    info = {"start": cost, "evals": 0, "improved": 0, "passes": 0, "local_opt": False, "pair_evals": 0,
            "pair_improved": 0}

    def attempt(cand):
        nonlocal nl, cost
        c = est.cost(cand) if cand is not None and not undriven_nets(cand) else math.inf
        if c < cost * (1 - 1e-9):
            nl, cost = cand, c
            if on_improve:
                on_improve(nl, cost)
            return True
        return False

    while not stop():
        cells = common_cells(nl, cellmap)
        edits = site_edits(nl, ops, lib, rng)
        rng.shuffle(edits)
        if "cell" in ops:                       # few and far-reaching: whole types first
            edits = [("type", t, c.name) for t in sorted({g.type for g in nl.gates}) for c in lib.by_type[t]] + edits
        better = False
        for e in edits:
            if stop():
                break
            cand = apply_site(nl, e, cells)
            if cand is None:
                continue
            info["evals"] += 1
            if attempt(cand):
                info["improved"] += 1
                better = True
        else:
            info["passes"] += 1
            if not better:
                info["local_opt"] = True
                break
    fails, edits, at = 0, None, {}
    while not stop() and (max_pair_fails is None or fails < max_pair_fails):
        if edits is None:                       # the netlist changed
            cells, edits, at = common_cells(nl, cellmap), site_edits(nl, ops, lib, rng), {}
            drv, fo = nl.driver_map(), nl.fanout_map()
            for e in edits:
                at.setdefault(e[1], []).append(e)
            if not edits:
                break
        fails += 1
        e1 = rng.choice(edits)
        g = drv.get(e1[1])
        near = [e1[1]] + [s.out for s in fo.get(e1[1], ())] + (list(g.ins) if g else [])
        near += [s.out for i in (g.ins if g else ()) for s in fo.get(i, ())][:8]
        near = [n for n in near if n in at]
        e2 = rng.choice(at[rng.choice(near)])
        cand = apply_site(nl, e1, cells)
        cand = apply_site(cand, e2, cells) if cand is not None else None
        if cand is None:
            continue
        info["pair_evals"] += 1
        if attempt(cand):
            info["pair_improved"] += 1
            fails, edits = 0, None
    info["end"] = cost
    return nl, cost, info
