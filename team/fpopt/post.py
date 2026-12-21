"""Structure-preserving post passes on a mapped netlist (cheap, used for online refinement)."""
from __future__ import annotations

import itertools

from .estimator import Estimator
from .lib import Library
from .netlist import Gate, Netlist

_uid = itertools.count()


def replace_inverters(nl: Netlist, kind: str, cell: str) -> Netlist:
    """not(a) -> nand(a,a) or nor(a,a). Function preserving."""
    out = nl.copy()
    for g in out.gates:
        if g.type == "not":
            g.type, g.ins, g.cell = kind, [g.ins[0], g.ins[0]], cell
    return out


def buffer_fanout(nl: Netlist, max_fo: int, buf_cell: str) -> Netlist:
    """Split every net with fanout > max_fo using a tree of buffers. Function preserving."""
    out = nl.copy()
    fo = out.fanout_map()
    new_gates: list[Gate] = []
    for net, sinks in fo.items():
        if len(sinks) <= max_fo:
            continue
        # group sinks into chunks of max_fo, each chunk driven by a new buffer; recurse
        level = sinks
        while len(level) > max_fo:
            groups = [level[i:i + max_fo] for i in range(0, len(level), max_fo)]
            bufs = []
            for grp in groups:
                n = f"_bf{next(_uid)}"
                b = Gate(n, "buf", n, [net], buf_cell)
                for s in grp:
                    s.ins = [n if i == net else i for i in s.ins]
                new_gates.append(b)
                bufs.append(b)
            level = bufs
    out.gates += new_gates
    return out


def resize_by_type(nl: Netlist, lib: Library, est: Estimator, best_cost: float,
                   types: tuple[str, ...] | None = None, budget: int = 10**9) -> tuple[Netlist, float]:
    """Greedy: for each gate type, try every library cell for *all* gates of that type."""
    cur = nl
    counts = cur.type_counts()
    for t in types or tuple(lib.by_type):
        if counts.get(t, 0) == 0:
            continue
        for c in lib.by_type[t]:
            if budget <= 0:
                return cur, best_cost
            cand = cur.copy()
            for g in cand.gates:
                if g.type == t:
                    g.cell = c.name
            cost = est.cost(cand)
            budget -= 1
            if cost < best_cost:
                cur, best_cost = cand, cost
    return cur, best_cost
