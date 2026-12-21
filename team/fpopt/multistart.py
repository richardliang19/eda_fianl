"""Diverse openings and the elite pool of the joint search.

The start AIG decides much of the final result, and a kick only leaves one basin.  So many opening
scripts x mappers are rendered first, and the best structurally different ones stay available as
alternative starting points during the whole run.  The list is fixed: it does not depend on the
design or the estimator."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .netlist import Netlist
from .polish import structure_key
from .strategies import OPT_SCRIPTS

N_ELITES = 6
LARGE_GATES = 5000             # gates of the original netlist: design1-3 have 77-1681, design4-6 12705-26367

# name -> (script, ABC commands it needs)
_EXTRA = {
    "d_sopb": ("&get -n; &syn2; &sopb; &b -d; &sopb; &put; rewrite -l; balance -l", ("&sopb", "&b")),
    "a_orch": ("orchestrate -K 12 -N 2; dc2; orchestrate -K 10 -N 2; dc2", ("orchestrate",)),
    "d_dsdb": ("&get -n; &dsdb; &b -d; &dsdb; &put; refactor -l; balance -l", ("&dsdb", "&b")),
    "a_dsdb": ("&get -n; &dsdb -K 8; &b -a; &dc2; &put; orchestrate -K 12 -N 2; dc2",
               ("&dsdb", "&b", "orchestrate")),
    "d_synch": ("&get -n; &synch2; &sopb; &put; balance -l", ("&synch2", "&sopb")),
    "a_lut": ("&get -n; &if -K 6 -a; &mfs; &st; &put; dc2; orchestrate -K 12 -N 2",
              ("&if", "&mfs", "&st", "orchestrate")),
    "d_sopb1": ("&get -n; &sopb -C 16; &put", ("&sopb",)),
    "m_mix": ("&get -n; &dsdb; &dc2; &b; &put; orchestrate -K 12 -N 2; &get -n; &sopb; &put",
              ("&dsdb", "&b", "&sopb", "orchestrate")),
}


def openings(has, deep: int = 0, seed: int = 0) -> dict[str, str]:
    """name -> script; ``has(cmd)`` tells whether the ABC binary knows a command.  Scripts with a
    fixed internal run time (deepsyn) come last, so a short budget sees the others first.

    deep > 0 adds "deepsynL", one &deepsyn run of ``deep`` seconds with random seed ``seed``.  This long
    deepsyn opening comes from the 2026-12-13 handoff package (source/tools/rlenv.py, opening c2); the
    contest champion also uses &deepsyn."""
    ext = {n: s for n, (s, need) in _EXTRA.items() if all(has(c) for c in need)}
    both = {**OPT_SCRIPTS, **ext}
    if deep > 0 and has("&deepsyn"):
        both["deepsynL"] = f"&get -n; &deepsyn -T {deep} -S {seed}; &put"
    return dict(sorted(both.items(), key=lambda kv: fixed_seconds(kv[1])))


def fixed_seconds(script: str) -> float:
    return sum(float(t) for t in re.findall(r"-T (\d+)", script))


@dataclass
class Shape:
    """Coarse structure used to keep the elites different."""
    key: int
    depth: int
    gates: int

    @classmethod
    def of(cls, nl: Netlist) -> "Shape":
        return cls(structure_key(nl), nl.depth(), len(nl.gates))

    def similar(self, o: "Shape") -> bool:
        return self.key == o.key or (self.depth == o.depth and abs(self.gates - o.gates) <= 0.01 * max(self.gates, o.gates))


def diverse(items, k: int, shape=lambda x: Shape.of(x.netlist)) -> list:
    """The first ``k`` of ``items`` (best first) that are pairwise not similar."""
    out, shapes = [], []
    for x in items:
        s = shape(x)
        if not any(s.similar(t) for t in shapes):
            out.append(x)
            shapes.append(s)
            if len(out) == k:
                break
    return out


class Elites:
    """At most N_ELITES states, one per lineage: the search reports the best state that descends
    from an elite back to the same slot, so better basins come in without one family taking over."""

    def __init__(self, states):
        self.s = list(states)

    def update(self, i: int, cost: float, make) -> bool:
        """Slot ``i`` becomes ``make()`` when ``cost`` beats it."""
        if cost < self.s[i].cost * (1 - 1e-9):
            self.s[i] = make()
            return True
        return False

    def other(self, i: int, rng: random.Random) -> int:
        """Another slot, drawn with linear rank weights (better elites more often)."""
        o = sorted((j for j in range(len(self.s)) if j != i), key=lambda j: self.s[j].cost)
        return rng.choices(o, weights=range(len(o), 0, -1))[0]

    def costs(self) -> list[float]:
        return [x.cost for x in self.s]
