"""Primary-output regions of a mapped netlist: extraction, re-stitching, cone-wise crossover.

Regions = contiguous blocks of the primary outputs in declaration order (bus bits are usually
declared together and share logic), R = min(8, #PO).  The partition depends only on the PO list,
so it is the same for every state of a run (needed to recombine states region by region).

Two ways to cut a region out of a netlist (cones overlap):

* exclusive (region-restricted AIG action): the gates that lie only in the region's PO cones.
  Its inputs are PIs or cut nets (outputs of shared logic), its outputs the region's POs.  Re-
  placing it leaves every other gate, shared logic included, bit-identical; no duplication.
* full cone (crossover): the whole transitive fan-in of the region's POs.  Cones taken from
  different netlists are unioned; shared logic is duplicated, then gates that are structurally
  identical across sources (same type, cell and inputs, after renaming) are merged back.  Buffers
  are never merged (they may be fanout-tree buffers).

All functions are pure (no ABC); equivalence is checked by the caller.
"""
from __future__ import annotations

import itertools
import random

from .netlist import CONST0, CONST1, Gate, Netlist

N_REGIONS = 8
_uid = itertools.count()


def partition_outputs(outputs, n_regions: int = N_REGIONS) -> list[tuple[str, ...]]:
    """min(n_regions, #PO) contiguous blocks of the PO list, sizes differing by at most one."""
    outs = list(outputs)
    r = max(1, min(n_regions, len(outs)))
    q, extra = divmod(len(outs), r)
    blocks, i = [], 0
    for k in range(r):
        n = q + (1 if k < extra else 0)
        blocks.append(tuple(outs[i:i + n]))
        i += n
    return blocks


def cone(nl: Netlist, pos) -> set[str]:
    """Output nets of the gates in the transitive fan-in of the nets ``pos``."""
    drv = nl.driver_map()
    seen: set[str] = set()
    stack = [p for p in pos if p in drv]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(i for i in drv[n].ins if i in drv and i not in seen)
    return seen


def exclusive_region(nl: Netlist, pos, all_outputs=None) -> tuple[set[str], Netlist | None]:
    """(gate outputs exclusive to the cones of ``pos``, that sub-network or None if empty).

    A reader of an exclusive gate is exclusive too, so the only nets leaving the sub-network
    are the region's POs."""
    pos = tuple(pos)
    others = [o for o in (all_outputs or nl.outputs) if o not in set(pos)]
    excl = cone(nl, pos) - cone(nl, others)
    if not excl:
        return excl, None
    gates = [g for g in nl.topo_gates() if g.out in excl]
    ins: list[str] = []
    for g in gates:
        for i in g.ins:
            if i not in excl and i not in (CONST0, CONST1) and i not in ins:
                ins.append(i)
    outs = [o for o in pos if o in excl]
    sub = Netlist(nl.module, ins + outs, ins, outs,
                  [Gate(g.name, g.type, g.out, list(g.ins), g.cell) for g in gates])
    return excl, sub


def _fresh(taken: set[str]):
    def new() -> str:
        while True:
            n = f"_x{next(_uid)}"
            if n not in taken:
                taken.add(n)
                return n
    return new


def _all_nets(nl: Netlist) -> set[str]:
    return set(nl.inputs) | set(nl.outputs) | {g.out for g in nl.gates} | {i for g in nl.gates for i in g.ins}


def replace_region(nl: Netlist, excl: set[str], sub: Netlist) -> Netlist:
    """``nl`` without the gates in ``excl``, plus ``sub`` (inputs = nets of nl, outputs = POs of
    nl).  The internal nets of ``sub`` get fresh names; the other gates are left untouched."""
    keep = {*sub.inputs, *sub.outputs, CONST0, CONST1}
    fresh = _fresh(_all_nets(nl) | _all_nets(sub))
    ren: dict[str, str] = {}

    def r(n: str) -> str:
        if n in keep:
            return n
        if n not in ren:
            ren[n] = fresh()
        return ren[n]

    out = Netlist(nl.module, list(nl.ports), list(nl.inputs), list(nl.outputs),
                  [Gate(g.name, g.type, g.out, list(g.ins), g.cell) for g in nl.gates if g.out not in excl])
    for g in sub.gates:
        out.gates.append(Gate(f"_rg{next(_uid)}", g.type, r(g.out), [r(i) for i in g.ins], g.cell))
    return out


def stitch(parts, template: Netlist, merge: bool = True) -> Netlist:
    """Union of the full PO cones ``[(netlist, pos), ...]`` (the pos sets partition the POs).

    Parts that come from the same netlist object are taken as one cone (their shared logic is
    not duplicated).  The first source keeps its net names; the others get fresh internal names.
    With ``merge``, gates identical across sources are merged (not buffers, not PO drivers)."""
    srcs: list[tuple[Netlist, list[str]]] = []
    for nl, pos in parts:
        for s in srcs:
            if s[0] is nl:
                s[1].extend(pos)
                break
        else:
            srcs.append((nl, list(pos)))
    covered = [o for _, pos in srcs for o in pos]
    assert sorted(covered) == sorted(template.outputs), "parts must partition the outputs"
    pis = set(template.inputs) | {CONST0, CONST1}
    pos_all = set(template.outputs)
    gates: list[Gate] = []
    src_of: dict[str, int] = {}
    taken = set(pis) | pos_all
    for k, (nl, _) in enumerate(srcs):
        if k == 0:
            taken |= _all_nets(nl)
    fresh = _fresh(taken)
    for k, (nl, pos) in enumerate(srcs):
        mine = set(pos)
        c = cone(nl, pos)
        ren: dict[str, str] = {}

        def r(n: str) -> str:
            if n in pis or n in mine or k == 0 and n not in pos_all:
                return n
            if n not in ren:
                ren[n] = fresh()
            return ren[n]

        for g in nl.gates:
            if g.out in c:
                ng = Gate(g.name if k == 0 else f"_sg{next(_uid)}", g.type, r(g.out), [r(i) for i in g.ins], g.cell)
                gates.append(ng)
                src_of[ng.out] = k
    out = Netlist(template.module, list(template.ports), list(template.inputs), list(template.outputs), gates)
    if merge and len(srcs) > 1:
        out = _merge_across(out, src_of, pos_all)
    return out


def _merge_across(nl: Netlist, src_of: dict[str, int], pos: set[str]) -> Netlist:
    alias: dict[str, str] = {}
    table: dict[tuple, Gate] = {}
    drop: set[int] = set()
    for g in nl.topo_gates():
        g.ins = [alias.get(i, i) for i in g.ins]
        if g.type == "buf":
            continue
        key = (g.type, g.cell, tuple(sorted(g.ins)))
        h = table.get(key)
        if h is None:
            table[key] = g
        elif src_of[h.out] != src_of[g.out] and g.out not in pos:
            alias[g.out] = h.out
            drop.add(id(g))
    for g in nl.gates:                       # readers that precede their driver in nl.gates
        g.ins = [alias.get(i, i) for i in g.ins]
    nl.gates = [g for g in nl.gates if id(g) not in drop]
    return nl


def cone_signature(nl: Netlist, po: str) -> int:
    """Structural hash of the cone of ``po`` (types, cells, input order of non-commutative gates
    ignored: every gate here is commutative), independent of net names."""
    drv = nl.driver_map()
    memo: dict[str, int] = {}
    for g in nl.topo_gates():
        memo[g.out] = hash((g.type, g.cell, tuple(sorted(memo.get(i, hash(("pi", i))) for i in g.ins))))
    return memo.get(po, hash(("pi", po))) if po in drv else hash(("pi", po))


def xover_assign(n_regions: int, n_members: int, rng: random.Random) -> list[int] | None:
    """A member index per region, using at least two members; None when mixing is impossible."""
    if n_members < 2 or n_regions < 2:
        return None
    a = [rng.randrange(n_members) for _ in range(n_regions)]
    if len(set(a)) < 2:
        j = rng.randrange(n_regions)
        a[j] = (a[j] + 1 + rng.randrange(n_members - 1)) % n_members
    return a


def crossover(members, regions, assign, template: Netlist) -> Netlist:
    """Child netlist: region i implemented as in ``members[assign[i]]`` (full cones, stitched).
    The member that provides the most regions goes first (keeps its net names)."""
    count = {m: assign.count(m) for m in set(assign)}
    order = sorted(range(len(regions)), key=lambda i: (-count[assign[i]], assign[i], i))
    return stitch([(members[assign[i]], regions[i]) for i in order], template)
