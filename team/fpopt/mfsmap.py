"""ABC's ``mfsmap`` (don't-care based resynthesis of a mapped netlist) as a descent step of the joint
search: the netlist goes in and comes out mapped, so the local edits it has collected survive.

mfsmap minimises genlib area, not the black-box cost; one variant may gain 1 % where the next one
makes the netlist much worse.  So every result is judged by the estimator and only gains are kept."""
from __future__ import annotations

import math
import os
import random
import time

from .abc import CONST_CELLS, run_abc
from .genlib import FUNC, PHASE
from .liberty import write_verilog_named
from .netlist import ONE_INPUT, Netlist, cleanup, parse_verilog, undriven_nets

VARIANTS = {
    "a": "mfsmap -ae -I 4 -O 2",
    "ar": "mfsmap -aer -I 5 -O 5",
    "hi": "mfsmap -ae -M 2500 -R 4 -E 1000; mfsmap -aer -M 2500 -R 4 -E 1000",
    "zr": "mfsmap -aezr -R 4",
    "S4": "mfsmap -ae -S 4 -H 6 -R 4",
}


def mfs_genlib(nl: Netlist, areas: dict[str, float], cellmap: dict[str, str]) -> tuple[str, dict[str, str]]:
    """(genlib text, cell -> its name there): every cell the netlist uses, with the area of its type, so
    that each gate can keep its own, plus the cell of every type in ``cellmap`` (without an inverter
    mfsmap crashes).  Among cells of equal function and area ABC builds new gates from the first one in
    name order, so the ``cellmap`` cells get names that sort first."""
    used = {**{c: t for t, c in cellmap.items()}, **{g.cell: g.type for g in nl.gates}}
    used = {c: t for c, t in used.items() if t in FUNC}
    name = {c: ("a_" if cellmap.get(t) == c else "b_") + c for c, t in used.items()}
    lines = [f"GATE {name[c]} {areas[t]:.6g} Y={FUNC[t]}; PIN * {PHASE[t]} 1 999 1 0 1 0" for c, t in used.items()]
    return "\n".join(lines + ["GATE _const0_ 0 Y=CONST0;", "GATE _const1_ 0 Y=CONST1;"]) + "\n", name


def mfs_netlist(nl: Netlist, areas: dict[str, float], cellmap: dict[str, str], cell_types: dict[str, str],
                cmd: str, workdir: str, timeout: float = 60.0, tag: str = "mfs") -> Netlist | None:
    """New netlist after ``cmd``; None if ABC fails, crashes or runs out of time."""
    os.makedirs(workdir, exist_ok=True)
    lp, src, dst = (os.path.join(workdir, f"{tag}{x}") for x in (".genlib", "_in.v", "_out.v"))
    genlib, name = mfs_genlib(nl, areas, cellmap)
    named = nl.copy()
    for g in named.gates:
        g.cell = name[g.cell]
    with open(lp, "w") as f:
        f.write(genlib)
    with open(src, "w") as f:
        f.write(write_verilog_named(named))
    if os.path.exists(dst):
        os.remove(dst)
    try:
        run_abc(f"read_genlib {lp}; read -m {src}; {cmd}; write_verilog {dst}", workdir, timeout=timeout)
        with open(dst) as f:
            out = parse_verilog(f.read(), {**{a: cell_types[c] for c, a in name.items()}, **CONST_CELLS})
    except Exception:
        return None
    # mfsmap rebuilds all inverters and buffers with one cell: those that read a net an old one read
    # get its cell back (2-input gates keep theirs; "new_" is ABC's prefix for internal nets)
    old = {(g.type, g.ins[0]): g.cell for g in nl.gates if g.type in ONE_INPUT}
    cell = {a: c for c, a in name.items()}
    for g in out.gates:
        g.cell = cell.get(g.cell, g.cell)
        if g.type in ONE_INPUT and g.cell is not None:
            i = g.ins[0]
            g.cell = old.get((g.type, i)) or old.get((g.type, i.removeprefix("new_"))) or g.cell
    out.module, out.ports = nl.module, list(nl.ports)
    out.inputs, out.outputs = list(nl.inputs), list(nl.outputs)
    out = cleanup(out, cellmap)
    return None if undriven_nets(out) else out


def new_mfs_stats(available: bool = True) -> dict:
    """Counters of the joint log.  n: descents, calls: ABC calls, gain in log cost (mfsmap alone),
    by_variant: name -> [tried, accepted], need: name -> seconds of its last call (twice the limit if it
    ran into that)."""
    return {"available": available, "n": 0, "calls": 0, "abc_fail": 0, "evals": 0, "accepted": 0,
            "rejected_screen": 0, "gain": 0.0, "seconds": 0.0, "by_variant": {v: [0, 0] for v in VARIANTS},
            "need": dict.fromkeys(VARIANTS, 0.0)}


def round_seconds(stats: dict, cap: float) -> float:
    """Expected ABC time of one round when a descent may take ``cap`` seconds."""
    return sum(s for s in stats["need"].values() if s <= cap / 2)


def mfs_descent(nl: Netlist, cost: float, areas: dict[str, float], cellmap: dict[str, str],
                cell_types: dict[str, str], est, rng: random.Random, workdir: str, left=lambda: 60.0,
                screen=None, stats: dict | None = None) -> tuple[Netlist, float]:
    """Descent over VARIANTS in random order; ends after a full round without an improvement.

    left() -> seconds that remain: the descent stops at <= 0 and an ABC call may take half of them.  The
    variants differ 100-fold in time, so one known to need more is skipped instead of eating up the rest.
    screen(netlist) -> bool is asked only for an improving netlist."""
    stats = new_mfs_stats() if stats is None else stats
    t, c0, since = time.perf_counter(), cost, 0
    names = list(VARIANTS)
    rng.shuffle(names)
    stats["n"] += 1
    while since < len(names):
        for v in names:
            limit = left() / 2
            if limit <= 0 or since >= len(names):
                since = len(names)
                break
            since += 1
            if stats["need"][v] > limit:
                continue
            ts = time.perf_counter()
            stats["calls"] += 1
            stats["by_variant"][v][0] += 1
            cand = mfs_netlist(nl, areas, cellmap, cell_types, VARIANTS[v], workdir, limit)
            sec = time.perf_counter() - ts
            stats["need"][v] = sec if sec < limit else 2 * limit
            if cand is None:
                stats["abc_fail"] += 1
                continue
            c = est.cost(cand)
            stats["evals"] += 1
            if not 0 < c < cost * (1 - 1e-9):
                continue
            if screen is not None and not screen(cand):
                stats["rejected_screen"] += 1
                continue
            nl, cost, since = cand, c, 0
            stats["accepted"] += 1
            stats["by_variant"][v][1] += 1
    stats["gain"] += math.log(c0) - math.log(cost) if cost < c0 else 0.0
    stats["seconds"] += time.perf_counter() - t
    return nl, cost
