"""MAP-Elites over AIG structures: keep the best solution of every structural niche.

Niche = cell of the mapped netlist's (depth, gate count), binned on a log scale relative
to the start state.  Each iteration picks an elite, mutates it (one ABC move, a remap,
or a structural kick followed by a short greedy descent), maps and scores the child and
files it under its own niche.  Because worse-but-different structures survive in their
own niches, the search is not confined to the basin of the start structure.
"""
from __future__ import annotations

import math
import os
import random
import shutil
import time
from dataclasses import dataclass, field

from .abc import transform_and_map
from .basins import BasinLog, descriptor
from .estimator import Estimator
from .genlib import GENLIB_MODES, make_genlib
from .kicks import kick_names, kick_script
from .lib import Library
from .netlist import Netlist
from .probes import Fingerprint
from .search import CONFIGS, MOVES
from .strategies import MAPPERS


def cell_of(desc: tuple[int, int], ref: tuple[int, int], step: float = 0.05) -> tuple[int, int]:
    return tuple(math.floor(math.log(max(x, 1) / max(r, 1)) / math.log(1 + step) + 1e-9)
                 for x, r in zip(desc, ref))


@dataclass
class Elite:
    blif: str
    cfg: tuple[str, str]
    cost: float
    desc: tuple[int, int]
    tries: int = 0


class Archive:
    def __init__(self, ref: tuple[int, int], step: float = 0.05):
        self.ref, self.step = ref, step
        self.cells: dict[tuple[int, int], Elite] = {}

    def cell(self, desc: tuple[int, int]) -> tuple[int, int]:
        return cell_of(desc, self.ref, self.step)

    def insert(self, e: Elite) -> bool:
        if not math.isfinite(e.cost) or e.cost <= 0:
            return False
        c = self.cell(e.desc)
        old = self.cells.get(c)
        if old is not None and e.cost >= old.cost * (1 - 1e-9):
            return False
        self.cells[c] = e
        return True

    def select(self, rng: random.Random, bias: float = 0.5) -> Elite:
        elites = list(self.cells.values())
        if rng.random() < bias:
            elites.sort(key=lambda e: e.cost)
            elites = elites[:max(1, len(elites) // 5)]
        return rng.choice(elites)

    def best(self) -> Elite:
        return min(self.cells.values(), key=lambda e: e.cost)

    def snapshot(self) -> dict[str, float]:
        return {f"{x},{y}": e.cost for (x, y), e in self.cells.items()}


@dataclass
class MELog:
    steps: list[tuple] = field(default_factory=list)        # (t, mutation, cost, inserted, cell)
    best_trace: list[tuple[float, float]] = field(default_factory=list)
    move_stats: dict[str, list[int]] = field(default_factory=dict)   # mutation -> [tries, insertions]
    basins: BasinLog = field(default_factory=BasinLog)
    kicks: list[list] = field(default_factory=list)         # [t, kick, parent cost, cost after descent]
    archive_snapshots: list[tuple[float, dict[str, float]]] = field(default_factory=list)


def map_elites(orig: Netlist, lib: Library, fp: Fingerprint, est: Estimator, start_blif: str,
               start_cfg: tuple[str, str], start_cost: float, workdir: str, time_budget: float,
               seed: int = 0, use_kicks: bool = True, descent: int = 10,
               stall: int = 30) -> tuple[Netlist | None, float, MELog]:
    """Returns (best mapped netlist or None if nothing beat ``start_cost``, its cost, log)."""
    rng = random.Random(seed)
    adir = os.path.join(workdir, "archive")
    os.makedirs(adir, exist_ok=True)
    genlibs = {g: make_genlib(lib, fp, g) for g in GENLIB_MODES}
    kicks = kick_names(len(orig.gates)) if use_kicks else []
    muts = list(MOVES) + [f"kick:{k}" for k in kicks]
    weight = {m: 1.0 for m in muts}
    log = MELog(move_stats={m: [0, 0] for m in muts})
    tstart = time.perf_counter()
    n = 0
    best_nl, best_cost = None, start_cost

    def remaining() -> float:
        return time_budget - (time.perf_counter() - tstart)

    def now() -> float:
        return time.perf_counter() - tstart

    def evaluate(blif_in: str, script: str, cfg, timeout: float):
        nonlocal n
        out = os.path.join(workdir, f"me{n % 3}.blif")
        n += 1
        nl = transform_and_map(orig, blif_in, script, out, genlibs[cfg[1]], MAPPERS[cfg[0]],
                               lib.cell_types, fp.ref_cell, workdir, "me", timeout=timeout)
        return nl, est.cost(nl), out

    def store(blif: str, cfg, cost: float, desc) -> Elite:
        x, y = archive.cell(desc)
        path = os.path.join(adir, f"{x}_{y}.blif")
        shutil.copy(blif, path)
        return Elite(path, cfg, cost, desc)

    # start state defines the reference descriptor
    nl0, c0, b0 = evaluate(start_blif, "", start_cfg, max(30.0, time_budget))
    archive = Archive(descriptor(nl0))
    archive.insert(store(b0, start_cfg, c0, descriptor(nl0)))
    if c0 < best_cost * (1 - 1e-9):
        best_nl, best_cost = nl0, c0
    next_snap = 60.0

    while remaining() > 0:
        if now() >= next_snap:
            log.archive_snapshots.append((now(), archive.snapshot()))
            next_snap += 60.0
        parent = archive.select(rng)
        mut = rng.choices(muts, weights=[weight[m] for m in muts])[0]
        log.move_stats[mut][0] += 1
        cfg = parent.cfg
        try:
            if mut.startswith("kick:"):
                script = kick_script(mut[5:], rng.randrange(1 << 16))
                nl, cost, blif = evaluate(parent.blif, script, cfg, max(5.0, min(120.0, remaining())))
                log.steps.append((now(), mut, cost, False, None))
                hold = os.path.join(workdir, "kick_cur.blif")  # rotating me*.blif get overwritten
                shutil.copy(blif, hold)
                blif = hold
                for _ in range(descent):                       # greedy descent after the kick
                    if remaining() <= 0:
                        break
                    mv = rng.choice([m for m in MOVES if MOVES[m]])
                    try:
                        nl2, c2, b2 = evaluate(blif, MOVES[mv], cfg, max(30.0, remaining() + 30))
                    except Exception:
                        continue
                    log.steps.append((now(), f"desc:{mv}", c2, False, None))
                    if math.isfinite(c2) and 0 < c2 < cost * (1 - 1e-9):
                        nl, cost = nl2, c2
                        shutil.copy(b2, hold)
                log.kicks.append([now(), mut[5:], parent.cost, cost])
            else:
                if mut == "remap":
                    cfg = rng.choice([c for c in CONFIGS if c != parent.cfg])
                nl, cost, blif = evaluate(parent.blif, MOVES[mut] or "", cfg, max(30.0, remaining() + 30))
        except Exception:                                       # ABC failure/timeout
            weight[mut] = max(0.2, weight[mut] * 0.7)
            continue
        if not math.isfinite(cost) or cost <= 0:
            continue
        desc = descriptor(nl)
        c = archive.cell(desc)
        old = archive.cells.get(c)
        inserted = old is None or cost < old.cost * (1 - 1e-9)
        if inserted:
            archive.cells[c] = store(blif, cfg, cost, desc)
            log.move_stats[mut][1] += 1
        if archive.cells.get(archive.cell(parent.desc)) is parent:   # parent's niche not improved
            parent.tries += 1
            if parent.tries == stall:
                log.basins.add(now(), parent.cost, parent.desc, "me")
        weight[mut] = min(10.0, max(0.2, 0.9 * weight[mut] + (1.0 if inserted else 0.0)))
        log.steps.append((now(), mut, cost, inserted, c))
        if cost < best_cost * (1 - 1e-9):
            best_nl, best_cost = nl, cost
            log.best_trace.append((now(), cost))
    log.archive_snapshots.append((now(), archive.snapshot()))
    return best_nl, best_cost, log
