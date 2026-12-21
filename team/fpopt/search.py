"""Estimator-in-the-loop local search over logic transformations (simulated annealing).

State  = (AIG as BLIF, mapping config = (mapper, genlib mode)).
Move   = one ABC logic transformation on the AIG, or a switch of mapping config.
Score  = black-box estimator cost of the mapped netlist (log scale for acceptance).

Two adaptive elements:
* operator selection: each move keeps a success score (decayed); moves are sampled
  proportionally to it, so the search learns which transformations this particular
  estimator rewards (e.g. depth-reducing moves for a timing-threshold estimator);
* the start state comes from the fingerprint-selected strategies (search refines the
  learned choice instead of starting from scratch).
"""
from __future__ import annotations

import math
import os
import random
import shutil
import time
from dataclasses import dataclass, field

from .abc import optimize_to_blif, transform_and_map
from .basins import BasinLog, StallDetector, descriptor
from .estimator import Estimator
from .genlib import GENLIB_MODES, make_genlib
from .lib import Library
from .netlist import Netlist
from .kicks import kick_names, kick_script
from .probes import Fingerprint
from .strategies import MAPPERS, OPT_SCRIPTS

MOVES = {
    "rw": "rewrite", "rwz": "rewrite -z", "rf": "refactor", "rfz": "refactor -z",
    "rs8": "resub -K 8", "rs12": "resub -K 12 -N 2", "b": "balance", "bl": "balance -l",
    "rwl": "rewrite -l", "rfl": "refactor -l", "dc2": "dc2", "dc2l": "dc2 -l",
    "gdc2": "&get -n; &dc2; &put", "gsyn2": "&get -n; &syn2; &put",
    "dch": "&get -n; &dch -f; &nf -p; &st; &put",  # choice-based restructuring
    "fraig": "fraig", "deep": "&get -n; &deepsyn -T 10; &put",
    "if4": "&get -n; &if -K 4 -a; &mfs; &st; &put",
    "remap": None,                                  # change (mapper, genlib) only
}
CONFIGS = [(m, g) for m in MAPPERS for g in GENLIB_MODES]


@dataclass
class SearchLog:
    steps: list[tuple[float, str, float, bool]] = field(default_factory=list)  # (t, move, cost, accepted)
    best_trace: list[tuple[float, float]] = field(default_factory=list)        # (t, best cost)
    move_stats: dict[str, list[int]] = field(default_factory=dict)             # move -> [tries, improvements]
    basins: BasinLog = field(default_factory=BasinLog)
    kicks: list[list] = field(default_factory=list)   # [t, kick, cost_before, cost_after_descent]


def local_search(orig: Netlist, lib: Library, fp: Fingerprint, est: Estimator, start_blif: str,
                 start_cfg: tuple[str, str], start_cost: float, workdir: str, time_budget: float,
                 seed: int = 0, t0: float = 0.02, t_end: float = 0.0005,
                 adaptive: bool = True, mode: str = "sa", stall: int = 30, ils_slack: float = 0.01,
                 strategies=None, opt_cache: str | None = None) -> tuple[Netlist | None, float, SearchLog]:
    """Simulated annealing from ``start_blif``; returns (best mapped netlist or None, cost, log).

    Returns None as netlist if nothing beat ``start_cost``.

    mode   "sa"      plain SA (a passive stall detector only logs basins)
           "restart" on stall, restart from a random strategy of ``strategies`` (control arm)
           "ils"     on stall, keep/restore the better of the last two basins, then apply a
                     structural kick (always accepted) and keep annealing from there
    """
    assert mode in ("sa", "restart", "ils"), mode
    if mode == "restart":
        assert strategies and opt_cache, "restart mode needs strategies and opt_cache"
    rng = random.Random(seed)
    os.makedirs(workdir, exist_ok=True)
    genlibs = {g: make_genlib(lib, fp, g) for g in GENLIB_MODES}
    log = SearchLog(move_stats={m: [0, 0] for m in MOVES})
    weight = {m: 1.0 for m in MOVES}

    cur_blif = os.path.join(workdir, "cur.blif")
    shutil.copy(start_blif, cur_blif)
    cur_cfg, cur_cost = start_cfg, start_cost
    best_nl, best_cost = None, start_cost
    tstart = time.perf_counter()
    k = 0
    stall_det = StallDetector(stall)
    cur_desc = (0, 0)                           # descriptor of the current state
    kicks = kick_names(len(orig.gates))
    kweight = {kk: 1.0 for kk in kicks}
    basin_mem = None                            # ILS: (blif, cfg, cost, desc) of the last basin
    basin_blif = os.path.join(workdir, "basin.blif")
    # best state since the last stall: this is what a basin is (not the drifting SA state)
    win_blif = os.path.join(workdir, "win.blif")
    win = {"cost": cur_cost, "desc": cur_desc, "cfg": cur_cfg}

    def remaining() -> float:
        return time_budget - (time.perf_counter() - tstart)

    def evaluate(blif_in: str, script: str, cfg, timeout: float):
        """One ABC call + estimator; returns (netlist, cost, new_blif) or raises."""
        nonlocal k
        new_blif = os.path.join(workdir, f"cand{k % 2}.blif")
        k += 1
        nl = transform_and_map(orig, blif_in, script, new_blif, genlibs[cfg[1]], MAPPERS[cfg[0]],
                               lib.cell_types, fp.ref_cell, workdir, "ls", timeout=timeout)
        return nl, est.cost(nl), new_blif

    def window_from_current():
        shutil.copy(cur_blif, win_blif)
        win.update(cost=cur_cost, desc=cur_desc, cfg=cur_cfg)

    def on_stall():
        """Basin reached (= best state of the window): log it; restart / ILS act on it."""
        nonlocal cur_cfg, cur_cost, cur_desc, best_nl, best_cost, basin_mem
        now = time.perf_counter() - tstart
        log.basins.add(now, win["cost"], win["desc"], mode)
        if mode == "restart":
            s = rng.choice(strategies)
            try:
                blif = optimize_to_blif(orig, OPT_SCRIPTS[s.opt], opt_cache, workdir,
                                        timeout=max(5.0, min(120.0, remaining())))
                nl, cost, new_blif = evaluate(blif, "", (s.mapper, s.genlib), max(5.0, remaining() + 30))
            except Exception:
                return
            if math.isfinite(cost) and cost > 0:
                shutil.copy(new_blif, cur_blif)
                cur_cfg, cur_cost, cur_desc = (s.mapper, s.genlib), cost, descriptor(nl)
                log.steps.append((time.perf_counter() - tstart, f"restart:{s.name}", cost, True))
                if cost < best_cost * (1 - 1e-9):
                    best_nl, best_cost = nl, cost
                    log.best_trace.append((time.perf_counter() - tstart, cost))
        elif mode == "ils":
            if log.kicks and log.kicks[-1][3] is None:         # outcome of the previous kick
                log.kicks[-1][3] = win["cost"]
                name = log.kicks[-1][1]
                improved = basin_mem is not None and win["cost"] < basin_mem[2] * (1 - 1e-9)
                kweight[name] = min(10.0, max(0.2, 0.9 * kweight[name] + (1.0 if improved else 0.0)))
            if basin_mem is None or win["cost"] <= basin_mem[2] * (1 + ils_slack):
                shutil.copy(win_blif, basin_blif)              # adopt the new basin
                basin_mem = (basin_blif, win["cfg"], win["cost"], win["desc"])
            shutil.copy(basin_mem[0], cur_blif)                # kick from the basin state
            cur_cfg, cur_cost, cur_desc = basin_mem[1], basin_mem[2], basin_mem[3]
            name = rng.choices(kicks, weights=[kweight[x] for x in kicks])[0]
            try:
                nl, cost, new_blif = evaluate(cur_blif, kick_script(name, rng.randrange(1 << 16)), cur_cfg,
                                              max(5.0, min(120.0, remaining())))
            except Exception:
                kweight[name] = max(0.2, kweight[name] * 0.7)
                return
            if not math.isfinite(cost) or cost <= 0:
                kweight[name] = max(0.2, kweight[name] * 0.7)
                return
            log.kicks.append([now, name, cur_cost, None])
            shutil.copy(new_blif, cur_blif)                    # kicks are always accepted
            cur_cost, cur_desc = cost, descriptor(nl)
            log.steps.append((time.perf_counter() - tstart, f"kick:{name}", cost, True))
            if cost < best_cost * (1 - 1e-9):
                best_nl, best_cost = nl, cost
                log.best_trace.append((time.perf_counter() - tstart, cost))
        window_from_current()
        stall_det.reset()

    try:                                        # descriptor of the start state
        nl0, _, _ = evaluate(cur_blif, "", cur_cfg, max(30.0, time_budget))
        cur_desc = descriptor(nl0)
    except Exception:
        pass
    window_from_current()

    while True:
        el = time.perf_counter() - tstart
        if el > time_budget:
            break
        temp = t0 * (t_end / t0) ** (el / time_budget)          # geometric cooling in time
        names = list(MOVES)
        mv = rng.choices(names, weights=[weight[n] for n in names])[0] if adaptive else rng.choice(names)
        cfg = rng.choice([c for c in CONFIGS if c != cur_cfg]) if mv == "remap" else cur_cfg
        new_blif = os.path.join(workdir, f"cand{k % 2}.blif")
        k += 1
        log.move_stats[mv][0] += 1
        try:
            nl = transform_and_map(orig, cur_blif, MOVES[mv] or "", new_blif, genlibs[cfg[1]],
                                   MAPPERS[cfg[0]], lib.cell_types, fp.ref_cell, workdir, "ls",
                                   timeout=max(30.0, time_budget - el + 30))
            cost = est.cost(nl)
        except Exception:                       # ABC failure/timeout -> discourage this move
            weight[mv] = max(0.2, weight[mv] * 0.7)
            continue
        if not math.isfinite(cost) or cost <= 0:
            continue
        improved_cur = cost < cur_cost * (1 - 1e-9)
        delta = math.log(cost) - math.log(cur_cost)
        accept = delta < 0 or rng.random() < math.exp(-delta / max(temp, 1e-12))
        if delta < -1e-9:
            log.move_stats[mv][1] += 1
        if adaptive:                            # reward moves that improve, decay the rest
            weight[mv] = min(10.0, max(0.2, 0.9 * weight[mv] + (1.0 if delta < -1e-9 else 0.0)
                                       + (0.1 if accept else 0.0)))
        log.steps.append((time.perf_counter() - tstart, mv, cost, accept))
        if accept:
            shutil.copy(new_blif, cur_blif)
            cur_cfg, cur_cost, cur_desc = cfg, cost, descriptor(nl)
            if cost < win["cost"] * (1 - 1e-9):
                window_from_current()
        if cost < best_cost * (1 - 1e-9):
            best_nl, best_cost = nl, cost
            log.best_trace.append((time.perf_counter() - tstart, cost))
        if stall_det.update(improved_cur):
            on_stall()
    if log.kicks and log.kicks[-1][3] is None:
        log.kicks[-1][3] = win["cost"]
    return best_nl, best_cost, log
