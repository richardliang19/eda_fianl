"""Online flow for one case: probe -> select strategies -> evaluate -> refine -> verify."""
from __future__ import annotations

import math
import os
import pickle
import time
from dataclasses import dataclass, field

from . import multistart
from .abc import check_equiv
from .estimator import Estimator
from .learner import design_features, feature_vector
from .lib import Library
from .netlist import Netlist, read_verilog, write_verilog
from .post import buffer_fanout, replace_inverters, resize_by_type
from .probes import fingerprint
from .abc import optimize_to_blif
from .search import local_search
from .mapelites import map_elites
from .joint import default_cells, joint_search, start_state
from .gatesearch import EXTRA_MOVES, MOVES, gate_search
from .genlib import type_areas
from .liberty import abc_buffer, make_liberty
from .strategies import ALL_STRATEGIES, OPT_SCRIPTS, Strategy, run_strategy, use_dch_mapping

MACROS = ("abcbuf",)          # macro moves of the gate-level search (see gate_moves)
# joint_search switches that -joint_all turns on together (joint_search keyword = name after "joint_")
JOINT_ALL = ("ops2", "polish", "window", "verify", "multistart", "final")


def joint_extra(all_on: bool = False, **on) -> dict[str, bool]:
    """joint_search keywords of the JOINT_ALL switches ("window" is called window_ops there)."""
    return {("window_ops" if n == "window" else n): bool(all_on or on.get(n)) for n in JOINT_ALL}


def gate_moves(extra, lib, fp, workdir):
    """(moves, macros) for gate_search from the -gs_extra names."""
    bad = [x for x in extra if x not in EXTRA_MOVES + MACROS]
    if bad:
        raise ValueError(f"unknown gate-search move(s) {bad}; known {EXTRA_MOVES + MACROS}")
    moves = MOVES + tuple(x for x in extra if x in EXTRA_MOVES)
    macros = {}
    if "abcbuf" in extra:
        lt = make_liberty(fp.ref_cell, type_areas(lib, fp, "unit"))

        def abcbuf(nl, rng):
            return abc_buffer(nl, lt, rng.choice((3, 4, 6)), lib.cell_types, fp.ref_cell, workdir)
        macros["abcbuf"] = abcbuf
    return moves, macros


@dataclass
class OnlineLog:
    events: list[tuple[float, str, float]] = field(default_factory=list)   # (time, what, best cost)
    search: object = None
    gsearch: object = None
    search_start: float = 0.0     # seconds since t0 when each search phase began
    search_end_cost: float = math.inf   # best cost when the AIG-level search ends (primary metric)
    gsearch_start: float = 0.0
    joint: object = None          # JointLog of the joint three-layer search

    def add(self, t0: float, what: str, cost: float):
        self.events.append((time.perf_counter() - t0, what, cost))


def load_selector(path: str | None):
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)      # {"selector", "strategies", "features"}
    return None


def optimize(netlist_path: str, lib_path: str, est_path: str, workdir: str, model_path: str | None,
             top_k: int = 5, time_limit: float = 3 * 3600 - 300, refine: bool = True,
             module: str | None = None, est: Estimator | None = None,
             search_time: float = 0.0, search_seed: int = 0,
             search_adaptive: bool = True, gate_frac: float = 0.0,
             start: str | None = None, search_mode: str = "sa", map_dch: bool = False,
             gs_select: str = "uniform", gs_extra: tuple[str, ...] = (),
             action_space: str = "informed", joint_select: str = "bandit",
             joint_sweep: bool = False, joint_subst: bool = False, joint_probe: bool = False,
             joint_shatter: bool = False, joint_region: bool = False,
             joint_xover: bool = False, joint_iso: bool = False, joint_ops2: bool = False,
             joint_polish: bool = False, joint_window: bool = False, joint_verify: bool = False,
             joint_multistart: bool = False, joint_final: bool = False,
             joint_all: bool = False, joint_mfs: bool = False, joint_staged: bool = False,
             joint_opening: str | None = None, joint_deep: int = 0,
             joint_auto_window: bool = False) -> tuple[Netlist, float, OnlineLog]:
    """joint_deep: seconds of the extra &deepsyn opening on large designs (joint_search ``deep``).
    joint_auto_window: no window ops on a netlist with >= multistart.LARGE_GATES gates (verify stays on)."""
    t0 = time.perf_counter()
    use_dch_mapping(map_dch)
    extra = joint_extra(joint_all, ops2=joint_ops2, polish=joint_polish or joint_mfs, window=joint_window,
                        verify=joint_verify, multistart=joint_multistart, final=joint_final)
    extra["mfs"] = joint_mfs                    # not part of JOINT_ALL
    extra["staged"] = joint_staged
    extra["deep"] = joint_deep
    if joint_opening:                           # one fixed opening per run: no multistart
        extra["multistart"] = False
    log = OnlineLog()
    lib = Library(lib_path)
    est = est or Estimator(est_path, lib_path, workdir)
    orig = read_verilog(netlist_path)
    if module:
        orig.module = module
    if joint_auto_window and len(orig.gates) >= multistart.LARGE_GATES:
        extra["verify"] = extra["verify"] or extra["window_ops"]    # window implies verify: keep that
        extra["window_ops"] = False
    opt_cache = os.path.join(workdir, "optcache")
    if search_mode == "joint" and action_space == "generic":
        return _optimize_generic(orig, lib, est, workdir, t0, log, time_limit, search_time, search_seed,
                                 joint_select, joint_sweep, joint_subst, joint_probe, joint_shatter,
                                 joint_region, joint_xover, joint_iso, extra, opening=joint_opening)
    if joint_opening:
        raise ValueError("-joint_opening needs -search_mode joint -action_space generic")
    if search_mode == "joint":
        gate_frac = 0.0                         # the joint search owns the netlist layer

    fp = fingerprint(est, lib, orig.module, design_depth=orig.depth())
    log.add(t0, f"fingerprint ({fp.n_evals} evals)", math.inf)

    best = orig.copy()
    for g in best.gates:
        g.cell = fp.ref_cell[g.type]
    best_cost = est.cost(best)
    log.add(t0, "naive", best_cost)

    # strategy ranking from the fingerprint (zero-update adaptation)
    model = None if start else load_selector(model_path)
    if start:                                   # baseline: fixed start strategy, no selection
        cands = [Strategy(*start.split("|"))]
    elif model:
        x = feature_vector(fp.features, design_features(orig), model["features"])
        order = [model["strategies"][i] for i in model["selector"].rank(x)]
        cands = [s for s in order if s != "naive"][:top_k]
        cands = [Strategy(*name.split("|")) for name in cands]
    else:
        cands = ALL_STRATEGIES
    seed_s, seed_cost = None, math.inf          # best strategy = start state of the local search
    for s in cands:
        if time.perf_counter() - t0 > time_limit:
            break
        mapped, cost, ok = run_strategy(orig, lib, fp, s, est, workdir, opt_cache)
        if ok and cost < best_cost:
            best, best_cost = mapped, cost
        if ok and cost < seed_cost:
            seed_s, seed_cost = s, cost
        log.add(t0, f"strategy {s.name} ok={ok} cost={cost:.6g}", best_cost)

    # estimator-in-the-loop local search, starting from the best selected strategy
    budget = min(search_time, time_limit - (time.perf_counter() - t0) - 120)
    t_search_end = time.perf_counter() + max(budget, 0)
    budget *= (1 - gate_frac)                     # the rest goes to the gate-level search
    if seed_s is not None and budget > 5:
        log.search_start = time.perf_counter() - t0
        start_blif = optimize_to_blif(orig, OPT_SCRIPTS[seed_s.opt], opt_cache, workdir)
        args = (orig, lib, fp, est, start_blif, (seed_s.mapper, seed_s.genlib), seed_cost,
                os.path.join(workdir, "ls"), budget)
        if search_mode == "joint":
            st = start_state("informed", orig, lib, est, os.path.join(workdir, "joint"), fp=fp,
                             start=(seed_s.opt, seed_s.mapper, seed_s.genlib))
            nl, c, slog = joint_search(st, orig, lib, est, "informed", budget, seed=search_seed,
                                       workdir=os.path.join(workdir, "joint"), fp=fp, select=joint_select,
                                       sweep=joint_sweep, subst=joint_subst, probe=joint_probe,
                                       shatter=joint_shatter, region=joint_region, xover=joint_xover,
                                       iso=joint_iso, **extra)
        elif search_mode in ("me", "me_nokick"):
            nl, c, slog = map_elites(*args, seed=search_seed, use_kicks=search_mode == "me")
        else:
            nl, c, slog = local_search(*args, seed=search_seed, adaptive=search_adaptive, mode=search_mode,
                                       strategies=ALL_STRATEGIES, opt_cache=opt_cache)
        if nl is not None and c < best_cost:
            best, best_cost = nl, c
        if search_mode == "joint":
            log.add(t0, f"joint search {len(slog.steps)} steps, best={c:.6g}, "
                        f"time per group {({g: round(v, 1) for g, v in slog.group_time.items()})}", best_cost)
            log.joint = slog
        else:
            top = sorted(slog.move_stats.items(), key=lambda kv: -kv[1][1])[:4]
            log.add(t0, f"local search {len(slog.steps)} steps, best={c:.6g}, "
                        f"top moves {[(m, v[1], v[0]) for m, v in top]}", best_cost)
            log.search = slog
    log.search_end_cost = best_cost

    # gate-level search on the mapped netlist (inner level), until the search deadline
    gbudget = t_search_end - time.perf_counter()
    if gate_frac > 0 and gbudget > 5:
        log.gsearch_start = time.perf_counter() - t0
        moves, macros = gate_moves(tuple(gs_extra), lib, fp, os.path.join(workdir, "gs"))
        best, best_cost, glog = gate_search(best, best_cost, lib, fp.ref_cell, est, gbudget, seed=search_seed,
                                            moves=moves, selector=gs_select, macros=macros)
        stats = {m: tuple(v) for m, v in glog.move_stats.items() if v[0]}
        log.add(t0, f"gate search {len(glog.steps)} steps, moves(tries,impr) {stats}", best_cost)
        log.gsearch = glog

    if refine:
        # structure-preserving post passes, kept only when the estimator agrees
        for kind in ("nand", "nor"):
            cand = replace_inverters(best, kind, fp.ref_cell[kind])
            c = est.cost(cand)
            if c < best_cost:
                best, best_cost = cand, c
            log.add(t0, f"inv->{kind} {c:.6g}", best_cost)
        for k in (16, 8, 4, 2):
            cand = buffer_fanout(best, k, fp.ref_cell["buf"])
            c = est.cost(cand)
            if c < best_cost:
                best, best_cost = cand, c
            log.add(t0, f"buffer fo<={k} {c:.6g}", best_cost)
        best, best_cost = resize_by_type(best, lib, est, best_cost)
        log.add(t0, "resize by type", best_cost)

    # final safety net: never output a non-equivalent netlist
    if not check_equiv(orig, best, workdir, "final", timeout=600)[0]:
        best = orig.copy()
        for g in best.gates:
            g.cell = fp.ref_cell[g.type]
        best, best_cost = fallback(log, est, best, est.cost(best))
        log.add(t0, "FINAL CEC FAILED -> naive fallback", best_cost)
    return best, best_cost, log


def _optimize_generic(orig, lib, est, workdir, t0, log, time_limit, search_time, seed, select="bandit",
                      sweep=False, subst=False, probe=False, shatter=False, region=False, xover=False,
                      iso=False, extra=None, opening=None):
    """Joint search in the generic action space: no fingerprint, no selector, no post passes."""
    naive = orig.copy()
    cells = default_cells(lib)
    for g in naive.gates:
        g.cell = cells[g.type]
    naive_cost = est.cost(naive)
    log.add(t0, "naive (default cells)", naive_cost)
    jw = os.path.join(workdir, "joint")
    st = start_state("generic", orig, lib, est, jw, opening=opening)
    best, best_cost = (st.netlist, st.cost) if st.cost < naive_cost else (naive, naive_cost)
    log.add(t0, f"joint start {opening or 'resyn2|nf'}|unit cost={st.cost:.6g}", best_cost)
    budget = min(search_time, time_limit - (time.perf_counter() - t0) - 120)
    if budget > 5:
        log.search_start = time.perf_counter() - t0
        nl, c, jlog = joint_search(st, orig, lib, est, "generic", budget, seed=seed, workdir=jw,
                                   select=select, sweep=sweep, subst=subst, probe=probe, shatter=shatter,
                                   region=region, xover=xover, iso=iso, **(extra or {}))
        if c < best_cost:
            best, best_cost = nl, c
        log.joint = jlog
        log.add(t0, f"joint search {len(jlog.steps)} steps, best={c:.6g}, "
                    f"time per group {({g: round(v, 1) for g, v in jlog.group_time.items()})}", best_cost)
    log.search_end_cost = best_cost
    ok, how = check_equiv(orig, best, workdir, "final", timeout=600)
    log.add(t0, f"final check ({how}) {'equivalent' if ok else 'NOT equivalent'}", best_cost)
    if not ok:
        best, best_cost = fallback(log, est, naive, naive_cost)
        log.add(t0, "FINAL CEC FAILED -> naive fallback", best_cost)
    return best, best_cost, log


def fallback(log: OnlineLog, est: Estimator, naive: Netlist, naive_cost: float) -> tuple[Netlist, float]:
    """Output when the final check fails: the best formally proven netlist (verify on), else naive."""
    p = getattr(log.joint, "proven_netlist", None)
    if p is not None and log.joint.proven_cost < naive_cost:
        return p, log.joint.proven_cost
    return naive, naive_cost


def write_output(nl: Netlist, path: str) -> None:
    with open(path, "w") as f:
        f.write(write_verilog(nl))
