#!/usr/bin/env python3
"""Contest-style entry point.

./run.py -netlist design.v -library lib.json -cost_function cost_estimator_1 -output out.v
         [-model model.pkl] [-topk 5] [-time 10000]

Submission command (the final configuration, see -submit):
./run.py -netlist design.v -library lib.json -cost_function cost_estimator_1 -output out.v -submit
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fpopt.online import JOINT_ALL, optimize, write_output  # noqa: E402

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "selector.pkl")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prefix_chars="-")
    ap.add_argument("-netlist", required=True)
    ap.add_argument("-library", required=True)
    ap.add_argument("-cost_function", required=True)
    ap.add_argument("-output", required=True)
    ap.add_argument("-model", default=DEFAULT_MODEL)
    ap.add_argument("-topk", type=int, default=5)
    ap.add_argument("-time", type=float, default=10000,
                    help="total seconds (default 10000).  The contest limit is 10800 s; the search ends at "
                         "time-120 and the final equivalence check may take up to 600 s more")
    ap.add_argument("-search", type=float, default=None,
                    help="local-search seconds (default: all remaining time)")
    ap.add_argument("-seed", type=int, default=0)
    ap.add_argument("-no_adaptive", action="store_true", help="uniform move selection (ablation)")
    ap.add_argument("-gate_frac", type=float, default=0.0,
                    help="fraction of the search time given to the gate-level search")
    ap.add_argument("-start", default=None,
                    help="fixed start strategy opt|mapper|genlib, skips the learned selection (baseline)")
    ap.add_argument("-search_mode", default="sa", choices=["sa", "restart", "ils", "me", "me_nokick", "joint"],
                    help="AIG-level search: SA, SA+random restarts, ILS with kicks, MAP-Elites (+/- kicks)")
    ap.add_argument("-trace", default=None, help="write the optimisation trace (JSON) for plot_trace.py")
    ap.add_argument("-action_space", default="informed", choices=["generic", "informed"],
                    help="joint search: common circuit operators only, or plus probe-informed ones")
    ap.add_argument("-joint_select", default="bandit", choices=["bandit", "uniform"],
                    help="joint search: two-level bandit choice, or uniform choice (ablation)")
    ap.add_argument("-joint_sweep", action="store_true",
                    help="joint search: add the recipe op that toggles persistent all-sites local ops")
    ap.add_argument("-joint_subst", action="store_true",
                    help="joint search: add enumerated global type substitutions and PO buffer levels")
    ap.add_argument("-joint_probe", action="store_true",
                    help="joint search: probe every single global transformation first (implies -joint_subst)")
    ap.add_argument("-joint_shatter", action="store_true",
                    help="joint search: add the aig op of global rebuild scripts (collapse, LUT map, deepsyn)")
    ap.add_argument("-joint_region", action="store_true",
                    help="joint search: add the aig op that applies an ABC script to one PO region only")
    ap.add_argument("-joint_xover", action="store_true",
                    help="joint search: add the recipe op that recombines elite states cone-wise by PO region")
    ap.add_argument("-joint_iso", action="store_true",
                    help="joint search: add the recipe op of PI isolation (constant net K, PI q -> or(K, q))")
    ap.add_argument("-joint_ops2", action="store_true",
                    help="joint search: add aig ops (SOP/DSD balancing, orchestrate, random script sequences)")
    ap.add_argument("-joint_polish", action="store_true",
                    help="joint search: greedy local descent on every re-rendered netlist before the accept test")
    ap.add_argument("-joint_window", action="store_true",
                    help="joint search: add local window resynthesis and proven resubstitution (implies verify)")
    ap.add_argument("-joint_verify", action="store_true",
                    help="joint search: every new best must pass a simulation screen and CEC")
    ap.add_argument("-joint_multistart", action="store_true",
                    help="joint search: many openings first, elite pool as alternative starts at a stall")
    ap.add_argument("-joint_final", action="store_true",
                    help="joint search: last 15%% of the budget = exhaustive single-edit descent")
    ap.add_argument("-joint_all", action="store_true",
                    help="joint search: ops2, polish, window, verify, multistart and final together")
    ap.add_argument("-joint_mfs", action="store_true",
                    help="joint search: ABC mfsmap after a polish, kept if the cost drops (implies -joint_polish; "
                         "not part of -joint_all)")
    ap.add_argument("-joint_staged", action="store_true",
                    help="joint search: give up a hopeless polish earlier (first look after 10 evaluations, and only "
                         "the evaluations that fit in its time limit count)")
    ap.add_argument("-joint_opening", default=None,
                    help="joint search, generic space: start from this opening NAME|MAPPER (multistart.openings x "
                         "MAPPERS) and turn multistart off (learning-curve data for opening selection)")
    ap.add_argument("-joint_deep", type=int, default=0, metavar="SECONDS",
                    help="joint search, with multistart: on large designs add an opening of SECONDS of &deepsyn "
                         "(0 = off; skipped if the rendering time left is shorter)")
    ap.add_argument("-joint_auto_window", action="store_true",
                    help="joint search: turn the window ops off on large designs (verify stays on)")
    ap.add_argument("-submit", action="store_true",
                    help="preset of the submission: -search_mode joint -action_space informed -joint_select uniform "
                         "-map_dch -joint_all -joint_mfs -joint_auto_window -joint_deep 300 (overrides these flags)")
    ap.add_argument("-map_dch", action="store_true", help="map with structural choices (&dch -f) first")
    ap.add_argument("-gs_select", default="uniform", choices=["uniform", "bandit"],
                    help="move selection of the gate-level search")
    ap.add_argument("-gs_extra", default="", help="extra gate-search moves, comma separated (inv2g,abcbuf)")
    a = ap.parse_args(argv)
    if a.submit:
        a.search_mode, a.action_space, a.joint_select = "joint", "informed", "uniform"
        a.map_dch = a.joint_all = a.joint_mfs = a.joint_auto_window = True
        a.joint_deep = 300                        # results/final_v1: JIwd against JIw
    for n in JOINT_ALL:
        setattr(a, f"joint_{n}", getattr(a, f"joint_{n}") or a.joint_all)
    a.joint_verify = a.joint_verify or a.joint_window
    a.joint_polish = a.joint_polish or a.joint_mfs
    return a


def main():
    a = parse_args()
    with tempfile.TemporaryDirectory(prefix="fpopt_") as wd:
        best, cost, log = optimize(a.netlist, a.library, a.cost_function, wd, a.model,
                                   top_k=a.topk, time_limit=a.time,
                                   search_time=a.time if a.search is None else a.search,
                                   search_seed=a.seed, search_adaptive=not a.no_adaptive,
                                   gate_frac=a.gate_frac, start=a.start,
                                   search_mode=a.search_mode, map_dch=a.map_dch, gs_select=a.gs_select,
                                   gs_extra=tuple(x for x in a.gs_extra.split(",") if x),
                                   action_space=a.action_space, joint_select=a.joint_select,
                                   joint_sweep=a.joint_sweep, joint_subst=a.joint_subst or a.joint_probe,
                                   joint_probe=a.joint_probe, joint_shatter=a.joint_shatter,
                                   joint_region=a.joint_region, joint_xover=a.joint_xover,
                                   joint_iso=a.joint_iso, joint_mfs=a.joint_mfs,
                                   joint_staged=a.joint_staged,
                                   joint_opening=a.joint_opening, joint_deep=a.joint_deep,
                                   joint_auto_window=a.joint_auto_window,
                                   **{f"joint_{n}": getattr(a, f"joint_{n}") for n in JOINT_ALL})
        write_output(best, a.output)
    for t, what, c in log.events:
        print(f"[{t:8.1f}s] best={c:.6g}  {what}")
    print(f"SEARCH_END cost={log.search_end_cost:.6f}")
    print(f"final cost = {cost:.6f}")
    if a.trace:
        dump_trace(a, log, cost)


def dump_trace(a, log, cost):
    """Save every evaluated step so the run can be plotted (experiments/plot_trace.py)."""
    tr = {"netlist": a.netlist, "cost_function": a.cost_function, "final": cost,
          "search_mode": a.search_mode, "search_end_cost": log.search_end_cost, "seed": a.seed,
          "events": log.events, "search_start": log.search_start, "gsearch_start": log.gsearch_start,
          "search": None, "gsearch": None, "map_dch": a.map_dch, "gs_select": a.gs_select,
          "gs_extra": a.gs_extra, "action_space": a.action_space,
          "joint_select": a.joint_select, "joint_sweep": a.joint_sweep,
          "joint_subst": a.joint_subst or a.joint_probe, "joint_probe": a.joint_probe,
          "joint_shatter": a.joint_shatter, "joint_region": a.joint_region,
          "joint_xover": a.joint_xover, "joint_iso": a.joint_iso, "joint_all": a.joint_all,
          "joint_mfs": a.joint_mfs, "joint_staged": a.joint_staged,
          "joint_deep": a.joint_deep, "joint_auto_window": a.joint_auto_window, "submit": a.submit,
          # joint_window is the flag; with joint_auto_window the window was really on iff joint["window"] is not {}
          **{f"joint_{n}": getattr(a, f"joint_{n}") for n in JOINT_ALL}, "joint": None}
    if log.search is not None:   # (t, move, cost, accepted), t relative to search_start
        s = log.search
        tr["search"] = {"steps": [list(x[:4]) + list(x[4:]) for x in s.steps], "move_stats": s.move_stats,
                        "basins": s.basins.events, "kicks": s.kicks,
                        "archive_snapshots": getattr(s, "archive_snapshots", None)}
    if log.gsearch is not None:  # (t, move, k, cost, accepted), t relative to gsearch_start
        tr["gsearch"] = {"steps": log.gsearch.steps, "move_stats": log.gsearch.move_stats,
                         "bandit_trace": log.gsearch.bandit_trace}
    if log.joint is not None:
        j = log.joint
        tr["joint"] = {"steps": j.steps, "best_trace": j.best_trace, "group_probs": j.group_probs,
                       "op_probs": j.op_probs, "group_time": j.group_time, "kicks": j.kicks,
                       "basins": j.basins, "recipe": j.recipe, "impl_counts": j.impl_counts,
                       "probe": j.probe, "probe_info": j.probe_info, "xstats": j.xstats,
                       "archive": j.archive, "polish": j.polish, "mfs": j.mfs, "window": j.window,
                       "verify": j.verify, "proven_trace": j.proven_trace, "proven_cost": j.proven_cost,
                       "multistart": j.multistart, "final": j.final}
    with open(a.trace, "w") as f:
        json.dump(tr, f)


if __name__ == "__main__":
    main()
