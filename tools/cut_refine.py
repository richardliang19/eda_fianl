"""Use estimator feedback to accept phase changes in batches, splitting failed batches."""

import csv
import os
import shutil
from statistics import median
import time

import outer2
import synth_est
from champion_edit_compare import RELEASE, rescore, verify
from phase_moves import phase_plan, apply_phases


def library(bench, uniform):
    # Positive additive proxy. Official estimator decides actual acceptance.
    kinds = {n: v["type"] for n, v in bench.cells.items()}
    cells = {t: min((n for n in kinds if kinds[n] == t), key=bench.marg.get) for t in outer2.TYPES}
    typical = median(bench.marg[n] for n in cells.values()) or 1.0
    price = {n: 1.0 if uniform else max(0.05, round(v / typical, 6)) for n, v in bench.marg.items()}
    return kinds, cells, price


def solve(job):
    cpu, row, args = job
    os.sched_setaffinity(0, {cpu})
    case = row["case"]
    d, e = map(int, case.split("_"))
    est = RELEASE / f"cost_estimators/cost_estimator_{e}"
    design = RELEASE / f"netlists/design{d}.v"
    source, baseline = row["source"], row["cost"]
    folder = args.out / case
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    module, ins, outs, gates = synth_est.parse_netlist(source)
    assert (module, ins, outs) == synth_est.parse_netlist(design)[:3]
    bench = outer2.Bench("official", (d, e))
    try:
        kinds, cells, price = library(bench, args.uniform)
        assert all(c in kinds or c == "__assign__" for c, _, _ in gates)
        best = baseline
        before = len(gates)
        first = baseline
        proposed = accepted = queries = 0
        trace = []
        for step in range(args.passes):
            batch = phase_plan(gates, outs, kinds, cells, price)
            if not batch:
                break
            proposed += len(batch)
            pass_input, kept = gates, []
            groups = [batch]
            prev = best
            while groups and queries < args.queries:
                group = groups.pop()
                proposal = apply_phases(pass_input, kept + group)
                score = bench.cost_net(ins, outs, proposal)
                queries += 1
                trace.append([step, len(group), len(proposal), score, int(score < best)])
                if score < best:
                    gates, best = proposal, score
                    kept.extend(group)
                    accepted += len(group)
                elif len(group) > 1 and not getattr(args, "no_split", False):
                    mid = len(group) // 2
                    groups.extend([group[mid:], group[:mid]])
                if queries == 1:
                    first = best
            if prev == best or queries >= args.queries:
                break
        saved = folder / "best.v"
        outer2.write_net(module, ins, outs, gates, saved)
        elapsed = time.monotonic() - start
        with (folder / "trace.csv").open("w") as f:
            csv.writer(f).writerows([["pass", "batch", "gates", "cost", "accepted"]] + trace)
        verify(design, saved, folder)
        assert rescore(est, saved, folder) == best
        result = dict(
            case=case,
            initial=baseline,
            first=first,
            best=best,
            reduction_pct=100 * (1 - best / baseline),
            historic=float(row["best_cost"]),
            gates_before=before,
            gates_after=len(gates),
            proposed=proposed,
            accepted=accepted,
            queries=queries,
            probes=bench.n_eval - queries,
            seconds=round(elapsed, 3),
            cec="equivalent",
        )
        print(case, result["reduction_pct"], accepted, proposed, elapsed, flush=True)
        return result
    finally:
        shutil.rmtree(bench.tmp)
