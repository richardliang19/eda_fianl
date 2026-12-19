import time, shutil
from types import SimpleNamespace
from opening_long import save_json
from cut_refine import solve, rescore


def phase_fork(path, cpu, case, prefix, seconds, design, estimator, arm="F"):
    from live import validate

    if prefix is None:
        raise RuntimeError("E prefix unavailable")
    target = path.parent / arm
    target.mkdir(exist_ok=True)
    snap = path / "prefix.v"
    start = time.monotonic()
    init = rescore(estimator, snap, target)
    prep = time.monotonic() - start
    args = SimpleNamespace(
        out=target, input="snapshot", uniform=False, move="phase", passes=3, queries=16
    )
    row = solve(
        (cpu, dict(case=case, source=snap, cost=init, champion_3h_cost=init, best_cost=init), args)
    )
    charge = prefix + prep + row["seconds"] + 0.001
    fallback = charge > seconds
    src = snap if fallback else target / case / "best.v"
    shutil.copyfile(src, target / "best.v")
    cost = validate(target / "best.v", design, estimator)
    assert cost == (init if fallback else row["best"])
    info = dict(
        case=case,
        arm=arm,
        cpu=cpu,
        elapsed=round(prefix if fallback else charge, 3),
        prefix_seconds=prefix,
        prefix_cost=init,
        phase_seconds=charge - prefix,
        over_budget=fallback,
        queries=row["queries"],
        accepted=row["accepted"],
        cost=cost,
        cec="equivalent",
    )
    save_json(target / "result.json", info)
