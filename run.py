from pathlib import Path
import sys, os, time, shutil, json, resource, random
from types import SimpleNamespace

root = Path(__file__).resolve().parent
if not (root / "team/fpopt").is_dir():
    raise SystemExit("Missing team/fpopt. See README.md for dependency setup.")
sys.path[:0] = [str(root / "tools/multistart"), str(root / "tools"), str(root / "team")]
os.environ.setdefault("EDA_ABC", str(root / "third_party/cada0005/SA/engine/abc/abc"))
from live import trial, validate, save_json, physical_cpus, RELEASE
from fpopt.lib import Library
from fpopt.estimator import Estimator
from fpopt.netlist import read_verilog, write_verilog
from fpopt.descent import common_cells
from fpopt.gatesearch import apply_move
from fpopt.polish import greedy_polish

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def refine(base, case, s, budget, cpu):
    d, e = case.split("_")
    orig = RELEASE / f"netlists/design{d}.v"
    est = RELEASE / f"cost_estimators/cost_estimator_{e}"
    path = base / case / "AdaptivePhase"
    info = json.loads((path / "result.json").read_text())
    snap = path / "best.v"
    used = info["elapsed"]
    c = info["cost"]
    name = "AdaptivePhaseBuf"
    dest = path.parent / name
    dest.mkdir(exist_ok=True)
    begin = time.monotonic()
    lib = Library(str(RELEASE / "lib/lib1.json"))
    nl = read_verilog(snap, lib.cell_types)
    score = Estimator(str(est), lib.path, str(dest))
    rng = random.Random(s)
    cells = common_cells(nl, {k: z[0].name for k, z in lib.by_type.items()})

    def edit(n, op, k):
        return apply_move(n, op, k, lib, cells, rng, None)

    ops = ("bufdel",)
    stop = lambda: time.monotonic() - begin >= min(30.0, budget - used - 2.0)
    cand, c2, n = greedy_polish(nl, c, ops, edit, score, rng, stop=stop)
    if c2 < c:
        (dest / "best.v").write_text(write_verilog(cand))
    else:
        shutil.copyfile(snap, dest / "best.v")
    t = time.monotonic() - begin
    late = used + t > budget
    if late:
        shutil.copyfile(snap, dest / "best.v")
        c2 = c
    verified = validate(dest / "best.v", orig, est)
    assert c2 == verified, (c2, verified)
    save_json(
        dest / "result.json",
        dict(
            case=case,
            arm=name,
            seed=s,
            cpu=cpu,
            cost=verified,
            cec="equivalent",
            elapsed=used if late else used + t,
            base=c,
            late=late,
            tail=t,
            evals=n,
            estimator_s=score.time_spent,
            calls=score.n_calls,
        ),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="One adaptive search with Group Phase and final buffer deletion"
    )
    p.add_argument("case", choices=[f"{i}_{e}" for i in range(1, 7) for e in range(1, 9)])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seconds", type=int, default=10800)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu", type=int, default=physical_cpus()[0])
    opt = p.parse_args()
    base = opt.out.resolve()
    os.sched_setaffinity(0, {opt.cpu})
    base.mkdir(parents=True, exist_ok=False)
    (base / "solver").symlink_to(
        (root / "runs/multistart/build_adaptive/solver").resolve(strict=True)
    )
    args = SimpleNamespace(seconds=opt.seconds, seed=opt.seed, out=base, phase_arm="AdaptivePhase")
    trial((opt.case, "Adaptive", args))
    refine(base, opt.case, opt.seed, opt.seconds, opt.cpu)
    dest = base / opt.case / "AdaptivePhaseBuf"
    print(dest / "best.v")
    print((dest / "result.json").read_text())
