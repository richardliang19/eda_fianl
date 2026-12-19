"""A single CPU and wall-clock deadline shared by resident native SA processes."""

import sys, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[0:0] = [str(HERE.parent), str(HERE.parent / "choice")]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["EDA_TMP_ROOT"] = "/tmp"
import csv, json, time, math, shutil, tempfile, signal, subprocess, traceback, resource
from champion_native_search import (
    CHAMPION,
    RELEASE,
    ROOT,
    save_json,
    solver_environment,
    physical_cpus,
    pin_worker,
    verify,
    rescore,
    parse_netlist,
)
from openings import generate
from policy import pick, INF
from phase import phase_fork

BASE = ROOT / "runs/multistart"
# schedule, generator, distance bonus, type of transfer
ARMS = {
    "A": ("single", "none", False, ""),
    "B": ("single", "none", False, ""),
    "RR": ("rr", "fixed", False, ""),
    "Greedy": ("greedy", "fixed", False, ""),
    "Bet": ("bet", "fixed", False, ""),
    "GP": ("gp", "fixed", False, ""),
    "Diverse": ("gp", "fixed", True, ""),
    "Uniform": ("gp", "uniform", True, ""),
    "Flow": ("gp", "ucb", True, ""),
    "Cmd": ("gp", "ucb", True, "cmd"),
    "Weights": ("gp", "ucb", True, "lib"),
    "Coop": ("gp", "ucb", True, "both"),
}


def validate(net, design, est):
    if parse_netlist(design)[:3] != parse_netlist(net)[:3]:
        raise ValueError("bad port order")
    verify(design, net, net.parent)
    cost = rescore(est, net, net.parent)
    if not 0 < cost < INF:
        raise ValueError(cost)
    return cost


clock = time.monotonic


class Branch:
    def __init__(self, name, work, path, cmd, env):
        self.name = name
        self.folder = work / name
        self.folder.mkdir(exist_ok=True)
        self.best = self.folder / "best.v"
        self.log = path / (name + ".solver.log")
        self.cmd = cmd + ["-output", self.best]
        self.env = env.copy()
        (self.folder / "test").symlink_to(CHAMPION / "test")
        if name != "root":
            self.env.update(EDA_SA_OPENING_BLIF=str(self.folder / "start.blif"))
        self.active = 0.0
        self.proc = None
        self.stamp = None
        self.score = INF
        self.sent = {}

    def closed(self):
        return self.proc is not None and self.proc.poll() is not None

    def advance(self, limit):
        start = clock()
        if self.proc is None:
            with self.log.open("w") as log:
                self.proc = subprocess.Popen(
                    self.cmd,
                    cwd=self.folder,
                    env=self.env,
                    start_new_session=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        else:
            os.killpg(self.proc.pid, signal.SIGCONT)
        try:
            self.proc.wait(timeout=max(0.001, limit - clock()))
        except subprocess.TimeoutExpired:
            try:
                # During vfork the parent cannot stop until the child execs.
                # Stop the leader first so the child can finish that transition.
                os.kill(self.proc.pid, signal.SIGSTOP)
                stop_deadline = clock() + 15.0
                while True:
                    pid, status = os.waitpid(self.proc.pid, os.WUNTRACED | os.WNOHANG)
                    if pid:
                        if os.WIFSTOPPED(status):
                            os.killpg(pid, signal.SIGSTOP)
                        else:
                            self.proc.returncode = os.waitstatus_to_exitcode(status)
                        break
                    if clock() >= stop_deadline:
                        raise TimeoutError(f"{self.name}: solver did not pause")
                    time.sleep(0.001)
            except (ProcessLookupError, ChildProcessError):
                self.proc.poll()
        self.active += clock() - start

    def update(self, est):
        if not self.best.is_file():
            return
        stat = self.best.stat()
        stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if stamp != self.stamp and stat.st_size:
            score = rescore(est, self.best, self.folder)
            self.stamp = stamp
            if 0 < score < INF:
                self.score = score

    def exchange(self, others, mode):
        sent = []
        for kind in ("cmd", "lib") if mode == "both" else [mode] if mode else []:
            for d in sorted(others, key=lambda x: x.score):
                if d == self:
                    continue
                src = d.folder / (kind + ".out")
                if not src.exists():
                    continue
                data = src.read_bytes()
                if not data or data in self.sent.get(kind, set()):
                    continue
                (self.folder / (kind + ".in")).write_bytes(data)
                self.sent.setdefault(kind, set()).add(data)
                sent.append(kind + "@" + d.name)
                break
        return sent

    def kill(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait()


def trial(job):
    case, arm, args = job
    (cpu,) = os.sched_getaffinity(0)
    path = args.out / case / arm
    if (path / "result.json").exists():
        return json.loads((path / "result.json").read_text())
    if path.exists():
        path.rename(path.with_name(arm + str(time.time_ns())))
    path.mkdir(parents=True)
    mode, method, diverse, transfer = ARMS[
        "Uniform" if arm in ("Long", "Adaptive", "NoDeep", "AdaptiveRR") else arm
    ]
    if arm == "AdaptiveRR":
        mode = "rr"
    budget = args.seconds
    d, e = case.split("_")
    design = RELEASE / f"netlists/design{d}.v"
    est = RELEASE / f"cost_estimators/cost_estimator_{e}"
    solver = args.out / "solver"
    cmd = [solver, "-library", RELEASE / "lib/lib1.json", "-netlist", design, "-cost_function", est]
    info = dict(case=case, arm=arm, cpu=cpu, seed=args.seed, started=time.strftime("%F %T"))
    save_json(path / "status.json", dict(info, stage="starting"))
    fork = "F" if arm == "Coop" else getattr(args, "phase_arm", None)
    prefix = None
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ms_") as tmp:
        work = Path(tmp)
        epoch = clock()
        env = solver_environment(
            "fixed" if arm == "B" else "original",
            args.seed,
            budget * 7000 / 10800,
            budget * 10600 / 10800,
        )
        for key in ("MS_MIGRATE", "MS_DEEP_CAP", "EDA_CHOICE"):
            env.pop(key, None)
        env["MS_EPOCH"] = str(round(epoch * 1e9))
        if transfer:
            env["MS_MIGRATE"] = "1"
        end = epoch + budget
        q = budget / 40
        split = end - min(60, budget * 0.20)
        best = INF
        result = path / "best.v"

        def accept(c, src, name):
            nonlocal best
            if c < best and clock() < end:
                shutil.copyfile(src, work / "new.v")
                if clock() >= end:
                    return
                (work / "new.v").replace(work / "record.v")
                best = c
                info["winner"] = name

        selected = []
        if mode != "single":
            selected, candidates = generate(
                work,
                path,
                case,
                design,
                solver,
                budget,
                epoch,
                args.seed,
                method,
                diverse,
                native_stop=arm == "Long",
                adaptive=arm in ("Adaptive", "AdaptiveRR"),
                include_deep=arm != "NoDeep",
            )
            for r in candidates:
                accept(r["cost"], work / r["name"] / "screen.v", "screen_" + r["name"])
        names = ["root"] + [r["name"] for r in selected]
        branches = [Branch(n, work, path, cmd, env) for n in names]
        info.update(openings=" ".join(names), generation=round(clock() - epoch, 3))
        H = {n: [] for n in names}
        locked = None
        step = 0
        events = []
        expired = []
        try:
            with (path / "trace.jsonl").open("w") as trace:
                # One branch runs at a time. Pause the whole group, including
                # ABC subprocesses and estimator calls. Use a common wall clock.
                while clock() < end - 5.05:
                    live = {b.name: b for b in branches if not b.closed()}
                    if not live:
                        break
                    warm = [
                        n for n in live if len(H[n]) < 2 or (H[n][-1][1] == INF and len(H[n]) < 4)
                    ]
                    if warm:
                        name = min(warm, key=lambda n: len(H[n]))
                    else:
                        name = pick(mode, {k: H[k] for k in live}, q, end - clock(), step, locked)
                        if mode == "bet":
                            locked = name
                    b = live[name]
                    sent = b.exchange(branches, transfer)
                    cut = min(end - 5.0, clock() + q)
                    # Save a prefix for the separately charged refinement fork.
                    if fork and prefix is None and clock() >= split and best < INF:
                        shutil.copyfile(work / "record.v", path / "prefix.v")
                        prefix = clock() - epoch
                    if fork and prefix is None and cut >= split:
                        b.advance(split)
                        b.update(est)
                        accept(b.score, b.best, b.name)
                        if best < INF:
                            shutil.copyfile(work / "record.v", path / "prefix.v")
                            prefix = clock() - epoch
                        if not b.closed() and cut - clock() > 0.02:
                            b.advance(cut)
                    else:
                        b.advance(cut)
                    b.update(est)
                    accept(b.score, b.best, b.name)
                    if clock() >= end and b.best.is_file():
                        # The checkpoint was produced before the limit. Ranking
                        # after the deadline is forbidden, so flag a late read.
                        expired.append(name)
                    H[name].append((b.active, b.score))
                    event = dict(
                        i=step,
                        t=round(clock() - epoch, 3),
                        name=name,
                        active=round(b.active, 3),
                        cost=b.score if b.score < INF else None,
                        best=best if best < INF else None,
                        sent=sent,
                        code=b.proc.poll(),
                    )
                    print(json.dumps(event), file=trace, flush=True)
                    events.append(event)
                    save_json(path / "status.json", dict(info, stage="search", **event))
                    step += 1
        finally:
            for b in branches:
                b.kill()
        if best == INF:
            raise RuntimeError("no scored candidate")
        shutil.copyfile(work / "record.v", result)
        if fork and prefix is None and clock() < split:
            shutil.copyfile(result, path / "prefix.v")
            prefix = clock() - epoch
        for b in branches:
            src = b.folder / "exchange.csv"
            if src.exists():
                shutil.copyfile(src, path / (b.name + ".exchange.csv"))
        info["not_started"] = " ".join(b.name for b in branches if b.proc is None)
        info["errors"] = " ".join(
            f"{b.name}={b.proc.returncode}"
            for b in branches
            if b.proc and b.proc.returncode not in (0, -9)
        )
        info["active_s"] = {b.name: round(b.active, 3) for b in branches}
        info["switches"] = sum(x["name"] != y["name"] for x, y in zip(events, events[1:]))
        info["slices"] = step
        info["late_reads"] = len(expired)
        info["elapsed"] = round(clock() - epoch, 3)
    save_json(path / "status.json", dict(info, stage="verify"))
    final = validate(result, design, est)
    if final != best:
        raise ValueError(f"rescore {final} vs {best}")
    moves = [r for f in path.glob("*.exchange.csv") for r in csv.reader(f.open()) if len(r) == 4]
    for kind in ("cmd", "lib"):
        trials = [r for r in moves if r[0] == kind]
        info[kind + "_trials"] = len(trials)
        info[kind + "_wins"] = sum(0 < float(r[2]) < float(r[3]) for r in trials)
    info.update(cost=final, cec="equivalent")
    if fork:
        try:
            phase_fork(path, cpu, case, prefix, budget, design, est, arm=fork)
        except Exception:
            (path / "phase_error.txt").write_text(traceback.format_exc())
    save_json(path / "result.json", info)
    save_json(path / "status.json", dict(info, stage="complete"))
    return info
