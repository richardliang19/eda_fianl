"""Score structural openings using a common probe library and real estimator."""

import math, random, os, subprocess, time, hashlib, json, shutil
import outer2
from rescue import recover
from rlenv import POOL

FIRST = ["rewrite -z", "balance", "resub -K 8", "multi -m -F 16; sop; fx -z; strash"]
NEXT = ["refactor -z", "dc2", "resyn2", "compress2rs", "&get -n; &dch -f; &jf -K 6; &st; &put"]


def features(aig):
    # AIGER binary, combinational designs only. Ignore symbols and timestamps.
    with aig.open("rb") as f:
        header = f.readline()
        magic, m, i, l, o, a = header.split()[:6]
        m, i, l, o, a = map(int, (m, i, l, o, a))
        if magic != b"aig" or l or m != a + i:
            raise ValueError("unsupported AIG")
        outputs = [int(f.readline()) // 2 for _ in range(o)]
        data = f.read()
    pos = 0

    def varint():
        nonlocal pos
        value = shift = 0
        while True:
            b = data[pos]
            pos += 1
            value |= (b & 127) << shift
            if b < 128:
                return value
            shift += 7
            if shift > 63:
                raise ValueError("invalid AIG")

    fanout = [0] * (m + 1)
    level = [0] * (m + 1)
    inv = 0
    for j in range(i + 1, m + 1):
        x = 2 * j - varint()
        y = x - varint()
        inv += (x & 1) + (y & 1)
        x //= 2
        y //= 2
        fanout[x] += 1
        fanout[y] += 1
        level[j] = 1 + max(level[x], level[y])
    for j in outputs:
        fanout[j] += 1
    depth = max(level) or 1
    vals = fanout[i + 1 :]
    vec = [
        math.log1p(a),
        math.log1p(depth),
        sum(v > 1 for v in vals) / max(1, a),
        sum(v >= 4 for v in vals) / max(1, a),
        inv / max(1, 2 * a),
        sum(level) / max(1, a * depth),
    ]
    digest = hashlib.sha256(header + str(outputs).encode() + data[:pos]).hexdigest()
    return vec, digest


def select(cands, diverse):
    pool = sorted(cands, key=lambda x: x["cost"])
    if len(pool) < 3 or not diverse:
        return pool[:2]
    cols = list(zip(*(r["features"] for r in pool)))
    scale = [max(max(x) - min(x), 0.05) for x in cols]

    def score(r):
        dist = math.sqrt(
            sum(((x - y) / s) ** 2 for x, y, s in zip(pool[0]["features"], r["features"], scale))
            / len(scale)
        )
        # Keep a competitive alternative and reward distance from the first.
        return dist - 2 * math.log(r["cost"] / pool[0]["cost"])

    return [pool[0], max(pool[1:], key=score)]


def generate(
    work,
    path,
    case,
    design,
    solver,
    budget,
    epoch,
    seed,
    method,
    diverse,
    native_stop=False,
    adaptive=False,
    include_deep=True,
):
    start = time.monotonic()
    deadline = epoch + budget * 0.32
    rng = random.Random(128752 + seed)
    bench = outer2.Bench(
        "official", tuple(map(int, case.split("_"))), deadline=deadline, preserve_ports=True
    )
    seen = set()
    cands = []
    log = (path / "openings.jsonl").open("w")

    def evaluate(name, script, deep=False):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        row = dict(name=name, script=script)
        t = time.monotonic()
        try:
            loc = work / name
            loc.mkdir()
            aig = loc / "start.aig"
            blif = loc / "start.blif"
            cmd = f"source {outer2.ABCRC}; read_genlib {outer2.GEN}; read {design}; {script}; strash; write_aiger -s start.aig; write_blif start.blif"
            if deep:
                cmd = cmd.replace(
                    "strash; &get -n; &deepsyn",
                    "strash; write_aiger -s ports.aig; &get -n; &deepsyn",
                )
            cap = min(budget * 0.19, remaining * 0.85, 2100)
            env = dict(os.environ, MS_DEEP_CAP=str(cap))
            env.pop("MS_NATIVE_STOP", None)
            env.pop("MS_ADAPTIVE", None)
            if deep:
                row.update(native_stop=native_stop, cap=cap)
                if native_stop:
                    env["MS_NATIVE_STOP"] = "1"
                if adaptive:
                    env["MS_ADAPTIVE"] = "1"
                    row["adaptive"] = True
            args = [solver, "--deep", cmd] if deep else [outer2.ABC, "-c", cmd]
            with (path / (name + ".log")).open("w") as out:
                try:
                    subprocess.run(
                        args,
                        env=env,
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        cwd=loc,
                        timeout=remaining * 0.85 if deep else min(remaining, 20),
                        check=True,
                    )
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    if not deep or not (loc / "last.aig").is_file():
                        raise
                    recover(loc, design, max(0.01, deadline - time.monotonic()))
                    row["recovered"] = True
            if not blif.is_file():
                raise ValueError("missing opening")
            lines = blif.read_text().splitlines()
            assert lines[1].startswith(".model")
            lines[1] = ".model " + bench.module
            blif.write_text("\n".join(lines) + "\n")
            vec, fp = features(aig)
            row.update(features=vec, fingerprint=fp)
            if fp in seen:
                raise ValueError("duplicate")
            bench.structs[name] = str(aig)
            c, net = bench.evaluate(dict(outer2.default_x(), st=name, map="&nf -R 1000"))
            # A constant output may be written as assign by ABC. For readers
            # requiring a cell driver, materialize the same signal with BUF.
            if not math.isfinite(c) and net and any(g[0] == "__assign__" for g in net[2]):
                buf = min(
                    (n for n, cell in bench.cells.items() if cell["type"] == "buf"),
                    key=bench.marg.get,
                )
                net = (
                    net[0],
                    net[1],
                    [(buf if k == "__assign__" else k, x, y) for k, x, y in net[2]],
                )
                c = bench.cost_net(*net)
                row["materialized_assign"] = True
            if not math.isfinite(c) or c <= 0 or time.monotonic() >= deadline:
                raise ValueError("invalid or late mapping")
            outer2.write_net(bench.module, *net, str(loc / "screen.v"))
            row.update(cost=c)
            seen.add(fp)
            cands.append(row)
            return c
        except (ValueError, IndexError, AssertionError, subprocess.SubprocessError, OSError) as err:
            row["skip"] = str(err)[:120]
            return None
        finally:
            row["seconds"] = time.monotonic() - t
            print(json.dumps(row), file=log, flush=True)

    try:
        if method == "fixed":
            for n in ("a3", "b1", "b4"):
                evaluate(n, POOL[n])
        else:
            # A FlowTune-inspired prefix bandit. Equal candidate count for
            # uniform vs UCB. The second stage retains the best first prefix.
            n = [0] * 4
            total = [0.0] * 4
            scores = []
            for j in range(10):
                if time.monotonic() > epoch + 0.12 * budget:
                    break

                def bound(k):
                    return total[k] / n[k] + math.sqrt(2 * math.log(j) / n[k])

                if j < 4:
                    k = j
                elif method == "uniform":
                    k = rng.randrange(4)
                else:
                    k = max(range(4), key=bound)
                prefix = FIRST[k]
                if j >= 7 and method == "ucb" and scores:
                    prefix = min(scores)[1] + "; " + prefix
                suffix = rng.sample(NEXT, 2)
                cmd = "; ".join(
                    ["strash", prefix, *suffix, "map -a" if j % 2 == 0 else "dch -f; map"]
                )
                c = evaluate(f"p{j}_{k}", cmd)
                n[k] += 1
                if c:
                    scores.append((c, prefix))
                    total[k] += min(v[0] for v in scores) / c
        if include_deep:
            evaluate("c2", POOL["c2"], True)
        return select(cands, diverse), cands
    finally:
        log.close()
        shutil.rmtree(bench.tmp, ignore_errors=True)
