"""Shared probe and mapping routines."""

import os
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(__file__))
import synth_est

EDA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join(EDA, "release", "release")
ABC = os.environ.get(
    "EDA_ABC", os.path.join(EDA, "third_party", "cada0005", "SA", "engine", "abc", "abc")
)
GEN = os.path.join(EDA, "data", "generic.genlib")
TYPES = ["and", "or", "nand", "nor", "xor", "xnor", "not", "buf"]
FUNC = {
    "and": ("A*B", "NONINV"),
    "or": ("A+B", "NONINV"),
    "nand": ("!(A*B)", "INV"),
    "nor": ("!(A+B)", "INV"),
    "xor": ("A*!B+!A*B", "UNKNOWN"),
    "xnor": ("A*B+!A*!B", "UNKNOWN"),
    "not": ("!A", "INV"),
    "buf": ("A", "NONINV"),
}
EMU = {
    "not": [("nand", "1'b1"), ("nor", "1'b0"), ("xor", "1'b1"), ("xnor", "1'b0")],
    "buf": [("and", "1'b1"), ("or", "1'b0"), ("xor", "1'b0"), ("xnor", "1'b1")],
}
K = 256
ABCRC = os.path.join(EDA, "third_party", "cada0005", "SA", "engine", "abc", "abc.rc")


def write_net(module, ins, outs, gates, path):
    s = [
        f"module {module} ( {' , '.join(ins + outs)} );",
        f"  input {' , '.join(ins)} ;",
        f"  output {' , '.join(outs)} ;",
    ]
    nets = {o for _, _, o in gates} | {x for _, i, _ in gates for x in i}
    wires = sorted(nets - set(ins) - set(outs) - {"1'b0", "1'b1"})
    if wires:
        s.append(f"  wire {' , '.join(wires)} ;")
    for j, (c, inps, o) in enumerate(gates):
        if c == "__assign__":
            s.append(f"  assign {o} = {inps[0]} ;")
        else:
            s.append(f"  {c} q{j} ( {' , '.join(inps + [o])} );")
    s.append("endmodule")
    open(path, "w").write("\n".join(s) + "\n")


class Bench:
    def __init__(self, kind, case, deadline=None, preserve_ports=False):
        self.kind = kind
        self.deadline = deadline
        self.original_ports = None
        self.tmp = tempfile.mkdtemp(
            prefix=f"o2_{kind}_{case[0]}_{case[1]}_", dir=os.environ.get("EDA_TMP_ROOT", "/tmp")
        )
        if kind != "official":
            raise ValueError("Expected an official design and estimator")
        d, e = case
        self.lib = os.path.join(REL, "lib", "lib1.json")
        self.est = os.path.join(REL, "cost_estimators", f"cost_estimator_{e}")
        src0 = os.path.join(REL, "netlists", f"design{d}.v")
        self.module, ins, outs, _ = synth_est.parse_netlist(src0)
        if preserve_ports:
            self.original_ports = (ins, outs)
        _, self.cells = synth_est.load_lib(self.lib)
        self.structs = {"s0": src0}
        self.n_eval = 0
        self._probe()

    def time_limit(self, limit):
        if self.deadline is None:
            return limit
        return max(0.001, min(limit, self.deadline - time.monotonic()))

    # ---------------------------------------------------------------- cost
    def cost_net(self, ins, outs, gates):
        self.n_eval += 1
        p = os.path.join(self.tmp, "e.v")
        write_net(self.module, ins, outs, gates, p)
        r = subprocess.run(
            [self.est, "-library", self.lib, "-netlist", p, "-output", p + ".out"],
            capture_output=True,
            text=True,
            timeout=self.time_limit(600),
        )
        m = re.search(r"cost\s*=\s*([-\d.eE+]+)", r.stdout)
        return float(m.group(1)) if m else float("inf")

    def _probe(self):
        # 官方 estimator 對「零顆閘」的電路會失敗（回傳 inf），所以基準改成 1 顆：邊際 = (K 顆 − 1 顆)/(K−1)
        self.marg = {}
        for n, cl in self.cells.items():
            ins = ["a"] if cl["type"] in ("not", "buf") else ["a", "b"]
            c = []
            for k in (1, K):
                outs = [f"q{j}" for j in range(k)]
                c.append(self.cost_net(["a", "b"], outs, [(n, ins, q) for q in outs]))
            m = (c[1] - c[0]) / (K - 1)
            self.marg[n] = max(m, 0.0) if m == m and abs(m) < float("inf") else 0.0
        cheapest = {
            t: min(v for n, v in self.marg.items() if self.cells[n]["type"] == t) for t in TYPES
        }
        med = sorted(cheapest.values())[len(TYPES) // 2]
        self.banned = {t for t, v in cheapest.items() if v > 100 * med + 1e-12 and v > 0}
        pos = [
            v for n, v in self.marg.items() if v > 0 and self.cells[n]["type"] not in self.banned
        ]
        self.eps = min(pos) * 1e-3 if pos else 1e-6
        self.vtos = ["all"] + sorted({str(cl["data_3_i"]) for cl in self.cells.values()})
        self.fast_vt = min(
            {cl["data_3_i"] for cl in self.cells.values()},
            key=lambda v: sum(cl["data_2_f"] for cl in self.cells.values() if cl["data_3_i"] == v),
        )

    # ---------------------------------------------------------------- 一次評估
    def genlib(self, x, path):
        L = []

        def gate(name, t, a, f, ph, cl):
            d = x["dly"]
            L.append(
                f"GATE {name} {a:.6g} Y={f}; PIN * {ph} {cl['data_5_f']:.6g} 999 "
                f"{cl['data_2_f'] * d:.6g} {cl['data_1_f'] * d:.6g} {cl['data_2_f'] * d:.6g} {cl['data_1_f'] * d:.6g}"
            )

        vo = x.get("vto", "all")
        for n, cl in self.cells.items():
            t = cl["type"]
            if vo != "all" and cl["data_3_i"] != float(vo):
                continue
            a = (
                (self.marg[n] + self.eps)
                * x["m_" + t]
                * (x["vt"] if cl["data_3_i"] == self.fast_vt else 1.0)
                / self.eps
            )
            if t not in self.banned:
                f, ph = FUNC[t]
                gate(n, t, a, f, ph, cl)
            for bt, emus in EMU.items():
                if bt in self.banned:
                    for et, const in emus:
                        if t == et and et not in self.banned:
                            gate(f"{n}__{bt}", bt, a, FUNC[bt][0], FUNC[bt][1], cl)
        L += ["GATE ZERO 0 Y=CONST0;", "GATE ONE 0 Y=CONST1;"]
        open(path, "w").write("\n".join(L) + "\n")

    def read_structure(self, name):
        src = self.structs[name]
        if str(src).endswith(".aig"):
            return f"read_aiger {src}; strash"
        if name == "s0":
            return f"read {src}; strash"
        return f"read_genlib {GEN}; read -m {src}; strash"

    def map(self, x):
        g = os.path.join(self.tmp, "g.genlib")
        o = os.path.join(self.tmp, "o.v")
        self.genlib(x, g)
        if os.path.exists(o):
            os.remove(o)
        rd = self.read_structure(x["st"])
        if x.get("opt"):
            rd = f"source {ABCRC}; {rd}; {x['opt']}"
        m = f"&get -n; {x['map']}; &put" if x["map"].startswith("&") else x["map"]
        if x.get("map_post"):
            m += "; " + x["map_post"]
        try:
            subprocess.run(
                [ABC, "-c", f"{rd}; read_genlib {g}; {m}; write_verilog {o}"],
                capture_output=True,
                text=True,
                timeout=self.time_limit(getattr(self, "timeout", 1800)),
                cwd=self.tmp,
            )
        except subprocess.TimeoutExpired:
            return None
        if not os.path.exists(o):
            return None
        _, ins, outs, gates = synth_est.parse_netlist(o)
        G = []
        for c, i, out in gates:
            if c in ("ZERO", "ONE"):
                G.append(("__assign__", ["1'b0" if c == "ZERO" else "1'b1"], out))
            elif "__" in c and not c.startswith("__"):
                base, bt = c.rsplit("__", 1)
                const = dict(EMU[bt])[self.cells[base]["type"]]
                G.append((base, [i[0], const], out))
            elif c in self.cells or c == "__assign__":
                G.append((c, i, out))
            else:
                return None
        if self.original_ports is not None:
            from official_ports import restore

            return restore(ins, outs, G, *self.original_ports)
        return ins, outs, G

    # ---------------------------------------------------------------- 映射後處理
    def _pick(self, t, x):
        """t 類型中邊際 cost 最低的 cell（有限定 Vt 就只在該 Vt 裡挑）；t 被罰就用接常數的閘代替。"""
        vo = x.get("vto", "all")
        ok = lambda n: vo == "all" or self.cells[n]["data_3_i"] == float(vo)
        if t not in self.banned:
            c = [n for n in self.cells if self.cells[n]["type"] == t and ok(n)]
            return min(c, key=lambda n: self.marg[n]), None
        best = None
        for et, const in EMU.get(t, []):
            for n in self.cells:
                if self.cells[n]["type"] == et and et not in self.banned and ok(n):
                    if best is None or self.marg[n] < self.marg[best[0]]:
                        best = (n, const)
        return best

    def post(self, net, x):
        ins, outs, G = net
        G = [[c, list(i), o] for c, i, o in G]
        if x.get("cc", 0):
            # 常數鏈（概念來自冠軍程式，見 HANDOFF）：z 恆為 0，但輸入獨立假設的機率模型估成接近 1；
            # 每個 PI p 換成 or(p, z) → 功能不變，estimator 以為 p 幾乎不切換。
            # z = and(A, B)：A = or(x,x) 再接 n 顆 or(a,a)（實際 = x），B = nand(x,x) 再接 n 顆（實際 = !x）；
            # 估計機率每層把 1−p 平方（0.25 → 0.0625 → 0.004 …），鏈本身的切換率總和約 1。
            # （第一版用 nor/and 開頭，估計機率先掉到 0.125 才爬回 1，鏈本身切換率約 2 倍：cf5 1.000338 → 1.000153）
            NAND, AND, OR = self._pick("nand", x), self._pick("and", x), self._pick("or", x)
            if None in (NAND, AND, OR) or any(v[1] for v in (NAND, AND, OR)):
                return ins, outs, [tuple(g) for g in G]
            x0, n = ins[0], int(x["cc"])
            ch = [[OR[0], [x0, x0], "_cza0"], [NAND[0], [x0, x0], "_czb0"]]
            for br in "ab":
                for j in range(1, n + 1):
                    ch.append([OR[0], [f"_cz{br}{j - 1}", f"_cz{br}{j - 1}"], f"_cz{br}{j}"])
            z = "_cz"
            ch.append([AND[0], [f"_cza{n}", f"_czb{n}"], z])
            ren = {}
            for p in ins:
                ch.append([OR[0], [p, z], f"_pc_{len(ren)}"])
                ren[p] = f"_pc_{len(ren)}"
            for g in G:
                g[1] = [ren.get(v, v) for v in g[1]]
            G = ch + G
        F = int(x.get("fb", 0))
        if F >= 2:
            # buffer 樹：扇出 > F 的線分組，每組由一顆 buffer 推（PI、常數是理想驅動，不用分；PO 留在原線上）
            BUF = self._pick("buf", x)
            if BUF is not None:
                sinks = {}
                for gi, g in enumerate(G):
                    for pi, v in enumerate(g[1]):
                        sinks.setdefault(v, []).append((gi, pi))
                po = set(outs)
                k = 0
                for v, S in list(sinks.items()):
                    if v in ins or v.startswith("1'b"):
                        continue
                    level = S
                    budget = F - (1 if v in po else 0)
                    while len(level) > max(budget, 1):
                        nxt = []
                        for a in range(0, len(level), F):
                            w = f"_fb{k}"
                            k += 1
                            for gi, pi in level[a : a + F]:
                                G[gi][1][pi] = w
                            G.append([BUF[0], [v] + ([BUF[1]] if BUF[1] else []), w])
                            nxt.append((len(G) - 1, 0))
                        level = nxt
        return ins, outs, [tuple(g) for g in G]

    def evaluate(self, x):
        net = self.map(x)
        if net is None:
            return float("inf"), None
        net = self.post(net, x)
        return self.cost_net(*net), net


def default_x():
    x = {"m_" + t: 1.0 for t in TYPES}
    x.update(vt=1.0, dly=0.1, map="map -a", st="s0", cc=0, vto="all", fb=0)
    return x
