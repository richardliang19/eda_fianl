"""Probe circuits and the estimator fingerprint.

Every probe is a tiny netlist that isolates one effect (additivity, depth, timing
threshold, fanout, inverter penalty, constants, position).  Each one is evaluated with
the *task's* module name so that constraint-dependent behaviour is captured.  The
fingerprint is a fixed-length vector of log-ratios, independent of library size and of
the absolute cost scale.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .estimator import Estimator
from .lib import Library
from .netlist import CONST0, CONST1, Gate, Netlist

CHAIN_LENGTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
ADD_SIZES = (1, 2, 4, 8, 16, 32, 64)
FANOUTS = (1, 2, 4, 8, 16, 32)
POSITIONS = (0, 7, 15)          # first / middle / last gate of a 16-chain
LOAD_FO = 4                     # fanout of the loaded-cell probe


# --------------------------------------------------------------- probe builders
def _nl(module: str, ins: list[str], outs: list[str], gates: list[Gate]) -> Netlist:
    return Netlist(module, ins + outs, ins, outs, gates)


def single(module: str, cell: str, gtype: str) -> Netlist:
    if gtype in ("not", "buf"):
        return _nl(module, ["a"], ["o"], [Gate("g0", gtype, "o", ["a"], cell)])
    return _nl(module, ["a", "b"], ["o"], [Gate("g0", gtype, "o", ["a", "b"], cell)])


def parallel(module: str, cell: str, n: int) -> Netlist:
    """n independent 2-input gates, each with its own inputs and output."""
    ins, outs, gates = [], [], []
    for i in range(n):
        ins += [f"a{i}", f"b{i}"]
        outs.append(f"o{i}")
        gates.append(Gate(f"g{i}", "and", f"o{i}", [f"a{i}", f"b{i}"], cell))
    return _nl(module, ins, outs, gates)


def chain(module: str, cell: str, n: int, swap: tuple[int, str] | None = None) -> Netlist:
    """Linear AND chain of n gates (depth n); optionally gate ``swap[0]`` uses cell ``swap[1]``."""
    ins = ["x0"] + [f"t{i}" for i in range(n)]
    gates, prev = [], "x0"
    for i in range(n):
        out = "o" if i == n - 1 else f"y{i}"
        c = swap[1] if swap and swap[0] == i else cell
        gates.append(Gate(f"g{i}", "and", out, [prev, f"t{i}"], c))
        prev = out
    return _nl(module, ins, ["o"], gates)


def tree(module: str, cell: str, n_leaves: int, const: str | None = None) -> Netlist:
    """Balanced AND tree over n_leaves inputs (n_leaves-1 gates, depth log2).
    ``const`` replaces the second leaf by a literal constant."""
    level = [f"x{i}" for i in range(n_leaves)]
    ins = list(level)
    if const:
        level[1] = const
        ins.remove("x1")
    gates, k = [], 0
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            out = "o" if len(level) == 2 else f"y{k}"
            gates.append(Gate(f"g{k}", "and", out, [level[i], level[i + 1]], cell))
            nxt.append(out)
            k += 1
        level = nxt
    return _nl(module, ins, ["o"], gates)


def fanout(module: str, drv_cell: str, buf_cell: str, k: int, shared: bool) -> Netlist:
    """One AND driving k buffers (shared=True) vs. k buffers on independent inputs."""
    gates = [Gate("gd", "and", "d", ["a", "b"], drv_cell)]
    ins, outs = ["a", "b"], ["od"]
    gates.append(Gate("gdo", "buf", "od", ["d"], buf_cell))
    for i in range(k):
        src = "d" if shared else f"i{i}"
        if not shared:
            ins.append(f"i{i}")
        gates.append(Gate(f"b{i}", "buf", f"o{i}", [src], buf_cell))
        outs.append(f"o{i}")
    return _nl(module, ins, outs, gates)


def loaded(module: str, cell: str, gtype: str, load_cell: str, k: int = LOAD_FO) -> Netlist:
    """One gate of ``cell`` driving k load buffers (exposes load/drive-dependent cost)."""
    ins = ["a"] if gtype in ("not", "buf") else ["a", "b"]
    gates = [Gate("gd", gtype, "d", list(ins), cell)]
    outs = []
    for i in range(k):
        gates.append(Gate(f"l{i}", "buf", f"o{i}", ["d"], load_cell))
        outs.append(f"o{i}")
    return _nl(module, ins, outs, gates)


def inverters(module: str, kind: str, cell: str, n: int = 16) -> Netlist:
    """n parallel inverters realised as not(a), nand(a,a) or nor(a,a)."""
    gates = []
    for i in range(n):
        ins = [f"a{i}"] if kind == "not" else [f"a{i}", f"a{i}"]
        gates.append(Gate(f"g{i}", kind, f"o{i}", ins, cell))
    return _nl(module, [f"a{i}" for i in range(n)], [f"o{i}" for i in range(n)], gates)


# ------------------------------------------------------------------ fingerprint
@dataclass
class Fingerprint:
    features: dict[str, float]
    ref_cell: dict[str, str]                 # cheapest single-gate cell per type
    single_cost: dict[str, float]            # cell name -> single-gate cost
    offset: float                            # estimated constant cost offset
    raw: dict[str, float] = field(default_factory=dict)
    n_evals: int = 0
    loaded_cost: dict[str, float] = field(default_factory=dict)   # cell -> cost driving LOAD_FO buffers

    def vector(self, names: list[str]) -> list[float]:
        return [self.features.get(n, 0.0) for n in names]


def _lr(a: float, b: float) -> float:
    """Safe log ratio."""
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0 or b <= 0:
        return 0.0
    return math.log(a / b)


def _rel(a: float, b: float, c0: float) -> float:
    """Offset- and scale-invariant contrast of a vs b, measured against baseline c0.

    Equals (a-b)/max(|a-c0|, |b-c0|), bounded in [-2, 2].  A constant cost offset or a
    positive cost scale leaves it unchanged, which keeps estimators whose cost hovers
    around 1.00x (offset-dominated) as distinguishable as large-cost ones.
    """
    vals = (a, b, c0)
    if not all(math.isfinite(v) for v in vals):
        return 0.0
    den = max(abs(a - c0), abs(b - c0))
    return (a - b) / den if den > 1e-9 * max(1.0, abs(c0)) else 0.0


def _shape(cs: list[float], idx: int) -> float:
    """Normalised position of cs[idx] between cs[0] and cs[-1] (offset/scale free)."""
    den = cs[-1] - cs[0]
    return (cs[idx] - cs[0]) / den if abs(den) > 1e-9 * max(1.0, abs(cs[0])) else 0.0


def _linfit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    icpt = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (icpt + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return slope, icpt, r2


def fingerprint(est: Estimator, lib: Library, module: str, design_depth: int | None = None,
                groups: tuple[str, ...] = ("cell", "add", "depth", "chain", "fanout",
                                           "inv", "const", "pos", "load")) -> Fingerprint:
    calls0 = est.n_calls
    raw: dict[str, float] = {}
    f: dict[str, float] = {}

    def ev(key: str, nl: Netlist) -> float:
        raw[key] = c = est.cost(nl)
        return c

    # P8: every cell alone -> reference cell per type and per-type spread
    single_cost: dict[str, float] = {}
    for c in lib.cells:
        single_cost[c.name] = ev(f"cell:{c.name}", single(module, c.name, c.type))
    ref = {t: min(cs, key=lambda c: single_cost[c.name]).name for t, cs in lib.by_type.items()}
    cmin = {t: single_cost[ref[t]] for t in ref}

    # P9: every cell under load -> drive/load-dependent cost (invisible to single-gate probes)
    loaded_cost: dict[str, float] = {}
    if "load" in groups:
        load_buf = ref["buf"]
        for c in lib.cells:
            loaded_cost[c.name] = ev(f"load:{c.name}", loaded(module, c.name, c.type, load_buf))
        single_ref = dict(ref)
        ref = {t: min(cs, key=lambda c: (single_cost[c.name] + loaded_cost[c.name], single_cost[c.name])).name
               for t, cs in lib.by_type.items()}
        lspread = {t: _lr(max(loaded_cost[c.name] for c in cs), min(loaded_cost[c.name] for c in cs))
                   for t, cs in lib.by_type.items()}
        sspread = {t: _lr(max(single_cost[c.name] for c in cs), min(single_cost[c.name] for c in cs))
                   for t, cs in lib.by_type.items()}
        f["load_spread_mean"] = sum(lspread.values()) / len(lspread)
        f["load_spread_max"] = max(lspread.values())
        f["load_extra_spread"] = sum(lspread[t] - sspread[t] for t in lspread) / len(lspread)
        f["load_reorder"] = sum(ref[t] != single_ref[t] for t in ref) / len(ref)
        f["load_gain"] = sum(_lr(loaded_cost[single_ref[t]], loaded_cost[ref[t]]) for t in ref) / len(ref)
    and_c, buf_c = ref["and"], ref["buf"]

    # P0 / P1: additivity and constant offset
    sizes = ADD_SIZES if "add" in groups else (1, 2)
    add = [ev(f"add:{n}", parallel(module, and_c, n)) for n in sizes]
    slope, icpt, r2 = _linfit(list(sizes), add)
    offset = max(0.0, icpt) if math.isfinite(icpt) else 0.0
    if "add" in groups:
        f["add_loglog"] = _linfit([math.log(n) for n in sizes], [math.log(max(c, 1e-12)) for c in add])[0]
        f["add_r2"] = r2
        f["add_offset_frac"] = offset / add[0] if add[0] > 0 else 0.0
        f["add_marginal_frac"] = slope / add[0] if add[0] > 0 else 0.0
        f["add_shape8"] = _shape(add, sizes.index(8))
    c0 = add[0]                     # baseline: one AND gate

    if "cell" in groups:
        spreads = [_lr(max(single_cost[c.name] for c in cs), cmin[t]) for t, cs in lib.by_type.items()]
        f["cell_spread_mean"] = sum(spreads) / len(spreads)
        f["cell_spread_max"] = max(spreads)
        base = cmin["and"] - offset if cmin["and"] - offset > 0 else cmin["and"]
        for t in ("or", "nand", "nor", "xor", "xnor", "not", "buf"):
            v = cmin[t] - offset if cmin[t] - offset > 0 else cmin[t]
            f[f"cell_rel_{t}"] = _lr(v, base)
        # offset-free: spread of single-gate costs relative to the and/xor contrast
        f["cell_xor_vs_and_rel"] = _rel(cmin["xor"], cmin["and"], cmin["buf"])

    # P2: depth sensitivity at equal gate count
    if "depth" in groups:
        for n in (16, 32):
            ch = ev(f"chain:{n-1}", chain(module, and_c, n - 1))
            tr = ev(f"tree:{n}", tree(module, and_c, n))
            f[f"depth_chain_tree_{n}"] = _lr(ch, tr)
            f[f"depth_rel_{n}"] = _rel(ch, tr, c0)

    # P3: chain-length scan -> timing threshold
    if "chain" in groups:
        cs = [ev(f"chain:{L}", chain(module, and_c, L)) for L in CHAIN_LENGTHS]
        inc = [(cs[i + 1] - cs[i]) / (CHAIN_LENGTHS[i + 1] - CHAIN_LENGTHS[i]) for i in range(len(cs) - 1)]
        med = sorted(abs(x) for x in inc)[len(inc) // 2] or 1e-12
        jumps = [x / med for x in inc]
        f["chain_max_jump"] = math.log(max(1e-6, max(jumps)))
        thr = next((CHAIN_LENGTHS[i] for i, j in enumerate(jumps) if j > 3), None)
        f["chain_has_threshold"] = 1.0 if thr else 0.0
        f["chain_threshold_log"] = math.log(thr) if thr else math.log(CHAIN_LENGTHS[-1] * 2)
        if design_depth:
            f["chain_threshold_vs_design"] = f["chain_threshold_log"] - math.log(max(1, design_depth))
        f["chain_total_growth"] = _lr(cs[-1], cs[0])
        f["chain_vs_parallel_64"] = _lr(cs[CHAIN_LENGTHS.index(64)], raw.get("add:64", float("nan")))
        f["chain_shape16"] = _shape(cs, CHAIN_LENGTHS.index(16))
        f["chain_shape64"] = _shape(cs, CHAIN_LENGTHS.index(64))
        if "add:64" in raw:
            f["chain_vs_parallel_rel"] = _rel(cs[CHAIN_LENGTHS.index(64)], raw["add:64"], c0)

    # P4: fanout
    if "fanout" in groups:
        sh = [ev(f"fo:{k}", fanout(module, and_c, buf_c, k, True)) for k in FANOUTS]
        ind = [ev(f"fi:{k}", fanout(module, and_c, buf_c, k, False)) for k in FANOUTS]
        rel = [_lr(a, b) for a, b in zip(sh, ind)]
        f["fanout_rel_32"] = rel[-1]
        f["fanout_slope"] = _linfit([math.log(k) for k in FANOUTS], rel)[0]
        f["fanout_rel"] = _rel(sh[-1], ind[-1], sh[0])

    # P5: inverter realisations
    if "inv" in groups:
        n_not = ev("inv:not", inverters(module, "not", ref["not"]))
        f["inv_nand_vs_not"] = _lr(ev("inv:nand", inverters(module, "nand", ref["nand"])), n_not)
        f["inv_nor_vs_not"] = _lr(ev("inv:nor", inverters(module, "nor", ref["nor"])), n_not)
        f["inv_nand_rel"] = _rel(raw["inv:nand"], n_not, c0)

    # P6: constants
    if "const" in groups:
        base8 = ev("tree:8", tree(module, and_c, 8))
        f["const0_effect"] = _lr(ev("tree:8:c0", tree(module, and_c, 8, CONST0)), base8)
        f["const1_effect"] = _lr(ev("tree:8:c1", tree(module, and_c, 8, CONST1)), base8)
        f["const0_rel"] = _rel(raw["tree:8:c0"], base8, c0)

    # P7: position sensitivity of a cell swap inside a 16-chain
    if "pos" in groups:
        alt = max(lib.by_type["and"], key=lambda c: single_cost[c.name]).name
        c16 = ev("chain:16", chain(module, and_c, 16))
        deltas = [_lr(ev(f"pos:{p}", chain(module, and_c, 16, (p, alt))), c16) for p in POSITIONS]
        mean_abs = sum(abs(d) for d in deltas) / len(deltas)
        f["pos_mean_delta"] = mean_abs
        f["pos_spread"] = (max(deltas) - min(deltas)) / mean_abs if mean_abs > 1e-9 else 0.0
        f["pos_first_vs_last_rel"] = _rel(raw[f"pos:{POSITIONS[0]}"], raw[f"pos:{POSITIONS[-1]}"], c16)

    return Fingerprint(f, ref, single_cost, offset, raw, est.n_calls - calls0, loaded_cost)


FEATURE_GROUPS = {
    "cell": ["cell_spread_mean", "cell_spread_max", "cell_xor_vs_and_rel"]
            + [f"cell_rel_{t}" for t in ("or", "nand", "nor", "xor", "xnor", "not", "buf")],
    "add": ["add_loglog", "add_r2", "add_offset_frac", "add_marginal_frac", "add_shape8"],
    "depth": ["depth_chain_tree_16", "depth_chain_tree_32", "depth_rel_16", "depth_rel_32"],
    "chain": ["chain_max_jump", "chain_has_threshold", "chain_threshold_log",
              "chain_threshold_vs_design", "chain_total_growth", "chain_vs_parallel_64",
              "chain_shape16", "chain_shape64", "chain_vs_parallel_rel"],
    "fanout": ["fanout_rel_32", "fanout_slope", "fanout_rel"],
    "inv": ["inv_nand_vs_not", "inv_nor_vs_not", "inv_nand_rel"],
    "const": ["const0_effect", "const1_effect", "const0_rel"],
    "pos": ["pos_mean_delta", "pos_spread", "pos_first_vs_last_rel"],
    "load": ["load_spread_mean", "load_spread_max", "load_extra_spread", "load_reorder", "load_gain"],
}
FEATURE_NAMES = [n for g in FEATURE_GROUPS.values() for n in g]
