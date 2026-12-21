"""Joint three-layer search (AIG, mapping, netlist) driven by a two-level dynamic bandit.

See docs/superpowers/specs/2026-12-14-joint-bandit-design.md.

State  = (AIG blif, recipe, netlist).  The recipe holds the replayable global knobs (mapper,
         genlib areas, cell per type, fanout-tree degree, [inverter policy, abcbuf N], [sweeps]); an AIG or
         mapping action re-maps the AIG and replays the recipe, a recipe or local action edits the
         netlist in place.
Choice = level 1 picks a group (aig / mapping / recipe / local), level 2 an operator in it; both
         are WindowBandits (extreme credit over a sliding window, probability matching with a floor);
         select="uniform" replaces every choice by a uniform draw (ablation).
Reward = log-cost gain over the current state per second of the action.
Accept = simulated annealing on log cost; ILS stall rule (basin keep/restore + kick).

Two action spaces: "generic" (common circuit transformations only, no knowledge of the
estimator) and "informed" (adds what probing the black box suggested).
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import random
import shutil
import time
from collections import deque
from dataclasses import dataclass, field

from functools import lru_cache

from . import multistart as ms
from .abc import check_equiv, map_blif, map_with_genlib, optimize_to_blif, run_abc, transform_and_map
from .descent import common_cells, final_descent
from .estimator import Estimator
from .gatesearch import SWEEPABLE, apply_move
from .gatesearch import sweep as sweep_netlist
from .iso import BUF_FORMS, iso_on, iso_select, pi_fanout, pi_isolate
from .genlib import FUNC, GENLIB_MODES, PHASE, type_areas
from .kicks import COLLAPSE_MAX_GATES, kick_names, kick_script
from .lib import Library
from .liberty import abc_buffer, make_liberty
from .mfsmap import mfs_descent, new_mfs_stats, round_seconds
from .multistart import N_ELITES, Elites, diverse, fixed_seconds, openings
from .netlist import Netlist, undriven_nets
from .polish import PolishCache, greedy_polish, new_stats, retype, structure_key, timed, type_descent
from .post import buffer_fanout, replace_inverters
from .region import (N_REGIONS, cone, crossover, exclusive_region, partition_outputs, replace_region,
                     stitch, xover_assign)
from .strategies import MAPPERS, OPT_SCRIPTS
from .subst import apply_subst, enumerate_impls, impl_types, po_buffer_levels
from .verify import Verifier
from .window import SimResub, winresyn

GROUPS = ("aig", "mapping", "recipe", "local")
_GENERIC = {
    "aig": ("rw", "rf", "rs", "bal", "dc2", "gsyn", "fraig"),
    "mapping": ("mapper", "garea"),
    "recipe": ("typeall", "fanout"),
    "local": ("cell", "absorb", "split", "bufins", "bufdel", "dblinv", "dup", "rotate"),
}
_INFORMED_EXTRA = {"aig": (), "mapping": ("genlibmode",), "recipe": ("invpolicy", "abcbuf"), "local": ("inv2g",)}
FANOUT_K = (None, 2, 3, 4, 6, 8, 12)
PO_BUF_MAX = 4                 # recipe.po_buf_levels in 0..PO_BUF_MAX
SHATTER_TIMEOUT = 60.0         # ABC timeout of a shatter script (collapse / deepsyn can be slow)
ISO_FO = (1, 2, 3, 4, 6, 8)    # recipe.iso_min_fo values of the "iso" op (0 = off)
ISO_KDEPTH = (1, 8)            # recipe.iso_kdepth range
ISO_PROBE_FO = (1, 2, 4)       # iso_min_fo values probed (form or0, kdepth 6)
OPS2 = ("sopb", "dsdb", "gbal", "orch", "aigseq")      # more aig ops (ops2)
WINDOW_OPS = ("winresyn", "simresub")                  # in-place resynthesis (window)
POLISH_SHARE = 0.05            # one polish takes at most this share of the budget (large circuits)
MFS_SHARE = 0.15               # mfsmap: at most this share of the time elapsed so far ...
MFS_FREE = 0.02                # ... plus this share of the budget (so that the start state gets one)
MFS_NEAR = 1.02                # only for polished netlists within this factor of the current cost
MULTISTART_SHARE = 0.15        # of the budget, before the main loop
FINAL_SHARE = 0.15             # of the budget, after the main loop
PROOF_RESERVE = (60.0, 0.1)    # long proof of an undecided best: seconds / share of the budget, at most
MAX_UNDECIDED = 3              # simresub is given up after so many consecutive undecided proofs


def action_space(space: str, sweep: bool = False, subst: bool = False, shatter: bool = False,
                 region: bool = False, xover: bool = False, iso: bool = False,
                 ops2: bool = False, window_ops: bool = False) -> dict[str, tuple[str, ...]]:
    """sweep=True adds the recipe op "sweep" (toggle a persistent all-sites local op, both spaces).
    subst=True adds the recipe ops "subst" (enumerated global type substitution) and "pobuf"
    (buffer levels in front of every PO); shatter=True adds the aig op "shatter" (global rebuild).
    region=True adds the aig op "aig_region" (an AIG script on one PO region only), xover=True the
    recipe op "xover" (cone-wise recombination of elite states), iso=True the recipe op "iso" (PI
    isolation, iso.py).  ops2=True adds the aig ops OPS2 (SOP / DSD balancing, orchestrated rewriting,
    random sequences), window_ops=True the local ops WINDOW_OPS (window.py).  Op order within a group:
    base, sweep, subst/pobuf, shatter, aig_region, xover, iso, ops2, window."""
    assert space in ("generic", "informed"), space
    if space == "generic":
        acts = dict(_GENERIC)
    else:
        acts = {g: _GENERIC[g] + _INFORMED_EXTRA[g] for g in GROUPS}
    if sweep:
        acts["recipe"] = acts["recipe"] + ("sweep",)
    if subst:
        acts["recipe"] = acts["recipe"] + ("subst", "pobuf")
    if shatter:
        acts["aig"] = acts["aig"] + ("shatter",)
    if region:
        acts["aig"] = acts["aig"] + ("aig_region",)
    if xover:
        acts["recipe"] = acts["recipe"] + ("xover",)
    if iso:
        acts["recipe"] = acts["recipe"] + ("iso",)
    if ops2:
        acts["aig"] = acts["aig"] + OPS2
    if window_ops:
        acts["local"] = acts["local"] + WINDOW_OPS
    return acts


@lru_cache(maxsize=None)
def _abc_has(cmd: str) -> bool:
    """True if the ABC binary ($FPOPT_ABC) knows the command."""
    try:
        out = run_abc(f"{cmd} -h", ".", timeout=20)
    except Exception:
        return False
    return "unknown command" not in out.lower()


def _shatter_families(n_gates: int) -> list:
    """Global restructuring scripts (rebuild instead of local rewriting), only those whose ABC
    commands exist; collapse (global BDD/SOP) only below the kick size guard."""
    fam = []
    if n_gates <= COLLAPSE_MAX_GATES and all(_abc_has(c) for c in ("collapse", "sop", "fx")):
        fam.append(lambda rng: "collapse; sop; fx; strash")
    if all(_abc_has(c) for c in ("&if", "&mfs", "&st")):
        fam.append(lambda rng: f"&get -n; &if -K {rng.choice((4, 5, 6))}; &mfs; &st; &put")
    if _abc_has("&deepsyn"):
        fam.append(lambda rng: f"&get -n; &deepsyn -T {rng.choice((1, 2, 3))} -S {rng.randrange(1 << 16)}; &put")
    if all(_abc_has(c) for c in ("&if", "&satlut", "&st")):
        fam.append(lambda rng: f"&get -n; &if -K {rng.choice((4, 5, 6))}; &satlut; &st; &put")
    return fam


def aig_script(op: str, rng: random.Random, n_gates: int = 0) -> str:
    """One member of an ABC transformation family, parameters drawn at random.
    n_gates (size of the current netlist) only matters for "shatter" (collapse guard)."""
    if op == "shatter":
        fam = _shatter_families(n_gates)
        return rng.choice(fam)(rng) if fam else "dc2"
    if op == "rw":
        return rng.choice(("rewrite", "rewrite -z", "rewrite -l"))
    if op == "rf":
        return rng.choice(("refactor", "refactor -z", "refactor -l"))
    if op == "rs":
        return f"resub -K {rng.choice((6, 8, 10, 12))} -N {rng.choice((1, 2))}"
    if op == "bal":
        return rng.choice(("balance", "balance -l"))
    if op == "dc2":
        return rng.choice(("dc2", "dc2 -l"))
    if op == "gsyn":
        return rng.choice(("&get -n; &syn2; &put", "&get -n; &dc2; &put"))
    if op == "fraig":
        return "fraig"
    if op in OPS2:
        return _ops2_script(op, rng)
    raise ValueError(op)


def _ops2_script(op: str, rng: random.Random) -> str:
    """The ops2 families; one whose ABC command is missing falls back to dc2 (like shatter)."""
    if op == "aigseq":                # several steps in one ABC call: only the end result is judged
        singles = _GENERIC["aig"] + OPS2[:-1]
        return "; ".join(aig_script(rng.choice(singles), rng) for _ in range(rng.randint(3, 10)))
    need = {"sopb": "&sopb", "dsdb": "&dsdb", "gbal": "&b", "orch": "orchestrate"}[op]
    if op == "sopb":
        cmd = f"&sopb -C {rng.choice((4, 8, 16))} -R {rng.choice((0, 0, 2, 10))}"
    elif op == "dsdb":
        cmd = f"&dsdb -K {rng.choice((4, 5, 6, 8))} -C {rng.choice((8, 16))} -R {rng.choice((0, 0, 2))}"
    elif op == "gbal":
        cmd = rng.choice(("&b -a", "&b -d", "&b"))
    else:
        cmd = f"orchestrate -K {rng.choice((8, 10, 12))} -N {rng.choice((1, 2))}"
    if not _abc_has(need):
        return "dc2"
    return f"&get -n; {cmd}; &put" if cmd[0] == "&" else cmd


# ---------------------------------------------------------------- bandit
class WindowBandit:
    """Credit = max reward of the last ``window`` pulls of an arm (extreme value, forgets old
    gains: the useful operators change while the circuit changes).  p = floor + rest * q / sum q."""

    def __init__(self, arms, floor: float = 0.05, window: int = 20):
        self.arms = tuple(arms)
        self.floor = min(floor, 1.0 / len(self.arms))
        self.hist = {a: deque(maxlen=window) for a in self.arms}

    def update(self, arm: str, reward: float) -> None:
        self.hist[arm].append(max(0.0, reward))

    def probs(self) -> dict[str, float]:
        q = {a: max(h) if h else 0.0 for a, h in self.hist.items()}
        tot, n = sum(q.values()), len(self.arms)
        if tot <= 0:
            return {a: 1.0 / n for a in self.arms}
        free = 1.0 - n * self.floor
        return {a: self.floor + free * q[a] / tot for a in self.arms}

    def choose(self, rng: random.Random) -> str:
        p = self.probs()
        return rng.choices(self.arms, weights=[p[a] for a in self.arms])[0]


class UniformChooser(WindowBandit):
    """Ablation of the bandit: keeps the credit bookkeeping (so logs stay comparable) but always
    chooses uniformly at random and reports uniform probabilities."""

    def probs(self) -> dict[str, float]:
        return {a: 1.0 / len(self.arms) for a in self.arms}

    def choose(self, rng: random.Random) -> str:
        return rng.choice(self.arms)


SELECTS = ("bandit", "uniform")


def make_chooser(arms, floor: float, window: int, select: str = "bandit") -> WindowBandit:
    if select not in SELECTS:
        raise ValueError(f"select must be one of {SELECTS}, got {select!r}")
    return (WindowBandit if select == "bandit" else UniformChooser)(arms, floor=floor, window=window)


# ---------------------------------------------------------------- recipe / genlib
@dataclass
class Recipe:
    mapper: str
    areas: dict[str, float]
    cellmap: dict[str, str]
    fo_k: int | None = None
    inv: str | None = None          # informed only: replace NOT by nand / nor
    abcbuf: int | None = None       # informed only: ABC timing buffering -N
    sweeps: tuple[str, ...] = ()    # local ops applied at every site, in order (gatesearch.SWEEPABLE)
    subst: dict[str, str] = field(default_factory=dict)   # type -> enumerated impl (subst.py), simultaneous
    po_buf_levels: int = 0          # buffer levels inserted in front of every PO (last step of render)
    # PI isolation (iso.py), after subst, before the PO buffers: isolated set =
    # {PI: fanout >= iso_min_fo} (none if 0) symmetric-difference iso_flip; off when empty
    iso_min_fo: int = 0
    iso_flip: tuple[str, ...] = ()  # sorted PI names
    iso_kdepth: int = 6             # buffer-like gates per branch of the constant (1..8)
    iso_form: str = "or0"           # iso.BUF_FORMS
    iso_inv: bool = False           # absorb NOTs of isolated PIs into the inverter form


@dataclass
class JointState:
    blif: str
    recipe: Recipe
    netlist: Netlist
    cost: float
    raw: int | None = None          # polish on: structure_key (without cells) of the rendered netlist


def default_cells(lib: Library) -> dict[str, str]:
    """Generic space: the first library cell (by name) of each type: no probing."""
    return {t: sorted(c.name for c in cs)[0] for t, cs in lib.by_type.items()}


def genlib_from_areas(cells: dict[str, str], areas: dict[str, float]) -> str:
    lines = [f"GATE {cells[t]} {areas[t]:.6g} Y={f}; PIN * {PHASE[t]} 1 999 1 0 1 0"
             for t, f in FUNC.items() if t in cells]
    lines += ["GATE _const0_ 0 Y=CONST0;", "GATE _const1_ 0 Y=CONST1;"]
    return "\n".join(lines) + "\n"


def perturb_areas(areas: dict[str, float], rng: random.Random, sigma: float = 0.3) -> dict[str, float]:
    new = dict(areas)
    t = rng.choice(sorted(new))
    new[t] = min(1e3, max(1e-3, new[t] * math.exp(rng.choice((-1, 1)) * sigma * rng.uniform(0.5, 1.5))))
    return new


def post_render(nl: Netlist, r: Recipe, lib: Library, workdir: str) -> Netlist | None:
    """Replay the netlist part of the recipe on a freshly mapped netlist."""
    nl = nl.copy()
    for g in nl.gates:
        if g.type in r.cellmap:
            g.cell = r.cellmap[g.type]
    if r.inv:
        nl = replace_inverters(nl, r.inv, r.cellmap[r.inv])
    if r.fo_k:
        nl = buffer_fanout(nl, r.fo_k, r.cellmap["buf"])
    if r.abcbuf:
        nl = abc_buffer(nl, make_liberty(r.cellmap, r.areas), r.abcbuf, lib.cell_types, r.cellmap, workdir)
    if nl is not None:
        nl = apply_sweeps(nl, r.sweeps, lib, r.cellmap)
    if nl is not None and r.subst:
        nl = apply_subst(nl, r.subst, r.cellmap)
    if nl is not None and iso_on(r):
        s = iso_select(nl, r.iso_min_fo, r.iso_flip)
        if s:
            nl = pi_isolate(nl, s, r.iso_kdepth, r.iso_form, r.iso_inv, r.cellmap)
    if nl is not None and r.po_buf_levels:
        nl = po_buffer_levels(nl, r.po_buf_levels, r.cellmap["buf"])
    return nl


def apply_sweeps(nl: Netlist, sweeps: tuple[str, ...], lib: Library, cellmap: dict[str, str]) -> Netlist:
    for op in sweeps:
        nl = sweep_netlist(nl, op, lib, cellmap) or nl
    return nl


def render(blif: str, r: Recipe, orig: Netlist, lib: Library, workdir: str, space: str = "generic") -> Netlist | None:
    nl = map_blif(orig, blif, genlib_from_areas(r.cellmap, r.areas), MAPPERS[r.mapper], lib.cell_types,
                  r.cellmap, workdir, "jr")
    return post_render(nl, r, lib, workdir)


def region_remap(nl: Netlist, pos, script: str, r: Recipe, orig: Netlist, lib: Library, workdir: str,
                 timeout: float = 120.0) -> Netlist | None:
    """Apply the ABC ``script`` to the PO region ``pos`` of the mapped netlist ``nl`` only.

    The region's exclusive logic (gates only in these POs' cones; inputs = PIs or cut nets) is
    re-optimised, re-mapped with the recipe's mapper/genlib and post-rendered with the recipe;
    every other gate (shared logic included) is kept as is.  When the region has no exclusive
    logic, its full cone is used and the shared logic is duplicated.  If the recipe has a fanout
    bound, nets that exceed it after stitching (PIs / cut nets) are buffered.  Not checked here."""
    excl, sub = exclusive_region(nl, pos, orig.outputs)
    full = sub is None
    if full:
        c = cone(nl, pos)
        gates = [g for g in nl.topo_gates() if g.out in c]
        ins = sorted({i for g in gates for i in g.ins if i in set(orig.inputs)})
        sub = Netlist(nl.module, ins + list(pos), ins, list(pos), [copy.copy(g) for g in gates])
        for g in sub.gates:
            g.ins = list(g.ins)
    mapped = map_with_genlib(sub, genlib_from_areas(r.cellmap, r.areas), script, MAPPERS[r.mapper],
                             lib.cell_types, r.cellmap, workdir, "jreg", timeout=timeout)
    sub_r = post_render(mapped, dataclasses.replace(r, iso_min_fo=0, iso_flip=()), lib, workdir)  # sub PIs = cut nets
    if sub_r is None:
        return None
    if full:
        child = stitch([(nl, [o for o in orig.outputs if o not in set(pos)]), (sub_r, pos)], orig)
    else:
        child = replace_region(nl, excl, sub_r)
    if r.fo_k:
        child = buffer_fanout(child, r.fo_k, r.cellmap["buf"])
    return child


def start_state(space: str, orig: Netlist, lib: Library, est: Estimator, workdir: str,
                fp=None, start: tuple[str, str, str] | None = None, opening: str | None = None) -> JointState:
    """generic: resyn2 AIG, &nf mapper, unit areas, default cells; with ``opening`` = "NAME|MAPPER"
    the AIG of multistart.openings()[NAME] and that mapper instead.  informed: the given strategy."""
    os.makedirs(workdir, exist_ok=True)
    cache = os.path.join(workdir, "optcache")
    if space == "generic" and opening:
        name, mapper = opening.split("|")
        scripts = openings(_abc_has)
        if name not in scripts or mapper not in MAPPERS:
            raise ValueError(f"unknown opening {opening!r}: scripts {sorted(scripts)}, mappers {sorted(MAPPERS)}")
        blif = optimize_to_blif(orig, scripts[name], cache, workdir)
        r = Recipe(mapper, {t: 1.0 for t in FUNC}, default_cells(lib))
    elif space == "generic":
        blif = optimize_to_blif(orig, OPT_SCRIPTS["resyn2"], cache, workdir)
        r = Recipe("nf", {t: 1.0 for t in FUNC}, default_cells(lib))
    else:
        opt, mapper, gmode = start
        blif = optimize_to_blif(orig, OPT_SCRIPTS[opt], cache, workdir)
        r = Recipe(mapper, type_areas(lib, fp, gmode), dict(fp.ref_cell))
    cur = os.path.join(workdir, "jcur.blif")
    shutil.copy(blif, cur)
    nl = render(cur, r, orig, lib, workdir, space)
    return JointState(cur, r, nl, est.cost(nl))


# ---------------------------------------------------------------- search
@dataclass
class JointLog:
    steps: list = field(default_factory=list)          # (t, group, op, cost, accepted, seconds)
    best_trace: list = field(default_factory=list)     # (t, best cost)
    group_probs: list = field(default_factory=list)    # (t, {group: p})
    op_probs: list = field(default_factory=list)       # (t, {group: {op: p}})
    group_time: dict = field(default_factory=lambda: {g: 0.0 for g in GROUPS})
    kicks: list = field(default_factory=list)          # [t, kick, cost_after_kick, basin_cost, next_basin]
    basins: list = field(default_factory=list)         # (t, cost)
    recipe: dict = field(default_factory=dict)         # final recipe of the best state
    impl_counts: dict = field(default_factory=dict)    # type -> number of enumerated impls (subst on)
    probe: list = field(default_factory=list)          # [type | "*", desc, delta log cost] (probe on)
    probe_info: dict = field(default_factory=dict)     # n_probed, n_total, seconds, adopted

    xstats: dict = field(default_factory=dict)         # aig_region / xover: [tries, valid, accepted]
    archive: list = field(default_factory=list)        # (t, cost) of every state put in the elite archive
    polish: dict = field(default_factory=dict)         # polish.new_stats (polish on)
    mfs: dict = field(default_factory=dict)            # mfsmap.new_mfs_stats (mfs on)
    window: dict = field(default_factory=dict)         # simresub: proposed, proven, refuted, undecided, off
    verify: dict = field(default_factory=dict)         # Verifier.stats + best_verdict, reverts, long_proof
    proven_trace: list = field(default_factory=list)   # (t, cost) of every formally proven best
    proven_netlist: Netlist | None = None              # best formally proven netlist (not in the trace file)
    proven_cost: float | None = None
    multistart: dict = field(default_factory=dict)     # openings, elites, jumps, seconds
    final: dict = field(default_factory=dict)          # descent.final_descent info + seconds

# ---------------------------------------------------------------- probe (C)
def probe_items(nl: Netlist, r: Recipe, lib: Library, impls: dict, iso: bool = False) -> list:
    """Every single global transformation of the start state, as (type, desc, netlist builder).
    Order (so a time cap still sees every kind): PO buffer levels 1..4, fanout degrees, the cell
    of every type (round robin over types), the enumerated substitutions (round robin over types,
    smallest impls first).  Types absent from the netlist are skipped (the edit would be a no-op).
    iso=True adds PI isolation thresholds ISO_PROBE_FO (form or0, kdepth 6) after the fanout degrees."""
    present = [t for t in lib.by_type if any(g.type == t for g in nl.gates)]
    items = [("*", f"po_buf_levels={v}", lambda v=v: po_buffer_levels(nl, v, r.cellmap["buf"]))
             for v in range(1, PO_BUF_MAX + 1)]
    items += [("*", f"fo_k={k}", lambda k=k: buffer_fanout(nl, k, r.cellmap["buf"])) for k in FANOUT_K if k]
    if iso:
        items += [("*", f"iso_min_fo={v}",
                   lambda v=v: pi_isolate(nl, iso_select(nl, v, ()), 6, "or0", False, r.cellmap))
                  for v in ISO_PROBE_FO]

    def with_cell(t, c):
        out = nl.copy()
        for g in out.gates:
            if g.type == t:
                g.cell = c
        return out
    cells = {t: sorted(c.name for c in lib.by_type[t]) for t in present}
    for j in range(max((len(v) for v in cells.values()), default=0)):
        items += [(t, f"cell={cells[t][j]}", lambda t=t, c=cells[t][j]: with_cell(t, c))
                  for t in present if j < len(cells[t])]
    subs = {t: impls.get(t, []) for t in present}
    for j in range(max((len(v) for v in subs.values()), default=0)):
        items += [(t, subs[t][j].s, lambda t=t, s=subs[t][j].s: apply_subst(nl, {t: s}, r.cellmap))
                  for t in present if j < len(subs[t])]
    return items


def probe_start(nl: Netlist, cost: float, r: Recipe, lib: Library, est, impls: dict, deadline,
                iso: bool = False) -> tuple:
    """Evaluate every single transformation once from the start state (until deadline() is true).
    Returns (table [[type, desc, delta]], info)."""
    t0 = time.perf_counter()
    items = probe_items(nl, r, lib, impls, iso)
    table = []
    for t, desc, build in items:
        if deadline():
            break
        try:
            cand = build()
            c = est.cost(cand) if not undriven_nets(cand) else math.inf
        except Exception:
            c = math.inf
        d = math.log(c) - math.log(cost) if math.isfinite(c) and c > 0 else math.inf
        table.append([t, desc, d])
    return table, {"n_probed": len(table), "n_total": len(items), "seconds": time.perf_counter() - t0,
                   "adopted": []}


def probe_weights(items, q: float = 0.25) -> dict:
    """Prior-free use of probe deltas: keep the improving entries (delta < 0) and the best
    ceil(q * n) ones; weight = linear rank among the kept (best = m, worst kept = 1).
    items: [(key, delta)].  q=1 keeps everything (a bias, not a restriction)."""
    ranked = sorted((x for x in items if math.isfinite(x[1])), key=lambda x: x[1])
    if not ranked:
        return {}
    m = max(sum(d < 0 for _, d in ranked), math.ceil(q * len(ranked)), 1)
    kept = ranked[:m]
    return {k: float(m - i) for i, (k, _) in enumerate(kept)}


def _wchoice(rng: random.Random, w: dict):
    keys = list(w)
    return rng.choices(keys, weights=[w[k] for k in keys])[0]


def joint_search(st: JointState, orig: Netlist, lib: Library, est: Estimator, space: str,
                 time_budget: float, seed: int = 0, workdir: str = ".", fp=None,
                 t0: float = 0.02, t_end: float = 0.0005, stall: int = 30, slack: float = 0.01,
                 window: int = 20, select: str = "bandit", sweep: bool = False, subst: bool = False,
                 probe: bool = False, shatter: bool = False, subst_k: int = 2, region: bool = False,
                 xover: bool = False, n_regions: int = N_REGIONS,
                 archive_size: int = 8, iso: bool = False, ops2: bool = False, polish: bool = False,
                 window_ops: bool = False, verify: bool = False, multistart: bool = False,
                 final: bool = False, polish_patience: int = 40, polish_max: int = 200,
                 elite_p: float = 0.3, mfs: bool = False, staged: bool = False,
                 deep: int = 0) -> tuple[Netlist, float, JointLog]:
    """select: "bandit" (two-level WindowBandit + kick bandit) or "uniform" (ablation: all three
    choices uniform at random; credits and probabilities are still logged).
    sweep: add the recipe op "sweep", which toggles one SWEEPABLE local op in/out of recipe.sweeps.
    Adding edits the current netlist in place (the new sweep is last in the recipe, so this is what
    render would do on the current netlist); removing re-renders (swept edits cannot be undone in
    place).  While recipe.sweeps is non-empty, the other in-place recipe ops re-apply the sweeps so
    the netlist stays render-consistent.  sweep=False leaves the action space and rng use as before.
    subst: add the recipe ops "subst" (set / change / clear one enumerated global type substitution,
    subst.enumerate_impls with <= subst_k gates) and "pobuf" (po_buf_levels +-1, 0..PO_BUF_MAX).
    While recipe.subst or po_buf_levels is set, structural in-place recipe ops (fanout, invpolicy,
    abcbuf, sweep) re-render instead, so the netlist stays render-consistent.
    probe (implies subst): before the search, evaluate every single global transformation of the
    start state once (probe_start, at most 10% of the budget), adopt the best improving one of each
    kind (cell, fanout, subst, po buffers; in render order, each re-rendered and kept only if it
    improves), then bias typeall (rank weights over all cell probes) and restrict subst (improving
    or top-25% probes, rank weights; see probe_weights).
    shatter: add the aig op "shatter" (global rebuild scripts, see aig_script).
    region: add the aig op "aig_region" (region_remap on one of min(n_regions, #PO) PO regions, with
    a random aig script).  xover: add the recipe op "xover" and keep an archive of up to
    ``archive_size`` distinct basin bests (one per ILS stall); the child takes each region's full
    cone from a random member (>= 2 members used), the recipe/AIG of the member giving most regions.
    Both edit the netlist only (like local ops: a later re-render from the AIG drops them) and are
    rejected unless equivalent to orig (check_equiv).  aig_region draws its script from the base
    aig ops only (not shatter).
    iso: add the recipe op "iso" (PI isolation, iso.py): one uniform sub-move of iso_min_fo (new value
    in ISO_FO), toggle one PI in iso_flip (weight = its fanout in orig), iso_kdepth +-1, iso_form,
    iso_inv, or clear all; always re-rendered.  While isolation is on (iso.iso_on), structural in-place
    recipe ops re-render (like subst / po_buf_levels).  With probe, ISO_PROBE_FO thresholds are probed
    and the best improving one adopted.  region_remap never isolates (its sub-netlist PIs are cut nets).
    ops2: add the aig ops OPS2.
    polish: every netlist rendered from the AIG (and the start state) goes through polish.greedy_polish
    with the space's local ops (and "all gates of a type to one cell") BEFORE the accept test, at most
    polish_max evaluations, polish_patience failures in a row or POLISH_SHARE of the budget; it is given
    up early when the current cost is out of reach.  The recipe takes over the cells the polished
    netlist uses most.  A raw netlist equal to the one the current state
    came from keeps the current netlist (the new AIG / recipe is taken), one polished before gets the
    result of then.
    staged: a polish looks earlier whether its target is in reach, and allows for its time limit.
    mfs (implies polish): a polished netlist within MFS_NEAR of the current cost (and every start state
    and elite) goes through mfsmap.mfs_descent, which keeps an ABC mfsmap result only if the estimator
    and the simulation screen (verify on) agree, and after a gain through a second polish.  Its total
    time stays below MFS_SHARE of the elapsed time + MFS_FREE of the budget.  Skipped
    (log.mfs["available"] False) when ABC has no mfsmap.
    window_ops (``window`` is the bandit's window length): add the local ops WINDOW_OPS.  A simresub
    edit is only probably correct: it needs a formal proof against orig before it is accepted.
    verify (implied by window_ops): a new best must pass Verifier.check (simulation screen, 10 s CEC);
    every rendered netlist is screened.  A refuted one is dropped and the search returns to the last
    verified state.  An undecided best is allowed; PROOF_RESERVE is kept for one long proof of it at
    the end (if that refutes it, the last best that was not refuted comes back).
    multistart: the first MULTISTART_SHARE of the budget renders multistart.openings x MAPPERS, keeps up
    to N_ELITES different ones (polished) and starts from the best; at a stall, with probability
    elite_p, the search moves to another elite instead of kicking its basin.
    deep (needs multistart): on a netlist with >= multistart.LARGE_GATES original gates, one more opening:
    &deepsyn for ``deep`` seconds, seeded with ``seed``.  It comes last and is skipped when less than that
    is left of the rendering time (MULTISTART_SHARE of the budget, 60% of it with polish).
    final: the last FINAL_SHARE of the budget is descent.final_descent on the best netlist.
    All switches are independent; all off: action space and rng use as before."""
    if select not in SELECTS:
        raise ValueError(f"select must be one of {SELECTS}, got {select!r}")
    subst = subst or probe
    verify = verify or window_ops
    polish = polish or mfs
    rng = random.Random(seed)
    os.makedirs(workdir, exist_ok=True)
    acts = action_space(space, sweep, subst, shatter, region, xover, iso, ops2, window_ops)
    orig_fo = pi_fanout(orig)
    regions = partition_outputs(orig.outputs, n_regions) if region or xover else []
    base_aig = tuple(o for o in acts["aig"] if o not in ("aig_region", "shatter"))
    archive: list[JointState] = []
    gb = make_chooser(GROUPS, 0.05, window, select)
    ob = {g: make_chooser(acts[g], 0.03, window, select) for g in GROUPS}
    kicks = kick_names(len(orig.gates))
    kb = make_chooser(kicks, 0.05, window, select)
    log = JointLog()
    impls = enumerate_impls(lib, subst_k) if subst else {}
    log.impl_counts = {t: len(v) for t, v in impls.items()}
    subst_w: dict = {}                 # (type, impl) -> weight, from the probe
    cell_w: dict = {}                  # (type, cell) -> weight, from the probe
    log.xstats = {o: [0, 0, 0] for o, on in (("aig_region", region), ("xover", xover)) if on}
    tstart = time.perf_counter()
    k = [0]
    horizon = time_budget * (1 - FINAL_SHARE) if final else time_budget    # end of the current phase
    rendered = False                   # the last candidate came from the AIG (remap was called)
    ver = Verifier(orig, workdir, lambda *a, **kw: check_equiv(*a, **kw)) if verify else None
    sim = SimResub(orig.inputs, seed) if window_ops else None
    cache = PolishCache()
    log.polish = new_stats() if polish else {}
    log.mfs = new_mfs_stats(_abc_has("mfsmap")) if mfs else {}
    log.window = dict.fromkeys(("proposed", "checked", "proven", "refuted", "undecided"), 0) if window_ops else {}
    reverts = 0

    def remaining():
        return horizon - (time.perf_counter() - tstart)

    def blif_slot():
        k[0] += 1
        return os.path.join(workdir, f"jc{k[0] % 3}.blif")

    def remap(blif_in: str, script: str, r: Recipe, cap: float = 120.0):
        nonlocal rendered
        rendered = True
        out = blif_slot()
        nl = transform_and_map(orig, blif_in, script, out, genlib_from_areas(r.cellmap, r.areas),
                               MAPPERS[r.mapper], lib.cell_types, r.cellmap, workdir, "jt",
                               timeout=max(5.0, min(cap, remaining())))
        return out, post_render(nl, r, lib, workdir)

    def save(state: JointState, path: str) -> JointState:
        shutil.copy(state.blif, path)
        return JointState(path, copy.deepcopy(state.recipe), state.netlist, state.cost, state.raw)

    cur = save(st, os.path.join(workdir, "jcur.blif")) if st.blif != os.path.join(workdir, "jcur.blif") else st
    best_nl, best_cost = cur.netlist, cur.cost
    win = save(cur, os.path.join(workdir, "jwin.blif"))
    basin = None
    stall_n = 0
    n_gates = max(1, len(cur.netlist.gates))

    def equivalent(nl: Netlist | None, tag: str) -> bool:
        return nl is not None and not undriven_nets(nl) and \
            check_equiv(orig, nl, workdir, tag, timeout=max(1.0, min(10.0, remaining())))[0]

    def candidate(g: str, op: str):
        """Returns (blif, recipe, netlist) or None."""
        r = cur.recipe
        if op == "aig_region":
            pos = regions[rng.randrange(len(regions))]
            nl = region_remap(cur.netlist, pos, aig_script(rng.choice(base_aig), rng), r, orig, lib, workdir,
                              timeout=max(5.0, min(120.0, remaining())))
            return (cur.blif, r, nl) if equivalent(nl, "jreg") else None
        if op == "xover":
            assign = xover_assign(len(regions), len(archive), rng) if len(archive) >= 2 else None
            if assign is None:
                return None
            nl = crossover([m.netlist for m in archive], regions, assign, orig)
            maj = min(set(assign), key=lambda m: (-assign.count(m), m))
            r2 = copy.deepcopy(archive[maj].recipe)
            if r2.fo_k:
                nl = buffer_fanout(nl, r2.fo_k, r2.cellmap["buf"])
            return (archive[maj].blif, r2, nl) if equivalent(nl, "jxo") else None
        if g == "aig":
            if op == "shatter":
                blif, nl = remap(cur.blif, aig_script(op, rng, len(cur.netlist.gates)), r, SHATTER_TIMEOUT)
            else:
                blif, nl = remap(cur.blif, aig_script(op, rng), r)
            return blif, r, nl
        if g == "mapping":
            r2 = copy.deepcopy(r)
            if op == "mapper":
                r2.mapper = rng.choice([m for m in MAPPERS if m != r.mapper])
            elif op == "garea":
                r2.areas = perturb_areas(r.areas, rng)
            elif op == "genlibmode":
                r2.areas = type_areas(lib, fp, rng.choice(GENLIB_MODES))
            blif, nl = remap(cur.blif, "", r2)
            return blif, r2, nl
        if g == "recipe":
            r2 = copy.deepcopy(r)
            nl = cur.netlist
            rerender = bool(r.subst) or r.po_buf_levels > 0 or iso_on(r)   # in-place structural edits would break render order
            if op == "typeall":
                types = [t for t in {x.type for x in nl.gates} if len(lib.by_type.get(t, [])) > 1]
                if not types:
                    return None
                w = {tc: v for tc, v in cell_w.items() if tc[0] in types}
                if w:
                    t, c = _wchoice(rng, w)
                    r2.cellmap[t] = c
                else:
                    t = rng.choice(types)
                    r2.cellmap[t] = rng.choice([c.name for c in lib.by_type[t]])
                nl = nl.copy()
                for x in nl.gates:
                    if x.type == t:
                        x.cell = r2.cellmap[t]
            elif op == "fanout":
                r2.fo_k = rng.choice([v for v in FANOUT_K if v != r.fo_k])
                if r2.fo_k is None or rerender:        # buffers cannot be removed in place: re-render
                    blif, nl2 = remap(cur.blif, "", r2)
                    return blif, r2, nl2
                nl = buffer_fanout(nl, r2.fo_k, r2.cellmap["buf"])
            elif op == "invpolicy":
                r2.inv = rng.choice([v for v in (None, "nand", "nor") if v != r.inv])
                if r2.inv is None or rerender:
                    blif, nl2 = remap(cur.blif, "", r2)
                    return blif, r2, nl2
                nl = replace_inverters(nl, r2.inv, r2.cellmap[r2.inv])
            elif op == "abcbuf":
                r2.abcbuf = rng.choice([v for v in (None, 3, 4, 6) if v != r.abcbuf])
                if r2.abcbuf is None or rerender:
                    blif, nl2 = remap(cur.blif, "", r2)
                    return blif, r2, nl2
                nl = abc_buffer(nl, make_liberty(r2.cellmap, r2.areas), r2.abcbuf, lib.cell_types,
                                r2.cellmap, workdir)
            elif op == "sweep":
                s = rng.choice(SWEEPABLE)
                if s in r.sweeps or rerender:          # swept edits cannot be undone in place: re-render
                    r2.sweeps = tuple(x for x in r.sweeps if x != s) if s in r.sweeps else r.sweeps + (s,)
                    blif, nl2 = remap(cur.blif, "", r2)
                    return blif, r2, nl2
                r2.sweeps = r.sweeps + (s,)
                return cur.blif, r2, sweep_netlist(nl, s, lib, r2.cellmap) or nl
            elif op == "subst":
                present = {x.type for x in nl.gates}
                if subst_w:
                    w = {ts: v for ts, v in subst_w.items() if r.subst.get(ts[0]) != ts[1]}
                    if r.subst:
                        mean = sum(subst_w.values()) / len(subst_w)
                        w.update({(t, None): mean for t in r.subst})
                    if not w:
                        return None
                    t, s = _wchoice(rng, w)
                else:
                    types = sorted(t for t in impls if impls[t] and (t in present or t in r.subst))
                    if not types:
                        return None
                    t = rng.choice(types)
                    opts = [i.s for i in impls[t] if i.s != r.subst.get(t)] + ([None] if t in r.subst else [])
                    s = rng.choice(opts)
                if s is None:
                    del r2.subst[t]
                else:
                    r2.subst[t] = s
                in_place = (s is not None and t not in r.subst and r.po_buf_levels == 0 and not iso_on(r)
                            and not any(t in impl_types(x) for x in r.subst.values()))
                if in_place:                           # exact: subst is simultaneous and (almost) last
                    return cur.blif, r2, apply_subst(nl, {t: s}, r2.cellmap)
                blif, nl2 = remap(cur.blif, "", r2)
                return blif, r2, nl2
            elif op == "pobuf":
                r2.po_buf_levels = rng.choice([v for v in (r.po_buf_levels - 1, r.po_buf_levels + 1)
                                               if 0 <= v <= PO_BUF_MAX])
                if r2.po_buf_levels > r.po_buf_levels:  # PO buffers are the last render step: add in place
                    return cur.blif, r2, po_buffer_levels(nl, 1, r2.cellmap["buf"])
                blif, nl2 = remap(cur.blif, "", r2)
                return blif, r2, nl2
            elif op == "iso":
                move = rng.randrange(6)
                if move == 0:
                    r2.iso_min_fo = rng.choice([v for v in ISO_FO if v != r.iso_min_fo])
                elif move == 1:
                    pis = sorted(orig_fo)
                    q = rng.choices(pis, weights=[max(1, orig_fo[p]) for p in pis])[0]
                    r2.iso_flip = tuple(sorted(set(r.iso_flip) ^ {q}))
                elif move == 2:
                    r2.iso_kdepth = rng.choice([v for v in (r.iso_kdepth - 1, r.iso_kdepth + 1)
                                                if ISO_KDEPTH[0] <= v <= ISO_KDEPTH[1]])
                elif move == 3:
                    r2.iso_form = rng.choice([f for f in BUF_FORMS if f != r.iso_form])
                elif move == 4:
                    r2.iso_inv = not r.iso_inv
                else:
                    r2.iso_min_fo, r2.iso_flip, r2.iso_kdepth, r2.iso_form, r2.iso_inv = 0, (), 6, "or0", False
                if r2 == r:
                    return None
                if not iso_on(r) and not iso_on(r2):   # parameters only, isolation stays off: same netlist
                    return cur.blif, r2, nl
                blif, nl2 = remap(cur.blif, "", r2)
                return blif, r2, nl2
            if r2.sweeps and nl is not None and not rerender:
                nl = apply_sweeps(nl, r2.sweeps, lib, r2.cellmap)
            return cur.blif, r2, nl
        # local
        kk = max(1, int(rng.uniform(0.5, 1.5) * max(1, n_gates // 50)))
        return cur.blif, r, local_edit(cur.netlist, op, kk, r)

    def local_edit(nl: Netlist, op: str, kk: int, r: Recipe) -> Netlist | None:
        if op == "typeall":                            # in polish only: in the loop it is a recipe op
            return retype(nl, lib, rng)
        if op == "winresyn":
            return winresyn(nl, kk, r.cellmap, rng)
        if op == "simresub":
            if ver.undecided_run >= MAX_UNDECIDED:     # proofs do not finish on this design
                return None
            out = sim.propose(nl, r.cellmap, rng)
            log.window["proposed"] += out is not None
            return out
        return apply_move(nl, op, kk, lib, r.cellmap, rng, None)

    def confirm(nl: Netlist, op: str) -> bool:
        """Only simresub needs a proof here; the other local ops are exact."""
        if op != "simresub":
            return True
        v = ver.check(nl, None if remaining() > ver.limit else max(0.5, remaining()))
        log.window["checked"] += 1
        log.window["proven" if v else "undecided" if v is None else "refuted"] += 1
        if not v:
            sim.reject_last()
        return bool(v)

    def mfs_allowance() -> float:
        """Seconds mfsmap may use now; 0 also while they would not do for one round of its variants."""
        free = MFS_SHARE * (time.perf_counter() - tstart) + MFS_FREE * time_budget - log.mfs["seconds"]
        cap = POLISH_SHARE * time_budget
        return free if free >= min(round_seconds(log.mfs, cap), cap) else 0.0

    def run_polish(nl: Netlist, cost: float, r: Recipe, seconds: float = math.inf, target: float | None = None,
                   start: bool = False):
        """-> (netlist, cost, recipe whose cells are the ones the polished netlist uses most, so that the
        next render starts from what the descent found out about the cells)
        start: a start state or an elite, which gets mfsmap whatever its cost."""
        t_begin = time.perf_counter()
        t_stop = t_begin + seconds

        def greedy(x, cx, t_end_):
            return timed(log.polish, cx, lambda: greedy_polish(
                x, cx, acts["local"] + ("typeall",), lambda y, op, kk: local_edit(y, op, kk, r), est, rng,
                stop=lambda: remaining() <= 0 or time.perf_counter() > t_end_, patience=polish_patience,
                max_evals=polish_max, confirm=confirm, target=target, staged=staged, t_end=t_end_))
        out, c = greedy(nl, cost, min(t_stop, t_begin + POLISH_SHARE * time_budget))
        if mfs and log.mfs["available"] and (start or c <= MFS_NEAR * cur.cost):
            now, sec = time.perf_counter(), mfs_allowance()
            t_end_ = min(t_stop, now + POLISH_SHARE * time_budget)     # for mfsmap and the second polish
            t_mfs = min(t_end_, now + sec)
            if sec > 0 and t_mfs > now:
                c1 = c
                out, c = mfs_descent(out, c, r.areas, common_cells(out, r.cellmap), lib.cell_types, est, rng,
                                     workdir, left=lambda: min(remaining(), t_mfs - time.perf_counter()),
                                     screen=ver.screen if ver else None, stats=log.mfs)
                if c < c1:
                    out, c = greedy(out, c, t_end_)
        return out, c, dataclasses.replace(copy.deepcopy(r), cellmap=common_cells(out, r.cellmap)) if c < cost else r

    def settle(nl: Netlist | None, r: Recipe, seconds: float = math.inf, target: float | None = None,
               start: bool = False):
        """(netlist, cost, raw key, recipe) of a freshly rendered netlist; with polish after its descent."""
        if nl is None or undriven_nets(nl):
            return nl, math.inf, None, r
        key = structure_key(nl, cells=False) if polish else None
        if polish:
            if key == cur.raw:
                log.polish["skip_same"] += 1
                return cur.netlist, cur.cost, key, r
            full = structure_key(nl)
            if cache.get(full):
                log.polish["skip_seen"] += 1
                nl, cost, cells = cache.get(full)
                return nl, cost, key, dataclasses.replace(copy.deepcopy(r), cellmap=dict(cells))
        if ver and not ver.screen(nl):
            return nl, math.inf, key, r
        cost = est.cost(nl)
        if polish and math.isfinite(cost) and cost > 0:
            nl, cost, r = run_polish(nl, cost, r, seconds, target, start)
            cache.put(full, nl, cost, r.cellmap)
        return nl, cost, key, r

    def revert():
        """Back to the last verified state: anything after it may descend from a wrong AIG."""
        nonlocal win, basin, reverts
        reverts += 1
        adopt(safe.blif, copy.deepcopy(safe.recipe), safe.netlist, safe.cost, safe.raw)
        win = save(cur, os.path.join(workdir, "jwin.blif"))
        basin = None

    def vetted(nl: Netlist, cost: float, op: str = "") -> bool:
        """May this netlist be adopted?  (verify on) proves simresub edits and every new best."""
        nonlocal next_v
        if ver is None:
            return True
        if op == "simresub":
            next_v = True
            return confirm(nl, op)
        if cost < best_cost * (1 - 1e-9):
            next_v = ver.check(nl, None if remaining() > ver.limit else max(0.5, remaining()))
            if next_v is False:
                revert()
                return False
        return True

    def set_best(nl: Netlist, cost: float, recipe: Recipe | None = None):
        """New best (already vetted and adopted)."""
        nonlocal best_nl, best_cost, best_v, safe
        best_nl, best_cost = nl, cost
        log.best_trace.append((time.perf_counter() - tstart, cost))
        if recipe is not None:
            log.recipe = copy.deepcopy(recipe).__dict__
        if ver:
            best_v = next_v
            if recipe is not None:
                safe = save(cur, os.path.join(workdir, "jsafe.blif"))
            if best_v:
                log.proven_netlist, log.proven_cost = nl, cost
                log.proven_trace.append((time.perf_counter() - tstart, cost))

    def proof_reserve() -> float:
        return min(PROOF_RESERVE[0], PROOF_RESERVE[1] * time_budget) if ver and best_v is None else 0.0

    def adopt(blif: str, r: Recipe, nl: Netlist, cost: float, raw: int | None = None):
        nonlocal cur
        if blif != cur.blif:
            shutil.copy(blif, os.path.join(workdir, "jcur.blif"))
        cur = JointState(os.path.join(workdir, "jcur.blif"), r, nl, cost, raw)

    def to_archive(now: float, st: JointState):
        if any(abs(st.cost - m.cost) <= 1e-9 * m.cost for m in archive):
            return
        if len(archive) < archive_size:
            slot = len(archive)
            archive.append(None)
        else:
            slot = max(range(len(archive)), key=lambda i: archive[i].cost)
            if st.cost >= archive[slot].cost:
                return
        archive[slot] = save(st, os.path.join(workdir, f"jarch{slot}.blif"))
        log.archive.append((now, st.cost))

    def on_stall(now: float):
        nonlocal basin, win, slot
        log.basins.append((now, win.cost))
        if xover:
            to_archive(now, win)
        if log.kicks and log.kicks[-1][3] is not None and log.kicks[-1][4] is None:
            log.kicks[-1][4] = win.cost
            kb.update(log.kicks[-1][1], max(0.0, math.log(log.kicks[-1][3]) - math.log(win.cost)))
        if basin is None or win.cost <= basin.cost * (1 + slack):
            basin = save(win, os.path.join(workdir, "jbasin.blif"))
        if elites is not None:
            elites.update(slot, win.cost, lambda: save(win, elites.s[slot].blif))
            if len(elites.s) > 1 and rng.random() < elite_p:
                slot = elites.other(slot, rng)
                e = elites.s[slot]
                adopt(e.blif, copy.deepcopy(e.recipe), e.netlist, e.cost, e.raw)
                basin = save(cur, os.path.join(workdir, "jbasin.blif"))
                win = save(cur, os.path.join(workdir, "jwin.blif"))
                log.multistart["jumps"].append((now, slot, e.cost))
                return
        adopt(basin.blif, copy.deepcopy(basin.recipe), basin.netlist, basin.cost, basin.raw)
        name = kb.choose(rng)
        try:
            blif, nl = remap(cur.blif, kick_script(name, rng.randrange(1 << 16)), cur.recipe)
            nl, cost, raw, r2 = settle(nl, cur.recipe)
        except Exception:
            cost = math.inf
        base_cost = basin.cost
        if math.isfinite(cost) and cost > 0 and vetted(nl, cost):
            log.kicks.append([now, name, cost, base_cost, None])
            adopt(blif, copy.deepcopy(r2), nl, cost, raw)
            log.steps.append((time.perf_counter() - tstart, "kick", name, cost, True, 0.0))
            if cost < best_cost * (1 - 1e-9):
                set_best(nl, cost, cur.recipe)
        else:
            kb.update(name, 0.0)
        win = save(cur, os.path.join(workdir, "jwin.blif"))

    def run_probe():
        """C: probe every single global transformation of the start state, adopt the best improving
        one of each kind (in render order), set the op weights."""
        nonlocal win, subst_w, cell_w
        table, info = probe_start(cur.netlist, cur.cost, cur.recipe, lib, est, impls,
                                  deadline=lambda: time.perf_counter() - tstart > 0.1 * time_budget, iso=iso)
        log.probe, log.probe_info = table, info
        is_cell = [e for e in table if e[1].startswith("cell=")]
        is_sub = [e for e in table if e[0] != "*" and not e[1].startswith("cell=")]
        cell_w = probe_weights([((t, d[5:]), x) for t, d, x in is_cell], q=1.0)
        subst_w = probe_weights([((t, d), x) for t, d, x in is_sub], q=0.25)
        kinds = (("cell", is_cell), ("fanout", [e for e in table if e[1].startswith("fo_k=")]),
                 ("subst", is_sub), ("iso", [e for e in table if e[1].startswith("iso_min_fo=")]),
                 ("pobuf", [e for e in table if e[1].startswith("po_buf_levels=")]))
        for kind, entries in kinds:
            ok = [e for e in entries if math.isfinite(e[2]) and e[2] < -1e-9]
            if not ok or remaining() <= 0:
                continue
            t, d, _ = min(ok, key=lambda e: e[2])
            r2 = copy.deepcopy(cur.recipe)
            if kind == "cell":
                r2.cellmap[t] = d[5:]
            elif kind == "fanout":
                r2.fo_k = int(d[5:])
            elif kind == "subst":
                r2.subst[t] = d
            elif kind == "iso":
                r2.iso_min_fo, r2.iso_kdepth, r2.iso_form = int(d.split("=")[1]), 6, "or0"
            else:
                r2.po_buf_levels = int(d.split("=")[1])
            try:
                blif, nl = remap(cur.blif, "", r2)
                cost = est.cost(nl) if nl is not None and not undriven_nets(nl) else math.inf
            except Exception:
                cost = math.inf
            if math.isfinite(cost) and cost < cur.cost * (1 - 1e-9) and vetted(nl, cost):
                adopt(blif, r2, nl, cost)
                info["adopted"].append([kind, t, d, cost])
                win = save(cur, os.path.join(workdir, "jwin.blif"))
                if cost < best_cost * (1 - 1e-9):
                    set_best(nl, cost, r2)
        info["seconds"] = time.perf_counter() - tstart

    def run_multistart():
        """Render openings x mappers, polish the best different ones, start from the best."""
        nonlocal elites, win
        t_begin = time.perf_counter()
        share = min(MULTISTART_SHARE * time_budget, remaining())
        left = lambda frac=1.0: frac * share - (time.perf_counter() - t_begin)  # noqa: E731
        render_share = 0.6 if polish else 1.0
        base = cur.recipe
        large = len(orig.gates) >= ms.LARGE_GATES
        scripts = openings(_abc_has, deep if large else 0, seed if large else 0)
        src = optimize_to_blif(orig, "", os.path.join(workdir, "optcache"), workdir)
        pool, aigs = [("start", base.mapper, cur)], {}
        for m in [base.mapper] + [m for m in MAPPERS if m != base.mapper]:
            r = copy.deepcopy(base)
            r.mapper = m
            for name, script in scripts.items():
                if left(render_share) <= fixed_seconds(script) * (name not in aigs):
                    continue
                try:
                    blif, nl = (remap(aigs[name], "", r, left()) if name in aigs
                                else remap(src, script, r, left()))
                    if name not in aigs:
                        aigs[name] = shutil.copy(blif, os.path.join(workdir, f"jms_{name}.blif"))
                    ok = nl is not None and not undriven_nets(nl) and (ver is None or ver.screen(nl))
                    cost = est.cost(nl) if ok else math.inf
                except Exception:
                    cost = math.inf
                if math.isfinite(cost) and cost > 0:
                    pool.append((name, m, JointState(aigs[name], r, nl, cost)))
        pool.sort(key=lambda x: x[2].cost)
        info = log.multistart = {"openings": [[n, m, s.cost] for n, m, s in pool], "jumps": []}
        picked = diverse([x[2] for x in pool], N_ELITES)
        names = {id(s): [n, m] for n, m, s in pool}
        info["picked"] = [names[id(s)] + [s.cost] for s in picked]
        for i, s in enumerate(picked):
            picked[i] = save(s, os.path.join(workdir, f"jel{i}.blif"))
            if polish and s.raw is None and left() > 0:          # "start" is polished already
                nl, cost, raw, r = settle(s.netlist, s.recipe, left() / (len(picked) - i), start=True)
                if math.isfinite(cost):
                    picked[i].netlist, picked[i].cost, picked[i].raw, picked[i].recipe = nl, cost, raw, r
            info["picked"][i].append(picked[i].cost)
        elites = Elites(diverse(sorted(picked, key=lambda s: s.cost), N_ELITES))   # some may have met
        info["seconds"] = time.perf_counter() - t_begin

    def enter(i: int) -> bool:
        """Start from elite ``i``; False if it turned out to be wrong."""
        nonlocal win, slot
        e = elites.s[i]
        if not vetted(e.netlist, e.cost):
            return False
        slot = i
        adopt(e.blif, copy.deepcopy(e.recipe), e.netlist, e.cost, e.raw)
        win = save(cur, os.path.join(workdir, "jwin.blif"))
        if cur.cost < best_cost * (1 - 1e-9):
            set_best(cur.netlist, cur.cost, cur.recipe)
        return True

    def run_final():
        """Exhaustive descent on the best netlist; its edits are exact, so one proof at the end."""
        nonlocal next_v, reverts
        t_begin = time.perf_counter()
        keep = max(proof_reserve(), min(2 * ver.last_seconds + 0.2, 0.05 * time_budget)) if ver else 0.0
        cells = log.recipe.get("cellmap") or cur.recipe.cellmap
        nl, cost, info = final_descent(best_nl, best_cost, acts["local"], lib, cells, est, rng,
                                       stop=lambda: remaining() <= keep)
        info["seconds"] = time.perf_counter() - t_begin
        log.final = info
        if cost < best_cost * (1 - 1e-9):
            next_v = ver.check(nl, max(0.5, min(ver.limit, remaining()))) if ver else None
            if next_v is False:
                reverts += 1
            else:
                set_best(nl, cost)

    def long_proof():
        """Last attempt at an undecided best; a refuted one is replaced by the best proven netlist."""
        nonlocal best_nl, best_cost, best_v, next_v, reverts
        if best_v is not None:
            return
        next_v = ver.prove(best_nl, timeout=max(0.5, min(PROOF_RESERVE[0], remaining())))
        if next_v is False:
            reverts += 1
            best_v = False
            if log.proven_netlist is not None:
                best_nl, best_cost, best_v = log.proven_netlist, log.proven_cost, True
        elif next_v:
            set_best(best_nl, best_cost)

    def polish_start(types: bool = True):
        nonlocal win
        raw, nl, cost, r0 = structure_key(cur.netlist, cells=False), cur.netlist, cur.cost, cur.recipe
        if types:
            t_end_ = time.perf_counter() + POLISH_SHARE * time_budget
            nl, cost = timed(log.polish, cost, lambda: type_descent(
                nl, cost, lib, est, rng, stop=lambda: remaining() <= 0 or time.perf_counter() > t_end_))
            r0 = dataclasses.replace(copy.deepcopy(r0), cellmap=common_cells(nl, r0.cellmap))
        nl, cost, r0 = run_polish(nl, cost, r0, start=True)
        if vetted(nl, cost):
            adopt(cur.blif, r0, nl, cost, raw)
            win = save(cur, os.path.join(workdir, "jwin.blif"))
            if cost < best_cost * (1 - 1e-9):
                set_best(nl, cost, cur.recipe)

    elites, slot = None, 0
    next_v = best_v = safe = None
    if ver:                                    # the start state is the first "best"
        next_v = ver.check(cur.netlist)
        if next_v is False:                    # start from the unoptimised AIG instead
            cur.blif = shutil.copy(optimize_to_blif(orig, "", os.path.join(workdir, "optcache"), workdir),
                                   os.path.join(workdir, "jcur.blif"))
            cur.netlist = render(cur.blif, cur.recipe, orig, lib, workdir, space)
            cur.cost, reverts = est.cost(cur.netlist), 1
            next_v = ver.check(cur.netlist)
            win = save(cur, os.path.join(workdir, "jwin.blif"))
        set_best(cur.netlist, cur.cost, cur.recipe)
    if probe:
        run_probe()
    if polish:                                 # before multistart: the openings inherit the cells found here
        polish_start()
    if multistart:
        run_multistart()
        order = sorted(range(len(elites.s)), key=lambda i: elites.s[i].cost)
        good = next((j for j, i in enumerate(order) if enter(i)), len(order))
        elites.s = [elites.s[i] for i in order[good:]] or [save(cur, os.path.join(workdir, "jel0.blif"))]
        slot = 0
    if polish and cur.raw is None:             # time ran out before this elite was polished
        polish_start(types=False)

    while remaining() > (0.0 if final else proof_reserve()):
        el = time.perf_counter() - tstart
        temp = t0 * (t_end / t0) ** (el / horizon)
        g = gb.choose(rng)
        op = ob[g].choose(rng)
        ts = time.perf_counter()
        rendered = False
        try:
            cand = candidate(g, op)
        except Exception:
            cand = None
        nl = cand[2] if cand else None
        cost, raw = math.inf, cur.raw
        if rendered and cand:
            nl, cost, raw, r2 = settle(nl, cand[1], target=cur.cost * math.exp(temp))
            cand = cand[0], r2, nl
        elif nl is not None and not undriven_nets(nl):
            cost = est.cost(nl)
            if g == "recipe" and op != "typeall":      # edited like a render would: the old raw netlist is
                raw = None                             # no longer what this state stands for
        dt = max(time.perf_counter() - ts, 1e-3)
        log.group_time[g] += dt
        xs = log.xstats.get(op)
        if xs is not None:
            xs[0] += 1
            xs[1] += math.isfinite(cost) and cost > 0
        if not (math.isfinite(cost) and cost > 0):
            gb.update(g, 0.0)
            ob[g].update(op, 0.0)
            continue
        delta = math.log(cost) - math.log(cur.cost)
        accept = delta < 0 or rng.random() < math.exp(-delta / max(temp, 1e-12))
        if ver and accept:
            accept = vetted(nl, cost, op)
            delta = delta if accept else max(delta, 0.0)         # a refuted gain earns no credit
        reward = max(0.0, -delta) / dt
        gb.update(g, reward)
        ob[g].update(op, reward)
        log.steps.append((time.perf_counter() - tstart, g, op, cost, accept, dt))
        if len(log.steps) % 50 == 1:
            log.group_probs.append((time.perf_counter() - tstart, gb.probs()))
            log.op_probs.append((time.perf_counter() - tstart, {x: ob[x].probs() for x in GROUPS}))
        improved = delta < -1e-9
        if accept:
            if xs is not None:
                xs[2] += 1
            adopt(cand[0], cand[1], nl, cost, raw)
            if cost < win.cost * (1 - 1e-9):
                win = save(cur, os.path.join(workdir, "jwin.blif"))
        if accept and cost < best_cost * (1 - 1e-9):
            set_best(nl, cost, cand[1])
        stall_n = 0 if improved else stall_n + 1
        if stall_n >= stall:
            stall_n = 0
            on_stall(time.perf_counter() - tstart)
    log.group_probs.append((time.perf_counter() - tstart, gb.probs()))
    log.op_probs.append((time.perf_counter() - tstart, {x: ob[x].probs() for x in GROUPS}))
    if log.kicks and log.kicks[-1][4] is None:
        log.kicks[-1][4] = win.cost
    horizon = time_budget
    if final:
        run_final()
    if ver:
        long_proof()
        log.verify = {**ver.stats, "reverts": reverts,
                      "best_verdict": {True: "proven", None: "undecided", False: "refuted"}[best_v]}
    return best_nl, best_cost, log
