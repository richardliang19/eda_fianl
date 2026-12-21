"""Small-window resynthesis and simulation-guided resubstitution on the *mapped* netlist.

Both are local ops: they change a handful of gates in place and leave the rest of the netlist
bit-identical, so (unlike an AIG action) they keep every earlier local edit.

winresyn  : random root, cut of <= 4 inputs, the gates used only inside the cone (MFFC) are replaced
            by a random other implementation of the same truth table.  Exact by construction.
simresub  : a gate output is replaced by an existing net, its complement or one 2-input gate on two
            existing nets, when simulation on fixed patterns shows no difference at any PO (so
            observability don't-cares are used).  Only PROBABLY correct: the caller must prove it.

Implementations: functions of <= 3 inputs come from an enumeration over all library gate types
(``_table3``: per truth table and tree size a sample of decompositions, so a random descent draws
from a very large set of circuits); functions of 4 inputs are split once (AND/OR/XOR type
bi-decomposition with don't-cares, else Shannon) into functions of <= 3 inputs.
"""
from __future__ import annotations

import itertools
import random
from functools import lru_cache

from .gatesearch import sweep_dangling
from .netlist import CONST0, CONST1, ONE_INPUT, Gate, Netlist, _eval

T2 = ("and", "or", "nand", "nor", "xor", "xnor")
MAX_TREE = 7                              # largest enumerated tree (gates) for <= 3 inputs
KEEP = 48                                 # decompositions kept per (function, size)
V3 = (0xAA, 0xCC, 0xF0)
V4 = (0xAAAA, 0xCCCC, 0xF0F0, 0xFF00)
M3, M4 = 0xFF, 0xFFFF
_uid = itertools.count()


# ------------------------------------------------------------ implementations
def _enumerate(vars_, mask: int, max_size: int, keep: int) -> dict[int, dict[int, list]]:
    """tt -> {tree size -> sample of (type, (tt, size)[, (tt, size)])}; size 0 = a variable."""
    rng = random.Random(0)                # the table is the same in every run
    by_size: list[set[int]] = [set(vars_)]
    table: dict[int, dict[int, list]] = {v: {0: [i]} for i, v in enumerate(vars_)}
    for s in range(1, max_size + 1):
        seen: dict[int, int] = {}
        new: dict[int, list] = {}

        def put(tt, item):
            n = seen[tt] = seen.get(tt, 0) + 1
            b = new.setdefault(tt, [])
            if len(b) < keep:
                b.append(item)
            else:                         # reservoir: a uniform sample of all decompositions
                j = int(rng.random() * n)
                if j < keep:
                    b[j] = item
        for a in sorted(by_size[s - 1]):
            put(~a & mask, ("not", (a, s - 1)))
            put(a, ("buf", (a, s - 1)))
        for i in range((s - 1) // 2 + 1):
            j = s - 1 - i
            for a in sorted(by_size[i]):
                for b in sorted(by_size[j]):
                    if i == j and b < a:
                        continue
                    p = ((a, i), (b, j))
                    x = a & b
                    put(x, ("and", *p))
                    put(~x & mask, ("nand", *p))
                    x = a | b
                    put(x, ("or", *p))
                    put(~x & mask, ("nor", *p))
                    x = a ^ b
                    put(x, ("xor", *p))
                    put(~x & mask, ("xnor", *p))
        for tt, b in new.items():
            table.setdefault(tt, {})[s] = b
        by_size.append(set(new))
    return table


@lru_cache(maxsize=1)
def _table3() -> dict:
    return _enumerate(V3, M3, MAX_TREE, KEEP)


@lru_cache(maxsize=1)
def _small4() -> tuple:
    """4-variable functions of <= 2 gates: the first operand of a bi-decomposition."""
    return tuple(sorted(_enumerate(V4, M4, 2, 1)))


def _cof(tt: int, i: int) -> tuple[int, int]:
    """Cofactors (x_i = 0, x_i = 1) of a 4-variable truth table, both again on 4 variables."""
    v, sh = V4[i], 1 << i
    lo, hi = tt & ~v & M4, tt & v
    return lo | lo << sh, hi | hi >> sh


@lru_cache(maxsize=1 << 16)
def support(tt: int) -> tuple[int, ...]:
    return tuple(i for i in range(4) if len(set(_cof(tt, i))) == 2)


def _to3(tt: int, sup) -> int:
    """Truth table over V3 of a 4-variable function that only depends on ``sup`` (<= 3 vars)."""
    out = 0
    for m in range(8):
        idx = sum(((m >> k) & 1) << v for k, v in enumerate(sup))
        out |= ((tt >> idx) & 1) << m
    return out


@lru_cache(maxsize=1 << 16)
def _min_size(tt: int) -> int:
    sup = support(tt)
    return min(_table3()[_to3(tt, sup)]) if len(sup) <= 3 else 99


@lru_cache(maxsize=4096)
def _splits4(f: int) -> tuple:
    """Every (gates needed, type, g, h) with f = type(g, h), g of <= 2 gates, h of <= 3 inputs."""
    out = []
    for g in _small4():
        for t in T2:
            if t in ("xor", "xnor"):
                h = f ^ g ^ (M4 if t == "xnor" else 0)
                hs = {h} if len(support(h)) <= 3 else set()
            else:
                want = ~f & M4 if t in ("nand", "or") else f       # and-form: want = g' & h'
                gg = ~g & M4 if t in ("or", "nor") else g
                if want & ~gg:
                    continue
                lo, hi, hs = want, want | ~gg & M4, set()          # any h' in [lo, hi] will do
                for i in range(4):
                    a, b = _cof(lo, i), _cof(hi, i)
                    l2, h2 = a[0] | a[1], b[0] & b[1]
                    if not l2 & ~h2:
                        hs |= {l2, h2}
                if t in ("or", "nor"):
                    hs = {~h & M4 for h in hs}
            out += [(1 + _min_size(g) + _min_size(h), t, g, h) for h in sorted(hs) if len(support(h)) <= 3]
    return tuple(sorted(out))


def _tree(tt: int, size: int, names, rng: random.Random):
    """Random expression of the 3-variable function ``tt`` with exactly ``size`` gates."""
    d = rng.choice(_table3()[tt][size])
    if size == 0:
        return names[d]
    return (d[0],) + tuple(_tree(a, s, names, rng) for a, s in d[1:])


def _rand3(tt4: int, max_gates: int, rng: random.Random):
    sup = support(tt4)
    tt = _to3(tt4, sup)
    sizes = [s for s in _table3()[tt] if s <= max_gates]
    return _tree(tt, rng.choice(sizes), (sup + (0, 0, 0))[:3], rng) if sizes else None


def random_impl(tt4: int, max_gates: int, rng: random.Random):
    """Random expression (nested tuples over variable indices 0..3) of a 4-variable truth table, or
    None.  ``max_gates`` bounds the tree; shared sub-trees make the circuit smaller."""
    if len(support(tt4)) <= 3:
        return _rand3(tt4, max_gates, rng)
    opts = [o for o in _splits4(tt4) if o[0] <= max_gates]
    if opts and rng.random() < 0.8:
        need, t, g, h = rng.choice(opts)
        spare = max_gates - need
        eg = _rand3(g, _min_size(g) + rng.randint(0, spare), rng)
        eh = _rand3(h, _min_size(h) + rng.randint(0, spare), rng)
        return (t, eg, eh)
    i = rng.randrange(4)                                           # Shannon on x_i
    f0, f1 = _cof(tt4, i)
    e0, e1 = _rand3(f0, _min_size(f0), rng), _rand3(f1, _min_size(f1), rng)
    form = rng.randrange(3)
    if form == 0:
        return ("or", ("and", i, e1), ("and", ("not", i), e0))
    if form == 1:
        return ("nand", ("nand", i, e1), ("nand", ("not", i), e0))
    return ("xor", e0, ("and", i, _rand3(f0 ^ f1, _min_size(f0 ^ f1), rng)))


def canon(e):
    """Input-order independent form of an expression."""
    if not isinstance(e, tuple):
        return str(e)
    return f"{e[0]}({','.join(sorted(canon(x) for x in e[1:]))})"


def flatten(e) -> tuple[list, object]:
    """Expression -> ([(type, sources)], output source); source = variable index or ("g", j).
    Identical sub-terms become one gate."""
    gates, index = [], {}

    def walk(x):
        if not isinstance(x, tuple):
            return x
        key = (x[0], tuple(sorted((walk(y) for y in x[1:]), key=str)))
        if key not in index:
            index[key] = ("g", len(gates))
            gates.append(key)
        return index[key]
    return gates, walk(e)


# ------------------------------------------------------------ winresyn
def _grow(root: Gate, drv, fo, pos, rng: random.Random, max_cone: int = 10):
    """(leaves, cone gates root first) of a random cut of <= 4 inputs around ``root``."""
    cone = {root.out: root}
    leaves = [i for i in dict.fromkeys(root.ins) if not i.startswith("1'b")]
    target = rng.randint(1, max_cone)
    while len(cone) < target:
        opts, w = [], []
        for n in leaves:
            g = drv.get(n)
            if g is None:
                continue
            new = {i for i in g.ins if not i.startswith("1'b")} - set(leaves) - set(cone)
            if len(leaves) - 1 + len(new) <= 4:
                opts.append((n, new))
                free = n not in pos and all(s.out in cone for s in fo.get(n, ()))
                w.append(4.0 if free else 1.0)      # gates used only inside really go away
        if not opts:
            break
        n, new = rng.choices(opts, weights=w)[0]
        leaves.remove(n)
        cone[n] = drv[n]
        leaves += sorted(new)
    return leaves, cone


def _cone_tt(root: str, leaves, cone) -> tuple[int, str]:
    """(truth table over V4, structural expression) of ``root``."""
    val = {n: V4[i] for i, n in enumerate(leaves)}
    expr = {n: str(i) for i, n in enumerate(leaves)}
    val[CONST0], val[CONST1], expr[CONST0], expr[CONST1] = 0, M4, "c0", "c1"

    def walk(n):
        if n not in val:
            g = cone[n]
            for i in g.ins:
                walk(i)
            val[n] = _eval(g.type, [val[i] for i in g.ins], M4)
            expr[n] = f"{g.type}({','.join(sorted(expr[i] for i in g.ins))})"
    walk(root)
    return val[root], expr[root]


def _mffc(root: str, cone, fo, pos) -> set[str]:
    """Gates of the cone that nobody outside reads once the root is replaced."""
    dead = {root}
    grew = True
    while grew:
        grew = False
        for n in cone:
            if n not in dead and n not in pos and all(s.out in dead for s in fo.get(n, ())):
                dead.add(n)
                grew = True
    return dead


def winresyn(nl: Netlist, k: int, cellmap: dict[str, str], rng: random.Random) -> Netlist | None:
    """Re-implement up to ``k`` disjoint windows.  New gates take the cell of a removed gate of the
    same type, else of a random present gate of that type, else ``cellmap``."""
    if not nl.gates:
        return None
    out = nl.copy()
    pos, drv, fo = set(out.outputs), out.driver_map(), out.fanout_map()
    nets = set(drv) | set(out.inputs) | pos
    cells: dict[str, list[str]] = {}
    for g in out.gates:
        cells.setdefault(g.type, []).append(g.cell)
    touched: set[str] = set()
    dead_ids: set[int] = set()
    new_gates: list[Gate] = []
    done, lost_leaf = 0, False
    roots = list(drv)
    for _ in range(4 * k + 8):
        if done >= k:
            break
        root = rng.choice(roots)
        if root in touched:
            continue
        leaves, cone = _grow(drv[root], drv, fo, pos, rng)
        if not leaves or (set(cone) | set(leaves)) & touched:   # fanouts there changed in this move already
            continue
        tt, old = _cone_tt(root, leaves, cone)
        gone = _mffc(root, cone, fo, pos)
        impl = None
        for _try in range(6):
            e = random_impl(tt, len(gone) + 2, rng)
            if e is None or canon(e) == old:
                continue
            gates, o = flatten(e)
            if len(gates) <= len(gone) + 1 and (gates or root not in pos):
                impl = gates, o
                break
        if impl is None:
            continue
        gates, o = impl
        pool: dict[str, list[str]] = {}
        for n in gone:
            pool.setdefault(cone[n].type, []).append(cone[n].cell)

        names: list[str] = []
        for j in range(len(gates)):
            n = root
            if j < len(gates) - 1:
                n = f"_w{next(_uid)}"
                while n in nets:
                    n = f"_w{next(_uid)}"
            names.append(n)

        def src(x):
            return names[x[1]] if isinstance(x, tuple) else leaves[x]
        used = set()
        for (t, ins), n in zip(gates, names):
            c = pool[t].pop() if pool.get(t) else rng.choice(cells[t]) if t in cells else cellmap[t]
            s = [src(x) for x in ins]
            used |= set(s)
            new_gates.append(Gate(n + "w", t, n, s, c))
        if not gates:                               # the window is a wire
            for s in fo.get(root, ()):
                s.ins = [leaves[o] if i == root else i for i in s.ins]
            used.add(leaves[o])
        dead_ids |= {id(cone[n]) for n in gone}
        touched |= set(cone) | set(leaves) | {s.out for s in fo.get(root, ())}
        lost_leaf |= not set(leaves) <= used
        done += 1
    if not done:
        return None
    out.gates = [g for g in out.gates if id(g) not in dead_ids] + new_gates
    if lost_leaf:
        sweep_dangling(out)
    return out


# ------------------------------------------------------------ simresub
class SimResub:
    """Simulation-guided resubstitution with fixed patterns (half uniform, half biased to 0 or 1 so
    that wide AND/OR conditions are exercised too).  ``propose`` returns an edited netlist that
    agrees with its argument on every pattern; ``reject_last`` remembers a refuted edit."""

    def __init__(self, inputs, seed: int = 0, nbits: int = 4096):
        rng = random.Random(seed)
        self.nbits, self.mask = nbits, (1 << nbits) - 1
        q = nbits // 8

        def word(kind):
            r = rng.getrandbits(q)
            for _ in range({1: 1, 2: 2}.get(abs(kind), 0)):
                r = r & rng.getrandbits(q) if kind < 0 else r | rng.getrandbits(q)
            return r
        self.pats = {}
        for p in inputs:
            v = 0
            for kind in (0, 0, 0, 0, -1, 1, -2, 2):
                v = v << q | word(kind)
            self.pats[p] = v
        self.banned: set = set()
        self.last = None
        self._nl = None

    def _load(self, nl: Netlist):
        if self._nl is nl:                          # the same netlist is tried many times
            return
        val = dict(self.pats)
        val[CONST0], val[CONST1] = 0, self.mask
        self.order = nl.topo_gates()
        for g in self.order:
            val[g.out] = _eval(g.type, [val[i] for i in g.ins], self.mask)
        self.val, self._nl, self.pos = val, nl, set(nl.outputs)

    def _care(self, idx: int) -> tuple[int, set[str]]:
        """(patterns on which the gate's output is seen at a PO, its transitive fanout)."""
        t, val, mask = self.order[idx].out, self.val, self.mask
        alt = {t: ~val[t] & mask}
        tfo = {t}
        for g in self.order[idx + 1:]:
            if any(i in tfo for i in g.ins):
                tfo.add(g.out)
                if any(i in alt for i in g.ins):
                    v = _eval(g.type, [alt.get(i, val[i]) for i in g.ins], mask)
                    if v != val[g.out]:
                        alt[g.out] = v
        care = 0
        for o in self.pos:
            if o in alt:
                care |= alt[o] ^ val[o]
        return care, tfo

    def _options(self, g: Gate, care: int, tfo: set[str], rng: random.Random) -> dict[str, list]:
        """{"wire" | "not" | "pair": [(type, inputs)]} that match on the care patterns."""
        val = self.val
        tv = val[g.out]
        on, off = tv & care, care & ~tv
        nets = [n for n in val if n not in tfo and n not in (CONST0, CONST1)]
        opt: dict[str, list] = {"wire": [], "not": [], "pair": []}
        by_val: dict[int, str] = {}
        cover: dict[str, list[str]] = {"and": [], "nand": [], "or": [], "nor": []}
        for n in nets:
            v = val[n] & care
            by_val.setdefault(v, n)
            if v == on:
                opt["wire"].append(("buf", [n]))
            elif v == off:
                opt["not"].append(("not", [n]))
            else:
                if not on & ~v:
                    cover["and"].append(n)
                if not off & ~v:
                    cover["nand"].append(n)
                if not off & v:
                    cover["or"].append(n)
                if not on & v:
                    cover["nor"].append(n)
        goal = {"and": off, "nand": on, "or": on, "nor": off}
        for t, c in cover.items():
            c = rng.sample(c, min(len(c), 60))
            left = goal[t]
            vs = [val[n] & left for n in c]
            found = 0
            for i, j in itertools.combinations(range(len(c)), 2):
                ok = vs[i] & vs[j] == 0 if t in ("and", "nand") else vs[i] | vs[j] == left
                if ok:
                    opt["pair"].append((t, [c[i], c[j]]))
                    found += 1
                    if found >= 12:
                        break
        for n in rng.sample(nets, min(len(nets), 400)):
            for t, want in (("xor", on), ("xnor", off)):
                m = by_val.get((val[n] & care) ^ want)
                if m is not None and m != n:
                    opt["pair"].append((t, [n, m]))
        return opt

    def propose(self, nl: Netlist, cellmap: dict[str, str], rng: random.Random, tries: int = 6) -> Netlist | None:
        if not nl.gates:
            return None
        self._load(nl)
        for _ in range(tries):
            idx = rng.randrange(len(self.order))
            g = self.order[idx]
            care, tfo = self._care(idx)
            opt = self._options(g, care, tfo, rng)
            same = (g.type, sorted(g.ins))
            opt = {k: [o for o in v if (o[0], sorted(o[1])) != same and (g.out, o[0], *sorted(o[1])) not in self.banned]
                   for k, v in opt.items()}
            kinds = [k for k, v in opt.items() if v]
            if not kinds:
                continue
            t, ins = rng.choice(opt[rng.choice(kinds)])
            self.last = (g.out, t, *sorted(ins))
            return self._apply(nl, g.out, t, ins, cellmap)
        return None

    def _apply(self, nl: Netlist, net: str, t: str, ins: list[str], cellmap) -> Netlist:
        out = nl.copy()
        g = out.driver_map()[net]
        if t == "buf" and net not in self.pos:
            for s in out.gates:
                s.ins = [ins[0] if i == net else i for i in s.ins]
            out.gates = [x for x in out.gates if x is not g]
        else:
            if t != g.type:
                g.cell = cellmap[t]
            g.type, g.ins = t, list(ins)
        sweep_dangling(out)
        return out

    def reject_last(self) -> None:
        if self.last is not None:
            if len(self.banned) > 5000:
                self.banned.clear()
            self.banned.add(self.last)
            self.last = None
