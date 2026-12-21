"""Mechanically enumerated global type substitutions (no knowledge of the estimator).

For every gate type T of the library, ``enumerate_impls`` lists ALL circuits of <= k library gates
(any type, any input wiring, repeated inputs allowed) whose truth table equals T's, except the
identity T itself.  It is a pure function of the library.  Constants are not used: the library
has no constant cells.

An implementation is written as a nested string over the inputs ``a`` (and ``b``), e.g.
``nand(a,a)`` or ``not(and(a,b))``; the string is the id stored in the recipe and replayed by
``apply_subst``.  A transformation (T, impl) replaces EVERY gate of type T by impl.

Enumeration: gates are added one by one; each new gate reads inputs or earlier gates (2-input
types are commutative so their input pair is unordered), identical gates are never created twice,
the last gate is the output and every earlier gate must be read by a later one.  Result order is
deterministic (by gate count, then enumeration order), duplicates are removed by their string.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache

from .netlist import GATE_TYPES, ONE_INPUT, Gate, Netlist, _eval

_A, _B, _MASK = 0b1010, 0b1100, 0xF
_uid = itertools.count()


@dataclass(frozen=True)
class Impl:
    type: str                                     # the replaced type T
    gates: tuple                                  # ((gate type, (src, ...)), ...); src = "a" | "b" | int
    s: str                                        # nested string (id)


def _arity(t: str) -> int:
    return 1 if t in ONE_INPUT else 2


def render_impl(gates) -> str:
    def r(src):
        if isinstance(src, str):
            return src
        t, ins = gates[src]
        return f"{t}({','.join(r(i) for i in ins)})"
    return r(len(gates) - 1)


@lru_cache(maxsize=None)
def parse_impl(s: str) -> tuple:
    """Nested string -> gate tuple (shared identical sub-terms are merged)."""
    gates: list = []
    index: dict = {}
    pos = 0

    def term():
        nonlocal pos
        if s[pos] in "ab" and (pos + 1 == len(s) or s[pos + 1] in ",)"):
            pos += 1
            return s[pos - 1]
        j = s.index("(", pos)
        t = s[pos:j]
        if t not in GATE_TYPES:
            raise ValueError(f"bad gate type {t!r} in {s!r}")
        pos = j + 1
        ins = [term()]
        while s[pos] == ",":
            pos += 1
            ins.append(term())
        assert s[pos] == ")", s
        pos += 1
        key = (t, tuple(ins))
        if key not in index:
            index[key] = len(gates)
            gates.append(key)
        return index[key]
    out = term()
    if pos != len(s) or out != len(gates) - 1:
        raise ValueError(f"cannot parse impl {s!r}")
    return tuple(gates)


def _tt_of(gates) -> int:
    v: list[int] = []
    for t, ins in gates:
        v.append(_eval(t, [_A if i == "a" else _B if i == "b" else v[i] for i in ins], _MASK))
    return v[-1]


def impl_truth_table(s: str, n: int) -> int:
    return _tt_of(parse_impl(s))


def enumerate_impls(lib, k: int = 2) -> dict[str, list[Impl]]:
    types = [t for t in GATE_TYPES if lib.by_type.get(t)]
    out: dict[str, list[Impl]] = {}
    for target in types:
        n = _arity(target)
        vars_ = ("a", "b")[:n]
        want = _eval(target, [_A] if n == 1 else [_A, _B], _MASK)
        ident = render_impl(((target, vars_),))
        found: dict[str, Impl] = {}

        def grow(gates):
            if gates:
                used = {i for _, ins in gates for i in ins if not isinstance(i, str)}
                if all(j in used for j in range(len(gates) - 1)) and _tt_of(gates) == want:
                    s = render_impl(gates)
                    if s != ident and s not in found:
                        found[s] = Impl(target, tuple(gates), s)
            if len(gates) == k:
                return
            srcs = list(vars_) + list(range(len(gates)))
            for t in types:
                pairs = ([(x,) for x in srcs] if _arity(t) == 1
                         else list(itertools.combinations_with_replacement(srcs, 2)))
                for ins in pairs:
                    g = (t, ins)
                    if g not in gates:
                        grow(gates + [g])
        grow([])
        out[target] = sorted(found.values(), key=lambda i: len(i.gates))   # stable: keeps order
    return out


def impl_types(s: str) -> set[str]:
    return {t for t, _ in parse_impl(s)}


def apply_subst(nl: Netlist, subst: dict[str, str], cellmap: dict[str, str]) -> Netlist:
    """Replace every gate whose type is in ``subst`` by its implementation (simultaneous: gates
    created here are never substituted again).  New gates use ``cellmap``.  Returns a copy."""
    out = nl.copy()
    if not subst:
        return out
    gates: list[Gate] = []
    for g in out.gates:
        s = subst.get(g.type)
        if not s:
            gates.append(g)
            continue
        impl = parse_impl(s)
        nets: list[str] = []
        for j, (t, ins) in enumerate(impl):
            src = [g.ins[0] if i == "a" else g.ins[1] if i == "b" else nets[i] for i in ins]
            if j == len(impl) - 1:
                gates.append(Gate(g.name, t, g.out, src, cellmap[t]))
            else:
                net = f"_sb{next(_uid)}"
                gates.append(Gate(net + "g", t, net, src, cellmap[t]))
                nets.append(net)
    out.gates = gates
    return out


def po_buffer_levels(nl: Netlist, levels: int, buf_cell: str) -> Netlist:
    """Insert ``levels`` buffers in front of every gate-driven primary output (sinks inside the
    circuit keep reading the unbuffered net).  Function preserving.  Returns a copy."""
    out = nl.copy()
    if levels <= 0:
        return out
    drv = out.driver_map()
    fo = out.fanout_map()
    done: set[str] = set()
    for o in out.outputs:
        g = drv.get(o)
        if g is None or o in done:
            continue
        done.add(o)
        t = f"_pb{next(_uid)}"
        g.out = t
        for s in fo.get(o, []):
            s.ins = [t if i == o else i for i in s.ins]
        prev = t
        for lv in range(levels):
            net = o if lv == levels - 1 else f"_pb{next(_uid)}"
            out.gates.append(Gate(f"{net}_pbg{lv}" if net == o else net + "g", "buf", net, [prev], buf_cell))
            prev = net
    return out
