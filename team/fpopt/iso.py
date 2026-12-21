"""PI isolation: a pure netlist transform (no ABC; ABC would strip the constants).

A constant net K0 = and(A, B) (or K1 = or(A, B)) is built from one source PI p, where
A = p and B = nand(p, p) = NOT p, each passed through ``kdepth`` self-connected buffer-like gates
(or(x,x) / and(x,x), alternating).  Every isolated PI q gets ONE isolation gate form(K, q), e.g.
"or0" = or(K0, q) = q, and every gate input that read q reads it instead.  Primary outputs that are
directly a PI are not touched.  With ``absorb_not`` a NOT gate whose input is an isolated PI is
replaced by the matching inverter form on the same constant (or0 -> nor(K0, q) = NOT q).

The identity / inverter forms are derived mechanically from the gate semantics (netlist._eval).
Gate count delta = #isolation gates + (2 * kdepth + 2) chain gates, where an isolated PI needs an
isolation gate iff it still has a reader after the NOT absorption (absorbed NOTs are replaced by
one gate each, so they do not change the count).
"""
from __future__ import annotations

import itertools

from .netlist import GATE_TYPES, ONE_INPUT, Gate, Netlist, _eval

_X, _M = 0b10, 0b11
_TWO = tuple(t for t in GATE_TYPES if t not in ONE_INPUT)


def _forms():
    buf, inv = [], []
    for t in _TWO:
        for c in (0, 1):
            y = _eval(t, [_X, _M if c else 0], _M)
            if y == _X:
                buf.append(f"{t}{c}")
            elif y == ~_X & _M:
                inv.append(f"{t}{c}")
    return tuple(buf), tuple(inv)


BUF_FORMS, INV_FORMS = _forms()          # ("and1", "or0", "xor0", "xnor1"), ("nand1", "nor0", "xnor0", "xor1")


def form_parts(form: str) -> tuple[str, int]:
    """"or0" -> ("or", 0)."""
    return form[:-1], int(form[-1])


def _tt(t: str) -> int:
    return _eval(t, [0b1010, 0b1100], 0xF)


# buffer form -> inverter form on the same constant (the complement gate type)
INV_OF = {f: next(g for g in INV_FORMS if form_parts(g)[1] == form_parts(f)[1]
                  and _tt(form_parts(g)[0]) == ~_tt(form_parts(f)[0]) & 0xF) for f in BUF_FORMS}

_uid = itertools.count()


def iso_on(r) -> bool:
    """Recipe-level switch: isolation may be active (the selected set can still be empty)."""
    return bool(r.iso_min_fo > 0 or r.iso_flip)


def pi_fanout(nl: Netlist) -> dict[str, int]:
    """Number of gate input pins reading each PI."""
    fo = {p: 0 for p in nl.inputs}
    for g in nl.gates:
        for i in g.ins:
            if i in fo:
                fo[i] += 1
    return fo


def iso_select(nl: Netlist, min_fo: int, flip) -> set[str]:
    """{PI: fanout >= min_fo} (empty when min_fo <= 0) symmetric-difference the PIs in flip."""
    fo = pi_fanout(nl)
    s = {p for p, n in fo.items() if min_fo > 0 and n >= min_fo}
    return s ^ (set(flip) & set(fo))


def source_pi(nl: Netlist) -> str:
    fo = pi_fanout(nl)
    return min(fo, key=lambda p: (-fo[p], p))


def pi_isolate(nl: Netlist, isolated, kdepth: int, form: str, absorb_not: bool,
               cellmap: dict[str, str]) -> Netlist:
    """See the module doc.  Returns a copy; module / port / PI / PO names and order unchanged."""
    assert form in BUF_FORMS, form
    out = nl.copy()
    iso = set(isolated) & set(out.inputs)
    if not iso:
        return out
    t, c = form_parts(form)
    inv_t = form_parts(INV_OF[form])[0]
    used = {g.out for g in out.gates} | set(out.inputs) | set(out.outputs) | {g.name for g in out.gates}

    def fresh():
        while True:
            n = f"_iso{next(_uid)}"
            if n not in used and n + "g" not in used:
                used.update((n, n + "g"))
                return n

    k = fresh()
    absorbed = [g for g in out.gates if absorb_not and g.type == "not" and g.ins[0] in iso]
    for g in absorbed:
        g.type, g.ins, g.cell = inv_t, [k, g.ins[0]], cellmap[inv_t]
    ab = {id(g) for g in absorbed}
    readers = {q: [g for g in out.gates if id(g) not in ab and q in g.ins] for q in sorted(iso)}
    if not absorbed and not any(readers.values()):
        return out                                   # nothing reads an isolated PI: no dangling chain
    p = source_pi(nl)
    new: list[Gate] = []

    def gate(typ, ins, net=None):
        net = net or fresh()
        new.append(Gate(net + "g", typ, net, list(ins), cellmap[typ]))
        return net

    def chain(x):
        for j in range(kdepth):
            x = gate(("or", "and")[j % 2], (x, x))
        return x
    a = chain(p)
    b = chain(gate("nand", (p, p)))
    gate("or" if c else "and", (a, b), k)
    for q, rs in readers.items():
        if not rs:
            continue
        n = gate(t, (k, q))
        for g in rs:
            g.ins = [n if i == q else i for i in g.ins]
    out.gates += new
    return out
