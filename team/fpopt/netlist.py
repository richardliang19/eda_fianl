"""Gate-level netlist model, Verilog reader/writer and bit-parallel simulation.

Two Verilog flavours are handled:
  * primitive form  (contest input):  ``and g0 (out, in1, in2);``  -- output first
  * cell form       (contest output): ``and_3 g0 (A, B, Y);``      -- output last,
    or named ``and_3 g0 (.A(a), .B(b), .Y(y));`` as written by ABC.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

GATE_TYPES = ("and", "or", "nand", "nor", "xor", "xnor", "not", "buf")
ONE_INPUT = ("not", "buf")
CONST0, CONST1 = "1'b0", "1'b1"

_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_NAMED_PIN_RE = re.compile(r"\.(\w+)\s*\(\s*([^()\s]*)\s*\)")


@dataclass
class Gate:
    name: str
    type: str                 # one of GATE_TYPES
    out: str
    ins: list[str]
    cell: str | None = None   # library cell name, None while unmapped


@dataclass
class Netlist:
    module: str
    ports: list[str]
    inputs: list[str]
    outputs: list[str]
    gates: list[Gate] = field(default_factory=list)

    # ------------------------------------------------------------------ queries
    def driver_map(self) -> dict[str, Gate]:
        return {g.out: g for g in self.gates}

    def fanout_map(self) -> dict[str, list[Gate]]:
        fo: dict[str, list[Gate]] = {}
        for g in self.gates:
            for i in g.ins:
                fo.setdefault(i, []).append(g)
        return fo

    def topo_gates(self) -> list[Gate]:
        """Gates in topological order (inputs before outputs)."""
        drv = self.driver_map()
        order: list[Gate] = []
        state: dict[str, int] = {}
        for root in self.gates:
            if state.get(root.out):
                continue
            stack = [(root, 0)]
            while stack:
                g, idx = stack.pop()
                if idx == 0:
                    if state.get(g.out) == 2:
                        continue
                    state[g.out] = 1
                if idx < len(g.ins):
                    stack.append((g, idx + 1))
                    d = drv.get(g.ins[idx])
                    if d is not None and state.get(d.out) != 2:
                        if state.get(d.out) == 1:
                            raise ValueError(f"combinational loop through {d.out}")
                        stack.append((d, 0))
                else:
                    state[g.out] = 2
                    order.append(g)
        return order

    def levels(self) -> dict[str, int]:
        """Logic depth (number of gates) of every net."""
        lv = {n: 0 for n in self.inputs}
        lv[CONST0] = lv[CONST1] = 0
        for g in self.topo_gates():
            lv[g.out] = 1 + max((lv.get(i, 0) for i in g.ins), default=0)
        return lv

    def depth(self) -> int:
        lv = self.levels()
        return max((lv.get(o, 0) for o in self.outputs), default=0)

    def copy(self) -> "Netlist":
        return Netlist(self.module, list(self.ports), list(self.inputs), list(self.outputs),
                       [Gate(g.name, g.type, g.out, list(g.ins), g.cell) for g in self.gates])

    def type_counts(self) -> dict[str, int]:
        c = {t: 0 for t in GATE_TYPES}
        for g in self.gates:
            c[g.type] += 1
        return c


# ---------------------------------------------------------------------- parsing
def _split_list(s: str) -> list[str]:
    return [t for t in re.split(r"[\s,]+", s.strip()) if t]


def parse_verilog(text: str, cell_types: dict[str, str] | None = None) -> Netlist:
    """Parse a flat netlist in primitive or cell form.

    ``cell_types`` maps library cell name -> gate type; it is required to read cell form.
    ``assign a = b;`` statements become unmapped ``buf`` gates.
    """
    cell_types = cell_types or {}
    text = _COMMENT_RE.sub(" ", text)
    module, ports = "", []
    inputs: list[str] = []
    outputs: list[str] = []
    gates: list[Gate] = []
    auto = 0
    for raw in text.split(";"):
        stmt = raw.strip()
        if not stmt:
            continue
        if stmt.startswith("endmodule"):
            stmt = stmt[len("endmodule"):].strip()
            if not stmt:
                continue
        head = stmt.split(None, 1)[0]
        rest = stmt[len(head):].strip()
        if head == "module":
            m = re.match(r"(\S+)\s*\((.*)\)\s*$", rest, re.S)
            if m:
                module, ports = m.group(1), _split_list(m.group(2))
            else:
                module = rest.split()[0]
        elif head == "input":
            inputs += _split_list(rest)
        elif head == "output":
            outputs += _split_list(rest)
        elif head in ("wire", "reg"):
            continue
        elif head == "assign":
            lhs, rhs = (s.strip() for s in rest.split("=", 1))
            auto += 1
            gates.append(Gate(f"_asg{auto}", "buf", lhs, [rhs]))
        else:
            m = re.match(r"([^\s(]+)?\s*\((.*)\)\s*$", rest, re.S)   # instance name must not eat '('
            if not m:
                raise ValueError(f"cannot parse statement: {stmt[:80]}")
            inst = m.group(1) or f"_g{len(gates)}"
            body = m.group(2)
            if head in GATE_TYPES:                      # primitive: out first
                args = _split_list(body)
                gates.append(Gate(inst, head, args[0], args[1:]))
            elif head in cell_types:                    # library cell: A, B, Y
                gtype = cell_types[head]
                named = dict(_NAMED_PIN_RE.findall(body))
                if gtype in ("const0", "const1"):
                    ins, out = [], (named.get("Y") or _split_list(body)[-1])
                elif named:
                    ins = [named["A"]] if gtype in ONE_INPUT else [named["A"], named["B"]]
                    out = named["Y"]
                else:
                    args = _split_list(body)
                    ins, out = args[:-1], args[-1]
                gates.append(Gate(inst, gtype, out, ins, head))
            else:
                raise ValueError(f"unknown gate/cell '{head}'")
    if not ports:
        ports = inputs + outputs
    return Netlist(module, ports, inputs, outputs, gates)


def read_verilog(path: str, cell_types: dict[str, str] | None = None) -> Netlist:
    with open(path) as f:
        return parse_verilog(f.read(), cell_types)


def cleanup(nl: Netlist, default_cell: dict[str, str]) -> Netlist:
    """Make a netlist contest-legal in place.

    * constant drivers (``const0``/``const1`` pseudo gates) become literal 1'b0/1'b1 nets;
    * unmapped buffers from ``assign`` are collapsed unless they drive a primary output;
    * any gate still lacking a cell gets ``default_cell[type]``.
    """
    pos = set(nl.outputs)
    rename: dict[str, str] = {}
    keep: list[Gate] = []
    for g in nl.gates:
        if g.type in ("const0", "const1"):
            c = CONST0 if g.type == "const0" else CONST1
            if g.out in pos:
                keep.append(Gate(g.name, "buf", g.out, [c]))
            else:
                rename[g.out] = c
        elif g.type == "buf" and g.cell is None and g.out not in pos:
            rename[g.out] = g.ins[0]
        else:
            keep.append(g)

    def resolve(n: str) -> str:
        seen = 0
        while n in rename and seen < 1000:
            n, seen = rename[n], seen + 1
        return n

    for g in keep:
        g.ins = [resolve(i) for i in g.ins]
        if g.cell is None:
            g.cell = default_cell[g.type]
    nl.gates = keep
    return nl


# ---------------------------------------------------------------------- writing
def write_verilog(nl: Netlist, primitive: bool = False) -> str:
    """Emit Verilog. ``primitive=True`` writes ``type g (out, ins)``, else ``cell g (ins, out)``."""
    pis, pos = set(nl.inputs), set(nl.outputs)
    wires = sorted({g.out for g in nl.gates if g.out not in pos and g.out not in pis})
    lines = [f"module {nl.module} ({', '.join(nl.ports)});",
             f"  input {', '.join(nl.inputs)};",
             f"  output {', '.join(nl.outputs)};"]
    if wires:
        lines.append(f"  wire {', '.join(wires)};")
    for i, g in enumerate(nl.gates):
        if primitive:
            lines.append(f"  {g.type} g{i} ({', '.join([g.out] + g.ins)});")
        else:
            if g.cell is None:
                raise ValueError(f"gate {g.name} has no cell")
            lines.append(f"  {g.cell} g{i} ({', '.join(g.ins + [g.out])});")
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------- simulation
_MASK_CACHE: dict[int, int] = {}


def _eval(t: str, v: list[int], mask: int) -> int:
    if t == "and":
        return v[0] & v[1]
    if t == "or":
        return v[0] | v[1]
    if t == "nand":
        return ~(v[0] & v[1]) & mask
    if t == "nor":
        return ~(v[0] | v[1]) & mask
    if t == "xor":
        return v[0] ^ v[1]
    if t == "xnor":
        return ~(v[0] ^ v[1]) & mask
    if t == "not":
        return ~v[0] & mask
    return v[0]  # buf


def simulate(nl: Netlist, pi_vals: dict[str, int], nbits: int) -> dict[str, int]:
    """Bit-parallel simulation: every net carries ``nbits`` patterns packed in an int."""
    mask = (1 << nbits) - 1
    val = dict(pi_vals)
    val[CONST0], val[CONST1] = 0, mask
    for g in nl.topo_gates():
        val[g.out] = _eval(g.type, [val[i] for i in g.ins], mask)
    return val


def undriven_nets(nl: Netlist) -> list[str]:
    """Nets that are read (by a gate or as a primary output) but driven by nothing."""
    driven = {g.out for g in nl.gates} | set(nl.inputs) | {CONST0, CONST1}
    read = {i for g in nl.gates for i in g.ins} | set(nl.outputs)
    return sorted(read - driven)


def random_equiv(a: Netlist, b: Netlist, nbits: int = 2048, seed: int = 1) -> bool:
    """Cheap random-simulation equivalence screen (not a proof; use ABC cec for that)."""
    if sorted(a.inputs) != sorted(b.inputs) or sorted(a.outputs) != sorted(b.outputs):
        return False
    if undriven_nets(a) or undriven_nets(b):
        return False
    rng = random.Random(seed)
    pis = {p: rng.getrandbits(nbits) for p in a.inputs}
    va, vb = simulate(a, pis, nbits), simulate(b, pis, nbits)
    return all(va.get(o) == vb.get(o) for o in a.outputs)
