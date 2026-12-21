"""A generated Liberty library and ABC's timing-driven buffering on a mapped netlist.

ABC's ``buffer`` needs a Liberty (SC) library.  We write one cell per gate type (the probe's
reference cell, same names as the genlib) with a linear load-dependent delay
d = d0 + k * load.  Nothing here is tuned to an estimator: whether the buffered netlist is
kept is decided by the black-box cost (it is a macro move of the gate-level search).
"""
from __future__ import annotations

import os

from .abc import CONST_CELLS, run_abc
from .netlist import Netlist, cleanup, parse_verilog

_FUNC = {"and": "(A&B)", "or": "(A|B)", "nand": "!(A&B)", "nor": "!(A|B)", "xor": "(A^B)",
         "xnor": "!(A^B)", "not": "!A", "buf": "A"}
_SENSE = {"and": "positive_unate", "or": "positive_unate", "nand": "negative_unate",
          "nor": "negative_unate", "xor": "non_unate", "xnor": "non_unate", "not": "negative_unate",
          "buf": "positive_unate"}
_LOADS = (0.0, 1.0, 4.0, 16.0)
_SLEWS = (0.0, 1.0)


def make_liberty(ref_cell: dict[str, str], areas: dict[str, float], d0: float = 1.0, k: float = 1.0) -> str:
    def idx(v):
        return ", ".join(map(str, v))

    def table(name, f):
        vals = ", ".join('"' + ", ".join(f"{f(s, ld):.4f}" for ld in _LOADS) + '"' for s in _SLEWS)
        return (f"        {name}(t2) {{ index_1(\"{idx(_SLEWS)}\"); index_2(\"{idx(_LOADS)}\"); "
                f"values({vals}); }}\n")
    out = ["library(gen) {\n  time_unit : \"1ns\";\n  capacitive_load_unit(1,pf);\n"
           "  lu_table_template(t2) { variable_1 : input_net_transition; "
           "variable_2 : total_output_net_capacitance; "
           f"index_1(\"{idx(_SLEWS)}\"); index_2(\"{idx(_LOADS)}\"); }}\n"]
    for t, cell in ref_cell.items():
        if t not in _FUNC:
            continue
        ins = ["A"] if t in ("not", "buf") else ["A", "B"]
        out.append(f"  cell({cell}) {{\n    area : {areas.get(t, 1.0):.6g};\n")
        for p in ins:
            out.append(f"    pin({p}) {{ direction : input; capacitance : 1.0; }}\n")
        out.append(f"    pin(Y) {{\n      direction : output;\n      function : \"{_FUNC[t]}\";\n")
        for p in ins:
            out.append(f"      timing() {{\n        related_pin : \"{p}\";\n        timing_sense : {_SENSE[t]};\n")
            for nm in ("cell_rise", "cell_fall"):
                out.append(table(nm, lambda s, ld: d0 + k * ld + 0.1 * s))
            for nm in ("rise_transition", "fall_transition"):
                out.append(table(nm, lambda s, ld: 0.1 + k * ld))
            out.append("      }\n")
        out.append("    }\n  }\n")
    out.append("}\n")
    return "".join(out)


def write_verilog_named(nl: Netlist) -> str:
    """Cell-form Verilog with named pins (.A/.B/.Y), which ABC's ``read -m`` expects."""
    pis, pos = set(nl.inputs), set(nl.outputs)
    wires = sorted({g.out for g in nl.gates if g.out not in pos and g.out not in pis})
    lines = [f"module {nl.module} ({', '.join(nl.ports)});", f"  input {', '.join(nl.inputs)};",
             f"  output {', '.join(nl.outputs)};"] + ([f"  wire {', '.join(wires)};"] if wires else [])
    for g in nl.gates:
        pins = ", ".join(f".{p}({i})" for p, i in zip(("A", "B"), g.ins))
        lines.append(f"  {g.cell} {g.name} ({pins}, .Y({g.out}));")
    return "\n".join(lines + ["endmodule"]) + "\n"


def abc_buffer(nl: Netlist, liberty_text: str, max_fanout: int, cell_types: dict[str, str],
               default_cell: dict[str, str], workdir: str, tag: str = "abuf") -> Netlist | None:
    """``topo; buffer -N max_fanout`` on a mapped netlist; None if ABC fails."""
    os.makedirs(workdir, exist_ok=True)
    lp, src, dst = (os.path.join(workdir, f"{tag}{x}") for x in (".lib", "_in.v", "_out.v"))
    with open(lp, "w") as f:
        f.write(liberty_text)
    with open(src, "w") as f:
        f.write(write_verilog_named(nl))
    if os.path.exists(dst):
        os.remove(dst)
    run_abc(f"read_lib -v {lp}; read -m {src}; topo; buffer -N {max_fanout}; write_verilog {dst}", workdir)
    if not os.path.exists(dst):
        return None
    try:
        with open(dst) as f:
            out = parse_verilog(f.read(), {**cell_types, **CONST_CELLS})
    except Exception:
        return None
    out.module, out.ports = nl.module, list(nl.ports)
    out.inputs, out.outputs = list(nl.inputs), list(nl.outputs)
    return cleanup(out, default_cell)
