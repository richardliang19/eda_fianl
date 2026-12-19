"""Library and gate-level Verilog readers used by the search and CEC."""

import json
import re

PRIM = ("and", "or", "nand", "nor", "xor", "xnor", "not", "buf")


def load_lib(path):
    d = json.load(open(path))
    attrs = [a for a in d["information"]["attributes"] if a not in ("cell_name", "cell_type")]
    cells = {}
    for c in d["cells"]:
        cells[c["cell_name"]] = {
            "type": c["cell_type"],
            **{a: float(c[a]) for a in attrs},
        }
    return attrs, cells


def parse_netlist(path):
    text = open(path).read()
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    m = re.search(r"\bmodule\s+(\w+)", text)
    module = m.group(1) if m else ""
    ins, outs = [], []
    for kind, body in re.findall(r"\b(input|output)\s+([^;]*);", text):
        names = [x.strip() for x in body.split(",") if x.strip()]
        (ins if kind == "input" else outs).extend(names)
    gates = []  # (cell, [input nets], output net)
    for cell, inst, pins in re.findall(r"^\s*(\w+)\s+(\w+)\s*\(([^;]*)\)\s*;", text, re.M):
        if cell in ("module", "input", "output", "wire", "assign") or cell in PRIM:
            continue
        p = [x.strip() for x in pins.split(",")]
        if p and p[0].startswith("."):  # 命名式接腳 .A(x), .B(y), .Y(z)
            named = dict(re.findall(r"\.(\w+)\s*\(\s*([^)\s]*)\s*\)", pins))
            gates.append((cell, [named[k] for k in ("A", "B") if k in named], named.get("Y", "")))
        else:
            gates.append((cell, p[:-1], p[-1]))
    for lhs, rhs in re.findall(r"\bassign\s+(\w+)\s*=\s*([^;]+);", text):
        gates.append(("__assign__", [rhs.strip()], lhs))
    return module, ins, outs, gates
