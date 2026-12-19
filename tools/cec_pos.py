#!/usr/bin/env python3
"""檢查「位置式接腳」網表和原始網表等價：先轉成具名接腳（跳脫名稱後留空白），再用 ABC &cec。
用法：cec_pos.py <genlib> <原始.v> <輸出.v>  → 印 equivalent / NOT / error"""

import re, subprocess, sys, tempfile, os

ABC = os.environ.get(
    "EDA_ABC",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "third_party/cada0005/SA/engine/abc/abc",
    ),
)
gl, orig, out = sys.argv[1:4]
s = open(out).read()


def f(m):
    cell, inst, pins = m.group(1), m.group(2), [q.strip() for q in m.group(3).split(",")]
    if pins and pins[0].startswith("."):
        return m.group(0)
    names = ["A", "B"][: len(pins) - 1] + ["Y"]
    return f"  {cell} {inst} ( " + ", ".join(f".{n}({v} )" for n, v in zip(names, pins)) + " );"


s = re.sub(
    r"^\s*(\w+)\s+(\w+)\s*\(([^;]*)\)\s*;",
    lambda m: m.group(0) if m.group(1) in ("module", "input", "output", "wire") else f(m),
    s,
    flags=re.M,
)
s = re.sub(
    r"^\s*assign\s+(\S+)\s*=\s*1'b([01])\s*;",
    lambda m: (
        f"  {'ONE' if m.group(2) == '1' else 'ZERO'} k_{abs(hash(m.group(1)))} ( .Y({m.group(1)} ) );"
    ),
    s,
    flags=re.M,
)
# 閘的接腳直接接常數（例如 nand(a, 1'b1) 代替 not）→ 改接 ZERO／ONE 推的線
if "(1'b0 )" in s or "(1'b1 )" in s:
    s = s.replace("(1'b0 )", "(_k0 )").replace("(1'b1 )", "(_k1 )")
    s = (
        re.sub(r"(\n\s*wire\s+)", r"\1_k0 , _k1 , ", s, count=1)
        if re.search(r"\n\s*wire\s", s)
        else re.sub(r"(\n\s*output[^;]*;)", r"\1\n  wire _k0 , _k1 ;", s, count=1)
    )
    s = s.replace("endmodule", "  ZERO k_z0 ( .Y(_k0 ) );\n  ONE k_z1 ( .Y(_k1 ) );\nendmodule")
with tempfile.TemporaryDirectory(dir=os.environ.get("EDA_TMP_ROOT", "/tmp")) as d:
    open(f"{d}/n.v", "w").write(s)
    r = subprocess.run(
        [
            ABC,
            "-c",
            f"read_genlib {gl}; read -m {d}/n.v; strash; write_aiger {d}/o.aig; read {orig}; strash; write_aiger {d}/g.aig; &r {d}/g.aig; &cec {d}/o.aig",
        ],
        capture_output=True,
        text=True,
        timeout=85,
    )
t = r.stdout + r.stderr
print(
    "equivalent"
    if "Networks are equivalent" in t
    else (
        "NOT"
        if "NOT EQUIVALENT" in t.upper() or "not equivalent" in t
        else "error: " + t.strip().splitlines()[-1][:120]
    )
)
