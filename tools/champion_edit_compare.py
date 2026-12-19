import re, sys, subprocess, outer2
from pathlib import Path

ROOT = Path(outer2.EDA)
RELEASE = Path(outer2.REL)
CHAMPION = ROOT / "third_party/cada0005/SA"
GENLIB = ROOT / "data/lib1_full.genlib"
MODES = ("single", "multiple", "adaptive")


def rescore(estimator, netlist, directory, timeout=90):
    args = [
        estimator,
        "-library",
        RELEASE / "lib/lib1.json",
        "-netlist",
        netlist,
        "-output",
        directory / "verify.out",
    ]
    out = subprocess.check_output(args, cwd=directory, text=True, timeout=timeout)
    return float(re.search(r"cost\s*=\s*([-\d.eE+]+)", out)[1])


def verify(design, netlist, directory):
    cmd = [sys.executable, ROOT / "tools/cec_pos.py", GENLIB, design, netlist]
    outcome = subprocess.check_output(cmd, cwd=directory, text=True, timeout=90).strip()
    if outcome != "equivalent":
        raise RuntimeError(f"{netlist}: {outcome}")
