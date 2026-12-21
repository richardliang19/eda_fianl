"""Task = (design, constraint encoded in module name, cost estimator, library)."""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

from .netlist import Netlist, read_verilog

RELEASE = os.environ.get("FPOPT_RELEASE",
                         os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "release"))


@dataclass(frozen=True)
class Task:
    design: str          # path to primitive netlist
    module: str          # top module name (encodes the constraint/spec)
    estimator: str       # path to estimator executable (real) or synthetic spec id
    lib: str             # path to lib json

    @property
    def key(self) -> str:
        return f"{os.path.basename(self.design)[:-2]}|{self.module}|{os.path.basename(self.estimator)}"


def module_variants(design_path: str) -> list[str]:
    """Active module name first, then the alternatives commented out at the top of the file."""
    with open(design_path) as f:
        head = f.read(4000)
    names = re.findall(r"^\s*(//)?\s*module\s+(\w+)", head, re.M)
    active = [n for c, n in names if not c]
    commented = [n for c, n in names if c]
    return active + [n for n in commented if n not in active]


def load_netlist(task: Task) -> Netlist:
    nl = read_verilog(task.design)
    nl.module = task.module
    return nl


def real_tasks(release: str = RELEASE, designs: list[str] | None = None,
               estimators: list[str] | None = None) -> list[Task]:
    lib = os.path.join(release, "lib", "lib1.json")
    dpaths = sorted(glob.glob(os.path.join(release, "netlists", "design*.v")))
    epaths = sorted(glob.glob(os.path.join(release, "cost_estimators", "cost_estimator_*")))
    if designs:
        dpaths = [d for d in dpaths if os.path.basename(d)[:-2] in designs]
    if estimators:
        epaths = [e for e in epaths if os.path.basename(e) in estimators]
    return [Task(d, m, e, lib) for d in dpaths for m in module_variants(d) for e in epaths]
