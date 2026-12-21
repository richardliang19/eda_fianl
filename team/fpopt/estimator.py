"""Wrapper around a black-box cost estimator executable, with a content-hash cache."""
from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
import time

from .netlist import Netlist, write_verilog

_COST_RE = re.compile(r"cost\s*=\s*([-+0-9.eE]+|nan|inf)", re.I)


class Estimator:
    def __init__(self, exe: str, lib_path: str, workdir: str, tag: str = ""):
        self.exe = os.path.abspath(exe)
        self.lib_path = os.path.abspath(lib_path)
        self.workdir = workdir
        os.makedirs(workdir, exist_ok=True)
        self.name = os.path.basename(exe)
        tag = tag or f"{os.getpid()}"
        self._vfile = os.path.join(workdir, f"est_{tag}.v")
        self._ofile = os.path.join(workdir, f"est_{tag}.out")
        self.cache: dict[str, float] = {}
        self.n_calls = 0          # real executions
        self.n_queries = 0        # including cache hits
        self.time_spent = 0.0
        self.anomalies: list[str] = []

    def cost_text(self, verilog: str) -> float:
        """Cost of a Verilog netlist given as text. Returns +inf on any failure."""
        self.n_queries += 1
        key = hashlib.sha1(verilog.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        with open(self._vfile, "w") as f:
            f.write(verilog)
        if os.path.exists(self._ofile):
            os.remove(self._ofile)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [self.exe, "-library", self.lib_path, "-netlist", self._vfile, "-output", self._ofile],
                capture_output=True, text=True, timeout=600)
            out = proc.stdout
            if os.path.exists(self._ofile):
                with open(self._ofile) as f:
                    out = f.read() + "\n" + out
        except subprocess.TimeoutExpired:
            out = ""
        self.time_spent += time.perf_counter() - t0
        self.n_calls += 1
        m = _COST_RE.search(out)
        cost = float(m.group(1)) if m else math.inf
        if not math.isfinite(cost) or cost <= 0:
            self.anomalies.append(f"cost={cost!r} output={out[:200]!r}")
            cost = math.inf
        self.cache[key] = cost
        return cost

    def cost(self, nl: Netlist) -> float:
        return self.cost_text(write_verilog(nl))
