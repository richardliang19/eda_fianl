"""The parameterised strategy space Pi and the routine that executes one strategy."""
from __future__ import annotations

import itertools
import math
import os
from dataclasses import dataclass

from .abc import check_equiv, map_blif, optimize_to_blif
from .estimator import Estimator
from .genlib import GENLIB_MODES, make_genlib
from .lib import Library
from .netlist import Netlist
from .probes import Fingerprint

OPT_SCRIPTS = {
    "none": "",
    "resyn2": "balance; rewrite; refactor; balance; rewrite; rewrite -z; balance; "
              "refactor -z; rewrite -z; balance",
    "dc2x": "dc2; dc2; resub -K 8 -N 2; dc2; resub -K 12 -N 1",
    "area": "&get -n; &dc2; &syn2; &dch -f; &put; dc2; resub -K 10; "
            "multi -m; sop; fx; strash; dc2",
    "depth": "balance -l; rewrite -l; refactor -l; balance -l; rewrite -l; balance -l",
    "deepsyn": "&get -n; &deepsyn -T 20; &put",
}
MAPPERS = {
    "map": "map",                 # delay-oriented, then area recovery
    "map_a": "map -a",            # area only
    "nf": "&get -n; &nf -p; &put",  # modern area-oriented mapper with delay awareness
}
_PLAIN_MAPPERS = dict(MAPPERS)
# structural choices before mapping (the champion's per-evaluation mapping); see experiments/mapcmp.py
_DCH_MAPPERS = {"map": "dch -f; map", "map_a": "dch -f; map -a",
                "nf": "&get -n; &dch -f; &nf -p -F 10 -E 100 -Q 100 -C 32 -R 1000; &put"}


def use_dch_mapping(on: bool) -> None:
    """Switch every mapper to its choice-based (&dch) variant, in place, process-wide."""
    MAPPERS.update(_DCH_MAPPERS if on else _PLAIN_MAPPERS)


@dataclass(frozen=True)
class Strategy:
    opt: str
    mapper: str
    genlib: str

    @property
    def name(self) -> str:
        return f"{self.opt}|{self.mapper}|{self.genlib}"


ALL_STRATEGIES = [Strategy(o, m, g) for o, m, g in itertools.product(OPT_SCRIPTS, MAPPERS, GENLIB_MODES)]


def apply_strategy(nl: Netlist, lib: Library, fp: Fingerprint, s: Strategy, workdir: str,
                   opt_cache: str, check: bool = True) -> tuple[Netlist | None, bool]:
    """Optimise (cached per design+script) then map with the fingerprint's genlib.

    Returns (mapped netlist or None on ABC failure, equivalence verdict)."""
    tag = f"s{os.getpid()}"
    try:
        blif = optimize_to_blif(nl, OPT_SCRIPTS[s.opt], opt_cache, workdir)
        mapped = map_blif(nl, blif, make_genlib(lib, fp, s.genlib), MAPPERS[s.mapper],
                          lib.cell_types, fp.ref_cell, workdir, tag)
    except Exception:           # ABC failure -> strategy unusable on this task
        return None, False
    ok = check_equiv(nl, mapped, workdir, tag)[0] if check else True
    return mapped, ok


def run_strategy(nl: Netlist, lib: Library, fp: Fingerprint, s: Strategy, est: Estimator,
                 workdir: str, opt_cache: str, check: bool = True) -> tuple[Netlist | None, float, bool]:
    """apply_strategy + evaluate; cost is +inf unless the result is equivalent."""
    mapped, ok = apply_strategy(nl, lib, fp, s, workdir, opt_cache, check)
    cost = est.cost(mapped) if (mapped is not None and ok) else math.inf
    return mapped, cost, ok
