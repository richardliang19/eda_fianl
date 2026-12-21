"""Translate fingerprint probe results into an ABC genlib."""
from __future__ import annotations

from .lib import Library
from .probes import Fingerprint

FUNC = {"and": "A*B", "or": "A+B", "nand": "!(A*B)", "nor": "!(A+B)",
        "xor": "A*!B+!A*B", "xnor": "A*B+!A*!B", "not": "!A", "buf": "A"}
PHASE = {"and": "NONINV", "or": "NONINV", "nand": "INV", "nor": "INV",
         "xor": "UNKNOWN", "xnor": "UNKNOWN", "not": "INV", "buf": "NONINV"}

GENLIB_MODES = ("cost", "unit", "noinv")


def type_areas(lib: Library, fp: Fingerprint, mode: str) -> dict[str, float]:
    """Per-gate-type area used by the mapper.

    cost : single-gate cost of the reference cell minus the estimated constant offset
    unit : 1 for every type (pure gate-count minimisation)
    noinv: like cost but inverters made 20x more expensive (steer away from NOT)
    """
    if mode == "unit":
        return {t: 1.0 for t in FUNC}
    excess = {t: fp.single_cost[fp.ref_cell[t]] - fp.offset for t in FUNC}
    pos = [v for v in excess.values() if v > 0]
    floor = (min(pos) * 0.1) if pos else 1.0
    areas = {t: (v if v > floor else floor) for t, v in excess.items()}
    if len(set(round(v, 9) for v in areas.values())) == 1:      # cell-blind estimator
        areas = {t: 1.0 for t in FUNC}
    if mode == "noinv":
        areas["not"] *= 20.0
    return areas


def make_genlib(lib: Library, fp: Fingerprint, mode: str, delays: dict[str, float] | None = None) -> str:
    areas = type_areas(lib, fp, mode)
    delays = delays or {t: 1.0 for t in FUNC}
    lines = []
    for t, func in FUNC.items():
        d = delays[t]
        lines.append(f"GATE {fp.ref_cell[t]} {areas[t]:.6g} Y={func}; PIN * {PHASE[t]} 1 999 {d:.6g} 0 {d:.6g} 0")
    lines.append("GATE _const0_ 0 Y=CONST0;")
    lines.append("GATE _const1_ 0 Y=CONST1;")
    return "\n".join(lines) + "\n"
