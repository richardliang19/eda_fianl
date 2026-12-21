"""Structural perturbations ("kicks") that leave the current AIG fixpoint.

Ordinary search moves (rewrite, resub, balance, ...) only descend, so the search ends in
the fixpoint of the start structure.  A kick rebuilds the structure in a different way
(LUT mapping and back, SOP re-factoring, choice-based remapping, deep synthesis with a
new seed, an area-then-depth flip).  It is not meant to lower the cost by itself; the
descent that follows decides whether the new basin is better.
"""
from __future__ import annotations

KICKS: dict[str, str] = {
    "lut6": "&get -n; &if -K 6; &mfs; &st; &put",
    "lut8": "&get -n; &if -K 8; &mfs; &st; &put",
    "sop": "multi -m; sop; fx; strash",
    "collapse": "collapse; sop; fx; strash",
    "synch2": "&get -n; &synch2; &put",
    "dchnf": "&get -n; &dch -f; &nf -p; &st; &put",
    "deepsyn": "&get -n; &deepsyn -T 10 -S {seed}; &put",
    "areadepth": "dc2; resub -K 10; balance -l; rewrite -l",
}

COLLAPSE_MAX_GATES = 3000   # collapse builds global BDDs/SOPs: blows up on large designs


def kick_names(n_gates: int) -> list[str]:
    return [k for k in KICKS if not (k == "collapse" and n_gates > COLLAPSE_MAX_GATES)]


def kick_script(name: str, seed: int) -> str:
    return KICKS[name].replace("{seed}", str(seed))
