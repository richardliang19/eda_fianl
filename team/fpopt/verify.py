"""Equivalence gate of the joint search: a simulation screen plus a formal proof per candidate.

ABC's AIG commands are not checked during the search, and one wrong result would poison every later
state, so no netlist may become the best before it passed here.  A proof that does not finish is
"undecided" (None): it is allowed for exact moves and refused for the probable ones.  To keep hard
arithmetic designs from spending the run in proofs, every undecided proof halves the timeout of the
next one (down to 1 s); a decided one restores it."""
from __future__ import annotations

import random
import time
from collections import deque

from .netlist import Netlist, simulate, undriven_nets


class Verifier:
    def __init__(self, orig: Netlist, workdir: str, check, timeout: float = 10.0, nbits: int = 2048):
        """check: abc.check_equiv (passed in, so a caller can substitute it)."""
        self.orig, self.workdir, self._check, self.timeout, self.limit = orig, workdir, check, timeout, timeout
        rng = random.Random(1)
        self.nbits = nbits
        self.pis = {p: rng.getrandbits(nbits) for p in orig.inputs}
        v = simulate(orig, self.pis, nbits)
        self.want = {o: v[o] for o in orig.outputs}
        self.known: deque = deque(maxlen=16)        # (netlist, verdict), by identity
        self.undecided_run = 0                      # consecutive undecided proofs
        self.last_seconds = 0.0
        self.stats = {"screens": 0, "screen_fail": 0, "cec": 0, "proven": 0, "refuted": 0, "undecided": 0,
                      "seconds": 0.0}

    def screen(self, nl: Netlist) -> bool:
        """Random simulation against orig (also rejects undriven nets and loops)."""
        t = time.perf_counter()
        self.stats["screens"] += 1
        try:
            ok = (list(nl.inputs) == list(self.orig.inputs) and list(nl.outputs) == list(self.orig.outputs)
                  and not undriven_nets(nl))
            if ok:
                v = simulate(nl, self.pis, self.nbits)
                ok = all(v[o] == w for o, w in self.want.items())
        except ValueError:                          # combinational loop
            ok = False
        self.stats["screen_fail"] += not ok
        self.stats["seconds"] += time.perf_counter() - t
        return ok

    def verdict(self, nl: Netlist):
        """Known verdict of this netlist object: True / False / None (undecided or never proven)."""
        return next((v for n, v in self.known if n is nl), None)

    def prove(self, nl: Netlist, timeout: float | None = None):
        """Formal CEC against orig: True, False, or None when undecided."""
        v = self.verdict(nl)
        if v is not None:
            return v
        t = time.perf_counter()
        ok, how = self._check(self.orig, nl, self.workdir, "jver",
                              timeout=max(0.5, self.limit if timeout is None else timeout))
        v = False if not ok else True if how == "cec" else None
        self.stats["cec"] += 1
        self.stats["proven" if v else "undecided" if v is None else "refuted"] += 1
        if v is None:
            self.undecided_run += 1
            if timeout is None:
                self.limit = max(1.0, self.limit / 2)
        else:
            self.undecided_run, self.limit = 0, self.timeout
            self.known.append((nl, v))
        self.last_seconds = time.perf_counter() - t
        self.stats["seconds"] += self.last_seconds
        return v

    def check(self, nl: Netlist, timeout: float | None = None):
        """Screen, then proof."""
        v = self.verdict(nl)
        if v is not None:
            return v
        return self.prove(nl, timeout) if self.screen(nl) else False
