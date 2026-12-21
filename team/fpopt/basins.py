"""Arm-independent bookkeeping for the escape-local-optima experiment.

A *basin* is a state after which ``n`` consecutive mutations failed to improve it.
Every search mode feeds the same ``StallDetector`` so basin counts are comparable
across arms; two basins are the same when cost (4 significant digits), depth and
gate count all match.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .netlist import Netlist


def descriptor(nl: Netlist) -> tuple[int, int]:
    """Structural descriptor of a mapped netlist: (logic depth, gate count)."""
    return nl.depth(), len(nl.gates)


def basin_key(cost: float, desc: tuple[int, int]) -> tuple[str, int, int]:
    return f"{cost:.4g}", desc[0], desc[1]


class StallDetector:
    """Fires once every ``n`` consecutive non-improving updates."""

    def __init__(self, n: int = 30):
        self.n = n
        self.count = 0

    def update(self, improved: bool) -> bool:
        if improved:
            self.count = 0
            return False
        self.count += 1
        if self.count >= self.n:
            self.count = 0
            return True
        return False

    def reset(self) -> None:
        self.count = 0


@dataclass
class BasinLog:
    events: list[tuple[float, float, int, int, str]] = field(default_factory=list)  # (t, cost, depth, gates, source)

    def add(self, t: float, cost: float, desc: tuple[int, int], source: str) -> None:
        self.events.append((t, cost, desc[0], desc[1], source))

    def distinct(self) -> int:
        return len({basin_key(c, (d, g)) for _, c, d, g, _ in self.events})
