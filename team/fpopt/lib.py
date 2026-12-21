"""Reader for the contest's JSON cell library."""
from __future__ import annotations

import json
from dataclasses import dataclass

from .netlist import GATE_TYPES


@dataclass
class Cell:
    name: str
    type: str
    attrs: dict[str, float]   # numeric attributes (``*_f`` floats, ``*_i`` ints)


class Library:
    def __init__(self, path: str):
        self.path = path
        with open(path) as f:
            data = json.load(f)
        self.attr_names = [a for a in data["information"]["attributes"]
                           if a not in ("cell_name", "cell_type")]
        self.cells: list[Cell] = []
        for c in data["cells"]:
            attrs = {}
            for a in self.attr_names:
                attrs[a] = int(c[a]) if a.endswith("_i") else float(c[a])
            self.cells.append(Cell(c["cell_name"], c["cell_type"], attrs))
        self.by_name = {c.name: c for c in self.cells}
        self.by_type: dict[str, list[Cell]] = {t: [] for t in GATE_TYPES}
        for c in self.cells:
            self.by_type[c.type].append(c)
        missing = [t for t, cs in self.by_type.items() if not cs]
        if missing:
            raise ValueError(f"library lacks gate types {missing}")

    @property
    def cell_types(self) -> dict[str, str]:
        return {c.name: c.type for c in self.cells}
