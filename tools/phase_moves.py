"""Generate coordinated Boolean phase changes on mapped netlists."""

from collections import defaultdict


def phase_plan(gates, outs, kinds, cells, price, single=False):
    # For a non-XOR two-input gate, both inputs must change phase together
    # to stay inside the library. XOR/XNOR allow either input to change.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    internal = {o for c, _, o in gates if c in kinds}
    fixed = set(outs)
    for c, pins, o in gates:
        fixed.update(x for x in pins if x not in internal)
        if c not in kinds:
            fixed.update(pins + [o])
        elif kinds[c] in ("and", "nand", "or", "nor"):
            a, b = pins
            parent[find(a)] = find(b)
    locked = {find(n) for n in fixed}
    groups = defaultdict(set)
    for n in sorted(internal):
        if find(n) not in locked:
            groups[find(n)].add(n)
    adjacent = defaultdict(list)
    for i, (c, pins, o) in enumerate(gates):
        for root in sorted({find(n) for n in pins + [o]} - locked):
            adjacent[root].append(i)
    dual = {"and": "nor", "nand": "or", "or": "nand", "nor": "and"}
    comp = {
        "and": "nand",
        "nand": "and",
        "or": "nor",
        "nor": "or",
        "xor": "xnor",
        "xnor": "xor",
        "buf": "not",
        "not": "buf",
    }
    outputs = set(outs)
    inv = min(("not", "nand", "nor"), key=lambda t: price[cells[t]])
    candidates = []
    for key, flip in groups.items():
        if single and len(flip) != 1:
            continue
        gain = 0.0
        add = []
        remove = set()
        for idx in adjacent[key]:
            c, pins, o = gates[idx]
            t = kinds[c]
            a, b = pins[0], pins[-1]
            x, y, z = a in flip, b in flip, o in flip
            if a == b:
                # Tied inputs can implement an inverter or identity.
                if t in ("xor", "xnor"):
                    target = comp[t] if z else t
                    newpins = pins
                else:
                    negative = (t in ("not", "nor", "nand")) ^ x ^ z
                    if not negative and o not in outputs:
                        target = None
                    else:
                        target = inv if negative else "buf"
                    newpins = [a, a] if target in ("nand", "nor") else [a]
            elif t in ("xor", "xnor"):
                target = comp[t] if x ^ y ^ z else t
                newpins = pins
            else:
                assert x == y
                target = dual[t] if x else t
                if z:
                    target = comp[target]
                newpins = pins
            replacement = (c if target == t else cells[target]) if target else None
            gain += price[c] - (price[replacement] if replacement else 0.0)
            remove.add(o)
            add.append((replacement, newpins, o))
        if gain > 1e-5:
            candidates.append((gain, remove, add))
    used = set()
    chosen = []
    for gain, nodes, add in sorted(candidates, key=lambda v: -v[0]):
        if not used.intersection(nodes):
            chosen.append((nodes, add))
            used.update(nodes)
    return chosen


def apply_phases(gates, batch):
    old = set().union(*(nodes for nodes, _ in batch))
    added = [g for _, add in batch for g in add]
    bypass = {o: p[0] for c, p, o in added if c is None}

    def resolve(x):
        while x in bypass:
            x = bypass[x]
        return x

    kept = [g for g in gates if g[-1] not in old] + [g for g in added if g[0] is not None]
    return [(c, [resolve(x) for x in pins], o) for c, pins, o in kept]
