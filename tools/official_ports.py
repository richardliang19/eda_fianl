"""Restore the supplied port interface after ABC assigns AIGER names."""

import re


def restore(ins, outs, gates, original_ins, original_outs):
    if ins == original_ins and outs == original_outs:
        return ins, outs, gates

    def correspondence(current, original, prefix):
        if len(current) != len(original) or len(set(current)) != len(current):
            raise ValueError(f"incompatible {prefix} port count")
        if set(current) == set(original):
            return {}
        generated = [re.fullmatch(rf"{prefix}(\d+)", name) for name in current]
        if not all(generated) or sorted(int(m[1]) for m in generated) != list(range(len(current))):
            raise ValueError(f"unrecognized {prefix} port names: {current[:4]}")
        return {name: original[int(m[1])] for name, m in zip(current, generated)}

    names = correspondence(ins, original_ins, "pi")
    names.update(correspondence(outs, original_outs, "po"))
    current = set(ins + outs)
    reserved = set(original_ins + original_outs)
    all_nets = {out for _, _, out in gates} | {pin for _, pins, _ in gates for pin in pins}
    occupied = all_nets | current | reserved
    suffix = 0
    for name in sorted((all_nets & reserved) - current):
        while f"_eda_io_{suffix}" in occupied:
            suffix += 1
        names[name] = f"_eda_io_{suffix}"
        suffix += 1
    return (
        original_ins,
        original_outs,
        [
            (cell, [names.get(pin, pin) for pin in pins], names.get(out, out))
            for cell, pins, out in gates
        ],
    )
