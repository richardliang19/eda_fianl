"""Recover ABC's named, ordered interface on a combinational GIA checkpoint."""

import subprocess
import outer2


def split_aig(path):
    with path.open("rb") as f:
        magic, m, i, l, o, a = f.readline().split()
        if magic != b"aig" or int(l) != 0 or int(m) != int(i) + int(a):
            raise ValueError("bad AIGER")
        for _ in range(int(o)):
            int(f.readline())
        for _ in range(2 * int(a)):
            while True:
                b = f.read(1)
                if not b:
                    raise ValueError("truncated AIGER")
                if b[0] < 128:
                    break
        pos = f.tell()
        f.seek(0)
        return (int(i), int(o)), f.read(pos), f.read()


def recover(loc, design, timeout):
    io, data, _ = split_aig(loc / "last.aig")
    ref, _, syms = split_aig(loc / "ports.aig")
    if ref != io:
        raise ValueError("incompatible ports")
    lines = syms.split(b"\n")[: sum(ref)]
    labels = [f"{p}{n} ".encode() for p, count in zip("io", io) for n in range(count)]
    if len(lines) != len(labels) or not all(x.startswith(k) for x, k in zip(lines, labels)):
        raise ValueError("missing symbols")
    (loc / "rescued.aig").write_bytes(data + b"\n".join(lines) + b"\nc\n")
    script = f"read_genlib {outer2.GEN}; read_aiger rescued.aig; strash; dch -f; map -a; strash; write_aiger -s start.aig; write_blif start.blif"
    subprocess.run(
        [outer2.ABC, "-c", script], cwd=loc, check=True, timeout=timeout, capture_output=True
    )
