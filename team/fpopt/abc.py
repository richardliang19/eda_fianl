"""Thin subprocess wrapper around Berkeley ABC: run scripts, map with a genlib, check equivalence."""
from __future__ import annotations

import os
import subprocess

from .netlist import Netlist, cleanup, parse_verilog, write_verilog

CONST_CELLS = {"_const0_": "const0", "_const1_": "const1"}

ABC_BIN = os.environ.get("FPOPT_ABC", os.path.expanduser("~/eda_final/abc/abc"))


def run_abc(script: str, cwd: str, timeout: float = 1800) -> str:
    """Run an ABC command string (commands separated by ';'). Returns combined output."""
    proc = subprocess.run([ABC_BIN, "-q", script], cwd=cwd, capture_output=True,
                          text=True, timeout=timeout)
    return proc.stdout + proc.stderr


def cec(golden: Netlist, revised: Netlist, workdir: str, tag: str = "cec",
        timeout: float = 30) -> bool | None:
    """Formal combinational equivalence check via ABC ``cec`` on primitive-form Verilog.

    Returns True/False, or None when the proof did not finish (timeout or undecided),
    which happens on arithmetic designs (multiplier-like XOR-heavy logic)."""
    os.makedirs(workdir, exist_ok=True)
    a, b = os.path.join(workdir, f"{tag}_a.v"), os.path.join(workdir, f"{tag}_b.v")
    with open(a, "w") as f:
        f.write(write_verilog(golden, primitive=True))
    with open(b, "w") as f:
        f.write(write_verilog(revised, primitive=True))
    try:
        out = run_abc(f"cec {a} {b}", workdir, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if "Networks are equivalent" in out:
        return True
    if "NOT EQUIVALENT" in out.upper() or "are not equivalent" in out:
        return False
    return None


def check_equiv(golden: Netlist, revised: Netlist, workdir: str, tag: str = "cec",
                timeout: float = 30) -> tuple[bool, str]:
    """Formal CEC when it finishes in time, else a 16k-pattern random-simulation screen.

    Returns (equivalent, method) with method in {"cec", "sim"}."""
    from .netlist import random_equiv
    r = cec(golden, revised, workdir, tag, timeout)
    if r is not None:
        return r, "cec"
    return all(random_equiv(golden, revised, nbits=4096, seed=s) for s in range(4)), "sim"


def optimize_to_blif(orig: Netlist, opt_script: str, cache_dir: str, workdir: str,
                     timeout: float = 1800) -> str:
    """Run the (genlib-independent) optimisation script once and cache the AIG as BLIF.

    BLIF keeps PI/PO names, so the result can be re-mapped with any genlib later.
    """
    import hashlib
    os.makedirs(cache_dir, exist_ok=True)
    src_text = write_verilog(orig, primitive=True)
    # the module name does not influence ABC, so leave it out of the cache key
    key = hashlib.sha1((src_text.replace(orig.module, "TOP", 1) + "\0" + opt_script).encode()).hexdigest()
    path = os.path.join(cache_dir, key + ".blif")
    if os.path.exists(path):
        return path
    os.makedirs(workdir, exist_ok=True)
    src = os.path.join(workdir, f"opt{os.getpid()}_in.v")
    tmp = f"{path}.{os.getpid()}.tmp.blif"
    with open(src, "w") as f:
        f.write(src_text)
    parts = [f"read_verilog {src}", "strash"] + ([opt_script] if opt_script else []) + \
            ["strash", f"write_blif {tmp}"]
    out = run_abc("; ".join(parts), workdir, timeout=timeout)
    if not os.path.exists(tmp):
        raise RuntimeError(f"ABC optimisation failed:\n{out[-2000:]}")
    os.replace(tmp, path)
    return path


def map_blif(orig: Netlist, blif: str, genlib_text: str, map_cmd: str, cell_types: dict[str, str],
             default_cell: dict[str, str], workdir: str, tag: str = "map") -> Netlist:
    """Technology-map an optimised AIG (BLIF) onto ``genlib_text``; returns a legal netlist."""
    os.makedirs(workdir, exist_ok=True)
    lib = os.path.join(workdir, f"{tag}.genlib")
    dst = os.path.join(workdir, f"{tag}_out.v")
    with open(lib, "w") as f:
        f.write(genlib_text)
    if os.path.exists(dst):
        os.remove(dst)
    out = run_abc(f"read_genlib {lib}; read_blif {blif}; strash; {map_cmd}; write_verilog {dst}", workdir)
    if not os.path.exists(dst):
        raise RuntimeError(f"ABC mapping failed:\n{out[-2000:]}")
    with open(dst) as f:
        mapped = parse_verilog(f.read(), {**cell_types, **CONST_CELLS})
    mapped.module, mapped.ports = orig.module, list(orig.ports)
    mapped.inputs, mapped.outputs = list(orig.inputs), list(orig.outputs)
    return cleanup(mapped, default_cell)


def transform_and_map(orig: Netlist, blif_in: str, move: str, blif_out: str, genlib_text: str,
                      map_cmd: str, cell_types: dict[str, str], default_cell: dict[str, str],
                      workdir: str, tag: str = "tm", timeout: float = 600) -> Netlist:
    """One ABC call: read AIG, apply ``move`` (may be empty), save the new AIG, map it.

    Used by the local search: the AIG is the search state, the mapped netlist is what
    the estimator scores."""
    os.makedirs(workdir, exist_ok=True)
    lib = os.path.join(workdir, f"{tag}.genlib")
    dst = os.path.join(workdir, f"{tag}_out.v")
    with open(lib, "w") as f:
        f.write(genlib_text)
    for p in (dst, blif_out):
        if os.path.exists(p):
            os.remove(p)
    parts = [f"read_genlib {lib}", f"read_blif {blif_in}", "strash"]
    if move:
        parts += [move, "strash"]
    parts += [f"write_blif {blif_out}", map_cmd, f"write_verilog {dst}"]
    out = run_abc("; ".join(parts), workdir, timeout=timeout)
    if not (os.path.exists(dst) and os.path.exists(blif_out)):
        raise RuntimeError(f"ABC transform/map failed ({move}):\n{out[-1500:]}")
    with open(dst) as f:
        mapped = parse_verilog(f.read(), {**cell_types, **CONST_CELLS})
    mapped.module, mapped.ports = orig.module, list(orig.ports)
    mapped.inputs, mapped.outputs = list(orig.inputs), list(orig.outputs)
    return cleanup(mapped, default_cell)


def map_with_genlib(orig: Netlist, genlib_text: str, opt_script: str, map_cmd: str,
                    cell_types: dict[str, str], default_cell: dict[str, str], workdir: str,
                    tag: str = "map", post_script: str = "", timeout: float = 1800) -> Netlist:
    """Optimise ``orig`` with ABC and technology-map it onto ``genlib_text``.

    The genlib must contain ``_const0_``/``_const1_`` gates (ABC's mapper needs them).
    Returns a legal cell-form Netlist whose module name and PI/PO declarations are
    copied from ``orig`` (ABC may reorder them otherwise).
    """
    os.makedirs(workdir, exist_ok=True)
    src = os.path.join(workdir, f"{tag}_in.v")
    lib = os.path.join(workdir, f"{tag}.genlib")
    dst = os.path.join(workdir, f"{tag}_out.v")
    with open(src, "w") as f:
        f.write(write_verilog(orig, primitive=True))
    with open(lib, "w") as f:
        f.write(genlib_text)
    if os.path.exists(dst):
        os.remove(dst)
    parts = [f"read_genlib {lib}", f"read_verilog {src}", "strash"]
    if opt_script:
        parts.append(opt_script)
    parts.append(map_cmd)
    if post_script:
        parts.append(post_script)
    parts.append(f"write_verilog {dst}")
    out = run_abc("; ".join(parts), workdir, timeout=timeout)
    if not os.path.exists(dst):
        raise RuntimeError(f"ABC produced no output:\n{out[-2000:]}")
    with open(dst) as f:
        mapped = parse_verilog(f.read(), {**cell_types, **CONST_CELLS})
    mapped.module, mapped.ports = orig.module, list(orig.ports)
    mapped.inputs, mapped.outputs = list(orig.inputs), list(orig.outputs)
    return cleanup(mapped, default_cell)
