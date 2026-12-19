import os, json
from pathlib import Path
from itertools import zip_longest


def physical_cpus():
    sockets = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        socket = (topology / "physical_package_id").read_text().strip()
        core = (topology / "core_id").read_text().strip()
        sockets.setdefault(socket, {}).setdefault(core, cpu)
    # Spread the workers across packages while using one hardware thread per core.
    groups = (cores.values() for cores in sockets.values())
    return [cpu for layer in zip_longest(*groups) for cpu in layer if cpu is not None]


def pin_worker(available):
    os.sched_setaffinity(0, {available.get()})


def save_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, allow_nan=False, indent=2))
    temporary.replace(path)
