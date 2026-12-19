import os
from champion_edit_compare import CHAMPION, RELEASE, ROOT, rescore, verify
from opening_long import physical_cpus, pin_worker, save_json
from synth_est import parse_netlist


def solver_environment(arm, seed, turtle_seconds, end_seconds):
    env = dict(os.environ)
    for name in (
        "EDA_SKIP_LIBRARY_SA",
        "EDA_SA_OPENING_BLIF",
        "EDA_SA_TURTLE_SECONDS",
        "EDA_SA_END_SECONDS",
        "EDA_SA_RESTART_PREFIX",
        "EDA_SA_LIBRARY_TPE",
        "EDA_CMD_EDITS",
        "EDA_CMD_TRACE",
        "EDA_SA_SEED",
    ):
        env.pop(name, None)
    env.update(EDA_SA_ROUND_TRACE="1", EDA_CMD_TRACE="1")
    if arm in ("fixed", "generated"):
        env["EDA_SA_RESTART_PREFIX"] = arm
    if arm == "tpe":
        env["EDA_SA_LIBRARY_TPE"] = "1"
    if seed:
        env["EDA_SA_SEED"] = str(128752 + seed)
    if turtle_seconds is not None:
        env["EDA_SA_TURTLE_SECONDS"] = str(turtle_seconds)
    if end_seconds is not None:
        env["EDA_SA_END_SECONDS"] = str(end_seconds)
    return env
