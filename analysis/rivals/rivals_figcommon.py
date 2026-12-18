"""Output helpers for the scripts of the rival accounts.

Output helpers for the scripts of the rival accounts: imports the shared forward-model machinery of `rivals_common.py` (which itself
imports `heys_forward`, `gu_forward` and `gu_module2_fit`) and gives the scripts their own writers, so that everything is written to
OUT_DIR/fig4_rivals. It is imported by `r1_fits.py`, `r2_boot_dog.py`, `r2_combined.py`, `r2_shared.py` and `r3_anatomy.py`.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json
sys.dont_write_bytecode = True
import numpy as np
import rivals_common as C          # noqa: E402  (its out_path and jdump are not used here)


def out(name):
    return paths.out("fig4_rivals", name)


def rec(*parts):
    return paths.rec("fig4_rivals", *parts)


def jdump(obj, name):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, (float, np.floating)):
            v = float(o)
            return v if np.isfinite(v) else None
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    with open(out(name), "w") as f:
        json.dump(clean(obj), f, indent=1)


class Log:
    def __init__(self, name):
        self.f = open(out(name), "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True); self.f.write(s + "\n"); self.f.flush()
