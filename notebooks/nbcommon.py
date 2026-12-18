"""Shared helpers for the notebooks.

The notebooks contain no science. The model, the analyses and the figures are in model/, experiments/, analysis/ and figures/; a
notebook sets parameters, calls those scripts and shows the result next to the figure of the paper in expected/. This file
(1) finds the repository and sets OUT_DIR, so that every file a script writes goes to one output folder; (2) checks that the
inputs exist and names any that are missing; (3) runs a script of the repository (imported where it is importable, run as a
command where it executes at import) and compares its figure with the paper's.

Environment variables
    FULL=1          rerun at paper size (hours, a graphics processor) instead of the cut-down QUICK runs
    NOTEBOOK_OUT    where the notebooks write (default <repository>/out/notebooks)
    DEVICE          cpu (default in QUICK) or auto (the code takes the Apple Metal graphics processor when present)
    DATA_DIR, RECORDS_DIR, OPEN_CACHE   as in paths.py
"""
import contextlib, json, os, runpy, subprocess, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("MPLBACKEND", "Agg")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = Path(os.environ.get("NOTEBOOK_OUT") or REPO / "out" / "notebooks")
OUT.mkdir(parents=True, exist_ok=True)
os.environ["OUT_DIR"] = str(OUT)                  # read by paths.py: every script writes its files here
sys.path.insert(0, str(REPO))
import paths                                       # noqa: E402  (also puts the code folders on sys.path)

FULL = os.environ.get("FULL", "0") not in ("", "0", "false", "False")
QUICK = not FULL
RECORDS = Path(paths.RECORDS)
EXPECTED = Path(paths.EXPECTED)

# QUICK runs on the CPU so that results and runtimes are those of any laptop; FULL leaves the choice to the code.
if os.environ.get("DEVICE", "auto" if FULL else "cpu") == "cpu":
    try:
        import torch
        torch.backends.mps.is_available = lambda: False
    except ImportError:
        pass


def need(*files, what=""):
    """Stop with a message naming every missing input, instead of a traceback deep inside a script."""
    missing = [str(p) for p in files if not Path(p).exists()]
    if missing:
        sys.exit("MISSING INPUT" + (f" for {what}" if what else "") + ":\n  " + "\n  ".join(missing) +
                 "\nSee README.md (section Data) and run tools/check_inputs.py for the full list.")


def have(module):
    import importlib.util
    return importlib.util.find_spec(module) is not None


_LAUNCH = ("import sys, runpy\n"
           "if sys.argv[1] == 'cpu':\n"
           "    import torch; torch.backends.mps.is_available = lambda: False\n"
           "script = sys.argv[2]; sys.argv = sys.argv[2:]\n"
           "runpy.run_path(script, run_name='__main__')\n")


def run_cli(script, args=(), outdir=None, env=None):
    """Run a command-line script of the repository as a subprocess. Its output folder (OUT_DIR) is outdir (default OUT/work)
    and its weights cache (OPEN_CACHE) is OUT/cache, so nothing it writes lands in the deposited records. Returns its stdout."""
    outdir = Path(outdir or OUT / "work")
    outdir.mkdir(parents=True, exist_ok=True)
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", OUT_DIR=str(outdir), OPEN_CACHE=str(OUT / "cache"))
    e.update({k: str(v) for k, v in (env or {}).items()})
    cmd = [sys.executable, "-B", "-c", _LAUNCH, "cpu" if QUICK or os.environ.get("DEVICE") == "cpu" else "auto", str(Path(script)), *map(str, args)]
    r = subprocess.run(cmd, env=e, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{Path(script).name} failed ({r.returncode}):\n" + (r.stdout + r.stderr)[-1500:])
    return r.stdout


def run_script(path, argv=(), env=None):
    """Run a script of the repository in this process, as __main__, with the given command line and environment."""
    path = Path(path).resolve()
    need(path, what="the script itself")
    import matplotlib
    matplotlib.rcdefaults()                      # inside a Jupyter kernel the inline backend changes some defaults (dpi, font size);
    matplotlib.use("Agg", force=True)            # the figure scripts are written for the plain defaults, as when run as scripts
    old_argv, old_env, old_path = sys.argv, dict(os.environ), list(sys.path)
    sys.argv = [str(path), *map(str, argv)]
    os.environ.update({k: str(v) for k, v in (env or {}).items()})
    sys.path.insert(0, str(path.parent))
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv, sys.path[:] = old_argv, old_path
        os.environ.clear(); os.environ.update(old_env)


def _in_notebook():
    try:
        return get_ipython().__class__.__name__ == "ZMQInteractiveShell"      # noqa: F821  (defined only inside IPython)
    except NameError:
        return False


def show_png(path, width=900):
    """Display a PNG in a notebook; a no-op when run as a plain script."""
    if _in_notebook():
        from IPython.display import Image, display
        display(Image(filename=str(path), width=width))


def save_show(fig, name):
    """Save a matplotlib figure into OUT and display it (notebook) or report the path (script)."""
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    print("wrote", p)
    show_png(p, width=900)                       # the saved file, so that the figure appears whatever the backend is
    import matplotlib.pyplot as plt
    plt.close(fig)
    return p


def show_compare(new, ref, name=""):
    """Pixel difference between a regenerated figure and the paper's (same size expected). Prints and returns a dict."""
    import numpy as np
    from PIL import Image
    need(new, ref, what="figure comparison")
    a = np.asarray(Image.open(new).convert("RGB")).astype(int)
    b = np.asarray(Image.open(ref).convert("RGB")).astype(int)
    if a.shape != b.shape:
        r = dict(name=name, same_size=False, new=a.shape, ref=b.shape)
    else:
        d = np.abs(a - b).max(axis=2)
        r = dict(name=name, same_size=True, shape=a.shape, pixels_differing_gt8=int((d > 8).sum()), frac=float((d > 8).mean()), max_diff=int(d.max()))
    print("comparison with expected/:", json.dumps(r, default=str))
    return r


def fonts_match():
    """True if Helvetica, the first font that figures/figstyle.py asks for, is installed (the pixel comparison needs the same fonts)."""
    from matplotlib import font_manager
    return any(f.name == "Helvetica" for f in font_manager.fontManager.ttflist)


def check_identical(cmp, label=""):
    """Assert that a redrawn figure equals the paper's, unless the fonts differ: then say so and skip the pixel comparison."""
    if not fonts_match():
        print(f"{label}: Helvetica is not installed (fonts differ), so the pixel comparison with expected/ is skipped; the figure was redrawn")
        return
    assert cmp["same_size"] and cmp["pixels_differing_gt8"] == 0, cmp


class Timer:
    def __enter__(self):
        self.t = time.time(); return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t


def redraw(script, stem, ref, env=None, argv=()):
    """Run a figure script (its files go to OUT), compare OUT/<stem>.png with the paper's figure `ref`, display it, and return the
    comparison (with the seconds taken)."""
    with Timer() as t:
        run_script(script, argv=argv, env=env)
    r = show_compare(OUT / f"{stem}.png", ref, stem)
    r["seconds"] = round(t.dt, 1)
    show_png(OUT / f"{stem}.png")
    return r


def json_diff(a, b, tol=1e-6, skip=("seconds", "minutes", "runtime_s", "elapsed", "time", "path", "paths", "date", "machinery", "script", "started", "csv", "provenance")):
    """Paths at which two parsed JSON documents differ by more than a relative tolerance (keys in `skip` ignored)."""
    out = []

    def rec(x, y, where):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k in skip:
                    continue
                if k not in x or k not in y:
                    out.append(f"{where}/{k}: only in one")
                else:
                    rec(x[k], y[k], f"{where}/{k}")
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                out.append(f"{where}: length {len(x)} vs {len(y)}")
            else:
                for i, (u, v) in enumerate(zip(x, y)):
                    rec(u, v, f"{where}[{i}]")
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if abs(x - y) > tol * max(1.0, abs(x), abs(y)):
                out.append(f"{where}: {x} vs {y}")
        elif x != y:
            out.append(f"{where}: {str(x)[:40]} vs {str(y)[:40]}")
    rec(a, b, "")
    return out
