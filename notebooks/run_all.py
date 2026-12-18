#!/usr/bin/env python
"""Run every notebook top to bottom in QUICK mode, report pass or fail and the runtime, and write the figures to out/notebooks/.

    python run_all.py                  run the five notebooks as plain Python scripts (no Jupyter needed)
    python run_all.py fig2 fig4        only those whose name starts with the given text
    python run_all.py --as-notebook    convert each with jupytext and execute it as a real notebook (needs jupytext, nbconvert, ipykernel)

The exit status is 0 only if every notebook passed. A log for each notebook is written to out/notebooks/logs/ and a summary to
out/notebooks/run_all_summary.json.
Environment: NOTEBOOK_OUT (output folder), DEVICE (cpu by default in QUICK), DATA_DIR, RECORDS_DIR, OPEN_CACHE (see paths.py).
"""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("NOTEBOOK_OUT") or HERE.parent / "out" / "notebooks")
(OUT / "logs").mkdir(parents=True, exist_ok=True)


def main(argv):
    as_nb = "--as-notebook" in argv
    names = [a for a in argv if not a.startswith("--")]
    nbs = sorted(p for p in HERE.glob("*.py") if p.name not in ("nbcommon.py", "run_all.py") and (not names or any(p.name.startswith(n) for n in names)))
    env = dict(os.environ, FULL="0", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", NOTEBOOK_OUT=str(OUT),
               PYTHONPATH=os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")]))
    kdir = OUT / "jupyter" / "kernels" / "this_python"           # a kernel that runs this very interpreter, so that the notebooks use the
    kdir.mkdir(parents=True, exist_ok=True)                       # same packages as the scripts (the default kernel may be another Python)
    (kdir / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                                  "display_name": "this Python", "language": "python"}))
    env["JUPYTER_PATH"] = str(OUT / "jupyter")
    results = []
    for p in nbs:
        t0 = time.time()
        if as_nb:
            nb = OUT / f"{p.stem}.ipynb"
            cmd = [sys.executable, "-m", "jupytext", "--to", "ipynb", str(p), "-o", str(nb)]
            r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
            if r.returncode == 0:
                cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                       "--ExecutePreprocessor.timeout=3600", "--ExecutePreprocessor.kernel_name=this_python", str(nb)]
                r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        else:
            r = subprocess.run([sys.executable, "-B", str(p)], cwd=HERE, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        (OUT / "logs" / f"{p.stem}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
        ok = r.returncode == 0
        results.append(dict(notebook=p.name, passed=ok, seconds=round(dt, 1)))
        print(f"{'PASS' if ok else 'FAIL'}  {p.name:32s} {dt:7.1f} s", flush=True)
        if not ok:
            print("      " + "\n      ".join((r.stdout + r.stderr).strip().splitlines()[-8:]), flush=True)
    (OUT / "run_all_summary.json").write_text(json.dumps(results, indent=1))
    n_ok = sum(r["passed"] for r in results)
    print(f"\n{n_ok} of {len(results)} notebooks passed in QUICK mode; total {sum(r['seconds'] for r in results):.0f} s; figures in {OUT}")
    return 0 if n_ok == len(results) and results else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
