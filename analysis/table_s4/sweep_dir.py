"""Varied analysis settings of Table S4 for any set of push clouds.

The varied analysis settings of Table S4 for any set of push clouds (Table S4; Methods, Dimensionality and topology). The directory, file
list, output file and task list are taken from the command line.

For each cloud: PCA to 4, 6, 8 or 10 components at 600 states by greedy farthest-point subsampling (ripser n_perm), and 6 components at
400 states; 10 shuffles (each principal coordinate permuted independently, random-number seed 0); a loop or cavity counts if it
outlives max(longest shuffled bar of its dimension, r x longest loop) for r in (0, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5). Table S4 reads
npc 4, 8 and 10 at r = 0.25 (columns "4 PCs", "8 PCs", "10 PCs"), (6, 400) at 0.25 ("400 states") and (6, 600) at r = 0.2, 0.3 and 0.4
(the cut columns).

Inputs: push clouds (`.npz` with `X`; not in this repository). Output: JSON lines appended to `--out`. The run is resumable: tasks whose
(file, npc, m) are already in `--out` are skipped, and records are appended as they finish.
Command (from the repository root):
    python analysis/table_s4/sweep_dir.py --out sweep_new_out.jsonl [--procs 4] [--tasks 4:600,6:600,8:600,10:600,6:400] cloud1.npz cloud2.npz ...
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import sys, json, os, time, argparse
import numpy as np
from multiprocessing import Pool
from ripser import ripser
from sklearn.decomposition import PCA

SH = 10


def life(dg):
    f = dg[np.isfinite(dg[:, 1])]
    return np.sort(f[:, 1] - f[:, 0])[::-1]


def task(args):
    path, npc, m = args
    fn = os.path.basename(path)
    t0 = time.time()
    z = np.load(path); X = z["X"].astype(np.float32).reshape(len(z["X"]), -1)
    X = X - X.mean(0, keepdims=True)
    Y = PCA(n_components=npc, svd_solver="randomized", random_state=0).fit_transform(X)
    L = [life(d) for d in ripser(Y, maxdim=2, n_perm=m)["dgms"]]
    rng = np.random.default_rng(0); null = np.zeros((SH, 3))
    for s in range(SH):
        Ys = np.column_stack([rng.permutation(Y[:, j]) for j in range(npc)])
        ls = [life(d) for d in ripser(Ys, maxdim=2, n_perm=m)["dgms"]]
        null[s] = [l[0] if len(l) else 0 for l in ls]
    thr = null.max(0)
    L1 = L[1][0] if len(L[1]) and L[1][0] > thr[1] else 0.0
    out = {}
    for r in (0.0, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        cut = [max(thr[d], r * L1) for d in range(3)]
        out[str(r)] = [int(np.sum(L[1] > cut[1])), int(np.sum(L[2] > cut[2]))]
    rec = dict(file=fn, npc=npc, m=m, b1b2_by_r=out, thr=thr.round(2).tolist(), H1=L[1][:4].round(2).tolist(), H2=L[2][:3].round(2).tolist(),
               L2_over_L1=round(float(L[1][1] / L[1][0]), 3) if len(L[1]) > 1 else None, sec=round(time.time() - t0, 1))
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--tasks", default="4:600,6:600,8:600,10:600,6:400", help="npc:m pairs; sweep_all.py ran 4,6,8,10 PCs at 600 and 6 PCs at 400")
    a = ap.parse_args()
    spec = [tuple(int(v) for v in t.split(":")) for t in a.tasks.split(",")]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            if line.strip().startswith("{"):
                r = json.loads(line); done.add((r["file"], r["npc"], r["m"]))
    tasks = [(f, n, m) for f in a.files for (n, m) in spec if (os.path.basename(f), n, m) not in done]
    print(f"{len(tasks)} tasks ({len(done)} already in {a.out})", flush=True)
    if tasks:
        with Pool(a.procs) as p, open(a.out, "a") as fh:
            for rec in p.imap_unordered(task, tasks):
                fh.write(json.dumps(rec) + "\n"); fh.flush(); print(json.dumps(rec), flush=True)
    print("SWEEP DONE", flush=True)
