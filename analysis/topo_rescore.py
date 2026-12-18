"""Final topology of every sampled cloud at the standard setting (Figure 2D, Table S4).

Final topology of every sampled cloud with one setting (Figure 2D and Table S4, standard setting; Methods, Dimensionality and topology).

`topology_robust.betti_robust` is run on the first six principal components, with 600 states chosen by greedy farthest-point
subsampling and 20 shuffles. A feature counts only if it outlives the longest shuffled bar of its dimension in all 20 shuffles, so a
chance feature passes at most about once in 21. Each feature is reported as the ratio of its bar to the cut, and counted features
within 25% of the cut are flagged as marginal. Components (b0) are reported but not used: shuffling clustered data makes large gaps,
so b0 undercounts clusters. Clouds are scored in parallel processes.

Inputs: pushed clouds (`.npz` with the states `X`), which are not in this repository (the largest, 2.4 GB for 60 networks).
Output: one JSON line per cloud, appended to the file given by `--out`.
Command (from the repository root; the settings below are the paper's):
    python analysis/topo_rescore.py --out topo.jsonl --m 600 --shuffles 20 cloud1.npz cloud2.npz ...    [--procs 4]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, os
from multiprocessing import Pool
import numpy as np
from topology_robust import betti_robust


def score(args):
    path, m, shuffles = args
    z = np.load(path); X = z["X"].astype(np.float32).reshape(len(z["X"]), -1)
    b, info = betti_robust(X, m=m, shuffles=shuffles)
    thr = info["threshold"]; top = info["top"]
    L1 = top[1][0] if top[1] and top[1][0] > thr[1] else 0.0
    cut = [max(thr[d], 0.25 * L1) for d in range(3)]
    ratios = {d: [round(v / cut[d], 2) for v in top[d][:3]] for d in (1, 2)}
    marginal = any(1.0 < r <= 1.25 for d in (1, 2) for r in ratios[d])          # a counted loop or cavity within 25% of its cut
    return dict(file=os.path.basename(path), betti=b, cut=[round(c, 4) for c in cut], top=top, ratio_to_cut=ratios, marginal=marginal,
                n=info["n"], m=info["m"], shuffles=shuffles)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--m", type=int, default=600)
    p.add_argument("--shuffles", type=int, default=20)
    p.add_argument("--procs", type=int, default=4)
    a = p.parse_args()
    with Pool(a.procs) as pool:
        for rec in pool.imap_unordered(score, [(f, a.m, a.shuffles) for f in a.files]):
            print(json.dumps(rec), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
