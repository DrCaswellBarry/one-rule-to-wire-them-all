"""Betti numbers of a cloud of states with a shuffle-based significance threshold (Figure 2B to 2D).

Betti numbers of a cloud of population states with a shuffle-based significance threshold, as Gardner et al. (2022) did for grid cell
activity (Figure 2B to 2D, Table S4; Methods, Dimensionality and topology).

Pipeline: mean-subtract the states; PCA to six components (as Gardner et al.); greedy farthest-point subsampling to m points (ripser's
n_perm), which keeps the cloud's coverage; persistent homology H0 to H2 (ripser, Z/2). Null: each principal coordinate is permuted
independently across states (keeping its distribution, destroying the joint structure) and the longest bar in each dimension is
recorded over S shuffles; a loop or cavity in the real cloud counts if it outlives the longest shuffled bar of its dimension and a
quarter of the real cloud's longest loop. Components are counted from gaps longer than the shortest significant loop (or, without
loops, than the longest shuffled gap). `betti_robust` is imported by `fig2_analysis.py` and `topo_rescore.py`; the paper's setting is
m = 600 and 20 shuffles (`topo_rescore.py`), whereas the defaults here are m = 1000.

Inputs: an `.npz` of states (key `X` by default). Output: one JSON line on stdout. `--selftest` recovers the topology of synthetic
rings, tori, clusters and a Gaussian blob.
Commands (from the repository root):
    python analysis/topology_robust.py --selftest
    python analysis/topology_robust.py <npz> [--key X] [--m 1000] [--shuffles 20]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, os
import numpy as np
from ripser import ripser
from sklearn.decomposition import PCA


def bars(Y, m, rng):
    r = ripser(Y, maxdim=2, n_perm=min(m, len(Y)))
    return r["dgms"]


def lifetimes(dg):
    fin = dg[np.isfinite(dg[:, 1])]
    return np.sort(fin[:, 1] - fin[:, 0])[::-1]


def betti_robust(X, m=1000, shuffles=20, n_pc=6, seed=0):
    rng = np.random.default_rng(seed)
    X = X - X.mean(0, keepdims=True)
    Y = PCA(n_components=n_pc, svd_solver="full" if X.shape[1] < 50 else "randomized", random_state=0).fit_transform(X)
    dg = bars(Y, m, rng)
    life = [lifetimes(d) for d in dg]
    null = np.zeros((shuffles, 3))
    for s in range(shuffles):
        Ys = np.column_stack([rng.permutation(Y[:, j]) for j in range(Y.shape[1])])
        ls = [lifetimes(d) for d in bars(Ys, m, rng)]
        null[s] = [l[0] if len(l) else 0.0 for l in ls]
    thr = null.max(0)
    # a bar counts if it outlives the longest bar of its dimension in the shuffled clouds AND a quarter of the longest loop of the
    # real cloud (noise in the minor principal components makes small loops and cavities that a shuffled, flattened cloud lacks)
    L1 = life[1][0] if len(life[1]) and life[1][0] > thr[1] else 0.0
    cut = [max(thr[d], 0.25 * L1) for d in range(3)]
    b1, b2 = int(np.sum(life[1] > cut[1])), int(np.sum(life[2] > cut[2]))
    # components: gaps are judged against the loops when loops are significant (a ring whose states bunch at preferred positions
    # has short gaps but one loop), and against the shuffled cloud's longest gap otherwise (clusters)
    # a component needs a gap longer than both the shortest significant loop and the longest gap of the shuffled clouds (the loop alone
    # is not enough once the subsample is dense, when many nearest-neighbour gaps exceed a short loop)
    ref = max(life[1][:b1].min(), thr[0]) if b1 else thr[0]
    b0 = int(1 + np.sum(life[0] > ref))
    betti = [b0, b1, b2]
    return betti, dict(threshold=thr.round(4).tolist(), top=[l[:4].round(4).tolist() for l in life],
                       var_ratio=None, n=len(X), m=min(m, len(X)))


def selftest():
    rng = np.random.default_rng(1)
    n, D = 1500, 40
    def embed(F):                                    # random linear embedding of features into D dimensions, plus noise
        A = rng.standard_normal((F.shape[1], D))
        return F @ A + 0.05 * rng.standard_normal((len(F), D)) * np.abs(F @ A).std()
    th = rng.uniform(0, 2 * np.pi, n); ring = embed(np.column_stack([np.cos(th), np.sin(th)]))
    a, b = rng.uniform(0, 2 * np.pi, (2, n)); c = -a - b
    torus = embed(np.column_stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)]))
    centres = rng.standard_normal((5, 6)) * 3; lab = rng.integers(0, 5, n)
    clusters = embed(centres[lab] + 0.2 * rng.standard_normal((n, 6)))
    blob = embed(rng.standard_normal((n, 6)))
    for name, X in [("ring", ring), ("torus", torus), ("5 clusters", clusters), ("gaussian blob", blob)]:
        b_, info = betti_robust(X, m=int(os.environ.get('TOPO_M', '350')), shuffles=6)
        print(f"{name:14s} Betti {b_}  thresholds {info['threshold']}  top bars {info['top']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("npz", nargs="?")
    p.add_argument("--key", default="X")
    p.add_argument("--m", type=int, default=1000)
    p.add_argument("--shuffles", type=int, default=20)
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        selftest(); raise SystemExit
    z = np.load(a.npz)
    X = z[a.key].astype(np.float32).reshape(len(z[a.key]), -1)
    b_, info = betti_robust(X, m=a.m, shuffles=a.shuffles)
    rec = dict(file=os.path.basename(a.npz), key=a.key, betti=b_, **info)
    print(json.dumps(rec), flush=True)
