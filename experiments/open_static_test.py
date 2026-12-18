"""open_static_test.py: a pattern that stands still is learned at one point; several such patterns are learned at several points.

Serves Methods, Still patterns. The learned connectivities of hexagonal lattices that formed from noise and did not propagate
(open_learn.py --m 0 --tilt 0; tags <tag>_s1 ... _sK) are normalised as in open_test.py and summed over the first K patterns
(K = 1, 2, 3, 5), and the sheet with that connectivity (loop gain 1.10, beta 1.2, no adaptation or bias) is settled from n random
starts (noise for 60 tau, then 60 tau without). Each settled interior is compared with the stored patterns (the last snapshot of each
learning run) by correlation. Reported for each K: how many settled states match each stored pattern (correlation above 0.9), how many
match none, the number of distinct settled states (correlation below 0.99 with every other), and the phase-bin occupancy of the
settled states at the first stored pattern's wavevectors.
Inputs: open_<tag>_s<k>.pt and open_<tag>_s<k>_snaps.npz in OPEN_CACHE for k = 1 to max K (written by open_learn.py; not in this folder).
Outputs: open_static_test_<tag>.json in OUT_DIR, and text on standard output.
Command that produced the stored record (the defaults are those used):
    python experiments/open_static_test.py --tag dstatic --K 1,2,3,5 --n 100
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math, os, time
import numpy as np
import torch
import opensheet as O

CACHE = paths.OPEN_CACHE
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--K", default="1,2,3,5")
p.add_argument("--n", type=int, default=100)
p.add_argument("--out", default="")
a = p.parse_args()
t0 = time.time()
Ks = [int(x) for x in a.K.split(",")]
blobs = [torch.load(os.path.join(CACHE, f"open_{a.tag}_s{k}.pt")) for k in range(1, max(Ks) + 1)]
la = blobs[0]["args"]
S = O.Sheet(la["L"], la["M"], 0.0, 0.0, shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
N, dev, taper = S.N, O.DEV, S.taper
beta, g, dt = la["beta"], 1.10, 0.2
stored = []
for k in range(1, max(Ks) + 1):
    sn = np.load(os.path.join(CACHE, f"open_{a.tag}_s{k}_snaps.npz"))["snaps"]
    stored.append(sn[-1].astype(np.float64))                  # last interior snapshot of the learning run


def normalised(W):
    Wi = W[:, S.inner, S.inner].reshape(O.KW * O.KW, -1)
    wb = Wi.mean(1).reshape(O.KW, O.KW).cpu().numpy().astype(np.float64)
    wb = 0.5 * (wb + wb[::-1, ::-1])
    big = np.zeros((512, 512)); big[:O.KW, :O.KW] = wb
    return W / float(np.abs(np.fft.fft2(big)).max())


def corr(x, y):
    x = x - x.mean(); y = y - y.mean()
    return float((x * y).sum() / math.sqrt((x * x).sum() * (y * y).sum() + 1e-12))


out = dict(tag=a.tag, args=vars(a), learn_args=la, results={})
for K in Ks:
    W = None
    for k in range(K):
        Wk = normalised(blobs[k]["W"].to(dev))
        W = Wk if W is None else W + Wk
        del Wk
    W = W / K
    torch.manual_seed(101)
    U = 0.1 * torch.randn(a.n, N, N, device=dev) * taper
    for s in range(int(round(120 / dt))):
        c = O.apply_local(W, U)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
        if s * dt < 60:
            U = U + 0.01 * math.sqrt(dt / 0.1) * torch.randn_like(U) * taper
    X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    del W, U
    C = np.array([[corr(x, stored[k]) for k in range(K)] for x in X])
    best = C.argmax(1)
    match = [int(np.sum((best == k) & (C.max(1) > 0.9))) for k in range(K)]
    none = int(np.sum(C.max(1) <= 0.9))
    Z = X.reshape(len(X), -1); Z = Z - Z.mean(1, keepdims=True); Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    R = Z @ Z.T
    distinct = 0; taken = np.zeros(len(X), bool)
    for i in range(len(X)):
        if not taken[i]:
            distinct += 1; taken |= R[i] > 0.99
    best_counts = [int(np.sum(best == k)) for k in range(K)]                      # nearest stored pattern, whatever the correlation
    best_corr_med = [round(float(np.median(C[best == k, k])), 3) if np.any(best == k) else None for k in range(K)]
    # pairwise correlation between the stored patterns themselves (how distinct the memories are)
    SC = [[round(corr(stored[i], stored[j]), 3) for j in range(K)] for i in range(K)]
    # distinct settled states: representatives and the stored pattern each is closest to
    reps = []; taken2 = np.zeros(len(X), bool)
    for i in range(len(X)):
        if not taken2[i]:
            grp = R[i] > 0.99; taken2 |= grp
            reps.append(dict(n=int(grp.sum()), nearest=int(best[i]), corr=round(float(C[i, best[i]]), 3)))
    res = dict(K=K, matches_per_pattern=match, matches_none=none, max_corr_median=round(float(np.median(C.max(1))), 3),
               distinct_states=distinct, sd_median=round(float(np.median(X.std(axis=(1, 2)))), 3), nearest_counts=best_counts,
               nearest_corr_median=best_corr_med, stored_pattern_corr=SC, distinct_groups=reps)
    out["results"][str(K)] = res
    print(f"{a.tag} K {K}: settled states matching each stored pattern {match}, none {none}; median best correlation {res['max_corr_median']}; "
          f"distinct states {distinct} of {a.n}; nearest stored pattern counts {best_counts} (median corr {best_corr_med}); groups {reps} ({(time.time() - t0) / 60:.1f} min)", flush=True)
json.dump(out, open(paths.out(f"open_static_test_{a.tag}{a.out}.json"), "w"))
