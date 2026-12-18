"""Firing maps, gridness and gains of the push-driven runs of learned lattice networks (Figure 2E).

Firing maps and their scores for the push-driven runs of learned lattice networks (Figure 2E; Methods, Firing maps).

The input is one or more `pushmapB_<tag>.npz` records written by `experiments/drive_pushmap_batch.py`. For every path and each of
its nine cells the script makes the firing map (mean activity relative to rest, clipped at zero, in bins of lambda/8 of the animal's
position; activity and occupancy smoothed with a Gaussian of 1.5 bins, as for recorded grid cells; bins with little smoothed occupancy
left blank), its autocorrelogram, gridness, ellipticity and band score (`ratemap_metrics.py`), and the gains with which the pattern
followed the path (singular values of the 2 x 2 map from the path's displacement to the pattern's over 10 tau). It prints one JSON line
per network and push strength, with medians and ranges over the 4 paths x 9 cells.

Command (from the repository root):
    python analysis/analyse_pushmapB.py pushmapB_L15hex_s21.npz [...]  >  pushmapB_summary.jsonl
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, json
import numpy as np
from scipy.ndimage import gaussian_filter
_argv = sys.argv; sys.argv = sys.argv[:1]
import ratemap_metrics as RM                            # (its command-line loop runs on import; given no files it does nothing)
sys.argv = _argv
LAMB = 8.0


def firing_map(X, a, L, nb):
    edges = np.linspace(0, L, nb + 1)
    occ, _, _ = np.histogram2d(X[:, 0], X[:, 1], bins=[edges, edges])
    act, _, _ = np.histogram2d(X[:, 0], X[:, 1], bins=[edges, edges], weights=np.clip(a, 0, None))
    occ_s, act_s = gaussian_filter(occ, 1.5), gaussian_filter(act, 1.5)
    return np.where(occ_s > 0.2 * np.median(occ_s[occ > 0]), act_s / np.maximum(occ_s, 1e-9), np.nan)


def scores(mp):
    ac = RM.autocorr(mp)
    e, ea, npk = RM.ellipse(ac, LAMB)
    bs, ba = RM.band_score(mp, LAMB)
    return dict(gridness=RM.gridness(ac, 0.5 * LAMB, 1.5 * LAMB), ellipticity=e, major_axis=ea, band_score=bs, band_orientation=ba)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        z = np.load(path); tag = path.split("pushmapB_")[1][:-4]
        D, X, A, gains = z["delta"], z["X"], z["A"].astype(np.float32), z["gains"]
        L = float(z["arena"]) * float(z["lam"]); nb = int(round(float(z["arena"]) * LAMB))
        for d in sorted(set(D.tolist())):
            rows = []
            for b in np.where(D == d)[0]:
                for k in range(A.shape[2]):
                    s = scores(firing_map(X[:, b], A[:, b, k], L, nb)); s.update(path=int(b), cell=k); rows.append(s)
            out = dict(tag=tag, delta=d, n=len(rows), gains=np.round(gains[D == d], 3).tolist())
            for key in ("gridness", "ellipticity", "band_score"):
                v = np.array([r[key] for r in rows if r[key] is not None], float)
                out[key] = None if not len(v) else dict(median=round(float(np.median(v)), 3), lo=round(float(v.min()), 3), hi=round(float(v.max()), 3),
                                                        per_path=[round(float(np.median([r[key] for r in rows if r["path"] == b and r[key] is not None] or [np.nan])), 3)
                                                                  for b in np.where(D == d)[0]])
            print(json.dumps(out), flush=True)
