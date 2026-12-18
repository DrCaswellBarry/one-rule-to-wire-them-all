"""manifold.py: the topology read-out applied to the settled states of a learned network.

Methods: Dimensionality and topology (persistent homology). The settled population states are centred, reduced to their first six
principal components, scaled by the overall standard deviation, subsampled to at most 500 points, and passed to ripser (Vietoris-Rips
persistent homology up to dimension 2). The Betti numbers are read from the persistence diagram by the largest-gap rule described
below: a ring gives (1, 1, 0) and a torus gives (1, 2, 1).

    measure_topology(states)     returns (betti, info); info holds the PCA variance ratios, the participation ratio and the
                                 number of states
    _betti_from_diagram(dgms)    the largest-gap rule applied to a ripser diagram
    _validate_betti()            checks the rule on synthetic clouds of known topology (S1, T2, T3 and Gaussian noise)

Used by model/open3d.py, experiments/open_test.py, open_test_long.py, open_drive2d.py and open_place.py, and by
analysis/validate_topology_open.py. Inputs: an array of settled states, one row per state. Outputs: none of its own.
It is imported, not run. To run the check on synthetic clouds, from the model/ folder:
    python -c 'import manifold; manifold._validate_betti()'
"""

import numpy as np
from ripser import ripser


# ---------------------------------------------------------------------------
# Topology of the settled-state cloud
# ---------------------------------------------------------------------------

def _betti_from_diagram(dgms, dim_floor_frac=0.20, noise_frac=0.05, min_gap=1.8):
    """Largest-gap Betti extraction, with no hand-tuned threshold on bar length.

    For each homology dimension the persistences (bar lengths) are ranked and cut at the largest multiplicative gap between
    consecutive bars: the bars above that gap are counted as topological features and the rest as sampling noise. The cut adapts
    to each cloud instead of using a fixed ratio.

    Guards:
      - a dimension whose strongest bar is below `dim_floor_frac` of the strongest bar in any dimension k >= 1 is declared empty
        (beta_k = 0), as for H2 of a ring;
      - bars below `noise_frac` of that maximum are dropped before the gap search;
      - if the largest gap is smaller than `min_gap`, the dimension is declared empty.

    _validate_betti() checks it on synthetic S^1 -> (1, 1, 0), T^2 -> (1, 2, 1), T^3 -> (1, 3, 3, 1) and Gaussian noise -> (1, 0, 0).
    With ripser 0.6.14 the circle, the two-torus and the noise give these values; the three-torus returned (1, 0, 0, 0) when it was
    run for this deposit (the paper reads rings and two-tori only, and this case was not investigated).
    """
    pers_by_dim = []
    for dgm in dgms:
        if len(dgm) == 0:
            pers_by_dim.append(np.array([])); continue
        d = dgm[:, 1].copy()
        fin = d[np.isfinite(d)]
        d[np.isinf(d)] = fin.max() if len(fin) else 0.0
        pers_by_dim.append(np.sort(d - dgm[:, 0])[::-1])
    gmax = max((p[0] if len(p) else 0.0) for p in pers_by_dim[1:]) if len(pers_by_dim) > 1 else 0.0
    if gmax < 1e-12:
        return [1] + [0] * (len(pers_by_dim) - 1)
    betti = []
    for k, s in enumerate(pers_by_dim):
        if k == 0:
            betti.append(1); continue
        s = s[s > noise_frac * gmax]
        if len(s) == 0 or s[0] < dim_floor_frac * gmax:
            betti.append(0); continue
        if len(s) == 1:
            betti.append(1); continue
        ratios = s[:-1] / (s[1:] + 1e-12)          # gap between consecutive bars
        max_ratio = ratios.max()
        if max_ratio < min_gap:                     # no clear gap between signal and noise
            betti.append(0); continue
        cut = int(np.argmax(ratios)) + 1            # bars above the largest gap
        betti.append(cut)
    return betti


def _validate_betti():
    """Check the Betti extractor on synthetic clouds of known topology (a circle, two tori and Gaussian noise). The three-torus case
    failed when run for this deposit (see _betti_from_diagram). Run: python -c 'import manifold; manifold._validate_betti()'."""
    from ripser import ripser
    rng = np.random.default_rng(0)
    def ph(Y, maxdim):
        Y = (Y - Y.mean(0)) / (Y.std() + 1e-12)
        return _betti_from_diagram(ripser(Y, maxdim=maxdim)["dgms"])
    n = 600
    th = rng.uniform(0, 2*np.pi, n)
    S1 = np.c_[np.cos(th), np.sin(th)] + 0.03*rng.standard_normal((n, 2))
    a, b = rng.uniform(0, 2*np.pi, n), rng.uniform(0, 2*np.pi, n)
    T2 = np.c_[np.cos(a), np.sin(a), np.cos(b), np.sin(b)] + 0.03*rng.standard_normal((n, 4))
    m = 260   # the three-torus at maxdim=3 is expensive, so it uses fewer points
    a, b, c = (rng.uniform(0, 2*np.pi, m) for _ in range(3))
    T3 = np.c_[np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)] + 0.03*rng.standard_normal((m, 6))
    noise = rng.standard_normal((n, 6))
    out = {"S1": ph(S1, 2), "T2": ph(T2, 2), "T3": ph(T3, 3), "noise": ph(noise, 2)}
    exp = {"S1": [1,1,0], "T2": [1,2,1], "T3": [1,3,3,1], "noise": [1,0,0]}
    ok = True
    for klab in out:
        good = out[klab] == exp[klab]
        ok = ok and good
        print(f"  {klab:6s} -> {out[klab]}  expect {exp[klab]}  {'OK' if good else 'FAIL'}")
    print("VALIDATION", "PASSED" if ok else "FAILED")
    return ok


def measure_topology(states, n_pca=6, maxdim=2, n_subsample=500, seed=0):
    """PCA-reduce the settled-state cloud, run persistent homology and return (betti, info).
    `info` holds the PCA variance ratios, the participation ratio and the number of states.
    """
    rng = np.random.default_rng(seed)
    X = states - states.mean(0, keepdims=True)
    # PCA
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = S**2
    var_ratio = var / var.sum()
    pr = (var.sum()**2) / (var**2).sum()          # participation ratio
    Y = (U * S)[:, :n_pca]
    Y = Y / (Y.std() + 1e-12)
    if len(Y) > n_subsample:
        idx = rng.choice(len(Y), n_subsample, replace=False)
        Y = Y[idx]
    dgms = ripser(Y, maxdim=maxdim)["dgms"]
    betti = _betti_from_diagram(dgms)
    return betti, {"var_ratio": var_ratio[:6].round(3).tolist(),
                   "participation_ratio": round(float(pr), 2),
                   "n_states": len(states)}
