"""Spots, stripes and bond-orientational order in the final states of the 240-run ceiling test (Figure S8).

Shapes in the final states of the ceiling test (Figure S8A to S8D; Methods, Pattern measures, shape classifier, and Ceiling of the sheet).

Far above threshold the sheet coarsens slowly, and a final state can be a labyrinth of curved bands, rings around a spot, or grains
meeting at boundaries, which a spectral classifier cannot call bands or a hexagonal lattice. Here each final interior is thresholded half
a standard deviation above its mean, the active regions are labelled, and each is called a spot (elongation, the ratio of the principal
axes of its second moments, below 2, and area below that of a disc of diameter 0.8 wavelengths) or a stripe (otherwise). For the spots,
the bond-orientational order of each spot's Delaunay neighbours is measured, |psi6| = |mean exp(6i theta)| and |psi4| = |mean
exp(4i theta)| over its bonds (a hexagonal lattice has |psi6| near 1 and |psi4| low; a square lattice the reverse). Reported per final:
the share of active area in spots and in stripes, and the median |psi6| and |psi4| over spots with at least four neighbours; over the
sweep, how many finals have spot patterns with square order. The measures were validated on ideal patterns (`--selftest`).

Inputs: `basin_finals.npz` and `open_basin.json` (the 240 runs of `experiments/open_basin.py`).
Outputs: `basin_morph.json` in OUT_DIR, and the summary on stdout.
Command (from the repository root; the defaults are the paper's inputs):
    python analysis/basin_morph.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math
import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay

LAM = 19.6


def stripe_fraction(X, thr=0.7):
    """Share of the interior (one wavelength from the border) where the pattern is locally one-dimensional: coherence of the gradient
    structure tensor, smoothed by a Gaussian of half a wavelength, above thr (stripes and curved stripes near 1; spots of any lattice,
    and quasipatterns, low)."""
    gy, gx = np.gradient(X)
    sg = LAM / 2
    jxx, jyy, jxy = (ndimage.gaussian_filter(v, sg) for v in (gx * gx, gy * gy, gx * gy))
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-12)
    m = int(LAM)
    c = coh[m:-m, m:-m]
    return round(float(np.mean(c > thr)), 3), round(float(np.median(c)), 3)


def morph(X):
    on = X > X.mean() + 0.5 * X.std()                           # well above the mean, so that spots separate even in squares
    lab, n = ndimage.label(on)
    if n == 0:
        return dict(spot_area=0.0, stripe_area=0.0, n_spots=0, psi6=None, psi4=None, psi12=None)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    area_max = math.pi * (0.4 * LAM) ** 2
    spot_a = stripe_a = 0.0
    cents = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        m = lab[sl] == i
        a = float(m.sum())
        if a < 4:
            continue
        yy, xx = np.nonzero(m)
        cy, cx = yy.mean(), xx.mean()
        cov = np.cov(np.vstack([yy - cy, xx - cx]))
        ev = np.sort(np.linalg.eigvalsh(cov))
        elong = math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))
        if elong < 2.0 and a < area_max:
            spot_a += a
            if i not in border:
                cents.append((cy + sl[0].start, cx + sl[1].start))
        else:
            stripe_a += a
    tot = spot_a + stripe_a
    sf, cmed = stripe_fraction(X)
    out = dict(one_d=sf, coherence=cmed, spot_area=round(spot_a / tot, 3) if tot else 0.0, stripe_area=round(stripe_a / tot, 3) if tot else 0.0, n_spots=len(cents),
               psi6=None, psi4=None, psi12=None)
    if len(cents) >= 6:
        P = np.array(cents)
        tri = Delaunay(P)
        nb = {i: set() for i in range(len(P))}
        for s in tri.simplices:
            for a_ in s:
                for b_ in s:
                    if a_ != b_:
                        nb[a_].add(b_)
        n_ = X.shape[0]
        p6, p4, p12 = [], [], []
        for i, js in nb.items():
            if len(js) < 4:
                continue
            y0, x0 = P[i]
            if min(y0, x0, n_ - 1 - y0, n_ - 1 - x0) < LAM:   # skip spots near the border (hull bonds)
                continue
            d = P[list(js)] - P[i]
            r = np.hypot(d[:, 0], d[:, 1])
            ref = float(np.median(np.sort(r)[:4]))                    # nearest ring only (drops a square lattice's diagonals)
            d = d[r < 1.25 * ref]
            th = np.arctan2(d[:, 0], d[:, 1])
            p6.append(abs(np.mean(np.exp(6j * th)))); p4.append(abs(np.mean(np.exp(4j * th)))); p12.append(abs(np.mean(np.exp(12j * th))))
        if p6:
            out["psi6"], out["psi4"], out["psi12"] = round(float(np.median(p6)), 3), round(float(np.median(p4)), 3), round(float(np.median(p12)), 3)
    return out


def selftest():
    n = 140
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    kc = 1 / LAM
    wave = lambda t, q=0.0: np.cos(2 * np.pi * kc * (xx * math.cos(math.radians(t)) + yy * math.sin(math.radians(t))) + q)
    rng = np.random.default_rng(0)
    tests = {"stripes": wave(23), "hexagonal": wave(11) + wave(131) + wave(251), "squares": wave(17) + wave(107),
             "quasi12": sum(wave(5 + 30 * j, rng.uniform(0, 6.28)) for j in range(6))}
    for k, X in tests.items():
        X = np.tanh(2 * X) + 0.05 * rng.standard_normal(X.shape)
        print("selftest", k, morph(X))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--npz", default=paths.rec("basin_finals.npz"))
    p.add_argument("--json", default=paths.rec("open_basin.json"))
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        selftest(); raise SystemExit
    F = np.load(a.npz); meta = json.load(open(a.json)); inits = [tuple(x) for x in meta["inits"]]
    res = []
    for key in F.files:
        for b, (kind, sd) in enumerate(inits):
            r = morph(F[key][b].astype(np.float64))
            whole = next((x["cls"] for x in meta["results"] if f"g{x['gain']}_b{x['beta']}" == key and x["init"] == kind and x["seed"] == sd), None)
            res.append(dict(combo=key, init=kind, seed=sd, whole=whole, **r))
    spot_pats = [r for r in res if r["spot_area"] >= 0.5 and r["psi6"] is not None]
    square = [r for r in spot_pats if r["psi4"] > r["psi6"]]
    for r in res:
        r["kind"] = ("bands" if r["one_d"] >= 0.8 else ("2-D" if r["one_d"] <= 0.2 else "mixed"))
    twod = [r for r in res if r["kind"] == "2-D"]
    summ0 = dict(locally_banded=sum(r["kind"] == "bands" for r in res), two_d=len(twod), mixed=sum(r["kind"] == "mixed" for r in res),
                 two_d_hexagonal=sum(1 for r in twod if r["psi6"] is not None and r["psi6"] >= 0.8 and r["psi4"] < 0.5),
                 two_d_square=sum(1 for r in twod if r["psi4"] is not None and r["psi4"] >= 0.8),
                 two_d_unresolved=[(r["combo"], r["init"], r["seed"], r["psi6"], r["psi4"], r["psi12"]) for r in twod
                                   if not (r["psi6"] is not None and r["psi6"] >= 0.8 and r["psi4"] < 0.5)])
    print(summ0)
    summ = dict(finals=len(res), stripe_dominated=sum(r["stripe_area"] >= 0.8 for r in res), spot_dominated=sum(r["spot_area"] >= 0.8 for r in res),
                mixed=sum(0.2 < r["spot_area"] < 0.8 for r in res), spot_patterns_with_psi=len(spot_pats), square_ordered=len(square),
                psi6_median_spot_patterns=round(float(np.median([r["psi6"] for r in spot_pats])), 3) if spot_pats else None,
                psi4_median_spot_patterns=round(float(np.median([r["psi4"] for r in spot_pats])), 3) if spot_pats else None)
    print(summ)
    for r in square:
        print("  square-ordered:", r)
    summ.update(summ0)
    json.dump(dict(summary=summ, results=res), open(paths.out("basin_morph.json"), "w"))
