"""Validation of the topology read-out on synthetic rings, tori and bands.

Validation of the topology read-out used in the tests of learned networks (Methods, Dimensionality and topology).

The question is whether the read-out (`manifold.measure_topology` on the activity of the settled states, six principal components; and
persistent homology of the measured phases embedded on a flat torus) recovers known topologies from clouds of the size it is given
(400 states). Synthetic interiors of 100 x 100 units carry a hexagonal lattice (three plane waves at 120 degrees, wavelength 19.6
units, phases phi1, phi2, phi3 = -phi1 - phi2) or bands (one wave), plus independent Gaussian noise per unit of 0, 0.5 or 1 times the
pattern's standard deviation:
    torus      lattice at phases drawn uniformly on the torus
    ring       lattice translated along one wavevector (phi2 fixed), the ring of lattices
    bands      one wave at uniform phase
    point      one lattice, noise only
For the phase read-out the same cases (without bands) are given as phases directly (torus uniform; ring with phi2 fixed; point
clustered with standard deviation 0.1 rad), embedded as (cos phi1, sin phi1, cos phi2, sin phi2), with phase noise of 0 or 0.3 rad.

Output: `validate_topology_open.json` in OUT_DIR, and the counts on stdout. The random draws depend on `hash(kind)`, which changes between
processes unless PYTHONHASHSEED is set, so the counts can differ from run to run. Running time: more than 10 minutes with the default
10 draws on a CPU (it had not finished after 10 minutes when it was timed here).
Command (from the repository root):
    python analysis/validate_topology_open.py [--draws 10]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, time
import numpy as np
from ripser import ripser
import manifold as MF

p = argparse.ArgumentParser()
p.add_argument("--draws", type=int, default=10)
p.add_argument("--n", type=int, default=400)
a = p.parse_args()
LAM, NX = 19.6, 100
yy, xx = np.mgrid[0:NX, 0:NX].astype(float)
ks = [2 * np.pi / LAM * np.array([np.cos(t), np.sin(t)]) for t in np.radians([0.0, 120.0, 240.0])]
WAVES = [k[0] * xx + k[1] * yy for k in ks]


def cloud(kind, n, noise, rng):
    if kind == "torus":
        ph = rng.uniform(-np.pi, np.pi, (n, 2))
    elif kind == "ring":
        ph = np.stack([rng.uniform(-np.pi, np.pi, n), np.zeros(n)], 1)
    else:
        ph = np.zeros((n, 2))
    out = np.empty((n, NX * NX))
    for i in range(n):
        if kind == "bands":
            u = np.cos(WAVES[0] + rng.uniform(-np.pi, np.pi))
        else:
            f1, f2 = ph[i]
            u = np.cos(WAVES[0] + f1) + np.cos(WAVES[1] + f2) + np.cos(WAVES[2] - f1 - f2)
        u = u / u.std()
        out[i] = (u + noise * rng.standard_normal(u.shape)).ravel()
    return out


def phase_cloud(kind, n, noise, rng):
    if kind == "torus":
        ph = rng.uniform(-np.pi, np.pi, (n, 2))
    elif kind == "ring":
        ph = np.stack([rng.uniform(-np.pi, np.pi, n), np.zeros(n)], 1)
    else:
        ph = 0.1 * rng.standard_normal((n, 2))
    ph = ph + noise * rng.standard_normal(ph.shape)
    return np.concatenate([np.cos(ph), np.sin(ph)], 1)


expect = {"torus": [1, 2, 1], "ring": [1, 1, 0], "bands": [1, 1, 0], "point": [1, 0, 0]}
res = dict(n=a.n, draws=a.draws, activity={}, phases={})
t0 = time.time()
for kind in ("torus", "ring", "bands", "point"):
    for noise in (0.0, 0.5, 1.0):
        calls = []
        for d in range(a.draws):
            rng = np.random.default_rng(1000 * d + int(10 * noise) + hash(kind) % 997)  # hash(str) changes between processes unless PYTHONHASHSEED is set, so these draws differ from run to run
            betti, _ = MF.measure_topology(cloud(kind, a.n, noise, rng), n_pca=6)
            calls.append([int(b) for b in betti])
        ok = sum(c == expect[kind] for c in calls)
        res["activity"][f"{kind}_noise{noise:g}"] = dict(correct=ok, calls=calls)
        print(f"activity {kind:6s} noise {noise:g}: {ok}/{a.draws} correct; calls {sorted(set(map(tuple, calls)))} ({(time.time() - t0) / 60:.1f} min)", flush=True)
for kind in ("torus", "ring", "point"):
    for noise in (0.0, 0.3):
        calls = []
        for d in range(a.draws):
            rng = np.random.default_rng(5000 + 1000 * d + int(10 * noise) + hash(kind) % 997)  # as above
            calls.append([int(b) for b in MF._betti_from_diagram(ripser(phase_cloud(kind, a.n, noise, rng), maxdim=2)["dgms"])])
        ok = sum(c == expect[kind] for c in calls)
        res["phases"][f"{kind}_noise{noise:g}"] = dict(correct=ok, calls=calls)
        print(f"phases   {kind:6s} noise {noise:g}: {ok}/{a.draws} correct; calls {sorted(set(map(tuple, calls)))} ({(time.time() - t0) / 60:.1f} min)", flush=True)
json.dump(res, open(paths.out("validate_topology_open.json"), "w"))
