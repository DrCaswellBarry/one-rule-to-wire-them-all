"""open_edge_drag.py: how much does the edge of an open sheet pin a hexagonal lattice?

Serves Figures S6E to S6I and Methods, Sheet controls and Edge of the open sheet. With the translation-invariant coupling K (no
learning, no adaptation, no bias; loop gain 1.10, beta 1.2), a sheet whose activity fades to zero at its rim is settled from 16 random
starts (60 tau with noise 0.01 per unit per 0.1 tau, scaled to the step, then 60 tau without; dt 0.2) and dragged by a weak plane wave
along the first lattice wavevector (amplitude eps times the s.d. of the recurrent drive, inside the nonlinearity, one wavelength per
40 tau for three wavelengths), then released for 50 tau. On a periodic sheet the same test gave tracking gains of 0.95; a gain well
below that means the rim holds the lattice in place.

Edges compared (opensheet.Sheet): a square sheet (product of edge profiles along y and x) or a disc (profile of the distance inside the
rim), with a raised-cosine ('cos') or infinitely differentiable ('smooth') profile of width M; the full-amplitude interior is 200 units
(10 wavelengths) across in every case. With the environment variable KERNEL set to the tag of a learning run, the coupling is instead
the learned translation average W_bar of that run (open_learn_<tag>.json, symmetrised and divided by its continuous spectral peak, as
in open_test.py); the weights themselves are not needed.
Inputs: with KERNEL set, data/records/open_learn_<tag>.json. Output: open_edge_drag.json in OUT_DIR (one entry appended per
configuration), and text on standard output.
Commands that produced the stored record (the first eight entries use K; the last four use KERNEL=ohex_ft_s1):
    python experiments/open_edge_drag.py square:cos:20 disc:cos:20 square:cos:60 square:smooth:60 disc:cos:60 disc:smooth:60 square:smooth:100 disc:smooth:100
    KERNEL=ohex_ft_s1 python experiments/open_edge_drag.py square:cos:20 square:smooth:60 disc:smooth:60 disc:smooth:100
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, json, math, os, time
import numpy as np
import torch
import opensheet as O

G, BETA, DT, EPS, NS = 1.10, 1.2, 0.2, 0.2, 16
OUT = paths.out("open_edge_drag.json")
KERNEL = os.environ.get("KERNEL", "K")
if KERNEL != "K":
    _wb = np.array(json.load(open(paths.rec(f"open_learn_{KERNEL}.json")))["Wbar"], dtype=np.float64)
    _wb = 0.5 * (_wb + _wb[::-1, ::-1])
    _big = np.zeros((512, 512))
    _big[:_wb.shape[0], :_wb.shape[1]] = _wb
    WBAR = _wb / float(np.abs(np.fft.fft2(_big)).max())


def run(geom, shape, M, seed=4001):
    t0 = time.time()
    S = O.Sheet(200, M, 0.0, 0.0, shape=shape, geom=geom)
    N, dev, taper = S.N, O.DEV, S.taper
    if KERNEL != "K":
        Kh = O.conv_kernel(S, WBAR)
        S.conv = lambda u: O.conv_with(S, Kh, u)
    torch.manual_seed(seed)
    U = 0.1 * torch.randn(NS, N, N, device=dev) * taper
    noise = 0.01 * math.sqrt(DT / 0.1)
    for s in range(int(round(120 / DT))):
        c = S.conv(U)
        U = U + DT * (-U + taper * torch.tanh(G * c + BETA * c * c))
        if s * DT < 60:
            U = U + noise * torch.randn_like(U) * taper
    X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    cls = [O.pattern_class(x)[0] for x in X]
    ori = [O.orientation(x) for x in X]
    ks = [k for k, _ in O.spectrum_peaks(X[0])]
    # The drag is along k1 of the first state's lattice (k1 of each state's own lattice would be cleaner). The states share one
    # orientation when the rim aligns them, and states whose lattice differs from it by more than 3 degrees are reported separately
    th0 = ori[0][0]
    same = np.array([abs(((o[0] - th0) + 30) % 60 - 30) < 3.0 for o in ori])
    k1 = ks[0]
    hex_ks = ks[:2]
    yy, xx = np.mgrid[0:N, 0:N]
    i0 = S.interior.start
    arg = torch.tensor(2 * np.pi * (k1[0] * (yy - i0) + k1[1] * (xx - i0)), dtype=torch.float32, device=dev)
    ph0 = O.phases(X, hex_ks)
    sdc = S.conv(U)[:, S.interior, S.interior].std(dim=(1, 2)).reshape(NS, 1, 1)
    psi0 = torch.tensor(-ph0[:, 0], dtype=torch.float32, device=dev).reshape(NS, 1, 1)
    Td, nper, Trel = 40.0, 3, 50.0
    steps_d = int(round(Td * nper / DT))
    track = []
    for s in range(steps_d + int(round(Trel / DT))):
        t = s * DT
        c = S.conv(U)
        inp = EPS * sdc * torch.cos(arg[None] - psi0 - 2 * np.pi * t / Td) if s < steps_d else 0.0
        U = U + DT * (-U + taper * torch.tanh(G * c + BETA * c * c + inp))
        if s % int(round(1.0 / DT)) == 0 or s == steps_d - 1:
            track.append((t, O.phases(U[:, S.interior, S.interior].cpu().numpy().astype(np.float64), hex_ks)))
    t_arr = np.array([t for t, _ in track])
    P = np.unwrap(np.stack([p for _, p in track], 0), axis=0)
    i_rel = int(np.argmin(np.abs(t_arr - (Td * nper - DT))))
    gain = -(P[i_rel, :, 0] - P[0, :, 0]) / (2 * np.pi * nper)
    dP = (P[-1] - P[i_rel]) / (2 * np.pi)
    drift = np.hypot(dP[:, 0], dP[:, 1])
    rec = dict(kernel=KERNEL, geom=geom, shape=shape, M=M, N=N, classes={c: cls.count(c) for c in sorted(set(cls))},
               orientation=[round(o[0], 2) for o in ori], coherence=[round(o[1], 3) for o in ori], same_orientation=int(same.sum()),
               tracking_gain_median=round(float(np.median(gain)), 4), tracking_gain_range=[round(float(gain.min()), 4), round(float(gain.max()), 4)],
               tracking_gain_same=round(float(np.median(gain[same])), 4), gain_per_start=np.round(gain, 4).tolist(),
               drift_mean=round(float(drift.mean()), 4), drift_max=round(float(drift.max()), 4), wall_min=round((time.time() - t0) / 60, 1))
    print(f"{KERNEL} {geom:6s} {shape:6s} M {M:3d} (N {N}): classes {rec['classes']}; orientations {sorted(set(round(o[0]) for o in ori))} "
          f"({rec['same_orientation']}/{NS} within 3 deg of the first); tracking gain median {rec['tracking_gain_median']} "
          f"(range {rec['tracking_gain_range']}; same-orientation states {rec['tracking_gain_same']}); drift after release mean "
          f"{rec['drift_mean']}, max {rec['drift_max']} wavelengths ({rec['wall_min']} min)", flush=True)
    return rec


if __name__ == "__main__":
    allr = json.load(open(OUT)) if os.path.exists(OUT) else []
    for spec in sys.argv[1:]:
        geom, shape, M = spec.split(":")
        allr.append(run(geom, shape, int(M)))
        json.dump(allr, open(OUT, "w"))
