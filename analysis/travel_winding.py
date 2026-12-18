"""Winding of each wave of a propagating lattice within one plasticity window (Table S4).

Winding of each wave of a propagating lattice, and of the relative phase of each pair, within one plasticity window
(Methods, Translation invariance, and Drift along lines of symmetry).

The Fourier argument of that paragraph says that the learned covariance keeps a position-specific term at k + k' unless (k + k').v is
non-zero for every pair of the lattice's wavevectors, including a wave with itself (2k). Over a window of tau_w the term is averaged
away only if the corresponding phase winds through at least about one cycle; a direction that wobbles back and forth across a line of
symmetry cancels its own winding.

From the 50-tau snapshots (`open_<tag>_snaps.npz` in OPEN_CACHE) the script takes the cumulative displacement x(t) from phase
correlation of consecutive frames, the lattice's wavevectors k1 (strongest spectral peak), k2 = R(120 deg) k1 and k3 = R(240 deg) k1
(|k| = 1/lambda), and for every window of tau_w (sliding by 1,000 tau, from 2,000 tau) the windings W_j = k_j . (x(t + tau_w) - x(t))
and W_ij = W_i - W_j, in cycles. Reported per run: the median over windows of the smallest |winding| among the six combinations, and
which combination it is. The default tau_w of 15,000 is the paper's for the confirmatory set.

Inputs: snapshot files of the learning runs, which are not in this repository. Output: `travel_winding_<prefix>.json` in OUT_DIR (the
file name keeps the older word for propagation, as the saved records do).
Command (from the repository root):
    python analysis/travel_winding.py L15hex 21 40 [tau_w]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, os, json
import numpy as np
CACHE = paths.OPEN_CACHE
prefix, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
TAUW = float(sys.argv[4]) if len(sys.argv) > 4 else 15000.0
LAM, n = 19.6, 140
w = np.outer(np.hanning(n), np.hanning(n))
f4 = np.fft.fftfreq(4 * n); KY, KX = np.meshgrid(f4, f4, indexing="ij"); RING = np.abs(np.hypot(KY, KX) - 1 / LAM) < 0.3 / LAM


def shift(a, b):
    A = np.fft.fft2((a - a.mean()) * w); B = np.fft.fft2((b - b.mean()) * w)
    R = A * np.conj(B); R /= np.abs(R) + 1e-12
    r = np.fft.ifft2(R).real
    i, j = np.unravel_index(np.argmax(r), r.shape)
    def para(m, c, p):
        d = m - 2 * c + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d
    di = para(r[(i - 1) % n, j], r[i, j], r[(i + 1) % n, j]); dj = para(r[i, (j - 1) % n], r[i, j], r[i, (j + 1) % n])
    y, x = i + di, j + dj
    y = y - n if y > n / 2 else y; x = x - n if x > n / 2 else x
    return -y, -x


def k1_vec(a):
    P = np.where(RING, np.abs(np.fft.fft2((a - a.mean()) * w, s=(4 * n, 4 * n))) ** 2, 0.0)
    i = np.unravel_index(np.argmax(P), P.shape)
    ang = np.arctan2(KY[i], KX[i])
    return ang


names = ["k1", "k2", "k3", "k1-k2", "k1-k3", "k2-k3"]
out = {}
for s in range(s0, s1 + 1):
    tag = f"{prefix}_s{s}"
    path = os.path.join(CACHE, f"open_{tag}_snaps.npz")
    if not os.path.exists(path):
        continue
    z = np.load(path); S = z["snaps"].astype(np.float64); t = z["t"]
    disp = np.zeros((len(S), 2))
    for k in range(1, len(S)):
        dy, dx = shift(S[k - 1], S[k]); disp[k] = disp[k - 1] + (dy, dx)
    angs = np.array([k1_vec(S[k]) for k in range(0, len(S), 20)])
    a1 = float(np.angle(np.mean(np.exp(6j * angs))) / 6.0)       # mean k1 direction (mod 60 deg) over the run
    K = np.array([[np.sin(a1 + q), np.cos(a1 + q)] for q in (0.0, 2 * np.pi / 3, 4 * np.pi / 3)]) / LAM   # (ky, kx) rows
    mins, which = [], []
    for start in np.arange(2000.0, t[-1] - TAUW + 1, 1000.0):
        i0 = int(np.argmin(np.abs(t - start))); i1 = int(np.argmin(np.abs(t - (start + TAUW))))
        dX = disp[i1] - disp[i0]
        Wj = K @ dX
        comb = np.abs(np.array([Wj[0], Wj[1], Wj[2], Wj[0] - Wj[1], Wj[0] - Wj[2], Wj[1] - Wj[2]]))
        mins.append(float(comb.min())); which.append(names[int(comb.argmin())])
    mins = np.array(mins)
    top = max(set(which), key=which.count) if which else None
    out[tag] = dict(tag=tag, tau_w=TAUW, min_winding_median=float(np.median(mins)), min_winding_p10=float(np.percentile(mins, 10)),
                    frac_windows_below_1=float(np.mean(mins < 1.0)), smallest_combination=top, windings=mins.round(3).tolist())
    print(f"{tag}: smallest winding per window median {np.median(mins):.2f} cycles (10th pct {np.percentile(mins, 10):.2f}); "
          f"windows with < 1 cycle {np.mean(mins < 1.0):.2f}; usually {top}", flush=True)
json.dump(out, open(paths.out(f"travel_winding_{prefix}.json"), "w"))
