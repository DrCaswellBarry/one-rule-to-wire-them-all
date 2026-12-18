"""Two-axis mobility from the saved push clouds of a folder (Table S4).

Two-axis mobility from saved push clouds (Table S4; Methods, Two-axis mobility).

Per start, the net phase rate of each of the two lattice waves over the push (unwrapped, cycles per tau) is regressed on the push
direction (cos theta, sin theta) across the 100 starts, and the singular values of the 2 x 2 map are taken. A lattice that moves freely
along both axes gives sigma2/sigma1 = 0.577 (waves 60 degrees apart); a ring of lattices gives about 0. The index is
(sigma2/sigma1) / 0.577.

Input: a folder of `push_L15hex_s*_W_d0.4.npz` clouds (default `data/records/allclouds`, which is not in this repository).
Output: one line per network on stdout (saved as `mobility_all.txt`).
Command (from the repository root):
    python analysis/table_s4/mobility_all.py <folder of push clouds>
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import sys, glob, os, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(paths.RECORDS, "allclouds")      # folder of push_L15hex_s*_W_d0.4.npz
for f in sorted(glob.glob(os.path.join(D, "push_L15hex_s*_W_d0.4.npz"))):
    z = np.load(f); ph = z["ph"].astype(np.float64); th = z["theta"].astype(np.float64)
    n = 100; fr = len(ph) // n
    P = np.unwrap(ph.reshape(n, fr, 2), axis=1); TH = th.reshape(n, fr)[:, 0]
    T = 600.0
    rate = (P[:, -1, :] - P[:, 0, :]) / T / (2 * np.pi)          # cycles per tau, per wave
    A = np.column_stack([np.cos(TH), np.sin(TH)])
    M, *_ = np.linalg.lstsq(A, rate, rcond=None)                    # 2x2 map from push direction to phase rates
    s = np.linalg.svd(M, compute_uv=False)
    free = 0.40 / 19.6
    print(f"{os.path.basename(f)[5:16]:12s} sigma1 {s[0]/free:5.2f}x(1/lam*v_free)  sigma2/sigma1 {s[1]/s[0]:5.3f}  index {s[1]/s[0]/0.577:5.2f}  median |rate| {np.median(np.hypot(*rate.T))/free:5.2f}")
