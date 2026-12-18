"""open_phasemap.py: the periodic map of grid phase across the tissue, from an open-sheet learned torus.

Serves Figure 4A and Methods, Phase map. Each cell's response map over the phase torus (open_maps.py: the sheet held at 12 x 12 phases
by a weak central input) gives its preferred phase at each of the three lattice waves, psi_j(x) = arg of its response's fundamental
Fourier mode j. Phase similarity between two cells is the mean over the three waves of cos(psi_j(x) - psi_j(y)); its average over all
pairs of cells at anatomical distance r, within the full-strength region of the sheet and at least one wavelength inside its edge, is
compared with the prediction for a single-wavelength phase map sampled evenly in two dimensions, J0(2 pi r / lambda) (trough -0.40 at
0.61 lambda, recovery +0.30 at 1.12 lambda; Results).
Inputs: open_maps_<tag>_<which>.npz in OPEN_CACHE and open_maps_<tag>_<which>.json (written by open_maps.py).
Outputs: open_phasemap_<tag>_<which>.json in OUT_DIR (radial profile, trough and recovery positions and values) and
open_phasemap_<tag>_<which>_image.npz (the phase similarity of every cell in the full-strength region to the cell at the sheet's
centre, for Figure 4A), and text on standard output.
Command that produced the stored records (the defaults are the settings used):
    python experiments/open_phasemap.py --tag L15hex_s21 --which W
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, os
import numpy as np
from scipy.special import j0
import opensheet as O

CACHE = paths.OPEN_CACHE
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--which", default="W")
p.add_argument("--inside", type=float, default=1.0, help="exclude cells within this many wavelengths of the full-strength edge")
a = p.parse_args()
z = np.load(os.path.join(CACHE, f"open_maps_{a.tag}_{a.which}.npz"))
maps = z["maps"].astype(np.float32)                   # (n, n, N, N): response of every cell over the phase grid
d_edge = z["d_edge"]
info = json.load(open(paths.rec(f"open_maps_{a.tag}_{a.which}.json")))
lam = info["lam"]
n = maps.shape[0]
F = np.fft.fft2(maps, axes=(0, 1)) / (n * n)
modes = [F[1, 0], F[0, 1], F[1, 1]]                   # one per lattice wave (phi3 = -phi1 - phi2)
mask = (d_edge >= a.inside * lam).astype(np.float64)
N = mask.shape[0]
P = 2 * N
def acorr(zc):
    Z = np.fft.fft2(zc, s=(P, P))
    return np.fft.ifft2(Z * np.conj(Z))
den = np.real(acorr(mask))
sim = np.zeros((P, P))
for m in modes:
    ph = np.where(mask > 0, np.exp(1j * np.angle(m)), 0)
    sim += np.real(acorr(ph))
sim /= 3.0
ok = den > 50
S = np.where(ok, sim / np.maximum(den, 1e-9), np.nan)
dy = np.fft.fftfreq(P) * P
DY, DX = np.meshgrid(dy, dy, indexing="ij")
R = np.hypot(DY, DX)
edges = np.arange(0, 3.0 * lam, 1.0)
prof = []
for r0, r1 in zip(edges[:-1], edges[1:]):
    sel = ok & (R >= r0) & (R < r1)
    if sel.sum():
        prof.append((0.5 * (r0 + r1), float(np.nanmean(S[sel]))))
prof = np.array(prof)
rr = prof[:, 0] / lam
i_tr = int(np.argmin(prof[:, 1]))
after = np.where(rr > rr[i_tr])[0]
i_rec = int(after[np.argmax(prof[after, 1])]) if len(after) else i_tr
pred = j0(2 * np.pi * rr)
rec = dict(tag=a.tag, which=a.which, lam=lam, inside_wavelengths=a.inside, n_cells=int(mask.sum()),
           r_over_lambda=np.round(rr, 4).tolist(), similarity=np.round(prof[:, 1], 4).tolist(), J0=np.round(pred, 4).tolist(),
           trough=dict(r_over_lambda=round(float(rr[i_tr]), 3), value=round(float(prof[i_tr, 1]), 3)),
           recovery=dict(r_over_lambda=round(float(rr[i_rec]), 3), value=round(float(prof[i_rec, 1]), 3)),
           rms_difference_from_J0=round(float(np.sqrt(np.mean((prof[:, 1] - pred) ** 2))), 4))
json.dump(rec, open(paths.out(f"open_phasemap_{a.tag}_{a.which}.json"), "w"))
c0 = N // 2
img = np.mean([np.cos(np.angle(m) - np.angle(m[c0, c0])) for m in modes], axis=0)
img = np.where(d_edge >= 0, img, np.nan).astype(np.float16)
np.savez_compressed(paths.out(f"open_phasemap_{a.tag}_{a.which}_image.npz"), similarity_to_centre=img, lam=lam, centre=np.array([c0, c0]))
print(f"{a.tag} ({a.which}): {rec['n_cells']} cells at least {a.inside} wavelength inside the edge; trough {rec['trough']['value']} at "
      f"{rec['trough']['r_over_lambda']} lambda (J0: -0.403 at 0.610); recovery {rec['recovery']['value']} at {rec['recovery']['r_over_lambda']} "
      f"lambda (J0: +0.300 at 1.117); r.m.s. difference from J0 over 0 to 3 lambda {rec['rms_difference_from_J0']}")
