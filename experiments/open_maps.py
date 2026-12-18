"""open_maps.py: what would each cell's firing map look like, near the sheet's edge and in its middle, if the sheet's pattern moved
with the animal?

Serves Figure 4A (via open_phasemap.py) and Methods, Phase map. The learned connectivity of an open-sheet hexagonal-lattice run
(open_learn.py), normalised and tested as in open_test.py (loop gain 1.10, the run's response asymmetry, taper kept, no adaptation or
bias), or its translation average W_bar for comparison.

Ideal path integration is assumed: the animal's position r sets the phase of the pattern in the middle of the sheet,
phi_j = 2 pi k_j.r for the lattice wavevectors k_j (k1 + k2 + k3 = 0). The phase is imposed by a weak input to the central region only
(a hexagonal lattice template at the target phase, amplitude eps times the s.d. of the recurrent drive, inside the nonlinearity, over a
disc of radius 2 wavelengths with a raised-cosine fall-off over one more), so the rest of the sheet, and in particular its edges, is
free. The sheet is settled at every phase on an n x n grid over one unit cell of the phase torus (from the template at that phase times
the taper, 30 tau with noise and 120 tau without, dt 0.2), and each cell's activity over the grid is its response map
f_x(phi1, phi2), which tiles the arena.

For every cell: the amplitudes A1, A2, A3 of its response at the three fundamental phase modes (1, 0), (0, 1) and (1, 1) (one per lattice
wave); the band score 1 - A_mid / A_max (0 when the three are equal, as for a grid cell; 1 when one wave alone modulates the cell, as for
a band cell); the modulation (root-mean-square of the response over phases, relative to the median of the central cells); and the
dominant wave's angle to the nearest edge of the sheet. Summaries are binned by the distance of the cell from the nearest edge of the
untapered interior. The central region's phase error (the pattern's phase there against the target) checks that the input held the
phase.
Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights; not in this folder).
Outputs: open_maps_<tag>_<which>.json in OUT_DIR (summaries, example cells); open_maps_<tag>_<which>.npz in OPEN_CACHE (all response
maps, float16, read by open_phasemap.py); a log.
Command that produced the stored records (every default is the setting used):
    python experiments/open_maps.py --tag L15hex_s21 --which W --n 12 --eps 0.3 --hold 2.0 --g 1.1 --dt 0.2 --seed 3001
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, os, time, math
import numpy as np
import torch
import opensheet as O

CACHE = paths.OPEN_CACHE
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--which", default="W", choices=["W", "Wbar"])
p.add_argument("--n", type=int, default=12)
p.add_argument("--eps", type=float, default=0.3)
p.add_argument("--hold", type=float, default=2.0, help="radius of the held central disc, in wavelengths")
p.add_argument("--g", type=float, default=1.10)
p.add_argument("--dt", type=float, default=0.2)
p.add_argument("--seed", type=int, default=3001)
a = p.parse_args()
t0 = time.time()
lines = []


def log(x):
    print(x, flush=True)
    lines.append(x)


blob = torch.load(os.path.join(CACHE, f"open_{a.tag}.pt"))
la = blob["args"]
beta = la["beta"]
S = O.Sheet(la["L"], la["M"], 0.0, 0.0, shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
N, dev, M, L = S.N, O.DEV, S.M, la["L"]
W = blob["W"].to(dev)
Wi = W[:, S.inner, S.inner].reshape(O.KW * O.KW, -1)
Wbar = Wi.mean(1).reshape(O.KW, O.KW).cpu().numpy().astype(np.float64)
del Wi
Wbar = 0.5 * (Wbar + Wbar[::-1, ::-1])
big = np.zeros((512, 512))
big[:O.KW, :O.KW] = Wbar
peak = float(np.abs(np.fft.fft2(big)).max())
W.mul_(1.0 / peak)
Kbar = O.conv_kernel(S, Wbar / peak)
if a.which == "Wbar":
    del W
torch.manual_seed(a.seed)
taper = S.taper
g, dt = a.g, a.dt


def drive(U):
    if a.which == "W":
        return O.apply_local(W, U)
    return O.conv_with(S, Kbar, U)


def step(U, inp=0.0, noise=0.0):
    c = drive(U)
    U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c + inp))
    if noise:
        U = U + noise * torch.randn_like(U) * taper
    return U, c


# lattice wavevectors from free settles (16 starts, 120 tau)
U = 0.1 * torch.randn(16, N, N, device=dev) * taper
for s in range(int(round(120 / dt))):
    U, c = step(U, noise=0.01 * math.sqrt(dt / 0.1) if s * dt < 60 else 0.0)
X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
n_i = X.shape[-1]
Pm = sum(np.abs(np.fft.fft2((x - x.mean()) * O.hann2(n_i), s=(4 * n_i, 4 * n_i))) ** 2 for x in X)
fy = np.fft.fftfreq(4 * n_i)[:, None] * np.ones((1, 4 * n_i))
fx = np.fft.fftfreq(4 * n_i)[None, :] * np.ones((4 * n_i, 1))
ring = np.abs(np.hypot(fy, fx) - 1 / O.LAM) < 0.3 / O.LAM
P = np.where(ring & ((fy > 0) | (fy == 0) & (fx > 0)), Pm, 0.0)
ks = []
for _ in range(3):
    i = np.unravel_index(np.argmax(P), P.shape)
    k = np.array([fy[i], fx[i]])
    ks.append(k)
    P = np.where((np.hypot(fy - k[0], fx - k[1]) < 0.35 / O.LAM) | (np.hypot(fy + k[0], fx + k[1]) < 0.35 / O.LAM), 0.0, P)
best = min(((s2, s3) for s2 in (1, -1) for s3 in (1, -1)), key=lambda s: np.linalg.norm(ks[0] + s[0] * ks[1] + s[1] * ks[2]))
ks = [ks[0], best[0] * ks[1], best[1] * ks[2]]
closure = float(np.linalg.norm(ks[0] + ks[1] + ks[2]) / np.linalg.norm(ks[0]))
sdc = float(c[:, S.interior, S.interior].std().item())
lam_meas = float(np.mean([1 / np.linalg.norm(k) for k in ks]))
log(f"open_maps {a.tag} ({a.which}): sheet {L} + taper {M}, beta {beta}; wavevectors (cycles per unit, [y, x]) "
    f"{[[round(float(v), 5) for v in k] for k in ks]}, closure error {closure:.3f}, mean wavelength {lam_meas:.2f}; s.d. of the recurrent "
    f"drive {sdc:.4f}; phase grid {a.n} x {a.n}; hold eps {a.eps} over a central disc of radius {a.hold} wavelengths")

# phase grid, template and the central hold mask
yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
ctr = (N - 1) / 2.0
rr = np.hypot(yy - ctr, xx - ctr)
R1, R2 = a.hold * O.LAM, (a.hold + 1.0) * O.LAM
mask = np.where(rr <= R1, 1.0, np.where(rr >= R2, 0.0, 0.5 * (1 + np.cos(np.pi * (rr - R1) / (R2 - R1)))))
arg = [2 * np.pi * (k[0] * (yy - ctr) + k[1] * (xx - ctr)) for k in ks]
ph1, ph2 = np.meshgrid(2 * np.pi * np.arange(a.n) / a.n, 2 * np.pi * np.arange(a.n) / a.n, indexing="ij")
ph1, ph2 = ph1.ravel(), ph2.ravel()
phs = np.stack([ph1, ph2, -ph1 - ph2], 1)                       # (n*n, 3)
T = torch.tensor(np.stack([sum(np.cos(arg[j] - phs[i, j]) for j in range(3)) / 3.0 for i in range(len(phs))]),
                 dtype=torch.float32, device=dev)                # (n*n, N, N), peak 1 at the bumps
inp = a.eps * sdc * torch.tensor(mask, dtype=torch.float32, device=dev)[None] * T
U = 0.3 * T * taper + 0.02 * torch.randn_like(T) * taper
for s in range(int(round(150 / dt))):
    U, c = step(U, inp=inp, noise=0.01 * math.sqrt(dt / 0.1) if s * dt < 30 else 0.0)
log(f"  settled {len(phs)} phases ({(time.time() - t0) / 60:.1f} min)")
Uh = U.cpu().numpy()                                             # (n*n, N, N)

# central phase error: the pattern's phase inside the held disc against the target
cen = rr <= R1
Z = np.stack([np.exp(1j * arg[j])[cen] for j in range(3)], 0)    # (3, ncen)
est = np.angle((Uh[:, cen] - Uh[:, cen].mean(1, keepdims=True)) @ Z.T)   # (n*n, 3): angle of sum u e^{i arg} = phi_j
perr = np.angle(np.exp(1j * (est - phs)))
log(f"  phase error in the held disc: median {np.degrees(np.median(np.abs(perr))):.1f} deg, 95th percentile "
    f"{np.degrees(np.percentile(np.abs(perr), 95)):.1f} deg")

# response maps: f_x over the phase grid, its fundamental-mode amplitudes, band score, modulation
Fm = Uh.reshape(a.n, a.n, N, N)
Fk = np.fft.fft2(Fm, axes=(0, 1)) / (a.n * a.n)
A = np.stack([np.abs(Fk[1, 0]), np.abs(Fk[0, 1]), np.abs(Fk[1, 1])], 0)   # (3, N, N); mode (1, 1) is the third wave (phi3 = -phi1 - phi2)
As = np.sort(A, 0)
band = 1.0 - As[1] / np.maximum(As[2], 1e-9)
dom = np.argmax(A, 0)
rms = Fm.std(axis=(0, 1))
# distance of every unit from the nearest edge of the untapered interior (negative inside the taper)
if S.geom == "disc":
    d_edge = L / 2.0 - rr
    normal = np.degrees(np.arctan2(yy - ctr, xx - ctr))           # the rim's normal is radial
else:
    d_edge = np.minimum.reduce([yy - (M - 0.5), (M + L - 0.5) - yy, xx - (M - 0.5), (M + L - 0.5) - xx])
    near_vertical_edge = np.minimum(xx - (M - 0.5), (M + L - 0.5) - xx) < np.minimum(yy - (M - 0.5), (M + L - 0.5) - yy)
    normal = np.where(near_vertical_edge, 0.0, 90.0)
cent = (np.abs(yy - ctr) < 0.5 * O.LAM) & (np.abs(xx - ctr) < 0.5 * O.LAM)
rms_ref = float(np.median(rms[cent]))
# the dominant wave's angle to the nearest edge's normal: 0 = wavevector along the normal (bands parallel to the edge)
kang = np.array([math.degrees(math.atan2(k[0], k[1])) for k in ks])          # angle of k_j from the x axis
dk = np.abs(((kang[dom] - normal) + 90.0) % 180.0 - 90.0)
bins = np.arange(-1.0, 5.01, 0.25)
summ = []
for b0, b1 in zip(bins[:-1], bins[1:]):
    sel = (d_edge / O.LAM >= b0) & (d_edge / O.LAM < b1)
    if sel.sum() == 0:
        continue
    bs = band[sel]
    summ.append(dict(d_from=round(float(b0), 2), d_to=round(float(b1), 2), n=int(sel.sum()), band_median=round(float(np.median(bs)), 4),
                     band_q25=round(float(np.percentile(bs, 25)), 4), band_q75=round(float(np.percentile(bs, 75)), 4),
                     frac_band_gt_05=round(float((bs > 0.5).mean()), 4), rms_rel_median=round(float(np.median(rms[sel]) / rms_ref), 4),
                     dom_angle_to_edge_normal_median=round(float(np.median(dk[sel])), 2)))
log("  by distance from the nearest edge of the interior (wavelengths): band score median [IQR], fraction > 0.5, modulation relative to centre, "
    "dominant wave's angle to the edge normal")
for r in summ:
    log(f"    {r['d_from']:5.2f} to {r['d_to']:5.2f} (n {r['n']:6d}): band {r['band_median']:.3f} [{r['band_q25']:.3f}, {r['band_q75']:.3f}], "
        f">0.5 {r['frac_band_gt_05']:.3f}, modulation {r['rms_rel_median']:.3f}, angle {r['dom_angle_to_edge_normal_median']:.1f}")
# example cells along the horizontal midline, from the left edge inwards
ex = []
for dl in (-0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
    xi = int(round(ctr - L / 2.0 + dl * O.LAM))
    yi = int(round(ctr))
    ex.append(dict(d_edge_wavelengths=dl, y=yi, x=xi, A=[round(float(v), 5) for v in A[:, yi, xi]], band=round(float(band[yi, xi]), 4),
                   rms_rel=round(float(rms[yi, xi] / rms_ref), 4), map=np.round(Fm[:, :, yi, xi], 4).tolist()))
out = dict(tag=a.tag, which=a.which, args=vars(a), learn_args=la, wavevectors=[[float(v) for v in k] for k in ks], closure=closure,
           lam=lam_meas, sdc=sdc, phase_error_median_deg=float(np.degrees(np.median(np.abs(perr)))),
           phase_error_p95_deg=float(np.degrees(np.percentile(np.abs(perr), 95))), by_distance=summ, examples=ex, rms_ref=rms_ref,
           wall_min=round((time.time() - t0) / 60, 1))
json.dump(out, open(paths.out(f"open_maps_{a.tag}_{a.which}.json"), "w"))
np.savez_compressed(os.path.join(CACHE, f"open_maps_{a.tag}_{a.which}.npz"), maps=Fm.astype(np.float16), band=band.astype(np.float32),
                    rms=rms.astype(np.float32), d_edge=d_edge.astype(np.float32), dom=dom.astype(np.int8), ks=np.array(ks))
log(f"  done in {out['wall_min']} min")
open(paths.out(f"open_maps_{a.tag}_{a.which}.log"), "w").write("\n".join(lines) + "\n")
