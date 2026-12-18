"""open_place.py: is the learned attractor stable where it is put?

Serves Figure S5, Tables S1 and S4 (the placement test) and Methods, Tests of the learned connectivity. Activity is placed at positions
spread evenly over the attractor (a hexagonal lattice at an n x n grid of phases over one unit cell of the torus, or bands at n phases
around the ring), built from the network's own lattice wavevectors and amplitude, and the sheet is then run with the learned
connectivity (W) or its translation average (W_bar), normalised and tested as in open_test.py (loop gain 1.10, the run's beta, the
sheet's edge, no adaptation or bias), with the noise of learning (0.02 per unit per unit time) and no input. At each recorded time the
state's phases are measured, and its drift is the distance (in wavelengths) by which it has moved since the first record (10 tau, after
the template has relaxed onto the network's pattern). Reported: the median and 90th percentile drift at each time, the fraction of
placements within 0.05 and 0.1 wavelength at the last time, the occupancy of phase bins by the states at the first and last times
(12 x 12, or 24 for bands, relative to uniform sampling), and the topology of the cloud of states (Betti numbers by phases, and by
activity after PCA to six components).
Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights; not in this folder).
Outputs: open_place_<tag><out>.json in OUT_DIR; the interior states at the first time in OPEN_CACHE (place_<tag>_<which>_first.npz, for
embeddings); text on standard output.
Command that produced the stored records (every default is the setting used):
    python experiments/open_place.py --tag L15bandR_s21 --n 8 --times 10,50,100,200,500,1000 --noise 0.02 --dt 0.2 --which Wbar,W --keep all --core_lam 3.0
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math, os, time
import numpy as np
import torch
from ripser import ripser
import opensheet as O
import manifold as MF

CACHE = paths.OPEN_CACHE
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--n", type=int, default=8)
p.add_argument("--times", default="10,50,100,200,500,1000")
p.add_argument("--noise", type=float, default=0.02)
p.add_argument("--dt", type=float, default=0.2)
p.add_argument("--which", default="Wbar,W")
p.add_argument("--hscale", action="store_true", help="homeostatic scaling of the learned W: each full-strength unit's excitatory and inhibitory\n                                                         weights rescaled to the sums of the translation average")
p.add_argument("--out", default="")
p.add_argument("--keep", default="all", choices=["all", "core", "rim"], help="keep the learned position-specific part only in the core\n                                                         (within --core_lam wavelengths of the centre) or only outside it; elsewhere W = W_bar")
p.add_argument("--core_lam", type=float, default=3.0)
a = p.parse_args()
t0 = time.time()
times = [float(x) for x in a.times.split(",")]
blob = torch.load(os.path.join(CACHE, f"open_{a.tag}.pt"))
la = blob["args"]
beta = la["beta"]
S = O.Sheet(la["L"], la["M"], 0.0, 0.0, shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
N, dev, taper = S.N, O.DEV, S.taper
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
if a.keep != "all":                                          # replace the learned weights by the translation average outside (or inside) the core
    yy0, xx0 = np.mgrid[0:N, 0:N]
    rr0 = np.hypot(yy0 - (N - 1) / 2, xx0 - (N - 1) / 2)
    inside = torch.tensor(rr0 <= a.core_lam * O.LAM, device=dev)[None]
    wbar_t = torch.tensor((Wbar / peak).reshape(-1, 1, 1), dtype=torch.float32, device=dev)
    keep_mask = inside if a.keep == "core" else ~inside
    W = torch.where(keep_mask, W, wbar_t.expand_as(W))
if a.hscale:                                                 # homeostatic scaling of each full-strength unit's learned weights
    wb = torch.tensor((Wbar / peak).reshape(-1), dtype=torch.float32, device=dev)
    pb, nb_ = float(wb.clamp(min=0).sum()), float((-wb).clamp(min=0).sum())
    full = (taper > 0.99)[None]
    Wp, Wn = W.clamp(min=0), (-W).clamp(min=0)
    sp, sn = Wp.sum(0, keepdim=True), Wn.sum(0, keepdim=True)
    W = torch.where(full, Wp * (pb / sp.clamp(min=1e-9)) - Wn * (nb_ / sn.clamp(min=1e-9)), W)
    del Wp, Wn
g, dt = 1.10, a.dt
bands = beta == 0.0


def drive(U, which):
    return O.apply_local(W, U) if which == "W" else O.conv_with(S, Kbar, U)


# the network's own pattern: settle W_bar from noise, read its wavevectors and amplitude
torch.manual_seed(5)
U = 0.1 * torch.randn(1, N, N, device=dev) * taper
for s in range(int(round(150 / dt))):
    c = drive(U, "Wbar")
    U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
X = U[0, S.interior, S.interior].cpu().numpy().astype(np.float64)
pk = O.spectrum_peaks(X, 1 if bands else 3)
ks = [k for k, _ in pk]
if not bands:                                                # third wavevector closes the triad: k3 = -(k1 + k2) up to sign
    k1, k2 = ks[0], ks[1]
    if np.linalg.norm(k1 + k2) * O.LAM > 1.4:                # k1 and k2 at 60 degrees: flip k2 so that the three close
        k2 = -k2
    ks = [k1, k2, -(k1 + k2)]
amp = float(X.std()) * math.sqrt(2.0 / len(ks))
yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
n = a.n
if bands:
    ph_list = [(2 * np.pi * i / (n * n),) for i in range(n * n)]
else:
    ph_list = [(2 * np.pi * i / n, 2 * np.pi * j / n) for i in range(n) for j in range(n)]
U0 = []
for ph in ph_list:
    if bands:
        f = amp * np.cos(2 * np.pi * (ks[0][0] * yy + ks[0][1] * xx) + ph[0])
    else:
        p3 = -(ph[0] + ph[1])
        f = amp * sum(np.cos(2 * np.pi * (k[0] * yy + k[1] * xx) + q) for k, q in zip(ks, (ph[0], ph[1], p3)))
    U0.append(f)
U0 = torch.tensor(np.array(U0), dtype=torch.float32, device=dev) * taper
P = len(ph_list)
nk = 1 if bands else 2


def disp_wavelengths(dphi):
    """Displacement (in wavelengths) that shifts the phases by dphi (radians) at the first nk wavevectors."""
    if bands:
        return np.abs(dphi[:, 0]) / (2 * np.pi)
    K = 2 * np.pi * np.array([ks[0], ks[1]])                  # rows: wavevectors (ky, kx), radians per unit
    r = np.linalg.solve(K, dphi.T).T                          # (P, 2) displacement in units
    return np.hypot(r[:, 0], r[:, 1]) / O.LAM


def betti_of(phs, Xs):
    emb = np.concatenate([np.cos(phs), np.sin(phs)], 1)
    b_ph = MF._betti_from_diagram(ripser(emb, maxdim=2)["dgms"])
    Z = Xs.reshape(len(Xs), -1); Z = Z - Z.mean(0)
    u_, s_, vt_ = np.linalg.svd(Z, full_matrices=False)
    Y = u_[:, :6] * s_[:6]; Y = Y / Y.std()
    b_act = MF._betti_from_diagram(ripser(Y, maxdim=2)["dgms"])
    return [int(x) for x in b_ph], [int(x) for x in b_act]


def occupancy(phs):
    if bands:
        h, _ = np.histogram(np.mod(phs[:, 0], 2 * np.pi), bins=24, range=(0, 2 * np.pi))
        nb = 24
    else:
        h, _, _ = np.histogram2d(np.mod(phs[:, 0], 2 * np.pi), np.mod(phs[:, 1], 2 * np.pi), bins=12, range=[[0, 2 * np.pi], [0, 2 * np.pi]])
        nb = 144
    exp_ = nb * (1 - (1 - 1 / nb) ** len(phs))                # bins expected to be filled by uniform sampling of the same number
    return round(float((h > 0).sum() / exp_), 3)


out = dict(tag=a.tag, args=vars(a), learn_args=la, wavevectors=[k.tolist() for k in ks], amplitude=amp, placements=P, results={})
for which in a.which.split(","):
    torch.manual_seed(9)
    U = U0.clone()
    rec_steps = {int(round(t / dt)): t for t in times}
    track, first_states = {}, None
    for s in range(1, int(round(max(times) / dt)) + 1):
        c = drive(U, which)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c)) + a.noise * math.sqrt(dt) * torch.randn_like(U) * taper
        if s in rec_steps:
            Xs = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
            track[rec_steps[s]] = O.phases(Xs, ks[:nk])
            if first_states is None:
                first_states = Xs.astype(np.float32)
    ref = track[times[0]]
    res = dict(times=times, drift_median=[], drift_p90=[], frac_within_0p05=None, frac_within_0p1=None)
    for t in times:
        dphi = np.angle(np.exp(1j * (track[t] - ref)))       # wrapped phase change since the first record
        d = disp_wavelengths(dphi)
        res["drift_median"].append(round(float(np.median(d)), 4))
        res["drift_p90"].append(round(float(np.percentile(d, 90)), 4))
    dl = disp_wavelengths(np.angle(np.exp(1j * (track[times[-1]] - ref))))
    res["drift_last_all"] = np.round(dl, 4).tolist()
    res["frac_within_0p05"] = round(float(np.mean(dl < 0.05)), 3)
    res["frac_within_0p1"] = round(float(np.mean(dl < 0.1)), 3)
    res["occupancy_first"], res["occupancy_last"] = occupancy(track[times[0]]), occupancy(track[times[-1]])
    Xlast = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    res["betti_first_phases"], res["betti_first_activity"] = betti_of(track[times[0]], first_states.astype(np.float64))
    res["betti_last_phases"], res["betti_last_activity"] = betti_of(track[times[-1]], Xlast)
    res["sd_last"] = round(float(Xlast.std()), 3)
    res["phases_all"] = [np.round(track[t], 4).tolist() for t in times]     # (times, placements, wavevectors), radians
    out["results"][which] = res
    np.savez_compressed(os.path.join(CACHE, f"place_{a.tag}{a.out}_{which}_first.npz"), states=first_states[:, ::2, ::2], phases=track[times[0]],
                        phases_all=np.array([track[t] for t in times]), times=np.array(times), start_phases=np.array(ph_list))
    print(f"{a.tag} {which:5s}: drift median {res['drift_median']} p90 {res['drift_p90']} wavelengths at {times} tau; within 0.05 / 0.1 "
          f"wavelength at {times[-1]:g} tau: {res['frac_within_0p05']} / {res['frac_within_0p1']}; occupancy first {res['occupancy_first']} last "
          f"{res['occupancy_last']}; Betti first {res['betti_first_phases']} (phases) {res['betti_first_activity']} (activity), last "
          f"{res['betti_last_phases']} / {res['betti_last_activity']} ({(time.time() - t0) / 60:.1f} min)", flush=True)
out["hscale"] = a.hscale
out["keep"] = a.keep
json.dump(out, open(paths.out(f"open_place_{a.tag}{a.out}.json"), "w"))
