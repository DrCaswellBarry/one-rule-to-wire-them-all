"""open_imprint_scan.py: how much position-specific structure can a learned connectivity carry and still hold a movable pattern?

Serves Figures S6E to S6I (the imprint) and Methods, Sheet controls. For a connectivity learned on the open sheet (open_learn.py),
W = W_bar + D, with W_bar the translation average over the inner units (symmetrised, as in open_test.py) and D the position-specific
remainder. Variants W_bar + s D are tested on the same sheet (taper kept, no adaptation or bias, loop gain 1.10, the run's beta), for
s from 0 to 1, and with D kept only within 2 wavelengths of the interior's edge ('edge') or only further in ('centre'), each with a
raised-cosine blend over one wavelength. For each variant it reports q (the position-specific share over the inner units), 32 settles
from random starts (60 tau with noise 0.01 per unit per 0.1 tau, scaled to the step, then 60 tau without; dt 0.2), the fraction of the
phase torus they cover against uniform sampling (24 x 24 bins), and the tracking gain of a released drag of 16 settled states (a plane
wave along k1 at eps 0.2 of the s.d. of the recurrent drive, one wavelength per 40 tau for three wavelengths, then 50 tau released).
Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights; not in this folder).
Outputs: open_imprint_scan_<tag>.json in OUT_DIR, and text on standard output.
Command that produced the stored record (the defaults are the settings used):
    python experiments/open_imprint_scan.py --tag ohex_ft_s1
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math, os, time
import numpy as np
import torch
import opensheet as O

CACHE = paths.OPEN_CACHE
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--scales", default="0,0.1,0.25,0.5,1")
p.add_argument("--regions", default="edge,centre")
a = p.parse_args()
blob = torch.load(os.path.join(CACHE, f"open_{a.tag}.pt"))
la = blob["args"]
beta = la["beta"]
S = O.Sheet(la["L"], la["M"], 0.0, 0.0, shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
N, dev, taper, L, M = S.N, O.DEV, S.taper, la["L"], la["M"]
W = blob["W"].to(dev)
Wi = W[:, S.inner, S.inner].reshape(O.KW * O.KW, -1)
Wbar = Wi.mean(1).reshape(O.KW, O.KW).cpu().numpy().astype(np.float64)
del Wi
Wbar = 0.5 * (Wbar + Wbar[::-1, ::-1])
big = np.zeros((512, 512))
big[:O.KW, :O.KW] = Wbar
peak = float(np.abs(np.fft.fft2(big)).max())
W.mul_(1.0 / peak)
Wb_t = torch.tensor(Wbar.reshape(-1) / peak, dtype=torch.float32, device=dev).reshape(-1, 1, 1)
W.sub_(Wb_t)                                                    # W now holds D, the position-specific remainder
yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
ctr = (N - 1) / 2.0
if S.geom == "disc":
    d_edge = L / 2.0 - np.hypot(yy - ctr, xx - ctr)
else:
    d_edge = np.minimum.reduce([yy - (M - 0.5), (M + L - 0.5) - yy, xx - (M - 0.5), (M + L - 0.5) - xx])
z = np.clip((d_edge / O.LAM - 1.5) / 1.0, 0.0, 1.0)            # 0 within 1.5 wavelengths of the edge, 1 beyond 2.5
centre_mask = 0.5 * (1 - np.cos(np.pi * z))
masks = {"all": np.ones((N, N)), "centre": centre_mask, "edge": 1.0 - centre_mask}
g, dt = 1.10, 0.2
noise = 0.01 * math.sqrt(dt / 0.1)
out = dict(tag=a.tag, learn_args=la, wbar_peak=peak, variants=[])
Wv = torch.empty_like(W)


def q_of(Wv):
    Wi = Wv[:, S.inner, S.inner].reshape(O.KW * O.KW, -1)
    return float((((Wi - Wi.mean(1, keepdim=True)) ** 2).sum() / (Wi ** 2).sum()).item())


def settle(n, seed):
    torch.manual_seed(seed)
    U = 0.1 * torch.randn(n, N, N, device=dev) * taper
    for s in range(int(round(120 / dt))):
        c = O.apply_local(Wv, U)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
        if s * dt < 60:
            U = U + noise * torch.randn_like(U) * taper
    return U


variants = [("all", float(s)) for s in a.scales.split(",")] + [(r, 1.0) for r in a.regions.split(",") if r]
for region, sc in variants:
    t0 = time.time()
    mk = torch.tensor(masks[region] * sc, dtype=torch.float32, device=dev)
    torch.mul(W, mk[None], out=Wv)
    Wv.add_(Wb_t)
    q = q_of(Wv)
    U = settle(32, 5001)
    X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    cls = [O.pattern_class(x)[0] for x in X]
    ks = [k for k, _ in O.spectrum_peaks(X[0])]
    ph = O.phases(X, ks[:2])
    h, _, _ = np.histogram2d(ph[:, 0], ph[:, 1], bins=24, range=[[-np.pi, np.pi], [-np.pi, np.pi]])
    occ = float((h > 0).mean())
    unif = float(1 - (1 - 1 / 576) ** len(X))
    # drag
    U0 = U[:16]
    X0 = X[:16]
    ph0 = O.phases(X0, ks[:2])
    i0 = S.interior.start
    k1 = ks[0]
    arg = torch.tensor(2 * np.pi * (k1[0] * (yy - i0) + k1[1] * (xx - i0)), dtype=torch.float32, device=dev)
    sdc = O.apply_local(Wv, U0)[:, S.interior, S.interior].std(dim=(1, 2)).reshape(16, 1, 1)
    psi0 = torch.tensor(-ph0[:, 0], dtype=torch.float32, device=dev).reshape(16, 1, 1)
    Td, nper = 40.0, 3
    steps_d = int(round(Td * nper / dt))
    Ud = U0.clone()
    track = []
    for s in range(steps_d + int(round(50 / dt))):
        t = s * dt
        c = O.apply_local(Wv, Ud)
        inp = 0.2 * sdc * torch.cos(arg[None] - psi0 - 2 * np.pi * t / Td) if s < steps_d else 0.0
        Ud = Ud + dt * (-Ud + taper * torch.tanh(g * c + beta * c * c + inp))
        if s % 5 == 0 or s == steps_d - 1:
            track.append((t, O.phases(Ud[:, S.interior, S.interior].cpu().numpy().astype(np.float64), ks[:2])))
    t_arr = np.array([t for t, _ in track])
    P = np.unwrap(np.stack([p_ for _, p_ in track], 0), axis=0)
    i_rel = int(np.argmin(np.abs(t_arr - (Td * nper - dt))))
    gain = -(P[i_rel, :, 0] - P[0, :, 0]) / (2 * np.pi * nper)
    rec = dict(region=region, scale=sc, q=round(q, 5), classes={c_: cls.count(c_) for c_ in sorted(set(cls))}, coverage=round(occ, 4),
               coverage_ratio=round(occ / unif, 3), tracking_gain_median=round(float(np.median(gain)), 4),
               tracking_gain_range=[round(float(gain.min()), 4), round(float(gain.max()), 4)], wall_min=round((time.time() - t0) / 60, 1))
    out["variants"].append(rec)
    print(f"{a.tag} D x {sc} ({region}): q {q:.4f}; classes {rec['classes']}; coverage {occ:.3f} ({rec['coverage_ratio']} of uniform for 32 "
          f"states); tracking gain median {rec['tracking_gain_median']} (range {rec['tracking_gain_range']}) ({rec['wall_min']} min)", flush=True)
    json.dump(out, open(paths.out(f"open_imprint_scan_{a.tag}.json"), "w"))
