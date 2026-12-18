"""open_drive2d.py: can an input move the learned network's pattern over the whole phase torus, as self-motion would move a grid
module's activity?

Serves Tables S1 and S4 (drive test), Figures S3, S5 and S6, and Methods, Tests of the learned connectivity and Tori under the drive
test. A weakly pinned network fails the strict test of a continuous attractor (settled states cluster at preferred phases) but may still
follow its input everywhere; experiments see the torus in activity driven by movement (Gardner et al. 2022).
The learned connectivity of a learning run (open_learn.py), normalised and tested as in open_test.py (loop gain 1.10, the run's beta,
the sheet's edge, no adaptation or bias), and its translation average W_bar, are driven by a hexagonal lattice template, the sum of
the three lattice waves (amplitude eps times the s.d. of the recurrent drive, inside the nonlinearity), translating at speed v_in in a
direction 7 deg from the first wavevector (off every line, so that the template's phases cover the torus), for T tau, from n settled
starts. Recorded every 2 tau: the state's two phases and the template's. Reported: the tracking gain along each wavevector (the state's
phase advance over the template's), the r.m.s. phase lag, the fraction of a 12 x 12 grid of phase bins the state visited against the
template, and the topology of the visited states (Betti numbers of the measured phases on a flat torus and of the activity, 400 states
subsampled).
Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights, written by open_learn.py; not in this folder).
Outputs: open_drive2d_<tag><out>.json in OUT_DIR, and text on standard output.
Command that produced the stored records (every default is the setting the records used):
    python experiments/open_drive2d.py --tag L15dt05_s21 --eps 0.2 --vin 0.05 --T 6000.0 --starts 4 --path line --turn 0.05 --dt 0.2
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math, os, time
import numpy as np
import torch
import opensheet as O
import manifold as MF
from ripser import ripser

CACHE = paths.OPEN_CACHE
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--eps", type=float, default=0.2)
p.add_argument("--vin", type=float, default=0.05, help="template speed, units per tau (the learning runs propagated at about 0.1)")
p.add_argument("--T", type=float, default=6000.0)
p.add_argument("--starts", type=int, default=4)
p.add_argument("--path", default="line", choices=["line", "random"], help="line: steady propagation 7 deg from k1; random: same speed, direction diffusing")
p.add_argument("--turn", type=float, default=0.05, help="random path: angular diffusion of the direction, rad per sqrt(tau)")
p.add_argument("--out", default="")
p.add_argument("--dt", type=float, default=0.2)
a = p.parse_args()
t0 = time.time()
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
g, dt = 1.10, a.dt


def drive(U, which):
    return O.apply_local(W, U) if which == "W" else O.conv_with(S, Kbar, U)


def settle(which, n, seed):
    torch.manual_seed(seed)
    U = 0.1 * torch.randn(n, N, N, device=dev) * taper
    for s in range(int(round(120 / dt))):
        c = drive(U, which)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
        if s * dt < 60:
            U = U + 0.01 * math.sqrt(dt / 0.1) * torch.randn_like(U) * taper
    return U


out = dict(tag=a.tag, args=vars(a), learn_args=la, results={})
for which in ("Wbar", "W"):
    U = settle(which, a.starts, 6001)
    X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    pk = O.spectrum_peaks(X[0])
    ks = [k for k, _ in pk]
    best = min(((s2, s3) for s2 in (1, -1) for s3 in (1, -1)), key=lambda s_: np.linalg.norm(ks[0] + s_[0] * ks[1] + s_[1] * ks[2]))
    ks = [ks[0], best[0] * ks[1], best[1] * ks[2]]
    th1 = math.atan2(ks[0][0], ks[0][1])
    vdir = th1 + math.radians(7.0)
    V = a.vin * np.array([math.sin(vdir), math.cos(vdir)])                  # (vy, vx)
    i0 = S.interior.start
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    ph0 = O.phases(X, ks)                                                      # (n, 3): the state's phases, interior origin
    args_ = [torch.tensor(2 * np.pi * (k[0] * (yy - i0) + k[1] * (xx - i0)), dtype=torch.float32, device=dev) for k in ks]
    sdc = drive(U, which)[:, S.interior, S.interior].std(dim=(1, 2)).reshape(-1, 1, 1)
    om = [2 * np.pi * float(k @ V) for k in ks]                                # template phase rate along each wavevector (line path)
    track, states, tpath = [], [], []
    nsteps = int(round(a.T / dt))
    rng_path = np.random.default_rng(7001)
    Xpos, theta = np.zeros(2), vdir                                            # template displacement (y, x) and direction
    for s in range(nsteps):
        t = s * dt
        if a.path == "line":
            tph = [om[j] * t for j in range(3)]
        else:
            tph = [2 * np.pi * float(ks[j] @ Xpos) for j in range(3)]
            theta += a.turn * math.sqrt(dt) * rng_path.standard_normal()
            Xpos = Xpos + dt * a.vin * np.array([math.sin(theta), math.cos(theta)])
        tmpl = sum(torch.cos(args_[j][None] - torch.tensor(-ph0[:, j], dtype=torch.float32, device=dev).reshape(-1, 1, 1) - tph[j]) for j in range(3)) / 3.0
        c = drive(U, which)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c + a.eps * sdc * tmpl))
        if s % int(round(2.0 / dt)) == 0:
            Xs = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
            track.append((t, O.phases(Xs, ks[:2])))
            states.append(Xs[0].reshape(-1)[::4].astype(np.float32))
            tpath.append([tph[0], tph[1]])
    tt = np.array([t for t, _ in track])
    P = np.unwrap(np.stack([p_ for _, p_ in track], 0), axis=0)               # (T, n, 2)
    adv = -(P[-1] - P[0])                                                       # the state's phase advance (the phase convention is -k.x)
    TP = np.array(tpath)                                                        # (T, 2): the template's phase advance along k1, k2
    tmpl_adv = TP[-1] - TP[0]
    gain = adv / tmpl_adv[None, :] if a.path == "line" else np.full_like(adv, np.nan)
    lag = np.angle(np.exp(1j * (-(P - P[0]) - (TP - TP[0])[:, None, :])))
    ph = np.mod(-(P[:, 0, :] - P[0, 0, :]) + ph0[0, :2], 2 * np.pi)            # first start's visited phases
    h, _, _ = np.histogram2d(ph[:, 0], ph[:, 1], bins=12, range=[[0, 2 * np.pi], [0, 2 * np.pi]])
    occ = float((h > 0).mean())
    emb = np.concatenate([np.cos(ph), np.sin(ph)], 1)
    idx = np.linspace(0, len(emb) - 1, min(400, len(emb))).astype(int)
    betti_ph = MF._betti_from_diagram(ripser(emb[idx], maxdim=2)["dgms"])
    # the input's own path, as a control: its coverage of the same bins and its topology by the same rule (with the same subsampling)
    tph_vis = np.mod((TP - TP[0]) + ph0[0, :2], 2 * np.pi)                    # same convention as the state's advance
    ht, _, _ = np.histogram2d(tph_vis[:, 0], tph_vis[:, 1], bins=12, range=[[0, 2 * np.pi], [0, 2 * np.pi]])
    occ_t = float((ht > 0).mean())
    overlap = float(((h > 0) & (ht > 0)).sum() / max(1, (ht > 0).sum()))         # share of the input's bins that the state also visited
    emb_t = np.concatenate([np.cos(tph_vis), np.sin(tph_vis)], 1)
    betti_t = MF._betti_from_diagram(ripser(emb_t[idx], maxdim=2)["dgms"])
    follow = float(np.mean(np.all(np.abs(lag[len(lag) // 4:]) < np.pi / 3, axis=-1)))   # share of time within 60 deg of the input on both waves
    Y = np.array(states)[idx]
    betti_act, info = MF.measure_topology(Y, n_pca=6)
    rec = dict(tracking_gain_k1=np.round(gain[:, 0], 4).tolist(), tracking_gain_k2=np.round(gain[:, 1], 4).tolist(),
               lag_rms_deg=round(float(np.degrees(np.sqrt(np.mean(lag[len(lag) // 4:] ** 2)))), 2),
               phase_bins_visited=round(occ, 3), betti_phases=[int(b) for b in betti_ph], betti_activity=[int(b) for b in betti_act],
               template_speed=a.vin, template_dir_from_k1_deg=7.0, n_states=int(len(idx)), path=a.path,
               template_bins_visited=round(occ_t, 3), template_betti_phases=[int(b) for b in betti_t], following_fraction=round(follow, 3),
               visited_phases=np.round(ph[::5], 3).tolist(), template_overlap=round(overlap, 3),
               template_visited_phases=np.round(tph_vis[::5], 3).tolist())
    out["results"][which] = rec
    print(f"{a.tag} {which:5s}: tracking gain along k1 {np.round(np.median(gain[:, 0]), 3)} (range {np.round(gain[:, 0].min(), 3)} to {np.round(gain[:, 0].max(), 3)}), along k2 "
          f"{np.round(np.median(gain[:, 1]), 3)} (range {np.round(gain[:, 1].min(), 3)} to {np.round(gain[:, 1].max(), 3)}); r.m.s. lag {rec['lag_rms_deg']} deg; "
          f"phase bins visited {occ:.2f} (input alone {occ_t:.2f}; overlap {overlap:.2f}); Betti {rec['betti_phases']} (phases), {rec['betti_activity']} (activity), input alone {rec['template_betti_phases']}; "
          f"following {follow:.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
json.dump(out, open(paths.out(f"open_drive2d_{a.tag}{a.out}.json"), "w"))
