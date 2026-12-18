"""open_test.py: test a connectivity learned on the open sheet (open_learn.py) as an attractor, on the same open sheet.

Serves Tables S1 and S4, Figures S3 and S5 and Methods, Tests of the learned connectivity (and Learning rule control). The learned
local connectivity W(x, d) (49 x 49 window) and its translation average W_bar(d) (mean over the inner units, whose whole window lies
in the untapered interior; the ideal connectivity) are divided by one scalar, W_bar's continuous spectral peak, so that W_bar has unit
gain at the pattern's wavevectors as the anatomical coupling had. Each then replaces the coupling of the sheet, with no adaptation and
no bias, at loop gain 1.10 and the learning run's response asymmetry; the taper is kept. W acts unit by unit (each unit its own learned
weights); W_bar acts by convolution.

Settle protocol: n starts from 0.1 N(0, 1) times the taper; 60 tau with noise (0.01 per unit per 0.1 tau, scaled to the time step),
then 60 tau without; dt 0.2. Analysis of the settled interiors (200 x 200): pattern class; the lattice wavevectors from the mean
windowed power spectrum; each state's phases at them; coverage of the phase torus (24 x 24 bins; 24 bins along the wavevector for
bands) against the expectation for uniform sampling; distinct states (correlation below 0.999 and 0.99); topology of the settled-state
cloud (manifold.measure_topology). Drag protocol: from the first n_drag settled states, an input eps times the s.d. of the recurrent
drive, a plane wave along k1 moving one wavelength per 40 tau for three wavelengths, then released for 50 tau without input or noise:
tracking gain (phase advance of the state over the input's) and drift after release (in wavelengths; two-dimensional for a lattice,
along k1 for bands).

THE PUSH MEASURE HERE IS THE OLDER ONE (`shift_test`, the entries W_shift and Wbar_shift of the record). It is superseded by
analysis/push_remeasure.py, whose speeds the paper reports; the older measure is kept because analysis/s20_analysis.py reads it.

Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights; not in this folder).
Outputs: open_<tag>.json and .log in OUT_DIR; the settled states (open_test_<tag>_settled.npz) in OPEN_CACHE. With --shift_only
only the older push measure is run, from those settled states, and open_test_<tag>_shift.json is written.
Command that produced the stored records (--beta is required: 1.2 for lattices, 0.0 for bands; every other default is the setting
used, except --starts 128 for oband_ft_s1 and ohex_f_s1):
    python experiments/open_test.py --tag L15bandR_s26 --beta 0.0 --g 1.1 --starts 400 --drag 24 --eps 0.2 --dt 0.2 --seed 2001 --chunk 128
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, os, time
import numpy as np
import torch
import opensheet as O
import manifold as MF
from ripser import ripser

CACHE = paths.OPEN_CACHE
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--beta", type=float, required=True)
p.add_argument("--g", type=float, default=1.10)
p.add_argument("--starts", type=int, default=400)
p.add_argument("--drag", type=int, default=24)
p.add_argument("--eps", type=float, default=0.2)
p.add_argument("--dt", type=float, default=0.2)
p.add_argument("--seed", type=int, default=2001)
p.add_argument("--chunk", type=int, default=128)
p.add_argument("--shift_only", action="store_true", help="only the shift-drive test, from the cached settled states")
a = p.parse_args()
lines = []


def log(x):
    print(x, flush=True)
    lines.append(x)


blob = torch.load(os.path.join(CACHE, f"open_{a.tag}.pt"))
la = blob["args"]
S = O.Sheet(la["L"], la["M"], 0.0, 0.0, shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
N, dev = S.N, O.DEV
W = blob["W"].to(dev)
Wi = W[:, S.inner, S.inner].reshape(O.KW * O.KW, -1)
Wbar_raw = Wi.mean(1).reshape(O.KW, O.KW).cpu().numpy().astype(np.float64)
Wbar = 0.5 * (Wbar_raw + Wbar_raw[::-1, ::-1])          # the ideal is symmetric: averaging over a finite region of a sheet whose
odd_share = float(np.linalg.norm(Wbar_raw - Wbar) / np.linalg.norm(Wbar_raw))   # a connectivity that drifts slightly leaves an odd part, which acts as a directional bias
q = float((((Wi - Wi.mean(1, keepdim=True)) ** 2).sum() / (Wi ** 2).sum()).item())
del Wi
big = np.zeros((512, 512))
big[:O.KW, :O.KW] = Wbar
peak = float(np.abs(np.fft.fft2(big)).max())
W.mul_(1.0 / peak)
Wbar = Wbar / peak
Kbar = O.conv_kernel(S, Wbar)
log(f"open_test {a.tag}: learned on {la['L']} x {la['L']} + taper {la['M']} (beta {la['beta']}, m {la['m']}, bias {la['tilt']} at {la['angle']} deg, "
    f"tau_w {la['tauw']}, T {la['T']}, seed {la['seed']}); q over the inner units {q:.3e}; W_bar spectral peak {peak:.4g}; odd part of the raw translation average {odd_share:.4f} (removed: the ideal is symmetrised); test gain {a.g}, beta {a.beta}, "
    f"dt {a.dt}, {a.starts} starts, drag {a.drag} starts at eps {a.eps}")
torch.manual_seed(a.seed)
taper = S.taper
g, beta, dt = a.g, a.beta, a.dt
noise = 0.01 * np.sqrt(dt / 0.1)


def drive(U, which):
    if which == "W":
        return torch.cat([O.apply_local(W, U[i:i + a.chunk]) for i in range(0, U.shape[0], a.chunk)])
    return O.conv_with(S, Kbar, U)


def settle(which, n):
    U = 0.1 * torch.randn(n, N, N, device=dev) * taper
    for s in range(int(round(120 / dt))):
        c = drive(U, which)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
        if s * dt < 60:
            U = U + noise * torch.randn(n, N, N, device=dev) * taper
    return U


def distinct(X, thr):
    Z = X - X.mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    keep = []
    for i in range(len(Z)):
        if not keep or np.max(Z[keep] @ Z[i]) < thr:
            keep.append(i)
    return len(keep)


def analyse(U, label):
    X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    cls = [O.pattern_class(x)[0] for x in X]
    counts = {c: cls.count(c) for c in sorted(set(cls))}
    n = X.shape[-1]
    Pm = np.zeros((4 * n, 4 * n))
    for x in X:
        Pm += np.abs(np.fft.fft2((x - x.mean()) * O.hann2(n), s=(4 * n, 4 * n))) ** 2
    fy = np.fft.fftfreq(4 * n)[:, None] * np.ones((1, 4 * n))
    fx = np.fft.fftfreq(4 * n)[None, :] * np.ones((4 * n, 1))
    ring = np.abs(np.hypot(fy, fx) - 1 / O.LAM) < 0.3 / O.LAM
    P = np.where(ring & ((fy > 0) | (fy == 0) & (fx > 0)), Pm, 0.0)
    ks = []
    for _ in range(3):
        i = np.unravel_index(np.argmax(P), P.shape)
        k = np.array([fy[i], fx[i]])
        ks.append(k)
        P = np.where((np.hypot(fy - k[0], fx - k[1]) < 0.35 / O.LAM) | (np.hypot(fy + k[0], fx + k[1]) < 0.35 / O.LAM), 0.0, P)
    hex_ = beta > 0
    ph = O.phases(X, ks[:2] if hex_ else ks[:1])
    if hex_:
        h, _, _ = np.histogram2d(ph[:, 0], ph[:, 1], bins=24, range=[[-np.pi, np.pi], [-np.pi, np.pi]])
        nb = 576
    else:
        h, _ = np.histogram(ph[:, 0], bins=24, range=(-np.pi, np.pi))
        nb = 24
    occ = float((h > 0).mean())
    unif = float(1 - (1 - 1 / nb) ** len(X))
    flat = X.reshape(len(X), -1)
    betti, info = MF.measure_topology(flat, n_pca=6)
    emb = np.concatenate([np.cos(ph), np.sin(ph)], 1)               # the states' measured phases, embedded on a flat torus (or circle)
    betti_phase = MF._betti_from_diagram(ripser(emb, maxdim=2)["dgms"])
    rec = dict(label=label, n=len(X), classes=counts, wavevectors=[[round(float(v), 5) for v in k] for k in ks],
               coverage=round(occ, 4), coverage_uniform=round(unif, 4), coverage_ratio=round(occ / unif, 3),
               distinct_0999=distinct(flat, 0.999), distinct_099=distinct(flat, 0.99), betti=[int(b) for b in betti],
               betti_phase=[int(b) for b in betti_phase],
               participation_ratio=info["participation_ratio"], phases=np.round(ph, 4).tolist(), sd=round(float(X.std()), 3))
    log(f"  {label:12s} settled: classes {counts}; coverage {occ:.3f} against {unif:.3f} for uniform sampling ({occ / unif:.2f}); distinct "
        f"{rec['distinct_0999']} (r < 0.999), {rec['distinct_099']} (r < 0.99); Betti {rec['betti']} (activity), {rec['betti_phase']} (phases); participation ratio {info['participation_ratio']}")
    return rec, ks


def drag(which, U0, ks, label):
    n = U0.shape[0]
    hex_ = beta > 0
    yy, xx = np.mgrid[0:N, 0:N]
    k1 = ks[0]
    arg = torch.tensor(2 * np.pi * (k1[0] * (yy - S.interior.start) + k1[1] * (xx - S.interior.start)), dtype=torch.float32, device=dev)
    U = U0.clone()
    X0 = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    ph0 = O.phases(X0, ks[:2] if hex_ else ks[:1])
    c0 = drive(U, which)
    sdc = c0[:, S.interior, S.interior].std(dim=(1, 2)).reshape(n, 1, 1)
    psi0 = torch.tensor(-ph0[:, 0], dtype=torch.float32, device=dev).reshape(n, 1, 1)
    Td, nper, Trel = 40.0, 3, 50.0
    track = []
    steps_d = int(round(Td * nper / dt))
    for s in range(steps_d + int(round(Trel / dt))):
        t = s * dt
        c = drive(U, which)
        inp = 0.0
        if s < steps_d:
            inp = a.eps * sdc * torch.cos(arg[None] - psi0 - 2 * np.pi * t / Td)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c + inp))
        if s % int(round(1.0 / dt)) == 0 or s == steps_d - 1:
            track.append((t, O.phases(U[:, S.interior, S.interior].cpu().numpy().astype(np.float64), ks[:2] if hex_ else ks[:1])))
    t_arr = np.array([t for t, _ in track])
    P = np.unwrap(np.stack([p for _, p in track], 0), axis=0)          # (T, n, m)
    i_rel = int(np.argmin(np.abs(t_arr - (Td * nper - dt))))
    gain = -(P[i_rel, :, 0] - P[0, :, 0]) / (2 * np.pi * nper)
    dP = (P[-1] - P[i_rel]) / (2 * np.pi)
    drift = np.hypot(dP[:, 0], dP[:, 1]) if hex_ else np.abs(dP[:, 0])
    rec = dict(label=label, n=n, tracking_gain_median=round(float(np.median(gain)), 4), tracking_gain_range=[round(float(gain.min()), 4), round(float(gain.max()), 4)],
               drift_mean=round(float(drift.mean()), 4), drift_max=round(float(drift.max()), 4), drift_per_start=np.round(drift, 4).tolist(),
               gain_per_start=np.round(gain, 4).tolist())
    log(f"  {label:12s} drag: tracking gain median {rec['tracking_gain_median']} (range {rec['tracking_gain_range']}); drift after release mean "
        f"{rec['drift_mean']}, max {rec['drift_max']} wavelengths")
    return rec


def shift_test(which, U0, label, delta=0.05, T=300.0, t_skip=100.0, every=20.0):
    """The older push measure, superseded by analysis/push_remeasure.py, which gives the push speeds reported in the paper.
    Velocity-style drive: the presynaptic activity is displaced by delta (units) in one of four directions (0, 45, 90, 135
    deg; a quarter of the states each), c = sum_d W(x, d) u(x + d - delta), which is how a velocity input moves the pattern of
    a continuous attractor whatever its local shape. The pattern's displacement is summed from phase correlation of interior
    snapshots every 20 tau between t_skip and T; speed in units per tau, and the angle between the motion and the push."""
    n = U0.shape[0]
    dirs = np.array([0.0, 45.0, 90.0, 135.0])[np.arange(n) % 4]
    U = U0.clone()
    dys = torch.tensor(delta * np.sin(np.radians(dirs)), dtype=torch.float32, device=dev).reshape(n, 1, 1)
    dxs = torch.tensor(delta * np.cos(np.radians(dirs)), dtype=torch.float32, device=dev).reshape(n, 1, 1)
    def shifted(U):
        Up = torch.nn.functional.pad(U, (1, 1, 1, 1))
        sy, sx = torch.sign(dys), torch.sign(dxs)
        fy, fx = dys.abs(), dxs.abs()
        def sl(oy, ox):
            return torch.stack([Up[i, 1 - int(oy[i]):1 - int(oy[i]) + N, 1 - int(ox[i]):1 - int(ox[i]) + N] for i in range(n)])
        syi, sxi = sy.reshape(-1).cpu().numpy(), sx.reshape(-1).cpu().numpy()
        z = np.zeros(n)
        return (1 - fy) * (1 - fx) * U + fy * (1 - fx) * sl(syi, z) + (1 - fy) * fx * sl(z, sxi) + fy * fx * sl(syi, sxi)
    snaps = []
    for s in range(int(round(T / dt))):
        c = drive(shifted(U), which)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
        t = (s + 1) * dt
        if t >= t_skip - 1e-9 and abs(t / every - round(t / every)) < 1e-6:
            snaps.append(U[:, S.interior, S.interior].cpu().numpy().astype(np.float64))
    disp = np.zeros((n, 2))
    for a_, b_ in zip(snaps[:-1], snaps[1:]):
        disp += np.array([O.shift(a_[i], b_[i]) for i in range(n)])
    v = disp / (T - t_skip)
    speed = np.hypot(v[:, 0], v[:, 1])
    ang = np.degrees(np.arctan2(v[:, 0], v[:, 1]))
    err = np.abs(((ang - dirs) + 180.0) % 360.0 - 180.0)
    rec = dict(label=label, delta=delta, n=n, speed_median=round(float(np.median(speed)), 5), speed_range=[round(float(speed.min()), 5), round(float(speed.max()), 5)],
               speed_by_direction={f"{int(d)}": round(float(np.median(speed[dirs == d])), 5) for d in (0, 45, 90, 135)},
               angle_error_median=round(float(np.median(err)), 2), speed_per_start=np.round(speed, 5).tolist())
    log(f"  {label:12s} shift-drive, older push measure (delta {delta}): speed median {rec['speed_median']} units per tau (range {rec['speed_range']}; by push direction "
        f"{rec['speed_by_direction']}); angle between motion and push, median {rec['angle_error_median']} deg")
    return rec


t0 = time.time()
if a.shift_only:
    z = np.load(os.path.join(CACHE, f"open_test_{a.tag}_settled.npz"))
    def embed(X):
        U = torch.zeros(X.shape[0], N, N, device=dev)
        U[:, S.interior, S.interior] = torch.tensor(X.astype(np.float32), device=dev)
        return U
    Ub, Uw = embed(z["Wbar"][:16]), embed(z["W"][:16])
    for _ in range(int(round(60 / dt))):                 # re-settle the embedded states briefly (the margin was not stored)
        Ub = Ub + dt * (-Ub + taper * torch.tanh(g * drive(Ub, "Wbar") + beta * drive(Ub, "Wbar") ** 2))
        Uw = Uw + dt * (-Uw + taper * torch.tanh(g * drive(Uw, "W") + beta * drive(Uw, "W") ** 2))
    o = dict(tag=a.tag, Wbar_shift=shift_test("Wbar", Ub, "W_bar (ideal)"), W_shift=shift_test("W", Uw, "W (learned)"))
    json.dump(o, open(paths.out(f"open_test_{a.tag}_shift.json"), "w"))
    raise SystemExit
out = dict(tag=a.tag, learn_args=la, q_inner=q, wbar_peak=peak, wbar_odd_share=odd_share, args=vars(a))
Ub = settle("Wbar", a.starts)
out["Wbar_settle"], ks_b = analyse(Ub, "W_bar (ideal)")
log(f"    ({(time.time() - t0) / 60:.1f} min)")
Uw = settle("W", a.starts)
out["W_settle"], ks_w = analyse(Uw, "W (learned)")
np.savez_compressed(os.path.join(CACHE, f"open_test_{a.tag}_settled.npz"), W=Uw[:, S.interior, S.interior].cpu().numpy().astype(np.float16),
                    Wbar=Ub[:, S.interior, S.interior].cpu().numpy().astype(np.float16), ks_w=np.array(ks_w), ks_b=np.array(ks_b))
log(f"    ({(time.time() - t0) / 60:.1f} min)")
out["Wbar_drag"] = drag("Wbar", Ub[:a.drag], ks_b, "W_bar (ideal)")
out["W_drag"] = drag("W", Uw[:a.drag], ks_w, "W (learned)")
out["Wbar_shift"] = shift_test("Wbar", Ub[:16], "W_bar (ideal)")
out["W_shift"] = shift_test("W", Uw[:16], "W (learned)")
log(f"  learned/ideal shift-drive speed {out['W_shift']['speed_median'] / max(out['Wbar_shift']['speed_median'], 1e-9):.3f}")
out["wall_min"] = round((time.time() - t0) / 60, 1)
log(f"  done in {out['wall_min']} min")
json.dump(out, open(paths.out(f"open_test_{a.tag}.json"), "w"))
open(paths.out(f"open_test_{a.tag}.log"), "w").write("\n".join(lines) + "\n")
