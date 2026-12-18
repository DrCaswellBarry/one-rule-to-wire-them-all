"""settle_push.py: the states a learned network visits when settled from random starts and then pushed across the sheet in random
directions.

Serves Figure 2A, Figure S2, Table S4 and Methods, Sampling the attractor. The same protocol is used for every network and
assumes nothing about the pattern or the attractor. The push is the generic one of open_shift_sweep.py: every unit's presynaptic
activity is displaced by delta units in a fixed direction, c(x) = sum_d W(x, d) u(x + d - delta), which moves any pattern the
connectivity supports across the sheet; each start gets its own direction, drawn uniformly (seeded, the same for every network). Above
the pinning threshold (0.2 to 0.4 units for the learned torus, 0.4 to 0.8 for the learned ring; open_shift_sweep.py) the state then
propagates along its attractor, as activity would under a velocity input, and every interior (every second unit) is saved every --every
tau after a 100-tau transient. Other modes (--mode orthogonal, release) change the pushes; the paper's runs use random.
The connectivity is loaded and normalised as in open_test.py (loop gain 1.10, the run's beta, no adaptation or bias); the random
starts settle with open_test.py's protocol (120 tau, noise during the first 60).
Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights; not in this folder).
Outputs (OUT_DIR/fig2push): push_<tag>_<which>_d<delta>.npz (X float16 interiors at half resolution, ph, t, theta) and .json.
THE DEFAULT PUSH (--delta 0.8) IS NOT THE PAPER'S. Command that produced the stored records:
    python experiments/settle_push.py --tag L15hex_s21 --beta 1.2 --which W --n 100 --T 600.0 --delta 0.4 --every 5.0 --mode random
(bands: --tag L15bandR_s21 --beta 0.0; the other arguments are the defaults.)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as Fn
import opensheet as O

CACHE = paths.OPEN_CACHE; OUT = os.path.join(paths.OUT_DIR, "fig2push"); os.makedirs(OUT, exist_ok=True)
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--beta", type=float, required=True)
p.add_argument("--which", default="W", choices=["W", "Wbar", "K"])
p.add_argument("--n", type=int, default=100)
p.add_argument("--T", type=float, default=600.0)
p.add_argument("--delta", type=float, default=0.8)
p.add_argument("--every", type=float, default=5.0)
p.add_argument("--chunk", type=int, default=50)
p.add_argument("--seed", type=int, default=7101)
p.add_argument("--mode", default="random", choices=["random", "orthogonal", "release"],
               help="random: one direction per start; orthogonal: along x (either sign) for the first half, then along y (either sign); "
                    "release: cycles of a push in a new random direction (--tpush tau) then no input (--trel tau), saving only states at least "
                    "--rel0 tau after each release, so that the cloud holds the states the network keeps without input")
p.add_argument("--cycles", type=int, default=8)
p.add_argument("--tpush", type=float, default=60.0)
p.add_argument("--trel", type=float, default=60.0)
p.add_argument("--rel0", type=float, default=30.0)
a = p.parse_args()
t0 = time.time()
blob = torch.load(os.path.join(CACHE, f"open_{a.tag}.pt")); la = blob["args"]
S = O.Sheet(la["L"], la["M"], 0.0, 0.0, shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
N, dev, taper = S.N, O.DEV, S.taper
W = blob["W"].to(dev)
Wi = W[:, S.inner, S.inner].reshape(O.KW * O.KW, -1)
Wbar = Wi.mean(1).reshape(O.KW, O.KW).cpu().numpy().astype(np.float64); del Wi
Wbar = 0.5 * (Wbar + Wbar[::-1, ::-1])
big = np.zeros((512, 512)); big[:O.KW, :O.KW] = Wbar
peak = float(np.abs(np.fft.fft2(big)).max()); W.mul_(1.0 / peak)
Kbar = O.conv_kernel(S, Wbar / peak)
g, beta, dt = 1.10, a.beta, 0.2
n0 = 0.01 * np.sqrt(dt / 0.1)


def drive(U):
    if a.which == "W":
        return torch.cat([O.apply_local(W, U[i:i + a.chunk]) for i in range(0, U.shape[0], a.chunk)])
    if a.which == "K":
        return S.conv(U)
    return O.conv_with(S, Kbar, U)


def shifted(U, dys, dxs):
    """u(x - delta) for each state, by bilinear interpolation (zero beyond the sheet), as in open_shift_sweep.py (|delta| <= 1)."""
    Up = Fn.pad(U, (1, 1, 1, 1))
    out = torch.empty_like(U)
    for i in range(U.shape[0]):
        dy, dx = float(dys[i]), float(dxs[i])
        sy, sx = (1 if dy >= 0 else -1), (1 if dx >= 0 else -1)
        fy, fx = abs(dy), abs(dx)
        sl = lambda oy, ox: Up[i, 1 - oy:1 - oy + N, 1 - ox:1 - ox + N]
        out[i] = (1 - fy) * (1 - fx) * U[i] + fy * (1 - fx) * sl(sy, 0) + (1 - fy) * fx * sl(0, sx) + fy * fx * sl(sy, sx)
    return out


torch.manual_seed(a.seed)
U = 0.1 * torch.randn(a.n, N, N, device=dev) * taper
for s in range(int(round(120 / dt))):
    c = drive(U)
    U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
    if s * dt < 60:
        U = U + n0 * torch.randn_like(U) * taper
rng = np.random.default_rng(a.seed)
theta = rng.uniform(0, 2 * np.pi, a.n)
if a.mode == "orthogonal":                         # two legs at right angles: along x (sign drawn per start), then along y
    theta = np.where(rng.random(a.n) < 0.5, 0.0, np.pi); theta2 = np.where(rng.random(a.n) < 0.5, np.pi / 2, -np.pi / 2)
dys, dxs = a.delta * np.sin(theta), a.delta * np.cos(theta)
Xs, ts = [], []
every = int(round(a.every / dt)); nsteps = int(round((a.T + 100) / dt)); n_tr = int(round(100 / dt))
XP = []
if a.mode == "release":                            # push, release, record relaxed states; a new random direction every cycle
    nsteps = -1
    for cyc in range(a.cycles):
        th = rng.uniform(0, 2 * np.pi, a.n); dys, dxs = a.delta * np.sin(th), a.delta * np.cos(th)
        for s in range(int(round(a.tpush / dt))):
            if s * dt >= 20 - 1e-9 and s % every == 0:          # states during the push (after 20 tau), saved separately
                XP.append(U[:, S.interior, S.interior][:, ::2, ::2].cpu().numpy().astype(np.float16))
            c = drive(shifted(U, dys, dxs))
            U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
        for s in range(int(round(a.trel / dt)) + 1):
            if s * dt >= a.rel0 - 1e-9 and s % every == 0:
                Xs.append(U[:, S.interior, S.interior][:, ::2, ::2].cpu().numpy().astype(np.float16)); ts.append(cyc * 1000 + s * dt)
            c = drive(U)
            U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
        print(f"{a.tag} {a.which} push-release {a.delta}: cycle {cyc + 1}/{a.cycles} ({(time.time() - t0) / 60:.1f} min)", flush=True)
for s in range(nsteps + 1):
    if s >= n_tr and (s - n_tr) % every == 0:
        Xs.append(U[:, S.interior, S.interior][:, ::2, ::2].cpu().numpy().astype(np.float16)); ts.append((s - n_tr) * dt)
    if s == nsteps:
        break
    if a.mode == "orthogonal" and s == n_tr + (nsteps - n_tr) // 2:
        dys, dxs = a.delta * np.sin(theta2), a.delta * np.cos(theta2)
    c = drive(shifted(U, dys, dxs))
    U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
    if s % max(1, nsteps // 5) == 0:
        print(f"{a.tag} {a.which} push {a.delta}: {100 * s // nsteps}% ({(time.time() - t0) / 60:.1f} min)", flush=True)
X = np.stack(Xs, 1)                                   # (n, frames, 70, 70)
n_, f_ = X.shape[:2]
flat = X.reshape(n_ * f_, X.shape[2], X.shape[3]).astype(np.float64)
m = flat.shape[-1]; P = np.zeros((4 * m, 4 * m))
for x in X[:, 0].astype(np.float64):
    P += np.abs(np.fft.fft2((x - x.mean()) * O.hann2(m), s=(4 * m, 4 * m))) ** 2
fy = np.fft.fftfreq(4 * m)[:, None] * np.ones((1, 4 * m)); fx = np.fft.fftfreq(4 * m)[None, :] * np.ones((4 * m, 1))
lam2 = O.LAM / 2.0
ring = np.abs(np.hypot(fy, fx) - 1 / lam2) < 0.3 / lam2
Q = np.where(ring & ((fy > 0) | (fy == 0) & (fx > 0)), P, 0.0); ks = []
for _ in range(3):
    i = np.unravel_index(np.argmax(Q), Q.shape); k = np.array([fy[i], fx[i]]); ks.append(k)
    Q = np.where((np.hypot(fy - k[0], fx - k[1]) < 0.35 / lam2) | (np.hypot(fy + k[0], fx + k[1]) < 0.35 / lam2), 0.0, Q)
hexg = beta > 0
ph = O.phases(flat, ks[:2] if hexg else ks[:1])
if hexg:
    h, _, _ = np.histogram2d(ph[:, 0], ph[:, 1], bins=24, range=[[-np.pi, np.pi], [-np.pi, np.pi]])
else:
    h, _ = np.histogram(ph[:, 0], bins=24, range=(-np.pi, np.pi))
ringshare = []
for x in flat[:: max(1, len(flat) // 200)]:
    Px = np.abs(np.fft.fft2((x - x.mean()) * O.hann2(m), s=(4 * m, 4 * m))) ** 2
    ringshare.append(float(Px[ring].sum() / (Px.sum() + 1e-12)))
rec = dict(tag=a.tag, which=a.which, mode=a.mode, beta=beta, n=a.n, T=a.T, delta=a.delta, every=a.every, n_states=int(len(flat)),
           coverage=round(float((h > 0).mean()), 4), ring_power_share_median=round(float(np.median(ringshare)), 3),
           minutes=round((time.time() - t0) / 60, 1))
base = os.path.join(OUT, f"push_{a.tag}_{a.which}_d{a.delta:g}" + {"orthogonal": "_orth", "release": "_rel", "random": ""}[a.mode])
np.savez_compressed(base + ".npz", X=flat.astype(np.float16), ph=ph.astype(np.float32), t=np.tile(np.array(ts), n_),
                    theta=np.repeat(theta, f_).astype(np.float32))
json.dump(rec, open(base + ".json", "w"), indent=1)
if XP:                                             # release mode: the states during the pushes, as a second cloud (same starts and directions)
    XPf = np.stack(XP, 1); XPf = XPf.reshape(XPf.shape[0] * XPf.shape[1], XPf.shape[2], XPf.shape[3])
    php = O.phases(XPf.astype(np.float64), ks[:2] if hexg else ks[:1])
    if hexg:
        hp, _, _ = np.histogram2d(php[:, 0], php[:, 1], bins=24, range=[[-np.pi, np.pi], [-np.pi, np.pi]])
    else:
        hp, _ = np.histogram(php[:, 0], bins=24, range=(-np.pi, np.pi))
    np.savez_compressed(base + "push.npz", X=XPf, ph=php.astype(np.float32), t=np.zeros(len(XPf)))
    json.dump(dict(rec, mode="release_during_push", n_states=int(len(XPf)), coverage=round(float((hp > 0).mean()), 4)), open(base + "push.json", "w"), indent=1)
print(json.dumps(rec), flush=True)
