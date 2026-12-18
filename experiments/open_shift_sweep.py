"""open_shift_sweep.py: how strong must a velocity-like push be to move a learned attractor?

Serves a supplementary control on the push test (Methods, Sampling the attractor; the records are data/records/open_shift_sweep_*.json).
Any position-specific structure, however small, gives a continuous attractor a pinning barrier, so a push below some threshold leaves
the pattern in place and a push above it moves it. For a learned connectivity (open_learn.py) and its translation average W_bar,
normalised and tested as in open_test.py (loop gain 1.10, the run's beta, the sheet's edge, no adaptation or bias), every unit's
presynaptic activity is displaced by delta units in one of four directions, c(x) = sum_d W(x, d) u(x + d - delta) (bilinear
interpolation, zero beyond the sheet), for 300 tau from 16 settled states, and the pattern's speed is measured from phase correlation
of interior snapshots every 20 tau after the first 100 tau. Reported, for each delta: the median speed of W and of W_bar, and their
ratio.
Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights; not in this folder).
Outputs: open_shift_sweep_<tag>.json in OUT_DIR, and text on standard output.
Command (the stored records are for L15bandR_s21, L15hex_s21 and dband_ft_s1, with the six deltas below, so the default --deltas,
which stops at 0.4, is NOT what was run; the number of starts, --n, is not stored in the records, and 16 is the default):
    python experiments/open_shift_sweep.py --tag L15hex_s21 --deltas 0.05,0.1,0.2,0.4,0.8,1.6
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as Fn
import opensheet as O

CACHE = paths.OPEN_CACHE
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--deltas", default="0.05,0.1,0.2,0.4")
p.add_argument("--n", type=int, default=16)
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
g, dt = 1.10, 0.2


def drive(U, which):
    return O.apply_local(W, U) if which == "W" else O.conv_with(S, Kbar, U)


def settle(which, n, seed=7001):
    torch.manual_seed(seed)
    U = 0.1 * torch.randn(n, N, N, device=dev) * taper
    for s in range(int(round(120 / dt))):
        c = drive(U, which)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
        if s * dt < 60:
            U = U + 0.01 * math.sqrt(dt / 0.1) * torch.randn_like(U) * taper
    return U


def shifted(U, dys, dxs):
    n = U.shape[0]
    Up = Fn.pad(U, (1, 1, 1, 1))
    out = torch.empty_like(U)
    for i in range(n):
        dy, dx = float(dys[i]), float(dxs[i])
        sy, sx = (1 if dy >= 0 else -1), (1 if dx >= 0 else -1)
        fy, fx = abs(dy), abs(dx)
        sl = lambda oy, ox: Up[i, 1 - oy:1 - oy + N, 1 - ox:1 - ox + N]
        out[i] = (1 - fy) * (1 - fx) * U[i] + fy * (1 - fx) * sl(sy, 0) + (1 - fy) * fx * sl(0, sx) + fy * fx * sl(sy, sx)
    return out


def speed(which, U0, delta):
    n = U0.shape[0]
    dirs = np.array([0.0, 45.0, 90.0, 135.0])[np.arange(n) % 4]
    dys, dxs = delta * np.sin(np.radians(dirs)), delta * np.cos(np.radians(dirs))
    U = U0.clone()
    snaps = []
    for s in range(int(round(300 / dt))):
        c = drive(shifted(U, dys, dxs), which)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
        t = (s + 1) * dt
        if t >= 100 - 1e-9 and abs(t / 20 - round(t / 20)) < 1e-6:
            snaps.append(U[:, S.interior, S.interior].cpu().numpy().astype(np.float64))
    disp = np.zeros((n, 2))
    for x0, x1 in zip(snaps[:-1], snaps[1:]):
        disp += np.array([O.shift(x0[i], x1[i]) for i in range(n)])
    v = np.hypot(disp[:, 0], disp[:, 1]) / 200.0
    return float(np.median(v)), np.round(v, 5).tolist()


out = dict(tag=a.tag, learn_args=la, deltas=[], W={}, Wbar={})
Us = {w: settle(w, a.n) for w in ("Wbar", "W")}
for delta in [float(x) for x in a.deltas.split(",")]:
    vb, _ = speed("Wbar", Us["Wbar"], delta)
    vw, per = speed("W", Us["W"], delta)
    out["deltas"].append(delta); out["Wbar"][str(delta)] = vb; out["W"][str(delta)] = vw
    print(f"{a.tag}: push {delta}: speed W_bar {vb:.5f}, W {vw:.5f} units per tau (ratio {vw / max(vb, 1e-9):.3f}) ({(time.time() - t0) / 60:.1f} min)", flush=True)
json.dump(out, open(paths.out(f"open_shift_sweep_{a.tag}.json"), "w"))
