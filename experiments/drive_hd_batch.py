"""drive_hd_batch.py: head direction firing of a ring learned from bands, driven by a simulated head turning.

Serves Figure 2E (head direction cells as polar plots beside their spatial maps) and Methods, Firing maps. The connectivity is loaded
and normalised as in open_test.py (loop gain 1.10, the run's beta, no adaptation or bias). The push of settle_push.py is applied across
the stripes, along the wavevector k of the settled bands, with a signed size proportional to the animal's angular head velocity,
delta(t) = omega(t) / |k| (k in radians per unit), so that a freely moving pattern shifts by one wavelength, a full turn of the ring,
per full turn of the head. Head direction follows an Ornstein-Uhlenbeck angular velocity (s.d. --sw rad per tau, correlation time --tw
tau). The animal's position follows the random walk of drive_pushmap_batch.py at 0.4 units per tau, independent of head direction.
Every tau the activity of nine cells, the head direction, the position and the phase of the bands are recorded. Each sample of the
batch is one session; --sws sets the angular-velocity s.d. of successive groups of --seeds sessions.
Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights; not in this folder).
Outputs: pushmapB/hdB_<tag>.npz in OUT_DIR (per session: sw, head direction H, position X, activity A of 9 cells, band phase, tracking
gain), and text on standard output.
Command that produced the stored record (the defaults happen to be the paper's here):
    python experiments/drive_hd_batch.py --tag L15bandR_s21 --sws 0.06,0.1,0.15,0.2 --seeds 4 --tw 20 --T 20000 --seed 9101
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, math, os, time
import numpy as np
import torch
import torch.nn.functional as Fn
import opensheet as O

CACHE = paths.OPEN_CACHE
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--sws", default="0.06,0.1,0.15,0.2")
p.add_argument("--seeds", type=int, default=4)
p.add_argument("--tw", type=float, default=20.0)
p.add_argument("--T", type=float, default=20000.0)
p.add_argument("--speed", type=float, default=0.4)
p.add_argument("--turn", type=float, default=0.05)
p.add_argument("--arena", type=float, default=4.0)
p.add_argument("--dt", type=float, default=0.2)
p.add_argument("--seed", type=int, default=9101)
a = p.parse_args()
t0 = time.time()
blob = torch.load(os.path.join(CACHE, f"open_{a.tag}.pt"))
la = blob["args"]; beta = la["beta"]
S = O.Sheet(la["L"], la["M"], 0.0, 0.0, shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
N, dev, taper = S.N, O.DEV, S.taper
W = blob["W"].to(dev)
Wi = W[:, S.inner, S.inner].reshape(O.KW * O.KW, -1)
Wbar = Wi.mean(1).reshape(O.KW, O.KW).cpu().numpy().astype(np.float64); del Wi
Wbar = 0.5 * (Wbar + Wbar[::-1, ::-1])
big = np.zeros((512, 512)); big[:O.KW, :O.KW] = Wbar
W.mul_(1.0 / float(np.abs(np.fft.fft2(big)).max()))
g, dt = 1.10, a.dt
SW = np.repeat([float(x) for x in a.sws.split(",")], a.seeds); B = len(SW)


def shifted(U, dy, dx):
    """u(x - delta) for every sample of the batch (dy, dx: tensors of length B, units), bilinear, zero beyond the sheet."""
    th = torch.zeros(len(dy), 2, 3, device=U.device, dtype=U.dtype)
    th[:, 0, 0] = 1.0; th[:, 1, 1] = 1.0
    th[:, 0, 2] = -2.0 * dx / N; th[:, 1, 2] = -2.0 * dy / N
    grid = Fn.affine_grid(th, (len(dy), 1, N, N), align_corners=False)
    return Fn.grid_sample(U[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]


# settle every session from its own noise
torch.manual_seed(a.seed)
U = 0.1 * torch.randn(B, N, N, device=dev) * taper
for s in range(int(round(120 / dt))):
    c = O.apply_local(W, U)
    U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
    if s * dt < 60:
        U = U + 0.01 * math.sqrt(dt / 0.1) * torch.randn_like(U) * taper

# the wavevector of each settled band pattern (strongest spectral peak near the critical ring)
I0 = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64); n = I0.shape[-1]
hw = np.outer(np.hanning(n), np.hanning(n)); NF = 512
f = np.fft.fftfreq(NF); FY, FX = np.meshgrid(f, f, indexing="ij"); FR = np.hypot(FY, FX)
K = np.zeros((B, 2))
for b in range(B):
    P = np.abs(np.fft.fft2((I0[b] - I0[b].mean()) * hw, s=(NF, NF))) ** 2
    P[(FR < 0.5 / O.LAM) | (FR > 1.5 / O.LAM)] = 0; P[FY < 0] = 0; P[(FY == 0) & (FX < 0)] = 0
    iy, ix = np.unravel_index(np.argmax(P), P.shape)
    K[b] = (FY[iy, ix], FX[iy, ix])
KR = 2 * np.pi * K                                       # radians per unit
khat = KR / np.linalg.norm(KR, axis=1, keepdims=True); kmag = np.linalg.norm(KR, axis=1)

# head direction (OU angular velocity) and position (random walk), drawn first; the push across the stripes follows omega
L = a.arena * O.LAM
nsteps = int(round(a.T / dt)); every = int(round(1.0 / dt))
rng = np.random.default_rng(a.seed)
H = rng.uniform(0, 2 * np.pi, B); om = np.zeros(B)
th = rng.uniform(0, 2 * np.pi, B); X = np.full((B, 2), L / 2)
DY = np.zeros((nsteps, B), np.float32); DX = np.zeros((nsteps, B), np.float32); RX, RH = [], []
for s in range(nsteps):
    d = om / kmag                                        # units per tau, signed, across the stripes
    DY[s] = d * khat[:, 0]; DX[s] = d * khat[:, 1]
    om = om - dt * om / a.tw + SW * math.sqrt(2 * dt / a.tw) * rng.standard_normal(B)
    H = H + dt * om
    th = th + a.turn * math.sqrt(dt) * rng.standard_normal(B)
    X = X + dt * a.speed * np.stack([np.sin(th), np.cos(th)], 1)
    for dd in range(2):
        lo = X[:, dd] < 0; X[lo, dd] = -X[lo, dd]; th[lo] = -th[lo] if dd == 0 else math.pi - th[lo]
        hi = X[:, dd] > L; X[hi, dd] = 2 * L - X[hi, dd]; th[hi] = -th[hi] if dd == 0 else math.pi - th[hi]
    if s % every == 0:
        RX.append(X.copy()); RH.append(H.copy())
RX = np.array(RX); RH = np.array(RH)
DYt = torch.tensor(DY, device=dev); DXt = torch.tensor(DX, device=dev)

yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
arg = KR[:, 0, None, None] * yy + KR[:, 1, None, None] * xx
Ct = torch.tensor((np.cos(arg) * hw).reshape(B, -1), device=dev, dtype=torch.float32)
St = torch.tensor((np.sin(arg) * hw).reshape(B, -1), device=dev, dtype=torch.float32)
c0 = N // 2; cy = torch.tensor([c0 + dy for dy in (-7, 0, 7) for dx in (-7, 0, 7)], device=dev)
cx = torch.tensor([c0 + dx for dy in (-7, 0, 7) for dx in (-7, 0, 7)], device=dev)
nrec = len(RX)
A = torch.zeros(nrec, B, 9, device=dev); PH = torch.zeros(nrec, B, 2, device=dev)
r = 0
for s in range(nsteps):
    if s % every == 0:
        A[r] = U[:, cy, cx]
        v = U[:, S.interior, S.interior].reshape(B, -1)
        PH[r, :, 0] = (v * Ct).sum(-1); PH[r, :, 1] = -(v * St).sum(-1)
        r += 1
    c = O.apply_local(W, shifted(U, DYt[s], DXt[s]))
    U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
    if s % (nsteps // 10) == 0:
        print(f"{a.tag}: {100 * s // nsteps}% ({(time.time() - t0) / 60:.1f} min)", flush=True)
A = A.cpu().numpy(); PH = PH.cpu().numpy()
phi = np.unwrap(np.arctan2(PH[..., 1], PH[..., 0]), axis=0)          # (records, B)
gain = np.zeros(B)
for b in range(B):                                                    # phase change per head turn over 10-tau increments (sign free)
    dH = RH[10:, b] - RH[:-10, b]; dP = phi[10:, b] - phi[:-10, b]
    gain[b] = float(np.dot(dH, dP) / np.dot(dH, dH))
np.savez_compressed(paths.out("pushmapB", f"hdB_{a.tag}.npz"), sw=SW, H=RH.astype(np.float32), X=RX.astype(np.float32), A=A.astype(np.float16), phi=phi.astype(np.float32),
                    k=K, gain=gain, arena=a.arena, lam=O.LAM, beta=beta, T=a.T, tw=a.tw, seed=a.seed)
print(f"wrote hdB_{a.tag}.npz ({(time.time() - t0) / 60:.1f} min)", flush=True)
for w in sorted(set(SW)):
    print(f"  angular velocity s.d. {w}: phase per head turn {np.round(gain[SW == w], 3).tolist()} (+-1 = the ring follows the head)", flush=True)
