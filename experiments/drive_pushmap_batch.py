"""drive_pushmap_batch.py: push-driven firing maps for one learned network, 16 paths at once.

Serves Figure 2E and Methods, Firing maps. The connectivity is normalised as in open_test.py (loop gain 1.10, the run's beta, no
adaptation or bias) and the presynaptic activity is displaced by |delta| units along the animal's current direction of motion. Every
path is its own sample of the batch (the local kernel always computes blocks of 16), so that several push strengths and seeds cost one
run. The animal's speed equals the push, |delta| units per tau, the speed at which a push carries a pattern held by the translation
average (Methods, Sampling the attractor), so that a pattern that follows freely gives a grid of spacing lambda. The displacement of the
pattern is read every tau from the phases of its waves over the Hann-windowed interior (k_j . d = -dphi_j, sub-unit), so that the gain
with which the pattern follows the path is measured along both axes. The path is a correlated random walk (direction diffusing at
--turn rad per sqrt(tau)) in a square arena --arena wavelengths across, reflecting at the walls; it does not depend on the dynamics
and is drawn first.
Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights; not in this folder).
Outputs: pushmapB/pushmapB_<tag>.npz in OUT_DIR (per path: delta, X, A of 9 cells, pattern displacement P, wavevectors k, gain
matrix G), and text on standard output.
Command that produced the stored record (the default --T of 16,000 is NOT the paper's setting):
    python experiments/drive_pushmap_batch.py --tag L15hex_s21 --T 20000 --deltas 0.4,0.5,0.6,0.8 --seeds 4 --turn 0.05 --arena 4 --seed 9001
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
p.add_argument("--deltas", default="0.4,0.5,0.6,0.8")
p.add_argument("--seeds", type=int, default=4)
p.add_argument("--T", type=float, default=16000.0)
p.add_argument("--turn", type=float, default=0.05)
p.add_argument("--arena", type=float, default=4.0)
p.add_argument("--dt", type=float, default=0.2)
p.add_argument("--seed", type=int, default=9001)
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
D = np.repeat([float(x) for x in a.deltas.split(",")], a.seeds); B = len(D)


def shifted(U, dy, dx):
    """u(x - delta) for every sample of the batch (dy, dx: tensors of length B, units), bilinear, zero beyond the sheet."""
    th = torch.zeros(len(dy), 2, 3, device=U.device, dtype=U.dtype)
    th[:, 0, 0] = 1.0; th[:, 1, 1] = 1.0
    th[:, 0, 2] = -2.0 * dx / N; th[:, 1, 2] = -2.0 * dy / N
    grid = Fn.affine_grid(th, (len(dy), 1, N, N), align_corners=False)
    return Fn.grid_sample(U[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]


# the batched shift must equal the reference shift of opensheet (to float32 rounding of the normalised grid, ~1e-4 on unit-variance input)
torch.manual_seed(1)
Ut = torch.randn(2, N, N, device=dev)
ref = torch.stack([O.shift_bilinear(Ut[0], 0.3, -0.2), O.shift_bilinear(Ut[1], -0.45, 0.1)])
err = float((shifted(Ut, torch.tensor([0.3, -0.45], device=dev), torch.tensor([-0.2, 0.1], device=dev)) - ref).abs().max())
assert err < 1e-3, f"batched shift differs from opensheet.shift_bilinear by {err}"

# paths, drawn first (they do not depend on the dynamics)
L = a.arena * O.LAM
nsteps = int(round(a.T / dt)); every = int(round(1.0 / dt))
rng = np.random.default_rng(a.seed)
th = rng.uniform(0, 2 * np.pi, B); X = np.full((B, 2), L / 2)
DY = np.zeros((nsteps, B), np.float32); DX = np.zeros((nsteps, B), np.float32); RX = []
for s in range(nsteps):
    DY[s] = D * np.sin(th); DX[s] = D * np.cos(th)
    th = th + a.turn * math.sqrt(dt) * rng.standard_normal(B)
    X = X + dt * D[:, None] * np.stack([np.sin(th), np.cos(th)], 1)
    for d in range(2):
        lo = X[:, d] < 0; X[lo, d] = -X[lo, d]; th[lo] = -th[lo] if d == 0 else math.pi - th[lo]
        hi = X[:, d] > L; X[hi, d] = 2 * L - X[hi, d]; th[hi] = -th[hi] if d == 0 else math.pi - th[hi]
    if s % every == 0:
        RX.append(X.copy())
RX = np.array(RX)                                       # (records, B, 2)
DYt = torch.tensor(DY, device=dev); DXt = torch.tensor(DX, device=dev)

# settle every sample from its own noise
U = 0.1 * torch.randn(B, N, N, device=dev) * taper
for s in range(int(round(120 / dt))):
    c = O.apply_local(W, U)
    U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
    if s * dt < 60:
        U = U + 0.01 * math.sqrt(dt / 0.1) * torch.randn_like(U) * taper

# wavevectors of each settled pattern (up to three spectral peaks above 0.3 of the strongest, near the critical ring)
I0 = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64); n = I0.shape[-1]
hw = np.outer(np.hanning(n), np.hanning(n)); NF = 512
f = np.fft.fftfreq(NF); FY, FX = np.meshgrid(f, f, indexing="ij"); FR = np.hypot(FY, FX)
Ks = []
for b in range(B):
    P = np.abs(np.fft.fft2((I0[b] - I0[b].mean()) * hw, s=(NF, NF))) ** 2
    P[(FR < 0.5 / O.LAM) | (FR > 1.5 / O.LAM)] = 0; P[FY < 0] = 0; P[(FY == 0) & (FX < 0)] = 0
    ks, pmax = [], None
    for _ in range(3):
        i = np.unravel_index(np.argmax(P), P.shape)
        if pmax is None: pmax = P[i]
        if P[i] < 0.3 * pmax: break
        iy, ix = i                                      # parabolic refinement in each axis
        def para(m1, c0, p1): return 0.5 * (m1 - p1) / (m1 - 2 * c0 + p1) if (m1 - 2 * c0 + p1) != 0 else 0.0
        oy = para(P[(iy - 1) % NF, ix], P[iy, ix], P[(iy + 1) % NF, ix]); ox = para(P[iy, (ix - 1) % NF], P[iy, ix], P[iy, (ix + 1) % NF])
        ky, kx = FY[iy, ix] + oy / NF, FX[iy, ix] + ox / NF
        ks.append((ky, kx))
        P[np.hypot(FY - ky, FX - kx) < 0.25 / O.LAM] = 0; P[np.hypot(FY + ky, FX + kx) < 0.25 / O.LAM] = 0
    Ks.append(np.array(ks))
J = max(len(k) for k in Ks)
Kpad = np.zeros((B, J, 2)); Kmask = np.zeros((B, J), bool)
for b, k in enumerate(Ks):
    Kpad[b, :len(k)] = k; Kmask[b, :len(k)] = True
yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
arg = 2 * np.pi * (Kpad[:, :, 0, None, None] * yy + Kpad[:, :, 1, None, None] * xx)          # (B, J, n, n)
Ct = torch.tensor((np.cos(arg) * hw).reshape(B, J, -1), device=dev, dtype=torch.float32)
St = torch.tensor((np.sin(arg) * hw).reshape(B, J, -1), device=dev, dtype=torch.float32)

c0 = N // 2; cy = torch.tensor([c0 + dy for dy in (-7, 0, 7) for dx in (-7, 0, 7)], device=dev)
cx = torch.tensor([c0 + dx for dy in (-7, 0, 7) for dx in (-7, 0, 7)], device=dev)
nrec = len(RX)
A = torch.zeros(nrec, B, 9, device=dev); PH = torch.zeros(nrec, B, J, 2, device=dev)
r = 0
for s in range(nsteps):
    if s % every == 0:
        A[r] = U[:, cy, cx]
        v = U[:, S.interior, S.interior].reshape(B, 1, -1)
        PH[r, :, :, 0] = (v * Ct).sum(-1); PH[r, :, :, 1] = -(v * St).sum(-1)
        r += 1
    c = O.apply_local(W, shifted(U, DYt[s], DXt[s]))
    U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c))
    if s % (nsteps // 10) == 0:
        print(f"{a.tag}: {100 * s // nsteps}% ({(time.time() - t0) / 60:.1f} min)", flush=True)
A = A.cpu().numpy(); PH = PH.cpu().numpy()

# displacement of each pattern from the phases of its waves, and the gain with which it follows the path (10-tau increments)
phi = np.unwrap(np.arctan2(PH[..., 1], PH[..., 0]), axis=0)                                   # (records, B, J)
Pd = np.full((nrec, B, 2), np.nan); G = np.full((B, 2, 2), np.nan); gains = np.full((B, 2), np.nan)
for b in range(B):
    K2 = 2 * np.pi * Kpad[b, Kmask[b]]                  # (j, 2) radians per unit
    dphi = phi[:, b, Kmask[b]] - phi[0, b, Kmask[b]]
    if len(K2) >= 2:
        Pd[:, b] = np.linalg.lstsq(K2, -dphi.T, rcond=None)[0].T
    else:                                               # bands: only the component along the wavevector is defined
        kh = K2[0] / np.linalg.norm(K2[0]); Pd[:, b] = (-dphi[:, 0] / np.linalg.norm(K2[0]))[:, None] * kh[None]
    dX = RX[10:, b] - RX[:-10, b]; dP = Pd[10:, b] - Pd[:-10, b]
    G[b] = np.linalg.lstsq(dX, dP, rcond=None)[0].T
    gains[b] = np.linalg.svd(G[b], compute_uv=False)
np.savez_compressed(paths.out("pushmapB", f"pushmapB_{a.tag}.npz"), delta=D, X=RX.astype(np.float32), A=A.astype(np.float16), P=Pd.astype(np.float32),
                    k=Kpad, kmask=Kmask, G=G, gains=gains, arena=a.arena, lam=O.LAM, beta=beta, T=a.T, turn=a.turn, seed=a.seed)
print(f"wrote pushmapB_{a.tag}.npz ({(time.time() - t0) / 60:.1f} min); waves per pattern {[int(m.sum()) for m in Kmask]}", flush=True)
for d in sorted(set(D)):
    sel = D == d
    print(f"  push {d}: gains (larger, smaller) {np.round(gains[sel], 2).tolist()}", flush=True)
