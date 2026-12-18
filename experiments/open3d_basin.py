"""open3d_basin.py: the ceiling of the sheet in three dimensions. Which patterns does an open volume end in, whatever it starts from?

Serves the supplementary test of the ceiling in a volume (Methods, Dimension of the attractor, and Volumes); the record is
data/records/open3d_basin.json. The open three-dimensional sheet of model/open3d.py (a cylinder six wavelengths across and as tall,
with a smooth margin of two wavelengths on every side; three-dimensional difference-of-Gaussians coupling; no plasticity, bias or
adaptation) is started, at each loop gain and response asymmetry beta, from noise, ideal lamellae (one wave), ideal hexagonal columns
(three waves at 120 deg in a plane), an ideal body-centred cubic lattice (six waves along <110>) and an ideal simple cubic lattice
(three orthogonal waves), each at a generic orientation (two seeds each: different orientations and noise), and run for T tau. The final
central box is classed by its rank, the number of linearly independent wavevectors among the strong spectral peaks on the critical
sphere (1 for lamellae, 2 for columns, 3 for a three-dimensional lattice), and by its number of strong peaks.
Inputs: none (it reads no learned weights).
Outputs: open3d_basin<tag>.json in OUT_DIR, middle slices of the final states in OPEN3D_CACHE (default OPEN_CACHE/cache3d), and text
on standard output.
Command that produced the record (--T and --si are the defaults):
    python experiments/open3d_basin.py --gains 1.05,1.1,1.2 --betas 0,0.6,1.2 --T 1500.0 --si 2.5
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, itertools, json, math, os, time
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--gains", default="1.05,1.1,1.2")
p.add_argument("--betas", default="0,0.6,1.2")
p.add_argument("--T", type=float, default=1500.0)
p.add_argument("--si", type=float, default=2.5)
p.add_argument("--tag", default="")
a = p.parse_args()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
t0 = time.time()
si, se = a.si, a.si / 2
LAM = 2 * math.pi / math.sqrt(2 * math.log(si ** 2 / se ** 2) / (si ** 2 - se ** 2))
Rf, M = 3.0 * LAM, 2.0 * LAM
Hf = Rf
Nx = int(math.ceil(2 * (Rf + M))) + 1; Nz = int(math.ceil(2 * (Hf + M))) + 1
Nx += Nx % 2 == 0; Nz += Nz % 2 == 0


def smooth_step(t):
    t = np.clip(t, 0, 1)
    f = lambda s: np.where(s > 0, np.exp(-1.0 / np.maximum(s, 1e-12)), 0.0)
    return f(t) / (f(t) + f(1 - t))


zc, yc, xc = (Nz - 1) / 2, (Nx - 1) / 2, (Nx - 1) / 2
zz, yy, xx = np.meshgrid(np.arange(Nz) - zc, np.arange(Nx) - yc, np.arange(Nx) - xc, indexing="ij")
taper = torch.tensor(smooth_step((Rf + M - np.hypot(yy, xx)) / M) * smooth_step((Hf + M - np.abs(zz)) / M), dtype=torch.float32, device=dev)
hxy = int(Rf / math.sqrt(2)); hz = int(min(Hf, Rf / math.sqrt(2)))
box = (slice(None), slice(int(zc) - hz, int(zc) + hz + 1), slice(int(yc) - hxy, int(yc) + hxy + 1), slice(int(xc) - hxy, int(xc) + hxy + 1))
RK = int(math.ceil(4 * si))
kz_, ky_, kx_ = np.meshgrid(*(np.arange(-RK, RK + 1),) * 3, indexing="ij")
r2 = kz_ ** 2 + ky_ ** 2 + kx_ ** 2
K = np.exp(-r2 / (2 * se ** 2)) / np.exp(-r2 / (2 * se ** 2)).sum() - np.exp(-r2 / (2 * si ** 2)) / np.exp(-r2 / (2 * si ** 2)).sum()
big = np.zeros((128,) * 3); big[:K.shape[0], :K.shape[1], :K.shape[2]] = K
K = K / float(np.abs(np.fft.fftn(big)).max())
import scipy.fft as sf
FZ, FX = sf.next_fast_len(Nz + 2 * RK, real=True), sf.next_fast_len(Nx + 2 * RK, real=True)
kp = np.zeros((FZ, FX, FX)); kp[:K.shape[0], :K.shape[1], :K.shape[2]] = K
kp = np.roll(kp, (-RK, -RK, -RK), axis=(0, 1, 2))
Kh = torch.tensor(np.fft.rfftn(kp), dtype=torch.complex64, device=dev)


def conv(u):
    up = torch.nn.functional.pad(u, (0, FX - Nx, 0, FX - Nx, 0, FZ - Nz))
    return torch.fft.irfftn(torch.fft.rfftn(up, dim=(-3, -2, -1)) * Kh, s=(FZ, FX, FX), dim=(-3, -2, -1))[..., :Nz, :Nx, :Nx]


def hann3(shape):
    return np.einsum("i,j,k->ijk", *(np.hanning(n) for n in shape))


def peaks3(X, n_peaks=8, frac=0.1, pad=96):
    Xw = (X - X.mean()) * hann3(X.shape)
    P = np.abs(np.fft.fftn(Xw, s=(pad, pad, pad))) ** 2
    f = np.fft.fftfreq(pad)
    fz, fy, fx = np.meshgrid(f, f, f, indexing="ij")
    ring = np.abs(np.sqrt(fz ** 2 + fy ** 2 + fx ** 2) - 1 / LAM) < 0.3 / LAM
    half = (fz > 0) | ((fz == 0) & (fy > 0)) | ((fz == 0) & (fy == 0) & (fx > 0))
    P = np.where(ring & half, P, 0.0)
    out, p0 = [], None
    for _ in range(n_peaks):
        i = np.unravel_index(np.argmax(P), P.shape)
        pw = float(P[i])
        if p0 is None:
            p0 = pw
        if pw < frac * p0:
            break
        k = np.array([fz[i], fy[i], fx[i]])
        out.append((k, pw))
        rz = max(0.35 / LAM, 2.5 / X.shape[0]); ry = max(0.35 / LAM, 2.5 / X.shape[1]); rx = max(0.35 / LAM, 2.5 / X.shape[2])
        for s_ in (1, -1):
            P = np.where(((fz - s_ * k[0]) / rz) ** 2 + ((fy - s_ * k[1]) / ry) ** 2 + ((fx - s_ * k[2]) / rx) ** 2 < 1.0, 0.0, P)
    return out


def basis_of(pk, size):
    basis = []
    tol = max(0.15 / LAM, 1.0 / size)
    for k, _ in pk:
        if not any(np.linalg.norm(k - sum(c * b for c, b in zip(comb, basis))) < tol
                   for comb in itertools.product((-2, -1, 0, 1, 2), repeat=len(basis)) if any(comb)):
            basis.append(k)
    return basis


def rot(al, be, ga):
    Rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    Ry = lambda t: np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    return Rz(al) @ Ry(be) @ Rz(ga)


def lattice(kind, R):
    if kind == "lamellae":
        kb = np.array([[1.0, 0, 0]])
    elif kind == "columns":
        kb = np.array([[math.cos(2 * math.pi * j / 3), math.sin(2 * math.pi * j / 3), 0.0] for j in range(3)])
    elif kind == "bcc":
        kb = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float) / math.sqrt(2)
    elif kind == "sc":
        kb = np.eye(3)
    kb = kb @ R.T / LAM                                         # (kx, ky, kz) rows
    return sum(np.cos(2 * np.pi * (k[0] * xx + k[1] * yy + k[2] * zz)) for k in kb) * (0.4 / len(kb))


inits = []
for sd in (1, 2):
    rng = np.random.default_rng(300 + sd)
    R = rot(*(math.radians(x) for x in rng.uniform(0, 90, 3)))
    inits.append(("noise", sd, 0.1 * rng.standard_normal(zz.shape)))
    for kind in ("lamellae", "columns", "bcc", "sc"):
        inits.append((kind, sd, lattice(kind, R) + 0.02 * rng.standard_normal(zz.shape)))
U0 = torch.tensor(np.array([x for _, _, x in inits]), dtype=torch.float32, device=dev)
print(f"open3d_basin: volume {Nz} x {Nx} x {Nx}, wavelength {LAM:.2f}, {len(inits)} starts, T {a.T}, device {dev}", flush=True)
out = dict(args=vars(a), wavelength=LAM, shape=[Nz, Nx, Nx], inits=[(k, s) for k, s, _ in inits], results=[])
CACHE3D = os.environ.get("OPEN3D_CACHE") or os.path.join(paths.OPEN_CACHE, "cache3d")
os.makedirs(CACHE3D, exist_ok=True)
dt = 0.1
for gain in [float(x) for x in a.gains.split(",")]:
    for beta in [float(x) for x in a.betas.split(",")]:
        torch.manual_seed(7)
        U = U0.clone() * taper
        for s in range(int(round(a.T / dt))):
            c = conv(U)
            U = U + dt * (-U + taper * torch.tanh(gain * c + beta * c * c)) + 0.02 * math.sqrt(dt) * torch.randn_like(U) * taper
        X = U[box].cpu().numpy().astype(np.float64)
        summ = {}
        for b, (kind, sd, _) in enumerate(inits):
            sdv = float(X[b].std())
            if sdv < 0.1:
                rk, npk = 0, 0
            else:
                pk = peaks3(X[b])
                rk, npk = len(basis_of(pk, min(X[b].shape))), len(pk)
            out["results"].append(dict(gain=gain, beta=beta, init=kind, seed=sd, rank=rk, strong_peaks=npk, sd=round(sdv, 3)))
            summ.setdefault(kind, []).append(f"r{rk}/{npk}p")
        np.savez_compressed(os.path.join(CACHE3D, f"basin3d_g{gain}_b{beta}{a.tag}.npz"), X=X[:, X.shape[1] // 2].astype(np.float16),
                            Xz=X[:, :, X.shape[2] // 2].astype(np.float16))
        print(f"gain {gain} beta {beta}: {summ} ({(time.time() - t0) / 60:.1f} min)", flush=True)
out["max_rank"] = int(max(r["rank"] for r in out["results"]))
json.dump(out, open(paths.out(f"open3d_basin{a.tag}.json"), "w"))
print(f"3-D basin done: max rank {out['max_rank']} ({(time.time() - t0) / 60:.1f} min)")
