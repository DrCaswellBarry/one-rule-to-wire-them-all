"""open3d.py: learning on an open three-dimensional sheet, and the rank and the test of the learned average connectivity.

Methods: Three-dimensional sheets; Rank of a three-dimensional pattern (the ceiling of the sheet in three dimensions).

An open cylinder of rate units (no periodic boundary; activity fades to zero over a smooth margin on every side, as on the
two-dimensional disc) has a three-dimensional difference-of-Gaussians coupling (sigma_e = sigma_i / 2; wavelength 3.27 sigma_i) and
forms a Turing pattern. A directional bias (a displacement of the coupling, applied as a phase factor; the code calls it "tilt") makes
the pattern propagate, and the covariance Hebbian rule of the two-dimensional sheet learns the connectivity of a central block of
units (each unit's weights to the units within about one wavelength). Three geometries differ only in thickness: a thin slab
(full-strength thickness one wavelength), a thick slab (two wavelengths) and a volume (six wavelengths, as wide as it is tall).
For each it reports the rank of the pattern (the number of independent wavevectors among the strong spectral peaks on the critical
sphere: 1 for lamellae, 2 for hexagonal columns, 3 for a body-centred or other three-dimensional lattice), the position-specific share
q of the block's weights, and a test of the learned translation average W_bar. In the test the volume with W_bar as its coupling (no
bias) is settled from random starts, the phases of the settled states are read at the pattern's independent wavevectors, and their
occupancy of phase bins (relative to uniform sampling) and the topology of the phases (Betti numbers on a flat torus) are reported.

Inputs: none (the sheet starts from noise or from an ideal body-centred cubic lattice, --init bcc).
Outputs: open3d_<tag>.json (OUT_DIR), open3d_<tag>.npz (OPEN3D_CACHE, default OPEN_CACHE/cache3d), and text on standard output.
Command that produced the paper's runs (the defaults are NOT the paper's settings: --init defaults to noise, the paper used bcc;
the other defaults match the stored arguments of the runs for seed 1 of each geometry):
    python model/open3d.py --geom volume --init bcc --seed 1        # and --geom slab2, --geom slab1
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, itertools, json, math, os, time
import numpy as np
import torch
from ripser import ripser
import manifold as MF

p = argparse.ArgumentParser()
p.add_argument("--geom", default="volume", choices=["volume", "slab2", "slab1"])
p.add_argument("--si", type=float, default=2.5)
p.add_argument("--R_lam", type=float, default=3.0, help="full-strength radius in wavelengths")
p.add_argument("--M_lam", type=float, default=2.0, help="smooth margin in wavelengths")
p.add_argument("--g0", type=float, default=1.10)
p.add_argument("--beta", type=float, default=1.2)
p.add_argument("--tilt", type=float, default=0.1)
p.add_argument("--T", type=float, default=30000.0)
p.add_argument("--tauw", type=float, default=10000.0)
p.add_argument("--every", type=int, default=4)
p.add_argument("--noise", type=float, default=0.02)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--starts", type=int, default=160)
p.add_argument("--tag", default="")
p.add_argument("--init", default="noise", choices=["noise", "bcc"], help="start from noise or from an ideal body-centred cubic lattice at a generic orientation")
a = p.parse_args()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
t0 = time.time()
tag = a.tag or f"{a.geom}_{a.init}_s{a.seed}"
si, se = a.si, a.si / 2
LAM = 2 * math.pi / math.sqrt(2 * math.log(si ** 2 / se ** 2) / (si ** 2 - se ** 2))
Rf, M = a.R_lam * LAM, a.M_lam * LAM
Hf = {"volume": Rf, "slab2": LAM, "slab1": 0.5 * LAM}[a.geom]          # full-strength half-thickness
Nx = int(math.ceil(2 * (Rf + M))) + 1
Nz = int(math.ceil(2 * (Hf + M))) + 1
Nx += Nx % 2 == 0; Nz += Nz % 2 == 0


def smooth_step(t):
    t = np.clip(t, 0, 1)
    f = lambda s: np.where(s > 0, np.exp(-1.0 / np.maximum(s, 1e-12)), 0.0)
    return f(t) / (f(t) + f(1 - t))


zc, yc, xc = (Nz - 1) / 2, (Nx - 1) / 2, (Nx - 1) / 2
zz, yy, xx = np.meshgrid(np.arange(Nz) - zc, np.arange(Nx) - yc, np.arange(Nx) - xc, indexing="ij")
rr = np.hypot(yy, xx)
taper_np = smooth_step((Rf + M - rr) / M) * smooth_step((Hf + M - np.abs(zz)) / M)
taper = torch.tensor(taper_np, dtype=torch.float32, device=dev)
# analysis box inscribed in the full-strength region
hxy = int(Rf / math.sqrt(2)); hz = int(min(Hf, Rf / math.sqrt(2)))
box = (slice(int(zc) - hz, int(zc) + hz + 1), slice(int(yc) - hxy, int(yc) + hxy + 1), slice(int(xc) - hxy, int(xc) + hxy + 1))

# coupling: 3-D difference of Gaussians, each normalised to unit sum, divided by its peak spectral gain
RK = int(math.ceil(4 * si))
kz_, ky_, kx_ = np.meshgrid(*(np.arange(-RK, RK + 1),) * 3, indexing="ij")
r2 = kz_ ** 2 + ky_ ** 2 + kx_ ** 2
K = np.exp(-r2 / (2 * se ** 2)) / np.exp(-r2 / (2 * se ** 2)).sum() - np.exp(-r2 / (2 * si ** 2)) / np.exp(-r2 / (2 * si ** 2)).sum()
FSb = 128
big = np.zeros((FSb,) * 3); big[:K.shape[0], :K.shape[1], :K.shape[2]] = K
K = K / float(np.abs(np.fft.fftn(big)).max())


def fast_len(n):
    import scipy.fft as sf
    return sf.next_fast_len(n, real=True)


FZ, FX = fast_len(Nz + 2 * RK), fast_len(Nx + 2 * RK)


def kernel_hat(Kw, tilt_vec=(0.0, 0.0, 0.0)):
    kp = np.zeros((FZ, FX, FX))
    r = Kw.shape[0] // 2
    kp[:Kw.shape[0], :Kw.shape[1], :Kw.shape[2]] = Kw
    kp = np.roll(kp, (-r, -r, -r), axis=(0, 1, 2))
    Kh = np.fft.rfftn(kp)
    fz = np.fft.fftfreq(FZ)[:, None, None]; fy = np.fft.fftfreq(FX)[None, :, None]; fx = np.fft.rfftfreq(FX)[None, None, :]
    dz, dy, dx = tilt_vec
    Kh = Kh * np.exp(-2j * np.pi * (fz * dz + fy * dy + fx * dx))
    return torch.tensor(Kh, dtype=torch.complex64, device=dev)


def conv(u, Kh):
    up = torch.nn.functional.pad(u, (0, FX - Nx, 0, FX - Nx, 0, FZ - Nz))
    return torch.fft.irfftn(torch.fft.rfftn(up, dim=(-3, -2, -1)) * Kh, s=(FZ, FX, FX), dim=(-3, -2, -1))[..., :Nz, :Nx, :Nx]


# a generic direction for the bias (oblique to any lattice it forms, almost surely)
th, ph = math.radians(13.0), math.radians(23.0)
tilt_vec = (a.tilt * math.sin(ph), a.tilt * math.cos(ph) * math.sin(th), a.tilt * math.cos(ph) * math.cos(th))
Kh = kernel_hat(K, tilt_vec)


def hann3(shape):
    return np.einsum("i,j,k->ijk", *(np.hanning(n) for n in shape))


def peaks3(X, n_peaks=8, frac=0.1, pad=96):
    """Strong spectral peaks of the windowed analysis box on the critical sphere (cycles per unit, (kz, ky, kx)), half-space only."""
    Xw = (X - X.mean()) * hann3(X.shape)
    P = np.abs(np.fft.fftn(Xw, s=(pad, pad, pad))) ** 2
    f = np.fft.fftfreq(pad)
    fz, fy, fx = np.meshgrid(f, f, f, indexing="ij")
    kk = np.sqrt(fz ** 2 + fy ** 2 + fx ** 2)
    ring = np.abs(kk - 1 / LAM) < 0.3 / LAM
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
        rz = max(0.35 / LAM, 2.5 / X.shape[0])                       # exclusion radius per axis: at least the Hann main lobe
        ry, rx = max(0.35 / LAM, 2.5 / X.shape[1]), max(0.35 / LAM, 2.5 / X.shape[2])
        for s_ in (1, -1):
            P = np.where(((fz - s_ * k[0]) / rz) ** 2 + ((fy - s_ * k[1]) / ry) ** 2 + ((fx - s_ * k[2]) / rx) ** 2 < 1.0, 0.0, P)
    return out


def basis_of(pk, size=35):
    basis = []
    tol = max(0.15 / LAM, 1.0 / size)                            # dependence tolerance, at the window's resolution
    for k, _ in pk:
        dep = False
        for comb in itertools.product((-2, -1, 0, 1, 2), repeat=len(basis)):
            if any(comb) and np.linalg.norm(k - sum(c * b for c, b in zip(comb, basis))) < tol:
                dep = True
                break
        if not dep:
            basis.append(k)
    return basis


# block of learning units: a cube of side about two wavelengths at the centre (thinner for the thin slab)
RW = int(round(1.1 * LAM))                                       # learning window radius, about 1.1 wavelengths
KWL = 2 * RW + 1
bh_xy = int(round(LAM)); bh_z = int(min(round(LAM), max(1, round(Hf) - 1)))
bz = np.arange(int(zc) - bh_z, int(zc) + bh_z + 1); by = np.arange(int(yc) - bh_xy, int(yc) + bh_xy + 1); bx = by.copy()
BZ, BY, BX = np.meshgrid(bz, by, bx, indexing="ij")
offs = np.array(list(itertools.product(range(-RW, RW + 1), repeat=3)))
idx = ((BZ.reshape(-1, 1) + offs[:, 0]) * Nx * Nx + (BY.reshape(-1, 1) + offs[:, 1]) * Nx + (BX.reshape(-1, 1) + offs[:, 2]))
idx_t = torch.tensor(idx, dtype=torch.int64, device=dev)              # (block units, offsets): flat indices of each unit's partners
self_t = torch.tensor((BZ * Nx * Nx + BY * Nx + BX).reshape(-1), dtype=torch.int64, device=dev)
nb, no = idx.shape
print(f"open3d {tag}: {a.geom}, wavelength {LAM:.2f} units, volume {Nz} x {Nx} x {Nx} ({Nz * Nx * Nx} units), full-strength radius "
      f"{Rf / LAM:.1f} and half-thickness {Hf / LAM:.2f} wavelengths, margin {M / LAM:.1f}; block {nb} units x {no} offsets; beta {a.beta}, "
      f"g0 {a.g0}, bias {a.tilt} along {np.round(tilt_vec, 4).tolist()}, tau_w {a.tauw}, T {a.T}, device {dev}", flush=True)

torch.manual_seed(a.seed)
u = 0.1 * torch.randn(Nz, Nx, Nx, device=dev) * taper
if a.init == "bcc":                                              # an ideal BCC lattice (wavevectors along <110>), generically rotated
    al, be, ga = (math.radians(x) for x in (17.0, 29.0, 41.0))
    Rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    Ry = lambda t: np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    Rm = Rz(al) @ Ry(be) @ Rz(ga)
    kb = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float) / math.sqrt(2) / LAM
    kb = kb @ Rm.T                                               # (kx, ky, kz) rows
    U0 = sum(np.cos(2 * np.pi * (k[0] * xx + k[1] * yy + k[2] * zz)) for k in kb) * (0.4 / 6)
    u = torch.tensor(U0, dtype=torch.float32, device=dev) * taper + 0.2 * u
dt, g = 0.1, a.g0
eps = a.every / a.tauw
W = torch.zeros(nb, no, device=dev)
mu = torch.zeros(Nz * Nx * Nx, device=dev)
ck = []
steps = int(round(a.T / dt))
for s in range(steps):
    c = conv(u, Kh)
    u = u + dt * (-u + taper * torch.tanh(g * c + a.beta * c * c)) + a.noise * math.sqrt(dt) * torch.randn_like(u) * taper
    if (s + 1) % int(round(a.every / dt)) == 0:
        uf = u.reshape(-1)
        mu.mul_(1 - eps).add_(uf, alpha=eps)
        v = uf - mu
        W.mul_(1 - eps).add_(v[self_t][:, None] * v[idx_t], alpha=eps)
    if (s + 1) % int(round(5000 / dt)) == 0 or s == steps - 1:
        Wbar_ = W.mean(0, keepdim=True)
        q = float(((W - Wbar_) ** 2).sum() / (W ** 2).sum())
        X = u[box].cpu().numpy().astype(np.float64)
        pk = peaks3(X)
        bas = basis_of(pk, size=min(X.shape))
        rec = dict(t=round((s + 1) * dt), q=q, rank=len(bas), n_peaks=len(pk), sd=round(float(X.std()), 3), min=round((time.time() - t0) / 60, 1))
        ck.append(rec)
        print(f"  {tag} t {rec['t']:6d} | q {q:.3e} | rank {rec['rank']} ({rec['n_peaks']} strong peaks) | sd {rec['sd']} | {rec['min']} min", flush=True)

# test: the learned translation average as the coupling, no bias, settled from random starts
Wbar = W.mean(0).reshape(KWL, KWL, KWL).cpu().numpy().astype(np.float64)
Wbar = 0.5 * (Wbar + Wbar[::-1, ::-1, ::-1])
big = np.zeros((FSb,) * 3); big[:KWL, :KWL, :KWL] = Wbar
Wbar = Wbar / float(np.abs(np.fft.fftn(big)).max())
Khb = kernel_hat(Wbar)
X_end = u[box].cpu().numpy().astype(np.float64)
rank_box_end = len(basis_of(peaks3(X_end), size=min(X_end.shape)))
# the lattice it supports: settle one state with W_bar and read its independent wavevectors (the test's phases)
torch.manual_seed(999)
U1 = 0.1 * torch.randn(1, Nz, Nx, Nx, device=dev) * taper
for s in range(int(round(200 / 0.2))):
    cc = conv(U1, Khb)
    U1 = U1 + 0.2 * (-U1 + taper * torch.tanh(1.10 * cc + a.beta * cc * cc))
X_ref = U1[(0,) + box].cpu().numpy().astype(np.float64)
bas = basis_of(peaks3(X_ref), size=min(X_ref.shape))
CACHE3D = os.environ.get("OPEN3D_CACHE") or os.path.join(paths.OPEN_CACHE, "cache3d")
os.makedirs(CACHE3D, exist_ok=True)
np.savez_compressed(os.path.join(CACHE3D, f"open3d_{tag}.npz"), Wbar=Wbar.astype(np.float32), u_end=u.cpu().numpy().astype(np.float16),
                    X_ref=X_ref.astype(np.float32))
res = dict(tag=tag, args=vars(a), wavelength=LAM, shape=[Nz, Nx, Nx], checkpoints=ck, rank_box_end=rank_box_end, rank_ref=len(bas), basis=[b.tolist() for b in bas], q_final=ck[-1]["q"])
print(f"{tag}: the learning pattern ended with rank {rank_box_end}; the state the learned W_bar settles to has rank {len(bas)}", flush=True)
torch.manual_seed(1000 + a.seed)
batch = 40
phs, Xs = [], []
for b0 in range(0, a.starts, batch):
    U = 0.1 * torch.randn(batch, Nz, Nx, Nx, device=dev) * taper
    for s in range(int(round(120 / 0.2))):
        cc = conv(U, Khb)
        U = U + 0.2 * (-U + taper * torch.tanh(1.10 * cc + a.beta * cc * cc))
        if s * 0.2 < 60:
            U = U + 0.01 * math.sqrt(0.2 / 0.1) * torch.randn_like(U) * taper
    Xb = U[(slice(None),) + box].cpu().numpy().astype(np.float64)
    zg, yg, xg = np.meshgrid(*(np.arange(n) for n in Xb.shape[1:]), indexing="ij")
    w3 = hann3(Xb.shape[1:])
    for x in Xb:
        x = x - x.mean()
        phs.append([float(np.angle((x * w3 * np.exp(-2j * np.pi * (k[0] * zg + k[1] * yg + k[2] * xg))).sum())) for k in bas])
    Xs.append(Xb.std(axis=(1, 2, 3)))
phs = np.array(phs)
d = phs.shape[1]
nbins = 6 if d == 3 else (12 if d == 2 else 24)
H, _ = np.histogramdd(np.mod(phs, 2 * np.pi), bins=nbins, range=[(0, 2 * np.pi)] * d)
nb_tot = nbins ** d
occ = float((H > 0).sum() / (nb_tot * (1 - (1 - 1 / nb_tot) ** len(phs))))
emb = np.concatenate([np.cos(phs), np.sin(phs)], 1)
betti = MF._betti_from_diagram(ripser(emb[:200], maxdim=2)["dgms"])
res["test"] = dict(starts=len(phs), dims=d, occupancy=round(occ, 3), betti_phases=[int(x) for x in betti], sd_median=round(float(np.median(np.concatenate(Xs))), 3))
print(f"{tag}: rank {len(bas)}; q {ck[-1]['q']:.3e}; W_bar test: occupancy {occ:.2f} of uniform over {d} phases, Betti {res['test']['betti_phases']} "
      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
json.dump(res, open(paths.out(f"open3d_{tag}.json"), "w"))
