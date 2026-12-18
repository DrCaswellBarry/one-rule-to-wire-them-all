"""open3d_travel.py: does the open volume sustain a propagating three-dimensional lattice, without plasticity?

Serves Methods, Volumes (and Table S2's volume conditions). The sheet is the cylinder of model/open3d.py (six wavelengths across and as
tall, smooth margin of two wavelengths by default), with the same three-dimensional difference-of-Gaussians coupling displaced by the
directional bias (the code calls it "tilt"), the same nonlinearity tanh(g c + beta c^2), margin, dt and noise, but no learning. It can
include the adaptation of the two-dimensional sheet (open_learn.py: J_a = m / tau_a, loop gain g = g0 + J_a, tau_a da/dt = -a + u,
drive - J_a a).

--init bcc    the ideal body-centred cubic start of open3d.py (six waves along <110>, generic orientation 17, 29, 41 deg, plus noise);
--init noise  the noise start of open3d.py (0.1 x unit noise);
--init ramp   small noise (0.01), loop gain ramped linearly from --ramp_from to --ramp_to (default --g0) over --ramp_T tau, then held.
The geometry, coupling, bias, rank classifier and strong-peak finder are the code of model/open3d.py, loaded without running its
simulation (open3d.py has no __main__ guard: load_open3d executes the file up to the line "# block of learning units", with this
script's parameters as its argv). With --init bcc and --m 0 the activity follows the same noise stream as open3d.py (same seed, same
draws), so --g0 1.1 --beta 1.2 --tilt 0.1 --seed 1 retraces the activity of the open3d.py run volume_bcc_s1 (the learning there did
not feed back).

Every --every tau (and at t = 0 and at the end) the central block (the analysis box of open3d.py, 35 units = 4.3 wavelengths,
inscribed in the full-strength region) is analysed:
  rank, n_peaks   the classifier of open3d_basin.py: independent wavevectors among the strong spectral peaks on the critical sphere
                  (peaks3, basis_of; an s.d. below 0.1 counts as no pattern, rank 0); a clean body-centred cubic lattice is rank 3
                  with 6 strong peaks
  sd              s.d. of the activity in the block
  v_zyx, speed    velocity of propagation (units per tau, array order z, y, x): mean over --vel_n snapshots of the block, --vel_dt tau
                  apart and ending at the checkpoint, of the three-dimensional displacement between successive snapshots (integer lag
                  from the shell-limited cross-correlation of the Hann-windowed blocks, then sub-voxel by maximising the Pearson
                  correlation of the unwindowed interiors after a spline shift; a tapered correlation was tested and biases the shift
                  5% towards zero; the three-dimensional analogue of opensheet.shift). Synthetic rigid lattice shifts are recovered to
                  1e-3 units. ang_tilt_deg: angle between v and the bias vector; vq: Pearson correlation at the optimum shift (1 for a
                  rigid translation); v_sd: s.d. of the speed over the snapshot pairs. Only the components along the pattern's
                  wavevectors are defined (rank 1: one component)
  bcc_corr        Pearson correlation of the block with the best-fitting ideal body-centred cubic lattice: six equal-amplitude waves along
                  <110>, locked phases (translation fitted); the orientation is fitted from the strong peaks (random rotations and
                  assignment/Procrustes, then a polish maximising the summed amplitude of the six waves in the Hann-windowed block)
  bcc_free        the same with the six phases free (equal amplitudes): bcc_corr / bcc_free measures how well the phases stay locked
  bcc_amp         amplitudes of the six fitted waves relative to the largest (1,1,1,1,1,1 for a clean lattice)
  rot_ref_deg     disorientation (minimum over the 24 cubic rotations) of the fitted lattice from the reference (the initial lattice for
                  --init bcc, otherwise the first fitted lattice); rot_prev_deg from the previous checkpoint; bcc_R the fitted rotation
                  (3 x 3 row-major, in (z, y, x) component order)
  nonmono         fraction of block voxels whose coupling c is below -g/(2 beta), where the rate function g c + beta c^2 is not monotone
Inputs: none. Outputs (in --outdir, default OUT_DIR/open3d_travel): open3d_travel_<tag>.json (rewritten at every checkpoint), .log
(appended) and .npz (the last central block X in float16, all checkpoint blocks X_all, the last full volume u_full; written at the end
or when the run is interrupted).
Commands: the arguments of every stored run are in the `args` of its record in data/records/open3d_travel/ and RECIPES.md lists them
all. Two examples (the defaults are NOT all the paper's settings; the paper's runs set --g0, --tilt, --vel_dt and --tag as listed):
    python experiments/open3d_travel.py --init bcc --beta 1.2 --g0 1.05 --tilt 0.05 --m 0.0 --T 8000.0 --tag b12_g105_t05_m0
    python experiments/open3d_travel.py --init ramp --beta 1.2 --g0 1.1 --tilt 0.05 --ramp_from 0.9 --ramp_to 1.05 --ramp_T 4000.0 --T 8000.0 --tag ramp
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, itertools, json, math, os, resource, signal, sys, time, types
import numpy as np
import torch
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.1                                                     # open3d.py's step
BCC_DIRS = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float) / math.sqrt(2)     # open3d.py's kb, unit length


# ------------------------------------------------------------------------------------------------------------------------------
# open3d.py, loaded without running it
# ------------------------------------------------------------------------------------------------------------------------------
def load_open3d(argv):
    """Execute the setup part of open3d.py (everything before its learning block: arguments, geometry, taper, analysis box, coupling,
    bias, conv, hann3, peaks3, basis_of) with `argv` as its command line; returns its namespace. open3d.py itself is not modified, and the
    ripser / manifold imports it needs only for its post-run test are skipped."""
    path = os.path.join(paths.ROOT, "model", "open3d.py")
    src = open(path).read()
    marker = "# block of learning units"
    if marker not in src:
        raise RuntimeError(f"open3d.py has changed: marker '{marker}' not found; update load_open3d")
    head = src[:src.index(marker)].replace("from ripser import ripser\n", "").replace("import manifold as MF\n", "")
    ns = {"__name__": "open3d_setup", "__file__": path}
    old = sys.argv
    sys.argv = [path] + [str(x) for x in argv]
    try:
        exec(compile(head, path, "exec"), ns)
    finally:
        sys.argv = old
    return types.SimpleNamespace(**ns)


def bcc_start(o3):
    """open3d.py's --init bcc field (an ideal BCC at a generic orientation, amplitude 0.4 / 6 per wave) and its rotation matrix (x, y, z order)."""
    al, be, ga = (math.radians(x) for x in (17.0, 29.0, 41.0))
    Rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    Ry = lambda t: np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    Rm = Rz(al) @ Ry(be) @ Rz(ga)
    kb = BCC_DIRS / o3.LAM @ Rm.T                            # (kx, ky, kz) rows
    U0 = sum(np.cos(2 * np.pi * (k[0] * o3.xx + k[1] * o3.yy + k[2] * o3.zz)) for k in kb) * (0.4 / 6)
    return U0, Rm


# ------------------------------------------------------------------------------------------------------------------------------
# analysis of the central block (numpy, CPU)
# ------------------------------------------------------------------------------------------------------------------------------
def cubic_group():
    """The 24 proper rotations of the cube (signed permutation matrices of determinant +1); each maps the <110> set to itself."""
    out = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, sg)):
                M[i, j] = s
            if np.linalg.det(M) > 0:
                out.append(M)
    return np.array(out)


CUBIC = cubic_group()


def rodrigues(w):
    th = float(np.linalg.norm(w))
    Kx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-9:
        return np.eye(3) + Kx
    return np.eye(3) + math.sin(th) / th * Kx + (1 - math.cos(th)) / th ** 2 * (Kx @ Kx)


def random_rotations(n, rng):
    q = rng.standard_normal((n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.empty((n, 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def disorientation(R1, R2):
    """Smallest rotation angle (deg) between lattice R1 and lattice R2 over the 24 cubic symmetries, and the representative of R2 closest to R1."""
    M = np.einsum("ij,sjk->sik", R1.T @ R2, CUBIC)
    ang = np.degrees(np.arccos(np.clip((np.trace(M, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    i = int(ang.argmin())
    return float(ang[i]), R2 @ CUBIC[i]


def peak_rotation(kp, pw, Kref, rng, nrand=4000, ntop=6, iters=30):
    """Rotation R (3 x 3) such that the six lattice wavevectors R Kref_j (and their negatives) lie closest to the measured strong peaks kp
    (power weights pw): the best of `nrand` random rotations is refined by alternating nearest-wavevector assignment and the orthogonal
    Procrustes solution. Wavevectors in cycles per unit, (kz, ky, kx)."""
    S = np.concatenate([Kref, -Kref])                       # signed references (12, 3)
    pw = pw / pw.max()
    Rs = random_rotations(nrand, rng)
    RS = np.einsum("nij,sj->nsi", Rs, S)
    cost = (((kp[None, :, None, :] - RS[:, None, :, :]) ** 2).sum(-1).min(-1) * pw[None]).sum(-1)
    best, bestc = None, np.inf
    for i in np.argsort(cost)[:ntop]:
        R = Rs[i]
        for _ in range(iters):
            d = ((kp[:, :, None] - (R @ S.T)[None]) ** 2).sum(1)
            T = S[d.argmin(1)]
            U, _, Vt = np.linalg.svd((kp * pw[:, None]).T @ T)
            Rn = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
            done = np.allclose(Rn, R, atol=1e-10)
            R = Rn
            if done:
                break
        c = (((kp[:, :, None] - (R @ S.T)[None]) ** 2).sum(1).min(1) * pw).sum()
        if c < bestc:
            best, bestc = R, c
    return best


def bcc_fit(o3, X, pk, rng):
    """Best-fitting ideal BCC to the block X given its strong peaks pk (list of (k, power) from peaks3). Returns dict(R, corr, free, amp)."""
    if not len(pk):
        return None
    lam = o3.LAM
    Kref = BCC_DIRS / lam
    kp = np.array([k for k, _ in pk]); pw = np.array([p for _, p in pk])
    R0 = peak_rotation(kp, pw, Kref, rng)
    Xc = X - X.mean()
    Xw = Xc * o3.hann3(X.shape)
    cz, cy, cx = (np.arange(n) - (n - 1) / 2.0 for n in X.shape)

    def amps(R):                                             # complex amplitude of each wave R Kref_j in the windowed block
        k = Kref @ R.T
        return np.einsum("zyx,jz,jy,jx->j", Xw, np.exp(-2j * np.pi * np.outer(k[:, 0], cz)), np.exp(-2j * np.pi * np.outer(k[:, 1], cy)),
                         np.exp(-2j * np.pi * np.outer(k[:, 2], cx)), optimize=True)

    sim = np.vstack([np.zeros(3), 0.03 * np.eye(3)])         # polish the orientation: maximise the summed amplitude of the six waves
    res = minimize(lambda w: -np.abs(amps(R0 @ rodrigues(w))).sum(), np.zeros(3), method="Nelder-Mead",
                   options=dict(initial_simplex=sim, xatol=1e-4, fatol=1e-9, maxiter=300))
    R = R0 @ rodrigues(res.x)
    A = amps(R)
    amp, phi = np.abs(A), np.angle(A)
    # locked phases: a rigid lattice B(r) = sum_j cos(2 pi k_j (r - r0)); fit r0 (cubic-frame s, r0 = R s) over the unit cell, then polish
    cell = math.sqrt(2) * lam
    g1 = (np.arange(24) + 0.5) * cell / 24
    S3 = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
    val = (amp[None] * np.cos(phi[None] + 2 * np.pi * (S3 @ Kref.T))).sum(1)
    res2 = minimize(lambda s: -(amp * np.cos(phi + 2 * np.pi * (Kref @ s))).sum(), S3[val.argmax()], method="Nelder-Mead",
                    options=dict(xatol=1e-3, fatol=1e-10, maxiter=300))
    s = res2.x
    k = Kref @ R.T
    th = 2 * np.pi * (k[:, 0, None, None, None] * cz[None, :, None, None] + k[:, 1, None, None, None] * cy[None, None, :, None]
                      + k[:, 2, None, None, None] * cx[None, None, None, :])             # (6, nz, ny, nx)
    B_lock = np.cos(th - 2 * np.pi * (Kref @ s)[:, None, None, None]).sum(0)
    B_free = np.cos(th + phi[:, None, None, None]).sum(0)
    corr = lambda B: float(np.corrcoef(X.ravel(), B.ravel())[0, 1])
    return dict(R=R, corr=corr(B_lock), free=corr(B_free), amp=(amp / amp.max()).tolist())


def shift3(o3, a, b, pad=48, band=0.3, smax=4.0, margin=6):
    """3-D displacement s (units; array order z, y, x) with b(r) ~ a(r - s) between two snapshots of the block, and the normalised
    correlation q there (1 for a rigid translation). Stage 1: integer lag within +-smax (under half a wavelength, so the lattice's
    periodicity cannot alias) from the cross-correlation of the Hann-windowed, mean-removed blocks restricted to the critical shell
    (|k| within `band` of 1/lambda). Stage 2: sub-voxel s by BFGS on the Pearson correlation of a with b spline-shifted back by s, over the
    interior that stays inside the block (margin > smax + 1), with no window, so that a rigid translation is recovered without the
    5% bias towards zero that a tapered correlation has (the taper's slope pulls the peak in)."""
    from scipy import ndimage
    w = o3.hann3(a.shape)
    Fa = np.fft.fftn((a - a.mean()) * w, s=(pad,) * 3)
    Fb = np.fft.fftn((b - b.mean()) * w, s=(pad,) * 3)
    f = np.fft.fftfreq(pad)
    fz, fy, fx = np.meshgrid(f, f, f, indexing="ij")
    m = np.abs(np.sqrt(fz ** 2 + fy ** 2 + fx ** 2) - 1 / o3.LAM) < band / o3.LAM
    Cf = np.zeros((pad,) * 3, complex); Cf[m] = np.conj(Fa[m]) * Fb[m]
    C = np.fft.ifftn(Cf).real
    lag = np.fft.fftfreq(pad) * pad
    ok = (np.abs(lag) <= smax)
    C = np.where(ok[:, None, None] & ok[None, :, None] & ok[None, None, :], C, -np.inf)
    if not np.isfinite(C.max()) or C.max() <= 0:
        return None, None
    i = np.unravel_index(np.argmax(C), C.shape)
    s0 = np.array([lag[i[0]], lag[i[1]], lag[i[2]]])
    rz, ry, rx = (np.arange(margin, n - margin) for n in a.shape)
    coords = np.stack(np.meshgrid(rz, ry, rx, indexing="ij")).reshape(3, -1).astype(float)
    A = a[margin:a.shape[0] - margin, margin:a.shape[1] - margin, margin:a.shape[2] - margin].ravel()
    A = A - A.mean()
    nA = math.sqrt(float((A ** 2).sum()))
    coef = ndimage.spline_filter(b, order=3, mode="nearest")

    def negr(s):
        Bs = ndimage.map_coordinates(coef, coords + np.asarray(s)[:, None], order=3, mode="nearest", prefilter=False)
        Bs = Bs - Bs.mean()
        return -float((A * Bs).sum() / (nA * math.sqrt(float((Bs ** 2).sum())) + 1e-30))

    res = minimize(negr, s0, method="BFGS", options=dict(gtol=1e-6, eps=1e-3))
    s = res.x if np.all(np.abs(res.x - s0) <= 1.5) else s0
    return s, float(-negr(s))


def velocity(o3, train):
    """train: [(t, block), ...] in time order. Mean velocity (z, y, x) over successive pairs, its direction statistics are left to the caller."""
    vs, qs = [], []
    for (t1, X1), (t2, X2) in zip(train[:-1], train[1:]):
        s, q = shift3(o3, X1, X2)
        if s is not None:
            vs.append(s / (t2 - t1)); qs.append(q)
    if not vs:
        return None
    vs = np.array(vs)
    sp = np.linalg.norm(vs, axis=1)
    return dict(v=vs.mean(0), speed=float(np.linalg.norm(vs.mean(0))), v_sd=float(sp.std()) if len(sp) > 1 else None, vq=float(np.mean(qs)), n=len(vs))


def classify(o3, X):
    """open3d_basin.py's classifier: (rank, strong peaks, sd, peaks); a block with sd below 0.1 is no pattern."""
    sd = float(X.std())
    if sd < 0.1:
        return 0, 0, sd, []
    pk = o3.peaks3(X)
    return len(o3.basis_of(pk, min(X.shape))), len(pk), sd, pk


# ------------------------------------------------------------------------------------------------------------------------------
def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g0", type=float, default=1.10, help="loop gain (not counting the adaptation's J_a), as open3d.py / open_learn.py")
    p.add_argument("--beta", type=float, default=1.2)
    p.add_argument("--tilt", type=float, default=0.1, help="bias magnitude, applied by open3d.py's code along its generic direction (0 = none)")
    p.add_argument("--m", type=float, default=0.0, help="adaptation number: J_a = m / tau_a; loop gain g0 + J_a (0 = none)")
    p.add_argument("--taua", type=float, default=50.0)
    p.add_argument("--init", default="bcc", choices=["bcc", "noise", "ramp"])
    p.add_argument("--ramp_from", type=float, default=0.90, help="init ramp: loop gain at t = 0 (below threshold)")
    p.add_argument("--ramp_to", type=float, default=None, help="init ramp: loop gain after --ramp_T (default --g0)")
    p.add_argument("--ramp_T", type=float, default=4000.0, help="init ramp: duration of the linear gain ramp (tau)")
    p.add_argument("--T", type=float, default=8000.0)
    p.add_argument("--every", type=int, default=250, help="checkpoint interval (tau)")
    p.add_argument("--vel_dt", type=float, default=10.0, help="spacing of the snapshots for the velocity (tau); the shift per spacing must stay under half a wavelength")
    p.add_argument("--vel_n", type=int, default=6, help="snapshots per checkpoint for the velocity (ending at the checkpoint)")
    p.add_argument("--noise", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tag", default="")
    p.add_argument("--M_lam", type=float, default=2.0, help="smooth margin in wavelengths (open3d.py default 2; the 2-D sheet propagates cleanly only with 3)")
    p.add_argument("--R_lam", type=float, default=3.0, help="full-strength radius in wavelengths")
    p.add_argument("--outdir", default="", help="where the json, log and npz go (default OUT_DIR/open3d_travel)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    t0 = time.time()
    o3 = load_open3d(["--geom", "volume", "--g0", a.g0, "--beta", a.beta, "--tilt", a.tilt, "--noise", a.noise, "--M_lam", a.M_lam, "--R_lam", a.R_lam])
    dev, taper, Kh, conv, box = o3.dev, o3.taper, o3.Kh, o3.conv, o3.box
    Nz, Nx = o3.Nz, o3.Nx
    ramp_to = a.g0 if a.ramp_to is None else a.ramp_to
    Ja = a.m / a.taua
    tag = a.tag or (f"{a.init}_b{a.beta:g}_" + (f"ramp{a.ramp_from:g}-{ramp_to:g}" if a.init == "ramp" else f"g{a.g0:g}") + f"_t{a.tilt:g}_m{a.m:g}_s{a.seed}")
    outdir = os.path.expanduser(a.outdir) if a.outdir else os.path.join(paths.OUT_DIR, "open3d_travel")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"open3d_travel_{tag}")
    logf = open(base + ".log", "w", buffering=1)

    def log(x):
        print(x, flush=True)
        logf.write(x + "\n")

    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
    tilt_vec = np.array(o3.tilt_vec)
    tdir = tilt_vec / np.linalg.norm(tilt_vec) if np.linalg.norm(tilt_vec) > 0 else None
    log(f"open3d_travel {tag}: wavelength {o3.LAM:.2f} units, volume {Nz} x {Nx} x {Nx}, block {box[0].stop - box[0].start}^3 ({(box[0].stop - box[0].start) / o3.LAM:.1f} wavelengths), "
        f"beta {a.beta}, " + (f"loop gain ramp {a.ramp_from} -> {ramp_to} over {a.ramp_T} tau" if a.init == "ramp" else f"g0 {a.g0}") + f", adaptation m {a.m} (tau_a {a.taua}, J_a {Ja:.4f}), "
        f"bias {a.tilt} along (z,y,x) {np.round(tilt_vec, 4).tolist()}, noise {a.noise}, init {a.init}, T {a.T}, checkpoint every {a.every}, velocity from {a.vel_n} snapshots {a.vel_dt} tau apart, "
        f"seed {a.seed}, device {dev}")

    # ---- start state: the same draws and expressions as open3d.py
    torch.manual_seed(a.seed)
    u = (0.01 if a.init == "ramp" else 0.1) * torch.randn(Nz, Nx, Nx, device=dev) * taper
    R_ref = None
    if a.init == "bcc":
        U0, Rm = bcc_start(o3)
        u = torch.tensor(U0, dtype=torch.float32, device=dev) * taper + 0.2 * u
        P = np.eye(3)[::-1]
        R_ref = P @ Rm @ P                                   # the initial lattice in (z, y, x) component order
    ad = torch.zeros_like(u)
    g_of_t = (lambda t: a.ramp_from + (ramp_to - a.ramp_from) * min(1.0, t / a.ramp_T)) if a.init == "ramp" else (lambda t: a.g0)

    steps = int(round(a.T / DT))
    ck_steps = sorted({int(round(k * a.every / DT)) for k in range(1, int(a.T // a.every) + 1)} | {steps})
    need = {0}
    for cs in ck_steps:
        for j in range(a.vel_n):
            if cs - int(round(j * a.vel_dt / DT)) >= 0:
                need.add(cs - int(round(j * a.vel_dt / DT)))
    snaps, X_all, t_all, ck, state = {}, [], [], [], dict(R_ref=R_ref, R_prev=None)
    rng = np.random.default_rng(12345)
    perf = dict(sim_s=0.0, ana_s=0.0, rss_mb=0.0, mps_mb=0.0, steps_timed=0)
    stop = dict(reason="finished")

    def rss_mb():
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1e6 if sys.platform == "darwin" else r / 1e3

    def checkpoint(step, u_now):
        t = step * DT
        ta = time.time()
        X = u_now[box].cpu().numpy().astype(np.float64)
        rk, npk, sd, pk = classify(o3, X)
        g_now = g_of_t(t)
        rec = dict(t=round(t), g=round(g_now, 4), rank=rk, n_peaks=npk, sd=round(sd, 4))
        # coupling in the block: how much of it lies where the rate function g c + beta c^2 is not monotone
        c = conv(u_now, Kh)[box]
        rec["nonmono"] = round(float((c < -(g_now + Ja) / (2 * a.beta)).float().mean()), 4) if a.beta > 0 else 0.0
        rec["c_min"] = round(float(c.min()), 3)
        lags = [int(round(j * a.vel_dt / DT)) for j in range(a.vel_n - 1, -1, -1)]          # oldest first, ending at the checkpoint
        train = [((step - d) * DT, snaps[step - d].astype(np.float64)) for d in lags if step - d in snaps]
        vel = velocity(o3, train) if (len(train) > 1 and sd >= 0.1) else None
        if vel:
            v = vel["v"]
            rec.update(v_zyx=[round(float(x), 5) for x in v], speed=round(vel["speed"], 5), v_sd=None if vel["v_sd"] is None else round(vel["v_sd"], 5),
                       vq=round(vel["vq"], 3), ang_tilt_deg=None if tdir is None or vel["speed"] == 0 else
                       round(float(np.degrees(np.arccos(np.clip(v @ tdir / np.linalg.norm(v), -1, 1)))), 2))
        else:
            rec.update(v_zyx=None, speed=None, v_sd=None, vq=None, ang_tilt_deg=None)
        fit = None
        if sd >= 0.1 and pk:
            try:
                fit = bcc_fit(o3, X, pk, rng)
            except Exception as e:                           # an analysis problem must never end a long run
                log(f"  [bcc fit failed at t {t:.0f}: {e!r}]")
        if fit:
            if state["R_ref"] is None:
                state["R_ref"] = fit["R"]
            rr, Rc = disorientation(state["R_ref"], fit["R"])
            rp = disorientation(state["R_prev"], fit["R"])[0] if state["R_prev"] is not None else None
            state["R_prev"] = Rc
            rec.update(bcc_corr=round(fit["corr"], 3), bcc_free=round(fit["free"], 3), bcc_amp=[round(x, 2) for x in fit["amp"]], rot_ref_deg=round(rr, 2),
                       rot_prev_deg=None if rp is None else round(rp, 2), bcc_R=[round(float(x), 4) for x in Rc.ravel()])
        else:
            rec.update(bcc_corr=None, bcc_free=None, bcc_amp=None, rot_ref_deg=None, rot_prev_deg=None, bcc_R=None)
        rec["min"] = round((time.time() - t0) / 60, 2)
        ck.append(rec)
        X_all.append(X.astype(np.float16)); t_all.append(t)
        perf["ana_s"] += time.time() - ta
        perf["rss_mb"] = max(perf["rss_mb"], rss_mb())
        try:
            perf["mps_mb"] = max(perf["mps_mb"], torch.mps.driver_allocated_memory() / 1e6) if dev.type == "mps" else 0.0
        except Exception:
            pass
        f = lambda x, fmt: "  -  " if x is None else format(x, fmt)
        log(f"  {tag} t {rec['t']:6d} | g {g_now:.3f} | rank {rk} ({npk} strong peaks) | sd {sd:.3f} | v {f(rec['speed'], '.4f')} "
            f"({f(rec['ang_tilt_deg'], '.1f')} deg from bias, q {f(rec['vq'], '.2f')}) | bcc r {f(rec['bcc_corr'], '.2f')} free {f(rec['bcc_free'], '.2f')} "
            f"rot {f(rec['rot_ref_deg'], '.1f')}/{f(rec['rot_prev_deg'], '.1f')} deg | nonmono {rec['nonmono']:.3f} | {rec['min']} min")
        write_json(done=False)
        return X

    def summary():
        c = [r for r in ck if r["t"] > 0]
        if not c:
            return {}
        isb = [r["rank"] == 3 and r["n_peaks"] == 6 for r in c]
        med = lambda key: None if not [r[key] for r in c if r.get(key) is not None] else float(np.median([r[key] for r in c if r.get(key) is not None]))
        lost = next((r["t"] for r, ok in zip(c, isb) if not ok), None)
        trail = 0
        for ok in reversed(isb):
            if not ok:
                break
            trail += 1
        return dict(n_checkpoints=len(c), frac_bcc_class=float(np.mean(isb)), frac_rank3=float(np.mean([r["rank"] == 3 for r in c])),
                    t_first_not_bcc=lost, trailing_bcc_checkpoints=trail, final_rank=c[-1]["rank"], final_peaks=c[-1]["n_peaks"], final_sd=c[-1]["sd"],
                    speed_median=med("speed"), ang_tilt_median_deg=med("ang_tilt_deg"), bcc_corr_median=med("bcc_corr"), bcc_free_median=med("bcc_free"),
                    rot_ref_last_deg=c[-1].get("rot_ref_deg"), nonmono_median=med("nonmono"))

    def write_json(done):
        out = dict(tag=tag, args=vars(a), wavelength=o3.LAM, shape=[Nz, Nx, Nx], block_shape=[s.stop - s.start for s in box], tilt_vec_zyx=tilt_vec.tolist(),
                   J_a=Ja, loop_gain_ramp=[a.ramp_from, ramp_to, a.ramp_T] if a.init == "ramp" else None, checkpoints=ck, summary=summary(),
                   perf=dict(ms_per_step=1000 * perf["sim_s"] / max(1, perf["steps_timed"]), min_per_100tau=perf["sim_s"] / 60 / max(1e-9, perf["steps_timed"] * DT / 100),
                             analysis_s_per_checkpoint=perf["ana_s"] / max(1, len(ck)), peak_rss_mb=round(perf["rss_mb"]), mps_driver_mb_max=round(perf["mps_mb"])),
                   done=done, stopped=stop["reason"], wall_min=round((time.time() - t0) / 60, 2))
        json.dump(clean(out), open(base + ".json.tmp", "w"))
        os.replace(base + ".json.tmp", base + ".json")

    def term(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, term)
    n_done = [0]
    next_ck = 0
    try:
        if 0 in need:
            snaps[0] = u[box].cpu().numpy()
        checkpoint(0, u)
        t_seg = time.time()
        sqdt = math.sqrt(DT)
        for s in range(steps):
            g = g_of_t(s * DT) + Ja
            c = conv(u, Kh)
            arg = g * c + a.beta * c * c
            if Ja:
                arg = arg - Ja * ad
            u = u + DT * (-u + taper * torch.tanh(arg)) + a.noise * sqdt * torch.randn_like(u) * taper     # open3d.py's update (+ adaptation)
            if Ja:
                ad = ad + (DT / a.taua) * (u - ad)             # open_learn.py: the adaptation variable follows the new activity
            n_done[0] = s + 1
            if n_done[0] in need:
                snaps[n_done[0]] = u[box].cpu().numpy()
            if n_done[0] == ck_steps[next_ck]:
                sync()
                perf["sim_s"] += time.time() - t_seg
                perf["steps_timed"] = n_done[0]
                X = checkpoint(n_done[0], u)
                if not np.isfinite(X).all():
                    stop["reason"] = "non-finite activity"
                    log("  activity is no longer finite: stopping")
                    break
                lim = (ck_steps[next_ck + 1] - int(round((a.vel_n - 1) * a.vel_dt / DT))) if next_ck + 1 < len(ck_steps) else steps + 1
                for k in [k for k in snaps if k < lim]:
                    del snaps[k]
                next_ck += 1
                t_seg = time.time()
    except KeyboardInterrupt:
        stop["reason"] = f"interrupted at t {n_done[0] * DT:.0f}"
        log(f"  interrupted at t {n_done[0] * DT:.0f}: saving what there is")
    finally:
        sync()
        np.savez_compressed(base + ".npz", X=u[box].cpu().numpy().astype(np.float16), X_all=np.array(X_all), t_all=np.array(t_all),
                            u_full=u.cpu().numpy().astype(np.float16), t_end=n_done[0] * DT)
        done = stop["reason"] == "finished"
        write_json(done=done)
        logf.write(f"summary: {json.dumps(clean(summary()))}\n")
        log(f"{tag}: {stop['reason']}, {n_done[0] * DT:.0f} tau in {(time.time() - t0) / 60:.1f} min; {1000 * perf['sim_s'] / max(1, perf['steps_timed']):.1f} ms/step "
            f"({perf['sim_s'] / 60 / max(1e-9, perf['steps_timed'] * DT / 100):.2f} min per 100 tau); analysis {perf['ana_s'] / max(1, len(ck)):.1f} s per checkpoint; "
            f"peak RSS {perf['rss_mb']:.0f} MB, MPS driver memory {perf['mps_mb']:.0f} MB")
        log(f"{tag}: wrote {base}.json / .log / .npz")
        logf.close()


if __name__ == "__main__":
    main()
