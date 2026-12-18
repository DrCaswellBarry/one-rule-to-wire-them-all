"""q2s_lib.py: the sheet of the two-length-scale test, a batched integrator and the start fields.

Serves Figure S8F to S8L and Methods, Two length scales. It builds the paper's open sheet (opensheet.Sheet: taper, zero-padded FFT
convolution) with a replaceable coupling kernel, a batched integrator that is the dynamics of open_map_gpu.run_batch and open_basin.py
written once, the start fields of open_basin.py, and the two-length-scale twelvefold quasipatterns.

    tau du/dt = -u + taper * tanh(g c + beta c^2 - J_a a) + noise * taper * xi,    c = K(. - delta) * u,   tau_a da/dt = -a + u
    (loop gain measured from the adapted threshold: the drive uses g + J_a, J_a = m / tau_a; as open_learn.py / open_map_gpu.run_batch)

Geometries:  'disc'    smooth-edged disc, L 200, M 60, N 320, analysis interior the 140 x 140 square inscribed in the full-amplitude disc
                       (open_basin.py, open_map_recipe.py, Figures 1B and S8)
             'square'  raised-cosine square, L 200, M 20, N 240, analysis interior 200 x 200 (open_map_gpu.py map mode defaults)
             'disc20' (smooth disc with M 20) and 'square60' (raised-cosine square with M 60): edge variants used to separate taper
             width from shape
Inputs: none. Outputs: none of its own. It is imported by q2s_run.py, not run.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import math
import time
import numpy as np
import torch
import scipy.fft as sfft
import opensheet as O

DEV = O.DEV
LAM = 19.6
K1 = 1.0 / LAM
QRATIO = 2.0 * math.cos(math.radians(15.0))
K2 = QRATIO * K1


# ------------------------------------------------------------------------------------------------ sheet with a custom coupling
def set_kernel(S, K):
    """Replace the coupling of an opensheet.Sheet by the (odd x odd, numpy) kernel K, applied by zero-padded linear convolution."""
    kh, kw = K.shape
    S.FS = sfft.next_fast_len(S.N + kh - 1, real=True)
    kp = np.zeros((S.FS, S.FS))
    kp[:kh, :kw] = K
    kp = np.roll(kp, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    Kh = np.fft.rfft2(kp)
    S._Kh0 = Kh
    S._ky = np.fft.fftfreq(S.FS)[:, None]
    S._kx = np.fft.rfftfreq(S.FS)[None, :]
    S.Kh = torch.tensor(Kh, dtype=torch.complex64, device=S.dev)


def make_sheet(geom="disc", kernel=None, tilt=0.0, angle=0.0):
    if geom == "disc":
        S = O.Sheet(200, 60, tilt, angle, shape="smooth", geom="disc")
    elif geom == "square":
        S = O.Sheet(200, 20, tilt, angle, shape="cos", geom="square")
    elif geom == "disc20":                              # edge variants, to separate the effect of the taper width from that of the shape
        S = O.Sheet(200, 20, tilt, angle, shape="smooth", geom="disc")
    elif geom == "square60":
        S = O.Sheet(200, 60, tilt, angle, shape="cos", geom="square")
    else:
        raise ValueError(geom)
    if kernel is not None:
        set_kernel(S, kernel)
        S.set_tilt(tilt, angle)
    return S


# ------------------------------------------------------------------------------------------------ integrator
def integrate(S, U0, g, beta, T=1500.0, dt=0.1, noise=0.02, m=0.0, taua=50.0, seed=3, snap_t=(), log=None, log_every=500.0, kicks=()):
    """Euler-Maruyama as open_basin.py (m = 0) and open_map_gpu.run_batch (m > 0). U0: (B, N, N) numpy start fields (not yet tapered);
    g, beta: floats (shared by the batch) or arrays of length B (one value per start). Returns the final interior (B, n, n) float64 and {t: interior float16} at the times snap_t."""
    U = torch.tensor(np.asarray(U0), dtype=torch.float32, device=S.dev) * S.taper
    Ja = m / taua
    B = U.shape[0]

    def per(v):                                   # a float (shared) stays a Python float, as in open_basin.py; an array becomes (B, 1, 1)
        if np.ndim(v) == 0:
            return float(v)
        v = np.asarray(v, dtype=np.float64)
        return float(v[0]) if np.all(v == v[0]) else torch.tensor(v, dtype=torch.float32, device=S.dev)[:, None, None]
    g, beta = per(g), per(beta)
    gg = g + Ja
    A = torch.zeros_like(U) if Ja else None
    torch.manual_seed(seed)
    sq = math.sqrt(dt)
    steps = int(round(T / dt))
    want = {int(round(t / dt)): t for t in snap_t}
    kick_at = {int(round(t / dt)): amp for t, amp in kicks}          # one-off white-noise perturbations (a test of attractor stability)
    snaps = {}
    t0 = time.time()
    le = int(round(log_every / dt))
    for s in range(steps):
        c = S.conv(U)
        if Ja:
            U = U + dt * (-U + S.taper * torch.tanh(gg * c + beta * c * c - Ja * A)) + noise * sq * torch.randn_like(U) * S.taper
            A = A + (dt / taua) * (U - A)
        else:
            U = U + dt * (-U + S.taper * torch.tanh(gg * c + beta * c * c)) + noise * sq * torch.randn_like(U) * S.taper
        if (s + 1) in kick_at:
            U = U + kick_at[s + 1] * torch.randn_like(U) * S.taper
        if (s + 1) in want:
            snaps[want[s + 1]] = U[:, S.interior, S.interior].float().cpu().numpy().astype(np.float16)
        if log and (s + 1) % le == 0:
            log(f"      t {(s + 1) * dt:7.0f}  interior s.d. {[round(float(v), 3) for v in U[:, S.interior, S.interior].std(dim=(1, 2)).cpu().numpy()[:6]]}  ({time.time() - t0:.0f} s)")
    return U[:, S.interior, S.interior].cpu().numpy().astype(np.float64), snaps


# ------------------------------------------------------------------------------------------------ start fields
def _grid(N):
    return np.mgrid[0:N, 0:N].astype(np.float64)


def waves(yy, xx, k, angles_deg, phases, amp):
    return amp * sum(np.cos(2 * np.pi * k * (xx * math.cos(math.radians(t)) + yy * math.sin(math.radians(t))) + q) for t, q in zip(angles_deg, phases))


def q12_field(yy, xx, th0, ph6, amp, centred=False, a1=1.0, a2=1.0, sign=1):
    """Two-ring twelvefold quasipattern (Lifshitz-Petrich structure): 12 wavevectors of length k1 at 30 deg spacing (6 directions over a
    half-plane, phases ph6) and 12 of length q k1 at the 15 deg offsets, each the sum of the two neighbouring ring-1 wavevectors
    (k_m + k_{m+1}) with the phase the quadratic term locks it to (phi_m + phi_{m+1}; for m = 5, k_6 = -k_0 so phi_5 - phi_0); sign = -1 adds pi
    (the locking found for the self-organised quasipattern at beta 0, where the cubic term does the locking: see q2s_triad.py).
    Total variance equals that of a single-ring start of amplitude `amp` (as open_basin.py's quasi12: 6 waves of amp / 6)."""
    ph = np.zeros(6) if centred else np.asarray(ph6)
    a = amp / 6 / math.sqrt(2)
    f = waves(yy, xx, K1, [th0 + 30 * j for j in range(6)], ph, a * a1)
    psi = [ph[j] + ph[j + 1] for j in range(5)] + [ph[5] - ph[0]]
    if sign < 0:                                   # the opposite locking: ring-2 phases shifted by pi
        psi = [q + math.pi for q in psi]
    f = f + waves(yy, xx, K2, [th0 + 15 + 30 * j for j in range(6)], psi, a * a2)
    return f


def basin_starts(N, seeds=(1, 2)):
    """The twelve starts of open_basin.py (same generator calls in the same order): noise, stripes, honeycomb, squares, quasi12,
    random8, for each seed ('honeycomb' is the code's word for a hexagonal lattice). Returns a list of (kind, seed, field)."""
    yy, xx = _grid(N)
    kc = 1.0 / LAM
    out = []
    for sd in seeds:
        rng = np.random.default_rng(100 + sd)
        th0 = float(rng.uniform(0, 180))
        ph = lambda n_: rng.uniform(0, 2 * np.pi, n_)
        out += [("noise", sd, 0.1 * rng.standard_normal((N, N))),
                ("stripes", sd, waves(yy, xx, kc, [th0], ph(1), 0.4)),
                ("honeycomb", sd, waves(yy, xx, kc, [th0, th0 + 120, th0 + 240], [0, 0, 0], 0.4 / 3)),
                ("squares", sd, waves(yy, xx, kc, [th0, th0 + 90], ph(2), 0.4 / 2)),
                ("quasi12", sd, waves(yy, xx, kc, [th0 + 30 * j for j in range(6)], ph(6), 0.4 / 6)),
                ("random8", sd, waves(yy, xx, kc, list(rng.uniform(0, 180, 8)), ph(8), 0.4 / 8))]
    return out


def starts(N, kinds, seeds=(1, 2), amp=0.4):
    """Start fields for the two-scale runs; the generator calls for the noise, hexagonal-lattice and single-ring quasi12 (here 'q1') starts are
    those of open_basin.py, so they are the same fields as in the paper's ceiling test. kinds from:
      noise    0.1 white noise (as open_basin.py)
      hex1     ideal hexagonal lattice at k1 (as open_basin.py's honeycomb)
      hex2     ideal hexagonal lattice at k2
      bands1   ideal stripes at k1 (random phase and orientation as open_basin.py's stripes)
      squares  ideal squares at k1 (two waves at 90 deg, as open_basin.py); random8: eight waves at random angles on ring 1 (as open_basin.py)
      q1       twelvefold quasipattern, 12 waves on ring 1 (open_basin.py's quasi12)
      q2       twelvefold quasipattern, 12 waves on ring 2 (directions at the 15 deg offsets)
      q12      two-ring twelvefold quasipattern (ring-1 phases random, ring-2 phases locked to the triad sums)
      q12c     the same with all phases zero (the hexagonal-triad phase sums Theta = 0: the quadratic term's preferred phasons)
      q12n     as q12 with the ring-2 phases shifted by pi (the triad phase Psi = pi that the self-organised quasipattern shows at beta 0)
      q12cn    as q12c with the ring-2 phases shifted by pi
      q12h     q12 at 3 x the total amplitude (nearer the saturated amplitude); q12nh the same for q12n
    Returns a list of (kind, seed, field)."""
    yy, xx = _grid(N)
    kc = 1.0 / LAM
    out = []
    for sd in seeds:
        rng = np.random.default_rng(100 + sd)
        th0 = float(rng.uniform(0, 180))
        ph = lambda n_: rng.uniform(0, 2 * np.pi, n_)
        noise = 0.1 * rng.standard_normal((N, N))
        ph_stripes = ph(1)
        ph_squares = ph(2)
        ph6 = ph(6)
        ang8 = list(rng.uniform(0, 180, 8))             # the random-eight start of open_basin.py (draws in the same order)
        ph8 = ph(8)
        for kd in kinds:
            if kd == "noise":
                f = noise
            elif kd == "bands1":
                f = waves(yy, xx, kc, [th0], ph_stripes, amp)
            elif kd == "hex1":
                f = waves(yy, xx, kc, [th0, th0 + 120, th0 + 240], [0, 0, 0], amp / 3)
            elif kd == "hex2":
                f = waves(yy, xx, K2, [th0, th0 + 120, th0 + 240], [0, 0, 0], amp / 3)
            elif kd == "q1":
                f = waves(yy, xx, kc, [th0 + 30 * j for j in range(6)], ph6, amp / 6)
            elif kd == "squares":
                f = waves(yy, xx, kc, [th0, th0 + 90], ph_squares, amp / 2)
            elif kd == "random8":
                f = waves(yy, xx, kc, ang8, ph8, amp / 8)
            elif kd == "q2":
                f = waves(yy, xx, K2, [th0 + 15 + 30 * j for j in range(6)], ph6, amp / 6)
            elif kd == "q12":
                f = q12_field(yy, xx, th0, ph6, amp)
            elif kd == "q12c":
                f = q12_field(yy, xx, th0, ph6, amp, centred=True)
            elif kd == "q12n":
                f = q12_field(yy, xx, th0, ph6, amp, sign=-1)
            elif kd == "q12cn":
                f = q12_field(yy, xx, th0, ph6, amp, centred=True, sign=-1)
            elif kd == "q12nh":
                f = q12_field(yy, xx, th0, ph6, 3 * amp, sign=-1)
            elif kd == "q12h":
                f = q12_field(yy, xx, th0, ph6, 3 * amp)
            else:
                raise ValueError(kd)
            out.append((kd, sd, f))
    return out
