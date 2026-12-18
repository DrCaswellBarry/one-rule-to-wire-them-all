"""Two-fold against six-fold angular structure of phase similarity, with matched nulls (Figure S9A to S9C).

Angular structure of phase similarity: two-fold (the banded map of a ring) against six-fold (the lattice map of a torus), with a
lattice-preserving null for the two-fold test and a band-preserving null for the six-fold test (Figure S9A to S9C; Methods, Angular
structure).

What is predicted. A sheet that learns a ring leaves a banded map: the preferred direction is a plane wave phi = k.x (periodic along
one anatomical axis, constant along the other). A sheet that learns a torus leaves a lattice map: grid phase phi = (k1.x, k2.x) with
three wavevectors at 60 degrees (k3 = k2 - k1). The phase similarity of a pair of cells at displacement d = r (cos t, sin t) is

    band     S(d) = cos(k.d)                    = J0(kr) + 2 sum_n (-1)^n J_2n(kr) cos(2n(t - t0))
    lattice  S(d) = (1/3) sum_q cos(k_q.d)      = J0(kr) - 2 J6(kr) cos(6(t - t0)) + 2 J12(kr) cos(12(t - t0)) ...

(Jacobi-Anger; checked numerically in the validation block below). Two facts drive the analysis.
  (1) The radial average of both is J0 (trough 0.61 lambda, recovery 1.12 lambda), so only the angular structure separates them. A
      band has harmonics m = 2, 4, 6, 8 ...; a lattice has m = 6, 12 ... and no m = 2 or 4.
  (2) The m = 6 amplitude, 2|J6(kr)|, is identical for the two maps (0.08 at 0.61 lambda, 0.67 at 1.1 lambda). Six-fold power by
      itself therefore cannot reject a band-preserving null. What separates the lattice from a band is the absence of m = 2 (and
      4) power, and six-fold structure counts as evidence for a lattice only relative to the two-fold power a band would carry at
      the same radius. Both tests are built on this.

Measurement model (`micromap_model.py`, read from `micromap_model.json`). Cells at random in fields matched to Gu et al. (2018) (17
fields of 410 x 410 um, 35 cells each, 10,115 pairs) and to Heys, Rangarajan and Dombeck (2014) (16 fields of 375 x 298 um, 259
cells, Poisson cell counts, pairs > 20 um); each field has its own random map orientation. The phase of a cell is the map phase at
its developmental position (soma displaced by a Gaussian of standard deviation sigma_x per axis), plus wrapped Gaussian estimation
noise sigma_phi (0.343 rad, calibrated to Gu's r^2 = 0.71) per phase component, and a fraction pi of cells has random phase. Noise
levels: the ridge values of `micromap_model.json` (all-mixture, half-half, all-jitter), and G x 2 ("lower noise") and G / 2 ("higher
noise") along the same three ridge directions, where G is the jitter-and-mixture factor; sigma_x scales with lambda (the same
fraction of a wavelength, as in `micromap_model.py`).

Statistics (rotation invariant, since the map axes are unknown in real data). For every field and every distance shell (trough shell
0.45 to 0.75 lambda, recovery shell 0.95 to 1.25 lambda), pairs at displacement angle t (defined modulo pi) give

    c_m   = (1/N) sum_pairs (S - Sbar) exp(i m t)             P_m   = 4 |c_m|^2          (raw power = amplitude^2)
    rho_m = P_m / (2 V),  V = (1/N) sum_pairs (S - Sbar)^2     (fraction of the shell's similarity variance carried by the
                                                                m-th harmonic; pure noise gives about 2/N)

pooled over the fields of a dataset with weights N (fields with fewer than 10 pairs in the shell are dropped; a dataset needs 3
fields). rho_m is the primary statistic: raw power is not comparable between a ring (one phase, cosine similarity, variance 1/2 for
random phases) and a torus (three-phase mean, variance 1/6), so a raw-power two-fold test against a lattice null detects even
structureless data (shown in the random-phase control; the raw versions are kept in the JSON for comparison).
  Two-fold test  T2 = rho_2 in the trough shell (secondary: recovery shell; sum of both). Null = lattice maps, same lambda, noise
                 and sampling. Reject if T2 exceeds the 95th percentile of the null. Detection power = fraction of banded datasets
                 rejected; false-positive rate = fraction of an independent set of lattice datasets rejected.
  Six-fold test  E6' = rho_6 - rho_2 - rho_4 in the recovery shell (variants: E6 = rho_6 - rho_2; both shells; rho_6 alone). At the
                 recovery shell a band's variance splits about 0.30 / 0.10 / 0.43 over m = 2 / 4 / 6 (noise-free), so E6' stays close
                 to zero for a band whatever the noise (noise adds the same floor to the three fractions), while a lattice puts
                 about 0.98 of its variance in m = 6. E6 = rho_6 - rho_2 alone is not noise-robust (a band's E6 is +0.14 noise-free)
                 and is kept as a variant. Null = band maps, same lambda, noise and sampling. Power = fraction of lattice datasets
                 rejected; false-positive rate = fraction of an independent set of banded datasets rejected.
Intervals: 95% percentile bootstrap over the simulated datasets, resampling the calibration null (so the threshold moves), the
alternative and the validation null together.

Applying the tests to a real dataset (not done here):
  1. estimate lambda and the profile amplitude from the pooled radial profile (J0 fit, as `estimate_lambda` below);
  2. place the shells at 0.6 and 1.1 x the estimate of lambda; compute rho_2, rho_4, rho_6 per field and pool: T2 and E6';
  3. build both nulls by parametric bootstrap at the observed cell positions: lattice and band maps at the estimated lambda with
     (sigma_x, pi, sigma_phi) set so that the simulated radial amplitude matches the observed one (all three ridge points), pushed
     through the same pipeline (lambda re-estimated in every simulated dataset);
  4. reject at the 95th percentile of the matching null; for intervals on the observed statistic bootstrap fields (or animals),
     never pairs.

The defaults are not the settings of the saved record. The record `angular_structure_v2.json` was made at the amplitude of the Gu and
Heys forward models (G = 0.18), at lambda = 210 um only, with the output suffix `_v2` and no panel letter, set through the
environment variables AS_G_FIT, AS_LAMBDAS, AS_TAG and AS_PANEL_LETTER; without them the amplitude is the fitted one in
`micromap_model.json` and lambda is 212 and 312 um.

Inputs: `micromap_model.json`; for the learned maps, `open_phasemap_<tag>_W_image.npz` of the learned tori.
Outputs, in OUT_DIR (the stem carries the suffix of AS_TAG and `_quick` for a quick run): `angular_structure<suffix>.json` (every
number), `angular_structure<suffix>.png` (diagnostic figure), `angular_structure_panel<suffix>.png` (the compact panel) and
`angular_structure<suffix>.log` (the printout).
Commands (from the repository root; the first is the paper's):
    AS_G_FIT=0.18 AS_LAMBDAS=210 AS_TAG=_v2 AS_PANEL_LETTER="" python analysis/angular_structure.py      (3.8 min on 6 workers; --workers N)
    python analysis/angular_structure.py --quick                                                          smoke test at small counts
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, json, time, hashlib, argparse, math
import numpy as np
import multiprocessing as mp
from scipy.special import jv, j0
from scipy.stats import rankdata



def P(name):
    return paths.out(name)


# ---------------------------------------------------------------------------------------------------------------
# Model parameters from micromap_model.json (never retyped)
# ---------------------------------------------------------------------------------------------------------------
MM = json.load(open(paths.rec("micromap_model.json")))
SIGMA_PHI = float(MM["sigma_phi"]["rad"])
F_PHI = float(MM["sigma_phi"]["factor"])                 # amplitude factor of the lattice similarity from phase noise
LAM_GU = float(MM["fit"]["lambda_um"])
G_FIT = float(MM["fit"]["G_jitter_mixture"])             # (1 - pi)^2 exp(-k^2 sigma_x^2) at the fitted amplitude
A_FIT = float(MM["fit"]["A_total"])
# AS_G_FIT / AS_LAMBDAS / AS_TAG override the amplitude, wavelengths and output suffix (set in the environment so that spawned
# workers see them); the paper's run used the amplitude of the Gu and Heys forward models (G = 0.18)
if os.environ.get("AS_G_FIT"):
    G_FIT = float(os.environ["AS_G_FIT"]); A_FIT = G_FIT * F_PHI
TAG = os.environ.get("AS_TAG", "")
RIDGE_JSON = MM["fit"]["ridge"]                          # all-mixture, half-half, all-jitter at lambda = LAM_GU
RIDGE_FRAC = {"all-mixture": 0.0, "half-half": 0.5, "all-jitter": 1.0}
RIDGE_NAMES = [r["name"] for r in RIDGE_JSON]
LAMBDAS = [float(x) for x in os.environ.get("AS_LAMBDAS", "212,312").split(",")]   # default: Heys's trough and Gu's range
NOISE_LEVELS = {"lower": 2.0, "fitted": 1.0, "higher": 0.5}   # multiplier of G (jitter-and-mixture factor)

GU = dict(name="Gu-like", fov=(410.0, 410.0), n_fov=17, cells=35, poisson=False, min_pair=0.0)
HEYS = dict(name="Heys-like", fov=(375.0, 298.0), n_fov=16, cells=259 / 16, poisson=True, min_pair=20.0)
DESIGNS = {"Gu-like": GU, "Heys-like": HEYS}

SHELL_CENTRES = (0.60, 1.10)          # trough 0.61 lambda, recovery 1.12 lambda
SHELL_HW = 0.15                       # half-width in lambda
SHELL_NAMES = ("trough", "recovery")
HARMONICS = (2, 4, 6)
NMIN_PAIRS = 10                       # pairs per field and shell
NMIN_FIELDS = 3
BASE_SEED = "angular_structure_2026-10-27"


def seed_from_key(key):
    return int(hashlib.sha256((BASE_SEED + "|" + key).encode()).hexdigest()[:8], 16)


def hex_K(lam):
    """Rows k1, k2 (60 degrees apart, |k| = 2 pi / lambda); k3 = k2 - k1 is the third family."""
    k = 2 * np.pi / lam
    return np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]]) * k


def noise_params(lam, G, frac):
    """(sigma_x in um, pi) for a jitter-and-mixture factor G = (1 - pi)^2 exp(-k^2 sigma_x^2) at ridge position frac
    (0 all mixture, 1 all jitter) and wavelength lam. At G = G_FIT it reproduces the micromap_model.json ridge."""
    k = 2 * np.pi / lam
    sx = frac * np.sqrt(-np.log(G)) / k
    pi = 1.0 - np.sqrt(G / np.exp(-(k * sx) ** 2))
    return float(sx), float(max(pi, 0.0))


def profile_amplitudes(G):
    """Amplitude of the radial J0 profile for lattice (phase-noise factor F_PHI) and for a band (exp(-sigma_phi^2))."""
    return G * F_PHI, G * math.exp(-SIGMA_PHI ** 2)


# ---------------------------------------------------------------------------------------------------------------
# Simulation of pair similarity and the harmonic statistics
# ---------------------------------------------------------------------------------------------------------------
def _gen_pairs(rng, design, lam, kind, sx, pi, sphi, D, strain=None, warp=None, permute=False, fixed_rot=False):
    """D datasets of F fields. Returns pair distances d (D,F,Pn), unit direction u = exp(i t) (D,F,Pn), similarity S,
    and the validity mask of pairs. kind 'lattice' (three-phase mean cosine) or 'band' (one phase, cosine).
    strain: axis ratio q of a uniaxial area-preserving strain fixed in the anatomical frame (the map has a random
    orientation relative to it); warp: (rms um, correlation um) smooth displacement field of the developmental map."""
    F = design["n_fov"]
    if design["poisson"]:
        nc = np.maximum(rng.poisson(design["cells"], size=(D, F)), 4)
        nmax = int(nc.max())
    else:
        nc = np.full((D, F), design["cells"])
        nmax = design["cells"]
    fov = np.array(design["fov"])
    x = rng.random((D, F, nmax, 2)) * fov
    valid = np.arange(nmax)[None, None, :] < nc[:, :, None]
    rot = np.zeros((D, F)) if fixed_rot else rng.uniform(0, 2 * np.pi, (D, F))
    R = np.empty((D, F, 2, 2))
    c, s = np.cos(rot), np.sin(rot)
    R[..., 0, 0] = c; R[..., 0, 1] = -s; R[..., 1, 0] = s; R[..., 1, 1] = c
    if strain is not None:
        R = R @ np.diag([np.sqrt(strain), 1.0 / np.sqrt(strain)])
    xdev = x - sx * rng.standard_normal(x.shape)
    if warp is not None:
        amp, ell = warp
        Q = 4
        ga = rng.uniform(0, 2 * np.pi, (D, F, Q)); va = rng.uniform(0, 2 * np.pi, (D, F, Q))
        psi = rng.uniform(0, 2 * np.pi, (D, F, Q))
        g = (2 * np.pi / ell) * np.stack([np.cos(ga), np.sin(ga)], -1)           # (D,F,Q,2)
        v = np.stack([np.cos(va), np.sin(va)], -1)
        arg = np.einsum("dfnc,dfqc->dfnq", x, g) + psi[:, :, None, :]
        xdev = xdev + amp * np.sqrt(2.0 / Q) * np.einsum("dfnq,dfqc->dfnc", np.cos(arg), v)
    y = np.einsum("dfab,dfnb->dfna", R, xdev)
    phi = y @ hex_K(lam).T + sphi * rng.standard_normal(y.shape)
    if pi > 0:
        m = rng.random((D, F, nmax)) < pi
        phi = np.where(m[..., None], rng.uniform(0, 2 * np.pi, phi.shape), phi)
    if permute:
        keys = rng.random((D, F, nmax))
        keys[~valid] = 2.0
        order = np.argsort(keys, axis=2)
        phi = np.take_along_axis(phi, order[..., None], axis=2)
    iu, ju = np.triu_indices(nmax, 1)
    dphi = phi[:, :, iu, :] - phi[:, :, ju, :]
    dx = x[:, :, iu, :] - x[:, :, ju, :]
    d = np.hypot(dx[..., 0], dx[..., 1])
    pv = valid[:, :, iu] & valid[:, :, ju] & (d > design["min_pair"])
    if kind == "lattice":
        S = (np.cos(dphi[..., 0]) + np.cos(dphi[..., 1]) + np.cos(dphi[..., 1] - dphi[..., 0])) / 3
    else:
        S = np.cos(dphi[..., 0])
    u = (dx[..., 0] + 1j * dx[..., 1]) / np.maximum(d, 1e-9)
    return d, u, S, pv


LAM_GRID = np.exp(np.linspace(np.log(110.0), np.log(560.0), 70))       # candidate wavelengths for the J0 fit (um)
R_EDGES = np.arange(0.0, 601.0, 15.0)                                   # 15 um bins of pair distance for the radial profile


def estimate_lambda(cnt, sums):
    """Per-dataset wavelength from the pooled radial profile: weighted least-squares fit of a J0(2 pi r / lambda') + b over
    a grid of lambda' (amplitude a > 0), then a parabolic refinement of the sum of squares. cnt, sums: (D, nb) pair counts
    and summed similarity per 15 um bin. Returns (D,) wavelengths in um."""
    rc = 0.5 * (R_EDGES[:-1] + R_EDGES[1:])
    y = sums / np.maximum(cnt, 1)
    w = cnt.astype(float)
    Sw = w.sum(1); Sy = (w * y).sum(1); Syy = (w * y * y).sum(1)
    sse = np.full((cnt.shape[0], len(LAM_GRID)), np.inf)
    for j, lg in enumerate(LAM_GRID):
        f = j0(2 * np.pi * rc / lg)[None, :]
        Sf = (w * f).sum(1); Sff = (w * f * f).sum(1); Sfy = (w * f * y).sum(1)
        det = Sw * Sff - Sf ** 2
        a = (Sw * Sfy - Sf * Sy) / np.where(np.abs(det) < 1e-12, np.nan, det)
        b = (Sy - a * Sf) / np.maximum(Sw, 1)
        e = Syy - a * Sfy - b * Sy
        e = np.where(a > 0, e, np.inf)
        sse[:, j] = e
    jb = np.argmin(sse, axis=1)
    out = LAM_GRID[jb].copy()
    ok = (jb > 0) & (jb < len(LAM_GRID) - 1)
    idx = np.arange(len(jb))
    e0, e1, e2 = sse[idx, np.clip(jb - 1, 0, None)], sse[idx, jb], sse[idx, np.clip(jb + 1, None, len(LAM_GRID) - 1)]
    den = e0 - 2 * e1 + e2
    shift = np.where(ok & np.isfinite(den) & (den > 0), 0.5 * (e0 - e2) / np.where(den > 0, den, 1), 0.0)
    shift = np.clip(shift, -1, 1)
    step = np.log(LAM_GRID[1] / LAM_GRID[0])
    out = out * np.exp(shift * step)
    out[~np.isfinite(sse.min(1))] = np.nan
    return out


def sim_stats(rng, design, lam, kind, sx, pi, sphi, D, shell_lam=None, hw=SHELL_HW, est_lambda=False, **kw):
    """Harmonic statistics of D simulated datasets. Returns raw power (D,2,3) [shell, harmonic 2/4/6], variance
    fraction rho (D,2,3), mean pairs per field (D,2), the pair-weighted mean similarity per shell (D,2), and the
    wavelength estimated from the dataset's own radial profile (D, NaN unless est_lambda). Shell radii are
    (centre -/+ hw) x shell_lam (default lam; with est_lambda, the dataset's own estimate)."""
    d, u, S, pv = _gen_pairs(rng, design, lam, kind, sx, pi, sphi, D, **kw)
    sl = lam if shell_lam is None else shell_lam
    lam_hat = np.full(D, np.nan)
    if est_lambda:
        nb = len(R_EDGES) - 1
        bi = np.floor(d / 15.0).astype(np.int64)
        ok = pv & (bi < nb)
        flat = np.arange(D)[:, None, None] * nb + bi
        cnt = np.bincount(flat[ok], minlength=D * nb).reshape(D, nb)
        sums = np.bincount(flat[ok], weights=S[ok], minlength=D * nb).reshape(D, nb)
        lam_hat = estimate_lambda(cnt, sums)
        sl = np.where(np.isfinite(lam_hat), lam_hat, lam)[:, None, None]
    z2 = u * u
    zs = {2: z2, 4: z2 * z2, 6: z2 * z2 * z2}
    raw = np.full((D, 2, 3), np.nan); rho = np.full((D, 2, 3), np.nan)
    npf = np.zeros((D, 2)); sbar_pool = np.full((D, 2), np.nan)
    for si, ctr in enumerate(SHELL_CENTRES):
        w = (pv & (d >= (ctr - hw) * sl) & (d < (ctr + hw) * sl)).astype(float)
        N = w.sum(2); ok = N >= NMIN_PAIRS; Ns = np.maximum(N, 1)
        Sbar = (w * S).sum(2) / Ns
        Sc = (S - Sbar[..., None]) * w
        V = (Sc ** 2).sum(2) / Ns
        wt = np.where(ok, N, 0.0)
        nf = (wt > 0).sum(1)
        den = np.maximum(wt.sum(1), 1)
        for hi, mm in enumerate(HARMONICS):
            cm = (Sc * zs[mm]).sum(2) / Ns
            Pm = 4 * np.abs(cm) ** 2
            rm = Pm / np.maximum(2 * V, 1e-12)
            a = (wt * Pm).sum(1) / den
            b = (wt * rm).sum(1) / den
            a[nf < NMIN_FIELDS] = np.nan; b[nf < NMIN_FIELDS] = np.nan
            raw[:, si, hi] = a; rho[:, si, hi] = b
        npf[:, si] = N.mean(1)
        sb = (wt * Sbar).sum(1) / den
        sb[nf < NMIN_FIELDS] = np.nan
        sbar_pool[:, si] = sb
    return raw, rho, npf, sbar_pool, lam_hat


def run_sets(key, design_name, lam, kind, sx, pi, N, sphi=None, chunk=None, **kw):
    """N datasets in chunks, deterministic given key."""
    design = DESIGNS[design_name] if isinstance(design_name, str) else design_name
    sphi = SIGMA_PHI if sphi is None else sphi
    rng = np.random.default_rng(seed_from_key(key))
    chunk = chunk or (100 if design["name"] == "Gu-like" else 200)
    out = [[], [], [], [], []]
    done = 0
    while done < N:
        D = min(chunk, N - done)
        r = sim_stats(rng, design, lam, kind, sx, pi, sphi, D, **kw)
        for a, b in zip(out, r):
            a.append(b)
        done += D
    return tuple(np.concatenate(a) for a in out)


# ---------------------------------------------------------------------------------------------------------------
# Tests and bootstrap
# ---------------------------------------------------------------------------------------------------------------
# columns of the stat arrays: [:, shell (0 trough, 1 recovery), harmonic (0 m=2, 1 m=4, 2 m=6)]
TWO_FOLD = {
    "trough": lambda X: X[:, 0, 0],
    "recovery": lambda X: X[:, 1, 0],
    "both": lambda X: X[:, 0, 0] + X[:, 1, 0],
}
SIX_FOLD = {
    "recovery": lambda X: X[:, 1, 2] - X[:, 1, 0],
    "recovery_minus_rho4": lambda X: X[:, 1, 2] - X[:, 1, 0] - X[:, 1, 1],
    "both": lambda X: (X[:, :, 2] - X[:, :, 0]).sum(1),
    "rho6_alone_recovery": lambda X: X[:, 1, 2],
}
PRIMARY_TWO = "trough"
PRIMARY_SIX = "recovery_minus_rho4"        # E6' = rho_6 - rho_2 - rho_4 in the recovery shell
SECONDARY_SIX = "recovery"                   # E6 = rho_6 - rho_2 (harmonics 2 and 6 only)


def _clean(a):
    return np.where(np.isfinite(a), a, -np.inf)


def auc(alt, null):
    a = alt[np.isfinite(alt)]; b = null[np.isfinite(null)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    r = rankdata(np.r_[a, b])
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def eval_test(null_cal, alt, null_val, B, rng, q=0.95):
    """Reject when the statistic exceeds the q-quantile of null_cal. power = rejected fraction of alt; fpr = rejected
    fraction of the independent null_val. Percentile bootstrap (resampling all three sets) gives the 95% intervals."""
    nc = null_cal[np.isfinite(null_cal)]
    if len(nc) < 20 or not np.isfinite(alt).any():          # statistic undefined (too few pairs in the shell)
        nan = float("nan")
        return dict(threshold=nan, power=nan, fpr=nan, auc=nan, n_undefined_alt=int(np.sum(~np.isfinite(alt))), null_mean=nan,
                    null_q=[nan] * 3, alt_mean=nan, alt_q=[nan] * 3, threshold_ci=[nan, nan], power_ci=[nan, nan], fpr_ci=[nan, nan],
                    undefined=True)
    thr = float(np.quantile(nc, q))
    A_ = _clean(alt); V_ = _clean(null_val)
    out = dict(threshold=thr, power=float(np.mean(A_ > thr)), fpr=float(np.mean(V_ > thr)),
               auc=auc(alt, null_cal), n_undefined_alt=int(np.sum(~np.isfinite(alt))),
               null_mean=float(np.mean(nc)), null_q=[float(v) for v in np.quantile(nc, [0.025, 0.5, 0.975])],
               alt_mean=float(np.nanmean(alt)), alt_q=[float(v) for v in np.nanquantile(alt, [0.025, 0.5, 0.975])])
    if B > 0:
        i1 = rng.integers(0, len(nc), (B, len(nc)), dtype=np.int32)
        thr_b = np.quantile(nc[i1], q, axis=1)
        i2 = rng.integers(0, len(A_), (B, len(A_)), dtype=np.int32)
        pw_b = np.mean(A_[i2] > thr_b[:, None], axis=1)
        i3 = rng.integers(0, len(V_), (B, len(V_)), dtype=np.int32)
        fp_b = np.mean(V_[i3] > thr_b[:, None], axis=1)
        out["threshold_ci"] = [float(v) for v in np.percentile(thr_b, [2.5, 97.5])]
        out["power_ci"] = [float(v) for v in np.percentile(pw_b, [2.5, 97.5])]
        out["fpr_ci"] = [float(v) for v in np.percentile(fp_b, [2.5, 97.5])]
    return out


def eval_all(sets, B, rng, with_raw=True):
    """sets: dict L1, L2 (lattice), B1, B2 (band) -> (raw, rho, npf, sbar). Two-fold: calibrate on L1, power on B1, fpr
    on L2. Six-fold: calibrate on B2, power on L1, fpr on B1. Returns dict of test results."""
    res = {"two_fold": {}, "six_fold": {}}
    for nm, f in TWO_FOLD.items():
        res["two_fold"][nm] = eval_test(f(sets["L1"][1]), f(sets["B1"][1]), f(sets["L2"][1]), B, rng)
    for nm, f in SIX_FOLD.items():
        res["six_fold"][nm] = eval_test(f(sets["B2"][1]), f(sets["L1"][1]), f(sets["B1"][1]), B, rng)
    if with_raw:
        res["raw_power_variants"] = {
            "two_fold_trough_raw": eval_test(TWO_FOLD["trough"](sets["L1"][0]), TWO_FOLD["trough"](sets["B1"][0]),
                                             TWO_FOLD["trough"](sets["L2"][0]), B, rng),
            "six_fold_raw": eval_test(SIX_FOLD[PRIMARY_SIX](sets["B2"][0]), SIX_FOLD[PRIMARY_SIX](sets["L1"][0]),
                                      SIX_FOLD[PRIMARY_SIX](sets["B1"][0]), B, rng)}
    # joint outcome on the two held-out sets (L2 = true lattice, B1 = true band)
    thr2 = res["two_fold"][PRIMARY_TWO]["threshold"]; thr6 = res["six_fold"][PRIMARY_SIX]["threshold"]
    joint = {}
    for lab, S_ in (("true_lattice", sets["L2"]), ("true_band", sets["B1"])):
        a = _clean(TWO_FOLD[PRIMARY_TWO](S_[1])) > thr2
        b = _clean(SIX_FOLD[PRIMARY_SIX](S_[1])) > thr6
        joint[lab] = {"two_fold_only": float(np.mean(a & ~b)), "six_fold_only": float(np.mean(~a & b)),
                      "both": float(np.mean(a & b)), "neither": float(np.mean(~a & ~b))}
    res["joint_outcome"] = joint
    return res


def summ(a):
    a = a[np.isfinite(a)]
    return dict(mean=float(a.mean()), q=[float(v) for v in np.quantile(a, [0.025, 0.25, 0.5, 0.75, 0.975])])


def set_summary(raw, rho, npf, sbar, *_):
    out = {"rho": {}, "raw_power": {}, "pairs_per_field": {}, "mean_similarity": {}}
    for si, sn in enumerate(SHELL_NAMES):
        out["pairs_per_field"][sn] = float(npf[:, si].mean())
        out["mean_similarity"][sn] = summ(sbar[:, si])
        for hi, mm in enumerate(HARMONICS):
            out["rho"][f"m{mm}_{sn}"] = summ(rho[:, si, hi])
            out["raw_power"][f"m{mm}_{sn}"] = summ(raw[:, si, hi])
    return out


# ---------------------------------------------------------------------------------------------------------------
# Worker tasks
# ---------------------------------------------------------------------------------------------------------------
def level_params(lam, level, ridge):
    """Noise parameters of one (noise level, ridge point) at wavelength lam."""
    G = min(G_FIT * NOISE_LEVELS[level], 0.97)
    sx, pi = noise_params(lam, G, RIDGE_FRAC[ridge])
    return dict(G=G, sigma_x_um=sx, pi=pi, sigma_phi=SIGMA_PHI, A_lattice=profile_amplitudes(G)[0],
                A_band=profile_amplitudes(G)[1])


def task_main(args):
    """One configuration: four simulated sets (two lattice, two band), tests and bootstrap."""
    design_name, lam, level, ridge, N, B = args
    pr = level_params(lam, level, ridge)
    key = f"main|{design_name}|{lam}|{level}|{ridge}"
    sets = {}
    for nm, kind in (("L1", "lattice"), ("L2", "lattice"), ("B1", "band"), ("B2", "band")):
        sets[nm] = run_sets(f"{key}|{nm}", design_name, lam, kind, pr["sigma_x_um"], pr["pi"], N)
    rng = np.random.default_rng(seed_from_key(key + "|boot"))
    res = eval_all(sets, B, rng)
    res.update(dict(design=design_name, lambda_um=lam, noise_level=level, ridge=ridge, params=pr, N=N, B=B,
                    lattice_summary=set_summary(*sets["L1"]), band_summary=set_summary(*sets["B1"])))
    arrays = {k: (v[1].astype(np.float32), v[0].astype(np.float32)) for k, v in sets.items()}   # rho, raw
    return ("main", (design_name, lam, level, ridge)), res, arrays


def task_sweep(args):
    """Power against profile amplitude (half-half ridge)."""
    design_name, lam, G, N, B = args
    sx, pi = noise_params(lam, G, 0.5)
    key = f"sweep|{design_name}|{lam}|{G:.5f}"
    sets = {}
    for nm, kind in (("L1", "lattice"), ("L2", "lattice"), ("B1", "band"), ("B2", "band")):
        sets[nm] = run_sets(f"{key}|{nm}", design_name, lam, kind, sx, pi, N)
    rng = np.random.default_rng(seed_from_key(key + "|boot"))
    res = {"two_fold": {PRIMARY_TWO: eval_test(TWO_FOLD[PRIMARY_TWO](sets["L1"][1]), TWO_FOLD[PRIMARY_TWO](sets["B1"][1]),
                                              TWO_FOLD[PRIMARY_TWO](sets["L2"][1]), B, rng),
                        "recovery": eval_test(TWO_FOLD["recovery"](sets["L1"][1]), TWO_FOLD["recovery"](sets["B1"][1]),
                                              TWO_FOLD["recovery"](sets["L2"][1]), B, rng)},
           "six_fold": {PRIMARY_SIX: eval_test(SIX_FOLD[PRIMARY_SIX](sets["B2"][1]), SIX_FOLD[PRIMARY_SIX](sets["L1"][1]),
                                              SIX_FOLD[PRIMARY_SIX](sets["B1"][1]), B, rng),
                        SECONDARY_SIX: eval_test(SIX_FOLD[SECONDARY_SIX](sets["B2"][1]), SIX_FOLD[SECONDARY_SIX](sets["L1"][1]),
                                                 SIX_FOLD[SECONDARY_SIX](sets["B1"][1]), B, rng),
                        "both": eval_test(SIX_FOLD["both"](sets["B2"][1]), SIX_FOLD["both"](sets["L1"][1]),
                                          SIX_FOLD["both"](sets["B1"][1]), B, rng)},
           "raw_two_fold_trough": eval_test(TWO_FOLD[PRIMARY_TWO](sets["L1"][0]), TWO_FOLD[PRIMARY_TWO](sets["B1"][0]),
                                            TWO_FOLD[PRIMARY_TWO](sets["L2"][0]), B, rng)}
    return ("sweep", (design_name, lam, G)), dict(design=design_name, lambda_um=lam, G=G, sigma_x_um=sx, pi=pi,
                                                  A_lattice=profile_amplitudes(G)[0], A_band=profile_amplitudes(G)[1], N=N,
                                                  results=res), None


def task_robust(args):
    """Perturbed datasets for one scenario. kinds: list of (name, kind, kwargs for sim, lam_data) simulated at the
    central fitted noise (half-half ridge) with their own seeds; returns the rho / raw arrays."""
    scen_key, design_name, items, N = args
    out = {}
    for nm, kind, lam, sx, pi, kw in items:
        out[nm] = run_sets(f"rob|{scen_key}|{design_name}|{nm}", design_name, lam, kind, sx, pi, N, **kw)
    return ("robust", (scen_key, design_name)), {k: (v[1].astype(np.float32), v[0].astype(np.float32), v[4].astype(np.float32)) for k, v in out.items()}, None


def init_worker():
    try:
        os.nice(5)
    except Exception:
        pass


def _star(fn_args):
    fn, args = fn_args
    return fn(args)


# ---------------------------------------------------------------------------------------------------------------
# Theory and validation (noise-free, isotropic, large fields)
# ---------------------------------------------------------------------------------------------------------------
def shell_theory(kind, lo, hi, nr=300, nt=1440):
    """Noise-free expectation over a shell (radii in wavelengths, pair density proportional to r): the shell-mean
    similarity, the raw power P_m and the variance fraction rho_m of harmonics 2, 4, 6, and the Bessel amplitude
    2|J_m| at the shell centre."""
    r = np.linspace(lo, hi, nr)[:, None]
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)[None, :]
    k = 2 * np.pi
    dx, dy = r * np.cos(th), r * np.sin(th)
    if kind == "band":
        S = np.cos(k * dx)
    else:
        S = (np.cos(k * dx) + np.cos(k * (0.5 * dx + np.sqrt(3) / 2 * dy)) + np.cos(k * (-0.5 * dx + np.sqrt(3) / 2 * dy))) / 3
    w = np.broadcast_to(r, S.shape)
    sw = w.sum()
    sb = (w * S).sum() / sw
    V = (w * (S - sb) ** 2).sum() / sw
    out = dict(mean_similarity=float(sb), variance=float(V), J0_shell_mean=float((j0(k * r[:, 0]) * r[:, 0]).sum() / r.sum()))
    for m in HARMONICS:
        c = (w * (S - sb) * np.exp(1j * m * th)).sum() / sw
        out[f"P{m}"] = float(4 * abs(c) ** 2)
        out[f"rho{m}"] = float(4 * abs(c) ** 2 / (2 * V))
        out[f"amp{m}_at_centre"] = float(2 * abs(jv(m, k * 0.5 * (lo + hi))))
    return out


def validate_theory():
    """Simulated noise-free maps in large fields (4 fields of 10 x 10 wavelengths, 400 cells each) against the
    closed forms above."""
    lam = 100.0
    big = dict(name="validation-large", fov=(10 * lam, 10 * lam), n_fov=4, cells=400, poisson=False, min_pair=0.0)
    out = {"note": "noise-free, 4 fields x 400 cells in 10 x 10 wavelengths; closed forms from shell_theory (Jacobi-Anger)"}
    for kind in ("band", "lattice"):
        raw, rho, npf, sb, _ = run_sets(f"validate|{kind}", big, lam, kind, 0.0, 0.0, 6, sphi=0.0)
        rec = {}
        for si, (sn, ctr) in enumerate(zip(SHELL_NAMES, SHELL_CENTRES)):
            th = shell_theory(kind, ctr - SHELL_HW, ctr + SHELL_HW)
            rec[sn] = dict(theory=th,
                           simulated=dict(mean_similarity=float(np.mean(sb[:, si])),
                                          **{f"P{m}": float(np.mean(raw[:, si, hi])) for hi, m in enumerate(HARMONICS)},
                                          **{f"rho{m}": float(np.mean(rho[:, si, hi])) for hi, m in enumerate(HARMONICS)}),
                           pairs_per_field=float(np.mean(npf[:, si])))
        out[kind] = rec
    return out


def bessel_table():
    r = np.linspace(0.0, 1.6, 321)
    return dict(r_over_lambda=[float(v) for v in r],
                **{f"band_m{m}": [float(2 * abs(jv(m, 2 * np.pi * v))) for v in r] for m in (2, 4, 6, 8)},
                lattice_m6=[float(2 * abs(jv(6, 2 * np.pi * v))) for v in r],
                note="amplitude of the m-th angular harmonic of S(r, t): 2|J_m(2 pi r / lambda)| for a band (all even m) "
                     "and for a lattice (m = 6, 12 only; its m = 6 amplitude equals the band's)")


# ---------------------------------------------------------------------------------------------------------------
# The model's own learned tori (open_phasemap_*_W_image.npz): similarity of every cell to the centre cell
# ---------------------------------------------------------------------------------------------------------------
LEARNED_TAGS = [("L15hex_s21", "confirmatory set, weak adaptation and bias, seed 21"),
                ("L15hex_s39", "confirmatory set, weak adaptation and bias, seed 39"),
                ("dhex_t_s1", "bias alone, seed 1"),
                ("dhex_t_s4", "bias alone, seed 4"),
                ("dhex_ftsix_s1", "strong adaptation and bias, six-fold seeded, seed 1"),
                ("dhex_ftsix_s2", "strong adaptation and bias, six-fold seeded, seed 2"),
                ("dhex_tsix_s1", "bias alone, six-fold seeded, seed 1"),
                ("dscan_ft_i10", "scan run i10")]


def learned_maps():
    """Angular harmonics of the learned tori's similarity-to-centre images in the two shells. The image holds the
    similarity of every cell of the full-strength disc to ONE reference cell (the centre), so this is a single slice
    S(d) of the pair function, not a pair average: it shows the angular content of the learned map itself, free of
    the measurement model. Compared with the ideal lattice built from the network's own wavevectors on the same pixels."""
    out = {"note": "single reference cell (centre) slice of the pair function; amplitude_m = 2|mean((S - Sbar) exp(i m t))|; "
                   "rho_m = 2|c_m|^2 / V; 'floor' = mean amplitude of the odd harmonics 1, 3, 5, 7, 9, 11 (not carried by a "
                   "centro-symmetric map), i.e. the level of non-lattice structure in the image",
           "maps": {}}
    for tag, desc in LEARNED_TAGS:
        fz, fj = paths.rec(f"open_phasemap_{tag}_W_image.npz"), paths.rec(f"open_maps_{tag}_W.json")
        if not (os.path.exists(fz) and os.path.exists(fj)):
            continue
        z = np.load(fz)
        img = z["similarity_to_centre"].astype(float)
        lam = float(z["lam"]); c = z["centre"]
        info = json.load(open(fj))
        kv = np.array(info["wavevectors"])                         # cycles per unit, [y, x]
        n = img.shape[0]
        yy, xx = np.mgrid[0:n, 0:n]
        dy, dx = yy - c[0], xx - c[1]
        rr = np.hypot(dy, dx) / lam
        th = np.arctan2(dy, dx)
        ideal = np.mean([np.cos(2 * np.pi * (k[0] * dy + k[1] * dx)) for k in kv], axis=0)
        ideal_band = np.cos(2 * np.pi * (kv[0][0] * dy + kv[0][1] * dx))                # a banded map along the first wavevector
        rec = {"description": desc, "lambda_units": lam, "phase_error_median_deg": info.get("phase_error_median_deg"),
               "wavevectors_cycles_per_unit_yx": kv.tolist(), "shells": {}}
        for sn, ctr in zip(SHELL_NAMES, SHELL_CENTRES):
            sel = np.isfinite(img) & (rr >= ctr - SHELL_HW) & (rr < ctr + SHELL_HW)
            s = img[sel]; t = th[sel]; si = ideal[sel]
            s0 = s - s.mean(); i0 = si - si.mean()
            V = np.mean(s0 ** 2); Vi = np.mean(i0 ** 2)
            amp = {str(m): float(2 * abs(np.mean(s0 * np.exp(1j * m * t)))) for m in range(1, 13)}
            amp_i = {str(m): float(2 * abs(np.mean(i0 * np.exp(1j * m * t)))) for m in range(1, 13)}
            ib0 = ideal_band[sel] - ideal_band[sel].mean()
            amp_b = {str(m): float(2 * abs(np.mean(ib0 * np.exp(1j * m * t)))) for m in range(1, 13)}
            floor = float(np.mean([amp[str(m)] for m in (1, 3, 5, 7, 9, 11)]))
            rec["shells"][sn] = dict(
                n_pixels=int(sel.sum()), amplitude=amp, ideal_lattice_amplitude=amp_i, ideal_band_amplitude=amp_b, odd_harmonic_floor=floor,
                rho2=float(2 * abs(np.mean(s0 * np.exp(2j * t))) ** 2 / V), rho6=float(2 * abs(np.mean(s0 * np.exp(6j * t))) ** 2 / V),
                ratio_amp2_over_amp6=float(amp["2"] / amp["6"]),
                correlation_with_ideal_lattice=float(np.corrcoef(s, si)[0, 1]),
                m6_amplitude_over_ideal=float(amp["6"] / max(amp_i["6"], 1e-9)))
        out["maps"][tag] = rec
    return out


# ---------------------------------------------------------------------------------------------------------------
# Scenarios, robustness evaluation, summaries
# ---------------------------------------------------------------------------------------------------------------
CENTRAL = ("fitted", "half-half")
STRAINS = [1.1, 1.25, 1.5, 2.0]            # axis ratio of a uniaxial area-preserving strain fixed in the anatomical frame
WARPS = [0.03, 0.06, 0.10]                 # rms displacement of the developmental map / lambda (correlation length 2 lambda)
MISSET = [0.8, 0.9, 1.1, 1.25]             # shells placed at (factor x true lambda); analyst's null built at that lambda
HALF_WIDTHS = [0.10, 0.20]
SWEEP_G = [0.01, 0.02, 0.04, 0.07, 0.10, 0.5 * G_FIT, 0.20, G_FIT, 0.40, 2.0 * G_FIT, 0.80]
SLIM_KEYS = ("threshold", "power", "power_ci", "fpr", "fpr_ci", "auc", "null_mean", "alt_mean", "null_q", "alt_q")


def slim(d):
    return {k: d[k] for k in SLIM_KEYS if k in d}


def robust_task_list(N):
    tasks = []
    for dn in DESIGNS:
        for lam in LAMBDAS:
            pr = level_params(lam, *CENTRAL)
            sx, pi = pr["sigma_x_um"], pr["pi"]
            for q in STRAINS:
                tasks.append((task_robust, (f"strain{q}|{lam}", dn, [("lat", "lattice", lam, sx, pi, dict(strain=q)),
                                                                    ("band", "band", lam, sx, pi, dict(strain=q))], N)))
            for a in WARPS:
                kw = dict(warp=(a * lam, 2.0 * lam))
                tasks.append((task_robust, (f"warp{a}|{lam}", dn, [("lat", "lattice", lam, sx, pi, kw),
                                                                  ("band", "band", lam, sx, pi, kw)], N)))
            for f in MISSET:
                lh = f * lam
                tasks.append((task_robust, (f"misset{f}|{lam}", dn,
                                            [("lat", "lattice", lam, sx, pi, dict(shell_lam=lh)),
                                             ("band", "band", lam, sx, pi, dict(shell_lam=lh)),
                                             ("null_lat", "lattice", lh, sx * f, pi, {}),
                                             ("null_band", "band", lh, sx * f, pi, {})], N)))
            for hw in HALF_WIDTHS:
                tasks.append((task_robust, (f"hw{hw}|{lam}", dn,
                                            [(nm, kd, lam, sx, pi, dict(hw=hw))
                                             for nm, kd in (("L1", "lattice"), ("L2", "lattice"), ("B1", "band"), ("B2", "band"))], N)))
            tasks.append((task_robust, (f"estlam|{lam}", dn,
                                        [(nm, kd, lam, sx, pi, dict(est_lambda=True))
                                         for nm, kd in (("L1", "lattice"), ("L2", "lattice"), ("B1", "band"), ("B2", "band"))], N)))
            tasks.append((task_robust, (f"random|{lam}", dn, [("rand_lat", "lattice", lam, 0.0, 1.0, {}),
                                                              ("rand_band", "band", lam, 0.0, 1.0, {})], N)))
            tasks.append((task_robust, (f"perm|{lam}", dn, [("perm_lat", "lattice", lam, sx, pi, dict(permute=True)),
                                                           ("perm_band", "band", lam, sx, pi, dict(permute=True))], N)))
    return tasks


def eval_pair(null2, alt2, val2, null6, alt6, val6, B, rng):
    """Primary two-fold test (null2 / alt2 / val2 = rho arrays of calibration null, alternative, validation null), the
    primary six-fold test, and the six-fold variant that also subtracts rho_4."""
    f2, f6, f6b = TWO_FOLD[PRIMARY_TWO], SIX_FOLD[PRIMARY_SIX], SIX_FOLD[SECONDARY_SIX]
    return dict(two_fold_trough=slim(eval_test(f2(null2), f2(alt2), f2(val2), B, rng)),
                six_fold=slim(eval_test(f6(null6), f6(alt6), f6(val6), B, rng)),
                six_fold_rho6_minus_rho2=slim(eval_test(f6b(null6), f6b(alt6), f6b(val6), B, rng)))


def evaluate_robustness(MAIN_ARR, ROB, N_B, rng):
    """MAIN_ARR[(design, lam, level, ridge)][set] = (rho, raw); ROB[(scenario, design)][item] = (rho, raw)."""
    out = {"strain": {}, "warp": {}, "shell_misplacement": {}, "shell_half_width": {}, "estimated_lambda": {}, "noise_mismatch": {},
           "random_phase_control": {}, "permutation_null": {}}
    for dn in DESIGNS:
        for lam in LAMBDAS:
            tag = f"{dn}|{int(lam)}"
            base = MAIN_ARR[(dn, lam) + CENTRAL]
            L1, B2 = base["L1"][0], base["B2"][0]
            for q in STRAINS:
                d = ROB[(f"strain{q}|{lam}", dn)]
                out["strain"].setdefault(tag, {})[str(q)] = eval_pair(L1, d["band"][0], d["lat"][0], B2, d["lat"][0], d["band"][0], N_B, rng)
            for a in WARPS:
                d = ROB[(f"warp{a}|{lam}", dn)]
                out["warp"].setdefault(tag, {})[str(a)] = eval_pair(L1, d["band"][0], d["lat"][0], B2, d["lat"][0], d["band"][0], N_B, rng)
            for f in MISSET:
                d = ROB[(f"misset{f}|{lam}", dn)]
                out["shell_misplacement"].setdefault(tag, {})[str(f)] = eval_pair(
                    d["null_lat"][0], d["band"][0], d["lat"][0], d["null_band"][0], d["lat"][0], d["band"][0], N_B, rng)
            for hw in HALF_WIDTHS:
                d = ROB[(f"hw{hw}|{lam}", dn)]
                out["shell_half_width"].setdefault(tag, {})[str(hw)] = eval_pair(
                    d["L1"][0], d["B1"][0], d["L2"][0], d["B2"][0], d["L1"][0], d["B1"][0], N_B, rng)
            d = ROB[(f"estlam|{lam}", dn)]
            ev = eval_pair(d["L1"][0], d["B1"][0], d["L2"][0], d["B2"][0], d["L1"][0], d["B1"][0], N_B, rng)
            for nm in ("L1", "B1"):
                lh = d[nm][2][np.isfinite(d[nm][2])] / lam
                ev[f"lambda_hat_over_lambda_{'lattice' if nm == 'L1' else 'band'}"] = dict(
                    median=float(np.median(lh)), q=[float(v) for v in np.quantile(lh, [0.025, 0.25, 0.75, 0.975])],
                    sd=float(np.std(lh)), n=int(len(lh)))
            out["estimated_lambda"][tag] = ev
            # noise of the data differs from the noise the null was built with
            for ridge in RIDGE_NAMES:
                fit_ = MAIN_ARR[(dn, lam, "fitted", ridge)]
                for level in ("lower", "higher"):
                    dat = MAIN_ARR[(dn, lam, level, ridge)]
                    out["noise_mismatch"].setdefault(tag, {}).setdefault(ridge, {})[f"data {level}, null fitted"] = eval_pair(
                        fit_["L1"][0], dat["B1"][0], dat["L2"][0], fit_["B2"][0], dat["L2"][0], dat["B1"][0], N_B, rng)
            # controls: structureless data (every cell random phase), raw and variance-normalised statistics
            d = ROB[(f"random|{lam}", dn)]
            f2 = TWO_FOLD[PRIMARY_TWO]
            f6 = SIX_FOLD[PRIMARY_SIX]
            out["random_phase_control"][tag] = dict(
                note="data: every cell has a random phase; lattice null from the matched fitted-noise lattice sets",
                two_fold_rho=slim(eval_test(f2(L1), f2(d["rand_band"][0]), f2(d["rand_lat"][0]), N_B, rng)),
                two_fold_raw=slim(eval_test(f2(base["L1"][1]), f2(d["rand_band"][1]), f2(d["rand_lat"][1]), N_B, rng)),
                six_fold_rho=slim(eval_test(f6(B2), f6(d["rand_lat"][0]), f6(d["rand_band"][0]), N_B, rng)),
                six_fold_raw=slim(eval_test(f6(base["B2"][1]), f6(d["rand_lat"][1]), f6(d["rand_band"][1]), N_B, rng)))
            # the within-field permutation null of `micromap_model.py`: each map type against its own permuted phases
            d = ROB[(f"perm|{lam}", dn)]
            thr_l = float(np.nanquantile(f2(d["perm_lat"][0]), 0.95)); thr_b = float(np.nanquantile(f2(d["perm_band"][0]), 0.95))
            out["permutation_null"][tag] = dict(
                note="lattice datasets and banded datasets each tested against the 95th percentile of rho_2 after "
                     "permuting their own phases among cells within field (radial structure destroyed)",
                lattice_fraction_above_permutation_null=float(np.mean(_clean(f2(base["L2"][0])) > thr_l)),
                band_fraction_above_permutation_null=float(np.mean(_clean(f2(base["B1"][0])) > thr_b)),
                threshold_lattice=thr_l, threshold_band=thr_b)
    return out


def power_at(Gs, As, pw, lo, hi, target=0.8):
    """Profile amplitude at which a (monotone-smoothed) power curve crosses target, interpolating in log A."""
    def cross(curve):
        c = np.maximum.accumulate(np.array(curve, float))
        if c.max() < target or c[0] >= target:
            return None
        return float(np.exp(np.interp(target, c, np.log(As))))
    return dict(A=cross(pw), A_from_upper_ci=cross(hi), A_from_lower_ci=cross(lo))


def build_headline(MAIN):
    head = {}
    for (dn, lam, level, ridge), r in MAIN.items():
        t2, t6 = r["two_fold"][PRIMARY_TWO], r["six_fold"][PRIMARY_SIX]
        head.setdefault(dn, {}).setdefault(f"lambda_{int(lam)}", {}).setdefault(level, {})[ridge] = dict(
            A_lattice=r["params"]["A_lattice"], sigma_x_um=r["params"]["sigma_x_um"], pi=r["params"]["pi"],
            two_fold=dict(power=t2["power"], power_ci=t2["power_ci"], fpr=t2["fpr"], fpr_ci=t2["fpr_ci"]),
            six_fold=dict(power=t6["power"], power_ci=t6["power_ci"], fpr=t6["fpr"], fpr_ci=t6["fpr_ci"]))
    return head


def fmt_ci(v, ci):
    return f"{v:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def make_figures(OUT, MAIN_ARR, ROB, quick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    try:
        import figstyle as F
        C_RING, C_TORUS = F.C["ring"], F.C["torus"]
        mmf, FULL, COL = F.mm, F.FULL, F.COL
        panel_label = F.panel_label
    except Exception:
        C_RING, C_TORUS = "#D55E00", "#0072B2"
        mmf = lambda x: x / 25.4
        FULL, COL = 180 / 25.4, 88 / 25.4
        panel_label = lambda ax, l, dx=-0.18, dy=1.04: ax.text(dx, dy, l.upper(), transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 6, "axes.labelsize": 6,
                         "xtick.labelsize": 5, "ytick.labelsize": 5, "legend.fontsize": 5, "legend.frameon": False,
                         "axes.linewidth": 0.5, "mathtext.fontset": "dejavusans"})
    C_GREY, C_DARK = "#7F7F7F", "#222222"
    sfx = ("_quick" if quick else "") + TAG
    Rr = OUT["robustness"]
    LAMS = LAMBDAS
    COMBOS = [(dn, lam) for dn in DESIGNS for lam in LAMS]
    LS = {"Gu-like": "-", "Heys-like": (0, (3, 1.5))}
    MK = {(dn, lam): ("o" if dn == "Gu-like" else "s", j > 0) for dn in DESIGNS for j, lam in enumerate(LAMBDAS)}
    fit_row = lambda dn, lam: next(r for r in OUT["main"] if r["design"] == dn and r["lambda_um"] == lam and r["noise_level"] == "fitted" and r["ridge"] == "half-half")
    pr_fit = level_params(LAMBDAS[-1], "fitted", "half-half")

    # ---------- helpers ----------
    def expected_profile(kind, lo, hi, G=None, nth=181, nr=200):
        """Expected S(r, t) averaged over the shell (weights r), minus its mean, for a map whose wavevector is at t = 0.
        G None: noise-free; otherwise the fitted measurement noise (jitter and mixture factor G, phase noise sigma_phi)."""
        r = np.linspace(lo, hi, nr)[:, None]; th = np.linspace(0, np.pi, nth)[None, :]; k = 2 * np.pi
        dx, dy = r * np.cos(th), r * np.sin(th)
        s2 = SIGMA_PHI ** 2
        if kind == "band":
            a = 1.0 if G is None else G * np.exp(-s2)
            S = a * np.cos(k * dx)
        else:
            a1 = a2 = 1.0 if G is None else G * np.exp(-s2)
            a3 = 1.0 if G is None else G * np.exp(-2 * s2)
            S = (a1 * np.cos(k * dx) + a2 * np.cos(k * (0.5 * dx + np.sqrt(3) / 2 * dy)) + a3 * np.cos(k * (-0.5 * dx + np.sqrt(3) / 2 * dy))) / 3
        prof = (S * r).sum(0) / r.sum()
        return np.degrees(th[0]), prof - prof.mean()

    def aligned_profile(kind, lam, D=250, nbins=18):
        """Pooled Gu-like simulation with every field's map axis at t = 0 (possible only in a simulation)."""
        rng = np.random.default_rng(seed_from_key(f"fig|aligned|{kind}|{lam}"))
        sx, pi = pr_fit["sigma_x_um"] * lam / LAMBDAS[-1], pr_fit["pi"]
        acc = {sn: [np.zeros(nbins), np.zeros(nbins)] for sn in SHELL_NAMES}
        for _ in range(D // 50):
            d, u, S, pv = _gen_pairs(rng, GU, lam, kind, sx, pi, SIGMA_PHI, 50, fixed_rot=True)
            t = np.mod(np.angle(u), np.pi)
            for si, (sn, ctr) in enumerate(zip(SHELL_NAMES, SHELL_CENTRES)):
                m = pv & (d >= (ctr - SHELL_HW) * lam) & (d < (ctr + SHELL_HW) * lam)
                b = np.minimum((t[m] / np.pi * nbins).astype(int), nbins - 1)
                acc[sn][0] += np.bincount(b, weights=S[m], minlength=nbins); acc[sn][1] += np.bincount(b, minlength=nbins)
        out = {}
        for sn in SHELL_NAMES:
            mu = acc[sn][0] / np.maximum(acc[sn][1], 1)
            out[sn] = (np.linspace(0, 180, nbins, endpoint=False) + 90 / nbins, mu - np.sum(acc[sn][0]) / np.sum(acc[sn][1]))
        return out

    def glyph(ax, x, vals, color, w=0.13):
        v = np.asarray(vals, float); v = v[np.isfinite(v)]
        q = np.quantile(v, [0.025, 0.25, 0.5, 0.75, 0.975])
        ax.plot([x, x], [q[0], q[4]], color=color, lw=0.6, solid_capstyle="butt")
        ax.add_patch(Rectangle((x - w / 2, q[1]), w, q[3] - q[1], fc=color, ec="none"))
        ax.plot([x - w / 2, x + w / 2], [q[2], q[2]], color="white", lw=0.7)

    def hide_offset(ax):
        ax.xaxis.get_offset_text().set_visible(False)

    # =============================================================== diagnostic figure
    fig = plt.figure(figsize=(FULL, mmf(158)))
    gs = GridSpec(3, 4, figure=fig, left=0.055, right=0.995, top=0.965, bottom=0.075, hspace=0.62, wspace=0.52)

    # ---- a: Bessel amplitudes ----
    ax = fig.add_subplot(gs[0, 0]); panel_label(ax, "a", dx=-0.2)
    B = OUT["bessel"]; rr = np.array(B["r_over_lambda"])
    for (c0, c1), nm in zip([(SHELL_CENTRES[0] - SHELL_HW, SHELL_CENTRES[0] + SHELL_HW), (SHELL_CENTRES[1] - SHELL_HW, SHELL_CENTRES[1] + SHELL_HW)], SHELL_NAMES):
        ax.axvspan(c0, c1, color="#E6E6E6", lw=0)
    ax.plot(rr, B["band_m2"], color=C_RING, lw=0.9, label="ring: m = 2")
    ax.plot(rr, B["band_m4"], color=C_RING, lw=0.8, ls=(0, (3, 1.5)), label="ring: m = 4")
    ax.plot(rr, B["lattice_m6"], color=C_DARK, lw=0.9, label="ring and torus: m = 6")
    ax.plot([0, 1.6], [0, 0], color=C_TORUS, lw=1.0, label="torus: m = 2, 4 (zero)")
    ax.set_xlim(0, 1.6); ax.set_ylim(-0.03, 1.0)
    ax.set_xlabel("Anatomical distance (wavelengths)"); ax.set_ylabel("Harmonic amplitude 2|J$_m$(2πr/λ)|")
    ax.legend(loc="upper right", fontsize=4.2, handlelength=1.4, bbox_to_anchor=(1.02, 1.0))
    ax.text(0.6, 1.01, "trough", ha="center", va="bottom", fontsize=4.4, color="#555555", transform=ax.get_xaxis_transform())
    ax.text(1.1, 1.01, "recovery", ha="center", va="bottom", fontsize=4.4, color="#555555", transform=ax.get_xaxis_transform())

    # ---- b, c: aligned angular profiles ----
    prof = {k: aligned_profile(k, LAMBDAS[-1]) for k in ("band", "lattice")}
    G_fit = G_FIT
    for col, (sn, ctr) in enumerate(zip(SHELL_NAMES, SHELL_CENTRES)):
        ax = fig.add_subplot(gs[0, 1 + col]); panel_label(ax, "bc"[col], dx=-0.2)
        lo, hi = ctr - SHELL_HW, ctr + SHELL_HW
        for kind, colr in (("band", C_RING), ("lattice", C_TORUS)):
            th, ex = expected_profile(kind, lo, hi, G=G_fit)
            ax.plot(th, ex, color=colr, lw=0.8)
            xa, ya = prof[kind][sn]
            ax.plot(xa, ya, "o", color=colr, ms=2.0, mfc="white", mew=0.6)
        ax.axhline(0, color="#CCCCCC", lw=0.4)
        ax.set_xlim(0, 180); ax.set_xticks([0, 60, 120, 180])
        ax.set_xlabel("Displacement angle from map axis (°)"); ax.set_ylabel("Similarity minus shell mean")
        ax.set_title(f"{ctr:.1f} λ shell", fontsize=5.5, pad=2)
        if col == 0:
            ax.set_ylim(-0.27, 0.36)
            ax.text(0.5, 0.01, "line: expected at fitted noise\ncircles: Gu-like simulation, map axes aligned", transform=ax.transAxes, fontsize=3.9, ha="center", va="bottom", color="#444444")
            ax.text(150, 0.19, "ring", color=C_RING, fontsize=5.5, ha="center"); ax.text(150, 0.07, "torus", color=C_TORUS, fontsize=5.5, ha="center")

    # ---- d: variance fractions ----
    ax = fig.add_subplot(gs[0, 3]); panel_label(ax, "d", dx=-0.2)
    V = OUT["validation"]
    cen = fit_row("Gu-like", LAMBDAS[-1])
    xs, labs = [], []
    k = 0
    for si, sn in enumerate(SHELL_NAMES):
        for m in HARMONICS:
            x = k + 0.0
            for kind, colr, off, summ_ in (("band", C_RING, -0.19, cen["band_summary"]), ("lattice", C_TORUS, 0.19, cen["lattice_summary"])):
                th = V[kind][sn]["theory"][f"rho{m}"]
                ax.bar(x + off, th, width=0.34, color=colr, alpha=0.35, lw=0)
                sm = summ_["rho"][f"m{m}_{sn}"]
                ax.plot([x + off, x + off], [sm["q"][0], sm["q"][4]], color=colr, lw=0.6)
                ax.plot(x + off, sm["mean"], "o", color=colr, ms=2.2, mfc="white", mew=0.7)
            xs.append(x); labs.append(str(m)); k += 1
        k += 0.7
    ax.set_xticks(xs); ax.set_xticklabels(labs)
    ax.set_xlabel("Angular harmonic m"); ax.set_ylabel("Fraction of shell variance (ρ$_m$)")
    ax.text(1.0, -0.26, "0.6 λ shell", ha="center", fontsize=4.6, transform=ax.get_xaxis_transform()); ax.text(5.1, -0.26, "1.1 λ shell", ha="center", fontsize=4.6, transform=ax.get_xaxis_transform())
    ax.text(0.02, 0.99, "bars: noise-free\ncircles: fitted noise, Gu-like,\nrange of 95% of datasets", transform=ax.transAxes, fontsize=4.0, ha="left", va="top", color="#444444")
    ax.text(0.02, 0.80, "ring", color=C_RING, fontsize=5.2, transform=ax.transAxes); ax.text(0.02, 0.72, "torus", color=C_TORUS, fontsize=5.2, transform=ax.transAxes)

    # ---- e, f: statistic distributions ----
    for col, (title, lab_null, lab_alt, getter_null, getter_alt, col_null, col_alt, thr_key, ylabel) in enumerate([
            ("two", "lattice null", "band", lambda a: TWO_FOLD[PRIMARY_TWO](a["L1"][0]), lambda a: TWO_FOLD[PRIMARY_TWO](a["B1"][0]), C_TORUS, C_RING, "two_fold", "T2 = ρ$_2$, 0.6 λ shell"),
            ("six", "band null", "lattice", lambda a: SIX_FOLD[PRIMARY_SIX](a["B2"][0]), lambda a: SIX_FOLD[PRIMARY_SIX](a["L1"][0]), C_RING, C_TORUS, "six_fold", "E6' = ρ$_6$ − ρ$_2$ − ρ$_4$, 1.1 λ shell")]):
        ax = fig.add_subplot(gs[1, col]); panel_label(ax, "ef"[col], dx=-0.2)
        for g, (dn, lam) in enumerate(COMBOS):
            arr = MAIN_ARR[(dn, lam, "fitted", "half-half")]
            vn, va = getter_null(arr), getter_alt(arr)
            glyph(ax, g - 0.17, vn, col_null); glyph(ax, g + 0.17, va, col_alt)
            res = fit_row(dn, lam)[thr_key if thr_key == "two_fold" else "six_fold"][PRIMARY_TWO if title == "two" else PRIMARY_SIX]
            thr = res["threshold"]
            ax.plot([g - 0.32, g + 0.32], [thr, thr], color="k", lw=0.6, ls=(0, (2, 1)))
            ax.text(g, 1.02, f"{res['power']:.2f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5)
        ax.set_xticks(range(len(COMBOS))); ax.set_xticklabels([f"{dn.split('-')[0]}\n{int(lam)} µm" for dn, lam in COMBOS], fontsize=4.6)
        ax.set_ylabel(ylabel); ax.set_xlim(-0.55, 3.55)
        ax.text(0.0, 1.14, "power", transform=ax.transAxes, fontsize=4.4, color="#555555", ha="left", va="bottom")
        ax.axhline(0, color="#CCCCCC", lw=0.4)
        if col == 0:
            ax.legend(handles=[Line2D([], [], color=C_TORUS, lw=2, label="lattice (null)"), Line2D([], [], color=C_RING, lw=2, label="band"),
                               Line2D([], [], color="k", lw=0.6, ls=(0, (2, 1)), label="95th pct of null")], loc="upper left", fontsize=4.2)
        else:
            ax.legend(handles=[Line2D([], [], color=C_RING, lw=2, label="band (null)"), Line2D([], [], color=C_TORUS, lw=2, label="lattice"),
                               Line2D([], [], color="k", lw=0.6, ls=(0, (2, 1)), label="95th pct of null")], loc="lower left", fontsize=4.2, bbox_to_anchor=(0.0, 0.0))

    # ---- g, h: power against amplitude ----
    SW = OUT["amplitude_sweep"]
    for col, (tname, colr, ttl) in enumerate([("two_fold_trough", C_RING, "Two-fold test (lattice null)"), ("six_fold", C_TORUS, "Six-fold test (band null)")]):
        ax = fig.add_subplot(gs[1, 2 + col]); panel_label(ax, "gh"[col], dx=-0.2)
        for dn, lam in COMBOS:
            e = SW[f"{dn}|{int(lam)}"]; As = np.array(e["A_lattice"]); pw = np.array(e[tname]["power"]); ci = np.array(e[tname]["power_ci"])
            mk, filled = MK[(dn, lam)]
            ax.fill_between(As, ci[:, 0], ci[:, 1], color=colr, alpha=0.10, lw=0)
            ax.plot(As, pw, color=colr, lw=0.8, ls=LS[dn], marker=mk, ms=2.2, mfc=colr if filled else "white", mew=0.5)
        ax.axvline(A_FIT, color="#888888", lw=0.5, ls=(0, (2, 1.5))); ax.axhline(0.05, color="#BBBBBB", lw=0.4); ax.axhline(0.8, color="#BBBBBB", lw=0.4)
        ax.text(A_FIT * 1.04, 0.02, "fitted A", fontsize=4.2, color="#555555", rotation=90, va="bottom")
        ax.set_xscale("log"); ax.set_xlim(0.008, 0.75); ax.set_ylim(-0.02, 1.03)
        ax.set_xticks([0.01, 0.03, 0.1, 0.3]); ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3"])
        ax.set_xlabel("Profile amplitude A"); ax.set_ylabel("Detection power"); ax.set_title(ttl, fontsize=5.5, pad=2)
        if col == 0:
            ax.legend(handles=[Line2D([], [], color="#444444", lw=0.8, marker=MK[c][0], ms=2.2, mfc="#444444" if MK[c][1] else "white", mew=0.5, ls=LS[c[0]],
                                      label=f"{c[0].split('-')[0]}, {int(c[1])} µm") for c in COMBOS], loc="upper left", fontsize=4.2)

    # ---- i: controls ----
    ax = fig.add_subplot(gs[2, 0]); panel_label(ax, "i", dx=-0.2)
    RC, PN = Rr["random_phase_control"], Rr["permutation_null"]
    w = 0.26
    for g, (dn, lam) in enumerate(COMBOS):
        tag = f"{dn}|{int(lam)}"
        v1 = RC[tag]["two_fold_raw"]["power"]; v2 = RC[tag]["two_fold_rho"]["power"]; v3 = PN[tag]["lattice_fraction_above_permutation_null"]
        ax.bar(g - w, v1, width=w, color=C_RING, alpha=0.9, lw=0, hatch="////", ec="white")
        ax.bar(g, v2, width=w, color=C_RING, alpha=0.9, lw=0)
        ax.bar(g + w, v3, width=w, color=C_TORUS, alpha=0.9, lw=0)
    ax.axhline(0.05, color="#888888", lw=0.5, ls=(0, (2, 1.5)))
    for g, (dn, lam) in enumerate(COMBOS):
        tag = f"{dn}|{int(lam)}"
        for j_, (off, v) in enumerate(((-w, RC[tag]["two_fold_raw"]["power"]), (0, RC[tag]["two_fold_rho"]["power"]), (w, PN[tag]["lattice_fraction_above_permutation_null"]))):
            if j_ > 0:
                ax.text(g + off, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=3.6, rotation=90)
    ax.set_xticks(range(len(COMBOS))); ax.set_xticklabels([f"{dn.split('-')[0]}\n{int(lam)} µm" for dn, lam in COMBOS], fontsize=4.6)
    ax.set_ylabel("Fraction of datasets rejected"); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=C_RING, ec="white", hatch="////", lw=0, label="structureless data, raw power"),
                       Rectangle((0, 0), 1, 1, fc=C_RING, lw=0, label="structureless data, ρ$_2$"),
                       Rectangle((0, 0), 1, 1, fc=C_TORUS, lw=0, label="lattice vs permutation null")], loc="lower left", fontsize=3.8, bbox_to_anchor=(-0.02, 1.02), ncol=1, borderaxespad=0)

    # ---- j, k: false-positive rate under perturbation ----
    scen = [("matched null", None), ("strain 1.25", ("strain", "1.25")), ("strain 1.5", ("strain", "1.5")), ("strain 2", ("strain", "2.0")),
            ("warp 0.06 λ", ("warp", "0.06")), ("warp 0.10 λ", ("warp", "0.1")),
            ("data 2x cleaner", ("noise", "data lower, null fitted")), ("data 2x noisier", ("noise", "data higher, null fitted")),
            ("shells 0.9 λ", ("mis", "0.9")), ("shells 1.1 λ", ("mis", "1.1")), ("λ estimated", ("est", None))]

    def fetch(dn, lam, sc, key):
        tag = f"{dn}|{int(lam)}"
        if sc is None:
            r = fit_row(dn, lam); return (r["two_fold"][PRIMARY_TWO] if key == "two_fold_trough" else r["six_fold"][PRIMARY_SIX])["fpr"]
        kind, p = sc
        if kind == "strain": d = Rr["strain"][tag][p]
        elif kind == "warp": d = Rr["warp"][tag][p]
        elif kind == "mis": d = Rr["shell_misplacement"][tag][p]
        elif kind == "noise": d = Rr["noise_mismatch"][tag]["half-half"][p]
        else: d = Rr["estimated_lambda"][tag]
        return d[key]["fpr"]

    for col, (key, colr, ttl) in enumerate([("two_fold_trough", C_TORUS, "Two-fold test: lattice datasets rejected"), ("six_fold", C_RING, "Six-fold test: band datasets rejected")]):
        ax = fig.add_subplot(gs[2, 1 + col]); panel_label(ax, "jk"[col], dx=-0.2 if col == 0 else -0.08)
        for yi, (lab, sc) in enumerate(scen):
            for c in COMBOS:
                v = fetch(c[0], c[1], sc, key)
                if v is None or not np.isfinite(v): continue
                mk, filled = MK[c]
                ax.plot(v, len(scen) - 1 - yi, marker=mk, ms=2.6, color=colr, mfc=colr if filled else "white", mew=0.5, ls="")
        ax.axvline(0.05, color="#888888", lw=0.5, ls=(0, (2, 1.5)))
        ax.set_yticks(range(len(scen))); ax.set_yticklabels([s[0] for s in scen][::-1] if col == 0 else [], fontsize=4.6)
        ax.set_xlim(-0.02, 0.62); ax.set_xlabel("False-positive rate"); ax.set_title(ttl, fontsize=5.0, pad=2)
        ax.set_ylim(-0.7, len(scen) - 0.3)
        if col == 1:
            ax.legend(handles=[Line2D([], [], ls="", marker=MK[c][0], ms=2.6, color=C_RING, mfc=C_RING if MK[c][1] else "white", mew=0.5,
                                      label=f"{c[0].split('-')[0]} {int(c[1])} µm") for c in COMBOS], loc="center right", fontsize=4.0, handletextpad=0.2, labelspacing=0.2)
    # ---- l: learned tori ----
    ax = fig.add_subplot(gs[2, 3]); panel_label(ax, "l", dx=-0.2)
    LMs = OUT["learned_maps"]["maps"]
    ms_ = np.arange(1, 13); ev = ms_[1::2]
    ideal_l = np.array([LMs["L15hex_s21"]["shells"]["recovery"]["ideal_lattice_amplitude"][str(m)] for m in ev])
    ideal_b = np.array([LMs["L15hex_s21"]["shells"]["recovery"]["ideal_band_amplitude"][str(m)] for m in ev])
    ax.plot(ev, np.maximum(ideal_b, 1e-3), color=C_RING, lw=0.8, marker="o", ms=1.8, label="ideal ring")
    ax.plot(ev, np.maximum(ideal_l, 1e-3), color=C_TORUS, lw=0.8, marker="o", ms=1.8, label="ideal torus")
    for tag, mk in (("L15hex_s21", "^"), ("L15hex_s39", "v"), ("dhex_t_s1", "D")):
        if tag in LMs:
            am = np.array([LMs[tag]["shells"]["recovery"]["amplitude"][str(m)] for m in ms_])
            ax.plot(ms_, np.maximum(am, 1e-3), ls="", marker=mk, ms=2.4, mfc="none", mec=C_DARK, mew=0.6, label=("learned tori (3)" if tag == "L15hex_s21" else None))
    ax.set_yscale("log"); ax.set_ylim(1.5e-3, 1.2); ax.set_xticks([2, 4, 6, 8, 10, 12])
    ax.set_xlabel("Angular harmonic m"); ax.set_ylabel("Amplitude, 1.1 λ shell")
    ax.legend(loc="lower left", fontsize=4.0, ncol=3, bbox_to_anchor=(-0.05, 1.0), columnspacing=0.8, handletextpad=0.3, borderaxespad=0)
    fig.savefig(P(f"angular_structure{sfx}.png"), dpi=300)
    plt.close(fig)
    say(f"wrote angular_structure{sfx}.png")

    # =============================================================== compact panel (Figure S9)
    fig = plt.figure(figsize=(COL, mmf(46)))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1.3], left=0.135, right=0.995, top=0.86, bottom=0.25, wspace=0.62)
    for col, (sn, ctr) in enumerate(zip(SHELL_NAMES, SHELL_CENTRES)):
        ax = fig.add_subplot(gs[0, col])
        if col == 0:
            if os.environ.get("AS_PANEL_LETTER", "i"):   # "" omits the letter (the panel is placed into a larger figure)
                panel_label(ax, os.environ.get("AS_PANEL_LETTER", "i"), dx=-0.55)
        lo, hi = ctr - SHELL_HW, ctr + SHELL_HW
        for kind, colr in (("band", C_RING), ("lattice", C_TORUS)):
            th, ex = expected_profile(kind, lo, hi, G=G_fit)
            ax.plot(th, ex, color=colr, lw=0.8)
            xa, ya = prof[kind][sn]
            ax.plot(xa, ya, "o", color=colr, ms=1.7, mfc="white", mew=0.5)
        ax.axhline(0, color="#CCCCCC", lw=0.4)
        ax.set_xlim(0, 180); ax.set_xticks([0, 90, 180]); ax.set_ylim(-0.32, 0.35) if col == 0 else ax.set_ylim(-0.32, 0.20)
        ax.set_xlabel("Angle from map axis (°)")
        ax.set_title(f"{ctr:.1f} λ: " + ("two-fold test" if col == 0 else "six-fold test"), fontsize=5.2, pad=2)
        if col == 0:
            ax.set_ylabel("Similarity − shell mean")
            ax.text(155, 0.2, "ring", color=C_RING, fontsize=5.4, ha="center"); ax.text(155, 0.07, "torus", color=C_TORUS, fontsize=5.4, ha="center")
    ax = fig.add_subplot(gs[0, 2])
    dnames = [(dn, lam) for dn in DESIGNS for lam in LAMBDAS]
    xs_ = [i + 0.35 * (i // len(LAMBDAS)) for i in range(len(dnames))]
    HM = OUT["headline"]
    for (dn, lam), x0 in zip(dnames, xs_):
        h = HM[dn][f"lambda_{int(lam)}"]
        for off, key, colr in ((-0.17, "two_fold", C_RING), (0.17, "six_fold", C_TORUS)):
            vals = {lv: h[lv]["half-half"][key] for lv in ("lower", "fitted", "higher")}
            ax.plot([x0 + off] * 2, [vals["higher"]["power"], vals["lower"]["power"]], color=colr, lw=0.9, alpha=0.5, solid_capstyle="butt")
            ax.plot(x0 + off, vals["higher"]["power"], marker="o", ms=1.8, color=colr, mfc="white", mew=0.6)
            ax.plot(x0 + off, vals["lower"]["power"], marker="o", ms=1.8, color=colr, mfc="white", mew=0.6)
            ci = vals["fitted"]["power_ci"]
            ax.plot([x0 + off] * 2, ci, color=colr, lw=0.6)
            ax.plot(x0 + off, vals["fitted"]["power"], marker="o", ms=3.0, color=colr, mfc=colr, mew=0.0)
    ax.axhline(0.05, color="#888888", lw=0.5, ls=(0, (2, 1.5)))
    ax.set_xticks(xs_); ax.set_xticklabels([f"{dn.split('-')[0]}\n{lam:.0f}" for dn, lam in dnames], fontsize=4.6)
    ax.set_ylim(-0.2, 1.04); ax.set_xlim(-0.5, xs_[-1] + 0.5); ax.set_ylabel("Detection power")
    ax.set_yticks([0, 0.5, 1.0]); ax.spines["left"].set_bounds(0, 1.04)
    ax.set_xlabel("Sampling, λ (µm)")
    ax.text(0.5, 0.075, "filled: fitted noise; open: 2x more or less\ndashed: false-positive rate", transform=ax.transAxes, fontsize=3.4, ha="center", va="center", color="#444444", linespacing=1.3)
    ax.text(0.0, 1.03, "two-fold", color=C_RING, fontsize=5.0, va="bottom", ha="left", transform=ax.transAxes)
    ax.text(0.36, 1.03, "six-fold", color=C_TORUS, fontsize=5.0, va="bottom", ha="left", transform=ax.transAxes)
    fig.savefig(P(f"angular_structure_panel{sfx}.png"), dpi=300)
    plt.close(fig)
    say(f"wrote angular_structure_panel{sfx}.png")


# ---------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------
LOGF = None


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOGF is not None:
        LOGF.write(s + "\n"); LOGF.flush()


def nan_to_none(o):
    if isinstance(o, dict):
        return {k: nan_to_none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [nan_to_none(v) for v in o]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    if hasattr(o, "item") and not isinstance(o, np.ndarray):
        return nan_to_none(o.item())
    if isinstance(o, np.ndarray):
        return nan_to_none(o.tolist())
    return o


def jdefault(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def run_pool(tasks, workers, label):
    """Run tasks (fn, args) on a spawn pool, largest first; yields results as they finish."""
    ctx = mp.get_context("spawn")
    t0 = time.time(); n = len(tasks); done = 0
    with ctx.Pool(workers, initializer=init_worker) as pool:
        for res in pool.imap_unordered(_star, tasks, chunksize=1):
            done += 1
            if done % max(1, n // 8) == 0 or done == n:
                say(f"  [{label}] {done}/{n} tasks, {time.time() - t0:.0f} s")
            yield res


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--cache", default=None, help="pickle with the simulated arrays, for figure iteration")
    ap.add_argument("--figures-only", action="store_true", help="reload --cache and redraw the figures and the JSON")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    quick = args.quick
    sfx = ("_quick" if quick else "") + TAG
    LOGF = open(P(f"angular_structure{sfx}.log"), "w")
    T0 = time.time()
    N_MAIN, B_MAIN = (300, 100) if quick else (4000, 1000)
    N_SWEEP, B_SWEEP = (200, 50) if quick else (2000, 300)
    N_ROB, B_ROB = (200, 50) if quick else (2000, 300)

    if args.figures_only:
        import pickle
        with open(args.cache, "rb") as f:
            OUT, MAIN_ARR, ROB, SWEEP_RAW = pickle.load(f)
        say(f"reloaded {args.cache}")
        if not args.no_figures:
            make_figures(OUT, MAIN_ARR, ROB, quick)
        return

    say("=" * 110)
    say("angular_structure.py: two-fold (band) against six-fold (lattice) angular structure of phase similarity")
    say(f"quick={quick}; N per set {N_MAIN}, bootstrap {B_MAIN}; workers {args.workers}")
    say(f"model parameters from micromap_model.json: sigma_phi {SIGMA_PHI:.4f} rad, G_fit {G_FIT:.4f}, A_fit {A_FIT:.4f}, "
        f"F_phi {F_PHI:.4f}, lambda_Gu {LAM_GU:.1f} um; ridge {[(r['name'], round(r['sigma_x_um'], 2), round(r['pi'], 4)) for r in RIDGE_JSON]}")
    say("=" * 110)

    # ---- validation (serial, small) ----
    VAL = validate_theory()
    say("VALIDATION (noise-free, large fields): simulated against closed-form shell expectations")
    for kind in ("band", "lattice"):
        for sn in SHELL_NAMES:
            t, s = VAL[kind][sn]["theory"], VAL[kind][sn]["simulated"]
            say(f"  {kind:8s} {sn:9s} P2 {s['P2']:.4f} ({t['P2']:.4f})  P4 {s['P4']:.4f} ({t['P4']:.4f})  P6 {s['P6']:.4f} ({t['P6']:.4f})   "
                f"rho2 {s['rho2']:.3f} ({t['rho2']:.3f})  rho6 {s['rho6']:.3f} ({t['rho6']:.3f})   mean S {s['mean_similarity']:+.3f} ({t['mean_similarity']:+.3f})")

    # ---- task list ----
    tasks = []
    for dn in DESIGNS:
        for lam in LAMBDAS:
            for level in NOISE_LEVELS:
                for ridge in RIDGE_NAMES:
                    tasks.append((task_main, (dn, lam, level, ridge, N_MAIN, B_MAIN)))
    n_main = len(tasks)
    for dn in DESIGNS:
        for lam in LAMBDAS:
            for G in SWEEP_G:
                tasks.append((task_sweep, (dn, lam, G, N_SWEEP, B_SWEEP)))
    tasks += robust_task_list(N_ROB)
    say(f"{n_main} main configurations, {len(DESIGNS) * len(LAMBDAS) * len(SWEEP_G)} sweep configurations, "
        f"{len(tasks) - n_main - len(DESIGNS) * len(LAMBDAS) * len(SWEEP_G)} robustness/control tasks")

    MAIN, MAIN_ARR, SWEEP_RAW, ROB = {}, {}, {}, {}
    for key, res, arr in run_pool(tasks, args.workers, "simulate"):
        kind, k = key
        if kind == "main":
            MAIN[k] = res; MAIN_ARR[k] = arr
        elif kind == "sweep":
            SWEEP_RAW.setdefault(k[:2], []).append(res)
        else:
            ROB[k] = res
    say(f"simulation finished in {time.time() - T0:.0f} s")

    # ---- summaries ----
    rng = np.random.default_rng(seed_from_key("eval"))
    HEAD = build_headline(MAIN)
    SWEEP = {}
    for (dn, lam), lst in SWEEP_RAW.items():
        lst = sorted(lst, key=lambda r: r["G"])
        As = np.array([r["A_lattice"] for r in lst])
        ent = {"G": [r["G"] for r in lst], "A_lattice": As.tolist(), "A_band": [r["A_band"] for r in lst],
               "sigma_x_um": [r["sigma_x_um"] for r in lst], "pi": [r["pi"] for r in lst], "N": lst[0]["N"]}
        for tname, getter in (("two_fold_trough", lambda r: r["results"]["two_fold"][PRIMARY_TWO]),
                              ("two_fold_recovery", lambda r: r["results"]["two_fold"]["recovery"]),
                              ("six_fold", lambda r: r["results"]["six_fold"][PRIMARY_SIX]),
                              ("six_fold_rho6_minus_rho2", lambda r: r["results"]["six_fold"][SECONDARY_SIX]),
                              ("six_fold_both", lambda r: r["results"]["six_fold"]["both"]),
                              ("raw_two_fold_trough", lambda r: r["results"]["raw_two_fold_trough"])):
            g = [getter(r) for r in lst]
            ent[tname] = dict(power=[x["power"] for x in g], power_ci=[x["power_ci"] for x in g],
                              fpr=[x["fpr"] for x in g], fpr_ci=[x["fpr_ci"] for x in g],
                              threshold=[x["threshold"] for x in g], null_mean=[x["null_mean"] for x in g],
                              alt_mean=[x["alt_mean"] for x in g])
            if not tname.startswith("raw"):
                ent[tname]["amplitude_at_power_0p8"] = power_at(None, As, [x["power"] for x in g],
                                                                [x["power_ci"][0] for x in g], [x["power_ci"][1] for x in g])
        SWEEP[f"{dn}|{int(lam)}"] = ent
    say("evaluating robustness scenarios ...")
    ROBUST = evaluate_robustness(MAIN_ARR, ROB, B_ROB, rng)
    LM = learned_maps()
    say(f"evaluation finished at {time.time() - T0:.0f} s")

    # ---- panel data (rho distributions for the central configurations) ----
    PANEL = {}
    for dn in DESIGNS:
        for lam in LAMBDAS:
            a = MAIN_ARR[(dn, lam) + CENTRAL]
            f2, f6 = TWO_FOLD[PRIMARY_TWO], SIX_FOLD[PRIMARY_SIX]
            PANEL[f"{dn}|{int(lam)}"] = dict(
                T2_lattice=[float(v) for v in f2(a["L1"][0])[::4]], T2_band=[float(v) for v in f2(a["B1"][0])[::4]],
                E6_band=[float(v) for v in f6(a["B2"][0])[::4]], E6_lattice=[float(v) for v in f6(a["L1"][0])[::4]],
                note="every 4th simulated dataset of the fitted-noise half-half configuration")

    OUT = dict(
        meta=dict(script="angular_structure.py", quick=quick, n_per_set=N_MAIN, n_bootstrap=B_MAIN, n_per_set_sweep_robust=N_SWEEP,
                  base_seed=BASE_SEED, designs={k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
                                                for k, v in DESIGNS.items()},
                  shells=dict(centres_in_lambda=list(SHELL_CENTRES), half_width_in_lambda=SHELL_HW,
                              trough=[SHELL_CENTRES[0] - SHELL_HW, SHELL_CENTRES[0] + SHELL_HW],
                              recovery=[SHELL_CENTRES[1] - SHELL_HW, SHELL_CENTRES[1] + SHELL_HW]),
                  caveats=[
                      "m = 6 amplitude 2|J6(kr)| is identical for ring and torus: six-fold power alone cannot reject a band null; the six-fold test is relative to the m = 2 and 4 power a band carries at the same radius",
                      "raw harmonic power is not comparable between a ring (cos similarity) and a torus (three-phase mean): use the variance fraction rho (random-phase control in robustness.random_phase_control)",
                      "both nulls must be built with noise matched to the data's own radial amplitude: data cleaner than the null inflate false positives (robustness.noise_mismatch); data noisier make the tests conservative",
                      "shells need lambda to about 5 to 10 percent: estimate it from the radial profile (J0 fit) and build the null the same way (robustness.estimated_lambda); a 0.8x or 1.1x error inflates false positives",
                      "the six-fold test presupposes an isotropic lattice (fails at axis ratio 1.5); the two-fold test tolerates axis ratios to about 1.5 (robustness.strain)",
                      "sigma_phi, sigma_x and pi were calibrated to grid-cell data (Gu, Heys) and are applied unchanged to the ring; not calibrated for head-direction data",
                      "every field has an independent random map orientation; aligned axes across fields (or shared orientation within an animal) would change power",
                      "cells uniform at random in rectangular fields without minimum spacing; real fields have irregular masks and non-uniform density",
                      "bootstrap intervals are over simulated datasets (design power); a real-data interval must bootstrap fields or animals, not pairs",
                      "the within-field permutation null of micromap_model.py is anti-conservative (robustness.permutation_null)"],
                  min_pairs_per_field_and_shell=NMIN_PAIRS, min_fields=NMIN_FIELDS, lambdas_um=LAMBDAS,
                  model=dict(sigma_phi_rad=SIGMA_PHI, G_fitted=G_FIT, A_fitted=A_FIT, F_phi=F_PHI, lambda_gu_um=LAM_GU,
                             ridge_from_micromap_model_json=RIDGE_JSON,
                             noise_levels={k: dict(G=min(G_FIT * v, 0.97), A_lattice=profile_amplitudes(min(G_FIT * v, 0.97))[0],
                                                   A_band=profile_amplitudes(min(G_FIT * v, 0.97))[1]) for k, v in NOISE_LEVELS.items()},
                             sigma_x_scales_with_lambda=True),
                  definitions=dict(
                      similarity="lattice: mean of cos over the three phase families (phi1, phi2, phi2 - phi1); band: cos(phi)",
                      c_m="(1/N) sum_pairs (S - Sbar) exp(i m t), t = displacement angle (mod pi), pairs of one field in one shell",
                      raw_power="P_m = 4 |c_m|^2 (squared amplitude of the cos(m (t - t0)) component)",
                      rho_m="P_m / (2 V), V = variance of S over the pairs of the field and shell (variance fraction; pure noise about 2/N)",
                      pooling="pair-count weighted mean over fields with >= 10 pairs in the shell; dataset needs >= 3 such fields",
                      two_fold_test="T2 = rho_2 in the trough shell (0.45 to 0.75 lambda); null = lattice maps (same lambda, noise, sampling); "
                                    "reject if above the 95th percentile of the null",
                      six_fold_test="E6' = rho_6 - rho_2 - rho_4 in the recovery shell (0.95 to 1.25 lambda); null = band maps (same lambda, noise, sampling); "
                                    "reject if above the 95th percentile of the null. Variant E6 = rho_6 - rho_2 (harmonics 2 and 6 only) in 'six_fold_rho6_minus_rho2'",
                      power="fraction of alternative datasets rejected", false_positive_rate="fraction of an independent set of null datasets rejected",
                      bootstrap="95% percentile intervals; calibration null, alternative and validation null resampled together (threshold moves)",
                      sets="L1, L2 = lattice datasets; B1, B2 = banded datasets. Two-fold: calibrate L1, power B1, FPR L2. Six-fold: calibrate B2, power L1, FPR B1.")),
        validation=VAL, bessel=bessel_table(), main=[
            dict(design=k[0], lambda_um=k[1], noise_level=k[2], ridge=k[3], params=r["params"], two_fold=r["two_fold"], six_fold=r["six_fold"],
                 raw_power_variants=r["raw_power_variants"], joint_outcome=r["joint_outcome"],
                 lattice_summary=r["lattice_summary"], band_summary=r["band_summary"]) for k, r in sorted(MAIN.items())],
        headline=HEAD, amplitude_sweep=SWEEP, robustness=ROBUST, learned_maps=LM, panel_data=PANEL)

    # ---- printout ----
    print_report(OUT, MAIN)
    print_summaries(OUT, MAIN)
    OUT["meta"]["runtime_s"] = time.time() - T0
    with open(P(f"angular_structure{sfx}.json"), "w") as f:
        json.dump(nan_to_none(OUT), f, indent=1, default=jdefault)
    say(f"wrote angular_structure{sfx}.json ({os.path.getsize(P(f'angular_structure{sfx}.json')) / 1e3:.0f} kB)")
    if args.cache:
        import pickle
        with open(args.cache, "wb") as f:
            pickle.dump((OUT, MAIN_ARR, ROB, SWEEP_RAW), f)
        say(f"cached arrays to {args.cache}")
    if not args.no_figures:
        make_figures(OUT, MAIN_ARR, ROB, quick)
    OUT["meta"]["runtime_s"] = time.time() - T0
    say(f"DONE in {(time.time() - T0) / 60:.1f} min")
    LOGF.close()


def print_report(OUT, MAIN):
    say("\n" + "=" * 110)
    say("MAIN RESULTS: primary tests, 95% bootstrap intervals in brackets. Two-fold: rho_2 (trough shell) against lattice null. "
        "Six-fold: rho_6 - rho_2 - rho_4 (recovery shell) against band null.")
    say("=" * 110)
    for dn in DESIGNS:
        for lam in LAMBDAS:
            say(f"\n-- {dn}, lambda {lam:.0f} um --")
            say(f"{'noise':7s} {'ridge':11s} {'A':>5s} {'sx':>5s} {'pi':>5s} | {'2-fold power':>20s} {'2-fold FPR':>20s} | {'6-fold power':>20s} {'6-fold FPR':>20s} | pairs/field (tr,rec)")
            for level in NOISE_LEVELS:
                for ridge in RIDGE_NAMES:
                    r = MAIN[(dn, lam, level, ridge)]
                    t2, t6, pr = r["two_fold"][PRIMARY_TWO], r["six_fold"][PRIMARY_SIX], r["params"]
                    npf = r["lattice_summary"]["pairs_per_field"]
                    say(f"{level:7s} {ridge:11s} {pr['A_lattice']:5.3f} {pr['sigma_x_um']:5.1f} {pr['pi']:5.3f} | "
                        f"{fmt_ci(t2['power'], t2['power_ci']):>20s} {fmt_ci(t2['fpr'], t2['fpr_ci']):>20s} | "
                        f"{fmt_ci(t6['power'], t6['power_ci']):>20s} {fmt_ci(t6['fpr'], t6['fpr_ci']):>20s} | "
                        f"{npf['trough']:.0f}, {npf['recovery']:.0f}")
    say("\nSECONDARY TESTS at the fitted noise, half-half ridge (power / FPR):")
    for dn in DESIGNS:
        for lam in LAMBDAS:
            r = MAIN[(dn, lam) + CENTRAL]
            s = "; ".join(f"2-fold {k}: {v['power']:.2f}/{v['fpr']:.2f}" for k, v in r["two_fold"].items())
            s += " || " + "; ".join(f"6-fold {k}: {v['power']:.2f}/{v['fpr']:.2f}" for k, v in r["six_fold"].items())
            s += " || raw power: " + "; ".join(f"{k}: {v['power']:.2f}/{v['fpr']:.2f}" for k, v in r["raw_power_variants"].items())
            say(f"  {dn} {lam:.0f}: {s}")
    say("\nAMPLITUDE SWEEP (half-half ridge): profile amplitude A of the lattice at which power reaches 0.8 (fitted A = %.3f)" % A_FIT)
    for k, ent in OUT["amplitude_sweep"].items():
        a2 = ent["two_fold_trough"]["amplitude_at_power_0p8"]; a6 = ent["six_fold"]["amplitude_at_power_0p8"]
        f = lambda d: "n/a" if d["A"] is None else f"{d['A']:.3f}"
        say(f"  {k:14s} two-fold {f(a2)}   six-fold {f(a6)}   (power at fitted A: "
            f"{np.interp(A_FIT, ent['A_lattice'], ent['two_fold_trough']['power']):.2f} / {np.interp(A_FIT, ent['A_lattice'], ent['six_fold']['power']):.2f})")
    R = OUT["robustness"]

    def pf(v):
        return (f"{v['two_fold_trough']['power']:.2f}/{v['two_fold_trough']['fpr']:.2f} || {v['six_fold']['power']:.2f}/{v['six_fold']['fpr']:.2f}"
                f" || {v['six_fold_rho6_minus_rho2']['power']:.2f}/{v['six_fold_rho6_minus_rho2']['fpr']:.2f}")
    say("\nROBUSTNESS at the central configuration (fitted noise, half-half), power / FPR:  two-fold (rho_2)  ||  six-fold E6' (rho_6 - rho_2 - rho_4)  ||  six-fold E6 (rho_6 - rho_2)")
    for name in ("strain", "warp", "shell_misplacement", "shell_half_width"):
        say(f"  {name}:")
        for tag, d in R[name].items():
            say("    " + f"{tag:14s} " + "   ".join(f"[{p}] {pf(v)}" for p, v in d.items()))
    say("  estimated lambda (shells placed from each dataset's own radial-profile J0 fit; null built the same way):")
    for tag, v in R["estimated_lambda"].items():
        ll, lb = v["lambda_hat_over_lambda_lattice"], v["lambda_hat_over_lambda_band"]
        say(f"    {tag:14s} {pf(v)}   lambda_hat/lambda: lattice median {ll['median']:.3f} (95% {ll['q'][0]:.2f}-{ll['q'][3]:.2f}), band median {lb['median']:.3f} (95% {lb['q'][0]:.2f}-{lb['q'][3]:.2f})")
    say("  noise mismatch (null built at the fitted noise, data at another level):")
    for tag, d in R["noise_mismatch"].items():
        for ridge, dd in d.items():
            say("    " + f"{tag:14s} {ridge:11s} " + "   ".join(f"[{p}] {pf(v)}" for p, v in dd.items()))
    say("  random-phase control (structureless data against the lattice / band null): detection rate")
    for tag, d in R["random_phase_control"].items():
        say(f"    {tag:14s} two-fold rho: band-like {d['two_fold_rho']['power']:.2f} (lattice-like {d['two_fold_rho']['fpr']:.2f}) | raw: "
            f"{d['two_fold_raw']['power']:.2f} ({d['two_fold_raw']['fpr']:.2f}) || six-fold rho: {d['six_fold_rho']['power']:.2f} ({d['six_fold_rho']['fpr']:.2f}) | raw {d['six_fold_raw']['power']:.2f} ({d['six_fold_raw']['fpr']:.2f})")
    say("  within-field permutation null (previous implementation), rho_2 trough: fraction of true datasets above it")
    for tag, d in R["permutation_null"].items():
        say(f"    {tag:14s} lattice {d['lattice_fraction_above_permutation_null']:.2f} (false positive), band {d['band_fraction_above_permutation_null']:.2f}")
    say("\nLEARNED TORI (similarity-to-centre slice): amplitude of m=2 and m=6, odd-harmonic floor, correlation with the ideal lattice")
    for tag, rec in OUT["learned_maps"]["maps"].items():
        say("  " + f"{tag:14s} " + "; ".join(
            f"{sn}: A2 {d['amplitude']['2']:.3f} A6 {d['amplitude']['6']:.3f} floor {d['odd_harmonic_floor']:.3f} r {d['correlation_with_ideal_lattice']:.2f}"
            for sn, d in rec["shells"].items()))


def print_summaries(OUT, MAIN):
    """Headline table, joint outcome, calibration check, learned-map summary."""
    say("\n" + "=" * 110)
    say("HEADLINE: half-half ridge point (range over the three ridge points in parentheses). power [95% CI] (range) / false-positive rate [95% CI]")
    say("=" * 110)
    for dn in DESIGNS:
        for lam in LAMBDAS:
            for level in NOISE_LEVELS:
                h = OUT["headline"][dn][f"lambda_{int(lam)}"][level]
                c = h["half-half"]
                parts = []
                for key, nm in (("two_fold", "two-fold"), ("six_fold", "six-fold")):
                    pw = [h[r][key]["power"] for r in RIDGE_NAMES]
                    parts.append(f"{nm} power {fmt_ci(c[key]['power'], c[key]['power_ci'])} ({min(pw):.2f}-{max(pw):.2f}), FPR {fmt_ci(c[key]['fpr'], c[key]['fpr_ci'])}")
                say(f"{dn:9s} {lam:3.0f} um  {level:7s} (A {c['A_lattice']:.3f}) | " + " | ".join(parts))
    say("\nJOINT OUTCOME at the fitted noise, half-half ridge (fractions of datasets: two-fold test only / six-fold test only / both / neither rejected)")
    for dn in DESIGNS:
        for lam in LAMBDAS:
            j = MAIN[(dn, lam) + CENTRAL]["joint_outcome"]
            for tl in ("true_lattice", "true_band"):
                d = j[tl]
                say(f"  {dn:9s} {lam:3.0f} um  {tl:12s}: two-fold only {d['two_fold_only']:.2f}, six-fold only {d['six_fold_only']:.2f}, both {d['both']:.2f}, neither {d['neither']:.2f}")
    say("\nCALIBRATION of the matched nulls (false-positive rate on independent null datasets, all 36 configurations)")
    for key, getter, nm in (("two-fold", lambda r: r["two_fold"][PRIMARY_TWO], "T2"), ("six-fold", lambda r: r["six_fold"][PRIMARY_SIX], "E6'")):
        f = np.array([getter(r)["fpr"] for r in MAIN.values()])
        inside = sum(getter(r)["fpr_ci"][0] <= 0.05 <= getter(r)["fpr_ci"][1] for r in MAIN.values())
        say(f"  {key} ({nm}): mean {f.mean():.3f}, range {f.min():.3f}-{f.max():.3f}; 0.05 inside the bootstrap interval in {inside} of {len(f)} configurations")
    LMm = OUT["learned_maps"]["maps"]
    ref = next(iter(LMm.values()))["shells"]
    say("\nLEARNED TORI, two-fold content (similarity-to-centre slice; ideal ring and ideal torus built on the same pixels from the network's own wavevector)")
    for sn in SHELL_NAMES:
        ratios = [rec["shells"][sn]["ratio_amp2_over_amp6"] for rec in LMm.values()]
        a2 = [rec["shells"][sn]["amplitude"]["2"] for rec in LMm.values()]
        a6 = [rec["shells"][sn]["amplitude"]["6"] for rec in LMm.values()]
        a6o = [rec["shells"][sn]["m6_amplitude_over_ideal"] for rec in LMm.values()]
        rb = ref[sn]["ideal_band_amplitude"]
        say(f"  {sn:9s}: m=2 amplitude {min(a2):.3f}-{max(a2):.3f} (ideal ring {rb['2']:.2f}, ideal torus {ref[sn]['ideal_lattice_amplitude']['2']:.3f}); "
            f"m=6 amplitude {min(a6):.2f}-{max(a6):.2f} (ideal {ref[sn]['ideal_lattice_amplitude']['6']:.2f}); ratio m2/m6 {min(ratios):.3f}-{max(ratios):.3f} "
            f"(ideal ring {rb['2'] / rb['6']:.2f}); {len(ratios)} tori")


if __name__ == "__main__":
    main()
