"""Measurement model of the periodic phase map and the profile-shape test (Figure S9B).

Measurement model of the periodic phase map, and the test of the profile shape (Figure S9B; Methods, Measurement model).

What it tests and why. The learned kernel is translation-invariant, so the read-out assigns every unit a grid phase that is a linear
function of its anatomical position, phi_j = k_j . x. The anatomical imprint is therefore a periodic map, and phase similarity against
anatomical distance has a fixed shape. The two published two-photon datasets (Heys et al., 2014; Gu et al., 2018) see a noisy version
of that map: a neighbour correlation of about 0.2 (Heys) and a positive relation of phase distance to anatomical distance only within
about 120 um (Gu). Noise on the weights of a simulated sheet, or deletion of its units, perturbs the dynamics but leaves every
surviving unit's phase in place, so it cannot produce either number. This script builds the measurement model and asks whether the
published data could discriminate the predicted shape.

  (1) Analytic shape. For any single-|k| periodic map sampled isotropically in 2D the radially averaged similarity is J0(2 pi r /
      lambda): trough at 0.610 lambda (depth -0.403), recovery at 1.117 lambda (height 0.300), recovery/trough = 1.83. This is
      verified against the intact curve of the saved periodic map (`micromap.json`, seed 1, n_ic 320). A cosine (trough 0.5,
      recovery 1.0, ratio 2.0) is what a stripe map gives when distance is measured along the wavevector (a 1D sample such as a
      probe); isotropic 2D sampling of a stripe map also gives J0, which matters for how the shape test is read.
  (2) Measurement model: positional jitter sigma_x of somata relative to the developmental lattice (Gaussian, per axis), per-cell
      phase-estimation noise (wrapped Gaussian, calibrated to Gu's 1D-to-2D r^2 = 0.71), a mixture fraction pi of cells with random
      phase, an affine shear, and sampling matched to each dataset (Gu: 410 x 410 um fields, 30 um bins, their phase-distance
      statistic, 10,246 pairs; Heys: 16 fields of 375 x 298 um, 259 cells, pairs > 20 um, 10 um bins and a 30 um moving window,
      correlation approximated by the cosine of the phase difference). Jitter multiplies the fundamental by exp(-k^2 sigma_x^2), the
      mixture by (1 - pi)^2 and phase noise by exp(-sigma_phi^2); none moves the trough or the recovery (checked numerically).
  (3) Fit (sigma_x, pi, lambda) to two numbers (Heys's 0.2 at 20 to 50 um; Gu's 120 um range), which leaves a one-parameter ridge in
      (sigma_x, pi); then predict Gu's phase-cluster lattice grid score against 200 phase permutations, Gu's folding-triangle score
      against 100 permutations (both re-implemented from Gu's STAR Methods) and the trough-to-recovery ratio, and report the minimum
      detectable recurrence for each dataset's pair count.
  (4) Likelihood comparison of J0, cosine and monotone decay on simulated Heys-like and Gu-like samples from the fitted model: can
      the published designs tell the shapes apart?
  (5) The one parameter-free number: lambda in units of the inhibitory width (continuum lambda_c = 3.27 sigma_i for sigma_e/sigma_i =
      1/2), with the literature range of recurrent inhibition in layer II turned into micrometres (Methods, Width of inhibition).

Input: `micromap.json` in `data/records/` (the intact curve of a periodic map; the script that wrote it is not in this repository).
Outputs, in OUT_DIR: `micromap_model.log` (the printout), `micromap_model.json` (every number) and
`micromap_model.png` (profiles with placeholders for the data); with `--quick` the names end in `_quick`.
Commands (from the repository root):
    python analysis/micromap_model.py            full run (about 10 to 20 minutes on a loaded machine)
    python analysis/micromap_model.py --quick    smoke test at reduced counts
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, json, time
import numpy as np
from numpy.fft import fft2, ifft2
from scipy.special import j0
from scipy.optimize import minimize_scalar, brentq, least_squares
from scipy.spatial import Delaunay
from scipy.ndimage import maximum_filter, rotate

QUICK = "--quick" in sys.argv
T0 = time.time()
LOG = open(paths.out("micromap_model_quick.log" if QUICK else "micromap_model.log"), "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n"); LOG.flush()


OUT = {"quick": QUICK, "sources": {}}

# ---------------------------------------------------------------------------------------------
# Published design numbers used for sampling (from the two papers; the sources are recorded in OUT['sources'])
# ---------------------------------------------------------------------------------------------
GU = dict(fov=(410.0, 410.0), n_fov=17, n_pairs=10246, bin_um=30.0, range_um=120.0, r2_1d_2d=0.71,
          n_perm_grid=200, n_perm_fold=100, fold_r_max=50.0)
HEYS = dict(fov=(375.0, 298.0), n_fov=16, n_cells=259, min_pair_um=20.0, bin_um=10.0, window_um=30.0,
            near=(20.0, 50.0), trough=(111.0, 147.0), recov=(200.0, 256.0), near_corr=0.2)
# Gu: 10,246 pairs in 17 modules -> about 35 cells per module field (35*34/2 = 595; 17*595 = 10,115).
# (16 cells per field would give only 2,040 pairs in 17 fields, so the published pair count is used as the binding constraint.)
GU["cells_per_fov"] = int(round((1 + np.sqrt(1 + 8 * GU["n_pairs"] / GU["n_fov"])) / 2))
HEYS["cells_per_fov"] = HEYS["n_cells"] / HEYS["n_fov"]
OUT["sources"]["Gu2018"] = ("Gu et al. 2018 Cell 175:736: Fig 4G legend "
                            "(bin 30 um; 10,246 pairs in 17 modules of six mice; blue box <= 120 um); Results "
                            "(r2 = 0.71, 1D vs 2D phase distance); STAR Methods 'Grid score of phase clusters' "
                            "(percentile a in 5..30, bin b in 10..25 um, 200 phase-permuted shuffles), "
                            "'Folding triangle analysis' (r = min(s/2, 50 um), >= 4 cells, Delaunay, score = "
                            "union area / sum of triangle areas, 100 within-group phase permutations); FOV about "
                            "410 x 410 um")
OUT["sources"]["Heys2014"] = ("Heys, Rangarajan, Dombeck 2014 Neuron 84:1079: 259 grid cells, 16 fields, "
                              "eight fields of 375 +/- 7 by 298 +/- 5 um; pairs > 20 um; 10 um bins and 30 um "
                              "moving window; bands 20-50 (higher), 111-147 (lower), 200-256 um (not different "
                              "from shuffle); shuffle = reassign firing patterns within field; neighbour "
                              "correlation about 0.2 (Fig 4B)")

# ---------------------------------------------------------------------------------------------
# Section 1: analytic shape, and the model's own curve
# ---------------------------------------------------------------------------------------------
say("=" * 100)
say("SECTION 1: analytic radial profile and the model's intact curve (micromap.json)")
say("=" * 100)
x_tr = minimize_scalar(j0, bounds=(2.5, 5.5), method="bounded").x
x_rc = minimize_scalar(lambda x: -j0(x), bounds=(5.5, 9.0), method="bounded").x
x_z1 = brentq(j0, 1.0, 3.0)
J0_TROUGH, J0_RECOV, J0_ZERO = x_tr / (2 * np.pi), x_rc / (2 * np.pi), x_z1 / (2 * np.pi)
say(f"J0(2 pi r/lambda): first zero at {J0_ZERO:.4f} lambda; trough at {J0_TROUGH:.4f} lambda "
    f"(depth {j0(x_tr):+.4f}); recovery at {J0_RECOV:.4f} lambda (height {j0(x_rc):+.4f}); "
    f"recovery/trough = {J0_RECOV / J0_TROUGH:.4f}")
say("cosine (1D sample along the wavevector): trough 0.5, recovery 1.0, ratio 2.0")
heys_mid_ratio = np.mean(HEYS["recov"]) / np.mean(HEYS["trough"])
say(f"Heys 2014 band midpoints: trough {np.mean(HEYS['trough']):.0f} um, recovery {np.mean(HEYS['recov']):.0f} um, "
    f"ratio {heys_mid_ratio:.3f}; ratio range from band edges {HEYS['recov'][0] / HEYS['trough'][1]:.2f} to "
    f"{HEYS['recov'][1] / HEYS['trough'][0]:.2f}")
OUT["analytic"] = dict(J0_zero=J0_ZERO, J0_trough=J0_TROUGH, J0_depth=float(j0(x_tr)), J0_recov=J0_RECOV,
                       J0_height=float(j0(x_rc)), J0_ratio=J0_RECOV / J0_TROUGH, cos_ratio=2.0,
                       heys_midpoint_ratio=float(heys_mid_ratio),
                       heys_ratio_range=[HEYS["recov"][0] / HEYS["trough"][1], HEYS["recov"][1] / HEYS["trough"][0]])

mm = json.load(open(paths.rec("micromap.json")))
N = mm["N"]; ks = [np.array(k) for k in mm["wavevectors"]]
lam_json = mm["wavelength_px"]
lam_used = N / np.mean([np.linalg.norm(k) for k in ks[:2]])      # the two wavevectors the phase map used
cur = mm["conditions"]["intact"]
dist = np.array(cur["distance_px"]); sim = np.array([np.nan if v is None else v for v in cur["similarity"]])
psi = np.array(cur["phase_map"])                                  # (N, N, 2)
say(f"micromap.json: wavevectors {[k.tolist() for k in ks]} cycles/box; wavelength reported {lam_json:.2f} px "
    f"(mean of three |k|); the two wavevectors used for the phase map give {lam_used:.2f} px")
# how linear is the phase map?
yy, xx = np.mgrid[0:N, 0:N]
lin = []
for c in range(2):
    pred = 2 * np.pi * (ks[c][0] * yy + ks[c][1] * xx) / N
    r1 = np.abs(np.mean(np.exp(1j * (psi[:, :, c] - pred)))); r2 = np.abs(np.mean(np.exp(1j * (psi[:, :, c] + pred))))
    lin.append(max(r1, r2))
say(f"phase map against a perfect linear map phi = k.x: mean resultant length {lin[0]:.4f}, {lin[1]:.4f} "
    f"(1 = perfectly linear; sign convention free)")
# exact expectation for a perfect linear map on the discrete periodic sheet, binned like micromap.py
dy = (yy - N // 2); dx = (xx - N // 2)
dd = np.sqrt(dy ** 2 + dx ** 2)
exact = np.zeros((N, N))
for c in range(2):
    exact += np.cos(2 * np.pi * (ks[c][0] * dy + ks[c][1] * dx) / N) / 2
bins = np.arange(0, N // 2 + 1, 1.0)
idx = np.digitize(dd.ravel(), bins) - 1
exact_curve = np.array([exact.ravel()[idx == b].mean() for b in range(len(bins) - 1)])
ok = ~np.isnan(sim)
rms = np.sqrt(np.mean((sim[ok] - exact_curve[ok]) ** 2))
say(f"model intact curve against the exact perfect-map expectation on the same pixels: RMS difference {rms:.4f}")
# model trough and recovery at 1-px resolution, then from a J0 fit with free amplitude and wavelength
i_tr = int(np.nanargmin(sim[: int(lam_used)])); i_rc = int(0.75 * lam_used) + int(np.nanargmax(sim[int(0.75 * lam_used): int(1.4 * lam_used)]))
say(f"model curve: trough {sim[i_tr]:+.3f} at {dist[i_tr]:.1f} px = {dist[i_tr] / lam_used:.3f} lambda_used "
    f"({dist[i_tr] / lam_json:.3f} lambda_reported); recovery {sim[i_rc]:+.3f} at {dist[i_rc]:.1f} px = "
    f"{dist[i_rc] / lam_used:.3f} lambda_used ({dist[i_rc] / lam_json:.3f} lambda_reported); "
    f"ratio {dist[i_rc] / dist[i_tr]:.3f} (1-px bins: {(dist[i_rc] - 0.5) / (dist[i_tr] + 0.5):.2f} to "
    f"{(dist[i_rc] + 0.5) / (dist[i_tr] - 0.5):.2f})")


def fit_j0(r, y, lam0, w=None):
    def res(p):
        return (p[0] * j0(2 * np.pi * r / p[1]) + p[2] - y) * (1.0 if w is None else w)
    f = least_squares(res, [1.0, lam0, 0.0], bounds=([0, 0.3 * lam0, -1], [2, 3 * lam0, 1]))
    return f.x, float(np.sum(f.fun ** 2))


p_m, _ = fit_j0(dist[ok][1:], sim[ok][1:], lam_used)
say(f"J0 fit to the model curve (r >= 1.5 px): amplitude {p_m[0]:.3f}, lambda {p_m[1]:.2f} px, offset {p_m[2]:+.3f} "
    f"-> trough at {J0_TROUGH * p_m[1]:.1f} px, recovery at {J0_RECOV * p_m[1]:.1f} px")
OUT["model_curve"] = dict(lambda_reported_px=lam_json, lambda_used_px=lam_used, linearity=lin,
                          rms_vs_exact=float(rms), trough_px=float(dist[i_tr]), trough=float(sim[i_tr]),
                          recov_px=float(dist[i_rc]), recov=float(sim[i_rc]), ratio=float(dist[i_rc] / dist[i_tr]),
                          j0_fit=dict(amplitude=float(p_m[0]), lambda_px=float(p_m[1]), offset=float(p_m[2])),
                          curve_px=dist.tolist(), curve=[None if np.isnan(v) else float(v) for v in sim],
                          exact_curve=exact_curve.tolist())

# ---------------------------------------------------------------------------------------------
# Section 2: the measurement model
# ---------------------------------------------------------------------------------------------
say("\n" + "=" * 100)
say("SECTION 2: measurement model (jitter sigma_x, phase noise sigma_phi, mixture pi, shear)")
say("=" * 100)


def hex_basis(lam):
    """Two wavevectors at 60 degrees with |k| = 2 pi / lam, and the direct-lattice basis a_i.k_j = 2 pi d_ij."""
    k = 2 * np.pi / lam
    K = np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]]) * k          # rows k1, k2
    A = 2 * np.pi * np.linalg.inv(K).T                              # rows a1, a2; |a| = 2 lam / sqrt(3)
    return K, A


def make_cells(rng, n, fov):
    return np.c_[rng.uniform(0, fov[0], n), rng.uniform(0, fov[1], n)]


def true_phases(x, K, shear=0.0, rot=0.0):
    """phi_j = k_j . (R S x): shear S = [[1, s], [0, 1]], rotation R of the lattice by rot radians."""
    S = np.array([[1.0, shear], [0.0, 1.0]])
    R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    return (x @ (R @ S).T) @ K.T                                     # (n, 2) radians, unwrapped


def measure(rng, x_obs, K, sigma_x=0.0, sigma_phi=0.0, pi_mix=0.0, shear=0.0, rot=0.0):
    """Observed soma position x_obs; developmental position x_obs - e (e ~ N(0, sigma_x^2));
    phase from the developmental position; wrapped Gaussian estimation noise; mixture."""
    n = len(x_obs)
    x_dev = x_obs - sigma_x * rng.standard_normal(x_obs.shape)
    phi = true_phases(x_dev, K, shear, rot)
    phi = phi + sigma_phi * rng.standard_normal(phi.shape)
    if pi_mix > 0:
        m = rng.random(n) < pi_mix
        phi[m] = rng.uniform(0, 2 * np.pi, (m.sum(), 2))
    return np.mod(phi, 2 * np.pi)


def cos_sim(phi_i, phi_j, hexagonal=True):
    """Phase similarity. Hexagonal: mean of cos over the THREE stripe families (k1, k2, k3 = k2 - k1,
    whose phase is phi2 - phi1), which is six-fold symmetric. micromap.py averaged over two wavevectors
    only, which has the same radial profile (J0) but only two-fold angular symmetry. Stripe: one family."""
    d = phi_i - phi_j
    if not hexagonal:
        return np.cos(d[..., 0])
    return (np.cos(d[..., 0]) + np.cos(d[..., 1]) + np.cos(d[..., 1] - d[..., 0])) / 3


def phase_noise_factor(s):
    """Expected amplitude factor from per-component wrapped-Gaussian phase noise s on both cells:
    exp(-s^2) for the k1 and k2 terms, exp(-2 s^2) for the k3 = k2 - k1 term."""
    return (2 * np.exp(-s ** 2) + np.exp(-2 * s ** 2)) / 3


def gu_phase_distance(phi_i, phi_j, A_unit):
    """Gu's phase distance: Euclidean distance between the two phase points in the unit rhombus,
    minimised over the nine lattice images; in units of the lattice spacing (max 1/sqrt(3) = 0.577)."""
    f = (phi_i - phi_j) / (2 * np.pi)                                # fractional offsets, any real
    f = f - np.round(f)                                              # wrapped to [-0.5, 0.5)
    best = None
    for n1 in (-1, 0, 1):
        for n2 in (-1, 0, 1):
            p = (f[:, 0] + n1)[:, None] * A_unit[0] + (f[:, 1] + n2)[:, None] * A_unit[1]
            d = np.linalg.norm(p, axis=1)
            best = d if best is None else np.minimum(best, d)
    return best


K_UNIT, A_UNIT = hex_basis(1.0)
A_UNIT = A_UNIT / np.linalg.norm(A_UNIT[0])                          # unit lattice spacing


def calibrate_sigma_phi(rng, r2_target=0.71, n=4000, both_noisy=False):
    """sigma_phi (radians per phase component) such that the squared Pearson correlation between
    true and noisy pairwise Gu phase distances is r2_target. both_noisy: the two estimates each
    carry the noise (symmetric reading of Gu's 1D-against-2D comparison)."""
    phi = rng.uniform(0, 2 * np.pi, (n, 2))
    i = rng.integers(0, n, 60000); j = rng.integers(0, n, 60000); keep = i != j; i, j = i[keep], j[keep]
    d_true = gu_phase_distance(phi[i], phi[j], A_UNIT)
    eta1 = rng.standard_normal((n, 2)); eta2 = rng.standard_normal((n, 2))

    def r2(s):
        p1 = phi + s * eta1
        p2 = phi + s * eta2 if both_noisy else phi
        d1 = gu_phase_distance(p1[i], p1[j], A_UNIT); d2 = gu_phase_distance(p2[i], p2[j], A_UNIT)
        return np.corrcoef(d1, d2)[0, 1] ** 2
    return brentq(lambda s: r2(s) - r2_target, 0.02, 2.0, xtol=1e-3)


rng = np.random.default_rng(0)
SIGMA_PHI = calibrate_sigma_phi(rng)
SIGMA_PHI_SYM = calibrate_sigma_phi(rng, both_noisy=True)
F_PHI = phase_noise_factor(SIGMA_PHI)
say(f"phase-estimation noise calibrated to Gu's r^2 = {GU['r2_1d_2d']}: sigma_phi = {SIGMA_PHI:.3f} rad per component "
    f"= {SIGMA_PHI / (2 * np.pi):.3f} cycles (2D phases taken as truth; conservative); symmetric reading "
    f"(both estimates noisy): {SIGMA_PHI_SYM:.3f} rad. Amplitude factor (2 exp(-s^2) + exp(-2 s^2))/3 = {F_PHI:.3f} "
    f"(symmetric {phase_noise_factor(SIGMA_PHI_SYM):.3f})")
OUT["sigma_phi"] = dict(rad=float(SIGMA_PHI), cycles=float(SIGMA_PHI / (2 * np.pi)), factor=float(F_PHI),
                        symmetric_rad=float(SIGMA_PHI_SYM), symmetric_factor=float(phase_noise_factor(SIGMA_PHI_SYM)))


def radial_curve(rng, lam, sigma_x, pi_mix, sigma_phi, shear=0.0, n_cells=6000, box=None, n_pairs=600000,
                 bin_um=10.0, r_max=None):
    """Large-sample radial similarity curve of the measurement model (cos statistic), isotropic 2D sampling."""
    box = box or (6 * lam, 6 * lam)
    K, _ = hex_basis(lam)
    x = make_cells(rng, n_cells, box)
    phi = measure(rng, x, K, sigma_x, sigma_phi, pi_mix, shear)
    i = rng.integers(0, n_cells, n_pairs); j = rng.integers(0, n_cells, n_pairs); keep = i != j; i, j = i[keep], j[keep]
    d = np.linalg.norm(x[i] - x[j], axis=1); s = cos_sim(phi[i], phi[j])
    r_max = r_max or 2.0 * lam
    edges = np.arange(0, r_max + bin_um, bin_um)
    b = np.digitize(d, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    cnt = np.bincount(b[ok], minlength=len(edges) - 1)
    mean = np.bincount(b[ok], weights=s[ok], minlength=len(edges) - 1) / np.maximum(cnt, 1)
    return edges[:-1] + bin_um / 2, mean, cnt


say("\nDerivation check (lambda = 300 um, large samples, free J0 fit of amplitude, lambda, offset):")
say(f"{'sigma_x/lam':>11s} {'pi':>5s} {'shear':>6s} | {'A_fit':>6s} {'A_pred':>6s} | {'lam_fit':>7s} {'trough':>7s} {'recov':>7s} {'ratio':>6s}")
LAM0 = 300.0
deriv = []
for sx, pm, sh in [(0, 0, 0), (0.05, 0, 0), (0.10, 0, 0), (0.15, 0, 0), (0, 0.2, 0), (0, 0.4, 0), (0.10, 0.2, 0), (0.10, 0.2, 0.25)]:
    r, m, c = radial_curve(rng, LAM0, sx * LAM0, pm, SIGMA_PHI, sh, n_cells=3000 if QUICK else 6000,
                           n_pairs=200000 if QUICK else 600000)
    sel = (r > 10) & (c > 50)
    p, _ = fit_j0(r[sel], m[sel], LAM0, w=np.sqrt(c[sel]))
    k = 2 * np.pi / LAM0
    A_pred = (1 - pm) ** 2 * np.exp(-(k * sx * LAM0) ** 2) * F_PHI
    say(f"{sx:11.2f} {pm:5.2f} {sh:6.2f} | {p[0]:6.3f} {A_pred:6.3f} | {p[1]:7.1f} {J0_TROUGH * p[1]:7.1f} "
        f"{J0_RECOV * p[1]:7.1f} {J0_RECOV / J0_TROUGH:6.3f}")
    deriv.append(dict(sigma_x_over_lam=sx, pi=pm, shear=sh, A_fit=float(p[0]), A_pred=float(A_pred),
                      lam_fit=float(p[1]), offset=float(p[2])))
OUT["derivation_check"] = deriv
say("(jitter and mixture change A only; a 0.25 shear stretches the fitted wavelength along one axis, "
    "so the radial profile is a mixture of two wavelengths; the isotropic J0 still fits with lam_fit "
    "as the radial average)")

# ---------------------------------------------------------------------------------------------
# Dataset-matched samplers and statistics
# ---------------------------------------------------------------------------------------------


def sample_dataset(rng, design, lam, sigma_x, pi_mix, sigma_phi, shear=0.0, cells_per_fov=None, n_fov=None):
    """List of fields, each (positions, measured phases); each field has its own random lattice
    orientation and offset (different animals / fields)."""
    K, _ = hex_basis(lam)
    n_fov = n_fov or design["n_fov"]
    cpf = cells_per_fov or design["cells_per_fov"]
    fields = []
    for f in range(n_fov):
        n = int(round(cpf + (rng.random() - 0.5) * 0.0)) if isinstance(cpf, int) else int(rng.poisson(cpf))
        n = max(n, 4)
        x = make_cells(rng, n, design["fov"])
        rot = rng.uniform(0, 2 * np.pi)
        x0 = rng.uniform(0, lam, 2)
        phi = measure(rng, x + x0, K, sigma_x, sigma_phi, pi_mix, shear, rot)
        fields.append((x, phi))
    return fields


def pairs_of(fields, stat="cos", lam=None):
    """All within-field pairs: distances, statistic, field index, cell indices."""
    D, S, F, I, J = [], [], [], [], []
    for f, (x, phi) in enumerate(fields):
        n = len(x); iu, ju = np.triu_indices(n, 1)
        D.append(np.linalg.norm(x[iu] - x[ju], axis=1))
        S.append(cos_sim(phi[iu], phi[ju]) if stat == "cos" else gu_phase_distance(phi[iu], phi[ju], A_UNIT))
        F.append(np.full(len(iu), f)); I.append(iu); J.append(ju)
    return np.concatenate(D), np.concatenate(S), np.concatenate(F), np.concatenate(I), np.concatenate(J)


def binned(d, s, edges):
    b = np.digitize(d, edges) - 1; ok = (b >= 0) & (b < len(edges) - 1)
    cnt = np.bincount(b[ok], minlength=len(edges) - 1)
    mean = np.bincount(b[ok], weights=s[ok], minlength=len(edges) - 1) / np.maximum(cnt, 1)
    sq = np.bincount(b[ok], weights=s[ok] ** 2, minlength=len(edges) - 1) / np.maximum(cnt, 1)
    se = np.sqrt(np.maximum(sq - mean ** 2, 0) / np.maximum(cnt, 1))
    mean[cnt == 0] = np.nan
    return mean, se, cnt


def permute_within_fields(rng, fields):
    return [(x, phi[rng.permutation(len(phi))]) for x, phi in fields]


def moving_window(d, s, centres, half):
    out = np.full(len(centres), np.nan); n = np.zeros(len(centres), int)
    for k, c in enumerate(centres):
        m = (d >= c - half) & (d < c + half)
        n[k] = m.sum()
        if n[k] > 0:
            out[k] = s[m].mean()
    return out, n


# ---------------------------------------------------------------------------------------------
# Section 3: fit to two numbers, then predict
# ---------------------------------------------------------------------------------------------
say("\n" + "=" * 100)
say("SECTION 3: fit (sigma_x, pi, lambda) to Heys's 0.2 at 20-50 um and Gu's 120 um range; then predict")
say("=" * 100)


def gu_expected_curve(rng, lam, sigma_x, pi_mix, sigma_phi, n_fov=120, cpf=35):
    """Expected Gu curve (phase distance in 30 um bins) with many fields; crossing of the shuffle mean."""
    fields = sample_dataset(rng, GU, lam, sigma_x, pi_mix, sigma_phi, cells_per_fov=cpf, n_fov=n_fov)
    d, s, *_ = pairs_of(fields, "gu")
    edges = np.arange(0, 600 + GU["bin_um"], GU["bin_um"])
    mean, se, cnt = binned(d, s, edges)
    return edges[:-1] + GU["bin_um"] / 2, mean, se, cnt, float(s.mean())


def gu_crossing(rng, lam, sigma_x, pi_mix, sigma_phi, fine=True):
    """Distance at which the expected Gu phase distance first crosses the overall (shuffle) mean, by a
    fine-binned large sample (the model's 'local range')."""
    K, _ = hex_basis(lam)
    n = 3000 if QUICK else 8000
    x = make_cells(rng, n, (5 * lam, 5 * lam))
    phi = measure(rng, x, K, sigma_x, sigma_phi, pi_mix)
    i = rng.integers(0, n, 400000); j = rng.integers(0, n, 400000); k = i != j; i, j = i[k], j[k]
    d = np.linalg.norm(x[i] - x[j], axis=1); s = gu_phase_distance(phi[i], phi[j], A_UNIT)
    edges = np.arange(0, 1.2 * lam, 5.0)
    m, se, c = binned(d, s, edges); r = edges[:-1] + 2.5
    base = s[d > 2 * lam].mean() if np.any(d > 2 * lam) else s.mean()
    dev = m - base
    idx = np.where((dev[:-1] < 0) & (dev[1:] >= 0) & (c[:-1] > 100))[0]
    if len(idx) == 0:
        return np.nan, base
    k0 = idx[0]
    return float(r[k0] + 5.0 * dev[k0] / (dev[k0] - dev[k0 + 1])), base


# 3a: lambda from Gu's range. For the cos statistic the crossing is the J0 zero at 0.3827 lambda; for Gu's
# phase-distance statistic it is found numerically (slightly different because the statistic is nonlinear).
cross_cos = J0_ZERO
lam_from_gu_cos = GU["range_um"] / cross_cos
say(f"cos statistic: zero crossing at {cross_cos:.4f} lambda -> lambda = 120/{cross_cos:.4f} = {lam_from_gu_cos:.1f} um; "
    f"with the crossing anywhere in Gu's bin resolution [105, 150] um: lambda in "
    f"[{105 / cross_cos:.0f}, {150 / cross_cos:.0f}] um")
cr_frac = []
for sx, pm in [(0.0, 0.0), (0.0, 0.3), (0.12, 0.0)]:
    cr, base = gu_crossing(rng, 300.0, sx * 300.0, pm, SIGMA_PHI)
    cr_frac.append(cr / 300.0)
    say(f"  Gu phase-distance statistic, lambda 300, sigma_x/lam {sx}, pi {pm}: crossing at {cr:.1f} um = {cr / 300:.4f} lambda "
        f"(shuffle mean phase distance {base:.3f} spacings)")
CROSS_GU = float(np.nanmean(cr_frac))
LAM_GU = GU["range_um"] / CROSS_GU
say(f"-> Gu-statistic crossing {CROSS_GU:.4f} lambda; lambda fitted to Gu's 120 um range = {LAM_GU:.1f} um "
    f"(bin-resolution interval [{105 / CROSS_GU:.0f}, {150 / CROSS_GU:.0f}] um)")

# 3b: amplitude from Heys's 0.2 at 20-50 um (pairs in the band, Heys-like sampling), at lambda = LAM_GU
k_gu = 2 * np.pi / LAM_GU
# pair-distance density in the band is about proportional to r (2D), so weight J0 by r
rr = np.linspace(HEYS["near"][0], HEYS["near"][1], 200)
J0_near = np.sum(j0(k_gu * rr) * rr) / np.sum(rr)
A_NEEDED = HEYS["near_corr"] / J0_near                 # total amplitude (1-pi)^2 exp(-k^2 sx^2) exp(-sphi^2)
G_NEEDED = A_NEEDED / F_PHI                           # the part carried by jitter and mixture
say(f"Heys's 0.2 at 20-50 um: mean J0 over the band at lambda {LAM_GU:.0f} = {J0_near:.3f} -> amplitude A = {A_NEEDED:.3f}; "
    f"after the phase-noise factor {F_PHI:.3f}, jitter and mixture must supply "
    f"(1-pi)^2 exp(-k^2 sigma_x^2) = {G_NEEDED:.3f}")
if G_NEEDED > 1:
    say("  WARNING: Heys's neighbour correlation exceeds what the phase-noise factor allows; ridge empty")
sx_max = np.sqrt(-np.log(min(G_NEEDED, 0.999))) / k_gu
pi_max = 1 - np.sqrt(min(G_NEEDED, 1.0))
say(f"the fit is a RIDGE, not a point: sigma_x in [0, {sx_max:.1f} um] (= {sx_max / LAM_GU:.3f} lambda) as pi goes from "
    f"{pi_max:.3f} to 0")
RIDGE = []
for name, frac in [("all-mixture", 0.0), ("half-half", 0.5), ("all-jitter", 1.0)]:
    sx = frac * sx_max
    g_j = np.exp(-(k_gu * sx) ** 2)
    pm = 1 - np.sqrt(G_NEEDED / g_j)
    RIDGE.append(dict(name=name, sigma_x_um=float(sx), sigma_x_over_lam=float(sx / LAM_GU), pi=float(pm)))
    say(f"  ridge point {name:12s}: sigma_x = {sx:5.1f} um ({sx / LAM_GU:.3f} lambda), pi = {pm:.3f}")
OUT["fit"] = dict(lambda_um=float(LAM_GU), lambda_interval_um=[105 / CROSS_GU, 150 / CROSS_GU],
                  gu_crossing_frac=CROSS_GU, cos_crossing_frac=float(cross_cos), lambda_from_cos=float(lam_from_gu_cos),
                  J0_mean_near=float(J0_near), A_total=float(A_NEEDED), G_jitter_mixture=float(G_NEEDED),
                  sigma_x_max_um=float(sx_max), pi_max=float(pi_max), ridge=RIDGE,
                  predicted_trough_um=float(J0_TROUGH * LAM_GU), predicted_recov_um=float(J0_RECOV * LAM_GU),
                  predicted_lattice_constant_um=float(2 * LAM_GU / np.sqrt(3)))
say(f"predictions at lambda {LAM_GU:.0f} um: trough at {J0_TROUGH * LAM_GU:.0f} um, recovery at {J0_RECOV * LAM_GU:.0f} um, "
    f"ratio {J0_RECOV / J0_TROUGH:.2f}; same-phase lattice constant 2 lambda/sqrt(3) = {2 * LAM_GU / np.sqrt(3):.0f} um")
say(f"COMPARE Heys 2014: trough band {HEYS['trough']} um, recovery band {HEYS['recov']} um -> J0 gives lambda "
    f"{HEYS['trough'][0] / J0_TROUGH:.0f}-{HEYS['trough'][1] / J0_TROUGH:.0f} um from the trough and "
    f"{HEYS['recov'][0] / J0_RECOV:.0f}-{HEYS['recov'][1] / J0_RECOV:.0f} um from the recovery")
LAM_HEYS = np.mean(HEYS["trough"]) / J0_TROUGH
say(f"alternative fit, lambda from Heys's trough midpoint: {LAM_HEYS:.0f} um -> Gu's range would be "
    f"{CROSS_GU * LAM_HEYS:.0f} um (observed 120); the two datasets disagree on lambda by a factor "
    f"{LAM_GU / LAM_HEYS:.2f} under one J0")
OUT["fit"]["lambda_from_heys_trough_um"] = float(LAM_HEYS)
OUT["fit"]["gu_range_if_heys_lambda_um"] = float(CROSS_GU * LAM_HEYS)
OUT["fit"]["lambda_ratio_gu_over_heys"] = float(LAM_GU / LAM_HEYS)

# ---------------------------------------------------------------------------------------------
# Gu's analyses, re-implemented from the STAR Methods
# ---------------------------------------------------------------------------------------------


def gridness_annuli(ac, b_um, r_peaks):
    """Gu/Yoon-style grid score: max over annuli (Ri in [0.5 r, r], Ro in (Ri, 1.5 r]) of
    min(corr60, corr120) - max(corr30, corr90, corr150), on the autocorrelogram. No ellipse
    correction (the simulated lattice is regular unless shear is set)."""
    n = ac.shape[0]; c = n // 2
    y, x = np.indices(ac.shape); rad = np.sqrt((x - c) ** 2 + (y - c) ** 2) * b_um
    rots = {a: rotate(ac, a, reshape=False, order=1, mode="constant", cval=0.0) for a in (30, 60, 90, 120, 150)}
    best = -np.inf
    for Ri in np.linspace(0.5 * r_peaks, r_peaks, 3):
        for Ro in np.linspace(Ri + b_um, 1.5 * r_peaks, 3):
            m = (rad >= Ri) & (rad <= Ro)
            if m.sum() < 20:
                continue
            a = ac[m]
            if a.std() < 1e-9:
                continue
            cc = {}
            for ang, rr_ in rots.items():
                bb = rr_[m]
                cc[ang] = np.corrcoef(a, bb)[0, 1] if bb.std() > 1e-9 else 0.0
            g = min(cc[60], cc[120]) - max(cc[30], cc[90], cc[150])
            best = max(best, g)
    return best


def phase_cluster_grid_score(x, phi, fov, pct_list=(10, 20), b_um=15.0):
    """Gu's 'grid score of phase clusters' for one field: offsets between pairs with phase distance
    below the a-th percentile -> 2D histogram H (bin b) -> autocorrelogram -> six nearest local
    maxima -> annulus grid score; max over the parameter grid. Returns (score, n_vertices)."""
    n = len(x); iu, ju = np.triu_indices(n, 1)
    pd = gu_phase_distance(phi[iu], phi[ju], A_UNIT)
    W = max(fov)
    nb = int(np.ceil(2 * W / b_um)) | 1
    best, best_nv = np.nan, 0
    for a in pct_list:
        thr = np.percentile(pd, a)
        sel = pd <= thr
        off = np.r_[x[iu[sel]] - x[ju[sel]], x[ju[sel]] - x[iu[sel]]]
        H, _, _ = np.histogram2d(off[:, 0], off[:, 1], bins=nb, range=[[-W, W], [-W, W]])
        Hc = H - H.mean()
        F = fft2(Hc, s=(2 * nb, 2 * nb))
        ac = np.real(ifft2(F * np.conj(F)))
        ac = np.fft.fftshift(ac)[nb // 2: nb // 2 + nb, nb // 2: nb // 2 + nb]
        ac = ac / (ac.max() + 1e-12)
        c = nb // 2
        mx = (ac == maximum_filter(ac, size=5)) & (ac > 0.05)
        yy_, xx_ = np.nonzero(mx)
        r_ = np.sqrt((yy_ - c) ** 2 + (xx_ - c) ** 2) * b_um
        keep = r_ > 1.5 * b_um
        r_ = np.sort(r_[keep])
        if len(r_) < 5:
            continue
        r_peaks = r_[:6].mean()
        g = gridness_annuli(ac, b_um, r_peaks)
        if np.isnan(best) or g > best:
            best, best_nv = g, min(len(r_), 6)
    return best, best_nv


def folding_scores(x, phi, r_group):
    """Gu's folding triangle analysis for one field. For each centre cell, the group = cells within
    r_group (>= 4 cells); Delaunay triangles on brain positions; the same triangles on the phase
    offsets (wrapped to the nearest image around the centre cell); score = area of the union of the
    phase triangles / sum of their areas. Returns per-group scores and the group definitions."""
    groups = []
    for c in range(len(x)):
        d = np.linalg.norm(x - x[c], axis=1)
        members = np.where(d <= r_group)[0]
        if len(members) < 4:
            continue
        try:
            tri = Delaunay(x[members]).simplices
        except Exception:
            continue
        groups.append((c, members, tri))
    return groups


def fold_score(phi, c, members, tri):
    f = (phi[members] - phi[c]) / (2 * np.pi); f = f - np.round(f)
    # nearest image around the centre cell (phase offsets within the unit rhombus)
    best = None; bestd = None
    for n1 in (-1, 0, 1):
        for n2 in (-1, 0, 1):
            p = (f[:, 0] + n1)[:, None] * A_UNIT[0] + (f[:, 1] + n2)[:, None] * A_UNIT[1]
            d = np.linalg.norm(p, axis=1)
            if best is None:
                best, bestd = p.copy(), d
            else:
                m = d < bestd; best[m] = p[m]; bestd[m] = d[m]
    P = best[:, None, :] if False else best
    T = P[tri]                                                      # (ntri, 3, 2)
    areas = 0.5 * np.abs((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1]))
    tot = areas.sum()
    if tot < 1e-12:
        return np.nan
    # union area by rasterisation
    lo = T.reshape(-1, 2).min(0); hi = T.reshape(-1, 2).max(0)
    g = 70
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], g), np.linspace(lo[1], hi[1], g))
    pts = np.c_[gx.ravel(), gy.ravel()]
    inside = np.zeros(len(pts), bool)
    for t in T:
        v0, v1, v2 = t
        d00 = (v1 - v0); d01 = (v2 - v0); q = pts - v0
        den = d00[0] * d01[1] - d01[0] * d00[1]
        if abs(den) < 1e-14:
            continue
        u = (q[:, 0] * d01[1] - d01[0] * q[:, 1]) / den
        v = (d00[0] * q[:, 1] - q[:, 0] * d00[1]) / den
        inside |= (u >= 0) & (v >= 0) & (u + v <= 1)
    union = inside.mean() * (hi[0] - lo[0]) * (hi[1] - lo[1])
    return float(union / tot)


def gu_dataset_predictions(rng, fields, lam, n_perm_grid, n_perm_fold):
    """Grid score of phase clusters per field against phase permutations; folding score per field
    against within-group permutations; trough/recovery of the cos curve."""
    # grid score
    gs_real, gs_z, gs_pct, nv_list = [], [], [], []
    for x, phi in fields:
        g, nv = phase_cluster_grid_score(x, phi, GU["fov"])
        nv_list.append(nv)
        if np.isnan(g):
            continue
        sh = []
        for _ in range(n_perm_grid):
            gp, _ = phase_cluster_grid_score(x, phi[rng.permutation(len(phi))], GU["fov"])
            sh.append(gp)
        sh = np.array(sh); sh = sh[~np.isnan(sh)]
        if len(sh) < 10:
            continue
        gs_real.append(g); gs_z.append((g - sh.mean()) / (sh.std() + 1e-12)); gs_pct.append(np.mean(sh < g))
    # folding
    a_um = 2 * lam / np.sqrt(3)
    r_group = min(a_um / 2, GU["fold_r_max"])
    fs_z, fs_real, fs_sh_mean, n_groups = [], [], [], []
    for x, phi in fields:
        groups = folding_scores(x, phi, r_group)
        n_groups.append(len(groups))
        if not groups:
            continue
        real = np.nanmean([fold_score(phi, c, m, t) for c, m, t in groups])
        sh = []
        for _ in range(n_perm_fold):
            vals = []
            for c, m, t in groups:
                perm = m[rng.permutation(len(m))]
                php = phi.copy(); php[m] = phi[perm]
                vals.append(fold_score(php, c, m, t))
            sh.append(np.nanmean(vals))
        sh = np.array(sh)
        fs_real.append(real); fs_sh_mean.append(sh.mean()); fs_z.append((real - sh.mean()) / (sh.std() + 1e-12))
    return dict(grid_score_real=gs_real, grid_score_z=gs_z, grid_score_pct=gs_pct, n_vertices=nv_list,
                fields_scored=len(gs_real), fold_real=fs_real, fold_shuffle_mean=fs_sh_mean, fold_z=fs_z,
                fold_r_group=float(r_group), fold_groups_per_field=float(np.mean(n_groups)) if n_groups else 0.0)


say("\nPREDICTIONS on Gu-like samples (17 fields x %d cells, 410 x 410 um): Gu's grid score of phase clusters, "
    "folding score, trough/recovery, and Gu's own range test. Arms: two noise controls (what the analysis can "
    "detect at this field size), then the three ridge points; each at lambda from Gu's range and at lambda "
    "from Heys's trough." % GU["cells_per_fov"])
N_GU_SETS = 1 if QUICK else 2
NPG = 20 if QUICK else GU["n_perm_grid"]
NPF = 10 if QUICK else GU["n_perm_fold"]
ARMS = [dict(name="control: no noise", sigma_x_um=0.0, pi=0.0, sigma_phi=0.0, control=True),
        dict(name="control: phase noise only", sigma_x_um=0.0, pi=0.0, sigma_phi=SIGMA_PHI, control=True)] + \
       [dict(rp, sigma_phi=SIGMA_PHI, control=False) for rp in RIDGE]
PRED = {}
for lam_name, lam_run in [("lambda_gu", LAM_GU), ("lambda_heys", LAM_HEYS)]:
  say(f"-- lambda = {lam_run:.0f} um ({lam_name}); same-phase lattice constant {2 * lam_run / np.sqrt(3):.0f} um --")
  for rp in ARMS:
    scale = lam_run / LAM_GU                       # keep sigma_x in the same fraction of a wavelength
    accs = dict(gs_z=[], gs_pct=[], fields_scored=[], fold_z=[], fold_real=[], fold_sh=[], fold_groups=[], ratio=[],
                trough_um=[], recov_um=[], lam_fit=[], heys_near=[], gu_last_sig_bin=[])
    n_sets = 1 if rp["control"] else N_GU_SETS
    npg = (NPG // 2 if rp["control"] else NPG)
    for s in range(n_sets):
        fields = sample_dataset(rng, GU, lam_run, rp["sigma_x_um"] * scale, rp["pi"], rp["sigma_phi"])
        pr = gu_dataset_predictions(rng, fields, lam_run, npg, NPF)
        accs["gs_z"] += pr["grid_score_z"]; accs["gs_pct"] += pr["grid_score_pct"]; accs["fields_scored"].append(pr["fields_scored"])
        accs["fold_z"] += pr["fold_z"]; accs["fold_real"] += pr["fold_real"]; accs["fold_sh"] += pr["fold_shuffle_mean"]
        accs["fold_groups"].append(pr["fold_groups_per_field"])
        # trough / recovery from the cos curve of the same sample (free J0 fit), and Gu's own range test
        d, sc, *_ = pairs_of(fields, "cos")
        edges = np.arange(0, 600 + 30, 30.0); m, se, c = binned(d, sc, edges); r = edges[:-1] + 15
        ok_ = (c > 30) & ~np.isnan(m)
        p, _ = fit_j0(r[ok_], m[ok_], lam_run, w=1 / np.maximum(se[ok_], 1e-3))
        accs["lam_fit"].append(p[1]); accs["trough_um"].append(J0_TROUGH * p[1]); accs["recov_um"].append(J0_RECOV * p[1])
        accs["ratio"].append(J0_RECOV / J0_TROUGH)
        d2, s2, *_ = pairs_of(fields, "gu"); m2, se2, c2 = binned(d2, s2, edges)
        sh_curves = []
        for _ in range(100):
            pf = permute_within_fields(rng, fields); d3, s3, *_ = pairs_of(pf, "gu"); m3, _, _ = binned(d3, s3, edges); sh_curves.append(m3)
        sh_curves = np.array(sh_curves); sh_mean = np.nanmean(sh_curves, 0)
        sig = np.abs(m2 - sh_mean) > np.nanpercentile(np.abs(sh_curves - sh_mean), 95, axis=0)
        below = (m2 < sh_mean) & sig & (c2 > 0)
        last = -1
        for k in range(len(r)):
            if below[k]:
                last = k
            else:
                break
        accs["gu_last_sig_bin"].append(float(edges[last + 1]) if last >= 0 else 0.0)
    key = f"{lam_name}/{rp['name']}"
    PRED[key] = {k: (float(np.nanmean(v)) if len(v) else np.nan) for k, v in accs.items()}
    PRED[key].update(dict(gs_z_all=[float(v) for v in accs["gs_z"]], fold_z_all=[float(v) for v in accs["fold_z"]],
                          gs_frac_above_95=float(np.mean(np.array(accs["gs_pct"]) >= 0.95)) if accs["gs_pct"] else np.nan,
                          fold_frac_z_above_1p64=float(np.mean(np.array(accs["fold_z"]) > 1.64)) if accs["fold_z"] else np.nan,
                          gu_last_sig_bin_all=accs["gu_last_sig_bin"], n_sets=n_sets, n_perm_grid=npg, n_perm_fold=NPF,
                          lambda_um=float(lam_run), sigma_x_um=rp["sigma_x_um"] * scale, pi=rp["pi"], sigma_phi=rp["sigma_phi"]))
    P = PRED[key]
    say(f"  {rp['name']:26s}: fields scored {P['fields_scored']:.1f}/17; grid score z against {npg} phase permutations: "
        f"mean {P['gs_z']:.2f} (fraction of fields above the 95th percentile {P['gs_frac_above_95']:.2f}); folding: "
        f"{P['fold_groups']:.1f} groups/field, real {P['fold_real']:.3f} vs shuffle {P['fold_sh']:.3f}, z {P['fold_z']:.2f} "
        f"(fraction z > 1.64: {P['fold_frac_z_above_1p64']:.2f}); J0-fit lambda {P['lam_fit']:.0f} um -> trough "
        f"{P['trough_um']:.0f}, recovery {P['recov_um']:.0f}, ratio {P['ratio']:.2f}; Gu-style last significant 30-um bin "
        f"ends at {P['gu_last_sig_bin']:.0f} um (observed 120)")
OUT["predictions_gu"] = PRED

# Gu-side constraint: what amplitude does Gu's own lattice detection need? Sweep the jitter-and-mixture
# factor G (A = G * F_PHI) from the Heys-fitted value upwards, at both ends of the ridge, lambda from Gu.
say("\nGU-SIDE CONSTRAINT: grid-score and folding detection against the jitter-and-mixture factor G (lambda %.0f um, "
    "1 set each, %d / %d permutations)" % (LAM_GU, NPG // 2, NPF // 2))
SWEEP = []
for G in ([0.55, 0.85] if QUICK else [0.4, 0.55, 0.7, 0.85]):
    for end in ("mixture", "jitter"):
        if end == "mixture":
            sx, pm = 0.0, 1 - np.sqrt(G)
        else:
            sx, pm = np.sqrt(-np.log(G)) / k_gu, 0.0
        fields = sample_dataset(rng, GU, LAM_GU, sx, pm, SIGMA_PHI)
        pr = gu_dataset_predictions(rng, fields, LAM_GU, NPG // 2, NPF // 2)
        row = dict(G=G, A=G * F_PHI, end=end, sigma_x_um=float(sx), pi=float(pm), gs_z=float(np.mean(pr["grid_score_z"])),
                   gs_frac_above_95=float(np.mean(np.array(pr["grid_score_pct"]) >= 0.95)),
                   fold_z=float(np.mean(pr["fold_z"])) if pr["fold_z"] else np.nan,
                   fold_frac_above=float(np.mean(np.array(pr["fold_z"]) > 1.64)) if pr["fold_z"] else np.nan,
                   neighbour_corr_pred=float(G * F_PHI * J0_near))
        SWEEP.append(row)
        say(f"  G {G:.2f} (A {row['A']:.2f}, implied Heys neighbour correlation {row['neighbour_corr_pred']:.2f}) {end:7s}: "
            f"sigma_x {sx:5.1f} um, pi {pm:.2f} -> grid z {row['gs_z']:.2f}, fields above 95th {row['gs_frac_above_95']:.2f}; "
            f"folding z {row['fold_z']:.2f}, fields above {row['fold_frac_above']:.2f}")
OUT["gu_side_sweep"] = SWEEP

# minimum detectable recurrence by bootstrap, each design
say("\nMINIMUM DETECTABLE RECURRENCE (power 0.80 at one-sided 0.05 against within-field phase permutation):")


def recurrence_power(rng, design, lam, A_levels, n_sets, n_perm, stat_window):
    """Fraction of simulated datasets in which the mean cos similarity in the recovery window exceeds the
    95th percentile of within-field permutations. A_levels scale the full-amplitude map (pi set so that
    (1-pi)^2 exp(-sigma_phi^2) = A; jitter 0)."""
    power = []
    for A in A_levels:
        G = A / F_PHI
        if G > 1:
            power.append(np.nan); continue
        pm = 1 - np.sqrt(G)
        hits = 0
        for s in range(n_sets):
            fields = sample_dataset(rng, design, lam, 0.0, pm, SIGMA_PHI)
            d, sc, F, I, J = pairs_of(fields, "cos")
            m = (d >= stat_window[0]) & (d < stat_window[1]) & (d > design.get("min_pair_um", 0))
            if m.sum() < 5:
                continue
            real = sc[m].mean()
            # permutations: re-draw phases within field for the window pairs
            sh = np.empty(n_perm)
            Fm, Im, Jm = F[m], I[m], J[m]
            for q in range(n_perm):
                pf = permute_within_fields(rng, fields)
                vals = np.empty(m.sum())
                for f in np.unique(Fm):
                    ff = Fm == f
                    vals[ff] = cos_sim(pf[f][1][Im[ff]], pf[f][1][Jm[ff]])
                sh[q] = vals.mean()
            hits += real > np.percentile(sh, 95)
        power.append(hits / n_sets)
    return power


A_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.78] if not QUICK else [0.0, 0.3, 0.78]
NS = 8 if QUICK else 40
NP = 50 if QUICK else 150
MDR = {}
for lam_name, lam_run in [("lambda_gu", LAM_GU), ("lambda_heys", LAM_HEYS)]:
  for name, design in [("Gu-like", GU), ("Heys-like", HEYS)]:
    win = (J0_RECOV * lam_run - 15, J0_RECOV * lam_run + 15)
    pw = recurrence_power(rng, design, lam_run, A_LEVELS, NS, NP, win)
    rec = [A * j0(x_rc) for A in A_LEVELS]                                    # recurrence height = A * 0.300
    # interpolate the amplitude at power 0.8
    pw_a = np.array(pw, float); ok_ = ~np.isnan(pw_a)
    thr = np.nan
    if ok_.sum() >= 2 and pw_a[ok_].max() >= 0.8:
        thr = float(np.interp(0.8, pw_a[ok_], np.array(A_LEVELS)[ok_]))
    key = f"{lam_name}/{name}"
    MDR[key] = dict(A_levels=A_LEVELS, recurrence_height=rec, power=pw, window_um=list(win), lambda_um=float(lam_run),
                    A_at_power_0p8=thr, recurrence_at_power_0p8=(thr * j0(x_rc) if not np.isnan(thr) else np.nan),
                    n_sets=NS, n_perm=NP)
    say(f"  {name:9s} lambda {lam_run:.0f}, window {win[0]:.0f}-{win[1]:.0f} um: power by amplitude " +
        ", ".join(f"A={A:.2f}(rec {A * j0(x_rc):.3f}):{p:.2f}" for A, p in zip(A_LEVELS, pw)) +
        f" -> amplitude at power 0.8: {thr:.3f} = recurrence height {thr * j0(x_rc) if not np.isnan(thr) else np.nan:.3f}"
        f"; the fitted model has A = {A_NEEDED:.3f} (recurrence {A_NEEDED * j0(x_rc):.3f})")
OUT["min_detectable_recurrence"] = MDR

# ---------------------------------------------------------------------------------------------
# Section 4: likelihood comparison of the three shapes on simulated samples from the fitted model
# ---------------------------------------------------------------------------------------------
say("\n" + "=" * 100)
say("SECTION 4: shape comparison (J0 vs cosine vs monotone decay) on Heys-like and Gu-like samples")
say("=" * 100)


def fit_shape(r, y, w, shape, lam0):
    if shape == "j0":
        f = lambda p: p[0] * j0(2 * np.pi * r / p[1]) + p[2]
    elif shape == "cos":
        f = lambda p: p[0] * np.cos(2 * np.pi * r / p[1]) + p[2]
    else:
        f = lambda p: p[0] * np.exp(-r / p[1]) + p[2]
    best = None
    starts = [lam0 * s for s in (0.5, 0.75, 1.0, 1.5)] if shape != "mono" else [lam0 * s for s in (0.1, 0.2, 0.4, 0.8)]
    for l0 in starts:
        try:
            fit = least_squares(lambda p: (f(p) - y) * w, [0.3, l0, 0.0],
                                bounds=([0, 5.0, -1], [2, 5 * lam0, 1]))
        except Exception:
            continue
        rss = float(np.sum(fit.fun ** 2))
        if best is None or rss < best[1]:
            best = (fit.x, rss)
    return best


def shape_test(rng, design, lam, sigma_x, pi_mix, n_sets, truth="j0"):
    """Simulate n_sets datasets from the measurement model (truth j0 = the periodic map), bin the cos
    statistic as the dataset did, fit the three shapes by weighted least squares, and count which wins
    (Gaussian likelihood with per-bin SE; all three shapes have three parameters, so delta log-lik =
    -(n/2) log(RSS ratio) and AIC differences follow)."""
    wins = {"j0": 0, "cos": 0, "mono": 0}; dll = {"j0_vs_cos": [], "j0_vs_mono": []}
    strong = {"j0_vs_cos": 0, "j0_vs_mono": 0}
    for s in range(n_sets):
        fields = sample_dataset(rng, design, lam, sigma_x, pi_mix, SIGMA_PHI)
        if truth == "mono":
            # monotone-decay alternative: similarity decays monotonically; implement as phases from a
            # smooth random field with correlation length matched to the J0 zero crossing (no periodicity)
            fields = mono_fields(rng, fields, lam, sigma_x, pi_mix)
        d, sc, *_ = pairs_of(fields, "cos")
        if design is HEYS:
            edges = np.arange(20, 400, 10.0); keep = d > HEYS["min_pair_um"]
        else:
            edges = np.arange(0, 600, 30.0); keep = d >= 0
        m, se, c = binned(d[keep], sc[keep], edges); r = edges[:-1] + np.diff(edges)[0] / 2
        ok_ = (c >= 10) & ~np.isnan(m)
        w = 1 / np.maximum(se[ok_], 1e-3)
        fits = {sh: fit_shape(r[ok_], m[ok_], w, sh, lam) for sh in ("j0", "cos", "mono")}
        rss = {sh: fits[sh][1] for sh in fits}
        n = ok_.sum()
        best = min(rss, key=rss.get); wins[best] += 1
        for alt in ("cos", "mono"):
            dl = -(n / 2) * np.log(rss["j0"] / rss[alt])            # > 0 favours J0
            dll[f"j0_vs_{alt}"].append(float(dl))
            strong[f"j0_vs_{alt}"] += dl > 1.0                        # AIC difference > 2
    return dict(wins=wins, n_sets=n_sets, mean_dll=dict((k, float(np.mean(v))) for k, v in dll.items()),
                frac_j0_better={k: float(np.mean(np.array(v) > 0)) for k, v in dll.items()},
                frac_j0_strongly_better={k: strong[k] / n_sets for k in strong})


def mono_fields(rng, fields, lam, sigma_x, pi_mix):
    """Monotone alternative: each field's phase is a smooth Gaussian random field (correlation length set
    so that the similarity at the J0 zero-crossing distance is about zero) with the same noise model."""
    out = []
    ell = J0_ZERO * lam / 1.5
    for x, phi in fields:
        n = len(x)
        d = np.linalg.norm(x[:, None] - x[None], axis=-1)
        C = np.exp(-(d / ell) ** 2 / 2) + 1e-6 * np.eye(n)
        L = np.linalg.cholesky(C)
        z = L @ rng.standard_normal((n, 4))
        # phases from two complex Gaussian fields: uniform marginal, smooth
        ph = np.c_[np.angle(z[:, 0] + 1j * z[:, 1]), np.angle(z[:, 2] + 1j * z[:, 3])]
        ph = ph + SIGMA_PHI * rng.standard_normal(ph.shape)
        if pi_mix > 0:
            mm_ = rng.random(n) < pi_mix; ph[mm_] = rng.uniform(0, 2 * np.pi, (mm_.sum(), 2))
        out.append((x, np.mod(ph, 2 * np.pi)))
    return out


NSH = 10 if QUICK else 200
SHAPE = {}
mid = RIDGE[1]
for name, design in [("Heys-like", HEYS), ("Gu-like", GU)]:
    res = shape_test(rng, design, LAM_GU, mid["sigma_x_um"], mid["pi"], NSH)
    SHAPE[name] = res
    say(f"  {name:9s} (truth J0, lambda {LAM_GU:.0f}, ridge midpoint, {NSH} datasets): wins {res['wins']}; "
        f"P(J0 beats cosine) {res['frac_j0_better']['j0_vs_cos']:.2f}, strongly (dAIC>2) "
        f"{res['frac_j0_strongly_better']['j0_vs_cos']:.2f}; P(J0 beats monotone) {res['frac_j0_better']['j0_vs_mono']:.2f}, "
        f"strongly {res['frac_j0_strongly_better']['j0_vs_mono']:.2f}; mean delta log-lik "
        f"{res['mean_dll']['j0_vs_cos']:.2f} / {res['mean_dll']['j0_vs_mono']:.2f}")
# the Heys-wavelength case too (the design matters: at lambda 210 the recovery falls inside Heys's range)
res = shape_test(rng, HEYS, LAM_HEYS, mid["sigma_x_um"] * LAM_HEYS / LAM_GU, mid["pi"], NSH)
SHAPE["Heys-like_lambda_heys"] = res
say(f"  Heys-like at lambda {LAM_HEYS:.0f} (from Heys's own trough): wins {res['wins']}; P(J0 beats mono) "
    f"{res['frac_j0_better']['j0_vs_mono']:.2f} (strongly {res['frac_j0_strongly_better']['j0_vs_mono']:.2f}); "
    f"P(J0 beats cos) {res['frac_j0_better']['j0_vs_cos']:.2f} (strongly {res['frac_j0_strongly_better']['j0_vs_cos']:.2f})")
res = shape_test(rng, GU, LAM_GU, mid["sigma_x_um"], mid["pi"], NSH, truth="mono")
SHAPE["Gu-like_truth_mono"] = res
say(f"  Gu-like with a MONOTONE truth (control): wins {res['wins']}; P(J0 beats mono) {res['frac_j0_better']['j0_vs_mono']:.2f} "
    f"(should be low)")
OUT["shape_comparison"] = SHAPE

# hexagon against stripe in 2D: the radial profile cannot separate them; the angular structure can
say("\nHexagon against stripe under isotropic 2D sampling: both radial profiles are J0. The discriminator is the "
    "angular (m = 6 against m = 2) modulation of similarity at the trough radius. Gu-like counts:")


def angular_test(rng, design, lam, sigma_x, pi_mix, n_sets, stripe=False, n_perm=100):
    """Two-fold (m = 2) angular modulation of similarity in the annulus 0.45 to 0.8 lambda, summed over
    fields, against within-field phase permutations. A stripe map has a large m = 2 term (2 J2(k r)
    about 0.76 at the trough radius); a hexagonal map has none (its m = 6 term, 6 J6(k r), is about
    0.02 there and only reaches 0.36 near 1.2 lambda, beyond these fields). So the 2D test at Gu's
    counts is 'is |m2| above its null': stripe -> yes, hexagon -> no."""
    hits = 0
    for s in range(n_sets):
        fields = sample_dataset(rng, design, lam, sigma_x, pi_mix, SIGMA_PHI)
        pre = []
        for x, phi in fields:
            n = len(x); iu, ju = np.triu_indices(n, 1)
            dv = x[iu] - x[ju]; d = np.linalg.norm(dv, axis=1); th = np.arctan2(dv[:, 1], dv[:, 0])
            sel = (d > 0.45 * lam) & (d < 0.8 * lam)
            if sel.sum() < 20:
                continue
            pre.append((phi, iu[sel], ju[sel], np.exp(2j * th[sel])))

        def m2_of(phis):
            vals = [np.abs(np.mean(cos_sim(p[i], p[j], hexagonal=not stripe) * e)) for p, i, j, e in phis]
            return np.mean(vals) if vals else np.nan
        real = m2_of([p for p in pre])
        null = np.array([m2_of([(p[rng.permutation(len(p))], i, j, e) for p, i, j, e in pre]) for _ in range(n_perm)])
        hits += real > np.percentile(null, 95)
    return hits / n_sets


NAT = 10 if QUICK else 60
h2 = angular_test(rng, GU, LAM_GU, mid["sigma_x_um"], mid["pi"], NAT)
s2 = angular_test(rng, GU, LAM_GU, mid["sigma_x_um"], mid["pi"], NAT, stripe=True)
say(f"  |m2| above its permutation null (alpha 0.05), Gu-like counts at the fitted amplitude: hexagonal truth "
    f"{h2:.2f} (false-positive rate for 'stripe'), stripe truth {s2:.2f} (power to detect a banded map)")
OUT["hex_vs_stripe_angular"] = dict(hex_P_m2_significant=float(h2), stripe_P_m2_significant=float(s2), n_sets=NAT)

# ---------------------------------------------------------------------------------------------
# Section 5: the parameter-free number
# ---------------------------------------------------------------------------------------------
say("\n" + "=" * 100)
say("SECTION 5: wavelength in units of the inhibitory width")
say("=" * 100)
se_, si_ = 3.0, 6.0
kc2 = 2 * np.log(si_ ** 2 / se_ ** 2) / (si_ ** 2 - se_ ** 2)
lam_c = 2 * np.pi / np.sqrt(kc2)
say(f"DoG with sigma_e {se_}, sigma_i {si_} (sheet.mexican_hat, equal weights): k_c^2 = 2 ln(sigma_i^2/sigma_e^2)/"
    f"(sigma_i^2 - sigma_e^2) = {kc2:.5f} -> lambda_c = {lam_c:.3f} px = {lam_c / si_:.3f} sigma_i = {lam_c / se_:.3f} sigma_e")
say(f"realised on the 64 x 64 box: |k| = sqrt(10) modes -> {64 / np.sqrt(10):.2f} px = {64 / np.sqrt(10) / si_:.3f} sigma_i; "
    f"reported mean of the triad {lam_json:.2f} px = {lam_json / si_:.3f} sigma_i")
say(f"same-phase lattice constant 2 lambda/sqrt(3) = {2 * lam_c / np.sqrt(3) / si_:.3f} sigma_i (continuum)")
sens = {}
for rho in (0.3, 0.4, 0.5, 0.6, 0.7):
    k2 = 2 * np.log(1 / rho ** 2) / (1 - rho ** 2)
    sens[rho] = 2 * np.pi / np.sqrt(k2)
say("sensitivity to sigma_e/sigma_i: " + ", ".join(f"rho {r}: {v:.2f} sigma_i" for r, v in sens.items()))
OUT["parameter_free"] = dict(lambda_c_px=float(lam_c), lambda_over_sigma_i=float(lam_c / si_), lambda_over_sigma_e=float(lam_c / se_),
                             lambda_box_mode_over_sigma_i=float(64 / np.sqrt(10) / si_), lambda_reported_over_sigma_i=float(lam_json / si_),
                             lattice_constant_over_sigma_i=float(2 * lam_c / np.sqrt(3) / si_),
                             sensitivity_rho={str(k): float(v) for k, v in sens.items()})
# literature conversion (numbers and sources in LIT): the measured quantity is a connection-probability
# cut-off, not a Gaussian sd; two readings bracket it.
LIT = {"Fernandez2022_eNeuro": dict(cutoff_um=(100.0, 150.0), note="Pvalb+ connection probability 'dropped off at distances >100 um' "
                                   "(stellate targets) and 'fell sharply' above 150 um (all targets); eNeuro 9(1) ENEURO.0441-21.2022"),
       "Couey2013": dict(cutoff_um=None, note="clusters of cells 20-50 um apart, max intersomatic 215 um, one pair 260 um; "
                                               "ChR2 foci over 100 um or 200 um squares gave inhibitory responses; model R in sheet units, "
                                               "uncalibrated; no distance-dependence curve"),
       "Fuchs2016": dict(cutoff_um=None, note="pairs tested only at < 40 um; no distance dependence"),
       "Buetfering2014, Pastoll2013": dict(cutoff_um=None, note="no distance number found in the abstracts")}
preds = {}
for lab, (lo, hi) in {"cut-off = half-maximum (1.18 sigma)": (100 / 1.18, 150 / 1.18),
                      "cut-off = 10 percent point (2.15 sigma)": (100 / 2.15, 150 / 2.15)}.items():
    preds[lab] = dict(sigma_i_um=[lo, hi], lambda_um=[lo * lam_c / si_, hi * lam_c / si_],
                      lattice_um=[lo * 2 * lam_c / np.sqrt(3) / si_, hi * 2 * lam_c / np.sqrt(3) / si_])
    say(f"  if the measured 100-150 um cut-off is the {lab}: sigma_i {lo:.0f}-{hi:.0f} um -> lambda "
        f"{lo * lam_c / si_:.0f}-{hi * lam_c / si_:.0f} um, same-phase lattice constant {preds[lab]['lattice_um'][0]:.0f}-{preds[lab]['lattice_um'][1]:.0f} um")
say(f"  for comparison: lambda from Gu's 120 um = {LAM_GU:.0f} um; from Heys's trough = {LAM_HEYS:.0f} um")
OUT["parameter_free"]["literature"] = LIT
OUT["parameter_free"]["predictions_um"] = preds

# ---------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    # (a) model curve against J0 and the exact map
    rl = dist / lam_used
    ax[0].plot(rl, sim, "k.-", lw=1, ms=4, label="model intact (micromap.json, seed 1)")
    ax[0].plot(rl, exact_curve, "c-", lw=1, alpha=0.7, label="exact perfect map, same pixels")
    xx_ = np.linspace(0.02, 1.6, 400)
    ax[0].plot(xx_, j0(2 * np.pi * xx_), "r-", lw=1, label="J0(2 pi r / lambda)")
    ax[0].plot(xx_, np.cos(2 * np.pi * xx_), "b--", lw=0.8, label="cosine (1D sample)")
    ax[0].axvline(J0_TROUGH, c="r", ls=":", lw=0.8); ax[0].axvline(J0_RECOV, c="r", ls=":", lw=0.8)
    ax[0].set_xlabel("anatomical distance / wavelength"); ax[0].set_ylabel("phase similarity (mean cos)")
    ax[0].set_title("(a) analytic shape against the model"); ax[0].legend(fontsize=7); ax[0].set_ylim(-0.6, 1.05)
    # (b) measurement model in micrometres with data placeholders
    r_um = np.linspace(1, 450, 500)
    for rp, col in zip(RIDGE, ("tab:green", "tab:orange", "tab:purple")):
        ax[1].plot(r_um, A_NEEDED * j0(2 * np.pi * r_um / LAM_GU), c=col, lw=1.2,
                   label=f"fitted model ({rp['name']}: sigma_x {rp['sigma_x_um']:.0f} um, pi {rp['pi']:.2f})")
    ax[1].plot(r_um, A_NEEDED * j0(2 * np.pi * r_um / LAM_HEYS), "k--", lw=1, label=f"J0 at lambda from Heys's trough ({LAM_HEYS:.0f} um)")
    ax[1].axhline(0, c="grey", lw=0.5)
    # Heys bands as placeholders (only band positions and the ~0.2 neighbour value are known)
    for (lo, hi), val, lab in [(HEYS["near"], 0.2, "Heys 20-50 um: about 0.2"), (HEYS["trough"], np.nan, "Heys trough band"),
                               (HEYS["recov"], np.nan, "Heys recovery band")]:
        ax[1].axvspan(lo, hi, color="tab:blue", alpha=0.12)
        if not np.isnan(val):
            ax[1].plot([(lo + hi) / 2], [val], "s", c="tab:blue", ms=6)
    ax[1].axvspan(0, 120, ymin=0.95, ymax=1.0, color="tab:red", alpha=0.3)
    ax[1].text(5, 0.93 * (ax[1].get_ylim()[1]), "Gu: positive relation within 120 um", fontsize=7, color="tab:red")
    ax[1].text(5, -0.17, "PLACEHOLDERS: Heys bands and ~0.2 are from the text;\nno digitised values; Gu 120 um range only",
               fontsize=6.5, color="tab:blue")
    ax[1].set_xlabel("anatomical distance (um)"); ax[1].set_ylabel("predicted similarity (Heys statistic approx.)")
    ax[1].set_title(f"(b) fitted measurement model, lambda {LAM_GU:.0f} um"); ax[1].legend(fontsize=6.5, loc="upper right")
    ax[1].set_ylim(-0.2, 0.3)
    # (c) power
    for key, col, ls in (("lambda_gu/Gu-like", "tab:red", "-"), ("lambda_gu/Heys-like", "tab:blue", "-"),
                         ("lambda_heys/Gu-like", "tab:red", "--"), ("lambda_heys/Heys-like", "tab:blue", "--")):
        M = MDR[key]
        ax[2].plot(M["recurrence_height"], M["power"], "o", ls=ls, c=col, ms=4,
                   label=f"{key.split('/')[1]} at lambda {M['lambda_um']:.0f} um")
    ax[2].axhline(0.8, c="grey", ls=":"); ax[2].axvline(A_NEEDED * j0(x_rc), c="k", ls="--", lw=0.8, label="fitted model's recurrence")
    ax[2].set_xlabel("recurrence height (similarity at 1.12 lambda)"); ax[2].set_ylabel("power (alpha 0.05, one-sided)")
    ax[2].set_title("(c) minimum detectable recurrence"); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(paths.out("micromap_model_quick.png" if QUICK else "micromap_model.png"), dpi=150)
    say("figure written")
except Exception as e:
    say("plot skipped:", repr(e))

OUT["runtime_s"] = time.time() - T0
json.dump(OUT, open(paths.out("micromap_model_quick.json" if QUICK else "micromap_model.json"), "w"), indent=1, default=float)
say(f"\nDONE in {OUT['runtime_s'] / 60:.1f} min; wrote micromap_model{'_quick' if QUICK else ''}.log/.json/.png")
