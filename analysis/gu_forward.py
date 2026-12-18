"""Forward model of Gu et al. (2018) Figures 4G and S4J on the periodic phase map (Figures 4B to 4E, S9).

Forward model of Gu et al. (2018, Cell 175:736), Figure 4G (phase distance against physical distance) and Figure S4J (spacing of phase
clusters), run on the periodic grid-phase map of `micromap_model.py` (Figures 4B to 4E and S9D to S9F; Methods, Forward models of
published data, and Gu forward model).

Why. Three published numbers constrain the developmental wavelength lambda of the periodic map: Heys et al. 2014, Figure 4B
(`heys_forward.py`: lambda = 202 um), Gu et al. 2018, Figure 4G (part A here) and Gu et al. 2018, Figure S4J (part B here; read naively
as the same-phase lattice constant a = 2 lambda / sqrt(3) it gives lambda of about 80 to 100 um). `micromap_model.py` read Gu's range
as about 120 um (the blue box in Figure 4G, which is a drawn highlight, not a measured crossing) and obtained lambda = 312 um.

What Gu et al. measured (paraphrased; journal pages, with STAR Methods sections e8 to e12).
  * Phase is the start point of the best-fitting one-dimensional slice through a two-dimensional triangular lattice, inside the unit
    rhombus (p.742, e8 to e10): the one-dimensional calcium responses of simultaneously imaged cells of a module on the same virtual
    track are fitted to parallel slices (lattice spacing 10 to 1000 cm, 30 integer slice angles from 0 to 29 degrees, 121 start points
    in database 1 and 961 in database 3); phase distance is the shortest distance over the nine equivalent locations. Against tetrode
    ground truth the linear correlation of two- and one-dimensional phase distances was r^2 = 0.71, with absolute error 0.08 +/- 0.01.
  * Figure 4G shows pairwise phase against physical distance for all module 1 cells (the module with the smallest spacing; 30 um bins;
    10,246 cell pairs in 17 modules of six mice); the blue rectangle highlights distances up to 120 um (p.741). The statistic and
    its shuffle are in e10; the field of view is 410 x 410 um (e4).
  * The grid score of phase clusters (e10 to e11) is built from cell pairs with similar phases and depends on a percentile a (5 to 30)
    and a bin width b (10 to 25 um): the offsets between the anatomical locations of those pairs are histogrammed, the two-dimensional
    autocorrelogram is taken, its five or six vertices nearest the centre are fitted with an ellipse and the autocorrelogram is
    transformed to a regular triangular lattice, and the score is the best over annuli (inner radius 0.5 r to r, outer radius to 1.5 r).
    Significance is against 200 shuffles of the phases over fixed locations.
  * The spacing of phase clusters (e11) is the mean distance from the origin of the six local maxima of the untransformed
    autocorrelogram nearest the origin (Figure S4J). Gu et al. then treat the same vertices as the generating vectors of the
    anatomical phase lattice (global lattice fit, Equation 1, e12), that is, as the same-phase lattice constant, and report that it
    correlates positively with the firing-field spacing of the module (p.742; r^2 = 0.48).

What this script does. The measurement model reads the periodic map (phi_j = k_j . x, jitter sigma_x, mixture pi) out by an explicit
simulation of Gu's one-dimensional-slice phase estimation: cells, then a Fourier-series hexagonal lattice of Gaussian fields sliced by
an 800 cm track (the activity model of `heys_forward.py`, calibrated to Heys's single-cell statistics), then Poisson and gamma calcium
transients and the Domnisoru and Gu classifier, then a Pearson fit of the mean trace to the 961 start points of a lattice slice at the
module's (integer-degree) angle. Mirror degeneracy of slices through a hexagonal lattice (a slice along a mirror axis) is therefore in
the error model. An extra Gaussian term is calibrated so that the pairwise phase-distance r^2 equals Gu's 0.71 ("slice+"). Figure 4G
is predicted by the harmonic kernel of `heys_forward.py` (expected phase distance of a retained pair as a function of the true
two-dimensional phase difference); the fit of lambda is a profile chi-square with errors inflated by the variability between data
sets, and the intervals are calibrated on explicit anatomical replicate data sets. Part B runs a re-implementation of Gu's
phase-cluster pipeline (the full (a, b) grid, the ellipse correction, the annulus search, the six nearest local maxima) on simulated
module-sized data sets and reports the spacing of phase clusters against lambda and noise.

Inputs: `micromap_model.py` and `micromap_model.json`, `heys_forward.json`, and the values read off the published figures in
`data/published/`. Outputs, in OUT_DIR: `gu_forward.json`, `gu_forward.png`, `gu_forward.log` (with `--quick` the stems end in
`_quick`).
Commands (from the repository root):
    python analysis/gu_forward.py             full run (about 6 to 7 minutes on a 10-core laptop; 8 worker processes)
    python analysis/gu_forward.py --quick     smoke test
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, time, ast, csv, argparse
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from numpy.fft import fft2, ifft2, rfft2, irfft2
from scipy.special import j0
from scipy.optimize import brentq
from scipy.ndimage import maximum_filter, rotate, affine_transform, gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
MICRO_PY = os.path.join(HERE, "micromap_model.py")
MICRO_JSON = paths.rec("micromap_model.json")
HEYS_JSON = paths.rec("heys_forward.json")
DIG = paths.PUBLISHED
OUT_JSON = paths.out("gu_forward.json")
OUT_PNG = paths.out("gu_forward.png")
OUT_LOG = paths.out("gu_forward.log")

LOGF = None


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOGF is not None:
        LOGF.write(s + "\n"); LOGF.flush()


# ---------------------------------------------------------------------------------------------
# 0. Reuse of existing code WITHOUT executing it: micromap_model.py is a 15-minute script that rewrites its own outputs on import, so the
#    named top-level functions (and the GU design dict) are compiled from its source (as heys_forward.py does).  heys_forward.py is a
#    proper module (main guard) and is imported for its activity model (Fourier-series slice of a hexagonal field lattice, event
#    simulation, grid-cell classifier).
# ---------------------------------------------------------------------------------------------
_MM_NAMES = ("hex_basis", "make_cells", "true_phases", "measure", "gu_phase_distance", "gridness_annuli", "phase_cluster_grid_score")


def load_micromap():
    src = open(MICRO_PY, encoding="utf-8").read()
    tree = ast.parse(src)
    ns = {"np": np, "fft2": fft2, "ifft2": ifft2, "maximum_filter": maximum_filter, "rotate": rotate}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _MM_NAMES]
    missing = set(_MM_NAMES) - {n.name for n in nodes}
    if missing:
        raise RuntimeError(f"micromap_model.py is missing {missing}")
    exec(compile(ast.Module(body=[n for n in nodes if n.name in ("hex_basis",)], type_ignores=[]), MICRO_PY, "exec"), ns)
    K_unit, A_unit = ns["hex_basis"](1.0)
    ns["A_UNIT"] = A_unit / np.linalg.norm(A_unit[0])                 # exactly as micromap_model.py builds it
    exec(compile(ast.Module(body=[n for n in nodes if n.name != "hex_basis"], type_ignores=[]), MICRO_PY, "exec"), ns)
    design = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("GU",):
            design[n.targets[0].id] = eval(compile(ast.Expression(body=n.value), MICRO_PY, "eval"), {"np": np})
    mm = json.load(open(MICRO_JSON)) if os.path.exists(MICRO_JSON) else {}
    return ns, design.get("GU", {}), mm


MM, MM_GU, MM_JSON = load_micromap()
hex_basis, make_cells, measure = MM["hex_basis"], MM["make_cells"], MM["measure"]
A_UNIT = MM["A_UNIT"]
J0_TROUGH = MM_JSON.get("analytic", {}).get("J0_trough", 0.6098350202288333)
J0_RECOV = MM_JSON.get("analytic", {}).get("J0_recov", 1.1165651152414207)
J0_ZERO = MM_JSON.get("analytic", {}).get("J0_zero", 0.38273987478096105)
SIGMA_PHI_GU = MM_JSON.get("sigma_phi", {}).get("rad", 0.34343239420456406)       # per-component, calibrated to Gu's r2 = 0.71
CROSS_GU_FRAC = MM_JSON.get("fit", {}).get("gu_crossing_frac", 0.3851244968354071)
LAM_OLD = MM_JSON.get("fit", {}).get("lambda_um", 311.5875541183377)              # the estimate of micromap_model.py from the 120 um box

import heys_forward as HF                                                         # noqa: E402  (activity model; no side effects on import)

A_UNIT_ = A_UNIT


def gu_phase_distance(phi_i, phi_j):
    """micromap_model.gu_phase_distance (same code), A_UNIT fixed: shortest distance over the nine lattice images in the unit rhombus."""
    return MM["gu_phase_distance"](phi_i, phi_j, A_UNIT)


# ---------------------------------------------------------------------------------------------
# 1. Gu design and digitised data
# ---------------------------------------------------------------------------------------------
GU = dict(fov=(410.0, 410.0), n_fov=17, n_pairs=10246, bin_um=30.0, n_bins=16, r2_1d_2d=0.71, abs_err_1d_2d=0.08,
          n_perm_grid=200, a_list=(5, 10, 15, 20, 25, 30), b_list=(10, 15, 20, 25), track_cm=800.0,
          cells_per_module_S4J=744.0 / 29.0, min_cells_module=14)
GU["cells_per_fov_4G"] = float(int(round((1 + np.sqrt(1 + 8 * GU["n_pairs"] / GU["n_fov"])) / 2)))        # about 35, as micromap_model


def read_csv_rows(path):
    return list(csv.DictReader(open(path)))


def load_gu_data():
    rows = read_csv_rows(os.path.join(DIG, "gu2018_fig4g.csv"))
    real = [r for r in rows if r["series"] == "real"]
    shuf = [r for r in rows if r["series"] == "shuffle"]
    fl = lambda s: float(s) if s not in ("", None) else np.nan
    x = np.array([fl(r["x_um"]) for r in real]); y = np.array([fl(r["y"]) for r in real])
    lo = np.array([fl(r["lower"]) for r in real]); hi = np.array([fl(r["upper"]) for r in real])
    sy = np.array([fl(r["y"]) for r in shuf])
    s4j = [r for r in read_csv_rows(os.path.join(DIG, "gu2018_figS4j.csv")) if r["series"].startswith("module_")]
    xs = np.array([float(r["x_module_grid_spacing_m"]) for r in s4j]); ys = np.array([float(r["y_phase_cluster_spacing_um"]) for r in s4j])
    s4l = [r for r in read_csv_rows(os.path.join(DIG, "gu2018_figS4l.csv")) if r["series"] == "phase_cluster_spacing_density"]
    lx = np.array([float(r["x_spacing_um"]) for r in s4l]); ly = np.array([float(r["y_probability_x1e-3"]) for r in s4l])
    return dict(r=x, y=y, lo=lo, hi=hi, err=(hi - lo) / 2.0, shuffle=sy, s4j_x=xs, s4j_y=ys, s4l_x=lx, s4l_y=ly)


# ---------------------------------------------------------------------------------------------
# 2. Activity model and the explicit 1-D-slice phase estimator (Gu STAR Methods e8-e10)
# ---------------------------------------------------------------------------------------------
def make_act():
    """heys_forward's calibrated activity parameters (a_g, s, r_peak, tau from heys_forward.json) with Gu's recording geometry:
    800 cm track, 35 +/- 12 traversals (18,000-63,000 frames = 10-35 min at 10-45 cm/s; STAR Methods e4)."""
    act = dict(HF.ACT_DEFAULT)
    try:
        p = json.load(open(HEYS_JSON))["activity"]["primary"]["params"]
        act.update(a_g=p["a_g_cm"], s=p["s"], r_peak=p["r_peak_hz"], tau_s=p["tau_s"], het_cv=p.get("het_cv", 0.0))
    except Exception:
        act.update(a_g=100.0, s=0.17, r_peak=0.30, tau_s=2.0)
    act.update(ntrav_mean=35.0, ntrav_sd=12.0, ntrav_min=12)
    return act


ACT = make_act()
NG_START = 31                                                                       # 31 x 31 = 961 start points (Gu database 3)
_g1, _g2 = np.meshgrid(np.arange(NG_START) / NG_START * 2 * np.pi, np.arange(NG_START) / NG_START * 2 * np.pi, indexing="ij")
CAND = np.c_[_g1.ravel(), _g2.ravel()]
SP_MODULE1 = np.array([0.50, 0.50, 0.525, 0.525, 0.525, 0.55, 0.55, 0.60, 0.60, 0.60, 0.65, 0.70, 0.70, 0.70, 0.70]) * 100.0   # S4J modules <= 0.7 m (cm)


def gu_module(rng, spacing_cm, theta=None, L=None):
    """One module: grid spacing (cm), slice angle relative to the lattice, track-start offset psi, traversals and speeds."""
    th = rng.uniform(0.0, np.pi) if theta is None else theta
    psi = rng.uniform(0.0, 2 * np.pi, 2)
    nt = int(max(ACT["ntrav_min"], round(rng.normal(ACT["ntrav_mean"], ACT["ntrav_sd"]))))
    v = np.clip(rng.normal(ACT["v_mean"], ACT["v_sd"], nt), 8.0, None)
    return dict(a=float(spacing_cm), theta=float(th), psi=psi, L=float(L or GU["track_cm"]), ntrav=nt, v=v)


def slice_fit(M, mod_hat, basis_hat):
    """Best start point (phase) of a lattice slice for each trace: Pearson correlation of the mean DF/F trace with the modelled slice at
    each of the 961 start points of the unit rhombus (Gu database 3), at the module's fitted angle."""
    Pc = HF.rate_profiles(CAND, mod_hat, basis_hat)
    Zc = Pc - Pc.mean(1, keepdims=True); nc = np.sqrt((Zc ** 2).sum(1)); nc[nc == 0] = np.inf; Zc = Zc / nc[:, None]
    Zm = M - M.mean(1, keepdims=True); nm = np.sqrt((Zm ** 2).sum(1)); nm[nm == 0] = np.inf; Zm = Zm / nm[:, None]
    C = Zm @ Zc.T
    j = C.argmax(1)
    return CAND[j], C[np.arange(len(j)), j]


def fitted_module(rng, mod, theta_err_deg=0.5):
    """The module-level fit has integer-degree angle resolution (Gu database 1: 30 integer angles): angle error uniform +/- 0.5 deg."""
    mh = dict(mod)
    mh["theta"] = mod["theta"] + np.deg2rad(rng.uniform(-theta_err_deg, theta_err_deg))
    return mh, HF.module_basis(mh, ACT)


def classify_traces(M, tr):
    return HF.classify(M, tr, ACT["bin_cm"])


def estimate_phases(rng, phi, mod, basis, mod_hat, basis_hat, sigma_extra=0.0, select=True):
    """True phases phi (n, 2) -> traces -> classifier -> slice-fit estimate.  Returns (kept index, estimated phases of the kept cells).
    sigma_extra: extra Gaussian estimate error per component (rad), calibrated to Gu's r2 = 0.71 (not part of the explicit model)."""
    P = HF.rate_profiles(phi, mod, basis)
    M, tr = HF.simulate_traces(rng, P, mod, ACT)
    keep = classify_traces(M, tr) if select else (tr["ntrans"] >= 5)
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return idx, np.zeros((0, 2))
    ph, _ = slice_fit(M[idx], mod_hat, basis_hat)
    if sigma_extra > 0:
        ph = ph + sigma_extra * rng.standard_normal(ph.shape)
    return idx, np.mod(ph, 2 * np.pi)


def wrap_diff(a, b):
    return np.angle(np.exp(1j * (a - b)))


def accuracy_stats(rng, n_mod, spacing_pool, sigma_extra=0.0, n_cell=100, fixed_theta=None):
    """Pairwise phase-distance accuracy of the explicit estimator on uniformly random true phases (Gu's tetrode test: r2 and absolute
    error), plus the per-cell residual after removing the module offset against the distance of the slice angle from a mirror axis."""
    dt, de, resid, ang = [], [], [], []
    for _ in range(n_mod):
        mod = gu_module(rng, rng.choice(spacing_pool), theta=fixed_theta)
        basis = HF.module_basis(mod, ACT)
        mod_hat, basis_hat = fitted_module(rng, mod)
        phi = rng.uniform(0, 2 * np.pi, (n_cell, 2))
        idx, ph = estimate_phases(rng, phi, mod, basis, mod_hat, basis_hat, sigma_extra)
        if len(idx) < 5:
            continue
        pt = phi[idx]
        iu, ju = np.triu_indices(len(idx), 1)
        dt.append(gu_phase_distance(pt[iu], pt[ju])); de.append(gu_phase_distance(ph[iu], ph[ju]))
        diff = wrap_diff(ph, pt); off = np.angle(np.mean(np.exp(1j * diff), axis=0))
        resid.append(gu_phase_distance(wrap_diff(diff, off), np.zeros_like(diff)))
        th = np.rad2deg(mod["theta"]) % 30.0
        ang.append(np.full(len(idx), min(th, 30.0 - th)))
    dt, de = np.concatenate(dt), np.concatenate(de)
    resid, ang = np.concatenate(resid), np.concatenate(ang)
    return dict(r2=float(np.corrcoef(dt, de)[0, 1] ** 2), mae=float(np.mean(np.abs(dt - de))), mean_true=float(dt.mean()), mean_est=float(de.mean()),
                n_cells=int(len(resid)), n_pairs=int(len(dt)), resid=resid, ang=ang, dt=dt, de=de)


def calibrate_sigma_extra(rng, target_r2=0.71, n_mod=160):
    """Extra Gaussian error (rad per component, added to the explicit slice estimate) such that the pairwise phase-distance r2 of the
    explicit estimator on uniformly random phases equals Gu's tetrode r2 = 0.71.  Gu's 2-D 'ground truth' is itself noisy (a 0.5 m arena is
    about one grid period), so matching r2 = 0.71 with the 1-D estimate alone is conservative; the term also stands for lattice distortion,
    drift and field-shape mismatch that the model omits.  Returns (sigma_extra, stats of the explicit estimator, stats after calibration)."""
    stored = []
    for _ in range(n_mod):
        mod = gu_module(rng, rng.choice(SP_MODULE1))
        basis = HF.module_basis(mod, ACT); mod_hat, basis_hat = fitted_module(rng, mod)
        phi = rng.uniform(0, 2 * np.pi, (100, 2))
        idx, ph = estimate_phases(rng, phi, mod, basis, mod_hat, basis_hat, 0.0)
        if len(idx) >= 5:
            stored.append((phi[idx], ph, np.triu_indices(len(idx), 1)))
    dtrue = np.concatenate([gu_phase_distance(p[i], p[j]) for p, _, (i, j) in stored])

    def stats_of(s, ndraw=4):
        r2s, maes = [], []
        for k in range(ndraw):
            r = np.random.default_rng(1000 + k)
            de = np.concatenate([gu_phase_distance((e + s * r.standard_normal(e.shape))[i], (e + s * r.standard_normal(e.shape))[j]) if s > 0 else
                                 gu_phase_distance(e[i], e[j]) for _, e, (i, j) in stored])
            r2s.append(np.corrcoef(dtrue, de)[0, 1] ** 2); maes.append(np.mean(np.abs(dtrue - de)))
        return float(np.mean(r2s)), float(np.mean(maes))
    r2_0, mae_0 = stats_of(0.0)
    base = dict(r2=r2_0, mae=mae_0, n_cells=int(sum(len(p) for p, _, _ in stored)), n_pairs=int(len(dtrue)))
    if r2_0 <= target_r2:
        return 0.0, base, base
    s = brentq(lambda v: stats_of(v)[0] - target_r2, 0.0, 0.8, xtol=2e-3)
    r2_c, mae_c = stats_of(s, ndraw=6)
    return float(s), base, dict(r2=r2_c, mae=mae_c)


# ---------------------------------------------------------------------------------------------
# 3. Phase-difference kernel (harmonic series) for Gu's statistic -- the method of heys_forward.py with the phase distance of the
#    ESTIMATED phases in place of the profile correlation.  For any translation-covariant map the expected statistic of a retained pair
#    is a function of the pair's TRUE 2-D phase difference on the torus; a Fourier component (n1, n2) becomes a plane wave on the
#    sheet, isotropic averaging gives J0(2 pi sqrt(m) r / lambda), m = n1^2 + n1 n2 + n2^2, and Gaussian jitter damps it by
#    exp(-m (2 pi sigma_x / lambda)^2).  Random-phase cells (fraction pi) contribute the constant term.
# ---------------------------------------------------------------------------------------------
MMAX_K = 108
_n1, _n2 = np.meshgrid(np.arange(-12, 13), np.arange(-12, 13), indexing="ij")
_n1, _n2 = _n1.ravel(), _n2.ravel()
_m = _n1 * _n1 + _n1 * _n2 + _n2 * _n2
_s = (_m > 0) & (_m <= MMAX_K)
KN1, KN2, KM = _n1[_s], _n2[_s], _m[_s]
SHELLS = np.unique(KM)
SHELL_IDX = [np.flatnonzero(KM == m) for m in SHELLS]


def _kernel_module(args):
    """One module of a kernel build (also the worker unit): returns sums over retained pairs."""
    variant, seed, sigma_extra, sigma_gauss, n_cell = args
    rng = np.random.default_rng(seed)
    nco = len(KN1)
    phi = rng.uniform(0, 2 * np.pi, (n_cell, 2))
    if variant == "gauss":
        est = np.mod(phi + sigma_gauss * rng.standard_normal(phi.shape), 2 * np.pi); idx = np.arange(n_cell)
    elif variant == "perfect":
        est = phi; idx = np.arange(n_cell)
    else:                                                                # 'slice' / 'slice+'
        mod = gu_module(rng, rng.choice(SP_MODULE1))
        basis = HF.module_basis(mod, ACT); mod_hat, basis_hat = fitted_module(rng, mod)
        idx, est = estimate_phases(rng, phi, mod, basis, mod_hat, basis_hat, sigma_extra if variant == "slice+" else 0.0)
    out = dict(N0=0.0, D0=0.0, CNT=n_cell * (n_cell - 1) / 2.0, NN=np.zeros(nco), DD=np.zeros(nco))
    if len(idx) < 2:
        return out
    iu, ju = np.triu_indices(len(idx), 1)
    pt = phi[idx]
    d = gu_phase_distance(est[iu], est[ju])
    dp = pt[ju] - pt[iu]                                                 # TRUE phase difference
    cs = np.cos(dp[:, [0]] * KN1[None, :] + dp[:, [1]] * KN2[None, :])
    out.update(N0=float(d.sum()), D0=float(len(d)), NN=d @ cs, DD=cs.sum(axis=0))
    return out


def kernel_from_modules(variant, results, select):
    N0 = sum(r["N0"] for r in results); D0 = sum(r["D0"] for r in results); CNT = sum(r["CNT"] for r in results)
    NN = sum(r["NN"] for r in results); DD = sum(r["DD"] for r in results)
    n0 = N0 / CNT
    d0 = D0 / CNT if select else 1.0
    nn = NN / CNT
    dd = DD / CNT if select else np.zeros(len(KM))
    cn = np.array([nn[ix].sum() for ix in SHELL_IDX]); cd = np.array([dd[ix].sum() for ix in SHELL_IDX])
    # for variants without selection every pair is retained: numerator constant = mean distance, denominator = 1
    if not select:
        n0 = N0 / D0; nn = NN / D0; cn = np.array([nn[ix].sum() for ix in SHELL_IDX]); cd = np.zeros(len(SHELLS))
    return dict(variant=variant, n0=float(n0), d0=float(d0), cn=cn, cd=cd, n_mod=len(results), select=bool(select),
                pass_pair_frac=float(D0 / CNT))


def kernel_numden(ker, u, sx_over_lam=0.0, pi=0.0):
    a2 = (2 * np.pi * sx_over_lam) ** 2
    Jm = j0(2 * np.pi * np.sqrt(SHELLS)[None, :] * np.asarray(u)[:, None]) * np.exp(-SHELLS * a2)[None, :]
    g = (1.0 - pi) ** 2
    return g * (ker["n0"] + Jm @ ker["cn"]) + (1 - g) * ker["n0"], g * (ker["d0"] + Jm @ ker["cd"]) + (1 - g) * ker["d0"]


def place_cells(rng, n, fov, placement, parents=None):
    """Positions of n cells in a module.  'uniform': uniform in the fov.  'cluster': Neyman-Scott/Thomas process (n_par parent clusters
    uniform in the fov, each cell assigned to a random parent and displaced by an isotropic Gaussian of SD sigma, rejected outside the fov);
    Gu's modules are 'anatomical clusters' (Fig 3) and the SEM bars of Fig 4G imply far fewer long-distance pairs than a uniform
    410 x 410 um field (see fit_placement)."""
    if placement is None or placement.get("kind", "uniform") == "uniform":
        return np.c_[rng.uniform(0, fov[0], n), rng.uniform(0, fov[1], n)]
    par = parents if parents is not None else np.c_[rng.uniform(0, fov[0], placement["n_par"]), rng.uniform(0, fov[1], placement["n_par"])]
    out = np.empty((0, 2))
    while len(out) < n:
        m = max(2 * (n - len(out)), 8)
        k = rng.integers(0, len(par), m)
        p = par[k] + placement["sigma"] * rng.standard_normal((m, 2))
        p = p[(p[:, 0] >= 0) & (p[:, 0] <= fov[0]) & (p[:, 1] >= 0) & (p[:, 1] <= fov[1])]
        out = np.vstack([out, p])
    return out[:n]


def make_pair_density(rng, placement=None, n_mod=4000, n_cells=35, dmax=600, fov=(410.0, 410.0)):
    """Pair-distance density per 1 um bin (probability mass), for modules of n_cells cells placed by `placement` in the fov."""
    h = np.zeros(dmax)
    iu, ju = np.triu_indices(n_cells, 1)
    for _ in range(n_mod):
        x = place_cells(rng, n_cells, fov, placement)
        hh, _ = np.histogram(np.hypot(*(x[iu] - x[ju]).T), bins=np.arange(0, dmax + 1.0))
        h += hh
    return h / h.sum()


BIN_EDGES = np.arange(0.0, 481.0, 30.0)                                  # Gu's 30 um bins; the data's 16 bins span 0-480 um


LAM_GRID = np.arange(50.0, 421.0, 2.0)
G_GRID = np.arange(0.01, 1.0001, 0.01)


def build_cube(ker, P, sx_over_lam=0.0, lam_grid=LAM_GRID, g_grid=G_GRID):
    """Expected Gu curve (16 bins of 30 um) and all-pair mean on a (lambda, g) grid, g = (1 - pi)^2, jitter sx/lambda fixed."""
    nl, ng = len(lam_grid), len(g_grid)
    nbin = len(P)
    r = np.arange(nbin) + 0.5
    E = np.empty((nl, ng, len(BIN_EDGES) - 1)); ball = np.empty((nl, ng))
    n0, d0 = ker["n0"], ker["d0"]
    e = BIN_EDGES.astype(int)
    for i, lam in enumerate(lam_grid):
        a2 = (2 * np.pi * sx_over_lam) ** 2
        Jm = j0(2 * np.pi * np.sqrt(SHELLS)[None, :] * (r / lam)[:, None]) * np.exp(-SHELLS * a2)[None, :]
        nr = n0 + Jm @ ker["cn"]; dr = d0 + Jm @ ker["cd"]
        cA_n = np.concatenate([[0.0], np.cumsum(P * nr)]); cA_d = np.concatenate([[0.0], np.cumsum(P * dr)])
        cB_n = np.concatenate([[0.0], np.cumsum(P * n0)]); cB_d = np.concatenate([[0.0], np.cumsum(P * d0)])
        An = cA_n[e[1:]] - cA_n[e[:-1]]; Ad = cA_d[e[1:]] - cA_d[e[:-1]]
        Bn = cB_n[e[1:]] - cB_n[e[:-1]]; Bd = cB_d[e[1:]] - cB_d[e[:-1]]
        g = g_grid[:, None]
        E[i] = (g * An[None, :] + (1 - g) * Bn[None, :]) / (g * Ad[None, :] + (1 - g) * Bd[None, :])
        ball[i] = (g_grid * cA_n[-1] + (1 - g_grid) * cB_n[-1]) / (g_grid * cA_d[-1] + (1 - g_grid) * cB_d[-1])
    return dict(lam=np.asarray(lam_grid), g=np.asarray(g_grid), E=E, ball=ball, sx=float(sx_over_lam))


def expected_curve(ker, P, lam, sx_over_lam, pi):
    """Expected 16-bin Gu curve and all-pair mean for one parameter set (no grid)."""
    r = np.arange(len(P)) + 0.5
    num, den = kernel_numden(ker, r / lam, sx_over_lam, pi)
    cn = np.concatenate([[0.0], np.cumsum(P * num)]); cd = np.concatenate([[0.0], np.cumsum(P * den)])
    e = BIN_EDGES.astype(int)
    return (cn[e[1:]] - cn[e[:-1]]) / (cd[e[1:]] - cd[e[:-1]]), cn[-1] / cd[-1]


# ---------------------------------------------------------------------------------------------
# 4. Parallel helpers
# ---------------------------------------------------------------------------------------------
def n_workers():
    return max(1, min(8, (os.cpu_count() or 2) - 2))


_POOL = None


def get_pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(max_workers=n_workers())
    return _POOL


def close_pool():
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=True)
        _POOL = None


def pmap(fn, tasks, workers=None, chunksize=None):
    """Process-pool map on one persistent pool (spawn-safe: fn must be a module-level function).  Serial for one worker."""
    tasks = list(tasks)
    if (workers or n_workers()) <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    cs = chunksize or max(1, len(tasks) // (n_workers() * 6))
    return list(get_pool().map(fn, tasks, chunksize=cs))


def build_kernel(variant, n_mod, seed0, sigma_extra=0.0, sigma_gauss=0.0, n_cell=100):
    res = pmap(_kernel_module, [(variant, [seed0, m], sigma_extra, sigma_gauss, n_cell) for m in range(n_mod)])
    return kernel_from_modules(variant, res, select=variant in ("slice", "slice+"))


# ---------------------------------------------------------------------------------------------
# 5. Explicit anatomical simulation of Gu-sized fields and datasets (replicates, pipeline input)
# ---------------------------------------------------------------------------------------------
def sim_field_gu(seed, lam, sx, pi, n_keep, spacing_cm, variant="slice+", sigma_extra=0.0, sigma_gauss=0.0, p_pass=0.7, fov=None, theta=None, shear=0.0,
                 placement=None):
    """One Gu module (one imaging field of 410 x 410 um): n_keep retained grid cells with positions, the TRUE phase (map + jitter + mixture)
    and the ESTIMATED phase (what Gu's pipeline sees).  variant 'perfect': estimate = truth; 'gauss': + Gaussian noise sigma_gauss per
    component (micromap_model); 'slice': explicit 1-D-slice estimation of classifier-retained cells; 'slice+': plus sigma_extra."""
    fov = fov or GU["fov"]
    r_geo = np.random.default_rng([seed, 0]); r_pos = np.random.default_rng([seed, 1]); r_mea = np.random.default_rng([seed, 2])
    r_act = np.random.default_rng([seed, 3]); r_fit = np.random.default_rng([seed, 4])
    K, _ = hex_basis(lam)
    rot = r_pos.uniform(0, 2 * np.pi); x0 = r_pos.uniform(0, 3 * lam, 2)
    parents = None
    if placement is not None and placement.get("kind") == "cluster":
        parents = np.c_[r_pos.uniform(0, fov[0], placement["n_par"]), r_pos.uniform(0, fov[1], placement["n_par"])]
    if variant in ("perfect", "gauss"):
        x = place_cells(r_pos, n_keep, fov, placement, parents)
        s = sigma_gauss if variant == "gauss" else 0.0
        ph_true = measure(r_mea, x + x0, K, sx, 0.0, pi, shear, rot)
        if s > 0:
            ph_hat = np.mod(ph_true + s * r_fit.standard_normal(ph_true.shape), 2 * np.pi)
        else:
            ph_hat = ph_true
        return dict(x=x, phi_hat=ph_hat, phi_true=ph_true, mod=None)
    mod = gu_module(r_geo, spacing_cm, theta=theta)
    basis = HF.module_basis(mod, ACT)
    mod_hat, basis_hat = fitted_module(r_fit, mod)
    xs, pts, phs = [], [], []
    got = 0
    for _ in range(12):
        n_b = int(np.ceil((n_keep - got) / max(p_pass, 0.05) * 1.35 + 3))
        xb = place_cells(r_pos, n_b, fov, placement, parents)
        pb = measure(r_mea, xb + x0, K, sx, 0.0, pi, shear, rot)
        idx, ph = estimate_phases(r_act, pb, mod, basis, mod_hat, basis_hat, sigma_extra if variant == "slice+" else 0.0)
        xs.append(xb[idx]); pts.append(pb[idx]); phs.append(ph)
        got += len(idx)
        if got >= n_keep:
            break
    x = np.vstack(xs)[:n_keep]; pt = np.vstack(pts)[:n_keep]; ph = np.vstack(phs)[:n_keep]
    return dict(x=x, phi_hat=ph, phi_true=pt, mod=mod)


def draw_counts(rng, n_fields=17, mean_cells=35.0, cv=0.45, target_pairs=10246.0, tol=0.12, nmin=14, nmax=90):
    """Retained grid cells per module: lognormal (CV 0.45; Gu: at least 14 cells per module, 744 cells in 29 modules), redrawn until the
    total number of within-module pairs is within tol of Gu's 10,246."""
    s2 = np.log(1 + cv ** 2); mu = np.log(mean_cells) - s2 / 2
    for _ in range(300):
        n = np.clip(np.round(np.exp(rng.normal(mu, np.sqrt(s2), n_fields))), nmin, nmax).astype(int)
        if target_pairs is None or abs((n * (n - 1) / 2).sum() - target_pairs) <= tol * target_pairs:
            return n
    return n


def field_pairs(fd):
    n = len(fd["x"])
    iu, ju = np.triu_indices(n, 1)
    d = np.hypot(*(fd["x"][iu] - fd["x"][ju]).T)
    s = gu_phase_distance(fd["phi_hat"][iu], fd["phi_hat"][ju])
    return d, s


def binned_curve(d, s, edges=BIN_EDGES):
    b = np.digitize(d, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    cnt = np.bincount(b[ok], minlength=len(edges) - 1).astype(float)
    sm = np.bincount(b[ok], weights=s[ok], minlength=len(edges) - 1)
    sq = np.bincount(b[ok], weights=s[ok] ** 2, minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sm / cnt
        sem = np.sqrt(np.maximum(sq / cnt - mean ** 2, 0) / cnt)
    return mean, sem, cnt


def _dataset_worker(args):
    """One Gu-sized replicate dataset (17 modules): binned curve, SEM, counts, all-pair mean."""
    seed, lam, sx, pi, variant, sigma_extra, sigma_gauss, mean_cells, placement = args
    rng = np.random.default_rng([seed, 99])
    n_list = draw_counts(rng, GU["n_fov"], mean_cells)
    D, S = [], []
    for f, n in enumerate(n_list):
        sp = rng.choice(SP_MODULE1)
        fd = sim_field_gu(seed * 1000 + f, lam, sx, pi, int(n), sp, variant, sigma_extra, sigma_gauss, placement=placement)
        d, s = field_pairs(fd)
        D.append(d); S.append(s)
    d = np.concatenate(D); s = np.concatenate(S)
    mean, sem, cnt = binned_curve(d, s)
    return dict(mean=mean, sem=sem, cnt=cnt, overall=float(s.mean()), npairs=int(len(d)), ncells=int(n_list.sum()))


def run_replicates(n, lam, sx, pi, variant, sigma_extra=0.0, sigma_gauss=0.0, seed0=500000, mean_cells=35.0, placement=None):
    res = pmap(_dataset_worker, [(seed0 + k, lam, sx, pi, variant, sigma_extra, sigma_gauss, mean_cells, placement) for k in range(n)])
    return dict(mean=np.array([r["mean"] for r in res]), sem=np.array([r["sem"] for r in res]), cnt=np.array([r["cnt"] for r in res]),
                overall=np.array([r["overall"] for r in res]), npairs=np.array([r["npairs"] for r in res]), ncells=np.array([r["ncells"] for r in res]))


def fit_placement(D, sd_ref=0.125, seed=0, n_mod=150):
    """Effective spatial layout of a module's cells, from the SEM bars of Fig 4G: SEM_k = SD_k / sqrt(n_k) with n_k the number of pairs in
    bin k (Gu: 'the mean and standard errors of each group were calculated'), and SD_k = 0.125 (the pair-level SD of the phase distance of
    unrelated pairs in the model; 0.123-0.13 in every bin >= 75 um).  The shape of n_k over 75-435 um is matched by a Thomas cluster process
    (grid over parent clusters n_par and cluster SD sigma, 410 x 410 um window); a uniform 410 x 410 field puts about 2.5 times too many pairs
    beyond 250 um.  Returns the best placement and the comparison table."""
    k = np.arange(len(D["err"]))
    sel = (k >= 2) & (k <= 13)
    n_data = (sd_ref / D["err"]) ** 2
    p_data = n_data[sel] / n_data[sel].sum()
    rng = np.random.default_rng(seed)
    iu, ju = np.triu_indices(35, 1)
    rows = []
    for kind, n_par, sig in [("uniform", 0, 0.0)] + [("cluster", a, s) for a in (1, 2, 3, 4, 6) for s in (30, 40, 50, 60, 70, 80, 100, 130)]:
        pl = dict(kind=kind, n_par=n_par, sigma=sig)
        h = np.zeros(len(BIN_EDGES) - 1)
        for _ in range(n_mod):
            x = place_cells(rng, 35, GU["fov"], pl)
            hh, _ = np.histogram(np.hypot(*(x[iu] - x[ju]).T), bins=BIN_EDGES)
            h += hh
        pm = h[sel] / h[sel].sum()
        rms = float(np.sqrt(np.mean(np.log(p_data / pm) ** 2)))
        rows.append(dict(kind=kind, n_par=n_par, sigma=sig, rms_log=rms, frac_pairs_beyond_250=float(h[8:].sum() / h.sum()), p_model=pm.tolist()))
    rows.sort(key=lambda r: r["rms_log"])
    best = rows[0]
    uni = [r for r in rows if r["kind"] == "uniform"][0]
    return dict(placement=dict(kind=best["kind"], n_par=best["n_par"], sigma=best["sigma"]), best=best, uniform=uni, sd_ref=sd_ref,
                p_data=p_data.tolist(), top=[{k: v for k, v in r.items() if k != "p_model"} for r in rows[:6]])


# ---------------------------------------------------------------------------------------------
# 6. The lambda fit to Fig 4G (profile chi-square over lambda, minimised over the amplitude g = (1 - pi)^2)
# ---------------------------------------------------------------------------------------------
def fit_cube(cube, y, err, base=None, align="scale", base_err=0.003, err_scale=1.0):
    """chi2(lambda, g) = sum_k ((y_k - c * E_k(lambda, g)) / err_k)^2 with c = base / (model all-pair mean) ('scale': Fig 4G's all-pair
    mean 0.335 is 4% below every uniform-phase model, so the model curve is aligned multiplicatively), or c = 1 plus a baseline data term
    ('baseline').  Profile over lambda; intervals from delta chi2 = 1 and 3.84."""
    pred = cube["E"]
    chi_extra = 0.0
    if base is not None and align == "scale":
        pred = pred * (base / cube["ball"])[..., None]
    elif base is not None and align == "baseline":
        chi_extra = ((cube["ball"] - base) / base_err) ** 2
    chi = (((np.asarray(y) - pred) / (np.asarray(err) * err_scale)) ** 2).sum(axis=2) + chi_extra
    jg = chi.argmin(axis=1)
    prof = chi[np.arange(chi.shape[0]), jg]
    i0 = int(prof.argmin()); c0 = float(prof[i0]); lam = cube["lam"]

    def interval(delta):
        ok = prof <= c0 + delta
        lo = i0
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        hi = i0
        while hi < len(prof) - 1 and ok[hi + 1]:
            hi += 1
        return [float(lam[lo]), float(lam[hi])]
    g = float(cube["g"][jg[i0]])
    return dict(lam_best=float(lam[i0]), g_best=g, pi_best=float(1 - np.sqrt(g)), chi2_min=c0, dof=int(len(y) - 2), lam68=interval(1.0), lam95=interval(3.84),
                sx_over_lam=cube["sx"], pred_best=pred[i0, jg[i0]].tolist(), ball_best=float(cube["ball"][i0, jg[i0]]),
                profile=prof.tolist(), g_profile=cube["g"][jg].tolist(), lam_grid=lam.tolist())


def interval_from_profile(lam, prof, delta):
    prof = np.asarray(prof); i0 = int(prof.argmin()); ok = prof <= prof[i0] + delta
    lo = i0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = i0
    while hi < len(prof) - 1 and ok[hi + 1]:
        hi += 1
    return [float(lam[lo]), float(lam[hi])]


def replicate_calibration(cube, R, lam0, base_from="overall"):
    """Parametric bootstrap on explicit anatomical replicate datasets generated at (lam0, g0, sx0): refit each replicate with the
    between-dataset SD as its error, record lambda-hat and the delta chi2 at the generating lambda; the 68th / 95th percentiles of that
    delta chi2 are the thresholds that give 68% / 95% coverage of the generating lambda."""
    sd = np.nanstd(R["mean"], axis=0)
    lam = cube["lam"]; il0 = int(np.argmin(abs(lam - lam0)))
    lam_hat, dlt = [], []
    for k in range(R["mean"].shape[0]):
        y = np.where(np.isfinite(R["mean"][k]), R["mean"][k], np.nanmean(R["mean"], axis=0))
        f = fit_cube(cube, y, sd, base=R["overall"][k] if base_from == "overall" else None, align="scale")
        prof = np.array(f["profile"])
        lam_hat.append(f["lam_best"]); dlt.append(prof[il0] - prof.min())
    lam_hat = np.array(lam_hat); dlt = np.array(dlt)
    return dict(lam_hat=lam_hat, delta_at_truth=dlt, sd_between=sd, t68=float(np.percentile(dlt, 68)), t95=float(np.percentile(dlt, 95)),
                coverage_dchi2_1=float(np.mean(dlt <= 1.0)), coverage_dchi2_3p84=float(np.mean(dlt <= 3.84)),
                lam_hat_p=[float(np.percentile(lam_hat, p)) for p in (2.5, 16, 50, 84, 97.5)], lam_hat_mean=float(lam_hat.mean()), lam_hat_sd=float(lam_hat.std()))


def inflation_from_replicates(R):
    """Between-dataset SD of the binned mean / mean within-dataset SEM (pairs treated as independent, as Gu's bars)."""
    sd = np.nanstd(R["mean"], axis=0); sem = np.nanmean(R["sem"], axis=0)
    return sd / sem, sem, sd


def fine_curve(ker, P, lam, sx, pi, scale=1.0, rmax=520):
    r = np.arange(rmax) + 0.5
    num, den = kernel_numden(ker, r / lam, sx, pi)
    # smooth over the pair-density kernel: plain ratio (the expected statistic at distance r)
    return r, scale * num / den


def first_crossing(r, y, level):
    dev = y - level
    idx = np.where((dev[:-1] < 0) & (dev[1:] >= 0))[0]
    if len(idx) == 0:
        return np.nan
    k = idx[0]
    return float(r[k] + (r[k + 1] - r[k]) * (-dev[k]) / (dev[k + 1] - dev[k]))


# ---------------------------------------------------------------------------------------------
# 7. Gu's phase-cluster pipeline (STAR Methods e10-e11), re-implemented in full
#    pairs with phase distance below the a-th percentile -> offsets of cell positions (both orders) -> 2-D histogram H (bin b)
#    -> autocorrelogram -> vertices (local maxima) nearest the origin -> ellipse fit through them and linear map to a regular lattice ->
#    annulus-maximised grid score -> maximum over a in {5..30} and b in {10, 15, 20, 25} -> "spacing of phase clusters" = mean distance
#    of the six nearest vertices (untransformed autocorrelogram) to the origin.
#    micromap_model.phase_cluster_grid_score (kept as the 'legacy' variant for comparison) differs in: only a in {10, 20} and b = 15,
#    no ellipse transformation, a coarse 3 x 3 annulus grid, a mean-subtracted FFT autocorrelogram normalised by its maximum, 5 x 5 maxima
#    with a 0.05 threshold and a 1.5-bin exclusion radius, and it does not return the spacing.
# ---------------------------------------------------------------------------------------------
def acorr_pearson(H, min_overlap=12):
    """Overlap-normalised Pearson autocorrelogram (the standard rate-map autocorrelogram), lags -(n//2)..n//2 on each axis."""
    n0, n1 = H.shape
    P0, P1 = 2 * n0, 2 * n1
    F = lambda A: rfft2(A, s=(P0, P1))
    O = np.ones_like(H)
    FH, FH2, FO = F(H), F(H * H), F(O)
    xc = lambda Fa, Fb: irfft2(np.conj(Fa) * Fb, s=(P0, P1))
    Sxy = xc(FH, FH); Sx = xc(FH, FO); Sy = xc(FO, FH); Sxx = xc(FH2, FO); Syy = xc(FO, FH2); nn = xc(FO, FO)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = nn * Sxy - Sx * Sy
        vx = nn * Sxx - Sx * Sx; vy = nn * Syy - Sy * Sy
        r = cov / np.sqrt(vx * vy)
    r[(nn < min_overlap) | ~np.isfinite(r) | (vx <= 1e-9) | (vy <= 1e-9)] = 0.0
    r = np.fft.fftshift(r)
    c0, c1, h0, h1 = P0 // 2, P1 // 2, n0 // 2, n1 // 2
    return r[c0 - h0:c0 + h0 + 1, c1 - h1:c1 + h1 + 1]


def acorr_raw(H):
    """Mean-subtracted, zero-padded FFT autocorrelogram normalised by its maximum (micromap_model's choice)."""
    n0, n1 = H.shape
    F = rfft2(H - H.mean(), s=(2 * n0, 2 * n1))
    ac = np.fft.fftshift(irfft2(np.abs(F) ** 2, s=(2 * n0, 2 * n1)))
    h0, h1 = n0 // 2, n1 // 2
    ac = ac[n0 - h0:n0 + h0 + 1, n1 - h1:n1 + h1 + 1]
    return ac / (ac.max() + 1e-12)


def find_vertices(ac, b, size=3, thr=0.0, nmax=6, rmin_bins=0.0, refine=False):
    """Local maxima of the autocorrelogram (excluding the origin), sorted by distance; returns (array-order offsets in bins, distances in um).
    refine: parabolic sub-bin refinement of the peak position (diagnostic only; Gu's vertices are pixel positions)."""
    c0, c1 = ac.shape[0] // 2, ac.shape[1] // 2
    mx = (ac == maximum_filter(ac, size=size, mode="constant", cval=-np.inf)) & (ac > thr)
    mx[c0, c1] = False
    yy, xx = np.nonzero(mx)
    dy, dx = (yy - c0).astype(float), (xx - c1).astype(float)
    if refine:
        for k in range(len(yy)):
            y, x = yy[k], xx[k]
            if 0 < y < ac.shape[0] - 1 and 0 < x < ac.shape[1] - 1:
                dd = ac[y - 1, x] - 2 * ac[y, x] + ac[y + 1, x]; de = ac[y, x - 1] - 2 * ac[y, x] + ac[y, x + 1]
                if dd < -1e-12:
                    dy[k] += np.clip(0.5 * (ac[y - 1, x] - ac[y + 1, x]) / dd, -0.5, 0.5)
                if de < -1e-12:
                    dx[k] += np.clip(0.5 * (ac[y, x - 1] - ac[y, x + 1]) / de, -0.5, 0.5)
    r = np.hypot(dy, dx)
    keep = r > rmin_bins
    dy, dx, r = dy[keep], dx[keep], r[keep]
    o = np.argsort(r, kind="stable")[:nmax]
    return np.c_[dy[o], dx[o]], r[o] * b


def ellipse_transform(V):
    """Origin-centred ellipse through the vertices (least squares of A x^2 + 2 B x y + C y^2 = 1); returns the linear map T (array order)
    that makes it a circle of the same mean radius, or None when the fit is not an ellipse."""
    y, x = V[:, 0], V[:, 1]
    sol, *_ = np.linalg.lstsq(np.c_[x * x, 2 * x * y, y * y], np.ones(len(V)), rcond=None)
    M = np.array([[sol[0], sol[1]], [sol[1], sol[2]]])
    w, U = np.linalg.eigh(M)
    if np.any(w <= 1e-12):
        return None
    Ms = (U @ np.diag(np.sqrt(w)) @ U.T)[::-1, ::-1]
    r0 = np.mean(np.hypot(y, x)); rt = np.mean(np.linalg.norm(V @ Ms.T, axis=1))
    return Ms * (r0 / rt)


def annulus_grid_score(act, rho_px, step=1.0):
    """max over annuli (Ri from 0.5 rho to rho, Ro from Ri + 1 bin to 1.5 rho, each in steps of one bin) of
    min(r60, r120) - max(r30, r90, r150), r = Pearson correlation of the autocorrelogram with its rotation over the annulus."""
    n0, n1 = act.shape
    c0, c1 = n0 // 2, n1 // 2
    yy, xx = np.indices(act.shape)
    rad = np.hypot(yy - c0, xx - c1)
    R = np.stack([rotate(act, a, reshape=False, order=1, mode="constant", cval=0.0) for a in (30, 60, 90, 120, 150)])      # (5, n0, n1)
    rmax = min(c0, c1)
    best = -np.inf
    for Ri in np.arange(0.5 * rho_px, rho_px + 1e-9, step):
        for Ro in np.arange(Ri + step, min(1.5 * rho_px, rmax) + 1e-9, step):
            m = (rad >= Ri) & (rad <= Ro)
            if m.sum() < 12:
                continue
            a = act[m]; a = a - a.mean(); sa = np.sqrt((a * a).sum())
            if sa < 1e-9:
                continue
            B = R[:, m]; B = B - B.mean(axis=1, keepdims=True); sb = np.sqrt((B * B).sum(axis=1))
            cc = np.where(sb > 1e-9, (B @ a) / (np.maximum(sb, 1e-12) * sa), 0.0)          # r30, r60, r90, r120, r150
            g = min(cc[1], cc[3]) - max(cc[0], cc[2], cc[4])
            if g > best:
                best = g
    return best


PIPE_DEFAULT = dict(ac_mode="pearson", peak_size=3, smooth=0.0, ellipse=True, a_list=GU["a_list"], b_list=GU["b_list"])


def phase_cluster_pipeline(x, pd, W=410.0, opts=None):
    """Gu's pipeline on one module: x (n, 2) positions (um), pd phase distances in np.triu_indices(n, 1) order.  Returns the (a, b) with the
    highest grid score and its spacing of phase clusters (mean distance, um, of the six local maxima nearest the origin of the UNTRANSFORMED
    autocorrelogram), or None when no (a, b) gives five or more vertices (such modules are excluded, as in Gu: 29 of 33 modules qualified)."""
    o = dict(PIPE_DEFAULT); o.update(opts or {})
    n = len(x); iu, ju = np.triu_indices(n, 1)
    best = None
    for b in o["b_list"]:
        nb = int(np.ceil(2 * W / b)) | 1
        rng_ = [[-nb * b / 2, nb * b / 2]] * 2
        for a in o["a_list"]:
            sel = pd <= np.percentile(pd, a)
            if sel.sum() < 3:
                continue
            d = x[iu[sel]] - x[ju[sel]]
            off = np.r_[d, -d]
            H, _, _ = np.histogram2d(off[:, 0], off[:, 1], bins=nb, range=rng_)
            if o["smooth"] > 0:
                H = gaussian_filter(H, o["smooth"])
            ac = acorr_pearson(H) if o["ac_mode"] == "pearson" else acorr_raw(H)
            V, dist = find_vertices(ac, b, size=o["peak_size"], thr=0.0 if o["ac_mode"] == "pearson" else 0.05, rmin_bins=o.get("rmin_bins", 0.0), refine=o.get("refine", False))
            if len(V) < 5:
                continue
            if o["ellipse"]:
                T = ellipse_transform(V)
                if T is None:
                    continue
                Ti = np.linalg.inv(T)
                c = np.array([ac.shape[0] // 2, ac.shape[1] // 2], float)
                act = affine_transform(ac, Ti, offset=c - Ti @ c, order=1, mode="constant", cval=0.0)
                rho = np.mean(np.linalg.norm(V @ T.T, axis=1))
            else:
                act, rho = ac, np.mean(np.hypot(V[:, 0], V[:, 1]))
            g = annulus_grid_score(act, rho)
            if np.isfinite(g) and (best is None or g > best["score"]):
                best = dict(score=float(g), a=int(a), b=int(b), spacing=float(dist.mean()), nv=int(len(V)), dists=dist.tolist(), V=(V * b).tolist())
    return best


def draw_cells_S4J(rng):
    """Retained grid cells in one module of the S4J population: 744 cells in 29 modules (mean 25.7), at least 14 (STAR Methods / Fig 5M legend)."""
    return int(draw_counts(rng, 1, GU["cells_per_module_S4J"], cv=0.45, target_pairs=None, nmin=GU["min_cells_module"], nmax=90)[0])


def _pipe_worker(args):
    """One module: simulate (map -> estimated phases), run the pipeline, and optionally n_perm phase permutations (anatomical locations
    kept, phases permuted across cells, as in Gu's significance test) for a z-score and percentile of the grid score."""
    seed, lam, sx, pi, variant, sigma_extra, sigma_gauss, n_cells, spacing_cm, opts, n_perm, placement = args[:12]
    theta = args[12] if len(args) > 12 else None
    rng = np.random.default_rng([seed, 77])
    n = int(n_cells) if n_cells else draw_cells_S4J(rng)
    sp = spacing_cm if spacing_cm else float(rng.choice(SP_ALL_CM))
    fd = sim_field_gu(seed, lam, sx, pi, n, sp, variant, sigma_extra, sigma_gauss, placement=placement, theta=theta)
    x, ph = fd["x"], fd["phi_hat"]
    iu, ju = np.triu_indices(len(x), 1)
    pd = gu_phase_distance(ph[iu], ph[ju])
    res = phase_cluster_pipeline(x, pd, GU["fov"][0], opts)
    out = dict(lam=lam, n=int(len(x)), spacing_cm=float(sp), ok=res is not None)
    if res is None:
        return out
    out.update(S=res["spacing"], score=res["score"], a=res["a"], b=res["b"], nv=res["nv"], dists=res["dists"])
    if n_perm:
        null = []
        for _ in range(n_perm):
            pp = ph[rng.permutation(len(ph))]
            r2 = phase_cluster_pipeline(x, gu_phase_distance(pp[iu], pp[ju]), GU["fov"][0], opts)
            if r2 is not None:
                null.append(r2["score"])
        null = np.array(null)
        if len(null) >= max(5, n_perm // 2):
            out.update(z=float((res["score"] - null.mean()) / (null.std() + 1e-9)), pct=float(np.mean(null < res["score"])), null_mean=float(null.mean()))
    return out


SP_ALL_CM = load_gu_data()["s4j_x"] * 100.0      # the 29 module grid spacings of Fig S4J (cm)


def run_pipeline_condition(n_mod, lam, sx, pi, variant="slice+", sigma_extra=0.0, sigma_gauss=0.0, n_cells=None, spacing_cm=None, opts=None, n_perm=0,
                           placement=None, seed0=0, theta=None):
    res = pmap(_pipe_worker, [(seed0 + m, lam, sx, pi, variant, sigma_extra, sigma_gauss, n_cells, spacing_cm, opts, n_perm, placement, theta) for m in range(n_mod)])
    return res


def summarise_S(res, lam):
    ok = [r for r in res if r["ok"]]
    S = np.array([r["S"] for r in ok]) if ok else np.array([np.nan])
    a_lat = 2 * lam / np.sqrt(3)
    z = np.array([r["z"] for r in ok if "z" in r])
    pct = np.array([r["pct"] for r in ok if "pct" in r])
    d = dict(lam=float(lam), a_lattice=float(a_lat), n_ok=int(len(ok)), n=int(len(res)), S_median=float(np.nanmedian(S)), S_mean=float(np.nanmean(S)),
             S_p25=float(np.nanpercentile(S, 25)), S_p75=float(np.nanpercentile(S, 75)), S_p10=float(np.nanpercentile(S, 10)), S_p90=float(np.nanpercentile(S, 90)),
             ratio_median=float(np.nanmedian(S) / a_lat), frac_near_a=float(np.mean(np.abs(S / a_lat - 1) < 0.15)),
             score_median=float(np.median([r["score"] for r in ok])) if ok else np.nan, S_all=[float(v) for v in S],
             cells_median=float(np.median([r["n"] for r in ok])) if ok else np.nan)
    if len(z):
        d.update(z_mean=float(z.mean()), z_sd=float(z.std()), frac_pct_ge95=float(np.mean(pct >= 0.95)), frac_pct_ge60=float(np.mean(pct >= 0.6)), n_z=int(len(z)))
    dl = [np.array(r["dists"]) for r in ok if "dists" in r and len(r["dists"])]
    if dl:                                                    # Fig S4L-like: the individual vertex distances pooled over modules
        pooled = np.concatenate(dl)
        d.update(vertex_pooled_mean=float(pooled.mean()), vertex_pooled_sd=float(pooled.std()), vertex_pooled_cv=float(pooled.std() / pooled.mean()),
                 within_module_cv=float(np.mean([x.std() / x.mean() for x in dl])), between_module_cv=float(np.std(S) / np.mean(S)))
    return d


def _slope_dataset_worker(args):
    """One S4J-like dataset: 29 modules with the 29 grid spacings of Fig S4J, one lambda; OLS slope of the spacing of phase clusters on grid spacing."""
    seed, lam, sx, pi, variant, sigma_extra, opts, placement = args
    rng = np.random.default_rng([seed, 5])
    S, X = [], []
    for i, s_g in enumerate(SP_ALL_CM):
        n = draw_cells_S4J(rng)
        fd = sim_field_gu(seed * 100 + i, lam, sx, pi, n, float(s_g), variant, sigma_extra, placement=placement)
        iu, ju = np.triu_indices(len(fd["x"]), 1)
        res = phase_cluster_pipeline(fd["x"], gu_phase_distance(fd["phi_hat"][iu], fd["phi_hat"][ju]), GU["fov"][0], opts)
        if res is not None:
            S.append(res["spacing"]); X.append(s_g / 100.0)
    S, X = np.array(S), np.array(X)
    sl, ic = np.polyfit(X, S, 1)
    return dict(slope=float(sl), intercept=float(ic), r2=float(np.corrcoef(X, S)[0, 1] ** 2), S=S.tolist(), X=X.tolist())


def run_slope_test(n_rep, lam, sx, pi, variant="slice+", sigma_extra=0.0, opts=None, placement=None, seed0=0):
    res = pmap(_slope_dataset_worker, [(seed0 + k, lam, sx, pi, variant, sigma_extra, opts, placement) for k in range(n_rep)])
    sl = np.array([r["slope"] for r in res]); r2 = np.array([r["r2"] for r in res])
    return dict(slope_mean=float(sl.mean()), slope_sd=float(sl.std()), r2_mean=float(r2.mean()), frac_slope_ge_ols=float(np.mean(sl >= S4J_OLS_SLOPE)),
                frac_slope_ge_plotted=float(np.mean(sl >= S4J_PLOTTED_SLOPE)), n_rep=int(n_rep), slopes=sl.tolist(),
                S_all=[v for r in res for v in r["S"]], X_all=[v for r in res for v in r["X"]])


S4J_OLS_SLOPE = 105.65496203008809           # um per m, OLS of the 29 digitised points (gu2018_figS4j_provenance.json)
S4J_PLOTTED_SLOPE = 152.77904325468634       # the red dashed line drawn in Fig S4J (equals the reduced-major-axis slope)


def vertex_ratio_stats(res_list, lam):
    """Where do the six nearest autocorrelogram maxima sit relative to the same-phase lattice constant a = 2 lambda / sqrt(3)?
    Classes: second sublattice of the hexagonal lattice (a/sqrt(3) = 0.577 a), row spacing (lambda = 0.866 a), the lattice constant (a), longer."""
    a = 2 * lam / np.sqrt(3)
    d = np.concatenate([np.array(r["dists"]) for r in res_list if r["ok"]]) / a
    cls = dict(below_0p5=np.mean(d < 0.5), honeycomb_0p5_0p65=np.mean((d >= 0.5) & (d < 0.65)), between_0p65_0p8=np.mean((d >= 0.65) & (d < 0.8)),
               row_spacing_0p8_0p93=np.mean((d >= 0.8) & (d < 0.93)), lattice_0p93_1p07=np.mean((d >= 0.93) & (d <= 1.07)), above_1p07=np.mean(d > 1.07))
    return {k: float(v) for k, v in cls.items()}


def _legacy_worker(args):
    """micromap_model.phase_cluster_grid_score (percentiles 10, 20; b = 15; no ellipse) on the same simulated module and its permutations."""
    seed, lam, sx, pi, variant, sigma_extra, n_cells, n_perm, placement = args
    rng = np.random.default_rng([seed, 78])
    fd = sim_field_gu(seed, lam, sx, pi, int(n_cells), 60.0, variant, sigma_extra, placement=placement)
    x, ph = fd["x"], fd["phi_hat"]
    g, nv = MM["phase_cluster_grid_score"](x, ph, GU["fov"])
    null = []
    for _ in range(n_perm):
        gp, _ = MM["phase_cluster_grid_score"](x, ph[rng.permutation(len(ph))], GU["fov"])
        if np.isfinite(gp):
            null.append(gp)
    null = np.array(null)
    if not np.isfinite(g) or len(null) < 5:
        return dict(z=np.nan, pct=np.nan)
    return dict(z=float((g - null.mean()) / (null.std() + 1e-9)), pct=float(np.mean(null < g)))


def run_legacy(n_mod, lam, sx, pi, variant, sigma_extra, n_cells, n_perm, placement, seed0=0):
    res = pmap(_legacy_worker, [(seed0 + m, lam, sx, pi, variant, sigma_extra, n_cells, n_perm, placement) for m in range(n_mod)])
    z = np.array([r["z"] for r in res]); pc = np.array([r["pct"] for r in res])
    ok = np.isfinite(z)
    return dict(z_mean=float(np.nanmean(z)), frac_pct_ge95=float(np.mean(pc[ok] >= 0.95)), frac_pct_ge60=float(np.mean(pc[ok] >= 0.6)), n=int(ok.sum()))


def het_cube(cube, cv, n_pts=9):
    """Module-to-module heterogeneity of lambda (lognormal, CV cv): expected curve = average of the homogeneous curves over a Gauss-Hermite
    set of lambdas (centre lambda0 on the grid axis); returns a cube of the same shape."""
    if cv <= 0:
        return cube
    xi, w = np.polynomial.hermite_e.hermegauss(n_pts); w = w / w.sum()
    sg = np.sqrt(np.log(1 + cv ** 2))
    lam = cube["lam"]; E = cube["E"]; ball = cube["ball"]
    E2 = np.zeros_like(E); B2 = np.zeros_like(ball)
    for x_, w_ in zip(xi, w):
        li = np.clip(lam * np.exp(sg * x_ - 0.5 * sg ** 2), lam[0], lam[-1])
        pos = np.interp(li, lam, np.arange(len(lam)))
        i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, len(lam) - 1); f = (pos - i0)
        E2 += w_ * (E[i0] * (1 - f)[:, None, None] + E[i1] * f[:, None, None])
        B2 += w_ * (ball[i0] * (1 - f)[:, None] + ball[i1] * f[:, None])
    return dict(lam=lam, g=cube["g"], E=E2, ball=B2, sx=cube["sx"])


# ---------------------------------------------------------------------------------------------
# 8. Orchestration
# ---------------------------------------------------------------------------------------------
QUOTES = [
    dict(page="p.742 (PDF 8)", text="their phases could be estimated as starting points of the slices in the unit-rhombus of the lattice ... linear correlation of 2D and 1D phase distances, r2 = 0.71; absolute error: 0.08 +/- 0.01"),
    dict(page="p.741 (PDF 7), Fig 4G legend", text="Pairwise phase versus physical distances of all module 1 cells (modules with the smallest spacing; bin width: 30 um; 10,246 cell pairs in 17 modules of six mice). The blue rectangle highlights physical distances <=120 um."),
    dict(page="p.742 (PDF 8)", text="the physical and phase distances of grid cells had no consistent relationship beyond 120 um, as cells at further anatomical separations could have short phase distances"),
    dict(page="e10 (PDF 26)", text="constructed only from cell pairs with similar phases; it depended on two parameters, percentile a and bin width b ... 2D-offsets between cell anatomical locations ... whose pairwise phase distance was below the ath percentile of all phase distances ... binned using bin width b to generate a 2D histogram H ... the 2D autocorrelogram of H"),
    dict(page="e11 (PDF 27)", text="The percentile a could take values 5, 10, 15, 20, 25, 30. The bin width b ... 10, 15, 20, and 25 (units = um) ... significance ... 200 shuffled datasets"),
    dict(page="e11 (PDF 27)", text="The 'spacing of phase clusters' was measured using the untransformed version of this autocorrelogram. Its 'vertices' were defined to be its six local maxima nearest to the origin. The spacing in Figure S4J was determined as the mean distance from these six vertices to the origin."),
    dict(page="e12 (PDF 28), Eq. 1", text="The vertices in the autocorrelogram of phase clusters indicate a potential phase lattice in brain space ... lattice generated by the autocorrelogram vertices to try to rigidly map the physical cell locations directly to their phases in the unit-rhombus"),
    dict(page="p.742 (PDF 8)", text="The lattices were non-regular triangular lattices ... The spacing of phase cluster lattices positively correlated with the firing field spacing of the associated grid modules, suggesting a possible mechanism for different grid scales in modules (Figure S4J)"),
    dict(page="p.744 (PDF 10)", text="the phase map in mouse MEC was noisy ... grid phases form a noisy 2D lattice on the MEC cell sheet"),
    dict(page="Fig S4A legend (PDF 40)", text="Step 1: identifying the six vertices nearest to the center of the autocorrelogram ... Step 2: fitting the six vertices in step 1 to an ellipse ... Step 3: reshaping the lattice to a regular hexagon"),
]

ASSUMPTIONS = [
    "Phase estimation is simulated with heys_forward's activity model (hexagonal lattice of Gaussian fields, field SD 0.17 x spacing, 0.30 Hz peak event rate, 2 s decay; calibrated to HEYS's single-cell statistics, not to Gu's) on an 800 cm track with 35 +/- 12 traversals; the fitter knows the module's lattice spacing and field width exactly and its angle to +/- 0.5 deg (integer-degree database). Gu's real fits are less exact; an extra Gaussian term (sigma_extra, calibrated to r2 = 0.71) stands for that and for the noise of their 2-D 'ground truth'.",
    "r2 = 0.71 and absolute error 0.08 are not both matched by any Gaussian error (r2 = 0.71 gives MAE 0.055); r2 was matched. The 0.08 may include systematic offsets (lattice distortion) that the model omits.",
    "Cells of a module are NOT uniform in the 410 x 410 um field: the SEM bars of Fig 4G (n_k = (SD/SEM)^2) imply about 2.5 times fewer pairs beyond 250 um than a uniform field; a two-cluster Thomas process (SD 80 um) matches their shape (rms log ratio 0.13 against 0.65 for uniform). The SD per pair (0.125) is taken from the model; the layout is an effective description, not a measurement. S4J's 29 modules are assumed to share it.",
    "Fig 4G's all-pair mean (0.335) is 4% below every model with uniform phases (0.349-0.351): cells' phases in the data are not uniformly distributed. The model curve is multiplied by a constant to the data's mean (alternative: baseline as a data term; both reported).",
    "One lambda for all modules and animals, a regular hexagonal lattice with random orientation per module, imperfections only through iid somatic jitter and a random-phase fraction (degenerate ridge, carried at several points). Gu report non-regular (skewed) lattices in all 29 modules and lambda proportional to grid spacing (S4J); heterogeneity of lambda is tested as a sensitivity only.",
    "Gu's pipeline is re-implemented from the STAR Methods text; unknown details are the autocorrelogram definition (overlap-normalised Pearson used; mean-subtracted FFT variant tested), local-maximum neighbourhood (3 x 3 used; 5 x 5 tested), any smoothing of H or the autocorrelogram (none used; 1 and 1.5 bins tested), annulus steps (one bin) and the ellipse fit (least squares through the six nearest maxima). The level of the noise floor of the returned spacing depends on these choices (45-55 um default, about 110 um with 1-bin smoothing); the lattice-resolved value (S = a) does not.",
    "The classifier of heys_forward (Domnisoru/Heys) stands in for Gu's (Yoon 2016); module cell counts follow Gu's totals (10,246 pairs in 17 modules for Fig 4G: 35 cells per module, CV 0.45; 744 cells in 29 modules, at least 14, for S4J).",
    "Gu's phase-cluster lattices are skewed in every module (S4G-S4I, |v2| / |v1| up to 2.5) whereas the model lattice is regular; for a fixed cell area a skewed lattice has a mean vertex distance S >= a, so skew can only make the lambda implied by S4J smaller, not larger.",
    "Gu's average grid score of real data in Fig 5E (about +1.5 to +2 SD above shuffles) was read by eye from the plot; the Fig 5E/S4F numbers used for the detection comparison are not digitised.",
]


def gauss_accuracy(s, n=6000, npairs=120000, seed=0):
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, (n, 2))
    i = rng.integers(0, n, npairs); j = rng.integers(0, n, npairs); k = i != j; i, j = i[k], j[k]
    e = phi + s * rng.standard_normal((n, 2))
    dt = gu_phase_distance(phi[i], phi[j]); de = gu_phase_distance(e[i], e[j])
    return dict(r2=float(np.corrcoef(dt, de)[0, 1] ** 2), mae=float(np.mean(np.abs(dt - de))))


def angle_table(st):
    rows = []
    for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 8), (8, 15.01)]:
        m = (st["ang"] >= lo) & (st["ang"] < hi)
        if m.sum() > 20:
            rows.append(dict(lo=lo, hi=min(hi, 15), n=int(m.sum()), resid_mean=float(st["resid"][m].mean()), resid_p90=float(np.percentile(st["resid"][m], 90)),
                             frac_gross_gt0p2=float(np.mean(st["resid"][m] > 0.2))))
    return rows


def pair_fractions(P):
    w = np.array([P[int(a):int(b)].sum() for a, b in zip(BIN_EDGES[:-1], BIN_EDGES[1:])])
    return w / w.sum()


def lam_at_target(lams, vals, target):
    """Lambda at which a monotone-ish median-S curve first reaches the target (linear interpolation); nan if never."""
    lams, vals = np.asarray(lams, float), np.asarray(vals, float)
    for k in range(len(vals) - 1):
        if (vals[k] - target) * (vals[k + 1] - target) <= 0 and vals[k] != vals[k + 1]:
            return float(lams[k] + (lams[k + 1] - lams[k]) * (target - vals[k]) / (vals[k + 1] - vals[k]))
    return float("nan")


def main(argv=None):
    global LOGF
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true", help="smoke test at reduced counts (writes *_quick files)")
    args = ap.parse_args(argv)
    quick = args.quick
    suffix = "_quick" if quick else ""
    Q = lambda full, q: q if quick else full
    LOGF = open(OUT_LOG.replace(".log", suffix + ".log"), "w")
    T0 = time.time()
    SEED = 20261028
    say("=" * 110)
    say("gu_forward.py: forward model of Gu et al. 2018 Fig 4G and Fig S4J on the periodic grid-phase map  (" + time.strftime("%Y-%m-%d %H:%M:%S") + ")")
    say("=" * 110)
    D = load_gu_data()
    OUT = dict(meta=dict(script="gu_forward.py", quick=quick, seed=SEED, numpy=np.__version__, workers=n_workers(), started=time.strftime("%Y-%m-%d %H:%M:%S")),
               quotes=QUOTES, assumptions=ASSUMPTIONS, design=dict(GU={k: (list(v) if isinstance(v, tuple) else v) for k, v in GU.items()}, micromap_GU=MM_GU,
                                                                    activity={k: float(v) for k, v in ACT.items()}))
    rng = np.random.default_rng(SEED)

    # ------------------------------------------------------------------------------------------
    # 1. Measurement model
    # ------------------------------------------------------------------------------------------
    say("\nSECTION 1: measurement model -- explicit 1-D-slice phase estimation (Gu STAR Methods e8-e10)")
    s_extra, base_acc, cal_acc = calibrate_sigma_extra(rng, n_mod=Q(160, 30))
    ga = gauss_accuracy(SIGMA_PHI_GU)
    say(f"  explicit estimator (heys_forward activity model, 800 cm track, 35 +/- 12 traversals, module-1 spacings, angle +/- 0.5 deg): pairwise phase-distance r2 {base_acc['r2']:.3f}, "
        f"mean |error| {base_acc['mae']:.3f} ({base_acc['n_cells']} retained cells, {base_acc['n_pairs']} pairs); Gu's tetrode test: r2 0.71, |error| 0.08 +/- 0.01")
    say(f"  extra Gaussian error to reach r2 = 0.71: sigma_extra = {s_extra:.3f} rad per component ({s_extra / (2 * np.pi):.3f} cycles); after: r2 {cal_acc['r2']:.3f}, |error| {cal_acc['mae']:.3f}")
    say(f"  micromap_model's Gaussian estimate (sigma_phi = {SIGMA_PHI_GU:.3f} rad): r2 {ga['r2']:.3f}, |error| {ga['mae']:.3f} -- the same r2 gives the same |error| as slice+; Gu's 0.08 is not reached by any Gaussian error with r2 = 0.71")
    st = accuracy_stats(rng, Q(200, 40), SP_MODULE1, 0.0)
    at = angle_table(st)
    say(f"  slice degeneracy: per-cell phase error (after removing the module offset) against the angle of the slice to the nearest mirror axis (0 or 30 deg) of the hexagonal lattice:")
    for r in at:
        say(f"     {r['lo']:>4.0f}-{r['hi']:<4.0f} deg: n {r['n']:5d}, mean error {r['resid_mean']:.3f}, 90th pct {r['resid_p90']:.3f}, gross errors (> 0.2, mirror flips) {100 * r['frac_gross_gt0p2']:.1f}%")
    st0 = accuracy_stats(rng, Q(60, 12), SP_MODULE1, 0.0, fixed_theta=0.0)
    st15 = accuracy_stats(rng, Q(60, 12), SP_MODULE1, 0.0, fixed_theta=np.deg2rad(15.0))
    say(f"  slice exactly along a mirror axis (all modules degenerate): pair r2 {st0['r2']:.3f}, |error| {st0['mae']:.3f}; slice at 15 deg (generic): r2 {st15['r2']:.3f}, |error| {st15['mae']:.3f}; "
        f"fraction of modules within 2 deg of a mirror axis: {4.0 / 30.0:.2f}")
    say(f"  mean phase distance of retained pairs: true {st['mean_true']:.4f}, estimated {st['mean_est']:.4f} (uniform-phase value 0.3512; Fig 4G's all-pair mean 0.335): classifier retention does not make phases non-uniform")
    OUT["measurement_model"] = dict(sigma_extra_rad=s_extra, explicit=base_acc, after_extra=cal_acc, gauss_sigma_phi=SIGMA_PHI_GU, gauss=ga, angle_table=at,
                                    degenerate_theta0=dict(r2=st0["r2"], mae=st0["mae"]), generic_theta15=dict(r2=st15["r2"], mae=st15["mae"]),
                                    mean_pair_distance_true=st["mean_true"], mean_pair_distance_est=st["mean_est"],
                                    target=dict(r2=0.71, abs_error=0.08))
    FIG = dict(angle_table=at)

    # ------------------------------------------------------------------------------------------
    # 2. Spatial layout of a module's cells (from the SEM bars) and the pair-distance density
    # ------------------------------------------------------------------------------------------
    say("\nSECTION 2: effective spatial layout of a module's cells, from the SEM bars of Fig 4G")
    fp = fit_placement(D, n_mod=Q(150, 40))
    pl = fp["placement"]
    say(f"  Thomas cluster process, best: {pl['n_par']} parent clusters, SD {pl['sigma']:.0f} um (rms log ratio of pair-count shape {fp['best']['rms_log']:.2f}); uniform 410 x 410 um: {fp['uniform']['rms_log']:.2f}; "
        f"fraction of pairs beyond 250 um: cluster {fp['best']['frac_pairs_beyond_250']:.2f}, uniform {fp['uniform']['frac_pairs_beyond_250']:.2f}")
    P = make_pair_density(np.random.default_rng(SEED + 1), pl, n_mod=Q(3000, 400))
    P_uni = make_pair_density(np.random.default_rng(SEED + 2), dict(kind="uniform"), n_mod=Q(1500, 200))
    w = pair_fractions(P)
    base = float((w * D["shuffle"]).sum())
    say(f"  Fig 4G all-pair mean (pair-weighted mean of the shuffle bins): {base:.4f}")
    OUT["placement"] = dict(best=fp["placement"], rms_log=fp["best"]["rms_log"], uniform_rms_log=fp["uniform"]["rms_log"], top=fp["top"], sd_ref=fp["sd_ref"], baseline_all_pair_mean=base,
                            pair_fractions=w.tolist())

    # ------------------------------------------------------------------------------------------
    # 3. Kernels
    # ------------------------------------------------------------------------------------------
    say("\nSECTION 3: phase-difference kernels (expected phase distance of a retained pair against the TRUE 2-D phase difference), four readouts")
    kers = {}
    t = time.time()
    kers["perfect"] = build_kernel("perfect", Q(800, 100), SEED + 10)
    kers["gauss"] = build_kernel("gauss", Q(800, 100), SEED + 11, sigma_gauss=SIGMA_PHI_GU)
    kers["slice"] = build_kernel("slice", Q(1500, 150), SEED + 12)
    kers["slice+"] = build_kernel("slice+", Q(1500, 150), SEED + 13, sigma_extra=s_extra)
    for k_, v in kers.items():
        say(f"  kernel '{k_}': uniform-phase mean distance n0/d0 = {v['n0'] / v['d0']:.4f}; fraction of pairs retained {v['pass_pair_frac']:.3f}; fundamental shell weight cn[m=1] {v['cn'][0]:+.4f}")
    say(f"  ({time.time() - t:.0f} s)")
    OUT["kernels"] = {k_: dict(n0=v["n0"], d0=v["d0"], cn=v["cn"].tolist(), cd=v["cd"].tolist(), n_mod=v["n_mod"], pass_pair_frac=v["pass_pair_frac"]) for k_, v in kers.items()}

    # ------------------------------------------------------------------------------------------
    # 4. (A) lambda from Fig 4G
    # ------------------------------------------------------------------------------------------
    say("\nSECTION 4 (A): fit lambda to Fig 4G (30 um bins of mean phase distance against physical distance)")
    SX_LIST = [0.0, 0.06, 0.12, 0.18, 0.24]
    PRIM_SX = 0.06
    cubes = {(v, sx): build_cube(kers[v], P, sx) for v in kers for sx in SX_LIST}
    cube0 = cubes[("slice+", PRIM_SX)]
    f0 = fit_cube(cube0, D["y"], D["err"], base)
    lam0, g0 = f0["lam_best"], f0["g_best"]; pi0 = 1 - np.sqrt(g0)
    say(f"  first pass (SEM as drawn, slice+, sigma_x/lambda {PRIM_SX}): lambda {lam0:.0f} um, g {g0:.2f} (pi {pi0:.2f}), chi2 {f0['chi2_min']:.1f}/{f0['dof']}")
    say(f"  data crossing: Fig 4G first crosses its all-pair mean between 75 and 105 um; linear interpolation of the digitised bins: "
        f"{first_crossing(D['r'], D['y'], base):.0f} um -> /{CROSS_GU_FRAC:.4f} = lambda {first_crossing(D['r'], D['y'], base) / CROSS_GU_FRAC:.0f} um (micromap_model took 120 um from the blue box: {LAM_OLD:.0f} um)")
    t = time.time()
    R = run_replicates(Q(300, 24), lam0, PRIM_SX * lam0, pi0, "slice+", sigma_extra=s_extra, seed0=800000, placement=pl)
    infl, sem_model, sd_between = inflation_from_replicates(R)
    infl_used = np.maximum(infl, 1.0)
    say(f"  {len(R['mean'])} explicit anatomical replicate datasets at the first-pass parameters ({time.time() - t:.0f} s): {R['ncells'].mean():.0f} cells, {R['npairs'].mean():.0f} pairs per dataset (Gu 10,246); "
        f"all-pair mean {R['overall'].mean():.4f} +/- {R['overall'].std():.4f}")
    say("  model within-dataset SEM at 15, 45, ..., 465 um: " + ", ".join(f"{v:.4f}" for v in sem_model))
    say("  SEM drawn by Gu at the same bins                 : " + ", ".join(f"{v:.4f}" for v in D["err"]) + "   (agreement checks the pair counts and the pair-level spread)")
    say("  between-dataset SD / within-dataset SEM (inflation) : " + ", ".join(f"{v:.2f}" for v in infl))
    Ek, ballk = expected_curve(kers["slice+"], P, lam0, PRIM_SX, pi0)
    rep_mean = np.nanmean(R["mean"], axis=0)
    rms_kernel = float(np.sqrt(np.nanmean((rep_mean - Ek) ** 2)))
    rms_kernel_scaled = float(np.sqrt(np.nanmean((rep_mean * (ballk / R["overall"].mean()) - Ek) ** 2)))
    say(f"  replicate-mean curve against the kernel-expected curve: RMS difference {rms_kernel:.4f} (sampling SE of the mean about {np.nanmean(sd_between) / np.sqrt(len(R['mean'])):.4f}); "
        f"all-pair mean {R['overall'].mean():.4f} against {ballk:.4f} (the kernel weights modules by their retained pairs, the replicates fix the cells per module; the 1% offset is removed by the "
        f"multiplicative alignment: RMS after alignment {rms_kernel_scaled:.4f})")
    f1 = fit_cube(cube0, D["y"], D["err"] * infl_used, base)
    sc = max(1.0, float(np.sqrt(f1["chi2_min"] / f1["dof"])))
    cal = replicate_calibration(cube0, R, lam0)
    lam_g = np.array(f1["lam_grid"]); prof = np.array(f1["profile"])
    iv = dict(profile_1=f1["lam68"], profile_3p84=f1["lam95"],
              calibrated_68=interval_from_profile(lam_g, prof, cal["t68"]), calibrated_95=interval_from_profile(lam_g, prof, cal["t95"]),
              scaled_68=interval_from_profile(lam_g, prof, 1.0 * sc ** 2), scaled_95=interval_from_profile(lam_g, prof, 3.84 * sc ** 2),
              scaled_calibrated_68=interval_from_profile(lam_g, prof, cal["t68"] * sc ** 2), scaled_calibrated_95=interval_from_profile(lam_g, prof, cal["t95"] * sc ** 2))
    dchi = lambda lam_: float(prof[int(np.argmin(abs(lam_g - lam_)))] - prof.min())
    say(f"  PRIMARY FIT (slice+, sigma_x/lambda {PRIM_SX}, SEM x inflation): lambda = {f1['lam_best']:.0f} um, g = {f1['g_best']:.2f} (pi = {f1['pi_best']:.2f}), chi2 {f1['chi2_min']:.1f}/{f1['dof']} (error scale sqrt(chi2/dof) = {sc:.2f})")
    say(f"    profile delta-chi2 intervals          : 68% {iv['profile_1']}, 95% {iv['profile_3p84']}")
    say(f"    calibrated on {len(R['mean'])} replicates         : coverage of delta-chi2 <= 1: {cal['coverage_dchi2_1']:.2f}, <= 3.84: {cal['coverage_dchi2_3p84']:.2f}; thresholds for 68% / 95% coverage: {cal['t68']:.2f} / {cal['t95']:.2f} -> "
        f"68% {iv['calibrated_68']}, 95% {iv['calibrated_95']}; lambda-hat of replicates at lambda0 {lam0:.0f}: mean {cal['lam_hat_mean']:.0f}, SD {cal['lam_hat_sd']:.1f}, 2.5-97.5% {cal['lam_hat_p'][0]:.0f}-{cal['lam_hat_p'][4]:.0f}")
    say(f"    with the misfit absorbed (errors x {sc:.2f}) : 68% {iv['scaled_68']}, 95% {iv['scaled_95']}; with calibrated thresholds: 68% {iv['scaled_calibrated_68']}, 95% {iv['scaled_calibrated_95']}")
    say(f"    delta-chi2 at the lambda of micromap_model.py = {LAM_OLD:.0f} um: {dchi(LAM_OLD):.1f} (scaled {dchi(LAM_OLD) / sc ** 2:.1f}); at Heys's 202 um: {dchi(202.0):.1f} (scaled {dchi(202.0) / sc ** 2:.1f}); at 80 and 100 um: {dchi(80.0):.0f}, {dchi(100.0):.0f}")
    resid = (D["y"] - np.array(f1["pred_best"])) / (D["err"] * infl_used)
    say("    residuals (data - model)/(SEM x inflation): " + ", ".join(f"{v:+.1f}" for v in resid))
    # model features at the fitted parameters
    rf, yf = fine_curve(kers["slice+"], P, f1["lam_best"], PRIM_SX, f1["pi_best"], scale=1.0)
    scl = base / f1["ball_best"]
    cross_model = first_crossing(rf, yf, f1["ball_best"]); imax = int(np.argmax(yf[:int(0.9 * f1["lam_best"])])); imin = imax + int(np.argmin(yf[imax:int(1.5 * f1["lam_best"])]))
    say(f"    model at the fit: first crossing of its all-pair mean {cross_model:.0f} um ({cross_model / f1['lam_best']:.3f} lambda), maximum {rf[imax]:.0f} um ({rf[imax] / f1['lam_best']:.3f}), next minimum {rf[imin]:.0f} um ({rf[imin] / f1['lam_best']:.3f}); "
        f"data: crossing ~76 um, maximum of the 30 um bins at 105 um, minima at 285 um; same-phase lattice constant a = 2 lambda / sqrt(3) = {2 * f1['lam_best'] / np.sqrt(3):.0f} um")
    # robustness
    rob = {}
    say("  robustness of lambda (SEM x inflation; best lambda [Delta-chi2 = 3.84 interval]; g; pi):")
    for v in ("perfect", "gauss", "slice", "slice+"):
        row = []
        for sx in SX_LIST:
            f = fit_cube(cubes[(v, sx)], D["y"], D["err"] * infl_used, base)
            rob[f"{v}|sx{sx:.2f}"] = {k_: f[k_] for k_ in ("lam_best", "g_best", "pi_best", "chi2_min", "lam68", "lam95")}
            row.append(f"sx/lam {sx:.2f}: {f['lam_best']:.0f} [{f['lam95'][0]:.0f}-{f['lam95'][1]:.0f}] g {f['g_best']:.2f} pi {f['pi_best']:.2f}")
        say(f"    {v:8s} " + " | ".join(row))
    fb = fit_cube(cube0, D["y"], D["err"] * infl_used, base, align="baseline")
    rob["baseline_as_data|slice+|sx0.06"] = {k_: fb[k_] for k_ in ("lam_best", "g_best", "pi_best", "chi2_min", "lam68", "lam95")}
    cube_u = build_cube(kers["slice+"], P_uni, PRIM_SX)
    fu = fit_cube(cube_u, D["y"], D["err"] * infl_used, base)
    rob["uniform_410_field|slice+|sx0.06"] = {k_: fu[k_] for k_ in ("lam_best", "g_best", "pi_best", "chi2_min", "lam68", "lam95")}
    mask_err = np.where(D["r"] < 330, D["err"] * infl_used, 1e9)
    fm = fit_cube(cube0, D["y"], mask_err, base)
    rob["bins_below_330um|slice+|sx0.06"] = {k_: fm[k_] for k_ in ("lam_best", "g_best", "pi_best", "chi2_min", "lam68", "lam95")}
    for cvh in (0.15, 0.30):
        fh = fit_cube(het_cube(cube0, cvh), D["y"], D["err"] * infl_used, base)
        rob[f"lambda_heterogeneity_cv{cvh:.2f}|slice+|sx0.06"] = {k_: fh[k_] for k_ in ("lam_best", "g_best", "pi_best", "chi2_min", "lam68", "lam95")}
    say(f"    baseline as a data term: {fb['lam_best']:.0f} [{fb['lam95'][0]:.0f}-{fb['lam95'][1]:.0f}] g {fb['g_best']:.2f}; uniform 410 x 410 um pair density: {fu['lam_best']:.0f} [{fu['lam95'][0]:.0f}-{fu['lam95'][1]:.0f}]; "
        f"bins < 330 um only: {fm['lam_best']:.0f} [{fm['lam95'][0]:.0f}-{fm['lam95'][1]:.0f}]; lambda varying between modules (CV 0.15 / 0.30): "
        f"{rob['lambda_heterogeneity_cv0.15|slice+|sx0.06']['lam_best']:.0f} / {rob['lambda_heterogeneity_cv0.30|slice+|sx0.06']['lam_best']:.0f}")
    # Heys comparison
    try:
        hy = json.load(open(HEYS_JSON))["primary_result"]
        hyl, hy68, hy95, hyg = hy["lambda_um"], hy["interval68"], hy["interval95"], hy["g"]
    except Exception:
        hyl, hy68, hy95, hyg = 202.0, [188.0, 218.0], [176.0, 236.0], 0.22
    sg_g = 0.5 * (iv["scaled_68"][1] - iv["scaled_68"][0]); sg_h = 0.5 * (hy68[1] - hy68[0])
    zdiff = (f1["lam_best"] - hyl) / np.hypot(sg_g, sg_h)
    say(f"  COMPARISON: Gu 4G lambda {f1['lam_best']:.0f} um (g {f1['g_best']:.2f}) vs Heys 4B {hyl:.0f} um [68% {hy68[0]:.0f}-{hy68[1]:.0f}; 95% {hy95[0]:.0f}-{hy95[1]:.0f}] (g {hyg:.2f}); difference {f1['lam_best'] - hyl:+.0f} um = {zdiff:+.1f} combined SD "
        f"(Gu half-width with misfit {sg_g:.0f}, Heys {sg_h:.0f}); the estimate of micromap_model.py, {LAM_OLD:.0f} um, is {LAM_OLD / f1['lam_best']:.2f} x the fit")
    OUT["fit_A"] = dict(primary=dict(arm=f"slice+, sigma_x/lambda {PRIM_SX}, clustered pair density, scale-aligned to all-pair mean {base:.4f}",
                                     lambda_um=f1["lam_best"], g=f1["g_best"], pi=f1["pi_best"], chi2=f1["chi2_min"], dof=f1["dof"], error_scale=sc, intervals=iv,
                                     first_pass_lambda=lam0, same_phase_lattice_constant_um=2 * f1["lam_best"] / np.sqrt(3), model_crossing_um=cross_model,
                                     model_max_um=float(rf[imax]), model_next_min_um=float(rf[imin]), residuals_sigma=[float(v) for v in resid],
                                     delta_chi2_at=dict(old_312=dchi(LAM_OLD), heys_202=dchi(202.0), lam80=dchi(80.0), lam100=dchi(100.0), lam150=dchi(150.0), lam300=dchi(300.0))),
                        calibration=dict(coverage_dchi2_1=cal["coverage_dchi2_1"], coverage_dchi2_3p84=cal["coverage_dchi2_3p84"], t68=cal["t68"], t95=cal["t95"],
                                         lam_hat_p=cal["lam_hat_p"], lam_hat_mean=cal["lam_hat_mean"], lam_hat_sd=cal["lam_hat_sd"], n_replicates=int(len(R["mean"])),
                                         lam_hat=[float(v) for v in cal["lam_hat"]]),
                        replicates=dict(inflation=infl.tolist(), sem_model=sem_model.tolist(), sd_between=sd_between.tolist(), sem_gu=D["err"].tolist(), overall_mean=float(R["overall"].mean()),
                                        overall_sd=float(R["overall"].std()), npairs=float(R["npairs"].mean()), rms_kernel_vs_replicates=rms_kernel, rms_kernel_vs_replicates_scaled=rms_kernel_scaled, replicate_mean=rep_mean.tolist(),
                                        kernel_expected=Ek.tolist()),
                        robustness=rob, old_inference=dict(lambda_um=LAM_OLD, source="micromap_model.py: 120 um (blue box of Fig 4G) / Gu-statistic crossing 0.3851 lambda"),
                        heys=dict(lambda_um=hyl, interval68=hy68, interval95=hy95, g=hyg, z_difference=float(zdiff)),
                        data=dict(r_um=D["r"].tolist(), y=D["y"].tolist(), err=D["err"].tolist(), shuffle=D["shuffle"].tolist(), baseline=base),
                        profile=dict(lam=lam_g.tolist(), chi2=prof.tolist(), g=f1["g_profile"]), ridge={f"sx{sx:.2f}": dict(
                            lam=rob[f"slice+|sx{sx:.2f}"]["lam_best"], g=rob[f"slice+|sx{sx:.2f}"]["g_best"], pi=rob[f"slice+|sx{sx:.2f}"]["pi_best"], chi2=rob[f"slice+|sx{sx:.2f}"]["chi2_min"]) for sx in SX_LIST})
    FIG.update(rf=rf, yf=yf, scl=scl, f1=f1, lam_g=lam_g, prof=prof, sc=sc, iv=iv, cal=cal, Ek=Ek, rep_mean=rep_mean, sd_between=sd_between, hy=(hyl, hy68, hy95), cube0=cube0, base=base,
               infl_used=infl_used, kers=kers, P=P)
    return finish_main(OUT, FIG, D, kers, P, pl, s_extra, SX_LIST, PRIM_SX, rob, f1, Q, quick, suffix, T0, SEED)


def json_clean(o):
    """Recursively make a result tree strict-JSON safe (numpy scalars and arrays to python, NaN / inf to null)."""
    if isinstance(o, dict):
        return {str(k): json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return json_clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def finish_main(OUT, FIG, D, kers, P, pl, s_extra, SX_LIST, PRIM_SX, rob, f1, Q, quick, suffix, T0, SEED):
    """Part B (Gu's phase-cluster pipeline), part C (consistency), figure and json."""
    x4, y4 = D["s4j_x"], D["s4j_y"]
    small = x4 <= 0.6001
    s4j = dict(n=int(len(y4)), min=float(y4.min()), max=float(y4.max()), median=float(np.median(y4)), mean=float(y4.mean()), p25=float(np.percentile(y4, 25)), p75=float(np.percentile(y4, 75)),
               n_small=int(small.sum()), mean_small=float(y4[small].mean()), median_small=float(np.median(y4[small])), min_small=float(y4[small].min()), max_small=float(y4[small].max()),
               ols_slope=S4J_OLS_SLOPE, plotted_slope=S4J_PLOTTED_SLOPE, r2=0.4767, ratio_um_per_m_median=float(np.median(y4 / x4)), ratio_um_per_m_p10=float(np.percentile(y4 / x4, 10)),
               ratio_um_per_m_p90=float(np.percentile(y4 / x4, 90)),
               lam_if_lattice=dict(small_mean=float(y4[small].mean() * np.sqrt(3) / 2), median=float(np.median(y4) * np.sqrt(3) / 2), min=float(y4.min() * np.sqrt(3) / 2), max=float(y4.max() * np.sqrt(3) / 2),
                                   mean=float(y4.mean() * np.sqrt(3) / 2)))
    lx, ly = D["s4l_x"], D["s4l_y"]
    s4l_mean = float(np.trapezoid(lx * ly, lx) / np.trapezoid(ly, lx)); s4l_sd = float(np.sqrt(np.trapezoid((lx - s4l_mean) ** 2 * ly, lx) / np.trapezoid(ly, lx))); s4l_mode = float(lx[int(np.argmax(ly))])
    s4j.update(s4l_mean=s4l_mean, s4l_sd=s4l_sd, s4l_mode=s4l_mode)
    say("\nSECTION 5 (B): what Gu's phase-cluster pipeline returns on the model map")
    say(f"  Fig S4J (digitised, 29 modules): spacing 62.7-232.7 um, median {s4j['median']:.0f}, mean {s4j['mean']:.0f}, IQR {s4j['p25']:.0f}-{s4j['p75']:.0f}; modules with grid spacing <= 0.6 m (n = {s4j['n_small']}): mean {s4j['mean_small']:.0f}, "
        f"median {s4j['median_small']:.0f}, range {s4j['min_small']:.0f}-{s4j['max_small']:.0f}; OLS slope on grid spacing {S4J_OLS_SLOPE:.0f} um/m (r2 0.48), plotted line {S4J_PLOTTED_SLOPE:.0f} um/m; S/grid spacing median {s4j['ratio_um_per_m_median']:.0f} um/m "
        f"(10-90%: {s4j['ratio_um_per_m_p10']:.0f}-{s4j['ratio_um_per_m_p90']:.0f}); Fig S4L individual vertex distances: mean {s4l_mean:.0f}, SD {s4l_sd:.0f}, mode {s4l_mode:.0f} um")
    say(f"  read as the same-phase lattice constant a = 2 lambda / sqrt(3): lambda = {s4j['lam_if_lattice']['small_mean']:.0f} um (module 1, mean {s4j['mean_small']:.0f}), {s4j['lam_if_lattice']['median']:.0f} um (median of all), "
        f"range {s4j['lam_if_lattice']['min']:.0f}-{s4j['lam_if_lattice']['max']:.0f} um")
    ridge_sx = [0.0, 0.12, 0.18, 0.24]
    ridge = [(sx, rob[f"slice+|sx{sx:.2f}"]["pi_best"], rob[f"slice+|sx{sx:.2f}"]["lam_best"], rob[f"slice+|sx{sx:.2f}"]["g_best"]) for sx in ridge_sx]
    conds = [("perfect", "perfect", 0.0, 0.0), ("measurement-only", "slice+", 0.0, 0.0), ("strong map", "slice+", 0.06, 0.2)] + [(f"4G-fitted ridge sx/lam {sx:.2f}", "slice+", sx, pi) for sx, pi, _, _ in ridge]
    say("  conditions (map imperfection held fixed while lambda varies; pi = random-phase fraction, sigma_x/lambda = jitter): " + "; ".join(
        f"{n_}: sx/lam {sx_}, pi {pi_:.2f}" for n_, _, sx_, pi_ in conds))
    LAMB = [40, 60, 80, 100, 130, 160, 200, 250, 300]
    NMB = Q(40, 8)
    NMZ, NPERM = Q(32, 8), Q(16, 6)
    B, Bs = {}, {}
    t = time.time()
    for ci, (name, var, sx, pi) in enumerate(conds):
        rows = []
        for lam in LAMB:
            res = run_pipeline_condition(NMB, lam, sx * lam, pi, var, sigma_extra=s_extra, placement=pl, seed0=100000 + 1000 * ci + lam)
            s_ = summarise_S(res, lam)
            if name in ("perfect", "measurement-only"):
                s_["vertex"] = vertex_ratio_stats(res, lam)
            rows.append(s_)
        B[name] = rows
    for sx, pi, _, _ in [r for r in ridge if r[0] in (0.12, 0.24)] + [(0.06, 0.2, 0, 0)]:
        nm = "strong map" if (sx == 0.06 and pi == 0.2) else f"4G-fitted ridge sx/lam {sx:.2f}"
        rows = []
        for lam in LAMB:
            res = run_pipeline_condition(NMB, lam, sx * lam, pi, "slice+", sigma_extra=s_extra, placement=pl, opts=dict(smooth=1.0), seed0=200000 + lam)
            rows.append(summarise_S(res, lam))
        Bs[nm] = rows
    say(f"  ({time.time() - t:.0f} s)  spacing of phase clusters S (median [IQR], um) against lambda, {NMB} modules per cell of the table; 'ratio' = median S / a")
    hdr = "  lambda (um):                      " + "".join(f"{l:>14d}" for l in LAMB)
    say(hdr)
    say("  a = 2 lambda / sqrt(3) (um):      " + "".join(f"{2 * l / np.sqrt(3):>14.0f}" for l in LAMB))
    for name, rows in B.items():
        say(f"  {name:33s}" + "".join(f"{r['S_median']:>6.0f}[{r['S_p25']:.0f}-{r['S_p75']:.0f}]".rjust(14) for r in rows))
        say(f"  {'   ratio S/a':33s}" + "".join(f"{r['ratio_median']:>14.2f}" for r in rows))
    for name, rows in Bs.items():
        say(f"  {name + ', H smoothed 1 bin':33s}" + "".join(f"{r['S_median']:>6.0f}[{r['S_p25']:.0f}-{r['S_p75']:.0f}]".rjust(14) for r in rows))
    s4j_cv = float(np.std(y4, ddof=1) / np.mean(y4))
    say(f"  Fig S4L-like statistics (the six vertex distances of every module pooled): data mean {s4l_mean:.0f}, SD {s4l_sd:.0f} (CV {s4l_sd / s4l_mean:.2f}); S4J between-module CV {s4j_cv:.2f}.  Model (pooled mean / SD / CV; within-module CV; between-module CV):")
    for nm_, rows_ in (("measurement-only", B["measurement-only"]), ("4G-fitted ridge sx/lam 0.12", B[[n_ for n_ in B if "0.12" in n_][0]]), ("4G-fitted ridge sx/lam 0.12, H smoothed", Bs[[n_ for n_ in Bs if "0.12" in n_][0]])):
        sel_ = [r_ for r_ in rows_ if r_["lam"] in (100, 200)]
        say(f"     {nm_:42s}: " + "; ".join(f"lambda {r_['lam']:.0f}: {r_.get('vertex_pooled_mean', np.nan):.0f} / {r_.get('vertex_pooled_sd', np.nan):.0f} / {r_.get('vertex_pooled_cv', np.nan):.2f}; {r_.get('within_module_cv', np.nan):.2f}; {r_.get('between_module_cv', np.nan):.2f}" for r_ in sel_))
    say("     (the data's lattices are skewed in every module, which inflates the within-module spread relative to the model's regular lattice)")
    VCK = ("honeycomb_0p5_0p65", "row_spacing_0p8_0p93", "lattice_0p93_1p07", "above_1p07", "below_0p5", "between_0p65_0p8")
    vcls = {}
    for vname, var_ in (("perfect", "perfect"), ("measurement-only", "slice+")):
        vcls[vname] = {}
        for lam in (80, 100, 130):
            res = run_pipeline_condition(Q(60, 10), lam, 0.0, 0.0, var_, sigma_extra=s_extra, placement=pl, opts=dict(refine=True), seed0=250000 + lam)
            sv = vertex_ratio_stats(res, lam); sv["S_over_a_median"] = summarise_S(res, lam)["ratio_median"]
            vcls[vname][lam] = sv
    vp = np.mean([[vcls["perfect"][l][k] for k in VCK] for l in (80, 100, 130)], axis=0)
    vm = np.mean([[vcls["measurement-only"][l][k] for k in VCK] for l in (80, 100, 130)], axis=0)
    say(f"  where the six nearest maxima fall (distance / a, with sub-bin refinement of the peak positions so that the 10-25 um bin quantisation does not blur the classes; lambda 80, 100, 130 um): perfect map: second sublattice of the hexagonal lattice, a/sqrt(3) (0.5-0.65 a) {vp[0]:.3f}, row spacing lambda (0.8-0.93 a) {vp[1]:.3f}, "
        f"lattice constant (0.93-1.07 a) {vp[2]:.3f}, longer than 1.07 a {vp[3]:.3f}, below 0.5 a {vp[4]:.3f}, 0.65-0.8 a {vp[5]:.3f}; measurement-only: {vm[0]:.3f} / {vm[1]:.3f} / {vm[2]:.3f} / {vm[3]:.3f} / {vm[4]:.3f} / {vm[5]:.3f}; "
        f"median S/a {np.mean([vcls['perfect'][l]['S_over_a_median'] for l in (80, 100, 130)]):.3f} (perfect), {np.mean([vcls['measurement-only'][l]['S_over_a_median'] for l in (80, 100, 130)]):.3f} (measurement-only)")
    # mirror degeneracy test
    t = time.time()
    res_deg = run_pipeline_condition(NMB, 100, 0.0, 0.0, "slice+", sigma_extra=s_extra, placement=pl, theta=0.0, seed0=300000, n_perm=Q(12, 6))
    res_gen = run_pipeline_condition(NMB, 100, 0.0, 0.0, "slice+", sigma_extra=s_extra, placement=pl, theta=np.deg2rad(15.0), seed0=300000, n_perm=Q(12, 6))
    sd_, sg_ = summarise_S(res_deg, 100), summarise_S(res_gen, 100)
    say(f"  mirror-degenerate slices (every module's track along a lattice mirror axis), lambda 100 um (a = 115): S median {sd_['S_median']:.0f} [IQR {sd_['S_p25']:.0f}-{sd_['S_p75']:.0f}], z {sd_.get('z_mean', np.nan):.2f}; "
        f"generic angle (15 deg): S median {sg_['S_median']:.0f} [IQR {sg_['S_p25']:.0f}-{sg_['S_p75']:.0f}], z {sg_.get('z_mean', np.nan):.2f}  ({time.time() - t:.0f} s)")
    # detection power
    t = time.time()
    ZL = [70, 100, 150, 218]
    zcond = [c for c in conds if c[0] in ("perfect", "measurement-only", "strong map") or "0.00" in c[0] or "0.12" in c[0] or "0.24" in c[0]]
    Z = {}
    for ci, (name, var, sx, pi) in enumerate(zcond):
        Z[name] = []
        for lam in ZL:
            res = run_pipeline_condition(NMZ, lam, sx * lam, pi, var, sigma_extra=s_extra, placement=pl, n_perm=NPERM, seed0=400000 + 1000 * ci + lam)
            Z[name].append(summarise_S(res, lam))
    say(f"  lattice detection: grid score of real against {NPERM} phase permutations (Gu: 200), {NMZ} modules, z (mean) and fraction of modules above the 95th / 60th percentile of their shuffles ({time.time() - t:.0f} s)")
    say("  lambda (um):                      " + "".join(f"{l:>20d}" for l in ZL))
    for name, rows in Z.items():
        say(f"  {name:33s}" + "".join(f"{r.get('z_mean', np.nan):>7.2f} ({r.get('frac_pct_ge95', np.nan):.2f}/{r.get('frac_pct_ge60', np.nan):.2f})".rjust(20) for r in rows))
    say("  Gu (read by eye from Fig 5E / S4F): normalised grid scores of the 29 modules average about +1.5 to +2 SD above their shuffles, all 29 above the 60th percentile (S4F), p = 1.8e-11")
    # detection power against the number of cells in a module (Gu's modules have 14 to about 60 cells; mean 26)
    t = time.time()
    r1c = [c for c in conds if "0.12" in c[0]][0]
    PW = {}
    for nm_, lam_, sx_, pi_, var_ in (("measurement-only", 100, 0.0, 0.0, "slice+"), ("measurement-only", 218, 0.0, 0.0, "slice+"), ("4G-fitted ridge sx/lam 0.12", 100, r1c[2], r1c[3], "slice+"), ("4G-fitted ridge sx/lam 0.12", 218, r1c[2], r1c[3], "slice+")):
        for n_ in (26, 60, 120):
            res = run_pipeline_condition(NMZ, lam_, sx_ * lam_, pi_, var_, sigma_extra=s_extra, n_cells=n_, placement=pl, n_perm=NPERM, seed0=450000 + 7 * lam_ + n_)
            s_ = summarise_S(res, lam_)
            PW[f"{nm_}|lam{lam_}|n{n_}"] = dict(z_mean=s_.get("z_mean", np.nan), frac_pct_ge95=s_.get("frac_pct_ge95", np.nan), frac_pct_ge60=s_.get("frac_pct_ge60", np.nan), S_median=s_["S_median"], a=s_["a_lattice"])
    say(f"  detection power against cells per module (z; fraction above the 95th percentile of shuffles; median S), {NMZ} modules ({time.time() - t:.0f} s):")
    for k_, v in PW.items():
        say(f"     {k_:48s}: z {v['z_mean']:5.2f}, above 95th {v['frac_pct_ge95']:.2f}, S median {v['S_median']:.0f} (a = {v['a']:.0f})")
    # legacy implementation
    t = time.time()
    leg = {}
    for name, var, sx, pi in [c for c in conds if c[0] in ("measurement-only",) or "0.12" in c[0]]:
        leg[name] = run_legacy(Q(24, 6), 100, sx * 100, pi, var, s_extra, 26, NPERM, pl, seed0=500000)
    say(f"  legacy micromap_model.phase_cluster_grid_score (a in {{10, 20}}, b = 15, no ellipse correction) at lambda 100 um, 26 cells: " + "; ".join(
        f"{n_}: z {v['z_mean']:.2f}, above 95th {v['frac_pct_ge95']:.2f}, above 60th {v['frac_pct_ge60']:.2f}" for n_, v in leg.items()) + f"  ({time.time() - t:.0f} s)")
    # implementation variants
    VARS = [("default (Pearson AC, 3 x 3 maxima, no smoothing)", {}), ("mean-subtracted FFT AC (micromap)", dict(ac_mode="raw")), ("5 x 5 maxima", dict(peak_size=5)), ("H smoothed 1 bin", dict(smooth=1.0)),
            ("H smoothed 1.5 bins + 5 x 5 maxima", dict(smooth=1.5, peak_size=5)), ("no ellipse correction", dict(ellipse=False)), ("b in {20, 25} only", dict(b_list=(20, 25)))]
    IMPL = {}
    t = time.time()
    r1 = [c for c in conds if "0.12" in c[0]][0]
    for lab, o in VARS:
        a_ = summarise_S(run_pipeline_condition(NMB, 218, r1[2] * 218, r1[3], "slice+", sigma_extra=s_extra, placement=pl, opts=o, seed0=600000), 218)
        b_ = summarise_S(run_pipeline_condition(NMB, 100, 0.0, 0.0, "slice+", sigma_extra=s_extra, placement=pl, opts=o, seed0=610000), 100)
        IMPL[lab] = dict(ridge_lam218=dict(S_median=a_["S_median"], S_p25=a_["S_p25"], S_p75=a_["S_p75"], a=a_["a_lattice"]), measurement_only_lam100=dict(S_median=b_["S_median"], S_p25=b_["S_p25"], S_p75=b_["S_p75"], a=b_["a_lattice"]))
    say(f"  implementation variants ({time.time() - t:.0f} s): S median [IQR] at (4G-fitted ridge sx/lam 0.12, lambda 218, a = 252) | (measurement-only, lambda 100, a = 115)")
    for lab, v in IMPL.items():
        say(f"     {lab:50s}: {v['ridge_lam218']['S_median']:4.0f} [{v['ridge_lam218']['S_p25']:.0f}-{v['ridge_lam218']['S_p75']:.0f}] | {v['measurement_only_lam100']['S_median']:4.0f} [{v['measurement_only_lam100']['S_p25']:.0f}-{v['measurement_only_lam100']['S_p75']:.0f}]")
    # number of cells and module spacing
    t = time.time()
    NC = {}
    for n_cells in (14, 26, 50, 100):
        NC[n_cells] = summarise_S(run_pipeline_condition(NMB, 218, r1[2] * 218, r1[3], "slice+", sigma_extra=s_extra, n_cells=n_cells, placement=pl, seed0=620000), 218)
    say("  floor against the number of cells per module (4G-fitted ridge sx/lam 0.12, lambda 218): " + "; ".join(f"{k}: S {v['S_median']:.0f} [{v['S_p25']:.0f}-{v['S_p75']:.0f}]" for k, v in NC.items()) + f"  ({time.time() - t:.0f} s)")
    # slope of S on grid spacing
    t = time.time()
    NSL = Q(40, 3)
    SL = {}
    SL["lattice regime: measurement-only, lambda 100"] = run_slope_test(NSL, 100.0, 0.0, 0.0, "slice+", s_extra, None, pl, seed0=700000)
    SL["floor regime: 4G-fitted ridge sx/lam 0.12, lambda 218"] = run_slope_test(NSL, 218.0, r1[2] * 218.0, r1[3], "slice+", s_extra, None, pl, seed0=710000)
    SL["floor regime, H smoothed 1 bin"] = run_slope_test(NSL, 218.0, r1[2] * 218.0, r1[3], "slice+", s_extra, dict(smooth=1.0), pl, seed0=720000)
    SL["sheet-set lambda 218, measurement-only (a = 252)"] = run_slope_test(NSL, 218.0, 0.0, 0.0, "slice+", s_extra, None, pl, seed0=730000)
    say(f"  slope of S on module grid spacing for the 29 modules of S4J at ONE lambda for all modules (sheet-set), {NSL} simulated datasets; data: OLS {S4J_OLS_SLOPE:.0f} um/m (r2 0.48), plotted {S4J_PLOTTED_SLOPE:.0f} um/m ({time.time() - t:.0f} s)")
    for k, v in SL.items():
        say(f"     {k:55s}: slope {v['slope_mean']:+6.1f} +/- {v['slope_sd']:.1f} um/m (r2 {v['r2_mean']:.2f}); fraction of datasets with slope >= {S4J_OLS_SLOPE:.0f}: {v['frac_slope_ge_ols']:.3f}; data is {(S4J_OLS_SLOPE - v['slope_mean']) / max(v['slope_sd'], 1e-9):+.1f} SD from the model mean")
    say(f"  for a lambda that scales with grid spacing the slope would be a_per_m = 1.155 x (lambda per m of grid spacing): the plotted slope {S4J_PLOTTED_SLOPE:.0f} um/m = lambda of {S4J_PLOTTED_SLOPE * np.sqrt(3) / 2:.0f} um per m of grid spacing "
        f"(66 um at 0.5 m, 225 um at 1.7 m); the 4G fit {OUT['fit_A']['primary']['lambda_um']:.0f} um would sit at a grid spacing of {OUT['fit_A']['primary']['lambda_um'] / (S4J_PLOTTED_SLOPE * np.sqrt(3) / 2):.2f} m, module 1 has 0.5-0.7 m")
    # inversion of S4J to lambda in each condition
    inv = {}
    for name, rows in list(B.items()) + [(k_ + ", H smoothed", v_) for k_, v_ in Bs.items()]:
        lam_ = [r["lam"] for r in rows]; med = [r["S_median"] for r in rows]
        hi_ = [m_ for l_, m_ in zip(lam_, med) if l_ >= 80]
        flat = bool((max(hi_) - min(hi_)) < 0.6 * np.median(hi_))
        inv[name] = dict(lam_for_S92=lam_at_target(lam_, med, s4j["mean_small"]), lam_for_S116=lam_at_target(lam_, med, s4j["median"]), flat_for_lambda_ge_80=flat,
                         S_range=[float(min(med)), float(max(med))], S_median_over_lambda_80_300=float(np.median(hi_)))
    say("  lambda at which the median S equals S4J's module-1 mean (%.0f um) / overall median (%.0f um), by condition (nan = never reached for lambda 40-300 um; 'flat' = median S varies by less than 60%% over lambda 80-300 um, i.e. S does not depend on lambda and no lambda is implied):" % (s4j["mean_small"], s4j["median"]))
    for k_, v in inv.items():
        say(f"     {k_:55s}: " + ("flat, no lambda implied" if v["flat_for_lambda_ge_80"] else f"{v['lam_for_S92']:6.0f} / {v['lam_for_S116']:6.0f}") +
            f"   (median S over the lambda grid {v['S_range'][0]:.0f}-{v['S_range'][1]:.0f}; median for lambda >= 80: {v['S_median_over_lambda_80_300']:.0f})")
    # whole-distribution comparison of S4J (29 modules) with the model's S at one lambda (two-sample Kolmogorov-Smirnov)
    from scipy.stats import ks_2samp
    KS = {}
    for name, rows in list(B.items()) + [(k_ + ", H smoothed", v_) for k_, v_ in Bs.items()]:
        pv = [float(ks_2samp(np.array(r["S_all"]), y4).pvalue) if len(r["S_all"]) > 5 else float("nan") for r in rows]
        j = int(np.nanargmax(pv))
        KS[name] = dict(p_by_lambda=pv, best_lambda=rows[j]["lam"], best_p=pv[j], p_at_200=pv[[r["lam"] for r in rows].index(200)])
    say("  two-sample KS test of the 29 S4J spacings against the model's S (40 modules) at ONE lambda: best-matching lambda (p) and p at lambda 200 um:")
    for k_, v in KS.items():
        say(f"     {k_:55s}: best lambda {v['best_lambda']:4.0f} um (p = {v['best_p']:.3f}); p at 200 um = {v['p_at_200']:.3f}")
    OUT["pipeline_B"] = dict(lambda_grid=LAMB, conditions={n_: dict(variant=v_, sigma_x_over_lambda=sx_, pi=pi_) for n_, v_, sx_, pi_ in conds}, S_table=B, S_table_smoothed=Bs, detection=Z, detection_lambda=ZL,
                             n_modules=NMB, n_perm=NPERM, legacy=leg, implementation_variants=IMPL, floor_vs_cells=NC, slope_tests={k_: {kk: vv for kk, vv in v_.items() if kk not in ("slopes",)} for k_, v_ in SL.items()},
                             inversion=inv, vertex_classes=dict(perfect=vp.tolist(), measurement_only=vm.tolist(), order=list(VCK), by_lambda={k: {str(l): v for l, v in d.items()} for k, d in vcls.items()}),
                             mirror_degenerate=dict(degenerate=sd_, generic=sg_), S4J=s4j, detection_vs_cells=PW, ks_vs_S4J=KS)
    FIG.update(B=B, Bs=Bs, Z=Z, SL=SL, s4j=s4j, LAMB=LAMB, ZL=ZL, conds=conds, ridge=ridge)

    # ------------------------------------------------------------------------------------------
    # 6. (C) consistency
    # ------------------------------------------------------------------------------------------
    A = OUT["fit_A"]["primary"]
    Hy = OUT["fit_A"]["heys"]
    sc = A["error_scale"]
    ratio_rows = lambda nm, lo, hi: [B[nm][i]["ratio_median"] for i, l in enumerate(LAMB) if lo <= l <= hi]
    lat_ratio = float(np.mean(ratio_rows("measurement-only", 60, 130))); lat_ratio_perfect = float(np.mean(ratio_rows("perfect", 60, 130)))
    win_ratio = float(np.mean(ratio_rows("measurement-only", 200, 250) + ratio_rows("perfect", 200, 250)))
    ridge_names = [n_ for n_ in B if n_.startswith("4G-fitted")]
    floor_def = float(np.median([r["S_median"] for n_ in ridge_names for r in B[n_] if r["lam"] >= 80]))
    floor_def_range = [float(np.percentile([r["S_median"] for n_ in ridge_names for r in B[n_] if r["lam"] >= 80], q)) for q in (5, 95)]
    floor_sm = float(np.median([r["S_median"] for n_, rows in Bs.items() if n_.startswith("4G-fitted") for r in rows if r["lam"] >= 80]))
    zget = lambda nm, i: Z[nm][i].get("z_mean", np.nan)
    z_perfect100 = zget("perfect", 1); z_meas100 = zget("measurement-only", 1); z_meas218 = zget("measurement-only", 3); z_strong = zget("strong map", 1)
    r1n = [n_ for n_ in Z if "0.12" in n_][0]
    z_r1 = zget(r1n, 1); z_r1_218 = zget(r1n, 3)
    slopeL = SL["lattice regime: measurement-only, lambda 100"]; slopeF = SL["floor regime: 4G-fitted ridge sx/lam 0.12, lambda 218"]; slopeS = SL["floor regime, H smoothed 1 bin"]
    sg = lambda v, lo, hi: float(np.median(np.array(v["S_all"])[(np.array(v["X_all"]) >= lo) & (np.array(v["X_all"]) <= hi)] / np.array(v["X_all"])[(np.array(v["X_all"]) >= lo) & (np.array(v["X_all"]) <= hi)]))
    ratio_model = {k_: dict(low=sg(v, 0.49, 0.71), high=sg(v, 1.0, 1.75)) for k_, v in SL.items()}
    dsm = np.array(D["s4j_x"]); dsy = np.array(D["s4j_y"])
    ratio_data = dict(low=float(np.median(dsy[dsm <= 0.71] / dsm[dsm <= 0.71])), high=float(np.median(dsy[dsm >= 1.0] / dsm[dsm >= 1.0])))
    say(f"  S4J / module grid spacing (um per m): data median {ratio_data['low']:.0f} at 0.5-0.7 m and {ratio_data['high']:.0f} at >= 1.0 m (about constant, which is what S proportional to grid spacing means); model with one sheet-set lambda (the ratio falls with spacing because S does not rise): " +
        "; ".join(f"{k_.split(': ')[-1]}: {v['low']:.0f} at 0.5-0.7 m, {v['high']:.0f} at >= 1.0 m" for k_, v in ratio_model.items()))
    f_beyond = OUT["placement"]["top"][0]["frac_pairs_beyond_250"] if OUT["placement"]["top"] else float("nan")
    lam_lat = (s4j["lam_if_lattice"]["small_mean"], s4j["lam_if_lattice"]["median"])
    answers = dict(
        A_lambda=dict(lambda_um=A["lambda_um"], g=A["g"], pi=A["pi"], model_only_68=A["intervals"]["calibrated_68"], model_only_95=A["intervals"]["calibrated_95"], with_misfit_68=A["intervals"]["scaled_calibrated_68"],
                      with_misfit_95=A["intervals"]["scaled_calibrated_95"], old_inference=LAM_OLD, heys=Hy["lambda_um"], heys_interval95=Hy["interval95"], same_phase_lattice_constant_um=A["same_phase_lattice_constant_um"]),
        B_pipeline=dict(lattice_regime_ratio_S_over_a=lat_ratio, perfect_ratio=lat_ratio_perfect, finite_window_ratio_lambda_200_250=win_ratio, floor_default_um=floor_def, floor_default_range_um=floor_def_range, floor_smoothed_um=floor_sm,
                        s4j_lambda_if_lattice=list(lam_lat), z_perfect_lam100=float(z_perfect100), z_measurement_only_lam100=float(z_meas100), z_measurement_only_lam218=float(z_meas218), z_strong_lam100=float(z_strong),
                        z_fitted_ridge_lam100=float(z_r1), z_fitted_ridge_lam218=float(z_r1_218), slope_model_lattice=[slopeL["slope_mean"], slopeL["slope_sd"]], slope_model_floor=[slopeF["slope_mean"], slopeF["slope_sd"]],
                        slope_model_floor_smoothed=[slopeS["slope_mean"], slopeS["slope_sd"]], slope_data=[S4J_OLS_SLOPE, S4J_PLOTTED_SLOPE], ratio_S_over_grid_spacing_data=ratio_data, ratio_S_over_grid_spacing_model=ratio_model))
    dl = abs(A["lambda_um"] - Hy["lambda_um"])
    st_rows = B["strong map"]; i_smax = int(np.argmax([r["S_median"] for r in st_rows]))
    lam_fine = np.arange(40.0, 301.0); s_fine = np.interp(lam_fine, [r["lam"] for r in st_rows], [r["S_median"] for r in st_rows])
    in_band = (s_fine >= 0.9 * s4j["mean_small"]) & (s_fine <= 1.1 * s4j["median"]) & (lam_fine <= 200)
    band = (float(lam_fine[in_band].min()), float(lam_fine[in_band].max())) if in_band.any() else (float("nan"), float("nan"))
    strong_txt = ", ".join(f"{r['lam']:.0f}: {r['ratio_median']:.2f}" for r in st_rows if r["lam"] in (80, 100, 130, 160, 200, 250))
    lam_impl = [lam_lat[0] / lat_ratio, lam_lat[1] / lat_ratio]
    mech = dict(slice_estimation=(lat_ratio_perfect, lat_ratio), mirror=(sd_["S_median"], sg_["S_median"]), honeycomb=(float(vp[0]), float(vm[0])))
    pts = [
        f"(1) Gu 4G (lambda {A['lambda_um']:.0f} um, g {A['g']:.2f}) and Heys 4B (lambda {Hy['lambda_um']:.0f} um, g {Hy['g']:.2f}) are mutually consistent under the model: both describe a weak map (about 20% of pairs behave as "
        f"map-consistent) with same-phase lattice constant a = {A['same_phase_lattice_constant_um']:.0f} um; the difference ({dl:.0f} um) is {abs(Hy['z_difference']):.1f} combined SD; the micromap_model.py estimate of {LAM_OLD:.0f} um is rejected "
        f"(delta-chi2 {A['delta_chi2_at']['old_312']:.0f}, {A['delta_chi2_at']['old_312'] / sc ** 2:.0f} with the misfit absorbed).",
        f"(2) Fig S4J at face value (S = a) gives lambda = {lam_lat[0]:.0f} (module 1) to {lam_lat[1]:.0f} um (median of all), {A['lambda_um'] / lam_lat[1]:.1f}-{A['lambda_um'] / lam_lat[0]:.1f} times smaller than the 4G fit "
        f"({lam_impl[0]:.0f}-{lam_impl[1]:.0f} um after the pipeline's own S/a = {lat_ratio:.2f}); for the 4G curve delta-chi2 is {A['delta_chi2_at']['lam80']:.0f} / {A['delta_chi2_at']['lam100']:.0f} at 80 / 100 um "
        f"({A['delta_chi2_at']['lam80'] / sc ** 2:.0f} / {A['delta_chi2_at']['lam100'] / sc ** 2:.0f} with the misfit absorbed).  The same module-1 cells cannot have a = 92-116 um: their phase distance would return to a minimum near a, "
        f"but Fig 4G rises monotonically to 105-135 um.",
        f"(3) The pipeline does NOT shorten the spacing when it finds a lattice.  Mechanisms tested: pairs similar only after slice estimation: median S/a {mech['slice_estimation'][0]:.2f} (exact phases) against {mech['slice_estimation'][1]:.2f} (slice estimate), "
        f"lambda 60-130 um; mirror-related phases: every module's track along a mirror axis ({100 * OUT['measurement_model']['angle_table'][0]['frac_gross_gt0p2']:.0f}% of cells flipped) gives S {mech['mirror'][0]:.0f} against {mech['mirror'][1]:.0f} um at a = 115 (z falls, S does not); honeycomb second sublattice (a/sqrt(3)): "
        f"{100 * mech['honeycomb'][0]:.1f}% / {100 * mech['honeycomb'][1]:.1f}% of the six maxima (perfect / slice estimate).  The only shortening is the finite module window: S/a = {win_ratio:.2f} at lambda 200-250 um.",
        f"(4) For a degraded map S falls below a progressively: 'strong' map (sigma_x 0.06 lambda, pi 0.2) S/a at lambda {strong_txt}; S rises with lambda to a maximum of {st_rows[i_smax]['S_median']:.0f} um at lambda "
        f"{st_rows[i_smax]['lam']:.0f} um and collapses to the floor beyond lambda 200 um, so S within 10% of S4J's {s4j['mean_small']:.0f}-{s4j['median']:.0f} um is reached for lambda {band[0]:.0f}-{band[1]:.0f} um (not {A['lambda_um']:.0f} um) if the map is that good, and S(lambda) is not invertible.",
        f"(5) At the 4G/Heys amplitude (pi 0.45, sigma_x 0.12 lambda; the whole ridge behaves alike) the grid-score z is {z_r1:.2f} (lambda 100) and {z_r1_218:.2f} (lambda 218), against {z_perfect100:.2f} for a perfect map (Gu: about +1.5 to +2, "
        f"all 29 modules above the 60th percentile of shuffles) and {z_strong:.2f} for the 'strong' map; S is then a floor of {floor_def:.0f} um (default implementation; 5-95% of the medians {floor_def_range[0]:.0f}-{floor_def_range[1]:.0f}) to "
        f"{floor_sm:.0f} um (H smoothed by one bin) that does not depend on lambda and brackets S4J's {s4j['mean_small']:.0f}-{s4j['median']:.0f} um.  At lambda {A['lambda_um']:.0f} um (a = {A['same_phase_lattice_constant_um']:.0f} um) even a perfect map gives "
        f"z {z_meas218:.2f}: only {100 * f_beyond:.0f}% of a module's pairs are further apart than 250 um, so the first shell of the lattice lies outside the cells' extent.",
        f"(6) S4J rises with grid spacing (OLS {S4J_OLS_SLOPE:.0f} um/m, r2 0.48); with one sheet-set lambda the model predicts {slopeL['slope_mean']:+.0f} +/- {slopeL['slope_sd']:.0f} um/m (lattice regime) or {slopeF['slope_mean']:+.0f} +/- {slopeF['slope_sd']:.0f} / "
        f"{slopeS['slope_mean']:+.0f} +/- {slopeS['slope_sd']:.0f} um/m (floor regime, default / smoothed): the data are {(S4J_OLS_SLOPE - slopeF['slope_mean']) / max(slopeF['slope_sd'], 1e-9):.1f} / "
        f"{(S4J_OLS_SLOPE - slopeS['slope_mean']) / max(slopeS['slope_sd'], 1e-9):.1f} SD above it.  A lambda proportional to grid spacing ({S4J_PLOTTED_SLOPE * np.sqrt(3) / 2:.0f} um per m) would put the 4G fit "
        f"(lambda {A['lambda_um']:.0f} um) at a grid spacing of {A['lambda_um'] / (S4J_PLOTTED_SLOPE * np.sqrt(3) / 2):.1f} m, not module 1 (0.5-0.7 m).",
        f"VERDICT: NOT mutually consistent.  Gu 4G and Heys 4B agree (lambda {A['lambda_um']:.0f} / {Hy['lambda_um']:.0f} um, same weak amplitude).  S4J cannot be reconciled with them by a pipeline bias: either S4J measures a (then the map is "
        f"strong, lambda is about {lam_impl[0]:.0f}-{lam_impl[1]:.0f} um and the long-range recovery of Fig 4G and Heys would be wrong) or it is a floor (then it says nothing about lambda, but Gu's significant lattices, z about {z_strong:.1f}-{z_perfect100:.1f} here, are "
        f"not reproduced at the fitted amplitude, z about {z_r1:.1f}, and its rise with grid spacing is not reproduced by one lambda).  The assumption that breaks is that ONE regular single-wavelength lattice with i.i.d. jitter / random-phase imperfection "
        f"and one lambda for all modules generates the distance curves (Fig 4G, Heys) and the phase-cluster lattice (S4J) together.",
    ]
    answers["C_verdict_points"] = pts
    answers["C_verdict"] = "  ".join(pts)
    answers["B_pipeline"]["lambda_implied_by_S4J_if_lattice"] = lam_impl
    OUT["answers"] = answers
    say("\n" + "=" * 110)
    say("SUMMARY")
    say("=" * 110)
    say(f"(A) lambda = {A['lambda_um']:.0f} um from Fig 4G (g {A['g']:.2f}, pi {A['pi']:.2f}; slice+, sigma_x/lambda 0.06; same-phase lattice constant {A['same_phase_lattice_constant_um']:.0f} um): "
        f"model-only calibrated 68% {A['intervals']['calibrated_68']}, 95% {A['intervals']['calibrated_95']}; with the misfit absorbed (errors x {sc:.2f}) 68% {A['intervals']['scaled_calibrated_68']}, 95% {A['intervals']['scaled_calibrated_95']}; "
        f"Heys {Hy['lambda_um']:.0f} um [95% {Hy['interval95'][0]:.0f}-{Hy['interval95'][1]:.0f}]; micromap_model.py estimate {LAM_OLD:.0f} um rejected")
    for ptxt in pts:
        say(("(B/C) " if not ptxt.startswith("VERDICT") else "(C) ") + ptxt)
    OUT["meta"]["runtime_s"] = time.time() - T0
    try:
        make_figure(OUT, FIG, D, OUT_PNG.replace(".png", suffix + ".png"))
        say("  figure written")
    except Exception as e:
        import traceback; traceback.print_exc()
        say("  figure failed:", repr(e))
    with open(OUT_JSON.replace(".json", suffix + ".json"), "w") as fh:
        json.dump(json_clean(OUT), fh, indent=1)
    say(f"\nDONE in {(time.time() - T0) / 60:.1f} min; wrote gu_forward{suffix}.json/.png/.log")
    close_pool()
    return OUT


# ---------------------------------------------------------------------------------------------
# 9. Figure
# ---------------------------------------------------------------------------------------------
def make_figure(OUT, FIG, D, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    BL, OR, GR, RD, PU, GN, GY = "#1f5fa8", "#d9730d", "#2e8b57", "#c0392b", "#6a3d9a", "#2e8b57", "#6b6b6b"
    fig, ax = plt.subplots(2, 3, figsize=(18, 10.6))
    A = OUT["fit_A"]["primary"]
    f1, base, kers, P = FIG["f1"], FIG["base"], FIG["kers"], FIG["P"]
    # (a) Fig 4G ------------------------------------------------------------------------------------
    a = ax[0, 0]
    a.errorbar(D["r"], D["y"], yerr=D["err"], fmt="o", c="k", ms=4, lw=1, capsize=2, label="Gu Fig 4G, module 1 (digitised, SEM)")
    a.plot(D["r"], D["shuffle"], "-", c="#bbbbbb", lw=1.5, label=f"Gu shuffled mean (all-pair mean {base:.3f})")
    cube0 = FIG["cube0"]
    for lam_, col, ls in ((f1["lam_best"], BL, "-"), (150.0, GN, "--"), (80.0, PU, "--"), (LAM_OLD, RD, "--")):
        il = int(np.argmin(abs(cube0["lam"] - lam_)))
        pred = cube0["E"][il] * (base / cube0["ball"][il])[:, None]
        chi = (((D["y"] - pred) / (D["err"] * FIG["infl_used"])) ** 2).sum(axis=1); jg = int(chi.argmin())
        g_ = cube0["g"][jg]
        rr_, yy_ = fine_curve(kers["slice+"], P, cube0["lam"][il], PRIM_SX_FIG, 1 - np.sqrt(g_), scale=base / cube0["ball"][il, jg])
        a.plot(rr_, yy_, c=col, ls=ls, lw=2.0 if lam_ == f1["lam_best"] else 1.3,
               label=f"model lambda {cube0['lam'][il]:.0f} um (g {g_:.2f}, chi2 {chi[jg]:.0f})" + ("  [best fit]" if lam_ == f1["lam_best"] else ("  [micromap_model.py estimate]" if lam_ == LAM_OLD else "")))
    a.set_xlim(0, 500); a.set_ylim(0.25, 0.475)
    a.set_xlabel("physical distance (um)"); a.set_ylabel("mean phase distance (unit-rhombus units)")
    a.set_title(f"(A) Fig 4G and the forward model: lambda = {f1['lam_best']:.0f} um", fontsize=10)
    a.legend(fontsize=7, loc="upper right", ncol=1)
    # (b) chi2 profile ----------------------------------------------------------------------------------
    b = ax[0, 1]
    lam_g, prof, sc = FIG["lam_g"], FIG["prof"], FIG["sc"]
    b.plot(lam_g, prof - prof.min(), c=BL, lw=2, label="SEM x between-dataset inflation")
    b.plot(lam_g, (prof - prof.min()) / sc ** 2, c=OR, lw=2, label=f"misfit absorbed (errors x {sc:.2f})")
    b.axhline(1, c="#999999", ls=":", lw=0.8); b.axhline(3.84, c="#999999", ls=":", lw=0.8)
    iv = A["intervals"]
    b.axvspan(*iv["calibrated_95"], color=BL, alpha=0.12, label=f"calibrated 95% (model only): {iv['calibrated_95'][0]:.0f}-{iv['calibrated_95'][1]:.0f} um")
    b.axvspan(*iv["scaled_calibrated_95"], color=OR, alpha=0.10, label=f"calibrated 95% (misfit absorbed): {iv['scaled_calibrated_95'][0]:.0f}-{iv['scaled_calibrated_95'][1]:.0f} um")
    hyl, hy68, hy95 = FIG["hy"]
    b.plot(hy95, [7.4, 7.4], c=GN, lw=4, solid_capstyle="butt"); b.plot([hyl], [7.4], "v", c=GN, ms=7)
    b.text(hy95[1] + 4, 7.3, f"Heys (heys_forward): {hyl:.0f} um\n95% {hy95[0]:.0f}-{hy95[1]:.0f}", color=GN, fontsize=8, va="center")
    b.axvline(LAM_OLD, c=RD, ls="--"); b.text(LAM_OLD - 4, 4.5, f"micromap_model.py\nestimate\n{LAM_OLD:.0f} um\n(120 um box)", color=RD, fontsize=8, ha="right")
    b.axvspan(80, 100, color=PU, alpha=0.15); b.text(52, 5.5, "S4J read as a:\nlambda 80-100 um", color=PU, fontsize=8)
    b.set_xlim(50, 360); b.set_ylim(0, 8.2)
    b.set_xlabel("lambda (um)"); b.set_ylabel("profile chi2 - minimum")
    b.set_title("(A) lambda profile (amplitude profiled out); replicate-calibrated intervals", fontsize=10); b.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    # (c) S vs lambda -------------------------------------------------------------------------------------
    c = ax[0, 2]
    LAMB = FIG["LAMB"]; s4j = FIG["s4j"]
    c.axhspan(s4j["p25"], s4j["p75"], color="#cccccc", alpha=0.5, label=f"Fig S4J: IQR {s4j['p25']:.0f}-{s4j['p75']:.0f}, median {s4j['median']:.0f} um (29 modules)")
    c.axhline(s4j["mean_small"], c="k", ls="--", lw=1, label=f"S4J modules <= 0.6 m: mean {s4j['mean_small']:.0f} um")
    c.plot(LAMB, [2 * l / np.sqrt(3) for l in LAMB], ":", c="k", lw=1.2, label="S = a = 2 lambda / sqrt(3)")
    styles = {"perfect": ("perfect map", GY, "-"), "measurement-only": ("map perfect, 1-D-slice estimate", BL, "-"), "strong map": ("sigma_x 0.06 lambda, pi 0.2", GN, "-")}
    for k_, (lab, col, ls) in styles.items():
        rows = FIG["B"][k_]
        c.plot(LAMB, [r["S_median"] for r in rows], ls, c=col, lw=1.8, label=lab)
        if k_ == "measurement-only":
            c.fill_between(LAMB, [r["S_p25"] for r in rows], [r["S_p75"] for r in rows], color=col, alpha=0.15)
    rk = [k_ for k_ in FIG["B"] if "0.12" in k_][0]
    rows = FIG["B"][rk]
    c.plot(LAMB, [r["S_median"] for r in rows], "-", c=OR, lw=2.2, label="4G/Heys-fitted amplitude (sigma_x 0.12 lambda, pi 0.46)")
    c.fill_between(LAMB, [r["S_p25"] for r in rows], [r["S_p75"] for r in rows], color=OR, alpha=0.15)
    rows = FIG["Bs"][rk]
    c.plot(LAMB, [r["S_median"] for r in rows], "--", c=PU, lw=2.0, label="same, H smoothed by 1 bin (floor rises)")
    c.axvline(f1["lam_best"], c=BL, lw=1, ls="-."); c.axvline(hyl, c=GN, lw=1, ls="-.")
    c.text(f1["lam_best"] + 3, 310, "Gu 4G", color=BL, fontsize=8); c.text(hyl - 3, 310, "Heys", color=GN, fontsize=8, ha="right")
    c.set_xlim(40, 300); c.set_ylim(0, 330)
    c.set_xlabel("lambda (um)"); c.set_ylabel("spacing of phase clusters S returned by the pipeline (um)")
    c.set_title("(B) S4J spacing returned by Gu's pipeline on the model map", fontsize=10); c.legend(fontsize=6.6, loc="upper left")
    # (d) S4J against grid spacing ------------------------------------------------------------------------
    d = ax[1, 0]
    d.scatter(D["s4j_x"], D["s4j_y"], c="k", s=22, zorder=5, label="Fig S4J, 29 modules (digitised)")
    xx = np.array([0.49, 1.74])
    d.plot(xx, -13.99 + S4J_PLOTTED_SLOPE * xx, c=RD, lw=1.5, label=f"plotted line (slope {S4J_PLOTTED_SLOPE:.0f} um/m)")
    d.plot(xx, 38.83 + S4J_OLS_SLOPE * xx, c=RD, lw=1.2, ls="--", label=f"OLS of the points (slope {S4J_OLS_SLOPE:.0f} um/m, r2 0.48)")
    cols = {"lattice regime: measurement-only, lambda 100": BL, "floor regime: 4G-fitted ridge sx/lam 0.12, lambda 218": OR, "floor regime, H smoothed 1 bin": PU}
    for k_, col in cols.items():
        v = FIG["SL"][k_]
        X = np.array(v["X_all"]); S = np.array(v["S_all"])
        ux = np.unique(np.round(X, 3))
        m = np.array([S[np.abs(X - u) < 1e-3].mean() for u in ux]); s_ = np.array([S[np.abs(X - u) < 1e-3].std() for u in ux])
        d.plot(ux, m, "-", c=col, lw=1.6, label=f"model, one lambda for all modules: {k_.split(': ')[-1]} (slope {v['slope_mean']:+.0f} +/- {v['slope_sd']:.0f})")
        d.fill_between(ux, m - s_, m + s_, color=col, alpha=0.10)
    d.set_xlim(0.45, 1.8); d.set_ylim(0, 300)
    d.set_xlabel("module grid spacing (m)"); d.set_ylabel("spacing of phase clusters (um)")
    d.set_title("(B) S4J against grid spacing: model with a sheet-set lambda predicts no slope", fontsize=10); d.legend(fontsize=6.3, loc="upper left")
    # (e) detection ----------------------------------------------------------------------------------------
    e = ax[1, 1]
    ZL = FIG["ZL"]
    zcols = [GY, BL, GN, "#8c510a", OR, RD]
    for (k_, rows), col in zip(FIG["Z"].items(), zcols):
        e.plot(ZL, [r.get("z_mean", np.nan) for r in rows], "o-", c=col, lw=1.6, ms=4, label=k_)
    e.axhspan(1.5, 2.0, color="#cccccc", alpha=0.6, label="Gu Fig 5E: mean normalised score about +1.5 to +2 (read by eye)")
    e.axhline(0, c="k", lw=0.6)
    e.set_xlabel("lambda (um)"); e.set_ylabel("grid score of phase clusters: z against phase permutations")
    e.set_title("(B) lattice detectability in 14-90 cell modules (a ~300 um window)", fontsize=10); e.legend(fontsize=6.4, loc="upper right")
    # (f) slice degeneracy ----------------------------------------------------------------------------------
    f = ax[1, 2]
    at = FIG["angle_table"]
    xs = np.arange(len(at))
    f.bar(xs - 0.2, [100 * r["frac_gross_gt0p2"] for r in at], 0.4, color=RD, alpha=0.8, label="gross errors (> 0.2 rhombus units, mirror flips), %")
    f2 = f.twinx()
    f2.plot(xs, [r["resid_mean"] for r in at], "o-", c=BL, label="mean per-cell phase error")
    f.set_xticks(xs); f.set_xticklabels([f"{r['lo']:.0f}-{r['hi']:.0f}" for r in at])
    f.set_xlabel("angle of the slice to the nearest lattice mirror axis (deg)"); f.set_ylabel("cells with gross error (%)"); f2.set_ylabel("mean phase error (rhombus units)")
    mm = OUT["measurement_model"]
    f.set_title("slice degeneracy of the explicit 1-D phase estimator", fontsize=10)
    f.text(0.97, 0.95, f"pair r2: explicit {mm['explicit']['r2']:.2f}, +sigma_extra {mm['after_extra']['r2']:.2f} (Gu 0.71)\nslice on a mirror axis: r2 {mm['degenerate_theta0']['r2']:.2f}; generic: {mm['generic_theta15']['r2']:.2f}",
           transform=f.transAxes, ha="right", va="top", fontsize=8, bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
    h1, l1 = f.get_legend_handles_labels(); h2, l2 = f2.get_legend_handles_labels(); f.legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")
    fig.suptitle("Forward model of Gu et al. (2018) Fig 4G and Fig S4J on the periodic phase map", fontsize=12, y=0.995)
    plt.tight_layout(rect=(0, 0, 1, 0.985))
    plt.savefig(path, dpi=130)
    plt.close(fig)


PRIM_SX_FIG = 0.06


if __name__ == "__main__":
    main()
