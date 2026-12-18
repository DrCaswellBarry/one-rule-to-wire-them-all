"""Fit of the wavelength to Gu et al. (2018) Figure S3J, module 2, against module 1 (Figures 4B to 4E).

Is the developmental wavelength lambda fitted to Gu et al. (2018) Figure 4G (module 1) different in module 2? (Figures 4B to 4E;
Methods, Gu forward model.)

The periodic-map model says grid phase recurs across the tissue with a period set by a developmental wavelength lambda, so the mean
phase distance of a cell pair varies with their anatomical distance like J0 (minimum at 0, crossing of the all-pair mean near 0.385
lambda, maximum near 0.61 lambda, recovery near 1.12 lambda). `gu_forward.py` fitted lambda = 218 um to Gu's Figure 4G (module 1, the
smallest grid spacing; 10,246 pairs in 17 data sets of six mice). Gu's supplement repeats the plot for module 2 (the second smallest
spacing in an animal): Figure S3J, 1,536 pairs in 11 data sets of five mice, read off the figure by
`analysis/digitise/digitise_gu2018_figS3j.py`. The question is whether lambda is the same in the two modules (a tissue constant),
scales with grid spacing (the ratio of successive module spacings is 1.51 on average in Gu's Figure S2V and 1.42 in Stensola et al.,
2012; 2/sqrt(3) = 1.155 is the ratio of lattice constant to wavelength), or neither.

Nothing in `gu_forward.py` is copied or edited: its functions are imported and called as they are (`fit_cube`, `build_cube`,
`fit_placement`, `make_pair_density`, `pair_fractions`, `kernel_from_modules`, `_kernel_module`, `replicate_calibration`,
`inflation_from_replicates`, `interval_from_profile`, `het_cube`, `fine_curve`, `sim_field_gu`, `draw_counts`, `field_pairs`,
`binned_curve`, `pmap`). Three things are parameterised here because `gu_forward.py` hard-codes the Figure 4G design (16 bins, 17 data
sets, 10,246 pairs, module-1 spacings):
  * the number of bins: `gu_forward.BIN_EDGES` is overridden by the 13 bins of Figure S3J (0 to 390 um) while the module-2 cubes and
    the layout fit are built, then restored (the functions read the global when called);
  * the replicate-data-set worker: `_dataset_worker_m2` below is the same sequence of `gu_forward` calls as `gu_forward._dataset_worker`
    with the data-set size (11 data sets, 1,536 pairs) and the spacing pool as arguments; at module-1 settings it returns identical
    replicates (checked);
  * the module-2-spacing kernel (sensitivity arm): `gu_forward._kernel_module` with `gu_forward.SP_MODULE1` swapped for the module-2
    pool in this process.
Primary fit: the primary Figure 4G arm, with kernel 'slice+' (the explicit one-dimensional-slice phase estimator plus the extra
Gaussian term calibrated to Gu's r^2 = 0.71, loaded from `gu_forward.json`, so the same kernel), sigma_x/lambda = 0.06, clustered pair
density (layout inferred from the SEM bars by `gu_forward.fit_placement`), model scaled to the all-pair mean, profile chi-square over
lambda with the amplitude g = (1 - pi)^2 profiled out, errors = drawn SEM x between-data-set inflation (from explicit anatomical
replicate data sets of module-2 size), intervals from delta-chi2 = 1 and 3.84, thresholds calibrated from the replicates, and the same
intervals with the misfit absorbed (errors x sqrt(chi2/dof)).
Section 0 checks that the stored kernel, pair density, base and module-1 fit are reproduced exactly (lambda 218 um, g 0.20, chi2
48.905 for 14 degrees of freedom). Then: delta-chi2 of the module-2 profile at module 1's lambda and at 1.155, 1.4 and 1.51 times it;
the module-2 against module-1 comparison (difference in lambda, common-lambda test, lambda_2 = kappa lambda_1 profile, both tests
calibrated against simulated null distributions from explicit replicate data sets of both modules); 17 robustness arms applied
identically to module 1 and module 2 (the module-1 arms reproduce the robustness table of `gu_forward.json` exactly); and
leave-one-bin-out. The "misfit absorbed" statistics multiply every error by sqrt(chi2/dof) of the best fit, as in `gu_forward.py`.

Inputs: `gu_forward.json` and the values read off Figure S3J (`data/published/gu2018_figS3j.csv`, with its
provenance file). Outputs, in OUT_DIR or the folder given by `--outdir`: `gu_module2_fit.json`, `gu_module2_fit.png`,
`gu_module2_fit.log` (with `--quick` the stems end in `_quick`).
Commands (from the repository root):
    python analysis/gu_module2_fit.py                                  full run (about 8 minutes; at most 6 worker processes)
    python analysis/gu_module2_fit.py --quick --outdir <dir>           smoke test, writes the `_quick` files into <dir>
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, time, argparse, hashlib, contextlib
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.stats import chi2 as chi2_dist

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gu_forward as GF                                                      # noqa: E402  (imports without side effects; main() is guarded)

DIG = paths.PUBLISHED
S3J_CSV = os.path.join(DIG, "gu2018_figS3j.csv")
S3J_PROV = os.path.join(DIG, "gu2018_figS3j_provenance.json")
G4G_CSV = os.path.join(DIG, "gu2018_fig4g.csv")
GF_JSON = paths.rec("gu_forward.json")

N_WORKERS = 6                                    # hard cap: never more than 6 worker processes
SEED = 20261028                                  # gu_forward's seed (module-1 reproduction uses its exact streams)
SEED2 = SEED + 2000                              # module-2 streams
PRIM_SX = 0.06                                   # primary sigma_x / lambda (as the primary 4G fit)
SX_LIST = [0.0, 0.06, 0.12, 0.18, 0.24]          # as gu_forward's robustness table
N_BINS2 = 13                                     # Fig S3J: 15, 45, ..., 375 um
EDGES2 = np.arange(0.0, 30.0 * N_BINS2 + 1.0, 30.0)
N_PAIRS2, N_SETS2, MIN_CELLS = 1536, 11, 14      # legend of Fig S3J; Gu: at least 14 cells per module (p.742)
FACTORS = [(1.0, "1.000x (module 1's lambda)"), (2.0 / np.sqrt(3.0), "1.155x (= 2/sqrt(3), lattice constant / wavelength)"),
           (1.4, "1.400x (successive-module spacing ratio, Stensola 1.42)"), (1.51, "1.510x (Gu's mean successive-module ratio, Fig S2V)")]
SAY = GF.say


# ---------------------------------------------------------------------------------------------
# helpers (thin wrappers; every numerical step is a gu_forward function)
# ---------------------------------------------------------------------------------------------
class Bins13:
    """Context manager: gu_forward.BIN_EDGES -> the 13 bins of Fig S3J (read by build_cube, expected_curve, pair_fractions, fit_placement at call time)."""
    def __enter__(self):
        self.old = GF.BIN_EDGES
        GF.BIN_EDGES = EDGES2.copy()
        return self

    def __exit__(self, *a):
        GF.BIN_EDGES = self.old


def fmt_p(p, n=None):
    """p-value text; a simulated p of 0 is reported as an upper bound 1/n."""
    if n is not None and p <= 0:
        return f"< {1.0 / n:.4f}"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def load_s3j(path=S3J_CSV):
    """Fig S3J as gu_forward.load_gu_data returns Fig 4G: r (bin centres, um), y (mean phase distance), lo / hi (SEM bar ends), err = (hi - lo) / 2, shuffle."""
    rows = GF.read_csv_rows(path)
    real = [r for r in rows if r["series"] == "real"]
    shuf = [r for r in rows if r["series"] == "shuffle"]
    fl = lambda s: float(s) if s not in ("", None) else np.nan
    x = np.array([fl(r["x_um"]) for r in real]); y = np.array([fl(r["y"]) for r in real])
    lo = np.array([fl(r["lower"]) for r in real]); hi = np.array([fl(r["upper"]) for r in real])
    sy = np.array([fl(r["y"]) for r in shuf])
    return dict(r=x, y=y, lo=lo, hi=hi, err=(hi - lo) / 2.0, shuffle=sy)


def kernels_from_json(J):
    """gu_forward's four kernels as stored (n0, d0, cn, cd are everything build_cube / kernel_numden use)."""
    out = {}
    for k, v in J["kernels"].items():
        out[k] = dict(variant=k, n0=float(v["n0"]), d0=float(v["d0"]), cn=np.array(v["cn"], float), cd=np.array(v["cd"], float), n_mod=int(v["n_mod"]),
                      pass_pair_frac=float(v["pass_pair_frac"]), select=k in ("slice", "slice+"))
    return out


def spacing_pools(s4j_x_m, n_module2):
    """Grid-spacing pools (cm).  gu_forward's module-1 pool is the 15 S4J modules <= 0.7 m.  Gu never states a module-2 spacing: the module-2 pool is
    INFERRED as the next n_module2 (= 11, the number of module-2 datasets) smallest S4J spacings above the module-1 pool."""
    x = np.sort(np.asarray(s4j_x_m, float))
    m1 = x[x <= 0.7001]
    m2 = x[len(m1):len(m1) + n_module2]
    return m1 * 100.0, m2 * 100.0, x[len(m1) + n_module2:] * 100.0


def build_kernel_serial(variant, n_mod, seed0, sigma_extra, sp_pool_cm):
    """gu_forward.build_kernel's tasks, run in this process with gu_forward.SP_MODULE1 swapped for the given spacing pool (workers would re-import the original)."""
    old = GF.SP_MODULE1
    GF.SP_MODULE1 = np.asarray(sp_pool_cm, float)
    try:
        res = [GF._kernel_module((variant, [seed0, m], sigma_extra, 0.0, 100)) for m in range(n_mod)]
    finally:
        GF.SP_MODULE1 = old
    return GF.kernel_from_modules(variant, res, select=True)


def _dataset_worker_m2(args):
    """gu_forward._dataset_worker with the dataset design as arguments: the same calls, in the same order, on the same random streams."""
    seed, lam, sx, pi, variant, sigma_extra, mean_cells, placement, n_fov, target_pairs, sp_pool = args
    rng = np.random.default_rng([seed, 99])
    n_list = GF.draw_counts(rng, n_fov, mean_cells, target_pairs=target_pairs)
    D, S = [], []
    for f, n in enumerate(n_list):
        sp = rng.choice(sp_pool)
        fd = GF.sim_field_gu(seed * 1000 + f, lam, sx, pi, int(n), sp, variant, sigma_extra, 0.0, placement=placement)
        d, s = GF.field_pairs(fd)
        D.append(d); S.append(s)
    d = np.concatenate(D); s = np.concatenate(S)
    mean, sem, cnt = GF.binned_curve(d, s)                                   # gu_forward's 16 bins (default edges bound at definition); sliced by the caller
    return dict(mean=mean, sem=sem, cnt=cnt, overall=float(s.mean()), npairs=int(len(d)), ncells=int(n_list.sum()))


def run_replicates_m2(n, lam, sx, pi, sigma_extra, placement, seed0, mean_cells, n_fov, target_pairs, sp_pool_cm, nb=N_BINS2):
    tasks = [(seed0 + k, lam, sx, pi, "slice+", sigma_extra, mean_cells, placement, n_fov, target_pairs, np.asarray(sp_pool_cm, float)) for k in range(n)]
    res = GF.pmap(_dataset_worker_m2, tasks)
    return dict(mean=np.array([r["mean"][:nb] for r in res]), sem=np.array([r["sem"][:nb] for r in res]), cnt=np.array([r["cnt"][:nb] for r in res]),
                overall=np.array([r["overall"] for r in res]), npairs=np.array([r["npairs"] for r in res]), ncells=np.array([r["ncells"] for r in res]))


def intervals(lam_g, prof, cal, sc):
    """The interval set of gu_forward's primary fit: profile, replicate-calibrated, misfit-absorbed, absorbed + calibrated."""
    I = GF.interval_from_profile
    return dict(profile_1=I(lam_g, prof, 1.0), profile_3p84=I(lam_g, prof, 3.84),
                calibrated_68=I(lam_g, prof, cal["t68"]), calibrated_95=I(lam_g, prof, cal["t95"]),
                scaled_68=I(lam_g, prof, 1.0 * sc ** 2), scaled_95=I(lam_g, prof, 3.84 * sc ** 2),
                scaled_calibrated_68=I(lam_g, prof, cal["t68"] * sc ** 2), scaled_calibrated_95=I(lam_g, prof, cal["t95"] * sc ** 2))


def chi2_at_lams(ker, P, sx, lams, y, err, base):
    """Profile chi2 (amplitude minimised) and the amplitude at given lambdas that need not lie on gu_forward's 2-um grid."""
    cube = GF.build_cube(ker, P, sx, lam_grid=np.asarray(lams, float))
    f = GF.fit_cube(cube, y, err, base)
    return np.array(f["profile"]), np.array(f["g_profile"])


def model_at(ker, P, lam, y, err, base, sx=PRIM_SX, bins13=True):
    """For plotting: amplitude g at the profile minimum for this lambda, and the fine model curve (expected statistic at distance r, gu_forward.fine_curve) scaled to the
    all-pair mean exactly as the fit scales the binned model."""
    ctx = Bins13() if bins13 else None
    if ctx:
        ctx.__enter__()
    try:
        cube = GF.build_cube(ker, P, sx, lam_grid=np.array([float(lam)]))
        f = GF.fit_cube(cube, y, err, base)
    finally:
        if ctx:
            ctx.__exit__()
    g = float(f["g_profile"][0]); pi = 1 - np.sqrt(g)
    ig = int(np.argmin(abs(cube["g"] - g)))
    scale = base / float(cube["ball"][0, ig])
    r, yv = GF.fine_curve(ker, P, float(lam), sx, pi, scale=scale)
    return dict(lam=float(lam), g=g, pi=float(pi), r=r, y=yv, base=float(base), ball=float(cube["ball"][0, ig]), chi2=float(f["profile"][0]))


def arm_fit(cube, y, err, base, align="scale", n_eff=None, tag=""):
    """One robustness arm: best lambda with the raw 95% (3.84) interval and the misfit-absorbed one."""
    f = GF.fit_cube(cube, y, err, base, align=align)
    lam_g = np.array(f["lam_grid"]); prof = np.array(f["profile"])
    dof = (n_eff if n_eff is not None else f["dof"] + 2) - 2
    sc = max(1.0, float(np.sqrt(f["chi2_min"] / max(dof, 1))))
    dch = lambda l_: float(prof[int(np.argmin(abs(lam_g - l_)))] - prof.min())
    return dict(tag=tag, lam_best=f["lam_best"], g_best=f["g_best"], pi_best=f["pi_best"], chi2_min=f["chi2_min"], dof=int(dof), error_scale=sc,
                lam68=f["lam68"], lam95=f["lam95"], lam95_absorbed=GF.interval_from_profile(lam_g, prof, 3.84 * sc ** 2),
                lam68_absorbed=GF.interval_from_profile(lam_g, prof, 1.0 * sc ** 2),
                d218=dch(218.0), d252=dch(252.0), d306=dch(306.0), profile=prof.tolist())


def kappa_profile(lam_g, p1, p2, kappas):
    """chi2 of the pair of modules with lambda_2 = kappa * lambda_1 imposed (minimised over lambda_1), minus the unconstrained minimum; p1, p2 are the
    (misfit-absorbed or raw) profiles of module 1 and module 2 on the common lambda grid; p2 is interpolated at kappa * lambda_1."""
    free = p1.min() + p2.min()
    out = []
    for k in kappas:
        l2 = k * lam_g
        ok = (l2 >= lam_g[0]) & (l2 <= lam_g[-1])
        tot = p1[ok] + np.interp(l2[ok], lam_g, p2)
        j = int(np.argmin(tot))
        out.append((float(tot[j] - free), float(lam_g[ok][j])))
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def edges_of(x, d, thr):
    """Contiguous interval of the grid x around the minimum where d <= thr (d already minus its minimum); linear interpolation at the ends."""
    i0 = int(np.argmin(d)); lo = i0; hi = i0
    while lo > 0 and d[lo - 1] <= thr:
        lo -= 1
    while hi < len(d) - 1 and d[hi + 1] <= thr:
        hi += 1
    xl = x[lo] if lo == 0 else x[lo - 1] + (x[lo] - x[lo - 1]) * (thr - d[lo - 1]) / (d[lo] - d[lo - 1])
    xh = x[hi] if hi == len(d) - 1 else x[hi] + (x[hi + 1] - x[hi]) * (thr - d[hi]) / (d[hi + 1] - d[hi])
    return [float(xl), float(xh)]


def pair_stats(lam_g, a1, a2, kappas):
    """Two-module statistics from two profiles (dicts with 'profile' and 'error_scale'): 'absorbed' divides each profile by its own error_scale^2, 'raw' does not.
    Common-lambda Delta-chi2 (best common lambda over the two separate minima, 1 dof), the kappa profile of lambda_2 = kappa lambda_1, its minimum and 95% interval."""
    out = {}
    for tag, s1, s2 in (("absorbed", a1["error_scale"] ** 2, a2["error_scale"] ** 2), ("raw", 1.0, 1.0)):
        p1 = np.asarray(a1["profile"], float) / s1; p2 = np.asarray(a2["profile"], float) / s2
        tot = p1 + p2; j = int(np.argmin(tot)); d = float(tot[j] - p1.min() - p2.min())
        ka, kl = kappa_profile(lam_g, p1, p2, kappas)
        out[tag] = dict(lambda_common=float(lam_g[j]), delta_chi2=d, p=float(chi2_dist.sf(d, 1)), kappa_best=float(kappas[int(np.argmin(ka))]), kappa95=edges_of(kappas, ka, 3.84),
                        delta_chi2_kappa14=float(np.interp(1.4, kappas, ka)))
    return out


def null_profiles(R, cube):
    """Profile chi2 of every replicate dataset, fitted the way gu_forward.replicate_calibration fits them (errors = between-dataset SD of the replicate means,
    base = the replicate's own all-pair mean, bins missing in a replicate filled with the replicate mean); returns an (n_replicates, n_lambda) array."""
    sd = np.nanstd(R["mean"], axis=0); mu = np.nanmean(R["mean"], axis=0)
    out = []
    for k in range(R["mean"].shape[0]):
        y = np.where(np.isfinite(R["mean"][k]), R["mean"][k], mu)
        out.append(np.array(GF.fit_cube(cube, y, sd, base=R["overall"][k], align="scale")["profile"]))
    return np.array(out)


QUOTES = [
    dict(page="Figure S3 legend, panel J (PDF 38)", text="1536 cell pairs in 11 module 2 datasets of five mice (bin width 30 um; Fig S3J = pairwise phase against physical distance of all module 2 cells)"),
    dict(page="Figure S3 legend, panel G (PDF 38)", text="module 2, which had the second smallest spacing in an animal"),
    dict(page="p.741 (PDF 7), Fig 4G legend", text="10,246 cell pairs in 17 modules of six mice (module 1 = modules with the smallest spacing; bin width 30 um)"),
    dict(page="p.739 (PDF 5)", text="the ratio of 2D spacing between successive modules was 1.51 on average (Fig S2V), close to the ratio in 2D real environments (1.42)"),
]

ASSUMPTIONS = [
    "Module 2 is fitted with the SAME measurement kernel as the primary 4G fit (gu_forward's 'slice+': explicit 1-D-slice estimator simulated with module-1 spacings 0.50-0.70 m, plus an extra Gaussian error calibrated to Gu's r2 = 0.71). "
    "Module 2 has a larger grid spacing, so its true estimation noise is probably somewhat larger; this changes the amplitude g much more than lambda (arms: the 'slice' / 'gauss' / 'perfect' kernels, and a 'slice+' kernel rebuilt with the module-2 spacing pool).",
    "Gu give no absolute grid spacing for module 1 or 2 in the text or legends (only 'second smallest spacing in an animal' and a mean successive-module ratio of 1.51).  The module-2 spacing pool used for the replicates and the kernel sensitivity arm "
    "(the 11 S4J spacings above the 15 module-1 values, 0.75-1.2 m) is an INFERENCE by rank from the already digitised S4J x values.",
    "Cell layout of module 2 is inferred exactly as for module 1 (gu_forward.fit_placement): n_k = (SD/SEM_k)^2 with SD = 0.125 taken from the model, matched in shape over 75-375 um to a Thomas cluster process in a 410 x 410 um window. "
    "The drawn SEMs imply 1,422 pairs against the legend's 1,536 (i.e. SD = 0.130), so the assumption is consistent to 4% in SD.  The shape match is poorer than for module 1 (rms log ratio 0.25 against 0.13) because the module-2 bins hold only 7-221 pairs; "
    "layouts of module 1 and a uniform field are tested as arms.",
    "Between-dataset variability is modelled, not measured: 11 datasets with at least 14 cells each (lognormal CV 0.45 around 17, conditioned on 1,536 pairs +/- 12%), module-2 spacing pool, the clustered layout; Gu's real datasets may differ.  "
    "The inflation factor (between-dataset SD / mean within-dataset SEM, floored at 1) is applied bin by bin exactly as for module 1; for module 2 it is small (about 1.0-1.2, module 1: 1.2-1.65) because the datasets hold only about 17 cells, so the drawn SEMs are close to the true between-dataset scatter "
    "(arms: no inflation; bins < 330 um; lambda varying between datasets).",
    "'Misfit absorbed' multiplies all errors by sqrt(chi2/dof) of the best fit: it treats every departure from a single J0-like model (non-sinusoidal structure, lattice distortion, covariance between bins that share cells) as extra independent noise.  It is conservative, ad hoc, and shared with the primary 4G fit.",
    "One lambda per module and one set of imperfections (sigma_x/lambda, random-phase fraction) per module; animals within a module are pooled although lambda may differ between animals (arms: lognormal heterogeneity CV 0.15, 0.30).",
    "The chi-square compares 13 bin means that are not independent (cells appear in many pairs and neighbouring bins share cells); the replicate calibration of the thresholds covers the variance of each bin but not the bin-to-bin covariance.",
    "Fig S3J was digitised from vector paths (calibration residual 1e-6) and its tick labels were read by eye; the 375-um error bar is clipped at the top of the axis (the SEM there is uncertain by 1%).  S3J has 13 bins (to 375 um); no pair beyond 390 um is plotted.",
    "Module 1 and module 2 cells come from overlapping animals and often the same imaging fields (modules are intermingled, Gu Fig 3) but the two profiles are treated as independent; shared animal-level effects on lambda would make the difference less variable than assumed (the test is then conservative), "
    "whereas animal-level differences in lambda that are not shared would add variance (arms: lambda varying between datasets).",
    "Module 1 is taken exactly from the primary fit of gu_forward.json (lambda 218 um, misfit scale 1.87); both profiles use the same lambda grid (2 um) so profile sums and kappa scans are exact on the grid.",
]


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true", help="smoke test at reduced counts (writes *_quick files)")
    ap.add_argument("--outdir", default=paths.OUT_DIR, help="directory for the .json / .png / .log (default: OUT_DIR)")
    args = ap.parse_args(argv)
    quick = args.quick
    suffix = "_quick" if quick else ""
    Q = lambda full, q: q if quick else full
    GF.n_workers = lambda: N_WORKERS                                          # gu_forward.pmap / get_pool read this at call time
    out_json = os.path.join(args.outdir, "gu_module2_fit" + suffix + ".json")
    out_png = os.path.join(args.outdir, "gu_module2_fit" + suffix + ".png")
    out_log = os.path.join(args.outdir, "gu_module2_fit" + suffix + ".log")
    os.makedirs(args.outdir, exist_ok=True)
    GF.LOGF = open(out_log, "w")
    T0 = time.time()
    say = SAY
    say("=" * 118)
    say("gu_module2_fit.py: lambda of Gu et al. 2018 Fig S3J (module 2) against Fig 4G (module 1)  (" + time.strftime("%Y-%m-%d %H:%M:%S") + ")")
    say("=" * 118)
    OUT = dict(meta=dict(script="gu_module2_fit.py", quick=quick, seed=SEED, seed_module2=SEED2, numpy=np.__version__, workers=N_WORKERS, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                         python=sys.version.split()[0], gu_forward_json_md5=md5(GF_JSON), s3j_csv_md5=md5(S3J_CSV), fig4g_csv_md5=md5(G4G_CSV)),
               quotes=QUOTES, assumptions=ASSUMPTIONS)
    J = json.load(open(GF_JSON))
    prov = json.load(open(S3J_PROV))
    OUT["digitisation"] = dict(csv=os.path.relpath(S3J_CSV, paths.ROOT), provenance=os.path.relpath(S3J_PROV, paths.ROOT), legend_quotes=prov["legend_quotes"], pdf_page=prov["pdf_page_1based"],
                               legend_pdf_page=prov["legend_pdf_page_1based"], flagged_error_bars=prov["flagged_error_bars"], other_module_specific_curves=prov["other_module_specific_curves"])
    pm1 = J["fit_A"]["primary"]

    # ------------------------------------------------------------------------------------------
    # 0. Reuse checks: the stored kernel, pair density, base and the module-1 fit are reproduced exactly with gu_forward's own functions
    # ------------------------------------------------------------------------------------------
    say("\nSECTION 0: reuse of gu_forward (no function copied or edited); reproduction of the primary Fig 4G fit from gu_forward.json")
    kers = kernels_from_json(J)
    s_extra = float(J["measurement_model"]["sigma_extra_rad"])
    pl1 = dict(J["placement"]["best"])
    D1 = GF.load_gu_data()
    P1 = GF.make_pair_density(np.random.default_rng(SEED + 1), pl1, n_mod=3000)
    w1 = GF.pair_fractions(P1)
    base1 = float((w1 * D1["shuffle"]).sum())
    cube1 = GF.build_cube(kers["slice+"], P1, PRIM_SX)
    infl1 = np.maximum(np.array(J["fit_A"]["replicates"]["inflation"]), 1.0)
    f1m1 = GF.fit_cube(cube1, D1["y"], D1["err"] * infl1, base1)
    prof1 = np.array(f1m1["profile"]); lam_g = np.array(f1m1["lam_grid"])
    prof1_json = np.array(J["fit_A"]["profile"]["chi2"])
    chk = dict(pair_fraction_max_abs_diff=float(np.abs(w1 - np.array(J["placement"]["pair_fractions"])).max()), base_abs_diff=abs(base1 - J["placement"]["baseline_all_pair_mean"]),
               lam_best=f1m1["lam_best"], lam_json=pm1["lambda_um"], g_best=f1m1["g_best"], g_json=pm1["g"], chi2=f1m1["chi2_min"], chi2_json=pm1["chi2"],
               profile_max_abs_diff=float(np.abs(prof1 - prof1_json).max()))
    say(f"  module-1 primary fit rebuilt from the stored 'slice+' kernel + P rebuilt with gu_forward.make_pair_density (seed {SEED + 1}): lambda {chk['lam_best']:.0f} um (json {chk['lam_json']:.0f}), "
        f"g {chk['g_best']:.2f} (json {chk['g_json']:.2f}), chi2 {chk['chi2']:.6f} (json {chk['chi2_json']:.6f}); pair fractions differ by {chk['pair_fraction_max_abs_diff']:.1e}, base by {chk['base_abs_diff']:.1e}, "
        f"whole profile by {chk['profile_max_abs_diff']:.1e}")
    assert chk["profile_max_abs_diff"] < 1e-9 and chk["pair_fraction_max_abs_diff"] < 1e-12, "module-1 reproduction failed"
    # replicate worker: identical to gu_forward._dataset_worker at module-1 settings
    lam_t, pi_t = 216.0, 1 - np.sqrt(0.19)
    same = []
    for k in range(Q(3, 2)):
        a = GF._dataset_worker((800000 + k, lam_t, PRIM_SX * lam_t, pi_t, "slice+", s_extra, 0.0, 35.0, pl1))
        b = _dataset_worker_m2((800000 + k, lam_t, PRIM_SX * lam_t, pi_t, "slice+", s_extra, 35.0, pl1, GF.GU["n_fov"], float(GF.GU["n_pairs"]), GF.SP_MODULE1))
        same.append(all(np.array_equal(np.nan_to_num(a[x], nan=-9.0), np.nan_to_num(b[x], nan=-9.0)) for x in ("mean", "sem", "cnt")) and a["overall"] == b["overall"] and a["npairs"] == b["npairs"])
    say(f"  replicate worker _dataset_worker_m2 vs gu_forward._dataset_worker at module-1 settings (17 datasets, 10,246 pairs, module-1 spacings): identical output for {sum(same)}/{len(same)} replicates")
    assert all(same)
    chk["replicate_worker_identical"] = bool(all(same))
    pool1_cm, pool2_cm, pool3_cm = spacing_pools(D1["s4j_x"], N_SETS2)
    if not quick:
        t = time.time()
        k_re = build_kernel_serial("slice+", 1500, SEED + 13, s_extra, GF.SP_MODULE1)
        dk = max(abs(k_re["n0"] - kers["slice+"]["n0"]), abs(k_re["d0"] - kers["slice+"]["d0"]), float(np.abs(k_re["cn"] - kers["slice+"]["cn"]).max()), float(np.abs(k_re["cd"] - kers["slice+"]["cd"]).max()))
        say(f"  kernel rebuilt in this process with the same seeds and gu_forward._kernel_module + kernel_from_modules (1500 modules, module-1 spacings): max |difference| from the stored kernel {dk:.1e} ({time.time() - t:.0f} s)")
        chk["kernel_rebuild_max_abs_diff"] = float(dk)
        assert dk < 1e-9
    OUT["reuse_checks"] = chk

    # ------------------------------------------------------------------------------------------
    # 1. The module-2 data and the design they imply
    # ------------------------------------------------------------------------------------------
    D2 = load_s3j()
    nb = N_BINS2
    n_data = (0.125 / D2["err"]) ** 2
    sd_implied = 0.125 * np.sqrt(N_PAIRS2 / n_data.sum())
    n1_data = (0.125 / D1["err"]) ** 2
    sd_implied1 = 0.125 * np.sqrt(GF.GU["n_pairs"] / n1_data.sum())
    say("\nSECTION 1: Fig S3J (module 2) as digitised, and what the SEM bars say about the design")
    say("  bin centre (um)      : " + " ".join(f"{v:7.0f}" for v in D2["r"]))
    say("  mean phase distance  : " + " ".join(f"{v:7.4f}" for v in D2["y"]))
    say("  SEM (drawn)          : " + " ".join(f"{v:7.4f}" for v in D2["err"]))
    say("  shuffle mean         : " + " ".join(f"{v:7.4f}" for v in D2["shuffle"]))
    say("  pairs n_k=(0.125/SEM)^2: " + " ".join(f"{v:7.0f}" for v in n_data) + f"   total {n_data.sum():.0f} (legend: {N_PAIRS2}); implied pair-level SD {sd_implied:.3f} "
        f"(module 1: total {n1_data.sum():.0f} against {GF.GU['n_pairs']}, SD {sd_implied1:.3f})")
    say(f"  datasets: {N_SETS2} module-2 datasets of five mice, {N_PAIRS2} pairs = {N_PAIRS2 / N_SETS2:.0f} pairs per dataset = about {(1 + np.sqrt(1 + 8 * N_PAIRS2 / N_SETS2)) / 2:.0f} cells each (Fig 4G: 35)")
    say(f"  grid spacing: not stated by Gu for modules 1 or 2 ('second smallest spacing in an animal'; successive-module ratio 1.51 on average).  Inferred pools from the S4J x values: module 1 = {len(pool1_cm)} values "
        f"{pool1_cm.min() / 100:.2f}-{pool1_cm.max() / 100:.2f} m (mean {pool1_cm.mean() / 100:.2f}); module 2 = the next {len(pool2_cm)}: {pool2_cm.min() / 100:.2f}-{pool2_cm.max() / 100:.2f} m (mean {pool2_cm.mean() / 100:.2f}, "
        f"ratio of means {pool2_cm.mean() / pool1_cm.mean():.2f}); larger modules (not in S3J): {', '.join(f'{v / 100:.1f}' for v in pool3_cm)} m")
    OUT["design"] = dict(n_pairs=N_PAIRS2, n_datasets=N_SETS2, bins_um=D2["r"].tolist(), y=D2["y"].tolist(), err=D2["err"].tolist(), shuffle=D2["shuffle"].tolist(), n_pairs_from_sem=n_data.tolist(),
                         n_pairs_from_sem_total=float(n_data.sum()), implied_pair_sd=float(sd_implied), module1_implied_pair_sd=float(sd_implied1),
                         spacing_pool_module1_cm=pool1_cm.tolist(), spacing_pool_module2_cm=pool2_cm.tolist(), spacing_stated_by_gu=None,
                         spacing_note="not stated by Gu; the module-2 pool is the next 11 S4J spacings above the 15 module-1 values (inference by rank)")

    # ------------------------------------------------------------------------------------------
    # 2. Layout of the module-2 cells (the method of gu_forward section 2), 13 bins
    # ------------------------------------------------------------------------------------------
    say("\nSECTION 2: effective spatial layout of module-2 cells from the SEM bars (gu_forward.fit_placement on the 13 bins; bins 75-375 um)")
    with Bins13(), np.errstate(divide="ignore", invalid="ignore"):
        fp2 = GF.fit_placement(D2, n_mod=Q(150, 40))
    pl2 = dict(fp2["placement"])
    m1_rows = [r for r in fp2["top"] if r["n_par"] == pl1["n_par"] and r["sigma"] == pl1["sigma"]]
    say(f"  best: {pl2['kind']}, {pl2['n_par']} parent clusters, SD {pl2['sigma']:.0f} um (rms log ratio {fp2['best']['rms_log']:.2f}); uniform 410 x 410 um: {fp2['uniform']['rms_log']:.2f}; "
        f"module 1's layout (2 parents, SD 80 um): " + (f"{m1_rows[0]['rms_log']:.2f}" if m1_rows else "not in the top six"))
    say("  next best layouts (n_par, SD, rms log): " + "; ".join(f"({r['n_par']}, {r['sigma']:.0f}, {r['rms_log']:.2f})" for r in fp2["top"][:6]))
    P2 = GF.make_pair_density(np.random.default_rng(SEED2 + 1), pl2, n_mod=Q(3000, 400))
    P2_uni = GF.make_pair_density(np.random.default_rng(SEED2 + 2), dict(kind="uniform"), n_mod=Q(1500, 200))
    with Bins13():
        w2 = GF.pair_fractions(P2)
        w2_uni = GF.pair_fractions(P2_uni)
        w2_m1 = GF.pair_fractions(P1)
    base2 = float((w2 * D2["shuffle"]).sum())
    say("  pair fractions per bin: data (n_k / total) " + " ".join(f"{v:.3f}" for v in n_data / n_data.sum()))
    say("                          model (this layout) " + " ".join(f"{v:.3f}" for v in w2))
    say(f"  Fig S3J all-pair mean (pair-weighted mean of the shuffle bins): {base2:.4f}   (Fig 4G: {base1:.4f}; uniform-phase model value 0.3500)")
    OUT["placement"] = dict(best=pl2, rms_log=fp2["best"]["rms_log"], uniform_rms_log=fp2["uniform"]["rms_log"], top=fp2["top"], sd_ref=fp2["sd_ref"], baseline_all_pair_mean=base2,
                            pair_fractions_model=w2.tolist(), pair_fractions_data=(n_data / n_data.sum()).tolist(), module1_placement=pl1)

    # ------------------------------------------------------------------------------------------
    # 3. Primary fit: same arm as the primary 4G fit
    # ------------------------------------------------------------------------------------------
    say("\nSECTION 3: PRIMARY FIT of lambda to Fig S3J (kernel 'slice+', sigma_x/lambda 0.06, clustered pair density, scale-aligned; the primary 4G arm)")
    with Bins13():
        cube2 = GF.build_cube(kers["slice+"], P2, PRIM_SX)
    f0 = GF.fit_cube(cube2, D2["y"], D2["err"], base2)
    lam0, g0 = f0["lam_best"], f0["g_best"]; pi0 = 1 - np.sqrt(g0)
    say(f"  first pass (SEM as drawn): lambda {lam0:.0f} um, g {g0:.2f} (pi {pi0:.2f}), chi2 {f0['chi2_min']:.1f}/{f0['dof']}; Delta-chi2 (SEM as drawn) at 218 um {f0['profile'][int(np.argmin(abs(lam_g - 218)))] - f0['chi2_min']:.1f}")
    cross = GF.first_crossing(D2["r"], D2["y"], base2)
    say(f"  data crossing: Fig S3J first crosses its all-pair mean at {cross:.0f} um (linear interpolation of the bins) -> /{GF.CROSS_GU_FRAC:.4f} = lambda {cross / GF.CROSS_GU_FRAC:.0f} um; "
        f"maximum of the 30 um bins at {D2['r'][int(np.argmax(D2['y'][:6]))]:.0f} um, next minimum at {D2['r'][6 + int(np.argmin(D2['y'][6:10]))]:.0f} um, next maximum at {D2['r'][int(np.argmax(D2['y'][8:12])) + 8]:.0f} um "
        f"(J0: maximum 0.610 lambda, minimum 1.117 lambda, maximum 1.62 lambda)")
    n_rep = Q(600, 48)
    t = time.time()
    R = run_replicates_m2(n_rep, lam0, PRIM_SX * lam0, pi0, s_extra, pl2, 3000000, 17.0, N_SETS2, float(N_PAIRS2), pool2_cm)
    infl, sem_model, sd_between = GF.inflation_from_replicates(R)
    infl_used = np.maximum(infl, 1.0)
    say(f"  {len(R['mean'])} explicit anatomical replicate datasets at the first-pass parameters ({time.time() - t:.0f} s): {N_SETS2} datasets, {R['ncells'].mean():.0f} cells, {R['npairs'].mean():.0f} pairs per replicate (legend {N_PAIRS2}); "
        f"all-pair mean {R['overall'].mean():.4f} +/- {R['overall'].std():.4f}")
    say("  model mean pairs per bin  : " + " ".join(f"{v:7.0f}" for v in R["cnt"].mean(axis=0)) + "   (data, from the SEM bars: " + " ".join(f"{v:.0f}" for v in n_data) + ")")
    say("  model within-dataset SEM  : " + " ".join(f"{v:7.4f}" for v in sem_model))
    say("  SEM drawn by Gu           : " + " ".join(f"{v:7.4f}" for v in D2["err"]) + "   (agreement checks the pair counts and the pair-level spread)")
    say("  between-dataset SD        : " + " ".join(f"{v:7.4f}" for v in sd_between))
    say("  inflation (SD / SEM)      : " + " ".join(f"{v:7.2f}" for v in infl) + f"   (module 1: 1.2-1.65; used = max(inflation, 1))")
    f1 = GF.fit_cube(cube2, D2["y"], D2["err"] * infl_used, base2)
    sc = max(1.0, float(np.sqrt(f1["chi2_min"] / f1["dof"])))
    cal = GF.replicate_calibration(cube2, R, lam0)
    prof2 = np.array(f1["profile"])
    iv = intervals(lam_g, prof2, cal, sc)
    lam_best2 = f1["lam_best"]
    say(f"  PRIMARY FIT (module 2; SEM x inflation): lambda = {lam_best2:.0f} um, g = {f1['g_best']:.2f} (pi = {f1['pi_best']:.2f}), chi2 {f1['chi2_min']:.1f}/{f1['dof']} (error scale sqrt(chi2/dof) = {sc:.2f}; module 1: 1.87)")
    say(f"    profile delta-chi2 intervals          : 68% {iv['profile_1']}, 95% {iv['profile_3p84']}")
    say(f"    calibrated on {len(R['mean'])} replicates         : coverage of delta-chi2 <= 1: {cal['coverage_dchi2_1']:.2f}, <= 3.84: {cal['coverage_dchi2_3p84']:.2f}; thresholds for 68% / 95% coverage: {cal['t68']:.2f} / {cal['t95']:.2f} -> "
        f"68% {iv['calibrated_68']}, 95% {iv['calibrated_95']}; lambda-hat of replicates at lambda0 {lam0:.0f}: mean {cal['lam_hat_mean']:.0f}, SD {cal['lam_hat_sd']:.1f}, 2.5-97.5% {cal['lam_hat_p'][0]:.0f}-{cal['lam_hat_p'][4]:.0f}")
    say(f"    with the misfit absorbed (errors x {sc:.2f}) : 68% {iv['scaled_68']}, 95% {iv['scaled_95']}; with calibrated thresholds: 68% {iv['scaled_calibrated_68']}, 95% {iv['scaled_calibrated_95']}")
    resid = (D2["y"] - np.array(f1["pred_best"])) / (D2["err"] * infl_used)
    say("    residuals (data - model)/(SEM x inflation): " + ", ".join(f"{v:+.1f}" for v in resid))
    with Bins13():
        rf, yf = GF.fine_curve(kers["slice+"], P2, lam_best2, PRIM_SX, f1["pi_best"], scale=1.0)
    scl = base2 / f1["ball_best"]
    cross_model = GF.first_crossing(rf, yf, f1["ball_best"]); imax = int(np.argmax(yf[:int(0.9 * lam_best2)])); imin = imax + int(np.argmin(yf[imax:int(1.5 * lam_best2)]))
    say(f"    model at the fit: first crossing of its all-pair mean {cross_model:.0f} um ({cross_model / lam_best2:.3f} lambda), maximum {rf[imax]:.0f} um ({rf[imax] / lam_best2:.3f}), next minimum {rf[imin]:.0f} um ({rf[imin] / lam_best2:.3f}); "
        f"same-phase lattice constant a = 2 lambda / sqrt(3) = {2 * lam_best2 / np.sqrt(3):.0f} um")
    # Delta-chi2 at module 1's lambda and its multiples (exact lambdas, off the 2-um grid where needed)
    lam1 = float(pm1["lambda_um"])
    lam_test = np.array([lam1 * f for f, _ in FACTORS])
    with Bins13():
        pr_t, g_t = chi2_at_lams(kers["slice+"], P2, PRIM_SX, lam_test, D2["y"], D2["err"] * infl_used, base2)
    d_raw = pr_t - f1["chi2_min"]
    d_abs = d_raw / sc ** 2
    thr95 = cal["t95"]
    say(f"  DELTA-CHI2 of the module-2 profile at module 1's lambda ({lam1:.0f} um) and multiples (amplitude refitted at each; profile minimum {f1['chi2_min']:.1f}; calibrated 95% threshold {thr95:.2f}, "
        f"absorbed {thr95 * sc ** 2:.2f}):")
    dtab = []
    for (fct, lab), l_, dr, da, gg in zip(FACTORS, lam_test, d_raw, d_abs, g_t):
        say(f"     lambda {l_:6.1f} um  {lab:62s}: Delta-chi2 raw {dr:6.2f} ({np.sqrt(max(dr, 0)):.1f} sigma), misfit absorbed {da:6.2f} ({np.sqrt(max(da, 0)):.1f} sigma); g refitted {gg:.2f}")
        dtab.append(dict(factor=float(fct), lambda_um=float(l_), label=lab, delta_chi2_raw=float(dr), delta_chi2_absorbed=float(da), g_refit=float(gg),
                         sigma_raw=float(np.sqrt(max(dr, 0))), sigma_absorbed=float(np.sqrt(max(da, 0)))))
    OUT["fit_module2"] = dict(
        primary=dict(arm=f"slice+, sigma_x/lambda {PRIM_SX}, clustered pair density {pl2['n_par']} x SD {pl2['sigma']:.0f} um, scale-aligned to all-pair mean {base2:.4f}",
                     lambda_um=lam_best2, g=f1["g_best"], pi=f1["pi_best"], chi2=f1["chi2_min"], dof=f1["dof"], error_scale=sc, intervals=iv, first_pass_lambda=lam0, first_pass_g=g0,
                     same_phase_lattice_constant_um=2 * lam_best2 / np.sqrt(3), model_crossing_um=cross_model, model_max_um=float(rf[imax]), model_next_min_um=float(rf[imin]),
                     residuals_sigma=[float(v) for v in resid], delta_chi2_at=dtab, calibration_t68=cal["t68"], calibration_t95=cal["t95"]),
        calibration=dict(coverage_dchi2_1=cal["coverage_dchi2_1"], coverage_dchi2_3p84=cal["coverage_dchi2_3p84"], t68=cal["t68"], t95=cal["t95"], lam_hat_p=cal["lam_hat_p"],
                         lam_hat_mean=cal["lam_hat_mean"], lam_hat_sd=cal["lam_hat_sd"], n_replicates=int(len(R["mean"])), lam_hat=[float(v) for v in cal["lam_hat"]]),
        replicates=dict(inflation=infl.tolist(), sem_model=sem_model.tolist(), sd_between=sd_between.tolist(), sem_gu=D2["err"].tolist(), overall_mean=float(R["overall"].mean()),
                        overall_sd=float(R["overall"].std()), npairs=float(R["npairs"].mean()), ncells=float(R["ncells"].mean()), mean_pairs_per_bin=R["cnt"].mean(axis=0).tolist(),
                        design=dict(n_datasets=N_SETS2, target_pairs=N_PAIRS2, mean_cells=17.0, min_cells=MIN_CELLS, cv_cells=0.45, spacing_pool_cm=pool2_cm.tolist(), sigma_extra_rad=s_extra)),
        data=dict(r_um=D2["r"].tolist(), y=D2["y"].tolist(), err=D2["err"].tolist(), shuffle=D2["shuffle"].tolist(), baseline=base2),
        profile=dict(lam=lam_g.tolist(), chi2=prof2.tolist(), g=f1["g_profile"]))

    # ------------------------------------------------------------------------------------------
    # 4. Module 2 against module 1
    # ------------------------------------------------------------------------------------------
    say("\nSECTION 4: module 2 against module 1 (module 1 = the primary fit of gu_forward.json; both profiles on the same 2-um lambda grid)")
    sc1 = float(pm1["error_scale"]); iv1 = pm1["intervals"]
    sg1 = 0.5 * (iv1["scaled_68"][1] - iv1["scaled_68"][0]); sg2 = 0.5 * (iv["scaled_68"][1] - iv["scaled_68"][0])
    zdiff = (lam_best2 - lam1) / np.hypot(sg1, sg2)
    sg1r = 0.5 * (iv1["profile_1"][1] - iv1["profile_1"][0]); sg2r = 0.5 * (iv["profile_1"][1] - iv["profile_1"][0])
    zdiff_raw = (lam_best2 - lam1) / np.hypot(sg1r, sg2r)
    say(f"  lambda: module 1 {lam1:.0f} um (68% {iv1['scaled_68']} / 95% {iv1['scaled_95']} with the misfit absorbed; raw 95% {iv1['profile_3p84']}); "
        f"module 2 {lam_best2:.0f} um (68% {iv['scaled_68']} / 95% {iv['scaled_95']} absorbed; raw 95% {iv['profile_3p84']})")
    say(f"  difference lambda_2 - lambda_1 = {lam_best2 - lam1:+.0f} um = {zdiff:+.1f} combined SD with the misfit absorbed (half-widths {sg1:.0f}, {sg2:.0f}); {zdiff_raw:+.1f} with raw half-widths ({sg1r:.0f}, {sg2r:.0f})")
    kap = np.arange(0.50, 1.8001, 0.005)
    ps_primary = pair_stats(lam_g, dict(profile=prof1, error_scale=sc1), dict(profile=prof2, error_scale=sc), kap)
    joint = {t_: dict(lambda_common=ps_primary[t_]["lambda_common"], delta_chi2=ps_primary[t_]["delta_chi2"], p_chi2_1dof=ps_primary[t_]["p"]) for t_ in ("absorbed", "raw")}
    say(f"  COMMON-LAMBDA TEST (sum of the two profiles; Delta-chi2 of the best common lambda over the two separate minima, 1 dof): misfit absorbed: common lambda {joint['absorbed']['lambda_common']:.0f} um, "
        f"Delta-chi2 {joint['absorbed']['delta_chi2']:.2f}, p = {joint['absorbed']['p_chi2_1dof']:.3f}; raw (SEM x inflation only): common lambda {joint['raw']['lambda_common']:.0f} um, Delta-chi2 {joint['raw']['delta_chi2']:.2f}, p = {joint['raw']['p_chi2_1dof']:.4f}")
    pa1, pa2 = prof1 / sc1 ** 2, prof2 / sc ** 2
    pr1, pr2 = prof1, prof2
    ka_abs, kl_abs = kappa_profile(lam_g, pa1, pa2, kap)
    ka_raw, kl_raw = kappa_profile(lam_g, pr1, pr2, kap)
    kbest_abs = float(kap[int(np.argmin(ka_abs))]); kbest_raw = float(kap[int(np.argmin(ka_raw))])
    kiv_abs68 = edges_of(kap, ka_abs, 1.0); kiv_abs95 = edges_of(kap, ka_abs, 3.84)
    kiv_raw68 = edges_of(kap, ka_raw, 1.0); kiv_raw95 = edges_of(kap, ka_raw, 3.84)
    say(f"  LAMBDA_2 = kappa x LAMBDA_1 (the pair of profiles with the ratio imposed, minimised over lambda_1): best kappa {kbest_abs:.2f} (misfit absorbed; 68% {kiv_abs68[0]:.2f}-{kiv_abs68[1]:.2f}, 95% {kiv_abs95[0]:.2f}-{kiv_abs95[1]:.2f}); "
        f"raw: {kbest_raw:.2f} (68% {kiv_raw68[0]:.2f}-{kiv_raw68[1]:.2f}, 95% {kiv_raw95[0]:.2f}-{kiv_raw95[1]:.2f})")
    ktab = []
    for fct, lab in FACTORS:
        dka = float(np.interp(fct, kap, ka_abs)); dkr = float(np.interp(fct, kap, ka_raw))
        ktab.append(dict(kappa=float(fct), label=lab, delta_chi2_absorbed=dka, delta_chi2_raw=dkr, p_absorbed=float(chi2_dist.sf(dka, 1)), p_raw=float(chi2_dist.sf(dkr, 1)),
                         lambda1_at_min_absorbed=float(np.interp(fct, kap, kl_abs)), lambda1_at_min_raw=float(np.interp(fct, kap, kl_raw))))
        say(f"     kappa = {fct:.3f} ({lab}): Delta-chi2 of the two modules together {dka:6.2f} absorbed (p {chi2_dist.sf(dka, 1):.3f}), {dkr:6.2f} raw (p {chi2_dist.sf(dkr, 1):.4f}); best lambda_1 under this ratio {np.interp(fct, kap, kl_abs):.0f} um (absorbed)")

    # calibration of the common-lambda and kappa = 1.4 tests by simulation (parametric bootstrap with explicit anatomical replicate datasets of BOTH modules)
    n_null = Q(400, 40)
    say(f"  SIMULATED NULL DISTRIBUTIONS of the two-module Delta-chi2 ({n_null} replicate datasets per module; module 1 at its own design = gu_forward.run_replicates, module 2 at the module-2 design; "
        f"each replicate fitted with the between-dataset SD as its error, as in replicate_calibration; module-specific amplitude and jitter at the constrained best fit):")
    cal_tests = {}
    for seed_i, (kappa_t, lab) in enumerate(((1.0, "common lambda (kappa 1)"), (1.4, "lambda proportional to spacing (kappa 1.4)"))):
        lam1_s = float(np.interp(kappa_t, kap, kl_abs)); lam2_s = kappa_t * lam1_s
        i1 = int(np.argmin(abs(lam_g - lam1_s))); i2 = int(np.argmin(abs(lam_g - lam2_s)))
        g1s, g2s = float(f1m1["g_profile"][i1]), float(f1["g_profile"][i2])
        t = time.time()
        R1n = GF.run_replicates(n_null, lam1_s, PRIM_SX * lam1_s, 1 - np.sqrt(g1s), "slice+", sigma_extra=s_extra, seed0=4000000 + 100000 * seed_i, placement=pl1)
        R2n = run_replicates_m2(n_null, lam2_s, PRIM_SX * lam2_s, 1 - np.sqrt(g2s), s_extra, pl2, 5000000 + 100000 * seed_i, 17.0, N_SETS2, float(N_PAIRS2), pool2_cm)
        N1p = null_profiles(R1n, cube1); N2p = null_profiles(R2n, cube2)
        dn = np.array([kappa_profile(lam_g, N1p[k], N2p[k], [kappa_t])[0][0] for k in range(n_null)])
        obs_a = float(np.interp(kappa_t, kap, ka_abs)); obs_r = float(np.interp(kappa_t, kap, ka_raw))
        pa_, pr_ = float(np.mean(dn >= obs_a)), float(np.mean(dn >= obs_r))
        cal_tests[f"{kappa_t:g}"] = dict(label=lab, kappa=kappa_t, lambda1_null=lam1_s, lambda2_null=lam2_s, g1_null=g1s, g2_null=g2s, n=int(n_null), null_median=float(np.median(dn)), null_p68=float(np.percentile(dn, 68)),
                                          null_p95=float(np.percentile(dn, 95)), null_p99=float(np.percentile(dn, 99)), observed_absorbed=obs_a, observed_raw=obs_r, p_absorbed=pa_, p_raw=pr_,
                                          p_absorbed_chi2=float(chi2_dist.sf(obs_a, 1)), p_raw_chi2=float(chi2_dist.sf(obs_r, 1)), frac_null_above_3p84=float(np.mean(dn > 3.84)))
        say(f"     {lab}: null at lambda_1 = {lam1_s:.0f}, lambda_2 = {lam2_s:.0f} um (g {g1s:.2f}, {g2s:.2f}): Delta-chi2 median {np.median(dn):.2f}, 68th {np.percentile(dn, 68):.2f}, 95th {np.percentile(dn, 95):.2f} "
            f"(chi-square 1 dof: 0.45, 1.00, 3.84; {100 * np.mean(dn > 3.84):.1f}% of the null above 3.84); observed {obs_a:.2f} absorbed -> p {fmt_p(pa_, n_null)} (nominal {chi2_dist.sf(obs_a, 1):.3f}); "
            f"observed {obs_r:.2f} raw -> p {fmt_p(pr_, n_null)}  ({time.time() - t:.0f} s)")
    OUT["comparison"] = dict(module1=dict(lambda_um=lam1, g=pm1["g"], chi2=pm1["chi2"], dof=pm1["dof"], error_scale=sc1, intervals=iv1, source="gu_forward.json fit_A.primary"),
                             module2=dict(lambda_um=lam_best2, g=f1["g_best"], chi2=f1["chi2_min"], dof=f1["dof"], error_scale=sc, intervals=iv),
                             difference_um=float(lam_best2 - lam1), z_difference_absorbed=float(zdiff), z_difference_raw=float(zdiff_raw), half_widths=dict(m1_absorbed=sg1, m2_absorbed=sg2, m1_raw=sg1r, m2_raw=sg2r),
                             common_lambda_test=joint, simulated_null_tests=cal_tests,
                             kappa=dict(grid=kap.tolist(), delta_chi2_absorbed=ka_abs.tolist(), delta_chi2_raw=ka_raw.tolist(), lambda1_at_min_absorbed=kl_abs.tolist(),
                                        best_absorbed=kbest_abs, best_raw=kbest_raw, interval68_absorbed=kiv_abs68, interval95_absorbed=kiv_abs95, interval68_raw=kiv_raw68,
                                        interval95_raw=kiv_raw95, at_factors=ktab))

    # ------------------------------------------------------------------------------------------
    # 5. Paired robustness arms: the SAME arm applied to module 1 (Fig 4G) and module 2 (Fig S3J); errors = SEM x the module's primary inflation
    # ------------------------------------------------------------------------------------------
    say("\nSECTION 5: paired robustness arms.  Per arm and module: best lambda [raw 95% | misfit-absorbed 95%], g, chi2/dof; then the two-module common-lambda Delta-chi2 (absorbed, p), "
        "best lambda_2/lambda_1 [absorbed 95%], module-2 Delta-chi2 (raw) at 218 / 252 / 306 um")
    t = time.time()
    k2 = build_kernel_serial("slice+", Q(1500, 120), SEED + 13, s_extra, pool2_cm)
    P_uni1 = GF.make_pair_density(np.random.default_rng(SEED + 2), dict(kind="uniform"), n_mod=1500)            # exactly as gu_forward (its own robustness arm)
    MODS = {1: dict(D=D1, infl=infl1, base=base1, P=P1, P_other=P2, P_uni=P_uni1, own=kers["slice+"], b13=False),
            2: dict(D=D2, infl=infl_used, base=base2, P=P2, P_other=P1, P_uni=P2_uni, own=k2, b13=True)}
    ARMS = [("primary: slice+, sigma_x/lambda 0.06", dict()),
            ("slice+, sigma_x/lambda 0", dict(sx=0.0)), ("slice+, sigma_x/lambda 0.12", dict(sx=0.12)), ("slice+, sigma_x/lambda 0.18", dict(sx=0.18)), ("slice+, sigma_x/lambda 0.24", dict(sx=0.24)),
            ("kernel 'slice' (no extra noise)", dict(kern="slice")), ("kernel 'gauss'", dict(kern="gauss")), ("kernel 'perfect'", dict(kern="perfect")),
            ("uniform 410 x 410 um field", dict(layout="uniform")), ("the other module's layout", dict(layout="other")), ("baseline as a data term", dict(align="baseline")),
            ("no inflation (SEM as drawn)", dict(infl=False)), ("bins < 330 um only", dict(mask="lt330")), ("bins > 60 um only", dict(mask="gt60")),
            ("lambda varies between datasets, CV 0.15", dict(het=0.15)), ("lambda varies between datasets, CV 0.30", dict(het=0.30)),
            ("kernel with each module's own spacing pool", dict(kern="own"))]
    GFR = J["fit_A"]["robustness"]
    GF_KEYS = {"primary: slice+, sigma_x/lambda 0.06": "slice+|sx0.06", "slice+, sigma_x/lambda 0": "slice+|sx0.00", "slice+, sigma_x/lambda 0.12": "slice+|sx0.12", "slice+, sigma_x/lambda 0.18": "slice+|sx0.18",
               "slice+, sigma_x/lambda 0.24": "slice+|sx0.24", "kernel 'slice' (no extra noise)": "slice|sx0.06", "kernel 'gauss'": "gauss|sx0.06", "kernel 'perfect'": "perfect|sx0.06",
               "uniform 410 x 410 um field": "uniform_410_field|slice+|sx0.06", "baseline as a data term": "baseline_as_data|slice+|sx0.06", "bins < 330 um only": "bins_below_330um|slice+|sx0.06",
               "lambda varies between datasets, CV 0.15": "lambda_heterogeneity_cv0.15|slice+|sx0.06", "lambda varies between datasets, CV 0.30": "lambda_heterogeneity_cv0.30|slice+|sx0.06"}

    def run_arm(m, spec):
        M = MODS[m]; D = M["D"]
        ker = M["own"] if spec.get("kern", "slice+") == "own" else kers[spec.get("kern", "slice+")]
        P = {"own": M["P"], "uniform": M["P_uni"], "other": M["P_other"]}[spec.get("layout", "own")]
        err = D["err"] * (M["infl"] if spec.get("infl", True) else 1.0)
        n_eff = None
        if spec.get("mask") in ("lt330", "gt60"):
            sel = (D["r"] < 330) if spec["mask"] == "lt330" else (D["r"] > 60)
            err = np.where(sel, err, 1e9); n_eff = int(sel.sum())
        with (Bins13() if M["b13"] else contextlib.nullcontext()):
            cube = GF.build_cube(ker, P, spec.get("sx", PRIM_SX))
        if spec.get("het"):
            cube = GF.het_cube(cube, spec["het"])
        return arm_fit(cube, D["y"], err, M["base"], align=spec.get("align", "scale"), n_eff=n_eff)

    arms = []
    dev_gf = []
    for lab, spec in ARMS:
        a1, a2 = run_arm(1, spec), run_arm(2, spec)
        ps = pair_stats(lam_g, a1, a2, kap)
        arms.append(dict(label=lab, spec=spec, module1=a1, module2=a2, pair=ps))
        if lab in GF_KEYS:                                                    # module-1 arms must reproduce gu_forward's own robustness table
            g_ = GFR[GF_KEYS[lab]]
            dev_gf.append(max(abs(a1["lam_best"] - g_["lam_best"]), abs(a1["lam95"][0] - g_["lam95"][0]), abs(a1["lam95"][1] - g_["lam95"][1]), abs(a1["chi2_min"] - g_["chi2_min"])))
        pa = ps["absorbed"]
        say(f"    {lab:44s} | m1 {a1['lam_best']:4.0f} [{a1['lam95'][0]:.0f}-{a1['lam95'][1]:.0f} | {a1['lam95_absorbed'][0]:.0f}-{a1['lam95_absorbed'][1]:.0f}] g {a1['g_best']:.2f} {a1['chi2_min']:5.1f}/{a1['dof']:<2d}"
            f" | m2 {a2['lam_best']:4.0f} [{a2['lam95'][0]:.0f}-{a2['lam95'][1]:.0f} | {a2['lam95_absorbed'][0]:.0f}-{a2['lam95_absorbed'][1]:.0f}] g {a2['g_best']:.2f} {a2['chi2_min']:5.1f}/{a2['dof']:<2d}"
            f" | joint {pa['delta_chi2']:5.2f} p {pa['p']:.3f} (raw {ps['raw']['delta_chi2']:5.1f}) | kappa {pa['kappa_best']:.2f} [{pa['kappa95'][0]:.2f}-{pa['kappa95'][1]:.2f}]"
            f" | m2 d218 {a2['d218']:5.1f} d252 {a2['d252']:5.1f} d306 {a2['d306']:5.1f}")
    say(f"  (module-1 arms reproduce gu_forward.json's robustness table: max |difference| in lambda, 95% interval ends and chi2 over {len(dev_gf)} matching arms = {max(dev_gf):.1e}; kernel with module-2 spacings: "
        f"fraction of pairs retained {k2['pass_pair_frac']:.3f} against {kers['slice+']['pass_pair_frac']:.3f}, fundamental shell weight cn[m=1] {k2['cn'][0]:+.4f} against {kers['slice+']['cn'][0]:+.4f}; {time.time() - t:.0f} s)")
    assert max(dev_gf) < 1e-6, "module-1 arms differ from gu_forward's robustness table"
    lam2_arms = np.array([x["module2"]["lam_best"] for x in arms]); lam1_arms = np.array([x["module1"]["lam_best"] for x in arms])
    pabs = np.array([x["pair"]["absorbed"]["p"] for x in arms]); praw = np.array([x["pair"]["raw"]["p"] for x in arms])
    kb = np.array([x["pair"]["absorbed"]["kappa_best"] for x in arms])
    say(f"  over the {len(arms)} arms: module 2 lambda {lam2_arms.min():.0f}-{lam2_arms.max():.0f} um (median {np.median(lam2_arms):.0f}), module 1 lambda {lam1_arms.min():.0f}-{lam1_arms.max():.0f} um (median {np.median(lam1_arms):.0f}); "
        f"lambda_2 < lambda_1 in {int(np.sum(lam2_arms < lam1_arms))} arms; best kappa {kb.min():.2f}-{kb.max():.2f}; common-lambda p (absorbed) < 0.05 in {int(np.sum(pabs < 0.05))} arms (median p {np.median(pabs):.3f}), "
        f"raw p < 0.05 in {int(np.sum(praw < 0.05))}; module-2 Delta-chi2(306 um) absorbed > 3.84 in {sum(x['module2']['d306'] / x['module2']['error_scale'] ** 2 > 3.84 for x in arms)} arms, "
        f"Delta-chi2(218 um) absorbed > 3.84 in {sum(x['module2']['d218'] / x['module2']['error_scale'] ** 2 > 3.84 for x in arms)}")
    # leave-one-bin-out: influence of any single bin (e.g. the 285-um point, +3.5 sigma from the module-2 fit) on each module's lambda and on the two-module test (primary arm otherwise)
    loo = {}
    for m in (1, 2):
        M = MODS[m]; D = M["D"]
        with (Bins13() if M["b13"] else contextlib.nullcontext()):
            cube_m = GF.build_cube(kers["slice+"], M["P"], PRIM_SX)
        rows_ = []
        for i in range(len(D["r"])):
            err_i = (D["err"] * M["infl"]).copy(); err_i[i] = 1e9
            a = arm_fit(cube_m, D["y"], err_i, M["base"], n_eff=len(D["r"]) - 1)
            a["dropped_bin_um"] = float(D["r"][i]); rows_.append(a)
        loo[m] = rows_
    prim1, prim2 = arms[0]["module1"], arms[0]["module2"]
    loo_pairs = [(f"module 2 without the {a['dropped_bin_um']:.0f} um bin", pair_stats(lam_g, prim1, a, kap)) for a in loo[2]] + \
                [(f"module 1 without the {a['dropped_bin_um']:.0f} um bin", pair_stats(lam_g, a, prim2, kap)) for a in loo[1]]
    l2 = np.array([a["lam_best"] for a in loo[2]]); l1 = np.array([a["lam_best"] for a in loo[1]])
    pl_ = np.array([ps_["absorbed"]["p"] for _, ps_ in loo_pairs]); kl_ = np.array([ps_["absorbed"]["kappa_best"] for _, ps_ in loo_pairs]); pr_l = np.array([ps_["raw"]["p"] for _, ps_ in loo_pairs])
    i2 = int(np.argmax(np.abs(l2 - prim2["lam_best"]))); i1 = int(np.argmax(np.abs(l1 - prim1["lam_best"]))); ip = int(np.argmax(pl_))
    say(f"  LEAVE-ONE-BIN-OUT (primary arm; errors of the dropped bin set to infinity): module 2 lambda {l2.min():.0f}-{l2.max():.0f} um (largest shift {l2[i2] - prim2['lam_best']:+.0f} um on dropping the "
        f"{loo[2][i2]['dropped_bin_um']:.0f} um bin; without the 285 um bin: {[a['lam_best'] for a in loo[2] if a['dropped_bin_um'] == 285.0][0]:.0f} um); module 1 lambda {l1.min():.0f}-{l1.max():.0f} um "
        f"(largest shift {l1[i1] - prim1['lam_best']:+.0f} um on dropping the {loo[1][i1]['dropped_bin_um']:.0f} um bin); two-module common-lambda p (absorbed) over the {len(loo_pairs)} single-bin removals "
        f"{pl_.min():.3f}-{pl_.max():.3f} (largest, {pl_[ip]:.3f}, for '{loo_pairs[ip][0]}'; {int(np.sum(pl_ < 0.05))} of {len(pl_)} below 0.05); raw p below 0.05 in {int(np.sum(pr_l < 0.05))}; best kappa {kl_.min():.2f}-{kl_.max():.2f}")
    OUT["leave_one_bin_out"] = dict(module1=[{k: v for k, v in a.items() if k != "profile"} for a in loo[1]], module2=[{k: v for k, v in a.items() if k != "profile"} for a in loo[2]],
                                    pairs=[dict(label=lab_, p_absorbed=ps_["absorbed"]["p"], delta_chi2_absorbed=ps_["absorbed"]["delta_chi2"], p_raw=ps_["raw"]["p"], kappa_best_absorbed=ps_["absorbed"]["kappa_best"]) for lab_, ps_ in loo_pairs])
    OUT["robustness_paired"] = [dict(label=x["label"], spec=x["spec"], module1={k: v for k, v in x["module1"].items() if k != "profile"}, module2={k: v for k, v in x["module2"].items() if k != "profile"}, pair=x["pair"]) for x in arms]
    OUT["kernel_module2_spacings"] = dict(n0=k2["n0"], d0=k2["d0"], cn=k2["cn"].tolist(), cd=k2["cd"].tolist(), n_mod=k2["n_mod"], pass_pair_frac=k2["pass_pair_frac"])

    # ------------------------------------------------------------------------------------------
    # 6. Verdict
    # ------------------------------------------------------------------------------------------
    d218a, d252a, d306a = d_abs[0], d_abs[1], d_abs[2]
    d218r, d252r, d306r = d_raw[0], d_raw[1], d_raw[2]
    direction = "shorter" if lam_best2 < lam1 else "longer"
    jt = joint["absorbed"]; c1 = cal_tests["1"]; c14 = cal_tests["1.4"]
    weak = [(x["label"], x["pair"]["absorbed"]["p"]) for x in arms if x["pair"]["absorbed"]["p"] >= 0.05]
    n_sig = len(arms) - len(weak)
    p_cons = max(jt["p_chi2_1dof"], c1["p_absorbed"])                      # the more conservative of the nominal and the simulated absorbed p
    weak_txt = "; ".join(f"{l_} (p {p_:.2f})" for l_, p_ in weak) if weak else "none"
    if p_cons < 0.01 and n_sig >= 0.8 * len(arms):
        grade = "DISTINGUISHABLE"
    elif p_cons < 0.05:
        grade = "WEAKLY DISTINGUISHABLE (borderline)"
    elif c1["p_raw"] < 0.05:
        grade = "MARGINAL"
    else:
        grade = "NOT DISTINGUISHABLE"
    v_main = (f"{grade}: module 2's lambda is {direction} than module 1's ({lam_best2:.0f} against {lam1:.0f} um, ratio {kbest_abs:.2f}, absorbed 95% {kiv_abs95[0]:.2f}-{kiv_abs95[1]:.2f}).  Equality is rejected strongly when only the SEM and the "
              f"replicate inflation are used (raw Delta-chi2 {joint['raw']['delta_chi2']:.1f}, simulated p {fmt_p(c1['p_raw'], c1['n'])}) but only at p = {jt['p_chi2_1dof']:.3f} nominal / {c1['p_absorbed']:.3f} simulated with the misfit absorbed "
              f"(Delta-chi2 {jt['delta_chi2']:.1f}); that test is significant (p < 0.05) in {n_sig} of {len(arms)} paired arms and not in: {weak_txt}")
    k14 = [r for r in ktab if abs(r["kappa"] - 1.4) < 1e-9][0]
    if max(k14["p_absorbed"], c14["p_absorbed"]) < 0.05:
        v_14 = (f"lambda proportional to spacing (kappa 1.4) is REJECTED (module 2 alone at {lam_test[2]:.0f} um: Delta-chi2 {d306a:.1f} absorbed, {d306r:.1f} raw; both modules together with the ratio imposed: Delta-chi2 "
                f"{k14['delta_chi2_absorbed']:.1f} absorbed, p = {k14['p_absorbed']:.3f} nominal, {c14['p_absorbed']:.3f} simulated; {k14['delta_chi2_raw']:.1f} raw, simulated p {fmt_p(c14['p_raw'], c14['n'])})")
    else:
        v_14 = f"kappa 1.4 not rejected at 95% when the misfit is absorbed (Delta-chi2 {k14['delta_chi2_absorbed']:.1f}, p = {k14['p_absorbed']:.2f} nominal, {c14['p_absorbed']:.2f} simulated; raw {k14['delta_chi2_raw']:.1f})"
    say("\n" + "=" * 118 + "\nSUMMARY\n" + "=" * 118)
    say(f"(1) Fig S3J = module 2, {N_PAIRS2} pairs in {N_SETS2} datasets of five mice (legend); 13 bins of 30 um to 375 um; module spacing not stated by Gu (S4J-based inference 0.75-1.2 m against 0.50-0.70 m for module 1; mean successive ratio 1.51).")
    say(f"(2) MODULE 2: lambda = {lam_best2:.0f} um (g {f1['g_best']:.2f}, pi {f1['pi_best']:.2f}; chi2 {f1['chi2_min']:.1f}/{f1['dof']}, error scale {sc:.2f}); raw 68% {iv['profile_1']}, 95% {iv['profile_3p84']}; "
        f"replicate-calibrated 95% {iv['calibrated_95']}; misfit absorbed 68% {iv['scaled_68']}, 95% {iv['scaled_95']} (calibrated {iv['scaled_calibrated_95']}).  Module 1: {lam1:.0f} um (68% {iv1['scaled_68']}, 95% {iv1['scaled_95']} absorbed).")
    say(f"(3) Delta-chi2 of module 2 at module 1's {lam1:.0f} um: raw {d218r:.1f}, absorbed {d218a:.1f}; at {lam_test[1]:.0f} um (1.155x): raw {d252r:.1f}, absorbed {d252a:.1f}; at {lam_test[2]:.0f} um (1.4x): raw {d306r:.1f}, absorbed {d306a:.1f}  "
        f"(module-2 replicate-calibrated 95% threshold {thr95:.1f}; nominal 3.84).")
    say(f"(4) Both modules together: common lambda {joint['absorbed']['lambda_common']:.0f} um, Delta-chi2 {jt['delta_chi2']:.1f} (absorbed; nominal p {jt['p_chi2_1dof']:.3f}, simulated p {c1['p_absorbed']:.3f}) / "
        f"{joint['raw']['delta_chi2']:.1f} (raw; nominal p {joint['raw']['p_chi2_1dof']:.1e}, simulated p {fmt_p(c1['p_raw'], c1['n'])}); lambda_2/lambda_1 = {kbest_abs:.2f} (95% {kiv_abs95[0]:.2f}-{kiv_abs95[1]:.2f} absorbed; {kiv_raw95[0]:.2f}-{kiv_raw95[1]:.2f} raw).")
    say(f"(5) VERDICT: {v_main}; {v_14}.  Robustness over {len(arms)} paired arms: lambda_2 < lambda_1 in {int(np.sum(lam2_arms < lam1_arms))}, absorbed common-lambda p < 0.05 in {int(np.sum(pabs < 0.05))}, raw p < 0.05 in {int(np.sum(praw < 0.05))}.")
    say(f"(6) Arms in which the absorbed common-lambda test does NOT reach p < 0.05: " + weak_txt
        + f".  Best lambda_2/lambda_1 over arms {kb.min():.2f}-{kb.max():.2f}; module 2 shorter than module 1 in {int(np.sum(lam2_arms < lam1_arms))} of {len(arms)} arms.  "
        f"Ratio 1.4 imposed on the two modules: Delta-chi2 (absorbed) > 3.84 in {sum(x['pair']['absorbed']['delta_chi2_kappa14'] > 3.84 for x in arms)} of {len(arms)} arms; module 2 alone at 305 um: "
        f"{sum(x['module2']['d306'] / x['module2']['error_scale'] ** 2 > 3.84 for x in arms)} of {len(arms)}.")
    OUT["answers"] = dict(verdict=v_main, kappa_1p4=v_14, lambda_module2=lam_best2, lambda_module1=lam1, direction=direction, delta_chi2=dtab, common_lambda=joint, kappa_best_absorbed=kbest_abs,
                          kappa_95_absorbed=kiv_abs95, kappa_95_raw=kiv_raw95, arms=dict(n=len(arms), lambda2_range=[float(lam2_arms.min()), float(lam2_arms.max())], lambda1_range=[float(lam1_arms.min()), float(lam1_arms.max())],
                          n_lambda2_lt_lambda1=int(np.sum(lam2_arms < lam1_arms)), n_p_absorbed_lt_0p05=int(np.sum(pabs < 0.05)), n_p_raw_lt_0p05=int(np.sum(praw < 0.05)), kappa_best_range=[float(kb.min()), float(kb.max())]),
                          criteria="common-lambda test: Delta-chi2 of the best common lambda over the two separate minima (profiles divided by their own error_scale^2 for 'absorbed'), chi-square 1 dof for the nominal p, "
                                   "simulated p from explicit replicate datasets of both modules; kappa test: the same with lambda_2 = kappa lambda_1 imposed")

    # ------------------------------------------------------------------------------------------
    # 7. Figure and json
    # ------------------------------------------------------------------------------------------
    curves2 = [model_at(kers["slice+"], P2, l_, D2["y"], D2["err"] * infl_used, base2) for l_ in (lam_best2, lam_test[0], lam_test[2])]
    curve1 = model_at(kers["slice+"], P1, lam1, D1["y"], D1["err"] * infl1, base1, bins13=False)
    FIGD = dict(curves2=curves2, curve1=curve1, D1=D1, D2=D2, base1=base1, base2=base2, lam_g=lam_g, prof1=prof1, prof2=prof2, sc1=sc1, sc=sc, iv1=iv1, iv=iv, lam1=lam1, lam2=lam_best2, lam_test=lam_test,
                d_raw=d_raw, d_abs=d_abs, arms=arms, joint=joint, cal_tests=cal_tests, kbest_abs=kbest_abs, kiv_abs95=kiv_abs95, f1=f1, PRIM_SX=PRIM_SX)
    make_figure(out_png, FIGD)
    OUT["meta"]["runtime_s"] = time.time() - T0
    json.dump(GF.json_clean(OUT), open(out_json, "w"), indent=1)
    GF.close_pool()
    say(f"\nDONE in {(time.time() - T0) / 60:.1f} min; wrote {os.path.basename(out_json)} / .png / .log")
    GF.LOGF.close()


# ---------------------------------------------------------------------------------------------
# figure (palette: validated categorical slots 1 (blue = module 1) and 2 (orange = module 2); text in ink tokens; hairline solid grid)
# ---------------------------------------------------------------------------------------------
def make_figure(path, F):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    C1, C2 = "#2a78d6", "#eb6834"                                            # module 1, module 2 (categorical slots 1, 2)
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "axes.facecolor": SURF, "figure.facecolor": SURF, "savefig.facecolor": SURF, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
                         "axes.axisbelow": True, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
    D1, D2 = F["D1"], F["D2"]
    lam_g, prof1, prof2, sc1, sc = F["lam_g"], F["prof1"], F["prof2"], F["sc1"], F["sc"]
    lam1, lam2 = F["lam1"], F["lam2"]
    fig, ax = plt.subplots(2, 2, figsize=(13.4, 9.8))

    # (A) module 2 data and fits ------------------------------------------------------------------------------
    a = ax[0, 0]
    a.errorbar(D2["r"], D2["y"], yerr=D2["err"], fmt="none", ecolor=C2, elinewidth=1.2, capsize=2.2, capthick=1.0, zorder=3)
    a.plot(D2["r"], D2["y"], "o", ms=6.5, mfc=C2, mec=SURF, mew=1.5, zorder=4, label="module 2, Gu Fig S3J (1,536 pairs; mean $\\pm$ SEM as drawn)")
    a.plot(D2["r"], D2["shuffle"], "-", c=AXIS, lw=2.0, zorder=2, label=f"shuffled mean (all-pair mean {F['base2']:.3f})")
    cv = F["curves2"]
    for cu, col, ls, lw, lab in ((cv[0], C2, "-", 2.4, f"best fit: $\\lambda$ = {lam2:.0f} $\\mu$m (g {cv[0]['g']:.2f})"),
                                 (cv[1], C1, "--", 2.0, f"module 1's $\\lambda$ = {cv[1]['lam']:.0f} $\\mu$m, amplitude refitted ($\\Delta\\chi^2$ {F['d_raw'][0]:.1f} raw, {F['d_abs'][0]:.1f} absorbed)"),
                                 (cv[2], INK2, ":", 2.0, f"1.4 x module 1: $\\lambda$ = {cv[2]['lam']:.0f} $\\mu$m, refitted ($\\Delta\\chi^2$ {F['d_raw'][2]:.1f} raw, {F['d_abs'][2]:.1f} absorbed)")):
        a.plot(cu["r"], cu["y"], ls, c=col, lw=lw, zorder=3, label=lab)
    a.set_xlim(0, 430); a.set_ylim(0.255, 0.465)
    a.set_xlabel("physical distance ($\\mu$m)"); a.set_ylabel("mean phase distance (unit-rhombus units)")
    a.set_title("(A) Module 2: data, best fit and module 1's wavelength", fontsize=10, loc="left", color=INK)
    a.legend(fontsize=7.4, loc="upper left", handlelength=2.6, labelcolor=INK2)

    # (B) chi2 profiles ---------------------------------------------------------------------------------------
    b = ax[0, 1]
    b.axhline(1, c=AXIS, lw=0.9); b.axhline(3.84, c=AXIS, lw=0.9)
    b.text(357, 1.06, "1", color=MUTED, fontsize=7.5, ha="right", va="bottom"); b.text(357, 3.90, "3.84", color=MUTED, fontsize=7.5, ha="right", va="bottom")
    b.axvspan(*F["iv"]["scaled_calibrated_95"], color=C2, alpha=0.10, lw=0)
    b.axvspan(*F["iv1"]["scaled_calibrated_95"], color=C1, alpha=0.08, lw=0)
    b.plot(lam_g, prof2 - prof2.min(), "-", c=C2, lw=1.2, alpha=0.9, label="module 2, SEM x inflation (raw)")
    b.plot(lam_g, (prof2 - prof2.min()) / sc ** 2, "-", c=C2, lw=2.4, label=f"module 2, misfit absorbed (errors x {sc:.2f})")
    b.plot(lam_g, (prof1 - prof1.min()) / sc1 ** 2, "-", c=C1, lw=2.4, label=f"module 1 (Fig 4G), misfit absorbed (errors x {sc1:.2f})")
    for l_, lab in zip(F["lam_test"][:3], ("218", "252", "305")):
        b.axvline(l_, c=MUTED, lw=0.8, ymax=0.05)
        b.text(l_, 0.18, lab, color=MUTED, fontsize=7.5, ha="center", va="bottom")
    b.set_xlim(60, 360); b.set_ylim(0, 12)
    b.set_xlabel("$\\lambda$ ($\\mu$m)"); b.set_ylabel("profile $\\chi^2$ minus minimum (amplitude profiled out)")
    b.set_title("(B) Wavelength profiles; bands: calibrated 95%, misfit absorbed", fontsize=10, loc="left", color=INK)
    b.legend(fontsize=7.6, loc="upper center", handlelength=2.6, labelcolor=INK2)

    # (C) both modules: deviation from the shuffled mean, with the fits --------------------------------------------
    c = ax[1, 0]
    c.axhline(0, c=AXIS, lw=1.2)
    for D, col, cu, lam_, tag in ((D1, C1, F["curve1"], lam1, "module 1 (Fig 4G)"), (D2, C2, cv[0], lam2, "module 2 (Fig S3J)")):
        c.errorbar(D["r"], D["y"] - D["shuffle"], yerr=D["err"], fmt="none", ecolor=col, elinewidth=1.0, capsize=2.0, zorder=3, alpha=0.9)
        c.plot(D["r"], D["y"] - D["shuffle"], "o", ms=5.8, mfc=col, mec=SURF, mew=1.4, zorder=4, label=f"{tag}: data minus shuffled mean")
        c.plot(cu["r"], cu["y"] - cu["base"], "-", c=col, lw=2.2, zorder=3, label=f"{tag}: best fit $\\lambda$ = {lam_:.0f} $\\mu$m")
    c.set_xlim(0, 490); c.set_ylim(-0.085, 0.085)
    c.set_xlabel("physical distance ($\\mu$m)"); c.set_ylabel("mean phase distance minus shuffled mean")
    c.set_title("(C) The two modules on one axis", fontsize=10, loc="left", color=INK)
    c.legend(fontsize=7.4, loc="upper left", ncol=1, handlelength=2.6, labelcolor=INK2)

    # (D) paired robustness forest: the same arm applied to both modules ------------------------------------------
    d = ax[1, 1]
    ARM_LABELS = {"primary: slice+, sigma_x/lambda 0.06": "primary: slice+, sx/$\\lambda$ 0.06", "slice+, sigma_x/lambda 0": "slice+, sx/$\\lambda$ 0", "slice+, sigma_x/lambda 0.12": "slice+, sx/$\\lambda$ 0.12",
                  "slice+, sigma_x/lambda 0.18": "slice+, sx/$\\lambda$ 0.18", "slice+, sigma_x/lambda 0.24": "slice+, sx/$\\lambda$ 0.24", "kernel 'slice' (no extra noise)": "kernel 'slice'", "kernel 'gauss'": "kernel 'gauss'",
                  "kernel 'perfect'": "kernel 'perfect'", "uniform 410 x 410 um field": "uniform 410 x 410 $\\mu$m field", "the other module's layout": "the other module's layout", "baseline as a data term": "baseline as a data term",
                  "no inflation (SEM as drawn)": "no inflation (SEM as drawn)", "bins < 330 um only": "bins < 330 $\\mu$m only", "bins > 60 um only": "bins > 60 $\\mu$m only",
                  "lambda varies between datasets, CV 0.15": "$\\lambda$ varies, CV 0.15", "lambda varies between datasets, CV 0.30": "$\\lambda$ varies, CV 0.30", "kernel with each module's own spacing pool": "own spacing-pool kernels"}
    arms = F["arms"]
    n_arm = len(arms)
    ys = np.arange(n_arm)[::-1].astype(float)
    for y_, x in zip(ys, arms):
        for off, key, col in ((0.17, "module2", C2), (-0.17, "module1", C1)):
            a_ = x[key]
            d.plot(a_["lam95_absorbed"], [y_ + off, y_ + off], "-", c=col, lw=4.2, alpha=0.28, solid_capstyle="butt")
            d.plot(a_["lam95"], [y_ + off, y_ + off], "-", c=col, lw=1.3)
            d.plot([a_["lam_best"]], [y_ + off], "o", ms=4.8, mfc=col, mec=SURF, mew=1.0, zorder=4)
        pa = x["pair"]["absorbed"]["p"]
        d.text(398, y_, f"{pa:.2f}" if pa >= 0.01 else f"{pa:.3f}", color=INK2, fontsize=7.4, ha="right", va="center")
    for l_ in F["lam_test"][1:3]:
        d.axvline(l_, c=MUTED, lw=0.8, ymax=0.97)
    d.set_yticks(ys); d.set_yticklabels([ARM_LABELS.get(x["label"], x["label"]) for x in arms], fontsize=7.3, color=INK2)
    d.set_xlim(60, 400); d.set_ylim(-0.7, n_arm - 0.2)
    d.text(398, n_arm - 0.05, "common-$\\lambda$ p\n(absorbed, nominal)", color=MUTED, fontsize=7.2, ha="right", va="bottom")
    d.text(F["lam_test"][1] + 2, -0.62, "252", color=MUTED, fontsize=7.2, ha="left", va="center"); d.text(F["lam_test"][2] + 2, -0.62, "305", color=MUTED, fontsize=7.2, ha="left", va="center")
    d.set_xlabel("best $\\lambda$ ($\\mu$m); orange = module 2, blue = module 1\nthin bar = raw 95%, wide bar = misfit-absorbed 95%")
    d.set_title("(D) The same arm applied to both modules", fontsize=10, loc="left", color=INK)
    d.grid(axis="y", visible=False)
    fig.suptitle("Does the wavelength fitted to Gu et al. (2018) differ in module 2?  Fig S3J (1,536 pairs, 11 datasets) against Fig 4G (10,246 pairs, 17 datasets)", fontsize=11.5, y=0.995, color=INK)
    jt, c1, c14 = F["joint"], F["cal_tests"]["1"], F["cal_tests"]["1.4"]
    cap = (f"Both modules together (each profile divided by its own misfit scale), common $\\lambda$: $\\Delta\\chi^2$ = {jt['absorbed']['delta_chi2']:.1f} absorbed (simulated p {fmt_p(c1['p_absorbed'], c1['n'])}, nominal {jt['absorbed']['p_chi2_1dof']:.3f}), "
           f"{jt['raw']['delta_chi2']:.1f} raw (simulated p {fmt_p(c1['p_raw'], c1['n'])});   best $\\lambda_2/\\lambda_1$ = {F['kbest_abs']:.2f} (95%: {F['kiv_abs95'][0]:.2f}-{F['kiv_abs95'][1]:.2f}).\n"
           f"Ratio $\\lambda_2/\\lambda_1$ = 1.4 imposed: $\\Delta\\chi^2$ = {c14['observed_absorbed']:.1f} absorbed (simulated p {fmt_p(c14['p_absorbed'], c14['n'])}), {c14['observed_raw']:.1f} raw (simulated p {fmt_p(c14['p_raw'], c14['n'])}).   "
           f"Module 2 alone at 305 $\\mu$m: $\\Delta\\chi^2$ = {F['d_abs'][2]:.1f} absorbed, {F['d_raw'][2]:.1f} raw.")
    fig.text(0.5, 0.006, cap, ha="center", va="bottom", fontsize=8.0, color=INK2, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.045, 1, 0.975))
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
