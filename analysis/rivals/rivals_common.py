"""Shared machinery for the rival accounts of the published curves.

Shared machinery for the rival accounts of the published curves (Figures 4B to 4E and S9D to S9F; Methods, Rival accounts of the
published curves). Nothing here writes outside OUT_DIR.

The forward models of the paper (`heys_forward.py`, `gu_forward.py`, `gu_module2_fit.py`) are imported and their functions called as
they are (importing them reads files only). Their expected curves have the form

    E[statistic | r] = Num(r) / Den(r),   Num = n0 + sum_m cn_m C_m(r),   Den = d0 + sum_m cd_m C_m(r),

where m = n1^2 + n1 n2 + n2^2 labels the harmonics of the pair's two-dimensional phase difference, the coefficients (n0, d0, cn, cd) are the
stored kernels of each measurement, and C_m(r) = E[cos(n . dphi) | r] is the only place where the ACCOUNT of how phase is laid out in the
tissue enters.  The periodic map of the paper has C_m(r) = g exp(-m a^2) J0(2 pi sqrt(m) r / lambda), with g = (1 - pi)^2 the share of pairs
in which both cells follow the map and a = 2 pi 0.06 the scatter of each cell's phase about the map (sigma_x = 0.06 lambda).

Every account here is a smooth map of tissue position onto grid phase plus the same scatter and the same share of unmapped cells:

    C_m(r) = g exp(-m a^2) c(sqrt(m) r),

and the accounts differ only in the profile c of the fundamental (c(0) = 1):
    none       c = 0                                           (a) no map
    gauss      c = exp(-r^2 / 2 xi^2)                          (b) similarity of nearby cells that falls off smoothly, one length
    exp        c = exp(-r / ell)                               (b') the same with an exponential fall
    damped     c = J0(2 pi r / lam) exp(-r^2 / 2 (kappa lam)^2)  (c) kappa = 0.5: nearby similarity, a surround near 0.6 lam, no recovery
    ricker     c = (1 - r^2 / 2 s^2) exp(-r^2 / 2 s^2)          (c') Mexican hat (second derivative of a Gaussian), shallow surround
    dog        c = [4 exp(-2 r^2 / s^2) - exp(-r^2 / 2 s^2)] / 3  (c'') Mexican hat with the shape of the coupling K of the model (sigma_e = sigma_i / 2)
    periodic   c = J0(2 pi r / lam)                            (d) the periodic map of the manuscript
The rule c(sqrt(m) r) for the higher harmonics is exact for any map that is locally linear (phase offset proportional to displacement), which
all of these are: a profile with a non-negative two-dimensional spectrum is the average of J0(q r) over a distribution of local spatial
frequencies q, and the harmonic m of such a map has frequency sqrt(m) q.  'gauss', 'damped' and 'periodic' are one family: a lattice map of
wavelength lam whose phase wanders smoothly with a correlation length xi (xi = infinity gives 'periodic', lam = infinity gives 'gauss').
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
import numpy as np
from scipy.special import j0

import heys_forward as HF                     # noqa: E402  (read-only import)
import gu_forward as GF                       # noqa: E402
import gu_module2_fit as M2                   # noqa: E402  (functions only; main() is guarded)

SEED_GU = 20261028
A_SCATTER = 2 * np.pi * 0.06                  # scatter of each cell's phase about the map, radians per wave (sigma_x = 0.06 lambda in the manuscript)
A2 = A_SCATTER ** 2
KAPPA_C = 0.5                                 # envelope width of the single-surround account (c), in wavelengths
J_HEYS = json.load(open(paths.rec("heys_forward.json")))
J_GU = json.load(open(paths.rec("gu_forward.json")))
J_M2 = json.load(open(paths.rec("gu_module2_fit.json")))


def out_path(name):
    return paths.out("fig4_rivals", name)


def rec_path(*parts):
    return paths.rec("fig4_rivals", *parts)


def jdump(obj, name):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (float, np.floating)):
            v = float(o)
            return v if np.isfinite(v) else None
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    json.dump(clean(obj), open(out_path(name), "w"), indent=1)


# ---------------------------------------------------------------------------------------------
# profiles of the fundamental
# ---------------------------------------------------------------------------------------------
def profile(account, x, th):
    """c(x) for distances x (um, any shape) and shape parameters th (dict)."""
    x = np.asarray(x, float)
    if account == "none":
        return np.zeros_like(x)
    if account == "periodic":
        return j0(2 * np.pi * x / th["lam"])
    if account == "gauss":
        return np.exp(-x ** 2 / (2 * th["xi"] ** 2))
    if account == "exp":
        return np.exp(-x / th["ell"])
    if account == "damped":
        xi = th["kappa"] * th["lam"]
        return j0(2 * np.pi * x / th["lam"]) * np.exp(-x ** 2 / (2 * xi ** 2))
    if account == "ricker":
        u = x ** 2 / (2 * th["s"] ** 2)
        return (1 - u) * np.exp(-u)
    if account == "dog":
        s = th["s"]
        return (4 * np.exp(-2 * x ** 2 / s ** 2) - np.exp(-x ** 2 / (2 * s ** 2))) / 3.0
    raise ValueError(account)


ACCOUNTS = {   # name -> (label, free shape parameter, grid, number of free parameters including the amplitude)
    "none": dict(label="(a) no map", par=None, grid=None, k=0),
    "gauss": dict(label="(b) smooth fall, Gaussian", par="xi", grid=np.arange(6.0, 301.0, 1.0), k=2),
    "exp": dict(label="(b') smooth fall, exponential", par="ell", grid=np.arange(4.0, 301.0, 1.0), k=2),
    "damped": dict(label="(c) single surround (envelope 0.5 wavelengths)", par="lam", grid=np.arange(60.0, 501.0, 2.0), k=2, fixed=dict(kappa=KAPPA_C)),
    "ricker": dict(label="(c') Mexican hat (Ricker)", par="s", grid=np.arange(10.0, 251.0, 1.0), k=2),
    "dog": dict(label="(c'') Mexican hat (shape of the coupling)", par="s", grid=np.arange(10.0, 251.0, 1.0), k=2),
    "periodic": dict(label="(d) periodic map", par="lam", grid=np.arange(60.0, 501.0, 2.0), k=2),
}
G_FINE = np.round(np.arange(0.0, 1.0001, 0.005), 4)


# ---------------------------------------------------------------------------------------------
# the three published curves with everything the fits need
# ---------------------------------------------------------------------------------------------
_CURVES = {}


def get_curve(name):
    """name in ('heys', 'gu1', 'gu2').  Returns a dict: kind, r, y, err (drawn SEM x the manuscript's inflation), sem (as drawn), kernel (n0, d0, cn, cd),
    shells, P (pair-distance density per 1-um bin), base (shuffled level / all-pair mean that the model is aligned to), edges (Gu bins)."""
    if name in _CURVES:
        return _CURVES[name]
    if name == "heys":
        data = HF.load_heys_data(HF.DIGITISED_CSV, "curve30", verbose=False)
        coef = HF.coef_from_json(J_HEYS["kernels"]["primary"])
        infl = dict(r=np.array(J_HEYS["replicates"]["X_thin"]), f=np.array(J_HEYS["replicates"].get("inflation_used", J_HEYS["replicates"]["inflation"])))
        scale = np.interp(data["r"], infl["r"], infl["f"])
        P = HF.get_pair_p()
        c = dict(name=name, kind="heys", label="Heys et al. (2014)", r=np.asarray(data["r"], float), y=np.asarray(data["y"], float), sem=np.asarray(data["err"], float),
                 err=np.asarray(data["err"], float) * scale, n0=float(coef[0]), d0=float(coef[1]), cn=np.asarray(coef[2], float), cd=np.asarray(coef[3], float),
                 shells=np.asarray(HF.SHELLS, float), P=P, rgrid=np.arange(P.shape[0]) + 0.5, base=float(data["baseline"]),
                 idx=np.array([int(np.argmin(abs(HF.CENTRES - x))) for x in data["r"]]), orig_lam_grid=HF.LAM_GRID, orig_g_grid=HF.G_GRID)
    elif name == "gu1":
        D = GF.load_gu_data()
        ker = M2.kernels_from_json(J_GU)["slice+"]
        pl = dict(J_GU["placement"]["best"])
        P = GF.make_pair_density(np.random.default_rng(SEED_GU + 1), pl, n_mod=3000)
        w = GF.pair_fractions(P)
        base = float((w * D["shuffle"]).sum())
        infl = np.maximum(np.array(J_GU["fit_A"]["replicates"]["inflation"]), 1.0)
        c = dict(name=name, kind="gu", label="Gu et al. (2018), smallest modules", r=np.asarray(D["r"], float), y=np.asarray(D["y"], float), sem=np.asarray(D["err"], float),
                 err=np.asarray(D["err"], float) * infl, n0=ker["n0"], d0=ker["d0"], cn=ker["cn"], cd=ker["cd"], shells=np.asarray(GF.SHELLS, float), P=P,
                 rgrid=np.arange(len(P)) + 0.5, base=base, edges=np.asarray(GF.BIN_EDGES, float), shuffle=np.asarray(D["shuffle"], float), placement=pl,
                 pair_fractions=w, orig_lam_grid=GF.LAM_GRID, orig_g_grid=GF.G_GRID)
    elif name == "gu2":
        D = M2.load_s3j()
        ker = M2.kernels_from_json(J_GU)["slice+"]
        pl = dict(J_M2["placement"]["best"])
        P = GF.make_pair_density(np.random.default_rng(M2.SEED2 + 1), pl, n_mod=3000)
        with M2.Bins13():
            w = GF.pair_fractions(P)
        base = float((w * D["shuffle"]).sum())
        infl = np.maximum(np.array(J_M2["fit_module2"]["replicates"]["inflation"]), 1.0)
        c = dict(name=name, kind="gu", label="Gu et al. (2018), next-larger modules", r=np.asarray(D["r"], float), y=np.asarray(D["y"], float), sem=np.asarray(D["err"], float),
                 err=np.asarray(D["err"], float) * infl, n0=ker["n0"], d0=ker["d0"], cn=ker["cn"], cd=ker["cd"], shells=np.asarray(GF.SHELLS, float), P=P,
                 rgrid=np.arange(len(P)) + 0.5, base=base, edges=np.asarray(M2.EDGES2, float), shuffle=np.asarray(D["shuffle"], float), placement=pl,
                 pair_fractions=w, orig_lam_grid=GF.LAM_GRID, orig_g_grid=GF.G_GRID)
    else:
        raise ValueError(name)
    _CURVES[name] = c
    return c


# ---------------------------------------------------------------------------------------------
# expected curves
# ---------------------------------------------------------------------------------------------
def shell_sums(curve, account, th, r=None, a2=A2):
    """S_n(r) = sum_m cn_m exp(-m a^2) c(sqrt(m) r), S_d(r) likewise, on the 1-um grid of the curve (or at r)."""
    r = curve["rgrid"] if r is None else np.asarray(r, float)
    m = curve["shells"]
    C = profile(account, np.sqrt(m)[None, :] * r[:, None], th) * np.exp(-m * a2)[None, :]
    return C @ curve["cn"], C @ curve["cd"]


def raw_parts(curve, Sn, Sd, g):
    """Un-aligned expectations for amplitudes g (array): for 'heys' the window ratios at the data points and the all-pair mean; for 'gu' the
    binned means and the all-pair mean.  Returns (W, ball) with W of shape (len(g), n_data)."""
    g = np.atleast_1d(np.asarray(g, float))
    num = curve["n0"] + g[:, None] * Sn[None, :]
    den = curve["d0"] + g[:, None] * Sd[None, :]
    P = curve["P"]
    if curve["kind"] == "heys":
        nbin = P.shape[0]
        pw = P * (np.arange(nbin) >= 20)
        ball = (pw * num).sum(-1) / (pw * den).sum(-1)
        z = np.zeros((len(g), 1))
        cn = np.concatenate([z, np.cumsum(pw * num, axis=-1)], axis=-1)
        cd = np.concatenate([z, np.cumsum(pw * den, axis=-1)], axis=-1)
        c = HF.CENTRES.astype(int)[curve["idx"]]
        W = (cn[:, c + 15] - cn[:, c - 15]) / (cd[:, c + 15] - cd[:, c - 15])
        return W, ball
    e = curve["edges"].astype(int)
    z = np.zeros((len(g), 1))
    cn = np.concatenate([z, np.cumsum(P * num, axis=-1)], axis=-1)
    cd = np.concatenate([z, np.cumsum(P * den, axis=-1)], axis=-1)
    W = (cn[:, e[1:]] - cn[:, e[:-1]]) / (cd[:, e[1:]] - cd[:, e[:-1]])
    return W, cn[:, -1] / cd[:, -1]


def align(curve, W, ball, base=None):
    """Baseline alignment exactly as in the manuscript: Heys, rho' = q + (1 - q) rho with q set so that the model's mean over all pairs equals the
    shuffled level (q clipped to [-0.2, 0.5] as in heys_forward._expected_core); Gu, model scaled to the mean over all pairs."""
    base = curve["base"] if base is None else base
    if curve["kind"] == "heys":
        q = np.clip((base - ball) / (1.0 - ball), -0.2, 0.5)
        return q[..., None] + (1 - q[..., None]) * W
    return W * (base / ball)[..., None]


def build_table(curve, account, grid=None, g_grid=G_FINE, fixed=None):
    """Un-aligned expectation table over (shape parameter, amplitude): dict(par, g, W (n_par, n_g, n_data), ball (n_par, n_g))."""
    spec = ACCOUNTS[account]
    if account == "none":
        W, ball = raw_parts(curve, np.zeros_like(curve["rgrid"]), np.zeros_like(curve["rgrid"]), [0.0])
        return dict(account=account, par=np.array([np.nan]), g=np.array([0.0]), W=W[None], ball=ball[None])
    grid = spec["grid"] if grid is None else np.asarray(grid, float)
    fx = dict(spec.get("fixed", {})); fx.update(fixed or {})
    Ws, Bs = [], []
    for v in grid:
        th = dict(fx); th[spec["par"]] = float(v)
        Sn, Sd = shell_sums(curve, account, th)
        W, ball = raw_parts(curve, Sn, Sd, g_grid)
        Ws.append(W); Bs.append(ball)
    return dict(account=account, par=grid, g=np.asarray(g_grid, float), W=np.array(Ws), ball=np.array(Bs), fixed=fx)


def fit_table(curve, tab, y=None, err=None, base=None, mask=None):
    """Chi-square over the table; returns the best fit, the profile over the shape parameter and the prediction at the best fit.
    mask: boolean array of data points to USE (others ignored)."""
    y = curve["y"] if y is None else np.asarray(y, float)
    err = curve["err"] if err is None else np.asarray(err, float)
    pred = align(curve, tab["W"], tab["ball"], base)
    z = (y - pred) / err
    if mask is not None:
        z = z[..., np.asarray(mask, bool)]
    chi = (z ** 2).sum(-1)
    jg = chi.argmin(axis=1)
    prof = chi[np.arange(chi.shape[0]), jg]
    i0 = int(prof.argmin())
    return dict(account=tab["account"], par=float(tab["par"][i0]), g=float(tab["g"][jg[i0]]), chi2=float(prof[i0]), pred=pred[i0, jg[i0]], profile=prof, g_profile=tab["g"][jg],
                i_par=i0, i_g=int(jg[i0]), at_edge=bool(len(prof) > 1 and (i0 == 0 or i0 == len(prof) - 1)), g_at_bound=bool(tab["g"][jg[i0]] >= tab["g"][-1] - 1e-9 and len(tab["g"]) > 1))


def fine_curve(curve, account, th, g, r=None, base=None):
    """Expected statistic against distance at the fitted parameters, aligned as the fit aligns it (for drawing): the plain ratio Num/Den at each r
    (Gu) or the 30-um moving window (Heys), on a fine distance axis."""
    Sn, Sd = (np.zeros_like(curve["rgrid"]),) * 2 if account == "none" else shell_sums(curve, account, th)
    num = curve["n0"] + g * Sn; den = curve["d0"] + g * Sd
    P = curve["P"]; base = curve["base"] if base is None else base
    if curve["kind"] == "heys":
        nbin = P.shape[0]; pw = P * (np.arange(nbin) >= 20)
        ball = (pw * num).sum() / (pw * den).sum()
        q = float(np.clip((base - ball) / (1.0 - ball), -0.2, 0.5))
        cn = np.r_[0.0, np.cumsum(pw * num)]; cd = np.r_[0.0, np.cumsum(pw * den)]
        c = HF.CENTRES.astype(int)
        return HF.CENTRES.astype(float), q + (1 - q) * (cn[c + 15] - cn[c - 15]) / (cd[c + 15] - cd[c - 15])
    ball = (P * num).sum() / (P * den).sum()
    rr = curve["rgrid"]
    return rr, (num / den) * (base / ball)


def true_similarity(account, th, g, r, a2=A2):
    """Expected cosine similarity of the TRUE phases of two cells at distance r (mean over the three waves), g exp(-a^2) c(r)."""
    return g * np.exp(-a2) * profile(account, r, th)
