"""Forward model of Heys et al. (2014) Figure 4B and 4C on the periodic phase map (Figures 4B to 4E, S9).

Forward model of Heys, Rangarajan and Dombeck (2014, Neuron 84:1079), Figure 4B and 4C, run on the periodic grid-phase map of
`micromap_model.py` (Figures 4B to 4E and S9D to S9F; Methods, Forward models of published data, and Heys forward model).

Why. `micromap_model.py` approximated Heys's statistic by the cosine of the phase difference. Heys et al. did not measure phase. They
correlated the mean DF/F against track position traces of pairs of classified grid cells recorded while mice ran a 4 or 5 m virtual
linear track. This script simulates that experiment.

What is correlated (from the paper; journal page numbers). Pairwise Pearson correlations of the mean DF/F against track position
traces (5 cm bins, significant-transient-only traces; p.1088), for pairs of neurons more than 20 um apart (distance between the
centroids of the regions of interest), shown as a moving average over a 30 um window and as 10 um bins (p.1088); the shuffle
reassigns the mean trace of a different grid cell within each imaging field, 1,000 times (p.1084, p.1088). The sample is 16 fields in
7 mice and 259 grid cells (16 +/- 7 per field, range 9 to 34), on a 4 or 5 m track, 20.4 +/- 7.2 traversals per recording at 24.0 +/-
6.9 cm/s, fields of view of 380 to 450 x 300 to 370 um (eight similar fields of 375 +/- 7 x 298 +/- 5 um; p.1080, p.1082, p.1087). The
grid-cell classifier of Domnisoru et al. (2013) is described on p.1088 (5 cm bins; in-field bins above a 1,000-fold shuffle at
p >= 0.85, at least three adjacent such bins with a transient on at least 20% of traversals; out-of-field bins at p <= 0.25; a grid
cell needs at least three in/out transitions, an in-field mean at least twice the out-of-field mean, at least 30% of bins assigned and
a widest field under 100 cm; the traces are smoothed by a three-point Gaussian). Single-cell statistics (pp.1080 to 1082, Figures 2, S1
and S2): field width 44 +/- 24 cm, 0.5 +/- 0.1 fields per metre, 58% of traversals with a transient fire in a single field and 42% in
several, about 28 significant transients per grid cell per 10,000 frames, amplitude 83 +/- 63% DF/F, duration 5.0 +/- 4.7 s. The
track pattern is a linear slice through the cell's two-dimensional grid pattern, so high or low correlations arise from in- or
out-of-phase grid cells (p.1085).

Model (per imaging field, one grid module sharing one track slice).
  1. Cells are placed uniformly in a 375 x 298 um field (or one of 380 to 450 x 300 to 370 um); each cell's two-dimensional grid phase
     (phi1, phi2) comes from `micromap_model.measure()` (periodic map of wavelength lambda, somatic jitter sigma_x, random-phase
     fraction pi; phase-estimation noise sigma_phi = 0 here, because no phase is estimated in Heys's experiment).
  2. The cell's two-dimensional rate map is a hexagonal lattice of Gaussian fields (spacing a_g, field standard deviation s a_g) offset
     by its phase: G(x) = sum_K g_K cos(K.x - n1 phi1 - n2 phi2). The mouse runs a straight one-dimensional slice (orientation theta
     and start offset shared by the module), giving an exact Fourier-series profile.
  3. 20 +/- 7 traversals at 24 +/- 7 cm/s: detected calcium transients are Poisson events with rate r_peak G, gamma-distributed
     amplitudes (CV 0.76) and exponential decay (tau, in time); 5 cm bins.
  4. The classifier is applied to the simulated traces (the shuffle null replaced by its Gaussian analytic equivalent) and only
     passing cells are kept, as the experimental sample is grid-classified.
  5. The statistic is computed as Heys et al. did; a common-mode term (fraction q of variance shared by all cells) is added so that
     the model's own shuffle level equals the measured 0.05 (rho_obs = q + (1 - q) rho).
The activity parameters (a_g, s, r_peak) are calibrated to the published single-cell statistics (field width, fields per metre,
single and multi-field traversals, transients per recording), not to the correlation curve.

Inputs: `micromap_model.py` (its functions are read from the source file) and `micromap_model.json`; the values read off Heys's figure
(`data/published/heys2014_fig4b.csv`).
Outputs, in OUT_DIR: `heys_forward.json`, `heys_forward.png`, `heys_forward.log` (with `--quick` the stems end in `_quick`).
Commands (from the repository root):
    python analysis/heys_forward.py              full run (about 3 to 5 minutes on a laptop)
    python analysis/heys_forward.py --quick      smoke test
    python analysis/heys_forward.py --fit-only   re-fit lambda from `heys_forward.json` and the digitised values
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, time, ast, argparse
import numpy as np
from scipy.special import j0
from scipy.stats import norm
from scipy.optimize import nnls

HERE = os.path.dirname(os.path.abspath(__file__))
MICRO_PY = os.path.join(HERE, "micromap_model.py")
MICRO_JSON = paths.rec("micromap_model.json")
OUT_JSON = paths.out("heys_forward.json")
OUT_PNG = paths.out("heys_forward.png")
OUT_LOG = paths.out("heys_forward.log")
DIGITISED_CSV = paths.published("heys2014_fig4b.csv")

LOGF = None


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOGF is not None:
        LOGF.write(s + "\n"); LOGF.flush()


# ---------------------------------------------------------------------------------------------
# 0. Import the measurement model from micromap_model.py WITHOUT executing it (it is a script that
#    runs for ~15 min and rewrites its own log/json/png on import). The named top-level functions are
#    compiled from its source, so the phase map, jitter, mixture and cos statistic are the original code.
# ---------------------------------------------------------------------------------------------
_MM_FUNCS = ("hex_basis", "make_cells", "true_phases", "measure", "cos_sim", "phase_noise_factor")


def load_micromap():
    src = open(MICRO_PY, encoding="utf-8").read()
    tree = ast.parse(src)
    ns = {"np": np}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _MM_FUNCS]
    missing = set(_MM_FUNCS) - {n.name for n in nodes}
    if missing:
        raise RuntimeError(f"micromap_model.py is missing {missing}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), MICRO_PY, "exec"), ns)
    design = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                and n.targets[0].id in ("HEYS",):
            design[n.targets[0].id] = eval(compile(ast.Expression(body=n.value), MICRO_PY, "eval"), {"np": np})
    funcs = {k: ns[k] for k in _MM_FUNCS}
    mm = json.load(open(MICRO_JSON)) if os.path.exists(MICRO_JSON) else {}
    return funcs, design.get("HEYS", {}), mm


MM, MM_HEYS, MM_JSON = load_micromap()
hex_basis, measure, cos_sim = MM["hex_basis"], MM["measure"], MM["cos_sim"]

J0_TROUGH = MM_JSON.get("analytic", {}).get("J0_trough", 0.6098350202288333)
J0_RECOV = MM_JSON.get("analytic", {}).get("J0_recov", 1.1165651152414207)
SIGMA_PHI_GU = MM_JSON.get("sigma_phi", {}).get("rad", 0.34343239420456406)

# ---------------------------------------------------------------------------------------------
# 1. Heys design (see header for sources)
# ---------------------------------------------------------------------------------------------
HEYS = dict(n_fields=16, n_cells=259, n_small=8, fov_small=(375.0, 298.0),
            fov_large=((380.0, 450.0), (300.0, 370.0)),
            cpf_mean=259 / 16.0, cpf_sd=7.0, cpf_range=(9, 34),
            min_pair_um=20.0, bin_um=10.0, window_um=30.0,
            bands=dict(near=(20.0, 50.0), trough=(111.0, 147.0), recov=(200.0, 256.0)),
            p_track5=0.8, ntrav_mean=20.4, ntrav_sd=7.2, v_mean=24.0, v_sd=6.9)
EYEBALLED = dict(  # Heys Fig 4B/C, read by eye from a 600 x 160 px image
    bands=[(20.0, 50.0), (111.0, 147.0), (200.0, 256.0)], y=[0.165, 0.00, 0.075], err=[0.02, 0.02, 0.015],
    baseline=0.05, note="eyeballed Fig 4C bars and Fig 4B shuffle level")

ACT_DEFAULT = dict(a_g=100.0, a_cv=0.10, s=0.13, r_peak=0.6, tau_s=1.0, amp_cv=0.76, thr=0.10, bin_cm=5.0,
                   het_cv=0.0, p_track5=0.8, ntrav_mean=20.4, ntrav_sd=7.2, ntrav_min=8, v_mean=24.0, v_sd=6.9)

# ---------------------------------------------------------------------------------------------
# 2. Activity model: Fourier-series 1-D slice through a hexagonal lattice of Gaussian fields
# ---------------------------------------------------------------------------------------------


def _hex_terms(nmax=9):
    a, b = np.meshgrid(np.arange(-nmax, nmax + 1), np.arange(-nmax, nmax + 1), indexing="ij")
    a, b = a.ravel(), b.ravel()
    return a, b, a * a + a * b + b * b


N1_ALL, N2_ALL, M_ALL = _hex_terms(9)


def draw_module(rng, act, L=None):
    """One imaging field = one module: spacing, slice orientation/offset, track length, traversals, speeds."""
    a = act["a_g"] * np.exp(act["a_cv"] * rng.standard_normal())
    th = rng.uniform(0.0, np.pi)
    psi = rng.uniform(0.0, 2 * np.pi, 2)
    L = L if L is not None else (500.0 if rng.random() < act["p_track5"] else 400.0)
    nt = int(max(act["ntrav_min"], round(rng.normal(act["ntrav_mean"], act["ntrav_sd"]))))
    v = np.clip(rng.normal(act["v_mean"], act["v_sd"], nt), 8.0, None)
    return dict(a=float(a), theta=float(th), psi=psi, L=float(L), ntrav=nt, v=v)


def module_basis(mod, act):
    """Fourier terms (n1, n2) of the Gaussian-field lattice along the track, bin-averaged (5 cm)."""
    a, th = mod["a"], mod["theta"]
    sig = act["s"] * a
    kap = 4 * np.pi / (np.sqrt(3.0) * a)                    # reciprocal-lattice vector length
    Ac = np.sqrt(3.0) / 2 * a * a
    w = np.exp(-0.5 * (sig * kap) ** 2 * M_ALL)
    keep = w > 1e-4
    n1, n2, m = N1_ALL[keep], N2_ALL[keep], M_ALL[keep]
    omega = kap * ((n1 + 0.5 * n2) * np.cos(th) + (np.sqrt(3.0) / 2) * n2 * np.sin(th))
    g = (2 * np.pi * sig ** 2 / Ac) * w[keep]
    nb = int(round(mod["L"] / act["bin_cm"]))
    t = (np.arange(nb) + 0.5) * act["bin_cm"]
    gs = g * np.sinc(omega * act["bin_cm"] / (2 * np.pi))   # bin-average of a cosine
    return dict(n1=n1, n2=n2, m=m, omega=omega, g=g, Cm=gs[:, None] * np.cos(omega[:, None] * t[None, :]),
                Sm=gs[:, None] * np.sin(omega[:, None] * t[None, :]), nb=nb, t=t)


def rate_profiles(phi, mod, basis):
    """Normalised (peak 1) bin-averaged rate along the slice for cells with 2-D phases phi (n, 2).
    G_s(x) = sum_K g_K cos(K.(x - s)), K.s = n1 phi1 + n2 phi2, x = x0 + u t."""
    Phi = basis["n1"][None, :] * (mod["psi"][0] - phi[:, [0]]) + basis["n2"][None, :] * (mod["psi"][1] - phi[:, [1]])
    return np.maximum(np.cos(Phi) @ basis["Cm"] - np.sin(Phi) @ basis["Sm"], 0.0)


def direct_profile(phi_cell, mod, act, R=7):
    """Brute-force lattice sum for one cell (self-test of rate_profiles): fields at lattice points + offset."""
    a, th, sig = mod["a"], mod["theta"], act["s"] * mod["a"]
    kap = 4 * np.pi / (np.sqrt(3.0) * a)
    k1 = kap * np.array([1.0, 0.0]); k2 = kap * np.array([0.5, np.sqrt(3) / 2])
    Kmat = np.array([k1, k2])                                # phases phi_j = k_j . s
    s = np.linalg.solve(Kmat, np.asarray(phi_cell))
    a1 = 2 * np.pi * np.linalg.inv(Kmat).T[0]; a2 = 2 * np.pi * np.linalg.inv(Kmat).T[1]
    x0 = np.linalg.solve(Kmat, mod["psi"])
    u = np.array([np.cos(th), np.sin(th)])
    nb = int(round(mod["L"] / act["bin_cm"]))
    tt = (np.arange(nb * 5) + 0.5) * act["bin_cm"] / 5      # 1 cm sub-sampling then bin-average
    X = x0[None, :] + tt[:, None] * u[None, :]
    G = np.zeros(len(tt))
    for i in range(-R, R + 1):
        for j in range(-R, R + 1):
            c = s + i * a1 + j * a2
            G += np.exp(-np.sum((X - c) ** 2, axis=1) / (2 * sig ** 2))
    return G.reshape(nb, 5).mean(axis=1)


def simulate_traces(rng, P, mod, act):
    """Trial-level detected-transient model -> 'significant transient-only' DF/F traces, mean per 5 cm bin.
    Spike-like events ~ Poisson(r_peak * G * (5 cm / v)); amplitude of n events ~ Gamma(n/CV^2, CV^2) (mean 1
    each); mono-exponential decay (time constant tau, i.e. decay length v*tau on the track); events that
    overlap in time sum into ONE transient (Heys p.1080: durations "consistent with the summation of multiple
    transients").  As in Heys, only samples inside significant transients are kept (trace set to 0 below the
    significance threshold thr, a fraction of the mean event amplitude)."""
    n, nb = P.shape
    N, v = mod["ntrav"], mod["v"]
    if act["het_cv"] > 0:                                    # optional cell-specific field-rate heterogeneity
        from scipy.ndimage import gaussian_filter1d
        xi = gaussian_filter1d(rng.standard_normal((n, nb)), sigma=max(mod["a"] / 2.0 / act["bin_cm"], 1.0), axis=1)
        xi /= xi.std(axis=1, keepdims=True) + 1e-12
        P = P * np.exp(act["het_cv"] * xi - 0.5 * act["het_cv"] ** 2)
    mu = (act["r_peak"] * act["bin_cm"] / v)[None, :, None] * P[:, None, :]
    cnt = rng.poisson(mu)
    kap = 1.0 / act["amp_cv"] ** 2
    A = np.zeros(cnt.shape)
    nzm = cnt > 0
    A[nzm] = rng.gamma(cnt[nzm] * kap, 1.0 / kap)
    dec = np.exp(-act["bin_cm"] / (v * act["tau_s"]))
    Y = A
    for b in range(1, nb):
        Y[..., b] += dec[None, :] * Y[..., b - 1]
    sig = Y >= act["thr"]
    Y = Y * sig
    M = Y.mean(axis=1)
    yb = Y.mean(axis=(1, 2))
    c0 = (Y * Y).mean(axis=(1, 2)) - yb ** 2
    c1 = (Y[..., :-1] * Y[..., 1:]).mean(axis=(1, 2)) - yb ** 2
    c2 = (Y[..., :-2] * Y[..., 2:]).mean(axis=(1, 2)) - yb ** 2
    starts = sig[..., 0].astype(int) + (sig[..., 1:] & ~sig[..., :-1]).sum(axis=2)     # transients per traversal
    Mh = np.stack([Y[:, 0::2].mean(axis=1), Y[:, 1::2].mean(axis=1)], axis=1)          # odd/even traversals (reliability)
    return M, dict(sig=sig, ntrans=starts.sum(axis=1), nev=cnt.sum(axis=(1, 2)), ybar=yb, c0=c0, c1=c1, c2=c2, N=N, Mh=Mh)


GW = np.exp(-0.5 * np.array([-1.0, 0.0, 1.0]) ** 2)
GW = GW / GW.sum()                                           # three-point Gaussian, SD 1 (Heys p.1088)


def smooth3(M):
    Pd = np.pad(M, [(0, 0)] * (M.ndim - 1) + [(1, 1)], mode="edge")
    return GW[0] * Pd[..., :-2] + GW[1] * Pd[..., 1:-1] + GW[2] * Pd[..., 2:]


def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def classify(M, tr, bin_cm=5.0, want_info=False):
    """Domnisoru/Heys grid-cell classifier on simulated mean traces (Gaussian analytic shuffle null).
    p_b = Phi((smoothed mean_b - overall mean)/SE_b); in-field p >= 0.85, out-of-field p <= 0.25."""
    n, nb = M.shape
    Ms = smooth3(M)
    w0, w1 = GW[1], GW[0]
    var = ((w0 ** 2 + 2 * w1 ** 2) * tr["c0"] + 4 * w0 * w1 * tr["c1"] + 2 * w1 ** 2 * tr["c2"]) / tr["N"]
    z = (Ms - tr["ybar"][:, None]) / np.sqrt(np.maximum(var, 1e-12))[:, None]
    p = norm.cdf(z)
    inb, outb = p >= 0.85, p <= 0.25
    pre = (inb.sum(1) >= 3) & (outb.sum(1) >= 2) & ((inb.sum(1) + outb.sum(1)) >= 0.30 * nb)
    passed = np.zeros(n, bool)
    info = {}
    for c in np.flatnonzero(pre):
        s_in, e_in = _runs(inb[c]); s_out, e_out = _runs(outb[c])
        keep_in = (e_in - s_in) >= 3
        s_in, e_in = s_in[keep_in], e_in[keep_in]
        # >= 20% of traversals with a transient (event onset) in at least one bin of the field
        ok = []
        for s_, e_ in zip(s_in, e_in):
            hit = tr["sig"][c][:, s_:e_].any(axis=1)
            ok.append(hit.mean() >= 0.20)
        ok = np.array(ok, bool)
        s_in, e_in = s_in[ok], e_in[ok]
        keep_out = (e_out - s_out) >= 2
        s_out, e_out = s_out[keep_out], e_out[keep_out]
        if len(s_in) == 0 or len(s_out) == 0:
            continue
        lab = np.r_[np.ones(len(s_in), int), np.zeros(len(s_out), int)]
        st = np.r_[s_in, s_out]; en = np.r_[e_in, e_out]
        order = np.argsort(st)
        lab, st, en = lab[order], st[order], en[order]
        if np.sum(lab[1:] != lab[:-1]) < 3:                                       # (1) transitions
            continue
        in_mask = np.zeros(nb, bool); out_mask = np.zeros(nb, bool)
        for s_, e_ in zip(s_in, e_in): in_mask[s_:e_] = True
        for s_, e_ in zip(s_out, e_out): out_mask[s_:e_] = True
        mi, mo = Ms[c][in_mask].mean(), Ms[c][out_mask].mean()
        if mi < 2.0 * mo:                                                         # (2) in >= 2 x out
            continue
        if (in_mask.sum() + out_mask.sum()) < 0.30 * nb:                          # (3) >= 30% of bins
            continue
        if (e_in - s_in).max() * bin_cm >= 100.0:                                 # (4) widest field < 100 cm
            continue
        passed[c] = True
        if want_info:
            widths = []
            for k in range(len(lab)):
                if lab[k] == 1 and 0 < k < len(lab) - 1 and lab[k - 1] == 0 and lab[k + 1] == 0:
                    widths.append((en[k] - st[k]) * bin_cm)
            hits = np.array([tr["sig"][c][:, s_:e_].any(axis=1) for s_, e_ in zip(s_in, e_in)])
            info[c] = dict(n_fields=int(len(s_in)), widths=widths, hits=hits, transients=int(tr["ntrans"][c]))
    return (passed, info) if want_info else passed


# ---------------------------------------------------------------------------------------------
# 3. Calibration of the activity model to Heys's published single-cell statistics
# ---------------------------------------------------------------------------------------------
TARGETS = dict(width=(44.0, 3.0), fpm=(0.50, 0.05), multi=(0.42, 0.04), trans=(30.0, 5.0), dur=(5.0, 1.0))
TARGET_NOTE = ("field width 44 cm (p.1080); 0.5 fields/m (p.1080, Fig S2D); 42% of traversals with a transient fire in several "
               "fields (p.1082); about 28-32 significant transients per grid cell per recording (Fig S1B, 10,000 frames); "
               "transient duration 5.0 s (p.1080); tolerances are eyeballing tolerances")


def activity_stats(act, seed=0, n_mod=70, ncell=15, L=500.0):
    """Published single-cell statistics of the simulated, classifier-passing cells (random 2-D phases)."""
    rng = np.random.default_rng(seed)
    tot = npass = anyh = multi = nsum = 0
    widths, nf, tcount = [], [], []
    dsum = 0.0
    for _ in range(n_mod):
        mod = draw_module(rng, act, L=L)
        basis = module_basis(mod, act)
        phi = rng.uniform(0, 2 * np.pi, (ncell, 2))
        M, tr = simulate_traces(rng, rate_profiles(phi, mod, basis), mod, act)
        ps, info = classify(M, tr, act["bin_cm"], want_info=True)
        tot += ncell; npass += int(ps.sum())
        bt = act["bin_cm"] / mod["v"]
        for c, d in info.items():
            widths += d["widths"]; nf.append(d["n_fields"] / (mod["L"] / 100.0)); tcount.append(d["transients"])
            H = d["hits"]
            anyh += int(H.any(axis=0).sum()); multi += int((H.sum(axis=0) >= 2).sum())
            dsum += float((tr["sig"][c].sum(axis=1) * bt).sum()); nsum += int(tr["ntrans"][c])
    return dict(p_pass=npass / tot, width=float(np.mean(widths)), width_sd=float(np.std(widths)), fpm=float(np.mean(nf)),
                multi=multi / max(anyh, 1), trans=float(np.mean(tcount)), dur=dsum / max(nsum, 1))


def calib_J(r):
    return float(sum(((r[k] - v[0]) / v[1]) ** 2 for k, v in TARGETS.items()))


def calibrate_activity(act0, quick=False, verbose=True):
    """Grid search over (tau, a_g, s, r_peak) minimising the standardised distance to TARGETS."""
    grid = dict(tau_s=(1.0, 1.5, 2.0, 2.5), a_g=(85.0, 100.0, 115.0), s=(0.11, 0.13, 0.15, 0.17), r_peak=(0.3, 0.4, 0.5, 0.65))
    if quick:
        grid = dict(tau_s=(1.5, 2.0), a_g=(100.0,), s=(0.13, 0.15), r_peak=(0.4, 0.5))
    res = []
    for tau in grid["tau_s"]:
        for ag in grid["a_g"]:
            for s in grid["s"]:
                for rp in grid["r_peak"]:
                    a = dict(act0); a.update(tau_s=tau, a_g=ag, s=s, r_peak=rp)
                    r = activity_stats(a, n_mod=40 if quick else 70)
                    res.append((calib_J(r), a, r))
    res.sort(key=lambda x: x[0])
    # re-evaluate the best five with more cells to avoid winner's curse
    top = []
    for j, a, r in res[:5]:
        r2 = activity_stats(a, seed=7, n_mod=60 if quick else 160)
        top.append((calib_J(r2), a, r2))
    top.sort(key=lambda x: x[0])
    if verbose:
        for j, a, r in top:
            say(f"  J {j:5.2f}  tau {a['tau_s']:.1f}  a_g {a['a_g']:.0f}  s {a['s']:.2f}  r_peak {a['r_peak']:.2f} | " +
                " ".join(f"{k} {r[k]:.3g}" for k in ("p_pass", "width", "width_sd", "fpm", "multi", "trans", "dur")))
    return top[0][1], top[0][2], [dict(J=j, act={k: a[k] for k in ("tau_s", "a_g", "s", "r_peak")}, stats=r) for j, a, r in top]


# ---------------------------------------------------------------------------------------------
# 4. Fields, pairs and Heys's curves
# ---------------------------------------------------------------------------------------------


def corr_matrix(M):
    """Pearson correlation between rows (zero-variance rows give 0)."""
    Z = M - M.mean(axis=1, keepdims=True)
    sd = np.sqrt((Z ** 2).sum(axis=1))
    sd[sd == 0] = np.inf
    Z = Z / sd[:, None]
    return Z @ Z.T


def make_pair_density(rng, n=2_000_000, dmax=800):
    """Pair-distance density (1 um bins) of uniformly placed cells in Heys's fields (8 x 375 x 298 um, 8 larger)."""
    hs = []
    for kind in ("small", "large"):
        if kind == "small":
            W = np.full(n, HEYS["fov_small"][0]); H = np.full(n, HEYS["fov_small"][1])
        else:
            W = rng.uniform(*HEYS["fov_large"][0], n); H = rng.uniform(*HEYS["fov_large"][1], n)
        dx = np.abs(rng.uniform(0, W) - rng.uniform(0, W)); dy = np.abs(rng.uniform(0, H) - rng.uniform(0, H))
        h, _ = np.histogram(np.hypot(dx, dy), bins=np.arange(0, dmax + 1.0))
        hs.append(h / n)
    return 0.5 * (hs[0] + hs[1])                                # p(d) per um bin, bin centres 0.5, 1.5, ...


def lib_positions(rng, n_main, n_sat, B, lam):
    """Library positions: uniform in a B x B box plus satellites within 0.6 lambda of a random cell (importance
    sampling of short pair distances; the expectation of rho(d) does not depend on how cells are placed)."""
    xm = rng.uniform(0, B, (n_main, 2))
    idx = rng.integers(0, n_main, n_sat)
    r = rng.uniform(0, 0.6 * lam, n_sat); a = rng.uniform(0, 2 * np.pi, n_sat)
    xs = xm[idx] + np.c_[r * np.cos(a), r * np.sin(a)]
    return np.vstack([xm, xs])


def simulate_field(seed, lam, sx, pi, act, p_pass, n_keep=None, size=None, lib=None, select=True, noise=True,
                   cos_all=False, n_cand=None):
    """One imaging field / module.  Cells -> measurement model (micromap_model.measure) -> 2-D phases ->
    1-D activity -> (classifier) -> retained cells.  Random streams are separated so that arms differing only in
    sx/pi/noise share positions, anatomical orientation, module geometry (common random numbers).
    Heys-sized mode (lib None): either n_cand candidate cells are placed and those passing the classifier are retained (the number of
    grid cells per field then varies with the module's acceptance, as in Heys's 9-34 range), or, with n_keep, candidates are added in
    batches until n_keep cells pass."""
    r_geo = np.random.default_rng([seed, 0]); r_pos = np.random.default_rng([seed, 1])
    r_mea = np.random.default_rng([seed, 2]); r_act = np.random.default_rng([seed, 3])
    mod = draw_module(r_geo, act)
    K, _ = hex_basis(lam)
    basis = module_basis(mod, act)
    rot = r_pos.uniform(0, 2 * np.pi); x0 = r_pos.uniform(0, lam, 2)
    if lib is not None:                                            # library: big box, satellites, keep all passing
        x = lib_positions(r_pos, lib["n_main"], lib["n_sat"], lib["B"] * lam, lam)
        phi = measure(r_mea, x + x0, K, sigma_x=sx, sigma_phi=0.0, pi_mix=pi, shear=0.0, rot=rot)
        P = rate_profiles(phi, mod, basis)
        if noise:
            M, tr = simulate_traces(r_act, P, mod, act)
            keep = classify(M, tr, act["bin_cm"]) if select else (tr["ntrans"] >= 5)
        else:
            M, keep = P, np.ones(len(P), bool)
        idx = np.flatnonzero(keep)
        out = dict(x=x[idx], phi=phi[idx], M=M[idx], n_cand=len(x), n_pass=int(keep.sum()), mod=mod)
        if cos_all:
            out["x_all"], out["phi_all"] = x, phi
        return out
    xs, phs, Ms = [], [], []
    got = ncand = 0
    for _ in range(10):
        if n_cand is not None:
            n_b = int(n_cand)
        else:
            nb_ = n_keep - got
            n_b = int(np.ceil(nb_ / max(p_pass, 0.05) * 1.35 + 3)) if select else nb_
        xb = np.c_[r_pos.uniform(0, size[0], n_b), r_pos.uniform(0, size[1], n_b)]
        pb = measure(r_mea, xb + x0, K, sigma_x=sx, sigma_phi=0.0, pi_mix=pi, shear=0.0, rot=rot)
        Pb = rate_profiles(pb, mod, basis)
        if noise:
            Mb, tr = simulate_traces(r_act, Pb, mod, act)
            kb = classify(Mb, tr, act["bin_cm"]) if select else (tr["ntrans"] >= 5)
        else:
            Mb, kb = Pb, np.ones(len(Pb), bool)
        ii = np.flatnonzero(kb)
        xs.append(xb[ii]); phs.append(pb[ii]); Ms.append(Mb[ii])
        got += len(ii); ncand += n_b
        if n_cand is not None or got >= n_keep:
            break
    x, phi, M = np.vstack(xs), np.vstack(phs), np.vstack(Ms)
    if n_cand is None:
        x, phi, M = x[:n_keep], phi[:n_keep], M[:n_keep]
    return dict(x=x, phi=phi, M=M, n_cand=ncand, n_pass=got, mod=mod)


def field_pairs(fd, dmin=0.0, with_cos=True):
    x, M = fd["x"], fd["M"]
    n = len(x)
    if n < 2:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    iu, ju = np.triu_indices(n, 1)
    d = np.hypot(*(x[iu] - x[ju]).T)
    R = corr_matrix(M)[iu, ju]
    c = cos_sim(fd["phi"][iu], fd["phi"][ju]) if with_cos else np.zeros(len(d))
    keep = d > dmin
    return d[keep], R[keep], c[keep]


def window_curve(d, rho, centres, half):
    """Heys's moving average: mean of pair values with |d - c| < half (30 um window), for each centre.
    Returns mean, SEM (pairs treated as independent, as Heys's bands), count."""
    o = np.argsort(d); ds = d[o]; rs = rho[o]
    cs = np.r_[0.0, np.cumsum(rs)]; cq = np.r_[0.0, np.cumsum(rs * rs)]
    lo = np.searchsorted(ds, centres - half, side="left"); hi = np.searchsorted(ds, centres + half, side="left")
    n = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (cs[hi] - cs[lo]) / n
        var = (cq[hi] - cq[lo]) / n - mean ** 2
        sem = np.sqrt(np.maximum(var, 0) / n)
    mean[n == 0] = np.nan; sem[n == 0] = np.nan
    return mean, sem, n


def bin_curve(d, rho, lo=20.0, width=10.0, hi=300.0):
    edges = np.arange(lo, hi + width, width)
    b = np.digitize(d, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    cnt = np.bincount(b[ok], minlength=len(edges) - 1)
    mean = np.bincount(b[ok], weights=rho[ok], minlength=len(edges) - 1) / np.maximum(cnt, 1)
    mean[cnt == 0] = np.nan
    return edges[:-1] + width / 2, mean, cnt


def band_mean(d, rho, lo, hi):
    m = (d >= lo) & (d <= hi)
    return float(rho[m].mean()) if m.any() else np.nan


# ---------------------------------------------------------------------------------------------
# 5. Library of expected curves in scaled distance u = r / lambda  (E[rho | r] depends on r/lambda only when
#    sigma_x is a fixed fraction of lambda and the activity model is independent of lambda)
# ---------------------------------------------------------------------------------------------
U_EDGES = np.arange(0.0, 2.62, 0.02)
U_C = 0.5 * (U_EDGES[1:] + U_EDGES[:-1])
LIB_CFG = dict(n_main=70, n_sat=70, B=3.2)
LAM_LIB = 100.0


def build_arm(label, act, p_pass, sx_over_lam=0.0, pi=0.0, n_mod=800, select=True, noise=True, seed0=100000):
    """Many modules; pair values binned in u for the true statistic, cos on retained cells, cos on all candidates."""
    nb = len(U_C)
    S = np.zeros((n_mod, nb)); N = np.zeros((n_mod, nb))
    Sc = np.zeros((n_mod, nb)); Sa = np.zeros((n_mod, nb)); Na = np.zeros((n_mod, nb))
    S2 = np.zeros(n_mod); N2 = np.zeros(n_mod)                       # all-pairs second moment (pair SD check)
    npass = ncand = 0
    for m in range(n_mod):
        fd = simulate_field(seed0 + m, LAM_LIB, sx_over_lam * LAM_LIB, pi, act, p_pass, lib=LIB_CFG, select=select,
                            noise=noise, cos_all=True)
        npass += len(fd["x"]); ncand += fd["n_cand"]
        d, R, c = field_pairs(fd)
        if len(d):
            b = np.digitize(d / LAM_LIB, U_EDGES) - 1; ok = (b >= 0) & (b < nb)
            N[m] = np.bincount(b[ok], minlength=nb); S[m] = np.bincount(b[ok], weights=R[ok], minlength=nb)
            Sc[m] = np.bincount(b[ok], weights=c[ok], minlength=nb)
            S2[m] = (R ** 2).sum(); N2[m] = len(R)
        xa, pa = fd["x_all"], fd["phi_all"]
        iu, ju = np.triu_indices(len(xa), 1)
        da = np.hypot(*(xa[iu] - xa[ju]).T) / LAM_LIB
        ca = cos_sim(pa[iu], pa[ju])
        b = np.digitize(da, U_EDGES) - 1; ok = (b >= 0) & (b < nb)
        Na[m] = np.bincount(b[ok], minlength=nb); Sa[m] = np.bincount(b[ok], weights=ca[ok], minlength=nb)
    return dict(label=label, sx_over_lam=sx_over_lam, pi=pi, select=select, noise=noise, n_mod=n_mod, S=S, N=N, Sc=Sc,
                Sa=Sa, Na=Na, S2=S2, N2=N2, pass_frac=npass / max(ncand, 1))


def arm_curves(arm, w=None):
    """Mean curves over modules (optionally module weights w, e.g. a bootstrap resample)."""
    w = np.ones(arm["n_mod"]) if w is None else w
    with np.errstate(invalid="ignore", divide="ignore"):
        N = w @ arm["N"]; F = (w @ arm["S"]) / N; Fc = (w @ arm["Sc"]) / N
        Na = w @ arm["Na"]; Fa = (w @ arm["Sa"]) / Na
    return F, Fc, Fa, N


def smooth_curve(y, win=7, order=3):
    from scipy.signal import savgol_filter
    good = np.isfinite(y)
    yy = np.where(good, y, np.interp(np.arange(len(y)), np.flatnonzero(good), y[good]))
    return savgol_filter(yy, win, order)


def locate_features(u, y):
    """Trough = minimum on [0.30, 1.00]; recovery = maximum on [trough + 0.25, 1.70] (parabolic refinement)."""
    def refine(i):
        if 1 <= i < len(u) - 1:
            a, b, c = y[i - 1], y[i], y[i + 1]
            den = a - 2 * b + c
            if abs(den) > 1e-12:
                return float(u[i] + 0.5 * (a - c) / den * (u[1] - u[0]))
        return float(u[i])
    m1 = (u >= 0.30) & (u <= 1.00)
    i_t = np.flatnonzero(m1)[np.argmin(y[m1])]
    ut = refine(i_t)
    m2 = (u >= ut + 0.25) & (u <= 1.70)
    i_r = np.flatnonzero(m2)[np.argmax(y[m2])]
    ur = refine(i_r)
    return dict(u_trough=ut, trough=float(y[i_t]), u_rec=ur, recov=float(y[i_r]), ratio=ur / ut)


def positions_with_ci(arm, n_boot=300, seed=11):
    """Trough/recovery (units of lambda) of the true statistic, the cos on the same retained cells and the cos on all
    candidate cells, with a module-level bootstrap."""
    rng = np.random.default_rng(seed)
    res = {}
    base = [arm_curves(arm)]
    for key, k in (("true", 0), ("cos_retained", 1), ("cos_all", 2)):
        res[key] = locate_features(U_C, smooth_curve(base[0][k]))
    boots = {k: [] for k in ("true", "cos_retained", "cos_all")}
    for _ in range(n_boot):
        w = rng.multinomial(arm["n_mod"], np.full(arm["n_mod"], 1.0 / arm["n_mod"])).astype(float)
        F, Fc, Fa, _ = arm_curves(arm, w)
        for key, y in (("true", F), ("cos_retained", Fc), ("cos_all", Fa)):
            boots[key].append(locate_features(U_C, smooth_curve(y)))
    for key in res:
        for f in ("u_trough", "u_rec", "ratio", "trough", "recov"):
            v = np.array([b[f] for b in boots[key]])
            res[key][f + "_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    # paired difference true - cos (retained)
    return res


# ---------------------------------------------------------------------------------------------
# 6. Phase-difference kernel.  For ANY translation-covariant model, the mean profile correlation of two retained
#    cells is a function of their 2-D phase difference d_phi (averaged over absolute phase), periodic on the
#    2-torus.  With phase = k.x linear in position, a Fourier component (n1, n2) of that function becomes a plane
#    wave n1 k1 + n2 k2 on the anatomical sheet; isotropic averaging over pair directions gives J0(sqrt(m) k r) with
#    m = n1^2 + n1 n2 + n2^2, and Gaussian jitter damps it by exp(-m (k sigma_x)^2).  So
#        E[rho | r] = Num(r) / Den(r),
#        Num = N0 + sum_m CN_m e^{-m a^2} J0(2 pi sqrt(m) u),   Den = D0 + sum_m CD_m e^{-m a^2} J0(2 pi sqrt(m) u),
#    a = 2 pi sigma_x / lambda, u = r / lambda; N(d_phi) = E[rho * both-pass | d_phi], D(d_phi) = P(both pass | d_phi)
#    (the ratio handles the classifier's selection; without selection D = 1).  Random-phase cells (fraction pi)
#    contribute the constants N0, D0.  One simulation of cells with uniform random phases therefore gives every
#    (sigma_x, pi, lambda) arm exactly; explicit anatomical simulations (build_arm) are used to validate it.
# ---------------------------------------------------------------------------------------------
MMAX_K = 48
_k1, _k2 = np.meshgrid(np.arange(-8, 9), np.arange(-8, 9), indexing="ij")
_k1, _k2 = _k1.ravel(), _k2.ravel()
_mk = _k1 * _k1 + _k1 * _k2 + _k2 * _k2
_sel = (_mk > 0) & (_mk <= MMAX_K)
KN1, KN2, KM = _k1[_sel], _k2[_sel], _mk[_sel]
SHELLS = np.unique(KM)


def build_kernel(label, act, n_mod=600, select=True, noise=True, n_cell=120, seed0=500000, smooth_profile=False,
                 phase_noise=0.0):
    """Estimate N0, D0, N_n, D_n from modules of cells with independent uniform random 2-D phases."""
    nco = len(KN1)
    N0 = np.zeros(n_mod); D0 = np.zeros(n_mod); CNT = np.zeros(n_mod)
    NN = np.zeros((n_mod, nco)); DD = np.zeros((n_mod, nco))
    npass = 0
    for m in range(n_mod):
        rg = np.random.default_rng([seed0, m, 0]); rp = np.random.default_rng([seed0, m, 1]); ra = np.random.default_rng([seed0, m, 2])
        mod = draw_module(rg, act)
        basis = module_basis(mod, act)
        phi = rp.uniform(0, 2 * np.pi, (n_cell, 2))
        P = rate_profiles(phi, mod, basis)
        if noise:
            M, tr = simulate_traces(ra, P, mod, act)
            keep = classify(M, tr, act["bin_cm"]) if select else (tr["ntrans"] >= 5)
            if smooth_profile:
                M = smooth3(M)
        else:
            M, keep = P, np.ones(n_cell, bool)
        R = corr_matrix(M)
        iu, ju = np.triu_indices(n_cell, 1)
        w = keep[iu] & keep[ju]
        CNT[m] = len(iu); npass += int(keep.sum())
        if not w.any():
            continue
        iw, jw = iu[w], ju[w]
        rho = R[iw, jw]
        dp = phi[jw] - phi[iw]
        cs = np.cos(dp[:, [0]] * KN1[None, :] + dp[:, [1]] * KN2[None, :])
        N0[m] = rho.sum(); D0[m] = w.sum()
        NN[m] = rho @ cs; DD[m] = cs.sum(axis=0)
    return dict(label=label, n_mod=n_mod, N0=N0, D0=D0, CNT=CNT, NN=NN, DD=DD, select=select, noise=noise,
                pass_frac=npass / (n_mod * n_cell))


def kernel_coeffs(K, w=None):
    """Aggregate (optionally bootstrap-weighted) coefficients -> arrays (N0, D0, CN_m, CD_m per shell)."""
    w = np.ones(K["n_mod"]) if w is None else w
    tot = w @ K["CNT"]
    n0 = (w @ K["N0"]) / tot
    d0 = (w @ K["D0"]) / tot if K["select"] else 1.0
    nn = (w @ K["NN"]) / tot
    dd = (w @ K["DD"]) / tot if K["select"] else np.zeros(len(KM))
    cn = np.array([nn[KM == m].sum() for m in SHELLS]); cd = np.array([dd[KM == m].sum() for m in SHELLS])
    return n0, d0, cn, cd


def kernel_numden(coef, u, sx_over_lam=0.0, pi=0.0):
    """Numerator and denominator series (pair-retention-weighted correlation and retention probability)."""
    n0, d0, cn, cd = coef
    a2 = (2 * np.pi * sx_over_lam) ** 2
    Jm = j0(2 * np.pi * np.sqrt(SHELLS)[None, :] * np.asarray(u)[:, None]) * np.exp(-SHELLS * a2)[None, :]
    g = (1.0 - pi) ** 2
    return g * (n0 + Jm @ cn) + (1 - g) * n0, g * (d0 + Jm @ cd) + (1 - g) * d0


def kernel_curve(coef, u, sx_over_lam=0.0, pi=0.0):
    """Expected pair correlation versus scaled distance u = r/lambda for jitter sx/lambda and random-phase fraction pi."""
    num, den = kernel_numden(coef, u, sx_over_lam, pi)
    return num / den




def rowwise_pearson(A, B):
    Za = A - A.mean(axis=1, keepdims=True); Zb = B - B.mean(axis=1, keepdims=True)
    den = np.sqrt((Za ** 2).sum(axis=1) * (Zb ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (Za * Zb).sum(axis=1) / den
    return np.where(den > 0, r, 0.0)


def twin_ceiling(act, n_mod=300, n_cell=100, seed0=900000, select=True):
    """Reliability ceiling: two cells with IDENTICAL 2-D phase (same module, same traversals, independent event noise),
    both classifier-passing.  Their Pearson correlation is the largest value the statistic can take at r -> 0.
    Also the split-half (odd/even traversals) reliability of a single passing cell's mean trace and its
    Spearman-Brown correction."""
    tw, sh = [], []
    nboth = n1 = 0
    for m in range(n_mod):
        rg = np.random.default_rng([seed0, m, 0]); rp = np.random.default_rng([seed0, m, 1])
        ra = np.random.default_rng([seed0, m, 2]); rb = np.random.default_rng([seed0, m, 3])
        mod = draw_module(rg, act)
        basis = module_basis(mod, act)
        phi = rp.uniform(0, 2 * np.pi, (n_cell, 2))
        P = rate_profiles(phi, mod, basis)
        M1, t1 = simulate_traces(ra, P, mod, act)
        M2, t2 = simulate_traces(rb, P, mod, act)
        k1 = classify(M1, t1, act["bin_cm"]) if select else (t1["ntrans"] >= 5)
        k2 = classify(M2, t2, act["bin_cm"]) if select else (t2["ntrans"] >= 5)
        both = k1 & k2
        n1 += int(k1.sum()); nboth += int(both.sum())
        if both.any():
            tw += list(rowwise_pearson(M1[both], M2[both]))
        if k1.any():
            sh += list(rowwise_pearson(t1["Mh"][k1, 0], t1["Mh"][k1, 1]))
    tw, sh = np.array(tw), np.array(sh)
    rs = float(np.mean(sh))
    return dict(twin_mean=float(tw.mean()), twin_sd=float(tw.std()), twin_n=int(len(tw)), twin_sem=float(tw.std() / np.sqrt(len(tw))),
                splithalf=rs, splithalf_SB=float(2 * rs / (1 + rs)), pass_frac=n1 / (n_mod * n_cell))


# ---------------------------------------------------------------------------------------------
# 7. Heys-sized datasets (explicit anatomical simulation): curves, shuffle null, bootstrap
# ---------------------------------------------------------------------------------------------


def simulate_dataset(seed, lam, sx, pi, act, p_pass, select=True, cells_target=None):
    """A Heys-sized dataset: 16 fields (8 of 375 x 298 um, 8 of 380-450 x 300-370 um).  Each field holds n_cand candidate cells (chosen
    so that about 16.2 pass the classifier on average); the retained grid cells per field therefore vary with the module's acceptance
    (candidate density fixed).  Datasets whose total is far from Heys's 259 cells (outside +/- 12%) are redrawn."""
    cells_target = HEYS["n_cells"] if cells_target is None else cells_target
    n_cand_mean = HEYS["cpf_mean"] / max(p_pass, 0.05) if select else HEYS["cpf_mean"]
    for attempt in range(40):
        rng = np.random.default_rng([seed, 99, attempt])
        fields = []
        for f in range(HEYS["n_fields"]):
            size = HEYS["fov_small"] if f < HEYS["n_small"] else (rng.uniform(*HEYS["fov_large"][0]), rng.uniform(*HEYS["fov_large"][1]))
            nc = max(int(round(n_cand_mean)), 4)
            fd = simulate_field(seed * 1000 + f + 100000 * attempt, lam, sx, pi, act, p_pass, size=size, select=select, n_cand=nc)
            fields.append(fd)
        tot = sum(len(fd["x"]) for fd in fields)
        if abs(tot - cells_target) <= 0.12 * cells_target:
            break
    for fd in fields:
        n = len(fd["x"])
        fd["R"] = corr_matrix(fd["M"]) if n > 1 else np.zeros((n, n))
        fd["iu"], fd["ju"] = np.triu_indices(n, 1)
        fd["d"] = np.hypot(*(fd["x"][fd["iu"]] - fd["x"][fd["ju"]]).T) if n > 1 else np.zeros(0)
        fd["use"] = fd["d"] > HEYS["min_pair_um"]
    return fields


def dataset_pairs(fields, q=0.0):
    d = np.concatenate([fd["d"][fd["use"]] for fd in fields])
    r = np.concatenate([fd["R"][fd["iu"], fd["ju"]][fd["use"]] for fd in fields])
    fid = np.concatenate([np.full(int(fd["use"].sum()), i) for i, fd in enumerate(fields)])
    return d, q + (1 - q) * r, fid


CENTRES = np.arange(20.0, 301.0, 1.0)


def shuffle_null(fields, q, B, rng, centres=CENTRES, half=15.0):
    """Heys's bootstrap: in each field the cells keep their positions but are assigned another cell's trace; B repeats.
    Returns window-mean curves (B, n_centres)."""
    d = np.concatenate([fd["d"][fd["use"]] for fd in fields])
    o = np.argsort(d); ds = d[o]
    lo = np.searchsorted(ds, centres - half, side="left"); hi = np.searchsorted(ds, centres + half, side="left")
    nn = np.maximum(hi - lo, 1)
    out = np.empty((B, len(centres)))
    for b in range(B):
        vals = []
        for fd in fields:
            n = len(fd["x"])
            if n < 2:
                continue
            pm = rng.permutation(n)
            vals.append(fd["R"][np.ix_(pm, pm)][fd["iu"], fd["ju"]][fd["use"]])
        v = q + (1 - q) * np.concatenate(vals)
        cs = np.r_[0.0, np.cumsum(v[o])]
        out[b] = (cs[hi] - cs[lo]) / nn
    return out


def field_bootstrap(fields, q, B, rng, centres=CENTRES, half=15.0):
    """Resample the 16 fields with replacement (pairs within a field stay together): window-mean curves (B, n_centres)."""
    per = []
    for fd in fields:
        per.append((fd["d"][fd["use"]], q + (1 - q) * fd["R"][fd["iu"], fd["ju"]][fd["use"]]))
    out = np.empty((B, len(centres)))
    for b in range(B):
        idx = rng.integers(0, len(per), len(per))
        d = np.concatenate([per[i][0] for i in idx]); r = np.concatenate([per[i][1] for i in idx])
        out[b] = window_curve(d, r, centres, half)[0]
    return out


# ---------------------------------------------------------------------------------------------
# 8. Expected Heys curves from the kernel, and the lambda fit (a separate, re-runnable step)
# ---------------------------------------------------------------------------------------------
PAIR_P = None


def get_pair_p():
    global PAIR_P
    if PAIR_P is None:
        PAIR_P = make_pair_density(np.random.default_rng(123))
    return PAIR_P


COEF_COS = (0.0, 1.0, np.array([1.0 if m == 1 else 0.0 for m in SHELLS]), np.zeros(len(SHELLS)))   # cos approximation = J0


def _expected_core(num, den, b_target, q=None):
    """Heys-style curves from numerator/denominator series on the 1 um distance grid (leading axes allowed)."""
    P = get_pair_p()
    nbin = P.shape[0]
    pw = P * (np.arange(nbin) >= 20)
    ball = (pw * num).sum(-1) / (pw * den).sum(-1)
    if q is None:
        q = np.clip((b_target - ball) / (1.0 - ball), -0.2, 0.5)
    z = np.zeros(num.shape[:-1] + (1,))
    cn = np.concatenate([z, np.cumsum(pw * num, axis=-1)], axis=-1)
    cd = np.concatenate([z, np.cumsum(pw * den, axis=-1)], axis=-1)
    c = CENTRES.astype(int)
    qa = np.asarray(q)[..., None]
    wm = (cn[..., c + 15] - cn[..., c - 15]) / (cd[..., c + 15] - cd[..., c - 15])
    edges = np.arange(20, 301, 10)
    wb = (cn[..., edges[1:]] - cn[..., edges[:-1]]) / (cd[..., edges[1:]] - cd[..., edges[:-1]])
    return dict(q=q, ball=ball, y_ma=qa + (1 - qa) * wm, y_bin=qa + (1 - qa) * wb, cn=cn, cd=cd, bin_centres=edges[:-1] + 5.0)


def expected_heys(coef, lam, sx_over_lam=0.0, pi=0.0, b_target=0.05, q=None):
    """Expected Heys-style curves (30 um moving average at each micron, 10 um bins from 20 um) for wavelength lam (um),
    jitter sx/lam, random-phase fraction pi, in Heys's field geometry (pair-distance density of uniform cells in the fields).
    q is the baseline alignment: the transform rho' = q + (1 - q) rho is chosen so that the model's own shuffle level (mean of all
    pairs > 20 um) equals b_target (Heys's 0.05), unless q is given."""
    nbin = get_pair_p().shape[0]
    uu = (np.arange(nbin) + 0.5) / lam
    num, den = kernel_numden(coef, uu, sx_over_lam, pi)
    e = _expected_core(num, den, b_target, q)
    qv = float(e["q"]); ball = float(e["ball"])
    return dict(q=qv, model_shuffle_level=ball, shuffle_level=qv + (1 - qv) * ball, y_ma=e["y_ma"], y_bin=e["y_bin"],
                bin_centres=e["bin_centres"], cn=e["cn"], cd=e["cd"])


def band_value(ex, lo, hi):
    lo, hi = int(round(lo)), int(round(hi)) + 1
    return ex["q"] + (1 - ex["q"]) * (ex["cn"][hi] - ex["cn"][lo]) / (ex["cd"][hi] - ex["cd"][lo])


def predict_for(data, ex):
    if data["kind"] == "bands":
        return np.array([band_value(ex, lo, hi) for lo, hi in data["bands"]])
    if data["kind"] == "bins":
        return np.interp(data["r"], ex["bin_centres"], ex["y_bin"])
    return np.interp(data["r"], CENTRES, ex["y_ma"])


STD_BANDS = ((20.0, 50.0), (111.0, 147.0), (200.0, 256.0))
LAM_GRID = np.arange(120.0, 361.0, 2.0)
G_GRID = np.arange(0.02, 1.0001, 0.02)
_CUBES = {}


def get_cube(coef, sx_over_lam, b_target, lam_grid=LAM_GRID, g_grid=G_GRID, key=None):
    """Model predictions (30 um moving average at each micron, 10 um bins, the three Fig 4C bands) on a (lambda, g) grid,
    g = (1 - pi)^2.  Cached."""
    k = (key, round(float(sx_over_lam), 4), round(float(b_target), 4), len(lam_grid), len(g_grid))
    if key is not None and k in _CUBES:
        return _CUBES[k]
    nl, ng = len(lam_grid), len(g_grid)
    nbin = get_pair_p().shape[0]
    n0, d0, cn_, cd_ = coef
    ma = np.empty((nl, ng, len(CENTRES))); bn = np.empty((nl, ng, 28)); bd = np.empty((nl, ng, 3)); qq = np.empty((nl, ng))
    gg = np.asarray(g_grid)[:, None]
    for i, lam in enumerate(lam_grid):
        uu = (np.arange(nbin) + 0.5) / lam
        a2 = (2 * np.pi * sx_over_lam) ** 2
        Jm = j0(2 * np.pi * np.sqrt(SHELLS)[None, :] * uu[:, None]) * np.exp(-SHELLS * a2)[None, :]
        nr, dr = n0 + Jm @ cn_, d0 + Jm @ cd_
        num = gg * nr[None, :] + (1 - gg) * n0
        den = gg * dr[None, :] + (1 - gg) * d0
        e = _expected_core(num, den, b_target)
        ma[i] = e["y_ma"]; bn[i] = e["y_bin"]; qq[i] = e["q"]
        for b, (lo, hi) in enumerate(STD_BANDS):
            lo_, hi_ = int(round(lo)), int(round(hi)) + 1
            bd[i, :, b] = qq[i] + (1 - qq[i]) * (e["cn"][:, hi_] - e["cn"][:, lo_]) / (e["cd"][:, hi_] - e["cd"][:, lo_])
    cube = dict(lam=np.asarray(lam_grid), g=np.asarray(g_grid), ma=ma, bn=bn, bd=bd, q=qq, bin_centres=e["bin_centres"],
                sx=float(sx_over_lam), b_target=float(b_target))
    if key is not None:
        _CUBES[k] = cube
    return cube


def cube_predict(cube, data):
    if data["kind"] == "bands":
        assert [tuple(map(float, b)) for b in data["bands"]] == [tuple(map(float, b)) for b in STD_BANDS], "unexpected bands"
        return cube["bd"]
    if data["kind"] == "bins":
        out = np.empty(cube["bn"].shape[:2] + (len(data["r"]),))
        for a in range(cube["bn"].shape[0]):
            for b in range(cube["bn"].shape[1]):
                out[a, b] = np.interp(data["r"], cube["bin_centres"], cube["bn"][a, b])
        return out
    ix = np.interp(data["r"], CENTRES, np.arange(len(CENTRES)))
    i0 = np.floor(ix).astype(int); i1 = np.minimum(i0 + 1, len(CENTRES) - 1); w = ix - i0
    return cube["ma"][..., i0] * (1 - w) + cube["ma"][..., i1] * w


def fit_cube(cube, data, y=None, err=None, err_scale=1.0, pred=None):
    """Profile chi-square over lambda (minimised over g on the grid) and intervals (delta chi2 = 1, 3.84)."""
    y = np.asarray(data["y"] if y is None else y, float)
    err = np.asarray(data["err"] if err is None else err, float) * err_scale
    pred = cube_predict(cube, data) if pred is None else pred
    chi = (((y - pred) / err) ** 2).sum(axis=2)                       # (n_lam, n_g)
    jg = chi.argmin(axis=1); prof = chi[np.arange(len(jg)), jg]
    i0 = int(prof.argmin()); c0 = float(prof[i0])
    lam = cube["lam"]

    def interval(delta):
        ok = prof <= c0 + delta
        lo = i0
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        hi = i0
        while hi < len(prof) - 1 and ok[hi + 1]:
            hi += 1
        return [float(lam[lo]), float(lam[hi])], bool(lo == 0 or hi == len(prof) - 1)
    i68, o68 = interval(1.0); i95, o95 = interval(3.84)
    g = float(cube["g"][jg[i0]])
    return dict(lam_best=float(lam[i0]), g_best=g, pi_best=float(1 - np.sqrt(g)), chi2_min=c0, dof=int(len(y) - 2), lam68=i68, lam95=i95,
                open_interval=bool(o68 or o95), at_g_bound=bool(g > 0.995), sx_over_lam=cube["sx"], q=float(cube["q"][i0, jg[i0]]),
                pred_best=pred[i0, jg[i0]].tolist(), lam_grid=lam.tolist(), chi2_profile=prof.tolist(), g_profile=cube["g"][jg].tolist())


def fit_lambda(data, coef, sx_over_lam=0.0, err_scale=1.0, b_target=None, key=None):
    """Fit wavelength lambda (um) and amplitude g = (1 - pi)^2 (pi = random-phase fraction, g <= 1) of the forward model to
    Heys's curve (`data`, see load_heys_data).  The somatic jitter sx/lambda is held fixed (it is degenerate with pi: both mostly
    rescale the amplitude).  Heys's shuffle level (data['baseline'], 0.05) sets the baseline alignment q.  Profile chi-square
    over lambda, 68% / 95% intervals from delta chi2 = 1 / 3.84, errors = data['err'] * err_scale."""
    b_target = data.get("baseline", 0.05) if b_target is None else b_target
    cube = get_cube(coef, sx_over_lam, b_target, key=key if key is not None else id(coef))
    return fit_cube(cube, data, err_scale=err_scale)


def _read_series_csv(path):
    import csv
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def load_heys_data(path=DIGITISED_CSV, variant="curve30", thin_um=30.0, rmax=256.0, verbose=True):
    """Heys's data for the fit.  Variants (all from `data/published/`, read off the published figure by `analysis/digitise/digitise_heys2014.py`):
      'curve30'  exact vector vertices of the grid-cell 30 um moving average in SI Fig S4A (series
                 'grid_movavg30_vector_SI_S4A'), thinned to one point per `thin_um` (non-overlapping windows); error = half-width of the
                 drawn SEM band (columns lower/upper);  baseline = mean of the shuffled curve ('shuffle_movavg30_raster_main');
      'bins10'   the thin 10 um-binned line ('grid_bin10_vector_SI_S4A'), error = band half-width x sqrt(3) (a 10 um bin holds about a third
                 of the pairs of a 30 um window; approximate);
      'raster30' the main-paper raster line ('grid_movavg30_raster_main'), thinned, error taken from the vector band at the same x;
      'bands4c'  Fig 4C bars from heys2014_fig4c.csv (20-50, 111-147, 200-256 um; SEM) if present;
      'eyeballed' the three values read by eye (EYEBALLED).
    If the series names are not those above (a different CSV layout), the columns are inferred from the header: x ('x_um', 'dist...'),
    y ('y', 'corr...', 'mean'), band ('lower'/'upper') or error ('sem', 'err'), and a series-label column ('series', 'curve', 'trace', ...).
    Without the CSV the eyeballed bands are returned.  Only points with 20 < r <= rmax (Heys's analysis range) are used."""
    if variant == "eyeballed" or not os.path.exists(path):
        e = EYEBALLED
        return dict(kind="bands", bands=e["bands"], y=e["y"], err=e["err"], baseline=e["baseline"], source=e["note"], file=None,
                    variant="eyeballed")
    rows = _read_series_csv(path)
    cols = list(rows[0].keys())
    low = {c: c.lower() for c in cols}
    scol = next((c for c in cols if low[c] in ("series", "curve", "trace", "label", "name", "line")), "series")

    def isnum(c):
        try:
            for r in rows[:50]:
                if r[c] not in ("", None):
                    float(r[c])
            return True
        except Exception:
            return False
    numc = [c for c in cols if c != scol and isnum(c)]
    xcol = "x_um" if "x_um" in cols else next((c for c in numc if any(k in low[c] for k in ("x", "dist", "um", "r_"))), numc[0])
    ycol = "y" if "y" in cols else next((c for c in numc if c != xcol and any(k in low[c] for k in ("corr", "mean", "y"))), [c for c in numc if c != xcol][0])
    lcol = "lower" if "lower" in cols else next((c for c in numc if "lower" in low[c] or low[c] in ("lo", "ylo")), None)
    ucol = "upper" if "upper" in cols else next((c for c in numc if "upper" in low[c] or low[c] in ("hi", "yhi")), None)
    ecol = next((c for c in numc if any(k in low[c] for k in ("sem", "err", "se_"))), None)
    ser = {}
    for r in rows:
        ser.setdefault(r.get(scol, ""), []).append(r)
    fl = lambda v: float(v) if v not in ("", None) else np.nan

    def arr(name, col):
        return np.array([fl(r[col]) for r in ser[name]])
    names = list(ser)
    vec = next((n for n in names if "vector" in n and "movavg" in n and "grid" in n), None)
    shuf = next((n for n in names if "shuffle" in n.lower() or "random" in n.lower()), None)
    base = float(np.nanmean(arr(shuf, ycol))) if shuf else 0.05
    if variant == "bands4c":
        p4 = os.path.join(os.path.dirname(path), "heys2014_fig4c.csv")
        if os.path.exists(p4):
            rr = [r for r in _read_series_csv(p4) if "grid" in r["series"] and "nongrid" not in r["series"] and "vector" in r["series"]] \
                or [r for r in _read_series_csv(p4) if "grid" in r["series"] and "nongrid" not in r["series"]]
            return dict(kind="bands", bands=[(float(r["x_lo_um"]), float(r["x_hi_um"])) for r in rr], y=[float(r["y"]) for r in rr],
                        err=[float(r["sem"]) for r in rr], baseline=base, source=f"digitised Fig 4C/S4B bars {os.path.basename(p4)}", file=os.path.basename(p4), variant=variant)
        return load_heys_data(path, "eyeballed")
    if vec is None:                                                       # generic fallback (other CSV layouts)
        sname = next((n for n in names if any(k in n.lower() for k in ("grid", "mov", "avg")) and "shuf" not in n.lower() and "non" not in n.lower()), names[0])
        if verbose:
            say(f"  generic CSV parse: series '{sname}', x '{xcol}', y '{ycol}', band '{lcol}'/'{ucol}', err '{ecol}'")
    else:
        sname = vec
    xx = arr(sname, xcol); yy = arr(sname, ycol)
    if lcol and ucol:
        hw = (arr(sname, ucol) - arr(sname, lcol)) / 2
    elif ecol:
        hw = arr(sname, ecol)
    else:
        hw = np.full(len(xx), np.nan)
    o = np.argsort(xx); xx, yy, hw = xx[o], yy[o], hw[o]
    if variant == "bins10":
        bn = next((n for n in names if "bin10" in n and "grid" in n), None)
        if bn is None:
            return load_heys_data(path, "curve30", thin_um, rmax, verbose)
        bx, by = arr(bn, xcol), arr(bn, ycol)
        err = np.interp(bx, xx, hw) * np.sqrt(3.0)
        keep = (bx > HEYS["min_pair_um"]) & (bx <= rmax)
        out = dict(kind="bins", r=bx[keep], y=by[keep], err=err[keep], baseline=base, source=f"digitised vector SI S4A 10 um bins {os.path.basename(path)}", file=os.path.basename(path))
    else:
        if variant == "raster30":
            rn = next((n for n in names if "raster_main" in n and "grid" in n), sname)
            rx, ry = arr(rn, xcol), arr(rn, ycol)
            hwr = np.interp(rx, xx, hw)
            xx, yy, hw = rx, ry, hwr
        keep = (xx > HEYS["min_pair_um"] - 1e-9) & (xx <= rmax)       # Heys's analysis range ends at 256 um (edge of the line)
        xx, yy, hw = xx[keep], yy[keep], hw[keep]
        sel = [0]
        for i in range(1, len(xx)):
            if xx[i] - xx[sel[-1]] >= thin_um - 1e-9:
                sel.append(i)
        xx, yy, hw = xx[sel], yy[sel], hw[sel]
        out = dict(kind="curve", r=xx, y=yy, err=np.where(np.isfinite(hw) & (hw > 0), hw, 0.03), baseline=base,
                   source=f"digitised {sname} thinned to {thin_um:.0f} um, {os.path.basename(path)}", file=os.path.basename(path))
    out["variant"] = variant
    if verbose:
        say(f"  data '{variant}': {os.path.relpath(path, paths.ROOT)} -> {len(out['y'])} points, shuffle level {base:.4f}")
    return out


# ---------------------------------------------------------------------------------------------
# 9. Positions, replicates, ceilings
# ---------------------------------------------------------------------------------------------
U_FINE = np.arange(0.02, 2.0, 0.002)


def kernel_positions(K, sx, n_boot=200, seed=5):
    """Trough and recovery (units of lambda) of the true statistic for jitter sx/lambda, module-bootstrap 95% intervals."""
    rng = np.random.default_rng(seed)
    f0 = locate_features(U_FINE, kernel_curve(kernel_coeffs(K), U_FINE, sx))
    boots = []
    for _ in range(n_boot):
        w = rng.multinomial(K["n_mod"], np.full(K["n_mod"], 1.0 / K["n_mod"])).astype(float)
        boots.append(locate_features(U_FINE, kernel_curve(kernel_coeffs(K, w), U_FINE, sx)))
    out = dict(f0)
    for f in ("u_trough", "u_rec", "ratio", "trough", "recov"):
        v = np.array([b[f] for b in boots])
        out[f + "_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


def shell_shares(coef):
    """Share of the numerator carried by each harmonic shell (m = 1, 3, 4, ...) relative to the retention probability."""
    n0, d0, cn, cd = coef
    return dict(shell=[int(m) for m in SHELLS[:6]], CN_over_D0=[float(c / d0) for c in cn[:6]], baseline_N0_over_D0=float(n0 / d0),
                fundamental_share=float(cn[0] / cn.sum()))


def kernel_phase_cut(K, t=None):
    """The kernel f(d_phi) = Num/Den along d_phi = (t, 0) and (t, t): expected profile correlation of two classifier-passing cells whose
    2-D phases differ by t (radians) -- the model's analogue of Heys Fig S5C (1-D slice correlation vs 2-D phase difference) -- next to
    the hexagonal-mean cos used by micromap_model."""
    t = np.linspace(0, np.pi, 25) if t is None else t
    tot = K["CNT"].sum()
    nn = K["NN"].sum(axis=0) / tot; dd = K["DD"].sum(axis=0) / tot if K["select"] else np.zeros(len(KM))
    n0 = K["N0"].sum() / tot; d0 = K["D0"].sum() / tot if K["select"] else 1.0
    out = dict(t=t.tolist())
    for name, (a, b) in (("axis", (1.0, 0.0)), ("diagonal", (1.0, 1.0))):
        ph = np.cos(np.outer(t, a * KN1 + b * KN2))
        out["true_" + name] = ((n0 + ph @ nn) / (d0 + ph @ dd)).tolist()
        d1, d2 = a * t, b * t
        out["cos_" + name] = ((np.cos(d1) + np.cos(d2) + np.cos(d2 - d1)) / 3).tolist()
    return out


def analytic_field_shares(s):
    """Harmonic shares of the 2-D Gaussian-field lattice itself (infinite track, no noise): weight M_m exp(-(kappa sigma)^2 m)."""
    ks = 4 * np.pi / np.sqrt(3.0) * s                       # kappa * sigma / (a) = 7.255 s
    mult = {1: 6, 3: 6, 4: 6, 7: 12, 9: 6, 12: 6, 13: 12}
    w = {m: mult[m] * np.exp(-(ks ** 2) * m) for m in mult}
    tot = sum(w.values())
    return {m: float(w[m] / tot) for m in (1, 3, 4, 7)}


def field_fit_summary(act):
    return dict(a_g_cm=act["a_g"], s=act["s"], sigma_f_cm=act["a_g"] * act["s"], fwhm_cm=2.355 * act["a_g"] * act["s"], r_peak_hz=act["r_peak"],
                tau_s=act["tau_s"], het_cv=act["het_cv"])


def find_curve_features(y, lam, lo=0.35, hi=0.95, rec_hi=1.6, rmax=256.0):
    """Trough = minimum of a Heys-style curve (centres CENTRES) in [lo, hi] lambda; recovery = maximum between trough + 0.25 lambda and
    min(rec_hi lambda, rmax)."""
    m1 = (CENTRES >= lo * lam) & (CENTRES <= hi * lam)
    if not m1.any():
        return np.nan, np.nan
    i_t = np.flatnonzero(m1)[np.argmin(y[m1])]
    m2 = (CENTRES >= CENTRES[i_t] + 0.25 * lam) & (CENTRES <= min(rec_hi * lam, rmax))
    if not m2.any():
        return float(CENTRES[i_t]), np.nan
    i_r = np.flatnonzero(m2)[np.argmax(y[m2])]
    return float(CENTRES[i_t]), float(CENTRES[i_r])


def run_replicates(n, lam, sx_over_lam, pi, act, p_pass, q, B_shuf, seed0, X_thin, verbose=True, example_B=1000, example_boot=500):
    """Explicit anatomical simulations of Heys-sized datasets (16 fields, 259 cells) at (lam, sx, pi).
    Returns the 30-um moving-average curves, within-dataset SEM, thinned values, band means, all-pair baselines, trough/recovery
    positions and shuffle-significance flags; the first replicate also gets 1000 shuffles and a field-level bootstrap."""
    rng = np.random.default_rng([seed0, 7])
    nC = len(CENTRES)
    R = dict(ma=np.empty((n, nC)), sem=np.empty((n, nC)), nn=np.empty((n, nC)), bins=np.empty((n, 28)), bands=np.empty((n, 3)),
             base=np.empty(n), tr=np.empty(n), rc=np.empty(n), p_hi=np.empty((n, nC)), p_lo=np.empty((n, nC)), ncells=np.empty(n),
             npairs=np.empty(n), sig_near=np.empty(n), sig_trough=np.empty(n), sig_rec=np.empty(n))
    example = None
    cpf = []
    t0 = time.time()
    for k in range(n):
        fields = simulate_dataset(seed0 + k, lam, sx_over_lam * lam, pi, act, p_pass)
        cpf.append(np.array([len(f_["x"]) for f_ in fields]))
        d, r, fid = dataset_pairs(fields, q)
        ma, sem, nn = window_curve(d, r, CENTRES, 15.0)
        R["ma"][k], R["sem"][k], R["nn"][k] = ma, sem, nn
        bc, bm, bcnt = bin_curve(d, r, 20.0, 10.0, 300.0)
        R["bins"][k] = bm
        R["bands"][k] = [band_mean(d, r, lo, hi) for lo, hi in STD_BANDS]
        R["base"][k] = r.mean()
        R["tr"][k], R["rc"][k] = find_curve_features(ma, lam)
        R["ncells"][k] = sum(len(f["x"]) for f in fields); R["npairs"][k] = len(d)
        Bk = example_B if k == 0 else B_shuf
        null = shuffle_null(fields, q, Bk, rng)
        R["p_hi"][k] = (null >= ma[None, :]).mean(axis=0); R["p_lo"][k] = (null <= ma[None, :]).mean(axis=0)
        near = (CENTRES >= 20) & (CENTRES <= 50); tro = (CENTRES >= 111) & (CENTRES <= 147); rec = (CENTRES >= 200) & (CENTRES <= 256)
        R["sig_near"][k] = np.mean(R["p_hi"][k][near] < 0.01); R["sig_trough"][k] = np.mean(R["p_lo"][k][tro] < 0.01)
        R["sig_rec"][k] = np.mean(R["p_hi"][k][rec] < 0.01)
        if k == 0:
            boot = field_bootstrap(fields, q, example_boot, rng)
            example = dict(ma=ma, sem=sem, null=null, boot=boot, bins=bm, bin_centres=bc, d=d, r=r, counts=[len(f_["x"]) for f_ in fields])
        if verbose and (k + 1) % 50 == 0:
            say(f"    replicate {k + 1}/{n}  ({time.time() - t0:.0f} s)")
    R["example"] = example
    R["cpf_all"] = np.concatenate(cpf)
    return R


def summarise_replicates(R, lam0, X_thin):
    ix = np.array([np.argmin(abs(CENTRES - x)) for x in X_thin])
    sd_rep = np.nanstd(R["ma"][:, ix], axis=0)
    sem_in = np.nanmean(R["sem"][:, ix], axis=0)
    out = dict(n=int(R["ma"].shape[0]), cells_mean=float(R["ncells"].mean()), cells_sd=float(R["ncells"].std()), pairs_mean=float(R["npairs"].mean()),
               cells_per_field_mean=float(R["cpf_all"].mean()), cells_per_field_sd=float(R["cpf_all"].std()),
               cells_per_field_range=[int(R["cpf_all"].min()), int(R["cpf_all"].max())],
               X_thin=[float(x) for x in X_thin], sd_between_datasets=sd_rep.tolist(), sem_within_dataset=sem_in.tolist(),
               inflation=(sd_rep / sem_in).tolist(), baseline_mean=float(R["base"].mean()), baseline_sd=float(R["base"].std()))
    tr, rc = R["tr"], R["rc"]
    out["trough_um"] = [float(np.nanpercentile(tr, p)) for p in (2.5, 50, 97.5)]
    out["recovery_um"] = [float(np.nanpercentile(rc, p)) for p in (2.5, 50, 97.5)]
    out["trough_over_lam"] = [v / lam0 for v in out["trough_um"]]
    out["recovery_over_lam"] = [v / lam0 for v in out["recovery_um"]]
    out["frac_recovery_found"] = float(np.mean(np.isfinite(rc)))
    out["sig_near_fraction"] = float(np.mean(R["sig_near"] >= 0.5))
    out["sig_trough_fraction"] = float(np.mean(R["sig_trough"] >= 0.5))
    out["sig_recovery_fraction"] = float(np.mean(R["sig_rec"] >= 0.5))
    out["band_means_mean"] = np.nanmean(R["bands"], axis=0).tolist(); out["band_means_sd"] = np.nanstd(R["bands"], axis=0).tolist()
    return out


# ---------------------------------------------------------------------------------------------
# 10. Orchestration
# ---------------------------------------------------------------------------------------------
STATISTIC_DEFINITION = dict(
    correlated_quantity=("Pearson correlation between the MEAN DF/F-versus-track-position traces ('mean track firing pattern') of two "
                         "classified grid cells; 5 cm bins over the 4 or 5 m virtual linear track; significant-transient-only traces; "
                         "running periods > 30 cm at > 1 cm/s"),
    quotes=[
        dict(page="1088 (PDF p.10)", text="The pairwise mean track firing pattern correlations for all classified grid cells and nongrid cells were computed as the Pearson's correlation between the mean DF/F versus track position traces"),
        dict(page="1088 (PDF p.10)", text="the mean DF/F was calculated as a function of linear track position in 5 cm bins spanning the length of the track"),
        dict(page="1088 (PDF p.10)", text="The distance between neurons was measured as the Euclidean distance between the centroids of each neuron's ROI"),
        dict(page="1088 (PDF p.10)", text="only pairwise track activity pattern correlations from neurons separated by more than 20 microns were included"),
        dict(page="1088 (PDF p.10)", text="a 30 micron pairwise distance window centered upon each micron for distances >20 microns ... binning the pairwise distances into 10 micron bins"),
        dict(page="1084 and 1088", text="the grid cells were left in the same location but were randomly assigned the mean track firing pattern of a different grid cell ... repeated 1,000 times"),
        dict(page="1080 (PDF p.2)", text="we identified 259 neurons as grid cells ... across 16 imaging fields (16 +/- 7 grid cells/field, range of 9-34) in 7 mice; field widths 44 +/- 24 cm, 0.5 +/- 0.1 fields per meter"),
        dict(page="1087 (PDF p.9)", text="4 m or 5 m virtual linear track (most experiments used the 5 m track)"),
        dict(page="1085 (PDF p.7)", text="the mean firing pattern of a particular grid cell on a one-dimensional linear track is likely the result of a linear traversal (slice) through the cell's grid field pattern in a two-dimensional environment"),
    ],
    grid_cell_classifier="Domnisoru et al. 2013 as described p.1088: 5 cm bins; in-field p >= 0.85 (>= 3 adjacent bins, transient on >= 20% of traversals); out-of-field p <= 0.25 (>= 2 bins); >= 3 transitions; in-field mean >= 2 x out-of-field; >= 30% of bins assigned; widest field < 100 cm",
)

ASSUMPTIONS = [
    "Activity model: a hexagonal lattice of Gaussian fields (spacing a_g, SD s*a_g) sliced by a straight track at a module-shared random orientation and offset; Poisson detected events with gamma amplitudes, exponential calcium decay, summation into one transient, significance threshold. (a_g, s, r_peak, tau) were calibrated to the single-cell statistics published in Heys (field width, fields/m, single/multi-field traversals, transients per recording, transient duration); several choices (tau, field width, heterogeneity) are degenerate and are varied as sensitivity arms.",
    "Classifier: the Domnisoru/Heys rules are applied to simulated traces with the 1,000-fold shuffle null replaced by its Gaussian analytic equivalent (SE from the pooled autocovariance); the published classifier may be stricter or looser.",
    "Noise is independent between cells (no shared trial-to-trial gain, neuropil or motion), and there is no spontaneous out-of-field firing; both would add shared variance. The reliability ceiling therefore is an upper bound; the model's own shuffle level (0.06) is close to Heys's 0.05, so no extra common-mode term is needed (a small baseline alignment q = -0.01 is applied).",
    "One module (one grid spacing and orientation) per imaging field; Heys notes fields may contain several modules, which lowers apparent correlation and is absorbed into pi.",
    "Map imperfection is represented only by somatic jitter sigma_x and a random-phase fraction pi (micromap_model.measure with sigma_phi = 0: no phase is estimated in Heys's experiment, so the Gu-calibrated phase-estimation noise is not applied); both rescale amplitude and are degenerate, so lambda is fitted at fixed sigma_x/lambda for several values.",
    "Cells are uniform in the field (Heys report modest clustering of grid cells, 134 vs 147 um); fields are 8 x 375 x 298 um plus 8 x (380-450 x 300-370 um); the anatomical lattice orientation is random per field; the map is isotropic (Heys's ML and DV profiles differ).",
    "Heys's error bands are SEM over pairs (treating pairs as independent); the fit inflates them by the ratio of the between-dataset SD to the within-dataset pair SEM measured in replicate datasets, and the interval procedure is checked for coverage on the replicates.",
    "The digitised curve is read from SI Fig S4A (vector) and agrees with Fig 4B; the last point at 260 um (line clipped at the axis) is excluded (analysis range 20-256 um).",
]


def pct(v, p):
    return float(np.nanpercentile(v, p))


def build_all_kernels(ACT, VAR, quick):
    nm = 60 if quick else 1200
    ns = 40 if quick else 500
    kernels = {}
    t0 = time.time()
    kernels["primary"] = build_kernel("primary", ACT, n_mod=nm)
    say(f"  kernel 'primary' ({nm} modules): single-cell pass fraction {kernels['primary']['pass_frac']:.3f}  ({time.time() - t0:.0f} s)")
    specs = [("tau1", VAR["tau1"], {}), ("het", VAR["het"], {}), ("narrow", VAR["narrow"], {}), ("wide", VAR["wide"], {}),
             ("no_selection", ACT, dict(select=False)), ("noise_free", ACT, dict(noise=False, select=False)),
             ("smoothed_profile", ACT, dict(smooth_profile=True))]
    for name, act, kw in specs:
        t0 = time.time()
        kernels[name] = build_kernel(name, act, n_mod=ns, seed0=600000 + 1000 * len(kernels), **kw)
        say(f"  kernel '{name}' ({ns} modules): pass fraction {kernels[name]['pass_frac']:.3f}  ({time.time() - t0:.0f} s)")
    return kernels


def coef_to_json(K):
    n0, d0, cn, cd = kernel_coeffs(K)
    return dict(N0=float(n0), D0=float(d0), CN=[float(x) for x in cn], CD=[float(x) for x in cd], shells=[int(m) for m in SHELLS],
                pass_frac=float(K["pass_frac"]), n_mod=int(K["n_mod"]), select=bool(K["select"]), noise=bool(K["noise"]))


def coef_from_json(d):
    return (float(d["N0"]), float(d["D0"]), np.array(d["CN"]), np.array(d["CD"]))


def run_fits(coefs, sx_list, data_variants, inflation=None, tag=""):
    """Fits for every statistic arm x jitter x data variant.  inflation: dict(r=array, f=array) applied to curve data errors."""
    out = {}
    for dv, data in data_variants.items():
        d = dict(data)
        scale = 1.0
        if inflation is not None and data["kind"] == "curve":
            scale = np.interp(data["r"], inflation["r"], inflation["f"])
        elif inflation is not None and data["kind"] == "bins":
            scale = float(np.mean(inflation["f"]))
        elif inflation is not None and data["kind"] == "bands":
            scale = float(np.mean(inflation["f"]))
        for cname, coef in coefs.items():
            for sx in sx_list:
                fit = fit_lambda(d, coef, sx, err_scale=scale, key=f"{tag}{cname}")
                for k in ("lam_grid", "chi2_profile", "g_profile"):
                    fit[k + "_full"] = fit.pop(k)
                out[f"{dv}|{cname}|sx{sx:.2f}"] = fit
    return out


def slim(fit):
    keep = ("lam_best", "g_best", "pi_best", "chi2_min", "dof", "lam68", "lam95", "open_interval", "at_g_bound", "sx_over_lam", "q", "pred_best")
    return {k: fit[k] for k in keep}


def main(argv=None):
    global LOGF
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true", help="smoke test at reduced counts (writes *_quick files)")
    ap.add_argument("--fit-only", action="store_true", help="re-fit lambda from heys_forward.json and the digitised CSV (no simulation)")
    ap.add_argument("--csv", default=DIGITISED_CSV, help="digitised Heys Fig 4B csv")
    args = ap.parse_args(argv)
    quick = args.quick
    suffix = "_quick" if quick else ""
    if args.fit_only:
        return fit_only(args.csv)
    LOGF = open(OUT_LOG.replace(".log", suffix + ".log"), "w")
    T0 = time.time()
    SEED = 20261027
    say("=" * 110)
    say("heys_forward.py: forward model of Heys, Rangarajan & Dombeck 2014 (Fig 4B/C) on the periodic grid-phase map")
    say("=" * 110)
    get_pair_p()
    OUT = dict(meta=dict(script="heys_forward.py", quick=quick, seed=SEED, numpy=np.__version__, started=time.strftime("%Y-%m-%d %H:%M:%S")),
               statistic=STATISTIC_DEFINITION, design=dict(HEYS=HEYS, micromap_model_HEYS=MM_HEYS, imported_from_micromap_model=list(_MM_FUNCS), micromap_J0_trough=J0_TROUGH,
                                                           micromap_J0_recovery=J0_RECOV, sigma_phi_Gu_not_used=SIGMA_PHI_GU),
               assumptions=ASSUMPTIONS)

    # ---- 1. activity calibration -------------------------------------------------------------------
    say("\nSECTION 1: calibrate the activity model to Heys's published single-cell statistics")
    say("  targets: " + ", ".join(f"{k} {v[0]}+/-{v[1]}" for k, v in TARGETS.items()) + "\n  (" + TARGET_NOTE + ")")
    ACT, ACT_STATS, TOP = calibrate_activity(dict(ACT_DEFAULT), quick=quick)
    say(f"  chosen: a_g {ACT['a_g']:.0f} cm, s {ACT['s']:.2f} (field SD {ACT['s'] * ACT['a_g']:.0f} cm, FWHM {2.355 * ACT['s'] * ACT['a_g']:.0f} cm), "
        f"r_peak {ACT['r_peak']:.2f} Hz, tau {ACT['tau_s']:.1f} s; J = {calib_J(ACT_STATS):.2f}")
    say(f"  achieved: width {ACT_STATS['width']:.1f} cm (SD {ACT_STATS['width_sd']:.1f}; published SD 24), fields/m {ACT_STATS['fpm']:.3f}, "
        f"multi-field traversals {ACT_STATS['multi']:.3f}, transients/cell {ACT_STATS['trans']:.1f}, duration {ACT_STATS['dur']:.2f} s; "
        f"fraction of random-phase cells passing the classifier {ACT_STATS['p_pass']:.3f}")
    VAR = {}
    VAR["tau1"] = dict(ACT, tau_s=1.0, a_g=100.0, s=0.13, r_peak=0.6)
    VAR["het"] = dict(ACT, het_cv=0.5)
    VAR["narrow"] = dict(ACT, s=0.10, r_peak=0.5)
    VAR["wide"] = dict(ACT, s=0.20, r_peak=0.35)
    var_stats = {}
    for name, a in VAR.items():
        st = activity_stats(a, seed=3, n_mod=40 if quick else 100)
        var_stats[name] = dict(params=field_fit_summary(a), stats=st)
        say(f"  variant {name:7s}: " + ", ".join(f"{k} {st[k]:.3g}" for k in ("p_pass", "width", "fpm", "multi", "trans", "dur")))
    OUT["activity"] = dict(primary=dict(params=field_fit_summary(ACT), stats=ACT_STATS, J=calib_J(ACT_STATS)), targets=TARGETS, top_candidates=TOP,
                           variants=var_stats, target_note=TARGET_NOTE)

    # self-test of the Fourier profile against a brute-force lattice sum
    rr = np.random.default_rng(1)
    mod = draw_module(rr, ACT, L=500.0); bas = module_basis(mod, ACT); ph = rr.uniform(0, 2 * np.pi, (6, 2))
    P = rate_profiles(ph, mod, bas)
    err = max(np.abs(P[c] - direct_profile(ph[c], mod, ACT)).max() for c in range(6))
    say(f"  self-test: Fourier profile vs brute-force lattice sum, max |difference| = {err:.2e}")
    OUT["selftest_profile_maxdiff"] = float(err)

    # ---- 2. kernels ---------------------------------------------------------------------------------
    say("\nSECTION 2: phase-difference kernels (E[rho | d_phi] as harmonic series), primary and sensitivity arms")
    kernels = build_all_kernels(ACT, VAR, quick)
    coefs = {k: kernel_coeffs(v) for k, v in kernels.items()}
    OUT["kernels"] = {k: coef_to_json(v) for k, v in kernels.items()}
    for k in kernels:
        OUT["kernels"][k]["shell_shares"] = shell_shares(coefs[k])
    OUT["field_spectrum_shares_primary"] = analytic_field_shares(ACT["s"])
    OUT["phase_kernel_cuts_primary"] = kernel_phase_cut(kernels["primary"])
    cuts = OUT["phase_kernel_cuts_primary"]
    say(f"  profile correlation against 2-D phase difference (model's Heys Fig S5C): d_phi 0 -> {cuts['true_axis'][0]:.2f}, pi/2 -> {cuts['true_axis'][12]:.2f}, pi -> {cuts['true_axis'][-1]:.2f} "
        f"(axis cut); cos(hex mean): 1.00, {cuts['cos_axis'][12]:.2f}, {cuts['cos_axis'][-1]:.2f}")
    sh = OUT["kernels"]["primary"]["shell_shares"]
    say(f"  primary: baseline N0/D0 = {sh['baseline_N0_over_D0']:.3f} (model shuffle level; Heys 0.0505), shell weights relative to D0 "
        f"{', '.join(f'm={m}: {c:.3f}' for m, c in zip(sh['shell'][:3], sh['CN_over_D0'][:3]))}; fundamental share of the shells {sh['fundamental_share']:.3f}; "
        f"Gaussian-field-spectrum prediction {OUT['field_spectrum_shares_primary']}")

    # ---- 3. positions -------------------------------------------------------------------------------
    say("\nSECTION 3 (i): trough and recovery in units of lambda, true statistic against cos(phase difference)")
    pos = {}
    SX_ARMS = [0.0, 0.06, 0.12, 0.18]
    nb = 40 if quick else 200
    for sx in SX_ARMS:
        pos[f"primary|sx{sx:.2f}"] = kernel_positions(kernels["primary"], sx, n_boot=nb)
        p = pos[f"primary|sx{sx:.2f}"]
        say(f"  primary  sx/lam {sx:.2f}: trough {p['u_trough']:.3f} [{p['u_trough_ci'][0]:.3f}, {p['u_trough_ci'][1]:.3f}]  recovery {p['u_rec']:.3f} "
            f"[{p['u_rec_ci'][0]:.3f}, {p['u_rec_ci'][1]:.3f}]  ratio {p['ratio']:.3f} [{p['ratio_ci'][0]:.3f}, {p['ratio_ci'][1]:.3f}]  "
            f"depth {p['trough']:+.3f} height {p['recov']:+.3f}")
    cosf = locate_features(U_FINE, kernel_curve(COEF_COS, U_FINE, 0.0))
    pos["cos_approximation"] = cosf
    say(f"  cos(phase difference) (= J0): trough {cosf['u_trough']:.4f}, recovery {cosf['u_rec']:.4f}, ratio {cosf['ratio']:.3f}  [micromap_model: 0.6098, 1.1166, 1.831]")
    for name in kernels:
        if name == "primary":
            continue
        for sx in (0.0, 0.12):
            pos[f"{name}|sx{sx:.2f}"] = kernel_positions(kernels[name], sx, n_boot=20 if quick else 60)
            p = pos[f"{name}|sx{sx:.2f}"]
            say(f"  {name:16s} sx/lam {sx:.2f}: trough {p['u_trough']:.3f} [{p['u_trough_ci'][0]:.3f}, {p['u_trough_ci'][1]:.3f}]  recovery {p['u_rec']:.3f} "
                f"[{p['u_rec_ci'][0]:.3f}, {p['u_rec_ci'][1]:.3f}]  ratio {p['ratio']:.3f}  depth {p['trough']:+.3f} height {p['recov']:+.3f}")
    # narrow-field noise-free extreme (not realistic): where would harmonics start to matter
    a8 = dict(ACT, s=0.08)
    K8 = build_kernel("noise_free_s0.08", a8, n_mod=40 if quick else 150, noise=False, select=False, seed0=777000)
    pos["noise_free_s0.08|sx0.00"] = kernel_positions(K8, 0.0, n_boot=20 if quick else 40)
    p = pos["noise_free_s0.08|sx0.00"]
    say(f"  noise-free very narrow fields (s 0.08, FWHM {2.355 * 0.08 * ACT['a_g']:.0f} cm): trough {p['u_trough']:.3f}, recovery {p['u_rec']:.3f}, ratio {p['ratio']:.3f}")
    Ksin = build_kernel("noise_free_sinusoid", dict(ACT, s=0.30), n_mod=40 if quick else 200, noise=False, select=False, seed0=778000)
    pos["noise_free_sinusoid|sx0.00"] = kernel_positions(Ksin, 0.0, n_boot=20 if quick else 60)
    p = pos["noise_free_sinusoid|sx0.00"]
    say(f"  limit check, noise-free almost sinusoidal fields (s 0.30): trough {p['u_trough']:.4f}, recovery {p['u_rec']:.4f}, ratio {p['ratio']:.3f} (must equal J0: 0.6098, 1.1166)")
    OUT["positions"] = pos

    # validation of the kernel against explicit anatomical simulation
    say("\nValidation: kernel composition against explicit anatomical simulation (cells on a 3.2 x 3.2 lambda sheet with jitter)")
    val = {}
    for sx in (0.0, 0.10):
        arm = build_arm("val", ACT, kernels["primary"]["pass_frac"], sx_over_lam=sx, n_mod=60 if quick else 500)
        F, Fc, Fa, Nn = arm_curves(arm)
        S = kernel_curve(coefs["primary"], U_C, sx)
        ok = np.isfinite(F) & (Nn > 300)
        rms = float(np.sqrt(np.mean((S[ok] - F[ok]) ** 2))); mx = float(np.abs(S[ok] - F[ok]).max())
        fe = locate_features(U_C, smooth_curve(F))
        val[f"sx{sx:.2f}"] = dict(rms=rms, max=mx, explicit_trough=fe["u_trough"], explicit_rec=fe["u_rec"])
        say(f"  sx/lam {sx:.2f}: RMS difference {rms:.4f}, max {mx:.4f}; explicit trough {fe['u_trough']:.3f}, recovery {fe['u_rec']:.3f}")
    OUT["validation_kernel_vs_explicit"] = val

    # ---- 4. ceiling ---------------------------------------------------------------------------------
    say("\nSECTION 4 (ii): reliability ceiling = correlation of two classifier-passing cells with IDENTICAL 2-D phase")
    nt = 40 if quick else 300
    ceil = {}
    for name, act in (("primary", ACT), ("tau1", VAR["tau1"]), ("het", VAR["het"]), ("narrow", VAR["narrow"]), ("wide", VAR["wide"])):
        c = twin_ceiling(act, n_mod=nt, seed0=900000 + 100 * len(ceil))
        ceil[name] = c
        say(f"  {name:8s}: twin correlation {c['twin_mean']:.3f} +/- {c['twin_sem']:.3f} (SD {c['twin_sd']:.3f}, n {c['twin_n']}); split-half "
            f"{c['splithalf']:.3f}, Spearman-Brown {c['splithalf_SB']:.3f}")
    ceil["no_selection_noise_free"] = dict(twin_mean=1.0, note="noise-free profiles of identical phase are identical")
    stress = {}
    for name, kw in (("half the event rate", dict(r_peak=ACT["r_peak"] * 0.5)), ("10 traversals", dict(ntrav_mean=10.0, ntrav_sd=2.0, ntrav_min=6)),
                     ("field-rate heterogeneity CV 1.0", dict(het_cv=1.0)),
                     ("all three", dict(r_peak=ACT["r_peak"] * 0.5, ntrav_mean=10.0, ntrav_sd=2.0, ntrav_min=6, het_cv=1.0))):
        c = twin_ceiling(dict(ACT, **kw), n_mod=max(nt // 2, 20), seed0=950000 + 100 * len(stress))
        stress[name] = c
        say(f"  stress test, {name:32s}: twin correlation {c['twin_mean']:.3f} +/- {c['twin_sem']:.3f}  (pass fraction {c['pass_frac']:.2f})")
    ceil["stress_tests"] = stress
    OUT["ceiling"] = ceil

    # ---- 5. data and fits ---------------------------------------------------------------------------
    say("\nSECTION 5 (iii): fit lambda to Heys's curve")
    variants = {}
    for dv in ("curve30", "bins10", "raster30", "bands4c", "eyeballed"):
        variants[dv] = load_heys_data(args.csv, dv)
    OUT["data"] = {k: dict(kind=v["kind"], source=v["source"], baseline=v["baseline"], y=[float(x) for x in v["y"]], err=[float(x) for x in v["err"]],
                           r=[float(x) for x in v["r"]] if "r" in v else None, bands=v.get("bands")) for k, v in variants.items()}
    primary_data = variants["curve30"]
    ps_ = plot_series(args.csv)
    CSV_MIN = None
    if ps_ and "line" in ps_:
        xl, yl = ps_["line"][0], ps_["line"][1]
        okx = (xl >= 60) & (xl <= 256)
        it = np.flatnonzero(okx)[np.argmin(yl[okx])]
        ir = np.flatnonzero(xl >= xl[it] + 30)
        ir = ir[np.argmax(yl[ir])] if len(ir) else it
        CSV_MIN = (xl[it], xl[ir])
        okp = (xl >= 20) & (xl <= 70)
        ip = np.flatnonzero(okp)[np.argmax(yl[okp])]
        OUT["data_features"] = dict(heys_thick_line_minimum_um=float(xl[it]), heys_minimum_value=float(yl[it]), heys_max_after_um=float(xl[ir]),
                                    heys_max_after_value=float(yl[ir]), ratio=float(xl[ir] / xl[it]), heys_peak_um=float(xl[ip]), heys_peak_value=float(yl[ip]))
    coefs_fit = {"true": coefs["primary"], "cos": COEF_COS}
    # first pass (SEM errors as drawn) to get the replicate generating parameters
    PRIM_SX = 0.06
    f0 = fit_lambda(primary_data, coefs["primary"], PRIM_SX, key="true")
    lam0, g0 = f0["lam_best"], f0["g_best"]; pi0 = 1 - np.sqrt(g0)
    say(f"  first pass (SEM as drawn), curve30, true statistic, sx/lam {PRIM_SX}: lambda {lam0:.0f} um, g {g0:.2f} (pi {pi0:.2f}), chi2 {f0['chi2_min']:.2f}/{f0['dof']}")

    # ---- 6. replicates -------------------------------------------------------------------------------
    say("\nSECTION 6: Heys-sized replicate datasets at the first-pass parameters (explicit anatomical simulation)")
    ex0 = expected_heys(coefs["primary"], lam0, PRIM_SX, pi0, primary_data["baseline"])
    nrep = 16 if quick else 400
    X = np.array(primary_data["r"])
    t0 = time.time()
    RR = run_replicates(nrep, lam0, PRIM_SX, pi0, ACT, kernels["primary"]["pass_frac"], ex0["q"], 40 if quick else 200, 4_000_000, X,
                        example_B=200 if quick else 1000, example_boot=100 if quick else 500)
    rs = summarise_replicates(RR, lam0, X)
    say(f"  {nrep} datasets in {time.time() - t0:.0f} s; cells per dataset {rs['cells_mean']:.0f} +/- {rs['cells_sd']:.0f} (Heys 259), pairs {rs['pairs_mean']:.0f}; grid cells per field "
        f"{rs['cells_per_field_mean']:.1f} +/- {rs['cells_per_field_sd']:.1f}, range {rs['cells_per_field_range'][0]}-{rs['cells_per_field_range'][1]} (Heys 16 +/- 7, 9-34: the spread arises from module acceptance alone); "
        f"all-pair (shuffle) level {rs['baseline_mean']:.3f} +/- {rs['baseline_sd']:.3f} (Heys 0.0505)")
    say(f"  pair-SEM inflation (between-dataset SD / within-dataset SEM) at r = {', '.join(f'{x:.0f}' for x in X)}: " + ", ".join(f"{v:.2f}" for v in rs["inflation"]))
    say(f"  apparent trough in a Heys-sized dataset: median {rs['trough_um'][1]:.0f} um ({rs['trough_over_lam'][1]:.2f} lambda), 95% range {rs['trough_um'][0]:.0f}-{rs['trough_um'][2]:.0f} um; "
        f"recovery median {rs['recovery_um'][1]:.0f} um ({rs['recovery_over_lam'][1]:.2f} lambda), 95% range {rs['recovery_um'][0]:.0f}-{rs['recovery_um'][2]:.0f} um (found in {rs['frac_recovery_found']:.2f})")
    if CSV_MIN is not None:
        rs["frac_datasets_trough_at_or_beyond_data"] = float(np.nanmean(RR["tr"] >= CSV_MIN[0] - 0.5))
        rs["frac_datasets_recovery_at_or_beyond_data"] = float(np.nanmean(RR["rc"] >= CSV_MIN[1] - 0.5))
        say(f"  Heys's apparent trough ({CSV_MIN[0]:.0f} um) is at or beyond that of {100 * rs['frac_datasets_trough_at_or_beyond_data']:.0f}% of model datasets (it lies at the {100 * (1 - rs['frac_datasets_trough_at_or_beyond_data']):.0f}th percentile); "
            f"its apparent recovery ({CSV_MIN[1]:.0f} um, search capped at 256 um) is at or beyond {100 * rs['frac_datasets_recovery_at_or_beyond_data']:.0f}%")
    say(f"  shuffle-significance (p < 0.01 over >= half the window): 20-50 um above shuffle in {rs['sig_near_fraction']:.2f} of datasets; 111-147 below in {rs['sig_trough_fraction']:.2f}; "
        f"200-256 above in {rs['sig_recovery_fraction']:.2f} (Heys: yes, yes, not different)")
    # validate expected curve against the replicate mean
    mrep = np.nanmean(RR["ma"], axis=0)
    rms_curve = float(np.sqrt(np.nanmean((mrep - ex0["y_ma"]) ** 2)))
    say(f"  replicate-mean curve vs kernel-expected curve: RMS difference {rms_curve:.4f} (sampling SE of the mean about {np.nanmean(np.nanstd(RR['ma'], axis=0)) / np.sqrt(nrep):.4f})")
    rs["rms_mean_curve_vs_expected"] = rms_curve
    say("  within-dataset pair SEM of the model at r = " + ", ".join(f"{x:.0f}" for x in X) + ": " + ", ".join(f"{v:.3f}" for v in rs["sem_within_dataset"]))
    say("  SEM band drawn by Heys at the same r                       : " + ", ".join(f"{v:.3f}" for v in primary_data["err"]) +
        "   (agreement checks the pair-level spread of the simulated correlations and the pair counts)")
    rs["heys_drawn_sem"] = [float(v) for v in primary_data["err"]]
    infl = dict(r=np.array(X, float), f=np.maximum(np.array(rs["inflation"], float), 1.0))
    rs["inflation_used"] = infl["f"].tolist()

    # ---- 7. final fits with inflated errors ---------------------------------------------------------
    SX_FIT = [0.0, 0.06, 0.12, 0.18]
    fits = run_fits(coefs_fit, SX_FIT, variants, inflation=infl, tag="infl_")
    say("  fits with SEM x inflation (profile chi-square; 68% / 95% intervals):")
    for key, f in fits.items():
        dv, cn_, sxs = key.split("|")
        if dv in ("curve30", "bins10", "bands4c") and cn_ in ("true", "cos"):
            say(f"    {dv:9s} {cn_:4s} {sxs}: lambda {f['lam_best']:.0f} um [68% {f['lam68'][0]:.0f}-{f['lam68'][1]:.0f}; 95% {f['lam95'][0]:.0f}-{f['lam95'][1]:.0f}]  "
                f"g {f['g_best']:.2f} (pi {f['pi_best']:.2f})  chi2 {f['chi2_min']:.2f}/{f['dof']}" + ("  [at g=1]" if f["at_g_bound"] else ""))
    # coverage of the interval procedure on the replicates (curve at X, errors = between-dataset SD)
    cube = get_cube(coefs["primary"], PRIM_SX, primary_data["baseline"], key="true")
    pred_X = cube_predict(cube, dict(kind="curve", r=X))
    ix = np.array([np.argmin(abs(CENTRES - x)) for x in X])
    sd_rep = np.array(rs["sd_between_datasets"])
    cov68 = cov95 = 0; lam_hats = []
    dlam = []
    for k in range(nrep):
        fr = fit_cube(cube, dict(y=RR["ma"][k, ix], err=sd_rep), pred=pred_X)
        lam_hats.append(fr["lam_best"])
        cov68 += fr["lam68"][0] <= lam0 <= fr["lam68"][1]; cov95 += fr["lam95"][0] <= lam0 <= fr["lam95"][1]
    lam_hats = np.array(lam_hats)
    rs["lambda_hat_replicates"] = dict(mean=float(lam_hats.mean()), sd=float(lam_hats.std()), p16=pct(lam_hats, 16), p84=pct(lam_hats, 84),
                                       p2_5=pct(lam_hats, 2.5), p97_5=pct(lam_hats, 97.5), truth=float(lam0), coverage68=cov68 / nrep, coverage95=cov95 / nrep)
    L = rs["lambda_hat_replicates"]
    say(f"  parametric bootstrap at lambda0 = {lam0:.0f}: lambda-hat mean {L['mean']:.0f}, SD {L['sd']:.0f}, 68% range {L['p16']:.0f}-{L['p84']:.0f}, 95% range {L['p2_5']:.0f}-{L['p97_5']:.0f}; "
        f"coverage of the profile intervals (errors = between-dataset SD): 68% -> {L['coverage68']:.2f}, 95% -> {L['coverage95']:.2f}")
    OUT["replicates"] = rs
    OUT["fit"] = {k: slim(v) for k, v in fits.items()}
    primary_fit = fits[f"curve30|true|sx{PRIM_SX:.2f}"]
    cos_fit = fits[f"curve30|cos|sx{PRIM_SX:.2f}"]
    OUT["fit_profiles"] = {k: dict(lam=v["lam_grid_full"], chi2=v["chi2_profile_full"], g=v["g_profile_full"]) for k, v in fits.items()
                           if k.startswith("curve30") and "sx0.06" in k}
    OUT["primary_result"] = dict(data="curve30 (digitised SI Fig S4A vector, thinned to 30 um, r <= 256 um)", arm=f"true statistic, sx/lambda {PRIM_SX}",
                                 lambda_um=primary_fit["lam_best"], interval68=primary_fit["lam68"], interval95=primary_fit["lam95"],
                                 g=primary_fit["g_best"], pi=primary_fit["pi_best"], chi2=primary_fit["chi2_min"], dof=primary_fit["dof"],
                                 cos_approximation_lambda_um=cos_fit["lam_best"], cos_interval68=cos_fit["lam68"], cos_interval95=cos_fit["lam95"])
    resid = (np.asarray(primary_data["y"]) - np.asarray(primary_fit["pred_best"])) / (np.asarray(primary_data["err"]) * np.interp(primary_data["r"], infl["r"], infl["f"]))
    OUT["primary_result"]["residuals_sigma"] = [float(v) for v in resid]
    OUT["primary_result"]["fit_points_um"] = [float(v) for v in primary_data["r"]]
    say("  residuals (data - model)/(SEM x inflation) at r = " + ", ".join(f"{x:.0f}" for x in primary_data["r"]) + ": " + ", ".join(f"{v:+.1f}" for v in resid))
    # ridge in (sigma_x, pi)
    ridge = []
    for sx in (0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24):
        fr = fit_lambda(primary_data, coefs["primary"], sx, err_scale=np.interp(primary_data["r"], infl["r"], infl["f"]), key="true")
        ridge.append(dict(sx_over_lam=sx, sigma_x_um=sx * fr["lam_best"], lam=fr["lam_best"], g=fr["g_best"], pi=fr["pi_best"], at_g_bound=fr["at_g_bound"],
                          chi2=fr["chi2_min"]))
    OUT["ridge"] = ridge
    say("  ridge (curve30, true statistic): " + "; ".join(f"sx/lam {r['sx_over_lam']:.2f} -> lam {r['lam']:.0f}, pi {r['pi']:.2f}" + (" (g=1)" if r["at_g_bound"] else "") for r in ridge))
    # sensitivity of lambda to the activity model
    sens = {}
    scale = np.interp(primary_data["r"], infl["r"], infl["f"])
    for name in kernels:
        fr = fit_lambda(primary_data, coefs[name], PRIM_SX, err_scale=scale, key=name)
        sens[name] = dict(lam=fr["lam_best"], lam68=fr["lam68"], lam95=fr["lam95"], pi=fr["pi_best"], chi2=fr["chi2_min"])
    OUT["lambda_vs_activity_model"] = sens
    say("  lambda by activity-model variant (curve30, sx/lam 0.06): " + "; ".join(f"{k} {v['lam']:.0f}" for k, v in sens.items()))
    # the five best-calibrated activity parameter sets (all within the published tolerances): ceiling, positions, lambda
    plateau = []
    for i, t in enumerate(TOP):
        a = dict(ACT, **t["act"])
        Kp = build_kernel(f"plateau{i}", a, n_mod=40 if quick else 500, seed0=700000 + 1000 * i)
        cp = kernel_coeffs(Kp)
        fp = locate_features(U_FINE, kernel_curve(cp, U_FINE, 0.0))
        tcp = twin_ceiling(a, n_mod=40 if quick else 300, seed0=960000 + 100 * i)
        flp = fit_lambda(primary_data, cp, PRIM_SX, err_scale=scale, key=f"plateau{i}")
        plateau.append(dict(params=t["act"], J=t["J"], pass_frac=Kp["pass_frac"], u_trough_sx0=fp["u_trough"], u_rec_sx0=fp["u_rec"], twin_ceiling=tcp["twin_mean"],
                            lam=flp["lam_best"], lam68=flp["lam68"], lam95=flp["lam95"], pi=flp["pi_best"]))
        say(f"  calibration plateau #{i + 1} (J {t['J']:.2f}; tau {t['act']['tau_s']:.1f}, a_g {t['act']['a_g']:.0f}, s {t['act']['s']:.2f}, r_peak {t['act']['r_peak']:.2f}): "
            f"ceiling {tcp['twin_mean']:.3f}, trough {fp['u_trough']:.3f}, recovery {fp['u_rec']:.3f} lambda, fitted lambda {flp['lam_best']:.0f} um [{flp['lam68'][0]:.0f}-{flp['lam68'][1]:.0f}], pi {flp['pi_best']:.2f}")
    OUT["calibration_plateau"] = plateau
    ceil["calibration_plateau_range"] = [min(x["twin_ceiling"] for x in plateau), max(x["twin_ceiling"] for x in plateau)]
    say(f"  ceiling over the five best calibrations: {ceil['calibration_plateau_range'][0]:.2f}-{ceil['calibration_plateau_range'][1]:.2f}")

    # ---- 8. ceiling comparison -----------------------------------------------------------------------
    d0 = primary_data["baseline"]
    perfect = expected_heys(coefs["primary"], primary_fit["lam_best"], 0.0, 0.0, d0)
    near_band = band_value(perfect, 20, 50)
    obs_near = variants["bands4c"]["y"][0] if variants["bands4c"]["kind"] == "bands" else 0.167
    cc = ceil["primary"]["twin_mean"]
    comp = dict(twin_ceiling=cc, perfect_map_near_band_prediction=float(near_band), perfect_map_at_lambda_um=primary_fit["lam_best"],
                heys_near_band=float(obs_near), heys_peak=float(OUT.get("data_features", {}).get("heys_peak_value", np.max(primary_data["y"]))), shuffle_level=float(d0),
                observed_over_ceiling_near=float(obs_near / cc), observed_excess_over_perfect_excess=float((obs_near - d0) / (near_band - d0)),
                ceiling_needed_for_perfect_map=float(cc * (obs_near - d0) / (near_band - d0)))
    OUT["ceiling_comparison"] = comp
    say(f"\n  ceiling {cc:.2f} (range {min(v['twin_mean'] for k, v in ceil.items() if k not in ('no_selection_noise_free', 'stress_tests', 'calibration_plateau_range')):.2f}-{max(v['twin_mean'] for k, v in ceil.items() if k not in ('no_selection_noise_free', 'stress_tests', 'calibration_plateau_range')):.2f} "
        f"across activity variants) against Heys's neighbour band {obs_near:.3f} (peak {comp['heys_peak']:.2f}); a PERFECT map would give {near_band:.2f} in the 20-50 um band at lambda "
        f"{primary_fit['lam_best']:.0f}; the data's excess over shuffle is {100 * comp['observed_excess_over_perfect_excess']:.0f}% of that; a perfect map would need a ceiling of "
        f"{comp['ceiling_needed_for_perfect_map']:.2f} to fit")

    # Heys-style (30 um window, Heys pair-distance density) positions of the expected curves at the fitted parameters
    ex_t = expected_heys(coefs["primary"], primary_fit["lam_best"], PRIM_SX, primary_fit["pi_best"], d0)
    ex_c = expected_heys(COEF_COS, cos_fit["lam_best"], PRIM_SX, cos_fit["pi_best"], d0)
    ft = find_curve_features(ex_t["y_ma"], primary_fit["lam_best"], rmax=300.0); fcs = find_curve_features(ex_c["y_ma"], cos_fit["lam_best"], rmax=300.0)
    OUT["positions_heys_style"] = dict(
        true=dict(lam_um=primary_fit["lam_best"], trough_um=ft[0], recovery_um=ft[1], trough_over_lam=ft[0] / primary_fit["lam_best"], recovery_over_lam=ft[1] / primary_fit["lam_best"]),
        cos=dict(lam_um=cos_fit["lam_best"], trough_um=fcs[0], recovery_um=fcs[1], trough_over_lam=fcs[0] / cos_fit["lam_best"], recovery_over_lam=fcs[1] / cos_fit["lam_best"]))
    say(f"  Heys-style expected curves at the fitted parameters: true trough {ft[0]:.0f} um ({ft[0] / primary_fit['lam_best']:.3f} lambda), recovery {ft[1]:.0f} um ({ft[1] / primary_fit['lam_best']:.3f}); "
        f"cos approx trough {fcs[0]:.0f} um ({fcs[0] / cos_fit['lam_best']:.3f}), recovery {fcs[1]:.0f} um ({fcs[1] / cos_fit['lam_best']:.3f}); Heys's thick line: minimum at "
        f"{float(CSV_MIN[0]):.0f} um, maximum after it at {float(CSV_MIN[1]):.0f} um" if CSV_MIN is not None else "")

    # ---- 9. curves, figure, json -----------------------------------------------------------------------
    lam_show = [150, 180, round(primary_fit["lam_best"]), 230, 260, 300]
    curves = {}
    for lam in lam_show:
        cube_p = cube
        il = int(np.argmin(abs(cube["lam"] - lam)))
        chi_g = (((np.asarray(primary_data["y"]) - cube_p_pred(cube, primary_data)[il]) / (np.asarray(primary_data["err"]) * scale)) ** 2).sum(axis=1)
        jg = int(chi_g.argmin())
        curves[str(lam)] = dict(g=float(cube["g"][jg]), chi2=float(chi_g[jg]), y_ma=cube["ma"][il, jg].tolist())
    OUT["curves_true_sx0.06"] = dict(centres_um=CENTRES.tolist(), by_lambda=curves)
    exd = RR["example"]
    OUT["example_dataset"] = dict(
        note="one simulated Heys-sized dataset at the first-pass parameters; moving average (30 um) and 10 um bins as Heys; shuffle null from 1,000 within-field reassignments; "
             "field bootstrap from 500 resamples of the 16 fields; envelope = 2.5-97.5% of the replicate datasets",
        lam_um=lam0, sx_over_lam=PRIM_SX, pi=float(pi0), centres_um=CENTRES.tolist(), ma=exd["ma"].tolist(), sem=exd["sem"].tolist(),
        bin_centres_um=exd["bin_centres"].tolist(), bins=exd["bins"].tolist(), cells_per_field=exd["counts"],
        shuffle_mean=exd["null"].mean(axis=0).tolist(), shuffle_p2_5=np.percentile(exd["null"], 2.5, axis=0).tolist(),
        shuffle_p97_5=np.percentile(exd["null"], 97.5, axis=0).tolist(), bootstrap_p2_5=np.nanpercentile(exd["boot"], 2.5, axis=0).tolist(),
        bootstrap_p97_5=np.nanpercentile(exd["boot"], 97.5, axis=0).tolist(), replicate_p2_5=np.nanpercentile(RR["ma"], 2.5, axis=0).tolist(),
        replicate_p97_5=np.nanpercentile(RR["ma"], 97.5, axis=0).tolist(), replicate_mean=np.nanmean(RR["ma"], axis=0).tolist(),
        expected_kernel=ex0["y_ma"].tolist())
    pt = pos[f"primary|sx0.00"]
    OUT["answers"] = dict(
        i_positions=dict(
            statement=(f"The trough and recovery of the true profile-correlation statistic sit at the same places, in units of lambda, as for cos(phase difference) "
                       f"(J0: 0.610 and 1.117): shifts of {pt['u_trough'] - pos['cos_approximation']['u_trough']:+.3f} and {pt['u_rec'] - pos['cos_approximation']['u_rec']:+.3f} lambda for a perfect map "
                       f"at the calibrated field size (FWHM {2.355 * ACT['s'] * ACT['a_g']:.0f} cm); at most {max(abs(x['u_trough_sx0'] - pos['cos_approximation']['u_trough']) for x in plateau):.3f} "
                       f"and {max(abs(x['u_rec_sx0'] - pos['cos_approximation']['u_rec']) for x in plateau):.3f} lambda over the five best calibrations; "
                       f"{abs(pos['narrow|sx0.00']['u_trough'] - pos['cos_approximation']['u_trough']):.3f} and {abs(pos['narrow|sx0.00']['u_rec'] - pos['cos_approximation']['u_rec']):.3f} for narrow fields "
                       f"(FWHM {2.355 * VAR['narrow']['s'] * VAR['narrow']['a_g']:.0f} cm); {abs(pos['noise_free_s0.08|sx0.00']['u_trough'] - pos['cos_approximation']['u_trough']):.3f} and "
                       f"{abs(pos['noise_free_s0.08|sx0.00']['u_rec'] - pos['cos_approximation']['u_rec']):.3f} only for noise-free fields of FWHM 19 cm. "
                       f"Reason: a 1-D slice of a hexagonal lattice of realistic fields carries {100 * OUT['kernels']['primary']['shell_shares']['fundamental_share']:.0f}% of its cell-specific "
                       f"variance in the fundamental (Gaussian-field spectrum alone: {100 * OUT['field_spectrum_shares_primary'][1]:.0f}%), so the correlation is cos-like in the 2-D phase "
                       f"difference; the compressed trough (depth {pt['trough']:+.2f} against -0.40) comes from the positive baseline ({OUT['kernels']['primary']['shell_shares']['baseline_N0_over_D0']:.2f}) and "
                       f"the non-negative, sparse profiles, not from a different spatial period. A Heys-sized dataset scatters far more: apparent trough 95% range "
                       f"{rs['trough_over_lam'][0]:.2f}-{rs['trough_over_lam'][2]:.2f} lambda."),
            true_sx0=dict(trough=pt["u_trough"], trough_ci=pt["u_trough_ci"], recovery=pt["u_rec"], recovery_ci=pt["u_rec_ci"], ratio=pt["ratio"]),
            cos=dict(trough=pos["cos_approximation"]["u_trough"], recovery=pos["cos_approximation"]["u_rec"], ratio=pos["cos_approximation"]["ratio"]),
            shift_trough=pt["u_trough"] - pos["cos_approximation"]["u_trough"], shift_recovery=pt["u_rec"] - pos["cos_approximation"]["u_rec"]),
        ii_ceiling=dict(
            twin_ceiling_primary=ceil["primary"]["twin_mean"], range_activity_variants=[min(v["twin_mean"] for k, v in ceil.items() if k not in ("no_selection_noise_free", "stress_tests", "calibration_plateau_range")),
                                                                                        max(v["twin_mean"] for k, v in ceil.items() if k not in ("no_selection_noise_free", "stress_tests", "calibration_plateau_range"))],
            heys_neighbour_band=comp["heys_near_band"], heys_peak=comp["heys_peak"], perfect_map_band_prediction=comp["perfect_map_near_band_prediction"],
            ceiling_needed_for_perfect_map=comp["ceiling_needed_for_perfect_map"]),
        iii_lambda=OUT["primary_result"])
    OUT["meta"]["runtime_s"] = time.time() - T0
    try:
        make_figure(OUT, fits, RR, primary_data, variants, kernels, coefs, ceil, comp, curves, infl, ex0, PRIM_SX, pos, OUT_PNG.replace(".png", suffix + ".png"))
        say("  figure written")
    except Exception as e:
        import traceback; traceback.print_exc()
        say("  figure failed:", repr(e))
    pr = OUT["primary_result"]; A = OUT["answers"]; cm = OUT["ceiling_comparison"]
    say("\n" + "=" * 110)
    say("SUMMARY")
    say("=" * 110)
    ci = lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]"
    say(f"(i) true statistic (perfect map): trough {A['i_positions']['true_sx0']['trough']:.3f} lambda {ci(A['i_positions']['true_sx0']['trough_ci'])}, recovery "
        f"{A['i_positions']['true_sx0']['recovery']:.3f} {ci(A['i_positions']['true_sx0']['recovery_ci'])}; cos(phase difference): {A['i_positions']['cos']['trough']:.3f}, {A['i_positions']['cos']['recovery']:.3f}; "
        f"shifts {A['i_positions']['shift_trough']:+.3f}, {A['i_positions']['shift_recovery']:+.3f} lambda")
    say(f"(ii) ceiling (identical-phase pairs) {cm['twin_ceiling']:.2f}; five best calibrations {ceil['calibration_plateau_range'][0]:.2f}-{ceil['calibration_plateau_range'][1]:.2f}; Heys neighbour band {cm['heys_near_band']:.3f} "
        f"(peak {cm['heys_peak']:.2f}) = {100 * cm['observed_over_ceiling_near']:.0f}% of the ceiling; perfect-map prediction in the 20-50 um band {cm['perfect_map_near_band_prediction']:.2f}")
    say(f"(iii) lambda = {pr['lambda_um']:.0f} um, 68% [{pr['interval68'][0]:.0f}, {pr['interval68'][1]:.0f}], 95% [{pr['interval95'][0]:.0f}, {pr['interval95'][1]:.0f}] (true statistic, sigma_x/lambda 0.06, "
        f"{pr['data']}); cos approximation {pr['cos_approximation_lambda_um']:.0f} [{pr['cos_interval68'][0]:.0f}, {pr['cos_interval68'][1]:.0f}]; amplitude g = {pr['g']:.2f} (pi = {pr['pi']:.2f})")
    json.dump(OUT, open(OUT_JSON.replace(".json", suffix + ".json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    say(f"\nDONE in {(time.time() - T0) / 60:.1f} min; wrote heys_forward{suffix}.json/.png/.log")


def cube_p_pred(cube, data):
    return cube_predict(cube, data)


# ---------------------------------------------------------------------------------------------
# 11. Figure and the stand-alone re-fit
# ---------------------------------------------------------------------------------------------
def plot_series(csv_path=DIGITISED_CSV):
    """Full-resolution digitised series for plotting (vector thick line with SEM band, shuffle level, 10 um bins)."""
    if not os.path.exists(csv_path):
        return None
    rows = _read_series_csv(csv_path)
    ser = {}
    for r in rows:
        ser.setdefault(r.get("series", ""), []).append(r)
    fl = lambda v: float(v) if v not in ("", None) else np.nan
    g = lambda n, c: np.array([fl(r[c]) for r in ser[n]])
    out = {}
    vec = next((n for n in ser if "vector" in n and "movavg" in n and "grid" in n), None)
    if vec:
        out["line"] = (g(vec, "x_um"), g(vec, "y"), g(vec, "lower"), g(vec, "upper"))
    sh = next((n for n in ser if "shuffle" in n), None)
    if sh:
        out["shuffle"] = (g(sh, "x_um"), g(sh, "y"))
    bn = next((n for n in ser if "bin10" in n and "grid" in n), None)
    if bn:
        out["bins"] = (g(bn, "x_um"), g(bn, "y"))
    return out


def make_figure(OUT, fits, RR, data, variants, kernels, coefs, ceil, comp, curves, infl, ex0, PRIM_SX, pos, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(17.5, 10.2))
    plt.rcParams.update({"font.size": 9})
    BL, OR, GR, RD, PU = "#1f5fa8", "#d9730d", "#6b6b6b", "#c0392b", "#6a3d9a"
    ps = plot_series()
    # (a) positions in units of lambda -------------------------------------------------------------
    a = ax[0, 0]
    u = np.linspace(0.02, 1.9, 600)
    j = j0(2 * np.pi * u)
    S0 = kernel_curve(coefs["primary"], u, 0.0); S1 = kernel_curve(coefs["primary"], u, 0.12)
    p0 = pos["primary|sx0.00"]; p1 = pos["primary|sx0.12"]; pc = pos["cos_approximation"]
    a.plot(u, j, "--", c="k", lw=1.2, label="cos(phase diff), hexagonal mean = J0")
    a.plot(u, S0, c=BL, lw=2, label="true statistic, perfect map (sigma_x = 0)")
    a.plot(u, S1, c=OR, lw=1.8, label="true statistic, sigma_x = 0.12 lambda")
    a.axhline(0, c="#bbbbbb", lw=0.6)
    for pp, col, y0 in ((pc, "k", -0.55), (p0, BL, -0.5), (p1, OR, -0.45)):
        a.plot([pp["u_trough"]], [pp["trough"] if col != "k" else float(j0(2 * np.pi * pp["u_trough"]))], "v", c=col, ms=6)
        a.plot([pp["u_rec"]], [pp["recov"] if col != "k" else float(j0(2 * np.pi * pp["u_rec"]))], "^", c=col, ms=6)
    a.text(0.98, 0.60, f"trough:   J0 {pc['u_trough']:.3f};  true {p0['u_trough']:.3f} [{p0['u_trough_ci'][0]:.3f}-{p0['u_trough_ci'][1]:.3f}] (sx 0), {p1['u_trough']:.3f} (sx 0.12)\n"
                       f"recovery: J0 {pc['u_rec']:.3f};  true {p0['u_rec']:.3f} [{p0['u_rec_ci'][0]:.3f}-{p0['u_rec_ci'][1]:.3f}] (sx 0), {p1['u_rec']:.3f} (sx 0.12)\n"
                       "(triangles mark the extrema; units of lambda)",
           transform=a.transAxes, fontsize=7.3, va="top", ha="right", bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.9))
    a.set_xlabel("anatomical distance / lambda"); a.set_ylabel("expected pair statistic")
    a.set_title("(i) trough and recovery: true profile correlation vs cos approximation", fontsize=9.5)
    a.legend(fontsize=7.5, loc="upper right"); a.set_ylim(-0.55, 1.05)
    # (b) harmonic shares ---------------------------------------------------------------------------
    b = ax[0, 1]
    sh = OUT["kernels"]["primary"]["shell_shares"]
    ms = sh["shell"][:4]
    cn = np.array(sh["CN_over_D0"][:4]); share = cn / cn.sum()
    fs = OUT["field_spectrum_shares_primary"]
    x = np.arange(len(ms))
    b.bar(x - 0.27, [1, 0, 0, 0], 0.26, color="k", alpha=0.6, label="cos approximation")
    b.bar(x, share, 0.26, color=BL, label="simulated true statistic (shells of the phase-difference kernel)")
    b.bar(x + 0.27, [fs.get(m, 0) for m in ms], 0.26, color=GR, alpha=0.7, label="Gaussian-field lattice spectrum alone")
    b.set_xticks(x); b.set_xticklabels([f"m={m}\n(|K|={np.sqrt(m):.2f} k)" for m in ms])
    b.set_ylabel("share of the cell-specific (non-baseline) variance"); b.set_ylim(0, 1.05)
    b.text(0.98, 0.55, f"baseline (shuffle level) N0/D0 = {sh['baseline_N0_over_D0']:.3f}\nfundamental carries {100 * sh['fundamental_share']:.0f}%",
           transform=b.transAxes, ha="right", fontsize=8)
    b.set_title("why positions barely move: 1-D slices are ~90% fundamental", fontsize=9.5); b.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.98))
    # (c) predicted curves for several lambda vs data -------------------------------------------------
    c = ax[0, 2]
    if ps and "line" in ps:
        x_, y_, lo_, up_ = ps["line"]
        c.fill_between(x_, lo_, up_, color="#bbbbbb", alpha=0.6, label="Heys Fig 4B / S4A: mean +/- SEM band (digitised)")
        c.plot(x_, y_, c="k", lw=1.5, label="Heys grid cells, 30 um moving average")
    if ps and "shuffle" in ps:
        c.plot(ps["shuffle"][0], ps["shuffle"][1], c=RD, lw=1.2, label="Heys shuffled data")
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(curves)))
    for (lam, cv), col in zip(curves.items(), cols):
        c.plot(CENTRES, cv["y_ma"], c=col, lw=1.4, label=f"model lambda {lam} um (g {cv['g']:.2f}, chi2 {cv['chi2']:.1f})")
    c.set_xlim(15, 262); c.set_ylim(-0.05, 0.27)
    c.set_xlabel("pairwise distance (um)"); c.set_ylabel("mean track-pattern correlation")
    c.set_title("(iii) forward model for several lambda (amplitude refitted at each)", fontsize=9.5); c.legend(fontsize=6.6, loc="upper right")
    # (d) example dataset ------------------------------------------------------------------------------
    d = ax[1, 0]
    ex = RR["example"]
    env_lo, env_hi = np.nanpercentile(RR["ma"], [2.5, 97.5], axis=0)
    d.fill_between(CENTRES, env_lo, env_hi, color=BL, alpha=0.13, label="95% of Heys-sized datasets (model)")
    nlo, nhi = np.nanpercentile(ex["null"], [2.5, 97.5], axis=0)
    d.fill_between(CENTRES, nlo, nhi, color=RD, alpha=0.25, label="shuffle null 95% (this dataset, 1,000)")
    d.plot(CENTRES, ex["null"].mean(axis=0), c=RD, lw=1)
    blo, bhi = np.nanpercentile(ex["boot"], [2.5, 97.5], axis=0)
    d.fill_between(CENTRES, blo, bhi, color=OR, alpha=0.3, label="field-bootstrap 95% (this dataset)")
    d.plot(CENTRES, ex["ma"], c=OR, lw=1.6, label="one simulated Heys-sized dataset")
    d.plot(CENTRES, ex0["y_ma"], "--", c=BL, lw=1.4, label="kernel-expected curve")
    if ps and "line" in ps:
        d.plot(ps["line"][0], ps["line"][1], c="k", lw=1.2, label="Heys data")
    d.set_xlim(15, 262); d.set_ylim(-0.12, 0.35)
    d.set_xlabel("pairwise distance (um)"); d.set_ylabel("mean correlation")
    d.set_title("sampling variability of a 16-field, 259-cell dataset", fontsize=9.5); d.legend(fontsize=6.6, loc="upper right")
    # (e) chi2 profiles ---------------------------------------------------------------------------------
    e = ax[1, 1]
    for key, col, ls, lab in ((f"curve30|true|sx{PRIM_SX:.2f}", BL, "-", "true statistic, curve (SEM x inflation)"),
                              (f"curve30|cos|sx{PRIM_SX:.2f}", "k", "--", "cos approximation, curve"),
                              (f"bins10|true|sx{PRIM_SX:.2f}", OR, "-", "true statistic, 10 um bins"),
                              (f"bands4c|true|sx{PRIM_SX:.2f}", PU, ":", "true statistic, three Fig 4C bands")):
        f = fits[key]
        e.plot(f["lam_grid_full"], np.array(f["chi2_profile_full"]) - f["chi2_min"], c=col, ls=ls, lw=1.6, label=f"{lab}: {f['lam_best']:.0f} um [{f['lam68'][0]:.0f}-{f['lam68'][1]:.0f}]")
    e.axhline(1, c="#999999", lw=0.8, ls=":"); e.axhline(3.84, c="#999999", lw=0.8, ls=":")
    e.set_ylim(0, 8); e.set_xlim(130, 330)
    e.set_xlabel("lambda (um)"); e.set_ylabel("profile chi2 - minimum")
    e.set_title("lambda best fit; dotted lines delta chi2 = 1 and 3.84", fontsize=9.5); e.legend(fontsize=6.8, loc="upper right")
    # (f) ceiling ---------------------------------------------------------------------------------------
    g = ax[1, 2]
    names = ["primary", "tau1", "het", "narrow", "wide"]
    labels = ["anchored\n(primary)", "tau 1 s", "field-rate\nheterogeneity", "narrow\nfields", "wide\nfields"]
    vals = [ceil[n]["twin_mean"] for n in names]
    errs = [1.96 * ceil[n]["twin_sem"] for n in names]
    g.bar(range(len(names)), vals, yerr=errs, color=BL, alpha=0.8, capsize=3)
    g.bar([len(names)], [ceil["primary"]["splithalf_SB"]], color=GR, alpha=0.8)
    g.axhspan(0.165, 0.2, color=RD, alpha=0.35, label="Heys neighbour correlation, 0.17-0.2")
    g.axhline(comp["perfect_map_near_band_prediction"], c=OR, ls="--", lw=1.5, label="model prediction for a PERFECT map, 20-50 um band")
    g.axhline(0.0505, c=GR, ls=":", lw=1.0, label="Heys shuffle level 0.05")
    for k_, st_ in enumerate(ceil["stress_tests"].values()):
        pass
    sv = ceil["stress_tests"]
    g.bar([len(names) + 1], [sv["all three"]["twin_mean"]], color=PU, alpha=0.8)
    g.set_xticks(range(len(names) + 2)); g.set_xticklabels(labels + ["split-half\n(SB-corrected)", "stress test*"], fontsize=7)
    g.text(0.02, 0.985, "* half the event rate, 10 traversals, field-rate heterogeneity CV 1", transform=g.transAxes, fontsize=6.5, va="top")
    g.set_ylim(0, 1.0); g.set_ylabel("correlation of two cells with identical phase")
    g.legend(fontsize=6.8, loc="upper right", bbox_to_anchor=(1.0, 0.95))
    g.set_title("(ii) reliability ceiling of the statistic at r -> 0", fontsize=9.5)
    fig.suptitle("Forward model of Heys, Rangarajan & Dombeck (2014) Fig 4B on the periodic phase map", fontsize=11.5, y=0.995)
    plt.tight_layout(rect=(0, 0, 1, 0.985))
    plt.savefig(path, dpi=140)
    plt.close(fig)


def fit_only(csv_path):
    """Stand-alone re-fit: coefficients and inflation from heys_forward.json, data from the digitised CSV (no simulation)."""
    global LOGF
    LOGF = open(OUT_LOG.replace(".log", "_fit.log"), "w")
    OUT = json.load(open(paths.rec("heys_forward.json")))
    coefs = {k: coef_from_json(v) for k, v in OUT["kernels"].items()}
    infl = dict(r=np.array(OUT["replicates"]["X_thin"]), f=np.array(OUT["replicates"].get("inflation_used", OUT["replicates"]["inflation"])))
    say(f"fit-only: kernels {list(coefs)}; inflation at {infl['r'].tolist()} = {np.round(infl['f'], 2).tolist()}")
    res = {}
    for dv in ("curve30", "bins10", "raster30", "bands4c", "eyeballed"):
        data = load_heys_data(csv_path, dv)
        scale = np.interp(data["r"], infl["r"], infl["f"]) if data["kind"] == "curve" else float(np.mean(infl["f"]))
        for name in ("primary", "tau1", "het", "narrow", "wide"):
            for sx in (0.0, 0.06, 0.12, 0.18):
                f = fit_lambda(data, coefs[name], sx, err_scale=scale, key=f"fo_{name}")
                res[f"{dv}|{name}|sx{sx:.2f}"] = slim(f)
        fc = fit_lambda(data, COEF_COS, 0.06, err_scale=scale, key="fo_cos")
        res[f"{dv}|cos|sx0.06"] = slim(fc)
        f = res[f"{dv}|primary|sx0.06"]
        say(f"  {dv:9s} true (sx/lam 0.06): lambda {f['lam_best']:.0f} um [68% {f['lam68'][0]:.0f}-{f['lam68'][1]:.0f}; 95% {f['lam95'][0]:.0f}-{f['lam95'][1]:.0f}] g {f['g_best']:.2f} "
            f"pi {f['pi_best']:.2f} chi2 {f['chi2_min']:.2f}/{f['dof']} | cos approx lambda {fc['lam_best']:.0f} [68% {fc['lam68'][0]:.0f}-{fc['lam68'][1]:.0f}]")
    OUT["fit_refit"] = dict(csv=os.path.basename(csv_path), time=time.strftime("%Y-%m-%d %H:%M:%S"), results=res)
    json.dump(OUT, open(OUT_JSON, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    say("updated heys_forward.json['fit_refit']")


if __name__ == "__main__":
    main()
