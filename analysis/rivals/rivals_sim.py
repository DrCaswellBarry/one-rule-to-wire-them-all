"""Simulation of data sets of each published design under each account.

Explicit simulation of data sets of each published design under each account, for the parametric bootstrap (`r2_boot_dog.py`,
`r2_combined.py`) through the pools of `t2_pools.py` and `t2_pools_dog.py` (Figures 4B to 4E; Methods, Rival accounts of the
published curves). The measurement is simulated by the paper's own functions (`heys_forward`: activity along the track, calcium events,
the grid-cell classifier, correlation of mean traces; `gu_forward`: estimation of two-dimensional phase from slices, phase distance);
only the map that assigns a phase to each cell is replaced.

The map.  A cell at tissue position x has the two-dimensional phase (in cycles, Cartesian coordinates of the unit cell)
    p(x) = R (x + x0) / lam  +  delta(x)  +  0.06 N(0, I),
and phases on the first two waves phi_j = 2 pi u_j . p (u_1 = (1, 0), u_2 = (1/2, sqrt(3)/2)); a fraction pi = 1 - sqrt(g) of cells has random
phases.  R (x + x0) / lam is the lattice map of the manuscript (absent when lam is infinite); delta is a smooth Gaussian random field (two
independent components) of variance V = 4 cycles^2 and Gaussian correlation of length L = 2 pi sqrt(V) xi, drawn afresh for every field of
view as a sum of 128 random plane waves, so that E cos(n . dphi) is multiplied by exp(-m r^2 / 2 xi^2) (absent when xi is infinite); the last
term is the scatter of the manuscript (sigma_x = 0.06 lam) written as a scatter of phase.  This gives exactly the profiles of rivals_common.py:
'periodic' (xi infinite), 'gauss' (lam infinite), 'damped' (xi = kappa lam), 'none' (g = 0).
For 'periodic' the manuscript's functions are called unchanged, so those data sets are the manuscript's own replicates.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, time
import numpy as np
import rivals_common as C
from rivals_common import HF, GF, M2

ACT_H = dict(HF.ACT_DEFAULT)
_p = C.J_HEYS["activity"]["primary"]["params"]
ACT_H.update(a_g=_p["a_g_cm"], s=_p["s"], r_peak=_p["r_peak_hz"], tau_s=_p["tau_s"], het_cv=_p.get("het_cv", 0.0))
P_PASS_H = float(C.J_HEYS["kernels"]["primary"]["pass_frac"])
S_EXTRA = float(C.J_GU["measurement_model"]["sigma_extra_rad"])
V_FIELD, M_RFF, SCATTER_CYC = 4.0, 128, 0.06
U = np.array([[1.0, 0.0], [0.5, np.sqrt(3.0) / 2]])
HIST_EDGES = np.arange(0.0, 501.0, 10.0)


def acc_dict(account, par, g, kappa=C.KAPPA_C):
    """Account as used by the simulator: lam and xi in um (infinite when absent) and the amplitude g."""
    if account == "none":
        return dict(account="none", lam=np.inf, xi=np.inf, g=0.0)
    if account == "periodic":
        return dict(account="periodic", lam=float(par), xi=np.inf, g=float(g))
    if account == "gauss":
        return dict(account="gauss", lam=np.inf, xi=float(par), g=float(g))
    if account == "damped":
        return dict(account="damped", lam=float(par), xi=float(kappa * par), g=float(g), kappa=float(kappa))
    if account == "dog":                                   # surround that does not recover (Mexican hat with the shape of the coupling)
        return dict(account="dog", lam=np.inf, xi=np.inf, g=float(g), s=float(par))
    raise ValueError(account)


def dog_wavelength(rng, s):
    """A map whose local wavelength varies from field to field: each field is a lattice map of wavelength 2 pi / q, with q drawn
    from w(q) = (s^2 q / 3) [exp(-s^2 q^2 / 8) - exp(-s^2 q^2 / 2)], the radial two-dimensional spectrum of the 'dog' profile times q, so that
    the expected similarity over fields is E J0(q r) = c_dog(r) = [4 exp(-2 r^2 / s^2) - exp(-r^2 / 2 s^2)] / 3 (and c_dog(sqrt(m) r) for
    harmonic m, as rivals_common.py assumes). w = (4/3) Rayleigh(2 / s) - (1/3) Rayleigh(1 / s): drawn by rejection from Rayleigh(2 / s) with
    acceptance 1 - exp(-3 s^2 q^2 / 8)."""
    while True:
        q = rng.rayleigh(2.0 / s)
        if rng.random() < 1.0 - np.exp(-3.0 * s * s * q * q / 8.0):
            return 2 * np.pi / q


def field_account(acc, seed):
    """the account as used inside one field of view (only 'dog' differs between fields)"""
    if acc["account"] != "dog":
        return acc
    return dict(acc, lam=float(dog_wavelength(np.random.default_rng([seed, 5]), acc["s"])))


def make_distortion(rng, xi):
    if not np.isfinite(xi):
        return None
    L = 2 * np.pi * np.sqrt(V_FIELD) * xi
    return rng.standard_normal((2, M_RFF, 2)) / L, rng.uniform(0, 2 * np.pi, (2, M_RFF))


def phases(rng, x, x0, rot, acc, dist):
    n = len(x)
    p = np.zeros((n, 2))
    if np.isfinite(acc["lam"]):
        R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
        p += ((x + x0) @ R.T) / acc["lam"]
    if dist is not None:
        q, th = dist
        amp = np.sqrt(2 * V_FIELD / M_RFF)
        for c in (0, 1):
            p[:, c] += amp * np.cos(x @ q[c].T + th[c][None, :]).sum(1)
    p += SCATTER_CYC * rng.standard_normal((n, 2))
    phi = 2 * np.pi * (p @ U.T)
    pi = 1.0 - np.sqrt(acc["g"])
    if pi > 0:
        m = rng.random(n) < pi
        phi[m] = rng.uniform(0, 2 * np.pi, (int(m.sum()), 2))
    return np.mod(phi, 2 * np.pi)


# ---------------------------------------------------------------------------------------------
# Heys design (copy of heys_forward.simulate_dataset / simulate_field with the map replaced)
# ---------------------------------------------------------------------------------------------
def heys_field(seed, acc, size, n_cand):
    r_geo = np.random.default_rng([seed, 0]); r_pos = np.random.default_rng([seed, 1])
    r_mea = np.random.default_rng([seed, 2]); r_act = np.random.default_rng([seed, 3])
    mod = HF.draw_module(r_geo, ACT_H)
    basis = HF.module_basis(mod, ACT_H)
    acc = field_account(acc, seed)
    lam_ref = acc["lam"] if np.isfinite(acc["lam"]) else 200.0
    rot = r_pos.uniform(0, 2 * np.pi); x0 = r_pos.uniform(0, lam_ref, 2)
    xb = np.c_[r_pos.uniform(0, size[0], n_cand), r_pos.uniform(0, size[1], n_cand)]
    if acc["account"] == "periodic":                       # the manuscript's own call
        K, _ = HF.hex_basis(acc["lam"])
        pb = HF.measure(r_mea, xb + x0, K, sigma_x=0.06 * acc["lam"], sigma_phi=0.0, pi_mix=1.0 - np.sqrt(acc["g"]), shear=0.0, rot=rot)
    else:
        pb = phases(r_mea, xb, x0, rot, acc, make_distortion(r_mea, acc["xi"]))
    Pb = HF.rate_profiles(pb, mod, basis)
    Mb, tr = HF.simulate_traces(r_act, Pb, mod, ACT_H)
    ii = np.flatnonzero(HF.classify(Mb, tr, ACT_H["bin_cm"]))
    return dict(x=xb[ii], phi=pb[ii], M=Mb[ii])


def heys_dataset(seed, acc):
    cells_target = HF.HEYS["n_cells"]
    nc = max(int(round(HF.HEYS["cpf_mean"] / max(P_PASS_H, 0.05))), 4)
    for attempt in range(40):
        rng = np.random.default_rng([seed, 99, attempt])
        fields = []
        for f in range(HF.HEYS["n_fields"]):
            size = HF.HEYS["fov_small"] if f < HF.HEYS["n_small"] else (rng.uniform(*HF.HEYS["fov_large"][0]), rng.uniform(*HF.HEYS["fov_large"][1]))
            fields.append(heys_field(seed * 1000 + f + 100000 * attempt, acc, size, nc))
        tot = sum(len(fd["x"]) for fd in fields)
        if abs(tot - cells_target) <= 0.12 * cells_target:
            break
    D, R = [], []
    for fd in fields:
        n = len(fd["x"])
        if n > 1:
            iu, ju = np.triu_indices(n, 1)
            d = np.hypot(*(fd["x"][iu] - fd["x"][ju]).T)
            r = HF.corr_matrix(fd["M"])[iu, ju]
            use = d > HF.HEYS["min_pair_um"]
            D.append(d[use]); R.append(r[use])
    d = np.concatenate(D); r = np.concatenate(R)
    ma, sem, nn = HF.window_curve(d, r, HF.CENTRES, 15.0)
    return dict(ma=ma, base=float(r.mean()), npairs=int(len(d)), ncells=int(tot), hist=np.histogram(d, bins=HIST_EDGES)[0], pair_sd=float(r.std()))


# ---------------------------------------------------------------------------------------------
# Gu designs (copy of gu_forward._dataset_worker / sim_field_gu with the map replaced)
# ---------------------------------------------------------------------------------------------
def gu_design(name):
    if name == "gu1":
        return dict(name=name, n_fov=17, mean_cells=35.0, target_pairs=10246.0, sp_pool=np.asarray(GF.SP_MODULE1, float), placement=dict(C.J_GU["placement"]["best"]), nb=16)
    return dict(name=name, n_fov=11, mean_cells=17.0, target_pairs=1536.0, sp_pool=np.asarray(C.J_M2["fit_module2"]["replicates"]["design"]["spacing_pool_cm"], float),
                placement=dict(C.J_M2["placement"]["best"]), nb=13)


def gu_field(seed, acc, n_keep, spacing_cm, placement, p_pass=0.7):
    if acc["account"] == "periodic":                       # the manuscript's own call
        return GF.sim_field_gu(seed, acc["lam"], 0.06 * acc["lam"], 1.0 - np.sqrt(acc["g"]), n_keep, spacing_cm, "slice+", S_EXTRA, 0.0, placement=placement)
    fov = GF.GU["fov"]
    acc = field_account(acc, seed)
    r_geo = np.random.default_rng([seed, 0]); r_pos = np.random.default_rng([seed, 1]); r_mea = np.random.default_rng([seed, 2])
    r_act = np.random.default_rng([seed, 3]); r_fit = np.random.default_rng([seed, 4])
    lam_ref = acc["lam"] if np.isfinite(acc["lam"]) else 200.0
    rot = r_pos.uniform(0, 2 * np.pi); x0 = r_pos.uniform(0, 3 * lam_ref, 2)
    parents = None
    if placement is not None and placement.get("kind") == "cluster":
        parents = np.c_[r_pos.uniform(0, fov[0], placement["n_par"]), r_pos.uniform(0, fov[1], placement["n_par"])]
    mod = GF.gu_module(r_geo, spacing_cm)
    basis = HF.module_basis(mod, GF.ACT)
    mod_hat, basis_hat = GF.fitted_module(r_fit, mod)
    dist = make_distortion(r_mea, acc["xi"])
    xs, phs = [], []
    got = 0
    for _ in range(12):
        n_b = int(np.ceil((n_keep - got) / max(p_pass, 0.05) * 1.35 + 3))
        xb = GF.place_cells(r_pos, n_b, fov, placement, parents)
        pb = phases(r_mea, xb, x0, rot, acc, dist)
        idx, ph = GF.estimate_phases(r_act, pb, mod, basis, mod_hat, basis_hat, S_EXTRA)
        xs.append(xb[idx]); phs.append(ph)
        got += len(idx)
        if got >= n_keep:
            break
    return dict(x=np.vstack(xs)[:n_keep], phi_hat=np.vstack(phs)[:n_keep])


def gu_dataset(seed, acc, des):
    rng = np.random.default_rng([seed, 99])
    n_list = GF.draw_counts(rng, des["n_fov"], des["mean_cells"], target_pairs=des["target_pairs"])
    D, S = [], []
    for f, n in enumerate(n_list):
        sp = rng.choice(des["sp_pool"])
        fd = gu_field(seed * 1000 + f, acc, int(n), sp, des["placement"])
        d, s = GF.field_pairs(fd)
        D.append(d); S.append(s)
    d = np.concatenate(D); s = np.concatenate(S)
    mean, sem, cnt = GF.binned_curve(d, s)                 # the 16 bins of Fig 4G; sliced to the design's bins
    nb = des["nb"]
    return dict(mean=mean[:nb], sem=sem[:nb], cnt=cnt[:nb], overall=float(s.mean()), npairs=int(len(d)), ncells=int(n_list.sum()), pair_sd=float(s.std()))


def work(args):
    cname, seed, acc = args
    if cname == "heys":
        return heys_dataset(seed, acc)
    return gu_dataset(seed, acc, gu_design(cname))


def run_pool(cname, acc, n, seed0, workers=4):
    """n data sets of design cname under account acc; returns stacked arrays."""
    import multiprocessing as mp
    tasks = [(cname, seed0 + k, acc) for k in range(n)]
    if workers <= 1:
        res = [work(t) for t in tasks]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            res = pool.map(work, tasks, chunksize=max(1, n // (workers * 8)))
    if cname == "heys":
        idx = C.get_curve("heys")["idx"]
        ma = np.array([r["ma"] for r in res])
        return dict(Y=ma[:, idx], ma=ma[:, ::5], base=np.array([r["base"] for r in res]), npairs=np.array([r["npairs"] for r in res]), ncells=np.array([r["ncells"] for r in res]),
                    hist=np.array([r["hist"] for r in res]), pair_sd=np.array([r["pair_sd"] for r in res]))
    return dict(Y=np.array([r["mean"] for r in res]), sem=np.array([r["sem"] for r in res]), cnt=np.array([r["cnt"] for r in res]), base=np.array([r["overall"] for r in res]),
                npairs=np.array([r["npairs"] for r in res]), ncells=np.array([r["ncells"] for r in res]), pair_sd=np.array([r["pair_sd"] for r in res]))
