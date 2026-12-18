"""Fits of rival accounts to the three published distance curves (Figures 4B to 4E).

Rival accounts of the three published distance curves, fitted through the forward models of the paper (Figures 4B to 4E and S9D to
S9F; Methods, Rival accounts of the published curves).

Each curve (Heys et al., 2014; Gu et al., 2018, smallest modules, `gu1`; Gu et al., 2018, next-larger modules, `gu2`) is fitted
through the kernels, pair densities, baseline alignment and inflated errors of `heys_forward.py`, `gu_forward.py` and
`gu_module2_fit.py`, using the machinery of `rivals_common.py`. Accounts of how phase is laid out in the tissue: none = no map; gauss =
nearby cells alike with a smooth fall-off; damped = alike nearby and unlike at about 0.6 wavelengths with no recovery (J0 times a
Gaussian envelope of width 0.5 wavelengths); periodic = the periodic map of the paper. Variants for robustness: exp (exponential
fall-off), ricker and dog (Mexican hats), and damped with the envelope free. The script also compares its fits with earlier fits
kept in the records (`fig4_rivals/t2_fits.json`, `fig4_alternatives_alt.json`) and checks the periodic curve against the model curves
drawn in the figure (`fig4_model_curves.json`).

Inputs: `heys_forward.json`, `gu_forward.json`, `gu_module2_fit.json` and the records named above.
Outputs, in OUT_DIR/fig4_rivals: `r1_fits.json` and `r1_fits.log`.
Command (from the repository root):
    python analysis/rivals/r1_fits.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import time, json, os
import numpy as np
from scipy.stats import chi2 as chi2_dist
import rivals_figcommon as R
from rivals_figcommon import C

T0 = time.time()
say = R.Log("r1_fits.log")
APPROVED = ["none", "gauss", "damped", "periodic"]
VARIANTS = ["exp", "ricker", "dog"]
NAMES = dict(none="no map", gauss="smooth fall-off (Gaussian)", exp="smooth fall-off (exponential)", damped="surround, no recovery (envelope 0.5 wavelengths)",
             ricker="Mexican hat (Ricker)", dog="Mexican hat (shape of the coupling)", periodic="periodic map")
KAPPAS = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, np.inf]


def ic(chi2, k, n):
    aic = chi2 + 2 * k
    return dict(aic=float(aic), aicc=float(aic + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.nan)), bic=float(chi2 + k * np.log(n)))


def weights(aicc):
    a = np.array(aicc, float); d = a - a.min(); w = np.exp(-d / 2)
    return d, w / w.sum()


def theta(acc, par):
    th = dict(C.ACCOUNTS[acc].get("fixed", {}))
    if acc != "none":
        th[C.ACCOUNTS[acc]["par"]] = par
    return th


OUT = dict(meta=dict(script="r1_fits.py", machinery="rivals_common.py", scatter_rad=C.A_SCATTER, kappa_damped=C.KAPPA_C,
                     g_grid_step=float(C.G_FINE[1] - C.G_FINE[0]), names=NAMES, approved=APPROVED, variants=VARIANTS))
for cname in ("heys", "gu1", "gu2"):
    cur = C.get_curve(cname); n = len(cur["y"])
    say("=" * 110); say(f"{cur['label']}: {n} points; aligned level {cur['base']:.4f}; errors = drawn SEM x inflation of the forward model"); say("=" * 110)
    res = {}
    for acc in APPROVED + VARIANTS:
        tab = C.build_table(cur, acc)
        f = C.fit_table(cur, tab)
        k = C.ACCOUNTS[acc]["k"]
        th = theta(acc, f["par"])
        rr, yy = C.fine_curve(cur, acc, th, f["g"])
        res[acc] = dict(name=NAMES[acc], k=k, par_name=C.ACCOUNTS[acc]["par"], par=(None if acc == "none" else f["par"]), g=f["g"], chi2=f["chi2"], dof=n - k,
                        p_chi2=float(chi2_dist.sf(f["chi2"], n - k)), **ic(f["chi2"], k, n), at_edge=f["at_edge"], g_at_bound=f["g_at_bound"],
                        pred=f["pred"], resid_sigma=(cur["y"] - f["pred"]) / cur["err"], fine_r=rr, fine_y=yy, theta=th,
                        true_amplitude=float(f["g"] * np.exp(-C.A2)), profile_par=tab["par"], profile_chi2=f["profile"])
    d, w = weights([res[a]["aicc"] for a in APPROVED])
    for a, dd, ww in zip(APPROVED, d, w):
        res[a]["d_aicc"] = float(dd); res[a]["akaike_weight"] = float(ww)
    best2 = min(["gauss", "damped", "periodic"], key=lambda a: res[a]["chi2"])
    s2 = max(1.0, res[best2]["chi2"] / (n - 2))
    say(f"{'account':52s} {'k':>2s} {'parameter':>14s} {'g':>6s} {'chi2':>7s} {'dof':>4s} {'P':>8s} {'AICc':>7s} {'dAICc':>6s} {'weight':>7s}")
    for a in APPROVED + VARIANTS:
        v = res[a]; ps = "" if a == "none" else f"{v['par_name']} = {v['par']:.0f} um"
        wtxt = f"{v['akaike_weight']:7.3f}" if a in APPROVED else "       "
        dtxt = f"{v['d_aicc']:6.2f}" if a in APPROVED else "      "
        say(f"{NAMES[a]:52s} {v['k']:2d} {ps:>14s} {v['g']:6.3f} {v['chi2']:7.2f} {v['dof']:4d} {v['p_chi2']:8.1e} {v['aicc']:7.2f} {dtxt} {wtxt}"
            + ("  [edge]" if v["at_edge"] else "") + ("  [g at 1]" if v["g_at_bound"] else ""))
    say(f"  best non-periodic of the main accounts: {min(['none', 'gauss', 'damped'], key=lambda a: res[a]['chi2'])}; misfit scale s^2 (best two-parameter main account {best2}) = {s2:.2f}")
    # envelope free
    fam = []
    for kap in KAPPAS:
        tab = C.build_table(cur, "periodic") if np.isinf(kap) else C.build_table(cur, "damped", fixed=dict(kappa=kap))
        f = C.fit_table(cur, tab)
        fam.append(dict(kappa=kap, lam=f["par"], g=f["g"], chi2=f["chi2"]))
    kb = min(fam, key=lambda q: q["chi2"])
    res["damped_free"] = dict(name="J0 x Gaussian envelope, envelope free", k=3, family=fam, best=kb, **ic(kb["chi2"], 3, n))
    say(f"  envelope free (3 parameters): best kappa {kb['kappa']}, lambda {kb['lam']:.0f} um, chi2 {kb['chi2']:.2f}; chi2 at kappa: " + "; ".join(f"{q['kappa']:g} {q['chi2']:.2f}" for q in fam))
    say("  residuals (data - model) / error:")
    for a in APPROVED:
        say(f"    {a:9s} " + " ".join(f"{v:+5.1f}" for v in res[a]["resid_sigma"]))
    if cname == "gu1":
        mask = cur["r"] < 330
        sub = {}
        for a in APPROVED + VARIANTS:
            f = C.fit_table(cur, C.build_table(cur, a), mask=mask); k = C.ACCOUNTS[a]["k"]; nn = int(mask.sum())
            sub[a] = dict(par=f["par"], g=f["g"], chi2=f["chi2"], dof=nn - k, **ic(f["chi2"], k, nn))
        dd, ww = weights([sub[a]["aicc"] for a in APPROVED])
        for a, x, y in zip(APPROVED, dd, ww):
            sub[a]["d_aicc"] = float(x); sub[a]["akaike_weight"] = float(y)
        say(f"  bins below 330 um only ({int(mask.sum())} bins):")
        for a in APPROVED + VARIANTS:
            v = sub[a]
            say(f"    {NAMES[a]:50s} par {('' if v['par'] is None or a == 'none' else f'{v[chr(112)+chr(97)+chr(114)]:.0f}'):>5s} g {v['g']:.3f} chi2 {v['chi2']:6.2f} dof {v['dof']:2d}"
                + (f" dAICc {v['d_aicc']:5.2f} weight {v['akaike_weight']:.3f}" if a in APPROVED else ""))
        res["bins_below_330"] = sub
    OUT[cname] = dict(label=cur["label"], n=n, r=cur["r"], y=cur["y"], err=cur["err"], sem=cur["sem"], base=cur["base"], s2=s2, fits=res)
    say("")

# ------------------------------------------------------------------ comparison with the earlier sets of fits kept in the records
say("=" * 110); say("Comparison with the earlier fits in t2_fits.json and fig4_alternatives_alt.json"); say("=" * 110)
T2 = json.load(open(R.rec("t2_fits.json")))
A9 = json.load(open(paths.rec("fig4_alternatives_alt.json")))
rec = {}
for cname in ("heys", "gu1", "gu2"):
    for a in APPROVED + VARIANTS:
        mine = OUT[cname]["fits"][a]; t2 = T2[cname]["fits"][a]
        rec[f"{cname}|{a}"] = dict(chi2_r1=mine["chi2"], chi2_t2=t2["chi2"], par_r1=mine["par"], par_t2=t2["par"], g_r1=mine["g"], g_t2=t2["g"])
        say(f"  {cname:4s} {a:9s} chi2 here {mine['chi2']:8.3f}  t2 {t2['chi2']:8.3f}   parameter here {mine['par']}  t2 {t2['par']}   g here {mine['g']:.3f}  t2 {t2['g']:.3f}")
map9 = dict(heys="heys", gu1="gu")
for cname, c9 in map9.items():
    for a, m9 in (("periodic", "periodic"), ("gauss", "local_gauss_field"), ("exp", "local_exp_field"), ("none", "null")):
        v9 = A9[c9]["models"][m9]
        rec[f"{cname}|{a}|9nov"] = dict(chi2_9nov=v9["chi2"], chi2_r1=OUT[cname]["fits"][a]["chi2"])
        say(f"  {cname:4s} {a:9s} chi2 here {OUT[cname]['fits'][a]['chi2']:8.3f}  earlier ({m9}) {v9['chi2']:8.3f}")
b9 = A9["gu"]["bin_diagnostics"]["bins_below_330um"]
say(f"  gu1 below 330 um: periodic here {OUT['gu1']['fits']['bins_below_330']['periodic']['chi2']:.3f} (lambda {OUT['gu1']['fits']['bins_below_330']['periodic']['par']:.0f}) "
    f"earlier {b9['periodic']['chi2']:.3f} (lambda {b9['periodic']['shape']:.0f}); gauss here {OUT['gu1']['fits']['bins_below_330']['gauss']['chi2']:.3f} earlier {b9['local_gauss_field']['chi2']:.3f}")
OUT["reconciliation"] = rec
# check: the periodic curve drawn here against the model curves drawn in the figure (fig4_model_curves.json)
MC = json.load(open(paths.rec("fig4_model_curves.json")))
chk = {}
for cname, key in (("heys", "heys"), ("gu1", "gu")):
    cur = C.get_curve(cname)
    lam, g = float(MC[key]["lambda_um"]), float(MC[key]["g"])
    rr, yy = C.fine_curve(cur, "periodic", dict(lam=lam), g)
    rm, ym = np.array(MC[key]["r_um"], float), np.array(MC[key]["y"], float)
    sel = (rm >= rr.min()) & (rm <= rr.max())
    dif = np.interp(rm[sel], rr, yy) - ym[sel]
    chk[cname] = dict(lam=lam, g=g, max_abs_diff=float(np.abs(dif).max()), rms_diff=float(np.sqrt(np.mean(dif ** 2))), n=int(sel.sum()))
    say(f"  drawn periodic curve here against fig4_model_curves.json ({key}, lambda {lam:.0f}, g {g}): max |difference| {chk[cname]['max_abs_diff']:.2e}, rms {chk[cname]['rms_diff']:.2e} over {chk[cname]['n']} points")
OUT["check_against_fig4_model_curves"] = chk
OUT["runtime_s"] = time.time() - T0
R.jdump(OUT, "r1_fits.json")
say(f"wrote r1_fits.json ({time.time() - T0:.0f} s)")
