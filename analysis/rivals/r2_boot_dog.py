# -*- coding: utf-8 -*-
"""Parametric bootstrap: which accounts can the published curves tell apart (Figures 4B to 4E).

Which accounts can the published curves tell apart? Parametric bootstrap through the explicit simulation of each study's design
(Figures 4B to 4E and S9D to S9F; Methods, Rival accounts of the published curves).

Data sets are simulated under each account at its best fit to the curve (`rivals_sim.py`) and saved in
`fig4_rivals/pools/pool_<curve>_<account>.npz`, 1,000 data sets each (read-only here; made by `t2_pools.py` and `t2_pools_dog.py`;
`rivals_sim.py` reproduces the replicates of the forward models exactly for the periodic map). The accounts are none, gauss, damped,
dog (a Mexican hat with the shape of the coupling, a surround that does not recover) and periodic. Every simulated data set is fitted
with every account exactly as the real curve is. For accounts A and B, D = chi2_A - chi2_B (positive favours B):
  p_A = P(D >= D_observed | A true)    (small: A rejected in favour of B);
  p_B = P(D <= D_observed | B true)    (small: B rejected in favour of A);
  power(A rejected | B true) = P(D > 95th percentile of D under A | B true).
"Absorbed": D divided by s^2 = chi2/dof of the best two-parameter account when above 1 (misfit treated as extra noise, as in the
forward models). Larger studies (approximate): k independent simulated data sets of the same design averaged bin by bin, errors
divided by sqrt(k).

Inputs: the pools above and `r1_fits.json`. Outputs, in OUT_DIR/fig4_rivals: `r2_boot_dog.json` and `r2_boot_dog.log`.
Command (from the repository root):
    python analysis/rivals/r2_boot_dog.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import os, time, json
import numpy as np
import rivals_figcommon as R
from rivals_figcommon import C

T0 = time.time()
say = R.Log("r2_boot_dog.log")
GEN = ["none", "gauss", "damped", "dog", "periodic"]
FIT = ["none", "gauss", "damped", "dog", "periodic"]
PAIRS = [("gauss", "periodic"), ("dog", "periodic"), ("damped", "periodic"), ("gauss", "dog"), ("gauss", "damped"), ("none", "gauss"), ("none", "dog"), ("none", "damped"), ("none", "periodic")]
G_BOOT = C.G_FINE[::2]
KS = [1, 2, 4, 8]
POOLS = "fig4_rivals/pools"                    # the saved pools, under the records folder
OUT = dict(meta=dict(script="r2_boot_dog.py", pools=POOLS, g_grid_step=float(G_BOOT[1] - G_BOOT[0]), pairs=PAIRS, ks=KS))


def fit_all(cur, tabs, Y, base, err):
    n = len(Y); chi = {a: np.empty(n) for a in FIT}; par = {a: np.empty(n) for a in FIT}; gg = {a: np.empty(n) for a in FIT}
    for k in range(n):
        m = np.isfinite(Y[k])
        for a in FIT:
            f = C.fit_table(cur, tabs[a], y=np.nan_to_num(Y[k]), err=err, base=float(base[k]), mask=m)
            chi[a][k], par[a][k], gg[a][k] = f["chi2"], f["par"], f["g"]
    return chi, par, gg


for cname in ("heys", "gu1", "gu2"):
    cur = C.get_curve(cname); n = len(cur["y"])
    tabs = {a: C.build_table(cur, a, g_grid=G_BOOT) for a in FIT}
    obs = {a: C.fit_table(cur, tabs[a]) for a in FIT}
    two = ["gauss", "dog", "periodic"]                     # the approved two-parameter accounts with the surround that does not recover
    best = min(two, key=lambda a: obs[a]["chi2"]); s2 = max(1.0, obs[best]["chi2"] / (n - 2))
    pools = {}
    for g in GEN:
        Z = np.load(R.rec("pools", f"pool_{cname}_{g}.npz"), allow_pickle=False)
        pools[g] = dict(Y=Z["Y"], base=Z["base"], par=float(Z["par"]), g=float(Z["g"]), npairs=float(Z["npairs"].mean()))
    res = dict(observed={a: dict(chi2=obs[a]["chi2"], par=obs[a]["par"], g=obs[a]["g"]) for a in FIT}, best_account=best, misfit_scale_s2=s2,
               pools={g: dict(n=int(len(pools[g]["Y"])), par=pools[g]["par"], g=pools[g]["g"], mean_pairs=pools[g]["npairs"]) for g in GEN}, by_k={})
    say("=" * 110)
    say(f"{cur['label']}: observed chi2 " + ", ".join(f"{a} {obs[a]['chi2']:.2f}" for a in FIT) + f"; best two-parameter account {best}; s^2 = {s2:.2f}")
    say("=" * 110)
    for K in KS:
        chi = {}; par = {}; gg = {}
        for g in GEN:
            Y, base = pools[g]["Y"], pools[g]["base"]
            m = (len(Y) // K) * K
            if K == 1:
                Yk, bk = Y, base
            else:
                Yr = Y[:m].reshape(m // K, K, -1)
                with np.errstate(all="ignore"):
                    Yk = np.nanmean(Yr, axis=1)
                bk = base[:m].reshape(m // K, K).mean(1)
            c_, p_, g_ = fit_all(cur, tabs, Yk, bk, cur["err"] / np.sqrt(K))
            for a in FIT:
                chi[(g, a)], par[(g, a)], gg[(g, a)] = c_[a], p_[a], g_[a]
        rk = {}
        if K == 1:
            rk["gof"] = {}
            for a in GEN:
                c = chi[(a, a)]
                rk["gof"][a] = dict(chi2_obs=obs[a]["chi2"], sim_mean=float(c.mean()), sim_p95=float(np.percentile(c, 95)), p_upper=float(np.mean(c >= obs[a]["chi2"])))
                say(f"  goodness of fit {a:8s}: observed {obs[a]['chi2']:7.2f}; simulated under {a}: mean {c.mean():6.2f}, 95th percentile {np.percentile(c, 95):6.2f}; P(sim >= obs) = {np.mean(c >= obs[a]['chi2']):.3f}")
            rk["selection"] = {}
            for g in GEN:
                C2 = np.array([chi[(g, a)] for a in two]); win = C2.argmin(0)
                rk["selection"][g] = {a: float(np.mean(win == i)) for i, a in enumerate(two)}
                say(f"  data generated under {g:8s}: share of data sets best fitted by " + ", ".join(f"{a} {np.mean(win == i):.2f}" for i, a in enumerate(two)))
            rk["recovery"] = {}
            for a in ("gauss", "damped", "dog", "periodic"):
                p = par[(a, a)]
                rk["recovery"][a] = dict(truth=pools[a]["par"], mean=float(p.mean()), sd=float(p.std()), p2_5=float(np.percentile(p, 2.5)), p97_5=float(np.percentile(p, 97.5)))
                say(f"  recovery of the length of {a:8s}: true {pools[a]['par']:.0f} um, fitted {p.mean():.1f} +/- {p.std():.1f} (2.5 to 97.5%: {np.percentile(p, 2.5):.0f} to {np.percentile(p, 97.5):.0f})")
        rk["pairs"] = {}
        for A, B in PAIRS:
            d_obs = obs[A]["chi2"] - obs[B]["chi2"]
            dA = chi[(A, A)] - chi[(A, B)]; dB = chi[(B, A)] - chi[(B, B)]
            critA = float(np.percentile(dA, 95)); critB = float(np.percentile(dB, 5))
            r = dict(n_sets=int(len(dA)), D_obs=float(d_obs), D_obs_absorbed=float(d_obs / s2),
                     under_A=dict(mean=float(dA.mean()), p5=float(np.percentile(dA, 5)), p95=critA), under_B=dict(mean=float(dB.mean()), p5=critB, p95=float(np.percentile(dB, 95))),
                     power_reject_A_if_B=float(np.mean(dB > critA)), power_reject_B_if_A=float(np.mean(dA < critB)))
            if K == 1:
                r.update(p_A=float(np.mean(dA >= d_obs)), p_B=float(np.mean(dB <= d_obs)), p_A_absorbed=float(np.mean(dA >= d_obs / s2)), p_B_absorbed=float(np.mean(dB <= d_obs / s2)))
            rk["pairs"][f"{A}|{B}"] = r
            if K == 1:
                say(f"  {A:8s} vs {B:8s}: D obs {d_obs:+7.2f} (absorbed {d_obs / s2:+6.2f}); p_{A} {r['p_A']:.3f} ({r['p_A_absorbed']:.3f} absorbed); p_{B} {r['p_B']:.3f} ({r['p_B_absorbed']:.3f}); "
                    f"power to reject {A} if {B} true {r['power_reject_A_if_B']:.2f}; {B} if {A} true {r['power_reject_B_if_A']:.2f}")
            else:
                say(f"  k = {K}: {A:8s} vs {B:8s}: power to reject {A} if {B} true {r['power_reject_A_if_B']:.2f}; {B} if {A} true {r['power_reject_B_if_A']:.2f}  ({len(dA)} sets)")
        res["by_k"][str(K)] = rk
        say(f"  ({time.time() - T0:.0f} s)")
    OUT[cname] = res
    R.jdump(OUT, "r2_boot_dog.json")
say(f"wrote r2_boot_dog.json ({time.time() - T0:.0f} s)")
