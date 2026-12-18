"""Combined evidence over the three published curves for or against the periodic map (Figures 4B to 4E).

Combined evidence over the three published curves (Heys; Gu, smallest modules; Gu, next-larger modules) for or against the periodic
map (Figures 4B to 4E; Methods, Rival accounts of the published curves).

For a pair of accounts (A, B) the statistic is S = sum over curves of D_c / s2_c, with D_c = chi2_A - chi2_B on curve c and s2_c its
misfit scale ("absorbed", as in `r2_boot_dog.py`). Its null distribution under A is the sum, data set by data set, of D_c simulated
under A on each curve (the pools of the three curves are independent), and likewise under B. p_A = P(S >= S_obs | A), p_B = P(S <=
S_obs | B).

Inputs: the simulated pools `fig4_rivals/pools/pool_<curve>_<account>.npz`. Outputs, in OUT_DIR/fig4_rivals: `r2_combined.json`
and `r2_combined.log`.
Command (from the repository root):
    python analysis/rivals/r2_combined.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import os, json, time
import numpy as np
import rivals_figcommon as R
from rivals_figcommon import C
say = R.Log("r2_combined.log")
FIT = ["none", "gauss", "damped", "dog", "periodic"]
PAIRS = [("dog", "periodic"), ("gauss", "periodic"), ("damped", "periodic"), ("none", "periodic")]
G_BOOT = C.G_FINE[::2]
D = {}
OBS = {}
for cname in ("heys", "gu1", "gu2"):
    cur = C.get_curve(cname); n = len(cur["y"])
    tabs = {a: C.build_table(cur, a, g_grid=G_BOOT) for a in FIT}
    obs = {a: C.fit_table(cur, tabs[a]) for a in FIT}
    best = min(["gauss", "dog", "periodic"], key=lambda a: obs[a]["chi2"]); s2 = max(1.0, obs[best]["chi2"] / (n - 2))
    for A, B in PAIRS:
        for gen in (A, B):
            Z = np.load(R.rec("pools", f"pool_{cname}_{gen}.npz"), allow_pickle=False)
            Y, base = Z["Y"], Z["base"]
            dd = np.empty(len(Y))
            for k in range(len(Y)):
                m = np.isfinite(Y[k])
                fa = C.fit_table(cur, tabs[A], y=np.nan_to_num(Y[k]), err=cur["err"], base=float(base[k]), mask=m)
                fb = C.fit_table(cur, tabs[B], y=np.nan_to_num(Y[k]), err=cur["err"], base=float(base[k]), mask=m)
                dd[k] = (fa["chi2"] - fb["chi2"]) / s2
            D[(cname, A, B, gen)] = dd
        OBS[(cname, A, B)] = (obs[A]["chi2"] - obs[B]["chi2"]) / s2
    say(f"{cname}: s2 {s2:.2f}; " + ", ".join(f"{A} vs {B} D/s2 {OBS[(cname, A, B)]:+.2f}" for A, B in PAIRS))
out = {}
for A, B in PAIRS:
    n = min(len(D[(c, A, B, A)]) for c in ("heys", "gu1", "gu2"))
    SA = sum(D[(c, A, B, A)][:n] for c in ("heys", "gu1", "gu2"))
    SB = sum(D[(c, A, B, B)][:n] for c in ("heys", "gu1", "gu2"))
    Sobs = sum(OBS[(c, A, B)] for c in ("heys", "gu1", "gu2"))
    pA = float(np.mean(SA >= Sobs)); pB = float(np.mean(SB <= Sobs))
    out[f"{A}|{B}"] = dict(S_obs=Sobs, p_A=pA, p_B=pB, n=n, by_curve={c: OBS[(c, A, B)] for c in ("heys", "gu1", "gu2")},
                           SA_p95=float(np.percentile(SA, 95)), SA_p50=float(np.median(SA)), SB_p5=float(np.percentile(SB, 5)), SB_p50=float(np.median(SB)))
    np.savez_compressed(R.out(f"r2_combined_{A}_{B}.npz"), SA=SA, SB=SB, Sobs=Sobs)
    say(f"combined {A} vs {B}: S_obs {Sobs:+.2f} (Heys {OBS[('heys', A, B)]:+.2f}, Gu smallest {OBS[('gu1', A, B)]:+.2f}, Gu next {OBS[('gu2', A, B)]:+.2f}); "
        f"p_{A} {pA:.3f}, p_{B} {pB:.3f} ({n} simulated triples)")
R.jdump(out, "r2_combined.json")
