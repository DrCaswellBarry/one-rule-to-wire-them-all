"""One length shared by the three published curves (Figures 4B to 4E).

One length shared by the three published curves (Figures 4B to 4E; Methods, Rival accounts of the published curves).

For each account the profile chi2 of each curve over its length (`r1_fits.json`, amplitude refitted at each length) is divided by the
misfit scale s2 of the curve and summed; the minimum gives the shared length and the 95% range is where the sum lies within 3.84 of
its minimum. The shared fit is compared with separate lengths (two more parameters).

Input: `r1_fits.json`. Outputs, in OUT_DIR/fig4_rivals: `r2_shared.json` and `r2_shared.log`.
Command (from the repository root):
    python analysis/rivals/r2_shared.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import json, numpy as np
import rivals_figcommon as R
F = json.load(open(R.rec("r1_fits.json")))
say = R.Log("r2_shared.log")
S2 = {"heys": 1.0, "gu1": max(1.0, min(F["gu1"]["fits"][a]["chi2"] for a in ("gauss", "dog", "periodic")) / 14),
      "gu2": max(1.0, min(F["gu2"]["fits"][a]["chi2"] for a in ("gauss", "dog", "periodic")) / 11)}
out = dict(s2=S2)
for acc in ("periodic", "dog", "gauss"):
    gr = [np.array(F[c]["fits"][acc]["profile_par"], float) for c in ("heys", "gu1", "gu2")]
    ch = [np.array(F[c]["fits"][acc]["profile_chi2"], float) for c in ("heys", "gu1", "gu2")]
    g = np.unique(np.concatenate(gr)); g = g[(g >= max(x.min() for x in gr)) & (g <= min(x.max() for x in gr))]
    tot = sum(np.interp(g, a, b) / S2[c] for a, b, c in zip(gr, ch, ("heys", "gu1", "gu2")))
    i = int(np.argmin(tot)); ci = g[tot <= tot[i] + 3.84]
    sep = sum(F[c]["fits"][acc]["chi2"] / S2[c] for c in ("heys", "gu1", "gu2"))
    out[acc] = dict(shared=float(g[i]), ci95=[float(ci.min()), float(ci.max())], chi2_shared=float(tot[i]), chi2_separate=float(sep), cost=float(tot[i] - sep))
    say(f"{acc}: shared length {g[i]:.0f} um (95% {ci.min():.0f} to {ci.max():.0f}); summed chi2/s2 {tot[i]:.2f} shared, {sep:.2f} separate (cost {tot[i] - sep:+.2f}, 2 parameters)")
R.jdump(out, "r2_shared.json")
