"""Wavelength predicted from the reach of inhibition, against the fitted wavelengths (Figure 4).

Wavelength predicted from the reach of inhibition, compared with the wavelengths fitted to the published curves (Methods, Width of
inhibition; Figure 4).

The prediction uses only the 100 um figure of Fernandez et al. (2022): parvalbumin-positive inhibition onto excitatory cells of layer 2
drops off beyond 100 um. It is compared with the wavelengths fitted to the published curves (`r1_fits.json`, and the intervals of the
forward models: `heys_forward.json`, `gu_forward.json`, `gu_module2_fit.json`).

Wavelength of the coupling: K = G_e - G_i, zero-sum (A_i = A_e), two-dimensional Gaussians of standard deviation sigma_e and sigma_i;
the most amplified wavenumber k* satisfies k*^2 (sigma_i^2 - sigma_e^2) / 2 = ln(sigma_i^2 / sigma_e^2), so lambda / sigma_i = 2 pi /
sqrt(-4 ln rho / (1 - rho^2)) with rho = sigma_e / sigma_i (rho = 0.5 in every simulation: 3.268, a critical wavelength of 19.61 units
at sigma_i = 6 units; Table S2 gives 2.73 to 3.76 for rho from 0.3 to 0.7). A cut-off distance d is read as a Gaussian fall-off of
connection probability with standard deviation sigma_i in two ways: d is where it has fallen to half (d = sqrt(2 ln 2) sigma_i =
1.177 sigma_i) or to a tenth (d = sqrt(2 ln 10) sigma_i = 2.146 sigma_i).

Outputs, in OUT_DIR/fig4_rivals: `r3_anatomy.json` and `r3_anatomy.log`.
Command (from the repository root):
    python analysis/rivals/r3_anatomy.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import json, os
import numpy as np
import rivals_figcommon as R

say = R.Log("r3_anatomy.log")


def lam_over_sigma_i(rho):
    return 2 * np.pi / np.sqrt(-4 * np.log(rho) / (1 - rho ** 2))


F_HALF, F_TENTH = np.sqrt(2 * np.log(2)), np.sqrt(2 * np.log(10))
D_FERNANDEZ = 100.0
out = dict(meta=dict(script="r3_anatomy.py", cutoff_um=D_FERNANDEZ, source="Fernandez et al. (2022): PV onto excitatory (stellate and pyramidal) cells of MEC layer 2 drops off beyond 100 um",
                     half_factor=F_HALF, tenth_factor=F_TENTH))
say(f"lambda / sigma_i for sigma_e / sigma_i = 0.3 ... 0.7 (zero-sum DoG): " + ", ".join(f"{r:.1f}: {lam_over_sigma_i(r):.3f}" for r in (0.3, 0.4, 0.5, 0.6, 0.7)))
say(f"check: sigma_i = 6 units gives a critical wavelength of {6 * lam_over_sigma_i(0.5):.2f} units (19.61 in the Methods)")
out["lam_over_sigma_i"] = {f"{r:.1f}": lam_over_sigma_i(r) for r in (0.3, 0.4, 0.5, 0.6, 0.7)}
L5 = lam_over_sigma_i(0.5)
pred = {}
for tag, fac in (("half_maximum", F_HALF), ("tenth", F_TENTH)):
    s = D_FERNANDEZ / fac
    pred[tag] = dict(sigma_i_um=s, lam_um_rho0_5=s * L5, lam_um_rho0_3=s * lam_over_sigma_i(0.3), lam_um_rho0_7=s * lam_over_sigma_i(0.7))
    say(f"100 um read as the {tag.replace('_', ' ')} point: sigma_i = {s:.1f} um; lambda = {s * L5:.1f} um (sigma_e = sigma_i / 2; {s * lam_over_sigma_i(0.3):.0f} to {s * lam_over_sigma_i(0.7):.0f} um for sigma_e / sigma_i from 0.3 to 0.7)")
out["prediction_from_100um"] = pred
# the conversion with 100 to 150 um, for comparison (the 150 um figure is for inhibition onto parvalbumin cells and is not used)
old = {tag: [d / fac * L5 for d in (100.0, 150.0)] for tag, fac in (("half_maximum", F_HALF), ("tenth", F_TENTH))}
say(f"conversion with 100 to 150 um, for comparison: half maximum {old['half_maximum'][0]:.1f} to {old['half_maximum'][1]:.1f} um; tenth {old['tenth'][0]:.1f} to {old['tenth'][1]:.1f} um")
out["old_100_150"] = old
# fitted wavelengths and what they imply for inhibition at 100 um
F = json.load(open(R.rec("r1_fits.json")))
H = json.load(open(paths.rec("heys_forward.json")))["primary_result"]
G1 = json.load(open(paths.rec("gu_forward.json")))["fit_A"]["primary"]
G2 = json.load(open(paths.rec("gu_module2_fit.json")))["fit_module2"]["primary"]
fits = dict(heys=dict(lam=F["heys"]["fits"]["periodic"]["par"], ci95=H["interval95"], src="heys_forward.json primary_result.interval95"),
            gu1=dict(lam=F["gu1"]["fits"]["periodic"]["par"], ci95=G1["intervals"]["scaled_95"], src="gu_forward.json fit_A.primary.intervals.scaled_95"),
            gu2=dict(lam=F["gu2"]["fits"]["periodic"]["par"], ci95=G2["intervals"]["scaled_95"], src="gu_module2_fit.json fit_module2.primary.intervals.scaled_95"))
for c, v in fits.items():
    s = v["lam"] / L5
    v.update(sigma_i_um=s, sigma_i_rho0_3=v["lam"] / lam_over_sigma_i(0.3), sigma_i_rho0_7=v["lam"] / lam_over_sigma_i(0.7),
             frac_at_100um=float(np.exp(-0.5 * (D_FERNANDEZ / s) ** 2)), half_at_um=F_HALF * s, tenth_at_um=F_TENTH * s,
             inside_prediction=bool(pred["tenth"]["lam_um_rho0_5"] <= v["lam"] <= pred["half_maximum"]["lam_um_rho0_5"]))
    say(f"{c}: fitted lambda {v['lam']:.0f} um (95% {v['ci95'][0]:.0f} to {v['ci95'][1]:.0f}) -> sigma_i {s:.1f} um ({v['sigma_i_rho0_7']:.0f} to {v['sigma_i_rho0_3']:.0f} for sigma_e/sigma_i 0.7 to 0.3); "
        f"connection probability at 100 um = {v['frac_at_100um']:.2f} of its peak; half at {v['half_at_um']:.0f} um, a tenth at {v['tenth_at_um']:.0f} um; inside 152 to 278 um: {v['inside_prediction']}")
lam200 = 200.0 / L5
say(f"lambda = 200 um -> sigma_i {lam200:.1f} um ({200 / lam_over_sigma_i(0.7):.0f} to {200 / lam_over_sigma_i(0.3):.0f} um for sigma_e/sigma_i 0.7 to 0.3); at 100 um {np.exp(-0.5 * (100 / lam200) ** 2):.2f} of the peak")
out["fitted"] = fits
out["lam200"] = dict(sigma_i_um=lam200, sigma_i_range_rho=[200 / lam_over_sigma_i(0.7), 200 / lam_over_sigma_i(0.3)], frac_at_100um=float(np.exp(-0.5 * (100 / lam200) ** 2)))
lo = min(fits[c]["frac_at_100um"] for c in fits); hi = max(fits[c]["frac_at_100um"] for c in fits)
say(f"the three fitted wavelengths imply that inhibition at 100 um is {lo:.2f} to {hi:.2f} of its peak, between the two readings (0.10 and 0.50)")
R.jdump(out, "r3_anatomy.json")
say("wrote r3_anatomy.json")
