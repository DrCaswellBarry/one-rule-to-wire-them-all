# -*- coding: utf-8 -*-
"""Figure S9, page 2 (panels D to F): each published curve with its best periodic and best non-periodic fit through the forward model.

Serves Figure S9 (supplement page S9; Results, "Comparison with published data", and STAR Methods, "Comparison with published grid-phase
data"). The model predicts a periodic map of grid phase; the published curves are consistent with one at about 200 um but cannot yet tell
it from local clustering. Panels (per-curve fits from r1_fits.json, through the forward models of the published statistics):
  D  Heys et al. (2014) with the best periodic fit and the best non-periodic fit (surround, no recovery); the trough (0.45 to 0.75 of the
     fitted wavelength) and recovery (0.95 to 1.25) windows of the periodic fit are shaded.
  E  Gu et al. (2018), smallest modules, likewise (best non-periodic: smooth fall-off); phase distance is plotted on a reversed axis so that
     up means more similar, as in D.
  F  Gu et al. (2018), next-larger modules, likewise.
The key and the note to the right of the panels give the accounts (periodic map, surround without recovery, smooth fall-off) and the
number of parameters of each fit (two, a length and an amplitude). The chi-squared of each fit is printed in the panel, coloured as its curve.
Inputs: data/records/r1_fits.json, r3_anatomy.json, heys_forward.json, gu_forward.json, gu_module2_fit.json, fig4_model_curves.json
and the digitised curves in data/published/.
Outputs: out/figSX9b_v4.png, .pdf and .log (every number drawn, with its source; the file stem is the one used when the page was drawn).
Command that produced the paper's figure: python figures/figS09c_forward_rivals.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, csv, json
sys.dont_write_bytecode = True
HERE = paths.OUT_DIR
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.special import j0
import figstyle as F            # rcParams and helpers of the house style
import figscheme                # text scheme shared by the figures
import rivals_figcommon as RC
from rivals_figcommon import C

SRC = os.path.join(paths.RECORDS, "fig2push")           # umap_sub1500_* and fig2an_* of Figure 2B
figscheme.apply_rc()
W_MM, H_MM = 160.0, 100.0                                                          # three per-curve panels and the key
FS_LET, FS, FS_SMALL = 12, 9.5, 8.5
plt.rcParams.update({"axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.0})
BLUE, VERM, GREY, DATA = "#0072B2", "#D55E00", "#AAAAAA", "k"
C_PER, C_SUR, C_SMO, C_NONE = BLUE, "#B0257D", "#00805C", "#7F7F7F"
LW_RIV = 1.9                                                                  # thicker lines for the rival curves
LS_PER, LS_SUR, LS_SMO = "-", (0, (4.5, 1.8)), (0, (1.0, 1.5))
SHADE = "#EDEDED"
NAME = dict(periodic="periodic map", dog="surround, no recovery", gauss="smooth fall-off", none="no map")   # the surround is the Mexican hat (dog)
COL = dict(periodic=C_PER, dog=C_SUR, gauss=C_SMO, none=C_NONE)
LSTY = dict(periodic=LS_PER, dog=LS_SUR, gauss=LS_SMO, none="-")
S_DOG = 0.6 * 200.0 / np.sqrt(2.0 / 3.0 * np.log(16.0))                     # width of the Mexican hat whose trough lies at 0.6 lambda (lambda 200 um)
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
log = ["figSX9b_v4.log (figures/figS09c_forward_rivals.py): numbers drawn, with sources"]
box = lambda x, y, w, h: [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]
text = lambda x, y, s, **kw: fig.text(x / W_MM, 1 - y / H_MM, s, **{"fontsize": FS, **kw})
letter = lambda x, y, s: text(x, y, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")
rows = lambda name: list(csv.DictReader(open(F.data(name))))
FITS = json.load(open(RC.rec("r1_fits.json")))
ANAT = json.load(open(RC.rec("r3_anatomy.json")))

# ------------------------------------------------------------------------------------------------ C, D: Heys and Gu, best periodic and best non-periodic fits
YC = 2.0
MC = F.load_json("fig4_model_curves.json"); HREP = F.load_json("heys_forward.json")["replicates"]; GUF = F.load_json("gu_forward.json")
GREP = GUF["fit_A"]["replicates"]


def windows(ax, lam, ytxt, ylo, yhi):
    for lo_, hi_ in ((0.45, 0.75), (0.95, 1.25)):
        ax.axvspan(lo_ * lam, hi_ * lam, color=SHADE, lw=0, zorder=0)
    ax.text(0.60 * lam, ytxt, "trough", ha="center", va="bottom", fontsize=FS, color="#555555", transform=ax.get_xaxis_transform())
    ax.text(1.10 * lam, ytxt, "recovery", ha="center", va="bottom", fontsize=FS, color="#555555", transform=ax.get_xaxis_transform())


def best_nonperiodic(cname):
    f = FITS[cname]["fits"]
    return min(("gauss", "dog"), key=lambda a: f[a]["chi2"])


letter(0, YC, "D"); axh = fig.add_axes(box(15.0, YC + 4.5, 56.0, 32.0))
fh = FITS["heys"]["fits"]; lam_h = fh["periodic"]["par"]
windows(axh, lam_h, 1.01, None, None)
hb_ = rows("published/heys2014_fig4b.csv")
hv = [q for q in hb_ if q["series"] == "grid_movavg30_vector_SI_S4A"]; hs = [q for q in hb_ if q["series"] == "shuffle_movavg30_raster_main"]
r_p = np.array(fh["periodic"]["fine_r"]); y_p = np.array(fh["periodic"]["fine_y"]); sd = np.interp(r_p, HREP["X_thin"], HREP["sd_between_datasets"])
axh.fill_between(r_p, y_p - sd, y_p + sd, color=BLUE, alpha=0.16, lw=0, zorder=1)
axh.plot([float(q["x_um"]) for q in hs], [float(q["y"]) for q in hs], color=GREY, lw=1.0, zorder=2)
axh.plot([float(q["x_um"]) for q in hv], [float(q["y"]) for q in hv], color=DATA, lw=1.0, zorder=3)
nb = best_nonperiodic("heys")
for a_ in ("gauss", "dog"):                                                  # both accounts without periodicity are drawn
    axh.plot(fh[a_]["fine_r"], fh[a_]["fine_y"], color=COL[a_], lw=LW_RIV, ls=LSTY[a_], zorder=4)
axh.plot(r_p, y_p, color=BLUE, lw=1.3, zorder=5)
axh.set_xlim(0, 300); axh.set_ylim(-0.02, 0.28); axh.set_xticks([0, 100, 200, 300]); axh.set_yticks([0, 0.1, 0.2])
axh.set_xlabel("Distance between cells (µm)"); axh.set_ylabel("Correlation"); F.tidy(axh)
log.append(f"C: Heys Fig S4A vector moving average ({len(hv)} points) and raster shuffle ({len(hs)} points); periodic fit lambda {lam_h:.0f} um, g {fh['periodic']['g']:.3f}, "
           f"chi2 {fh['periodic']['chi2']:.2f}/{fh['periodic']['dof']}; best non-periodic = {nb} ({fh[nb]['par_name']} {fh[nb]['par']:.0f} um, g {fh[nb]['g']:.3f}, chi2 {fh[nb]['chi2']:.2f}); "
           f"band = s.d. between {HREP['n']} simulated data sets (heys_forward.json replicates); windows 0.45-0.75 and 0.95-1.25 x {lam_h:.0f} um (r1_fits.json)")
letter(80.0, YC, "E"); axg = fig.add_axes(box(98.0, YC + 4.5, 58.0, 32.0))
fg = FITS["gu1"]["fits"]; lam_g = fg["periodic"]["par"]
windows(axg, lam_g, 1.01, None, None)
g4 = rows("published/gu2018_fig4g.csv"); re_ = [q for q in g4 if q["series"] == "real"]; sh_ = [q for q in g4 if q["series"] == "shuffle"]
xr = np.array([float(q["x_um"]) for q in re_]); yr = np.array([float(q["y"]) for q in re_])
lo_ = np.array([float(q["lower"]) for q in re_]); hi_ = np.array([float(q["upper"]) for q in re_])
r_g = np.array(fg["periodic"]["fine_r"]); y_g = np.array(fg["periodic"]["fine_y"])
sdg = np.interp(r_g, np.array(MC["gu"]["binned_centres_um"]), np.array(GREP["sd_between"]) * float(MC["gu"]["scale"]))
axg.fill_between(r_g, y_g - sdg, y_g + sdg, color=BLUE, alpha=0.16, lw=0, zorder=1)
axg.plot([float(q["x_um"]) for q in sh_], [float(q["y"]) for q in sh_], color=GREY, lw=1.0, zorder=2)
axg.errorbar(xr, yr, yerr=[yr - lo_, hi_ - yr], fmt="o", color=DATA, ms=2.8, elinewidth=0.8, capsize=0, zorder=3)
nbg = best_nonperiodic("gu1")
for a_ in ("gauss", "dog"):
    axg.plot(fg[a_]["fine_r"], fg[a_]["fine_y"], color=COL[a_], lw=LW_RIV, ls=LSTY[a_], zorder=4)
axg.plot(r_g, y_g, color=BLUE, lw=1.3, zorder=5)
axg.set_xlim(0, 500); axg.set_ylim(0.42, 0.25); axg.set_yticks([0.25, 0.30, 0.35, 0.40]); axg.set_xticks([0, 250, 500])
axg.set_xlabel("Distance between cells (µm)"); axg.set_ylabel("Phase distance\n(axis reversed)", linespacing=1.0); F.tidy(axg)
def chi_box(ax, ff, x, y, ha, va, dof, dy=0.115):                                          # chi2 of each fit, coloured as its curve (each has 2 parameters)
    lines = [("χ² (%d d.f.)" % dof, "#555555")] + [("%s %.1f" % (lab, ff[a]["chi2"]), COL[a]) for a, lab in (("periodic", "periodic"), ("dog", "surround"), ("gauss", "smooth"))]
    for i_, (t_, c_) in enumerate(lines):
        ax.text(x, y, t_, transform=ax.transAxes, ha=ha, va=va, fontsize=FS_SMALL, color=c_)
        y -= dy
chi_box(axh, fh, 0.99, 0.99, "right", "top", fh["periodic"]["dof"])
chi_box(axg, fg, 0.02, 0.37, "left", "top", fg["periodic"]["dof"], dy=0.09)
log.append(f"D: Gu Fig 4G ({len(re_)} bins, mean +/- SEM as drawn); periodic fit lambda {lam_g:.0f} um, g {fg['periodic']['g']:.3f}, chi2 {fg['periodic']['chi2']:.2f}/{fg['periodic']['dof']}; "
           f"best non-periodic = {nbg} ({fg[nbg]['par_name']} {fg[nbg]['par']:.0f} um, g {fg[nbg]['g']:.3f}, chi2 {fg[nbg]['chi2']:.2f}); band = s.d. between simulated data sets of Gu's design "
           f"(gu_forward.json fit_A.replicates.sd_between x scale {float(MC['gu']['scale']):.4f}); y axis reversed (up = more similar)")
# trough and recovery of the drawn periodic fits (where the forward-model curves turn)
def turns(r, y, sign):
    r = np.asarray(r); y = sign * np.asarray(y); m1 = (r > 60) & (r < 200); i1 = np.flatnonzero(m1)[np.argmin(y[m1])]
    m2 = (r > r[i1]) & (r < r[i1] + 200); i2 = np.flatnonzero(m2)[np.argmax(y[m2])]
    return float(r[i1]), float(r[i2])
th_, rh_ = turns(r_p, y_p, +1); tg_, rg_ = turns(r_g, y_g, -1)
log.append(f"C: the periodic fit turns at {th_:.0f} um (trough) and {rh_:.0f} um (recovery) = {th_ / lam_h:.3f} and {rh_ / lam_h:.3f} lambda")
log.append(f"D: the periodic fit turns at {tg_:.1f} um (trough of similarity) and {rg_:.1f} um (recovery) = {tg_ / lam_g:.3f} and {rg_ / lam_g:.3f} lambda")


# ------------------------------------------------------------------------------------------------ F: Gu next-larger modules
YF = 52.0
letter(0, YF, "F"); axn = fig.add_axes(box(15.0, YF + 4.5, 56.0, 32.0))
cur2 = C.get_curve("gu2"); f2 = FITS["gu2"]["fits"]; lam2 = f2["periodic"]["par"]
windows(axn, lam2, 1.01, None, None)
S3 = rows("published/gu2018_figS3j.csv"); re2 = [q for q in S3 if q["series"] == "real"]; sh2 = [q for q in S3 if q["series"] == "shuffle"]
xr2 = np.array([float(q["x_um"]) for q in re2]); yr2 = np.array([float(q["y"]) for q in re2]); lo2 = np.array([float(q["lower"]) for q in re2]); hi2 = np.array([float(q["upper"]) for q in re2])
Sn, Sd = C.shell_sums(cur2, "periodic", dict(lam=lam2)); Wb, ball = C.raw_parts(cur2, Sn, Sd, [f2["periodic"]["g"]]); scale2 = cur2["base"] / float(ball[0])
REP2 = F.load_json("gu_module2_fit.json")["fit_module2"]["replicates"]
r_p2 = np.array(f2["periodic"]["fine_r"]); y_p2 = np.array(f2["periodic"]["fine_y"])
sd2 = np.interp(r_p2, cur2["r"], np.array(REP2["sd_between"]) * scale2)
axn.fill_between(r_p2, y_p2 - sd2, y_p2 + sd2, color=BLUE, alpha=0.16, lw=0, zorder=1)
axn.plot([float(q["x_um"]) for q in sh2], [float(q["y"]) for q in sh2], color=GREY, lw=1.0, zorder=2)
axn.errorbar(xr2, yr2, yerr=[yr2 - lo2, hi2 - yr2], fmt="o", color=DATA, ms=2.8, elinewidth=0.8, capsize=0, zorder=3)
for a_ in ("gauss", "dog"):
    axn.plot(f2[a_]["fine_r"], f2[a_]["fine_y"], color=COL[a_], lw=LW_RIV, ls=LSTY[a_], zorder=4)
axn.plot(r_p2, y_p2, color=BLUE, lw=1.3, zorder=5)
axn.set_xlim(0, 400); axn.set_xticks([0, 200, 400]); axn.set_ylim(0.455, 0.27); axn.set_yticks([0.28, 0.32, 0.36, 0.40, 0.44])
axn.set_xlabel("Distance between cells (µm)"); axn.set_ylabel("Phase distance\n(axis reversed)", linespacing=1.0); F.tidy(axn)
chi_box(axn, f2, 0.02, 0.37, "left", "top", f2["periodic"]["dof"], dy=0.09)
log.append(f"F: Gu Fig S3J ({len(re2)} bins; 1,536 pairs in 11 data sets); periodic lambda {lam2:.0f} um chi2 {f2['periodic']['chi2']:.2f}/{f2['periodic']['dof']}; "
           f"surround (dog) s {f2['dog']['par']:.0f} um chi2 {f2['dog']['chi2']:.2f}; smooth fall-off xi {f2['gauss']['par']:.0f} um chi2 {f2['gauss']['chi2']:.2f}; band = s.d. between simulated data sets x {scale2:.4f}")
YE = 52.0
# key for C and D (right of E)
axk = fig.add_axes(box(98.0, YE + 4.0, 58.0, 24.0)); axk.axis("off"); axk.set_xlim(0, 1); axk.set_ylim(0, 1)
KEY = [("data", dict(color=DATA, marker="o", ms=2.8, ls="-", lw=1.0)), ("shuffled", dict(color=GREY, lw=1.0)),
       (NAME["periodic"], dict(color=BLUE, lw=1.3)), (NAME["dog"], dict(color=C_SUR, lw=LW_RIV, ls=LS_SUR)), (NAME["gauss"], dict(color=C_SMO, lw=LW_RIV, ls=LS_SMO))]
for i, (lab, kw) in enumerate(KEY):
    y_ = 0.92 - i * 0.2
    if lab == NAME["periodic"]:
        axk.fill_between([0.0, 0.14], y_ - 0.06, y_ + 0.06, color=BLUE, alpha=0.16, lw=0)
    mk = kw.pop("marker", None); ms_ = kw.pop("ms", None)
    axk.plot([0.0, 0.14], [y_, y_], **kw)
    if mk:
        axk.plot([0.07], [y_], marker=mk, ms=ms_, color=kw["color"], ls="")
    axk.text(0.18, y_, lab, ha="left", va="center", fontsize=FS, color=kw["color"] if lab not in ("data",) else DATA)
text(98.0, YE + 0.4, "D to F", ha="left", va="top", color="#555555")
text(98.0, YE + 30.0, "each fit has 2 parameters,\na length and an amplitude", ha="left", va="top", color="#555555", fontsize=FS_SMALL, linespacing=1.0)

log.append(figscheme.fonts_line(fig, "figS09c_forward_rivals.py"))
stem = os.environ.get("SAVE_AS", "figSX9b_v4")
png, pdf = os.path.join(HERE, stem + ".png"), os.path.join(HERE, stem + ".pdf")
fig.savefig(png, dpi=F.DPI, bbox_inches="tight", pad_inches=0.02); fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
from PIL import Image
with Image.open(png) as im:
    wpx, hpx = im.size
log.append(f"output: {stem}.png {wpx} x {hpx} px at {F.DPI} dpi = {wpx / F.DPI * 25.4:.1f} x {hpx / F.DPI * 25.4:.1f} mm (tight bounding box); {stem}.pdf")
open(os.path.join(HERE, stem + ".log"), "w").write("\n".join(log) + "\n")
print("\n".join(log))
