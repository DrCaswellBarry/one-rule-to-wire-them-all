# -*- coding: utf-8 -*-
"""Shared code of Figure 4 and Figure S9 (page 2): the pooled curve, the shaded windows and the three fit panels.

Serves Figure 4C (the three published curves on one scale) and, through figS09c_forward_rivals.py, the three separate fits of Figure
S9 page 2 (STAR Methods, "Comparison with published grid-phase data"). It is imported, not run, and writes nothing itself.
  pooled()                              the combined curve: one linear transform per published curve, pooled in 30 um bins with
                                        inverse-variance weights (or with equal weight for each curve when WEIGHT=equal)
  panel_heys / panel_gu1 / panel_gu2    the three separate fits (periodic map, surround without recovery, smooth fall-off)
Inputs: r1_fits.json, the digitised data in data/published/, heys_forward.json, gu_forward.json, gu_module2_fit.json and
fig4_model_curves.json (data/records/).
Environment variables: RMAX (pool only distances below RMAX in um; default no limit, fig4.py sets 240, the range of all three
curves) and WEIGHT ("ivar", inverse-variance weights, the default here; fig4.py sets "equal").
Command: none (see fig4.py).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, csv, json
sys.dont_write_bytecode = True
import numpy as np
import figstyle as F
import rivals_figcommon as RC
from rivals_figcommon import C

BLUE, VERM, GREY, DATA = "#0072B2", "#D55E00", "#AAAAAA", "k"
C_PER, C_SUR, C_SMO, C_NONE = BLUE, "#B0257D", "#00805C", "#7F7F7F"
LW_RIV = 1.9
LS_PER, LS_SUR, LS_SMO = "-", (0, (4.5, 1.8)), (0, (1.0, 1.5))
SHADE = "#EDEDED"
NAME = dict(periodic="periodic map", dog="surround, no recovery", gauss="smooth fall-off", none="no map")
COL = dict(periodic=C_PER, dog=C_SUR, gauss=C_SMO, none=C_NONE)
LSTY = dict(periodic=LS_PER, dog=LS_SUR, gauss=LS_SMO, none="-")
FS, FS_SMALL = 9.5, 8.5
LAM_SHARED = 198.0
CHI = 'line'
BIN = 30.0
FITS = json.load(open(RC.rec("r1_fits.json")))
CURVES = ("heys", "gu1", "gu2")
ACC = ("periodic", "dog", "gauss", "none")


def rows(name):
    return list(csv.DictReader(open(F.data(name))))


RMAX = float(os.environ.get("RMAX", "inf"))
WEIGHT = os.environ.get("WEIGHT", "ivar")   # "ivar" (inverse variance, default) or "equal" (each curve counts once per bin)


def pooled(curves=CURVES, rmax=None):
    """Returns dict with per-curve transformed points, b, s, and the pooled bins (points at r >= rmax left out)."""
    rmax = RMAX if rmax is None else rmax
    out = dict(curves={}, b={}, s={})
    for c in curves:
        d = FITS[c]; b = float(d["base"]); r = np.array(d["r"], float); y = np.array(d["y"], float); e = np.array(d["err"], float)
        pr = {a: np.array(d["fits"][a]["pred"], float) for a in ACC}
        s = float(np.mean([pr[a][0] - b for a in ("periodic", "dog", "gauss")]))      # at the shortest distance of the curve
        tf = lambda v: (v - b) / s
        keep = r < rmax
        out["curves"][c] = dict(r=r[keep], y=tf(y)[keep], e=(e / abs(s))[keep], pred={a: tf(pr[a])[keep] for a in ACC}, n=int(keep.sum()))
        out["b"][c] = b; out["s"][c] = s
    nb = int(np.floor(max(out["curves"][c]["r"].max() for c in curves) / BIN)) + 1
    P = dict(x=[], y=[], se=[], n=[], fit={a: [] for a in ACC}, edges=np.arange(nb + 1) * BIN, nbins=nb)
    for k in range(nb):
        lo, hi = k * BIN, (k + 1) * BIN
        rr, yy, ww, pp = [], [], [], {a: [] for a in ACC}
        for c in curves:
            q = out["curves"][c]; m = (q["r"] >= lo) & (q["r"] < hi)
            rr += list(q["r"][m]); yy += list(q["y"][m]); ww += list(1.0 / q["e"][m] ** 2)
            for a in ACC:
                pp[a] += list(q["pred"][a][m])
        if not rr:
            continue
        rr, yy, ww = map(np.array, (rr, yy, ww))
        if WEIGHT == "equal":
            # each published curve counts once per bin: inverse-variance mean within a curve, then the plain mean across curves
            cm = []
            for c in curves:
                q = out["curves"][c]; m = (q["r"] >= lo) & (q["r"] < hi)
                if m.any():
                    w = 1.0 / q["e"][m] ** 2
                    cm.append(dict(r=np.sum(w * q["r"][m]) / w.sum(), y=np.sum(w * q["y"][m]) / w.sum(), se=1 / np.sqrt(w.sum()),
                                   p={a: np.sum(w * q["pred"][a][m]) / w.sum() for a in ACC}))
            k_ = len(cm)
            P["x"].append(float(np.mean([d["r"] for d in cm]))); P["y"].append(float(np.mean([d["y"] for d in cm])))
            P["se"].append(float(np.sqrt(np.sum([d["se"] ** 2 for d in cm])) / k_)); P["n"].append(len(rr))
            for a in ACC:
                P["fit"][a].append(float(np.mean([d["p"][a] for d in cm])))
            continue
        P["x"].append(float(np.sum(ww * rr) / ww.sum())); P["y"].append(float(np.sum(ww * yy) / ww.sum())); P["se"].append(float(1 / np.sqrt(ww.sum()))); P["n"].append(len(rr))
        for a in ACC:
            P["fit"][a].append(float(np.sum(ww * np.array(pp[a])) / ww.sum()))
    for k in ("x", "y", "se", "n"):
        P[k] = np.array(P[k])
    for a in ACC:
        P["fit"][a] = np.array(P["fit"][a])
    P["chi2"] = {a: float(np.sum(((P["y"] - P["fit"][a]) / P["se"]) ** 2)) for a in ACC}
    out["pool"] = P
    return out


def windows(ax, lam, ytxt, labels=True, fs=FS):
    for lo_, hi_ in ((0.45, 0.75), (0.95, 1.25)):
        ax.axvspan(lo_ * lam, hi_ * lam, color=SHADE, lw=0, zorder=0)
    if labels:
        ax.text(0.60 * lam, ytxt, "trough", ha="center", va="bottom", fontsize=fs, color="#555555", transform=ax.get_xaxis_transform())
        ax.text(1.10 * lam, ytxt, "recovery", ha="center", va="bottom", fontsize=fs, color="#555555", transform=ax.get_xaxis_transform())


def chi_box(ax, ff, x, y, ha, va, dof, dy=0.115, fs=FS_SMALL):
    lines = [("χ² (%d d.f.)" % dof, "#555555")] + [("%s %.1f" % (lab, ff[a]["chi2"]), COL[a]) for a, lab in (("periodic", "periodic"), ("dog", "surround"), ("gauss", "smooth"))]
    for t_, c_ in lines:
        ax.text(x, y, t_, transform=ax.transAxes, ha=ha, va=va, fontsize=fs, color=c_)
        y -= dy


def chi_line(ax, ff, dof, fs=FS_SMALL, y=1.04):
    ax.text(-0.17, y, "χ² (%d d.f.)" % dof, transform=ax.transAxes, ha="left", va="bottom", fontsize=fs, color="#555555")
    for x, a in ((0.43, "periodic"), (0.66, "dog"), (0.89, "gauss")):
        ax.text(x, y, "%.1f" % ff[a]["chi2"], transform=ax.transAxes, ha="left", va="bottom", fontsize=fs, color=COL[a])


def _fits_draw(ax, f, r_p, y_p, sd):
    ax.fill_between(r_p, y_p - sd, y_p + sd, color=BLUE, alpha=0.16, lw=0, zorder=1)
    for a_ in ("gauss", "dog"):
        ax.plot(f[a_]["fine_r"], f[a_]["fine_y"], color=COL[a_], lw=LW_RIV, ls=LSTY[a_], zorder=4)
    ax.plot(r_p, y_p, color=BLUE, lw=1.3, zorder=5)


def panel_heys(ax, wl=True, fs=FS):
    fh = FITS["heys"]["fits"]; lam_h = fh["periodic"]["par"]; HREP = F.load_json("heys_forward.json")["replicates"]
    windows(ax, lam_h, 1.01, wl, fs)
    hb_ = rows("published/heys2014_fig4b.csv")
    hv = [q for q in hb_ if q["series"] == "grid_movavg30_vector_SI_S4A"]; hs = [q for q in hb_ if q["series"] == "shuffle_movavg30_raster_main"]
    r_p = np.array(fh["periodic"]["fine_r"]); y_p = np.array(fh["periodic"]["fine_y"]); sd = np.interp(r_p, HREP["X_thin"], HREP["sd_between_datasets"])
    _fits_draw(ax, fh, r_p, y_p, sd)
    ax.plot([float(q["x_um"]) for q in hs], [float(q["y"]) for q in hs], color=GREY, lw=1.0, zorder=2)
    ax.plot([float(q["x_um"]) for q in hv], [float(q["y"]) for q in hv], color=DATA, lw=1.0, zorder=3)
    ax.set_xlim(0, 300); ax.set_ylim(-0.02, 0.28); ax.set_xticks([0, 100, 200, 300]); ax.set_yticks([0, 0.1, 0.2])
    ax.set_ylabel("Correlation"); F.tidy(ax)
    (chi_line(ax, fh, fh['periodic']['dof']) if CHI == 'line' else chi_box(ax, fh, 0.99, 0.99, 'right', 'top', fh['periodic']['dof']))


def panel_gu1(ax, wl=True, fs=FS):
    fg = FITS["gu1"]["fits"]; lam_g = fg["periodic"]["par"]; MC = F.load_json("fig4_model_curves.json"); GREP = F.load_json("gu_forward.json")["fit_A"]["replicates"]
    windows(ax, lam_g, 1.01, wl, fs)
    g4 = rows("published/gu2018_fig4g.csv"); re_ = [q for q in g4 if q["series"] == "real"]; sh_ = [q for q in g4 if q["series"] == "shuffle"]
    xr = np.array([float(q["x_um"]) for q in re_]); yr = np.array([float(q["y"]) for q in re_])
    lo_ = np.array([float(q["lower"]) for q in re_]); hi_ = np.array([float(q["upper"]) for q in re_])
    r_g = np.array(fg["periodic"]["fine_r"]); y_g = np.array(fg["periodic"]["fine_y"])
    sdg = np.interp(r_g, np.array(MC["gu"]["binned_centres_um"]), np.array(GREP["sd_between"]) * float(MC["gu"]["scale"]))
    _fits_draw(ax, fg, r_g, y_g, sdg)
    ax.plot([float(q["x_um"]) for q in sh_], [float(q["y"]) for q in sh_], color=GREY, lw=1.0, zorder=2)
    ax.errorbar(xr, yr, yerr=[yr - lo_, hi_ - yr], fmt="o", color=DATA, ms=2.8, elinewidth=0.8, capsize=0, zorder=3)
    ax.set_xlim(0, 500); ax.set_ylim(0.42, 0.25); ax.set_yticks([0.25, 0.30, 0.35, 0.40]); ax.set_xticks([0, 250, 500])
    ax.set_ylabel("Phase distance\n(axis reversed)", linespacing=1.0); F.tidy(ax)
    (chi_line(ax, fg, fg['periodic']['dof']) if CHI == 'line' else chi_box(ax, fg, 0.02, 0.37, 'left', 'top', fg['periodic']['dof'], dy=0.09))


def panel_gu2(ax, wl=True, fs=FS):
    cur2 = C.get_curve("gu2"); f2 = FITS["gu2"]["fits"]; lam2 = f2["periodic"]["par"]
    windows(ax, lam2, 1.01, wl, fs)
    S3 = rows("published/gu2018_figS3j.csv"); re2 = [q for q in S3 if q["series"] == "real"]; sh2 = [q for q in S3 if q["series"] == "shuffle"]
    xr2 = np.array([float(q["x_um"]) for q in re2]); yr2 = np.array([float(q["y"]) for q in re2]); lo2 = np.array([float(q["lower"]) for q in re2]); hi2 = np.array([float(q["upper"]) for q in re2])
    Sn, Sd = C.shell_sums(cur2, "periodic", dict(lam=lam2)); Wb, ball = C.raw_parts(cur2, Sn, Sd, [f2["periodic"]["g"]]); scale2 = cur2["base"] / float(ball[0])
    REP2 = F.load_json("gu_module2_fit.json")["fit_module2"]["replicates"]
    r_p2 = np.array(f2["periodic"]["fine_r"]); y_p2 = np.array(f2["periodic"]["fine_y"])
    sd2 = np.interp(r_p2, cur2["r"], np.array(REP2["sd_between"]) * scale2)
    _fits_draw(ax, f2, r_p2, y_p2, sd2)
    ax.plot([float(q["x_um"]) for q in sh2], [float(q["y"]) for q in sh2], color=GREY, lw=1.0, zorder=2)
    ax.errorbar(xr2, yr2, yerr=[yr2 - lo2, hi2 - yr2], fmt="o", color=DATA, ms=2.8, elinewidth=0.8, capsize=0, zorder=3)
    ax.set_xlim(0, 400); ax.set_xticks([0, 200, 400]); ax.set_ylim(0.455, 0.27); ax.set_yticks([0.28, 0.32, 0.36, 0.40, 0.44])
    ax.set_ylabel("Phase distance\n(axis reversed)", linespacing=1.0); F.tidy(ax)
    (chi_line(ax, f2, f2['periodic']['dof']) if CHI == 'line' else chi_box(ax, f2, 0.02, 0.37, 'left', 'top', f2['periodic']['dof'], dy=0.09))
