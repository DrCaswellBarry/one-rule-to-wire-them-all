# -*- coding: utf-8 -*-
"""Figure 4: the predicted map of grid phase against published mouse entorhinal data.

Serves Figure 4 (Results, "Comparison with published data"; STAR Methods, "Comparison with published grid-phase data"). Panels:
  A  The predicted map for a learned torus and a learned ring: phase similarity to a marked cell, with the embedding of each
     network's states (Figure 2B).
  B  Three accounts on the same axes: a periodic map, a surround without recovery and a smooth fall-off, against the learned tori and ring.
  C  The three published curves on one scale. Per curve one linear transform y -> (y - b)/s is applied identically to data, error bars
     and every fitted prediction: b is the shuffled level (r1_fits.json, base), s the mean over the periodic, surround and smooth fits of
     (fit - b) at the shortest distance of the curve (negative for the two Gu curves, so up is more similar throughout). Errors are those the
     fits used (r1_fits.json, err), divided by |s|. Points are pooled in 30 um bins (out to 240 um, the range covered by all three),
     each curve counting equally: the inverse-variance mean within a curve, then the plain mean across curves. Faint symbols are the
     transformed points of the separate curves.
  D  The evidence pooled over the three curves (r2_combined.json): the change in chi-squared against the periodic map, per curve and pooled.
  E  The fitted wavelengths, the wavelength shared by the three curves (r2_shared.json) and the wavelength predicted from the reach
     of inhibition (r3_anatomy.json).
Inputs: data/records/ (r1_fits.json, r3_anatomy.json, fig4_rivals/, fig2push/, open_phasemap_*, open_ringmaps_*, the forward-model
records), data/published/ (digitised curves).
Outputs: out/fig4.png, out/fig4.pdf and out/fig4.log (numbers drawn, with sources; output size; fonts).
Command that produced the paper's figure: python figures/fig4.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, csv, json
sys.dont_write_bytecode = True
os.environ.setdefault("WEIGHT", "equal")                        # the three published curves are weighted equally in panel C
os.environ.setdefault("RMAX", "240")                            # pooled out to 240 um, the range covered by all three
os.environ.setdefault("SAVE_AS", "fig4")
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
import fig4_common as M24
from rivals_figcommon import C

SRC = os.path.join(paths.RECORDS, "fig2push")           # umap_sub1500_* and fig2an_* of Figure 2B
figscheme.apply_rc()
W_MM, H_MM = 160.0, 186.0 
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
log = ["fig4.log (figures/fig4.py): numbers drawn, with sources"]
box = lambda x, y, w, h: [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]
text = lambda x, y, s, **kw: fig.text(x / W_MM, 1 - y / H_MM, s, **{"fontsize": FS, **kw})
letter = lambda x, y, s: text(x, y, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")
rows = lambda name: list(csv.DictReader(open(F.data(name))))
FITS = json.load(open(RC.rec("r1_fits.json")))
ANAT = json.load(open(RC.rec("r3_anatomy.json")))

# ------------------------------------------------------------------------------------------------ A: the predicted map shows a lattice
letter(0, 0.5, "A")
MW, YA = 34.0, 22.0
cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("white")
maps = []
for x0, fn, col, lab in ((2.0, "open_phasemap_L15hex_s21_W_image.npz", BLUE, "torus"), (40.0, "open_ringmaps_L15bandR_s21_W_image.npz", VERM, "ring")):
    z = np.load(F.data(fn)); sm = z["similarity_to_centre"].astype(float); lam = float(z["lam"]); cy, cx = (int(v) for v in z["centre"])
    half = int(round(2.5 * lam)); crop = sm[cy - half:cy + half + 1, cx - half:cx + half + 1]
    ax = fig.add_axes(box(x0, YA, MW, MW)); ax.imshow(np.ma.masked_invalid(crop), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest"); F.image_axis(ax)
    ax.plot([half], [half], marker="+", color="k", ms=12, mew=4.2, zorder=5)      # white cross on a black outline
    ax.plot([half], [half], marker="+", color="white", ms=10.5, mew=2.0, zorder=6)
    if lab == "torus":
        ax.plot([2 * half - 3 - lam, 2 * half - 3], [2 * half - 4] * 2, color="k", lw=2.0, solid_capstyle="butt")
        ax.text(2 * half - 3 - lam / 2, 2 * half - 5.5, "λ", ha="center", va="bottom", fontsize=FS)
    text(x0 + MW / 2, 0.6, lab, ha="center", va="top", color=col)
    maps.append(crop)
    log.append(f"A: {lab}: {fn} similarity_to_centre (reference cell = the map centre {cy, cx}), lambda {lam:.2f} units, crop {2 * half + 1} units "
               f"= {(2 * half + 1) / lam:.1f} wavelengths; similarity range in crop {np.nanmin(crop):.2f} to {np.nanmax(crop):.2f}")
for x0, nm in ((2.0, "push_L15hex_s21_W_d0.4"), (40.0, "push_L15bandR_s21_W_d0.4")):     # the same two networks' attractors (Figure 2B)
    S_ = np.load(paths.rec("fig2push", f"umap_sub1500_{nm}.npz")); U = S_["U"]; ph = np.load(paths.rec("fig2push", f"fig2an_{nm}.npz"))["ph"][S_["idx"]]
    ax3 = fig.add_axes(box(x0 + 4.0, 3.2, MW - 8.0, 18.0), projection="3d"); ax3.patch.set_alpha(0.0)
    ax3.scatter(U[:, 0], U[:, 1], U[:, 2], c=ph[:, 0], cmap="twilight", s=0.6, alpha=0.7, linewidths=0)
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([]); ax3.view_init(elev=60, azim=90); ax3.set_box_aspect(None, zoom=1.25)
    for a_ in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        a_.pane.set_visible(False); a_.line.set_color((0, 0, 0, 0.0))
    log.append(f"A: embedding of {nm} (umap_sub1500, as Figure 2B)")
axc = fig.add_axes(box(14.0, YA + MW + 4.0, 52.0, 2.6))
axc.imshow(np.linspace(-1, 1, 256)[None, :], cmap=cmap, aspect="auto", extent=(-1, 1, 0, 1))
axc.set_xticks([-1, 0, 1]); axc.set_xticklabels(["−1", "0", "1"]); axc.set_yticks([]); axc.tick_params(length=2, pad=1.5)
for s_ in axc.spines.values():
    s_.set_linewidth(0.5)
text(40.0, YA + MW + 11.0, "Phase similarity to the marked cell", ha="center", va="top")

# ------------------------------------------------------------------------------------------------ B: rival predictions on the same axes
letter(80.0, 0.5, "B")
XB0, YB0, WB, HB = 97.0, 6.0, 60.0, 48.0
axb = fig.add_axes(box(XB0, YB0, WB, HB))
LAMB, XI = 200.0, 30.0
lams, prof = [], []
grid = np.arange(1.0, 60.0, 1.0)
for tag in ("L15hex_s21", "L15hex_s39", "dhex_t_s1"):
    pm = F.load_json(f"open_phasemap_{tag}_W.json"); lams.append(pm["lam"])
    prof.append(np.interp(grid, np.array(pm["r_over_lambda"]) * pm["lam"], pm["similarity"]))
    log.append(f"B: {tag}: lambda {pm['lam']:.2f} units; trough {pm['trough']}, recovery {pm['recovery']}, rms from J0 {pm['rms_difference_from_J0']}")
RJ = F.load_json("open_ringmaps_L15bandR_s21_W.json")["radial"]; lams.append(RJ["lam"]); lam_m = float(np.mean(lams))
UM = LAMB / lam_m                                     # micrometres per cell spacing, taking lambda = 200 um
for lo_, hi_ in ((0.45, 0.75), (0.95, 1.25)):
    axb.axvspan(lo_ * LAMB, hi_ * LAMB, color=SHADE, lw=0, zorder=0)
axb.text(0.60 * LAMB, 1.10, "trough", ha="center", va="bottom", fontsize=FS, color="#555555")
axb.text(1.10 * LAMB, 1.10, "recovery", ha="center", va="bottom", fontsize=FS, color="#555555")
rr = np.linspace(0, 460, 921)
curves_B = dict(periodic=j0(2 * np.pi * rr / LAMB), dog=(4 * np.exp(-2 * rr ** 2 / S_DOG ** 2) - np.exp(-rr ** 2 / (2 * S_DOG ** 2))) / 3.0,
                gauss=np.exp(-rr ** 2 / (2 * XI ** 2)), none=np.zeros_like(rr))
axb.axhline(0, color=C_NONE, lw=0.9, zorder=1)
for acc in ("gauss", "dog", "periodic"):
    axb.plot(rr, curves_B[acc], color=COL[acc], lw=1.3 if acc == "periodic" else LW_RIV, ls=LSTY[acc], zorder=2 if acc != "periodic" else 3)
sel = grid[::2] * UM <= 455
axb.plot((grid[::2] * UM)[sel], np.mean(prof, 0)[::2][sel], "o", color=BLUE, ms=3.0, mfc="white", mew=0.9, zorder=4)
rg = np.array(RJ["r_over_lambda"]) * RJ["lam"]; ys = np.interp(grid[1::2], rg, RJ["similarity"]); selr = grid[1::2] * UM <= 455
axb.plot((grid[1::2] * UM)[selr], ys[selr], "s", color=VERM, ms=2.6, zorder=4)
for acc in ("periodic", "dog", "gauss"):
    i1 = np.argmin(abs(rr - 0.61 * LAMB)); i2 = np.argmin(abs(rr - 1.12 * LAMB))
    log.append(f"B: {NAME[acc]}: value at 0.61 lambda {curves_B[acc][i1]:+.3f}, at 1.12 lambda {curves_B[acc][i2]:+.3f}")
log.append(f"B: learned ring L15bandR_s21: lambda {RJ['lam']:.2f} units; trough {RJ['trough']}, recovery {RJ['recovery']}; points converted with "
           f"{UM:.2f} um per cell spacing (lambda {lam_m:.2f} units = {LAMB:.0f} um); rival curves at lambda {LAMB:.0f} um, xi {XI:.0f} um, Mexican hat s {S_DOG:.1f} um (trough at 0.6 lambda)")
axb.set_xlim(0, 460); axb.set_ylim(-0.6, 1.05); axb.set_yticks([-0.5, 0, 0.5, 1.0]); axb.set_xticks([0, 200, 400])
axb.set_xlabel("Distance between cells (µm)"); axb.set_ylabel("Phase similarity"); F.tidy(axb)
hb = [Line2D([], [], color=COL[a], lw=(1.3 if a in ("periodic", "none") else LW_RIV), ls=LSTY[a], label=NAME[a]) for a in ("periodic", "dog", "gauss", "none")]
lg = axb.legend(handles=hb, loc="upper right", bbox_to_anchor=(1.02, 1.0), frameon=False, handlelength=2.2, handletextpad=0.5, labelspacing=0.25, borderaxespad=0.1)
for t_, a_ in zip(lg.get_texts(), ("periodic", "dog", "gauss", "none")):
    t_.set_color(COL[a_])
axb.add_artist(lg)
hp = [Line2D([], [], color=BLUE, marker="o", ls="", ms=3.0, mfc="white", mew=0.9, label="learned tori"),
      Line2D([], [], color=VERM, marker="s", ls="", ms=2.6, label="learned ring")]
axb.legend(handles=hp, loc="lower right", bbox_to_anchor=(1.02, 0.0), frameon=False, handlelength=1.0, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)


# ------------------------------------------------------------------------------------------------ C: the combined curve
YM = 76.0
PO = M24.pooled(); PL = PO["pool"]
letter(0, YM, "C")
axp = fig.add_axes(box(14.5, YM + 9.0, 98.0, 38.0))
M24.windows(axp, M24.LAM_SHARED, 1.01, True, FS)
axp.axhline(0, color=C_NONE, lw=0.9, zorder=1)
FAINT = "#A6A6A6"
SEP = dict(heys=dict(marker="o", mfc=FAINT, mec=FAINT), gu1=dict(marker="s", mfc=FAINT, mec=FAINT), gu2=dict(marker="s", mfc="white", mec=FAINT))
SHOW_SEP = os.environ.get("SHOW_SEP", "1") == "1"
if SHOW_SEP:
    for cn in M24.CURVES:
        q = PO["curves"][cn]; axp.plot(q["r"], q["y"], ls="", ms=2.6, mew=0.7, zorder=2, **SEP[cn])
for acc in ("gauss", "dog", "periodic"):
    axp.plot(PL["x"], PL["fit"][acc], color=COL[acc], lw=1.3 if acc == "periodic" else LW_RIV, ls=LSTY[acc], zorder=4 if acc != "periodic" else 5)
axp.errorbar(PL["x"], PL["y"], yerr=PL["se"], fmt="o", color="k", ms=3.6, elinewidth=0.9, capsize=0, zorder=6, clip_on=True)
if np.isfinite(M24.RMAX):
    axp.set_xlim(0, M24.RMAX + 10); axp.set_xticks([0, 50, 100, 150, 200]); axp.set_ylim(-0.75, 1.35); axp.set_yticks([-0.5, 0, 0.5, 1])
else:
    axp.set_xlim(0, 480); axp.set_xticks([0, 100, 200, 300, 400]); axp.set_ylim(-1.45, 1.35); axp.set_yticks([-1, 0, 1])
axp.set_xlabel("Distance between cells (µm)"); axp.set_ylabel("Similarity above shuffled (scaled)", fontsize=FS); F.tidy(axp)
# key at the right
axk = fig.add_axes(box(116.0, YM + 9.0, 44.0, 50.0)); axk.axis("off"); axk.set_xlim(0, 44.0); axk.set_ylim(50.0, 0)
def kl(y, lab, col, **kw):
    mk = kw.pop("marker", None); mkw = kw.pop("mkw", {}); sw = kw.pop("swatch", False)
    if sw:
        axk.fill_between([0, 7], y - 1.8, y + 1.8, color=SHADE, lw=0)
    else:
        if mk is None or kw.get("lw"):
            axk.plot([0, 7], [y, y], color=col, **kw)
        if mk:
            axk.plot([3.5], [y], marker=mk, ls="", **mkw)
    axk.text(9.0, y, lab, ha="left", va="center", fontsize=FS, color=col if not sw else "#555555", linespacing=1.0)
kl(2.5, ("mean of the three\ncurves (± s.e.)" if M24.WEIGHT == "equal" else "pooled data\n(± s.e.)"), "k", marker="o", mkw=dict(color="k", ms=3.6))
kl(10.0, "periodic map", BLUE, lw=1.3); kl(16.5, "surround,\nno recovery", C_SUR, lw=LW_RIV, ls=LS_SUR)
kl(23.5, "smooth fall-off", C_SMO, lw=LW_RIV, ls=LS_SMO); kl(28.0, "no map (shuffled)", C_NONE, lw=0.9)
kl(32.5, "trough, recovery", "#555555", swatch=True)
if SHOW_SEP:
    axk.text(0, 38.0, "single curves", ha="left", va="center", fontsize=FS_SMALL, color="#666666")
    for j, (cn, lab) in enumerate((("heys", "Heys"), ("gu1", "Gu, smallest"), ("gu2", "Gu, next"))):
        axk.plot([3.5], [42.0 + 3.8 * j], ls="", ms=2.6, mew=0.7, **SEP[cn]); axk.text(9.0, 42.0 + 3.8 * j, lab, ha="left", va="center", fontsize=FS_SMALL, color="#666666")
for k in range(len(PL["x"])):
    log.append(f"C: bin {PL['x'][k]:.1f} um: n {PL['n'][k]}; pooled {PL['y'][k]:+.3f} +/- {PL['se'][k]:.3f}; fits periodic {PL['fit']['periodic'][k]:+.3f}, surround {PL['fit']['dog'][k]:+.3f}, smooth {PL['fit']['gauss'][k]:+.3f}")
for cn in M24.CURVES:
    log.append(f"C: {cn}: b {PO['b'][cn]:.5f}, s {PO['s'][cn]:+.5f}")
log.append("C: pooled chi2 (%d bins): " % len(PL["x"]) + ", ".join(f"{a} {PL['chi2'][a]:.2f}" for a in M24.ACC))
# ------------------------------------------------------------------------------------------------ D: evidence pooled over the three published curves
YC = 139.0
COMB = json.load(open(paths.rec("fig4_rivals", "r2_combined.json")))
SHAR = json.load(open(paths.rec("fig4_rivals", "r2_shared.json")))
letter(0, YC, "D"); axc = fig.add_axes(box(27.0, YC + 6.0, 45.0, 24.0))
ROWS = [("dog", "surround,\nno recovery"), ("gauss", "smooth\nfall-off")]
MK = dict(heys=("o", "white", 4.4, "Heys"), gu1=("s", "k", 4.0, "Gu, smallest"), gu2=("s", "white", 4.0, "Gu, next"))
X0, X1 = -6.0, 16.0
pfmt = lambda p: ("P < 0.001" if p < 0.001 else ("P = %.3f" % p if p < 0.01 else "P = %.2f" % p))
axc.axvline(0, color=BLUE, lw=1.3, zorder=1)
for i, (a, lab) in enumerate(ROWS):
    yy = len(ROWS) - 1 - i
    r = COMB[f"{a}|periodic"]
    axc.barh(yy, r["SA_p95"] - X0, left=X0, height=0.62, color="#EDEDED", lw=0, zorder=0)      # 95% of the pooled statistic if this account were true
    for j, cn in enumerate(("heys", "gu1", "gu2")):
        m, fc, ms_, _ = MK[cn]
        axc.plot(r["by_curve"][cn], yy + (j - 1) * 0.17, marker=m, mfc=fc, mec="k", ms=ms_, mew=0.9, ls="", zorder=3)
    axc.plot(r["S_obs"], yy, marker="D", color=COL[a], mec="k", mew=0.6, ms=7.5, zorder=4)
    axc.text(r["S_obs"] + 1.3, yy, pfmt(r["p_A"]), ha="left", va="center", fontsize=FS_SMALL, color=COL[a])
    axc.text(-0.03, yy, lab, transform=axc.get_yaxis_transform(), ha="right", va="center", linespacing=1.0, color=COL[a])
    log.append(f"D: {a} vs periodic: per curve D/s2 Heys {r['by_curve']['heys']:+.2f}, Gu smallest {r['by_curve']['gu1']:+.2f}, Gu next {r['by_curve']['gu2']:+.2f}; "
               f"pooled {r['S_obs']:+.2f}; 95th percentile of the pooled statistic under {a} {r['SA_p95']:.2f}; p_{a} {r['p_A']:.3f}, p_periodic {r['p_B']:.3f} ({r['n']} simulated triples; r2_combined.json)")
axc.set_yticks([]); axc.set_ylim(-0.6, len(ROWS) - 0.4); axc.set_xlim(X0, X1); axc.set_xticks([0, 5, 10, 15])
axc.spines["left"].set_visible(False); F.tidy(axc)
axc.set_xlabel("Δχ²/s² against the periodic map", labelpad=2.0)
axc.text(0.0, len(ROWS) - 0.42, "periodic map", color=BLUE, ha="center", va="bottom", fontsize=FS_SMALL)
hk = [Line2D([], [], marker=MK[c][0], mec="k", mfc=MK[c][1], ms=MK[c][2], mew=0.9, ls="", label=MK[c][3]) for c in ("heys", "gu1", "gu2")]
hk.append(Line2D([], [], marker="D", color="#666666", mec="k", mew=0.6, ms=6.5, ls="", label="all three"))
axc.legend(handles=hk, loc="upper left", bbox_to_anchor=(-0.62, -0.38), ncol=4, frameon=False, handletextpad=0.15, columnspacing=0.8, borderaxespad=0, fontsize=FS_SMALL)

# ------------------------------------------------------------------------------------------------ E: fitted wavelengths, shared wavelength and the anatomical prediction
letter(80.0, YC, "E"); axl = fig.add_axes(box(112.0, YC + 6.0, 44.0, 24.0))
GUF = F.load_json("gu_forward.json")
HYF = F.load_json("heys_forward.json")["primary_result"]; A1 = GUF["fit_A"]["primary"]; M2 = F.load_json("gu_module2_fit.json")["fit_module2"]["primary"]
p_lo = ANAT["prediction_from_100um"]["tenth"]["lam_um_rho0_5"]; p_hi = ANAT["prediction_from_100um"]["half_maximum"]["lam_um_rho0_5"]
axl.axvspan(p_lo, p_hi, color="#F0F0F0", lw=0, zorder=0)
sh = SHAR["periodic"]
entries = [("Heys", HYF["lambda_um"], HYF["interval95"], DATA), ("Gu, smallest", A1["lambda_um"], A1["intervals"]["scaled_95"], DATA),
           ("Gu, next", float(M2["lambda_um"]), M2["intervals"]["scaled_95"], DATA), ("all three", sh["shared"], sh["ci95"], BLUE)]
NR = len(entries) + 1
for i, (lab, mid, iv, col) in enumerate(entries):
    yy = NR - 1 - i
    axl.plot(iv, [yy, yy], color=col, lw=3.0, solid_capstyle="butt", alpha=0.8, zorder=2); axl.plot(mid, yy, "o", color=col, ms=4.5, mfc="white", mew=1.2, zorder=3)
    axl.text(-0.03, yy, lab, transform=axl.get_yaxis_transform(), ha="right", va="center", linespacing=1.0, color=col)
    log.append(f"E: {lab}: {mid} um, 95% {iv}" + (" (one wavelength shared by the three curves; r2_shared.json)" if lab == "all three" else ""))
axl.plot([p_lo, p_hi], [0, 0], color="#9A9A9A", lw=3.0, solid_capstyle="butt", zorder=2)
for v_, s_ in ((p_lo, "10%"), (p_hi, "50%")):
    axl.plot([v_, v_], [-0.22, 0.22], color="#9A9A9A", lw=1.0, zorder=2)
    axl.text(v_, 0.30, s_, ha="center", va="bottom", fontsize=FS_SMALL, color="#555555")
axl.text(-0.03, 0, "from inhibition", transform=axl.get_yaxis_transform(), ha="right", va="center", linespacing=1.0)
log.append(f"E: grey bar and shading = wavelength predicted from the 100 um fall-off of PV inhibition onto excitatory cells (Fernandez et al., 2022), 10% point "
           f"({p_lo:.1f} um) or half-maximum ({p_hi:.1f} um) of a Gaussian fall-off, lambda = 3.268 sigma_i (r3_anatomy.json)")
axl.set_yticks([]); axl.set_ylim(-0.6, NR - 0.4); axl.set_xlim(130, 300); axl.set_xticks([150, 200, 250, 300])
axl.set_xlabel("Wavelength (µm)", labelpad=2.0); F.tidy(axl); axl.spines["left"].set_visible(False)
log.append(figscheme.fonts_line(fig, "fig4.py"))
stem = os.environ.get("SAVE_AS", "fig4")
os.makedirs(HERE, exist_ok=True)
png, pdf = os.path.join(HERE, stem + ".png"), os.path.join(HERE, stem + ".pdf")
fig.savefig(png, dpi=F.DPI, bbox_inches="tight", pad_inches=0.02); fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
from PIL import Image
with Image.open(png) as im:
    wpx, hpx = im.size
log.append(f"output: {stem}.png {wpx} x {hpx} px at {F.DPI} dpi = {wpx / F.DPI * 25.4:.1f} x {hpx / F.DPI * 25.4:.1f} mm (tight bounding box); {stem}.pdf")
open(os.path.join(HERE, stem + ".log"), "w").write("\n".join(log) + "\n")
print("\n".join(log))
