"""Figure 1: an open cortical sheet forms bands or a hexagonal lattice, set by its loop gain and response asymmetry.

Serves Figure 1 of the paper (Results, "A developing sheet forms bands or a hexagonal lattice, depending on how its cells respond", and STAR Methods, "Pattern measures" and "Pattern formation without plasticity"). Panels:
  A  The model in four steps. (i) The coupling K and the edge profile s (a smooth step over 60 units outside a full-strength disc of
     diameter 200). (ii) The spontaneous pattern (a hexagonal lattice on the smooth-edged disc, from fig1_recipe_snap.json).
     (iii) Adaptation and the directional bias propagate the pattern while the Hebbian rule acts at each synapse. (iv) The
     translation average of the connectivity learned in that run (open_learn_s20hex_s13.json), beside the autocorrelation of the
     pattern in (ii).
  B  Pattern map on the smooth-edged disc (open_map_recipe_allseeds.npz, from open_map_recipe.json): for each loop gain (1.02 to 1.6) and
     response asymmetry (0 to 1.2), the interior after 1,000 tau for one seed (central 100 x 100 units shown), framed in the colour of
     the class that most of the 10 seeds reached.
  C  Spacing (open_patterns_spacing.json, measure_wavelengths.json): lattices and bands at sigma_i = 4, 6 and 8 units.
  D  Outside the range: frames below threshold and far above it (open_map_recipe_ext.json).

Inputs: the records named above, in data/records/ (found through paths.py).
Outputs: out/fig1.png, out/fig1.pdf and out/fig1.log. The log gives every number drawn with its source file.
Command that produced the paper's figure: python figures/fig1.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
import matplotlib.patheffects as pe
import figstyle as F

LOG = ["fig1.log (figures/fig1.py): every number drawn in Fig. 1, with its source file"]
W_MM, H_MM = 160.0, 172.0
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
FS_LET, FS_HEAD, FS_LAB, FS_TXT = 12, 9.5, 9.5, 9.5           # panel letters; one size for headings, labels and notes
FS_SMALL = 8.5                                                  # ticks and small notes
GREY = "#333333"
plt.rcParams.update({"xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "axes.labelsize": FS_LAB,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def box(x, y, w, h):
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def fig_text(x, y, s, **kw):
    fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


def fig_arrow(x0, x1, y):
    fig.patches.append(FancyArrowPatch((x0 / W_MM, 1 - y / H_MM), (x1 / W_MM, 1 - y / H_MM), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=9, lw=0.9, color="k"))


SP = F.load_json("open_patterns_spacing.json")
honey6 = np.array(next(r for r in SP if r["si"] == 6.0 and r["beta"] == 1.2)["snap"], dtype=float)
RS = F.data("fig1_recipe_snap.json")                                   # the recipe lattice on the smooth-edged disc (s20hex_s13)
honeyA = np.array(F.load_json("fig1_recipe_snap.json")["snap"], dtype=float) if os.path.exists(RS) else None
crop = lambda x, h=50: x[x.shape[0] // 2 - h:x.shape[0] // 2 + h, x.shape[1] // 2 - h:x.shape[1] // 2 + h]
HEAD = dict(fontsize=FS_HEAD, va="bottom", ha="left")
TOP = 6.5

# ------------------------------------------------------------------------------- A: the model in four steps
fig_text(0.0, 0.5, "A", fontsize=FS_LET, fontweight="bold", va="top", ha="left")
# (1) coupling and edge profile
fig_text(5.0, TOP, "i  Coupling K", **HEAD)
ax1 = fig.add_axes(box(10.0, 9.0, 25.0, 15.0))
xs = np.linspace(-20, 20, 801)
dog = np.exp(-xs ** 2 / 18.0) / (2 * np.pi * 9.0) - np.exp(-xs ** 2 / 72.0) / (2 * np.pi * 36.0)
prof = dog / dog.max()
ax1.axhline(0, color="#BBBBBB", lw=0.5)
ax1.fill_between(xs, prof, 0, where=prof > 0, color="#444444", alpha=0.35, lw=0, interpolate=True)
ax1.fill_between(xs, prof, 0, where=prof < 0, color="#444444", alpha=0.13, lw=0, interpolate=True)
ax1.plot(xs, prof, color="k", lw=1.0)
ax1.set_xlim(-20, 20); ax1.set_ylim(-0.75, 1.75); ax1.set_xticks([-20, 0, 20]); ax1.set_yticks([0, 1])
ax1.set_xlabel("Distance (units)", labelpad=1); ax1.set_ylabel("K", labelpad=1)
ax1.text(0.0, 1.42, "excitation", fontsize=FS_SMALL, ha="center", va="center", color=GREY)
ax1.text(9.0, -0.42, "inhibition", fontsize=FS_SMALL, ha="center", va="center", color=GREY)
LOG.append("a1: difference of Gaussians, widths 3 and 6 units, normalised to unit peak for display (cross-section of K)")
fig_text(5.0, 37.0, "Edge profile s", fontsize=FS_HEAD, va="bottom", ha="left")
ax1b = fig.add_axes(box(10.0, 39.5, 25.0, 13.0))
r = np.linspace(0, 175, 1401)
t = np.clip((160.0 - r) / 60.0, 1e-9, 1 - 1e-9)
step = np.exp(-1 / t) / (np.exp(-1 / t) + np.exp(-1 / (1 - t)))
s = np.where(r <= 100, 1.0, np.where(r >= 160, 0.0, step))
ax1b.fill_between(r, s, 0, color="#444444", alpha=0.18, lw=0)
ax1b.plot(r, s, color="k", lw=1.0)
ax1b.set_xlim(0, 175); ax1b.set_ylim(0, 1.25); ax1b.set_xticks([0, 100, 160]); ax1b.set_yticks([0, 1])
ax1b.set_xlabel("Radius (units)", labelpad=1); ax1b.set_ylabel("s", labelpad=1)
LOG.append("a1 (edge): s(r) = 1 for r <= 100, the smooth step exp(-1/t)/[exp(-1/t)+exp(-1/(1-t))] with t = (160 - r)/60 for 100 < r < 160, "
           "and 0 beyond (smooth-edged disc: 320 x 320 array, full-strength disc of diameter 200, margin M = 60; STAR Methods)")

# (2) spontaneous pattern
fig_text(42.0, TOP, "ii  Pattern forms", **HEAD)
ax2 = fig.add_axes(box(44.0, 9.0, 31.0, 31.0))
ax2.imshow(honeyA if honeyA is not None else crop(honey6), cmap="Greys_r", interpolation="nearest", vmin=-1, vmax=1)
F.image_axis(ax2)
fig_text(59.5, 42.0, "a hexagonal lattice\n(shown) or bands", fontsize=FS_TXT, ha="center", va="top", color=GREY)
LOG.append("a2: " + ("hexagonal lattice on the smooth-edged disc at the end of learning with weak adaptation and the bias (s20hex_s13, 30,000 tau), central 100 x 100 of the 140 x 140 interior (fig1_recipe_snap.json)" if honeyA is not None else "open-sheet hexagonal lattice (loop gain 1.1, beta 1.2, sigma_i 6, seed 1, 1,000 tau), central 100 x 100 of the 200 x 200 interior (open_patterns_spacing.json)"))

# (3) propagation and learning
fig_text(81.0, TOP, "iii  Pattern propagates", **HEAD)
ax3 = fig.add_axes(box(84.0, 9.0, 31.0, 31.0))
sn = honeyA if honeyA is not None else crop(honey6)
ax3.imshow(sn, cmap="Greys_r", interpolation="nearest", vmin=-1, vmax=1)
lev = 0.5 * (sn.max() + sn.min())
for k, al in [(2, 0.35), (1, 0.55)]:
    ax3.contour(np.roll(np.roll(sn, -4 * k, axis=1), 1 * k, axis=0), levels=[lev], colors=["#56B4E9"], linewidths=0.6, alpha=al)
arr = ax3.annotate("", xy=(90, 28), xytext=(52, 37), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#F0E442", mutation_scale=10))
arr.arrow_patch.set_path_effects([pe.Stroke(linewidth=3.0, foreground="k"), pe.Normal()])
pi_, pj_ = (22.0, 70.0), (46.0, 82.0)
ax3.plot(*zip(pi_, pj_), color="white", lw=0.9)
for (px, py), nm in [(pi_, "i"), (pj_, "j")]:
    ax3.add_patch(Circle((px, py), 4.6, facecolor="#E69F00", edgecolor="white", lw=0.5, zorder=3))
    ax3.text(px, py + 0.5, nm, fontsize=FS_SMALL, ha="center", va="center", color="k", zorder=4, fontweight="bold")
wl = ax3.text(29.0, 87.5, r"$W_{ij}$", fontsize=FS_SMALL, ha="center", va="center", color="white", zorder=4)   # the synapse that learns
wl.set_path_effects([pe.Stroke(linewidth=1.6, foreground="k"), pe.Normal()])
F.image_axis(ax3)
fig_text(99.5, 42.0, "bias δ moves the\npattern; Hebbian rule\nat each synapse", fontsize=FS_TXT, ha="center", va="top", color=GREY)
LOG.append("a3: the same snapshot, with outlines of the pattern displaced by 4 and 8 units against the bias to show propagation (schematic), and the yellow arrow along the direction of propagation")

# (4) learned connectivity, beside the autocorrelation of the pattern in (2) and their correlation
fig_text(120.4, TOP, "iv  Learned connectivity", **HEAD)
Wk = np.array(F.load_json("open_learn_s20hex_s13.json")["Wbar"])
xa = honeyA - honeyA.mean(); na = xa.shape[0]                         # autocorrelation <u(x) u(x + d)>_x of the a2 snapshot:
Pa = np.zeros((2 * na, 2 * na)); Pa[:na, :na] = xa                    # zero-padded, divided by the number of overlapping positions
Oa = np.zeros((2 * na, 2 * na)); Oa[:na, :na] = 1.0
ac = np.real(np.fft.ifft2(np.abs(np.fft.fft2(Pa)) ** 2)) / np.maximum(np.real(np.fft.ifft2(np.abs(np.fft.fft2(Oa)) ** 2)), 1.0)
ac = np.fft.fftshift(ac)[na - 24:na + 25, na - 24:na + 25]
r_ac = float(np.corrcoef(Wk.ravel(), ac.ravel())[0, 1])
r_txt = "r > 0.99" if r_ac >= 0.995 else f"r = {r_ac:.2f}"
LOG.append(f"a4: translation average of the learned W of the run in a2 (s20hex_s13), open_learn_s20hex_s13.json (49 x 49 window, separations -24 to 24 units), beside the autocorrelation of the a2 snapshot (100 x 100 crop, mean over overlapping positions, lags -24 to 24); Pearson r over the window = {r_ac:.4f} ({r_txt})")
for k, (Z, ttl) in enumerate([(Wk, "learned"), (ac, "autocorrelation")]):
    ax4 = fig.add_axes(box(127.0 + 17.0 * k, 12.5, 13.5, 13.5))
    vm = np.abs(Z).max()
    ax4.imshow(Z, cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest", extent=(-24.5, 24.5, 24.5, -24.5))
    ax4.axhline(0, color="#555555", lw=0.4, alpha=0.7); ax4.axvline(0, color="#555555", lw=0.4, alpha=0.7)
    ax4.set_xticks([-20, 0, 20]); ax4.set_yticks([-20, 0, 20])
    ax4.tick_params(labelsize=FS_SMALL, pad=1, length=2)
    ax4.set_title(ttl, fontsize=FS_SMALL, pad=1.5, color=GREY)
    if k == 0:
        ax4.set_yticklabels(["20", "0", "−20"]); ax4.set_xticklabels(["−20", "0", "20"])
        ax4.set_xlabel("Δx (units)", fontsize=FS_SMALL, labelpad=0.5); ax4.set_ylabel("Δy", fontsize=FS_SMALL, labelpad=0.5)
    else:
        ax4.set_xticklabels([]); ax4.set_yticklabels([])
fig_text(140.5, 42.0, f"translation-invariant\nweights closely match the\nautocorrelation ({r_txt})", fontsize=FS_TXT, ha="center", va="top", color=GREY)
for x0, x1 in [(36.5, 42.5), (76.5, 82.5), (115.5, 120.5)]:
    fig_arrow(x0, x1, 24.5)

# ------------------------------------------------------------------------------- B: pattern map
YB = 62.0
fig_text(0.0, YB, "B", fontsize=FS_LET, fontweight="bold", va="top", ha="left")
GAINS = (1.02, 1.05, 1.1, 1.2, 1.4, 1.6)
BETAS = (1.2, 0.6, 0.3, 0.15, 0.0)
TH, GAP, GX, GY = 14.4, 1.2, 15.5, YB + 4.0
MAPFILE = "open_map_recipe_allseeds.npz"         # every seed's final interior, so that each cell can show a different seed
_z = np.load(F.data(MAPFILE))
ALL = {(m_["beta"], m_["g"]): (_z[f"b{m_['beta']}_g{m_['g']}"], m_["classes"]) for m_ in json.loads(str(_z["meta"]))}
CLASSES = ("none", "bands", "honeycomb", "other")


def pick(key, k):
    """The k-th seed (cycling) among those in the majority class, its class counts, and the class."""
    X, cls = ALL[key]
    cnt = {c: cls.count(c) for c in CLASSES}
    top = max(cnt, key=cnt.get)
    cand = [s for s in range(len(cls)) if cls[s] == top]
    s = cand[k % len(cand)]
    return X[s].astype(float), s + 1, cnt, top


counts = []
for i, b in enumerate(BETAS):
    for j, gg in enumerate(GAINS):
        ax = fig.add_axes(box(GX + j * (TH + GAP), GY + i * (TH + GAP), TH, TH))
        snap, seed, cnt, top = pick((b, gg), i * len(GAINS) + j)
        ax.imshow(crop(snap), cmap="Greys_r", vmin=-1, vmax=1, interpolation="nearest")
        F.image_axis(ax)
        counts.append(cnt[top])
        col = {"honeycomb": F.PC["honeycomb"], "bands": F.PC["bands"], "other": F.PC["other"], "none": F.PC["none"]}[top]
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(col); sp.set_linewidth(2.0)
        LOG.append(f"b: beta {b}, loop gain {gg + 0.01:.2f} (g0 {gg}): classes over seeds 1 to 10 {cnt} (seed {seed} drawn, a different seed in each cell, from the majority class; frame = {top}) ({MAPFILE})")
LOG.append(f"b: seeds in the majority class: 10 of 10 in {sum(c == 10 for c in counts)} conditions, 9 in {sum(c == 9 for c in counts)}, "
           f"minimum {min(counts)} (numbers no longer drawn; given in the legend)")
YT = GY + 5 * (TH + GAP)
for j, gg in enumerate(GAINS):
    fig_text(GX + j * (TH + GAP) + TH / 2, YT + 0.6, f"{gg + 0.01:.2f}", fontsize=FS_TXT, ha="center", va="top")
fig_text(GX + 3 * (TH + GAP) - GAP / 2, YT + 5.2, "Loop gain, g", fontsize=FS_LAB, ha="center", va="top")
for i, b in enumerate(BETAS):
    fig_text(GX - 1.2, GY + i * (TH + GAP) + TH / 2, f"{b:g}", fontsize=FS_TXT, ha="right", va="center")
fig.text((GX - 11.5) / W_MM, 1 - (GY + 2.5 * (TH + GAP)) / H_MM, "Response asymmetry, β", fontsize=FS_LAB, rotation=90,
         ha="center", va="center")
LY, lx = YT + 11.5, GX
for lab, key in [("hexagonal lattice", "honeycomb"), ("bands", "bands"), ("other", "other"), ("no pattern", "none")]:
    ax = fig.add_axes(box(lx, LY, 3.4, 3.4)); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor(F.PC[key]); sp.set_linewidth(2.0)
    fig_text(lx + 4.8, LY + 1.7, lab, fontsize=FS_TXT, va="center", ha="left")
    lx += 4.8 + {"hexagonal lattice": 27.0, "bands": 11.5, "other": 11.0, "no pattern": 18.0}[lab]

# ------------------------------------------------------------------------------- C: spacing
XC = 112.5
fig_text(XC, YB, "C", fontsize=FS_LET, fontweight="bold", va="top", ha="left")
fig_text(XC + 5.0, YB + 0.2, "Reach of inhibition\nsets the spacing", fontsize=FS_HEAD, va="top", ha="left")
CX, CY, CT, CG = XC + 1.5, YB + 18.0, 14.0, 1.6
MW = {(m_["sigma_i"], m_["beta"]): m_["wavelength_peak"] for m_ in F.load_json("measure_wavelengths.json")} if os.path.exists(F.data("measure_wavelengths.json")) else {}
for j, si in enumerate((4.0, 6.0, 8.0)):
    fig_text(CX + j * (CT + CG) + CT / 2, CY - 1.0, r"$\sigma_i$" + f" {si:g}", fontsize=FS_TXT, ha="center", va="bottom")
for i, (b, rowlab) in enumerate([(1.2, "hexagonal lattices"), (0.0, "bands")]):
    y0 = CY + i * (CT + 9.0)
    if i == 1:
        fig_text(CX, y0 - 1.0, rowlab, fontsize=FS_TXT, ha="left", va="bottom", color=GREY)
    for j, si in enumerate((4.0, 6.0, 8.0)):
        r_ = next(q for q in SP if q["si"] == si and q["beta"] == b)
        ax = fig.add_axes(box(CX + j * (CT + CG), y0, CT, CT))
        ax.imshow(crop(np.array(r_["snap"], dtype=float)), cmap="Greys_r", vmin=-1, vmax=1, interpolation="nearest")
        F.image_axis(ax)
        lam_m = MW.get((si, b), r_["lam"])
        # the measured wavelengths are not printed on the panel; they are in Table S2 and STAR Methods
        LOG.append(f"c: beta {b}, sigma_i {si}: measured wavelength {lam_m} units (measure_wavelengths.json; kernel peak {r_['lam']}), class {r_['cls']} {r_['info']} (open_patterns_spacing.json)")
fig_text(CX, CY - 5.4, "hexagonal lattices", fontsize=FS_TXT, ha="left", va="bottom", color=GREY)
# ------------------------------------------------------------------------------- D: outside the range
YD = 133.0
fig_text(XC, YD, "D", fontsize=FS_LET, fontweight="bold", va="top", ha="left")
fig_text(XC + 5.0, YD + 0.2, "Outside this range", fontsize=FS_HEAD, va="top", ha="left")
EXT = {(r_["beta"], r_["g"]): r_ for r_ in F.load_json("open_map_recipe_ext.json")}
DT, DG, DX, DY = 12.5, 1.4, XC + 13.0, YD + 6.5
for i, b in enumerate((1.2, 0.0)):
    fig_text(DX - 1.2, DY + i * (DT + DG) + DT / 2, f"β {b:g}", fontsize=FS_TXT, ha="right", va="center")
    for j, g0 in enumerate((0.98, 3.0)):
        snap, seed, cnt, top = pick((b, g0), i + 1)          # beta 1.2 and 0 are drawn from different seeds
        ax = fig.add_axes(box(DX + j * (DT + DG), DY + i * (DT + DG), DT, DT))
        ax.imshow(crop(snap), cmap="Greys_r", vmin=-1, vmax=1, interpolation="nearest")
        F.image_axis(ax)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(F.PC[top]); sp.set_linewidth(2.0)
        LOG.append(f"d: beta {b}, loop gain {g0 + 0.01:.2f} (g0 {g0}): classes over seeds 1 to 10 {cnt} (seed {seed} drawn, frame = {top}) ({MAPFILE})")
for j, g0 in enumerate((0.98, 3.0)):
    fig_text(DX + j * (DT + DG) + DT / 2, DY + 2 * (DT + DG) - DG + 0.6, f"g {g0 + 0.01:.2f}", fontsize=FS_TXT, ha="center", va="top")
for e in F.load_json("open_map_recipe_ext.json"):
    LOG.append(f"d (all): beta {e['beta']}, loop gain {e['g'] + 0.01:.2f}: {e['counts']}")
F.save(fig, "fig1", LOG)
