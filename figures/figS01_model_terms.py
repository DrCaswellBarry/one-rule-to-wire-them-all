"""Figure S1: what each term of the model does, and the same patterns from an ordinary sigmoid.

Serves Figure S1 (supplement page S1; Results, "A developing sheet forms bands or a hexagonal lattice, depending on how its cells respond", and STAR Methods, "Model"). Drawn at 160 mm wide
with 9.5 to 12 pt text. Panels:
  A  The response to recurrent input, c, at loop gain g = 1.11: tanh(g c) (beta = 0, symmetric), tanh(g c + beta c^2) with beta = 1.2
     (stronger to an increase than to an equal decrease; it turns over below c = -g / 2 beta, at the left edge), and an ordinary sigmoid
     with the cell resting at 20% of its range, tanh(theta + w c) - tanh(theta) with w = g / tanh'(theta) (open_map_sigmoid.py).
  B  Which wavelength grows: the growth rate of a small periodic pattern, (g K^(k) - 1) / tau, against its wavelength 2 pi / k, for
     loop gains 0.9, 1 and 1.11 (continuous difference of Gaussians, sigma_e 3, sigma_i 6, normalised to unit peak; no adaptation).
  C  The directional bias: a cross-section of the coupling K along delta, and the change that delta = 0.1 units makes to it (x 20).
  D  One cell, the centre of the disc, in the single recipe (hexagonal lattice, beta 1.2, g 1.11, m 0.5) with the bias and, from the same
     start and noise, without it (intuition_trace.json): activity u and adaptation a over 2,000 to 3,000 tau.
  E  The pattern map of Figure 1B with the sigmoid in place of tanh(g c + beta c^2), run like Figure 1B with the full model (the recipe's
     adaptation and bias; open_map_sigmoid_recipe.json, written by open_map_sigmoid.py with RECIPE=1): for each loop gain (g = g0 + J_a,
     1.03 to 1.61) and operating point (resting rate as a fraction of the range, 0.5 = middle of the curve, 0.1 = its foot), a freeze
     frame of seed 1 after 1,000 tau (central 100 x 100 units), framed in the colour of the class most of 10 seeds reached. (The same
     map without adaptation or bias, open_map_sigmoid.json, gave lattices at every gain for resting rates of 0.3 or less.)
Inputs: intuition_trace.json and open_map_sigmoid_recipe.json (data/records/).
Outputs: out/figS8_v2.png, .pdf and .log (every number drawn, with its source). The file stem is the one used when the page was drawn.
Command that produced the paper's figure: python figures/figS01_model_terms.py
Redrawing gives a panel A curve slightly different from the saved page (see KNOWN_ISSUES.md).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import math
import numpy as np
import matplotlib.pyplot as plt
import figstyle as F
import figscheme

LOG = ["figS8_v2.log (figures/figS01_model_terms.py): every number drawn, with its source file"]
W_MM, H_MM = 160.0, 186.0
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
FS_LET, FS_HEAD, FS_LAB, FS_TXT, FS_TICK = 12, 9.5, 9.5, 9.5, 8.5     # panel letters; headings, axis labels, notes (one size); numeric tick labels
GREY = "#333333"
BLUE, VERM = F.PC["honeycomb"], F.PC["bands"]
plt.rcParams.update({"xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.labelsize": FS_LAB,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def box(x, y, w, h):
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def fig_text(x, y, s, **kw):
    fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


def letter(x, y, s, head=None):
    fig_text(x, y, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")
    if head:
        fig_text(x + 5.0, y + 0.3, head, fontsize=FS_HEAD, va="top", ha="left")


G = 1.11
# ------------------------------------------------------------------------------------------------ A: response curves
letter(0.0, 0.5, "A", "Response to input")
ax = fig.add_axes(box(14.0, 9.5, 33.0, 30.0))
c = np.linspace(-0.5, 0.5, 501)
th = math.atanh(2 * 0.2 - 1)
w = G / (1 - math.tanh(th) ** 2)
ax.axhline(0, color="#BBBBBB", lw=0.5); ax.axvline(0, color="#BBBBBB", lw=0.5)
ax.plot(c, np.tanh(G * c), color="k", lw=1.2)
ax.plot(c, np.tanh(G * c + 1.2 * c * c), color=BLUE, lw=1.4)
ax.plot(c, np.tanh(th + w * c) - math.tanh(th), color=GREY, lw=1.1, ls=(0, (3, 1.6)))
ax.set_xlim(-0.5, 0.5); ax.set_ylim(-0.7, 0.85); ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5])
ax.set_xlabel("Input, c", labelpad=1); ax.set_ylabel("Response", labelpad=1)
ax.text(0.47, -0.62, "β = 0", color="k", fontsize=FS_TXT, ha="right", va="bottom")
ax.text(-0.47, 0.80, "β = 1.2", color=BLUE, fontsize=FS_TXT, ha="left", va="top")
ax.text(-0.47, 0.60, "sigmoid, foot", color=GREY, fontsize=FS_TXT, ha="left", va="top")
F.tidy(ax) if hasattr(F, "tidy") else None
LOG.append(f"a: g {G}; tanh(g c); tanh(g c + 1.2 c^2) (turnover at c = {-G / 2.4:.3f}); sigmoid at resting rate 0.2: theta {th:.4f}, "
           f"w {w:.4f}, quadratic coefficient (g^2/2) sinh(-2 theta) = {0.5 * G * G * math.sinh(-2 * th):.3f}")

# ------------------------------------------------------------------------------------------------ B: dispersion
letter(54.0, 0.5, "B", "Which wavelength grows")
ax = fig.add_axes(box(68.0, 9.5, 36.0, 30.0))
k = np.linspace(0.005, 2.0, 4000)
Kh = np.exp(-(k * 3.0) ** 2 / 2) - np.exp(-(k * 6.0) ** 2 / 2)
kp = k[np.argmax(Kh)]
Kh = Kh / Kh.max()
lam = 2 * np.pi / k
ax.axhspan(0, 0.3, color="#444444", alpha=0.08, lw=0)
ax.axhline(0, color="#999999", lw=0.6)
for gg, col, lab in [(0.9, "#999999", "0.9"), (1.0, "#555555", "1"), (G, "k", "1.11")]:
    ax.plot(lam, gg * Kh - 1, color=col, lw=1.2)
ax.axvline(2 * np.pi / kp, color=BLUE, lw=0.8, ls=":")
ax.set_xscale("log"); ax.set_xlim(6, 120); ax.set_ylim(-1.05, 0.3)
ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels(["10", "20", "50", "100"]); ax.minorticks_off()
ax.set_yticks([-1, -0.5, 0]); ax.set_xlabel("Wavelength (units)", labelpad=1); ax.set_ylabel("Growth rate (1/τ)", labelpad=1)
ax.text(2 * np.pi / kp * 1.06, -0.98, f"λ {2 * np.pi / kp:.1f}", color=BLUE, fontsize=FS_TXT, ha="left", va="bottom")
ax.text(115, 0.16, "grows", fontsize=FS_TXT, ha="right", va="center", color=GREY)
ax.text(115, -0.30, "decays", fontsize=FS_TXT, ha="right", va="center", color=GREY)      # right of the panel, below the zero line, clear of the curves
fig_text(68.0, 7.6, "g = 0.9", fontsize=FS_TXT, ha="left", va="bottom", color="#999999")
fig_text(81.0, 7.6, "1", fontsize=FS_TXT, ha="left", va="bottom", color="#555555")
fig_text(85.0, 7.6, "1.11", fontsize=FS_TXT, ha="left", va="bottom", color="k")
LOG.append(f"b: continuous DoG (sigma_e 3, sigma_i 6) spectrum normalised to unit peak; peak wavelength {2 * np.pi / kp:.3f} units "
           f"({2 * np.pi / kp / 6.0:.3f} sigma_i); peak growth rate g - 1 = -0.1, 0, {G - 1:.2f} per tau for g 0.9, 1, {G}")

# ------------------------------------------------------------------------------------------------ C: bias
letter(110.0, 0.5, "C", "Directional bias")
ax = fig.add_axes(box(122.0, 9.5, 36.0, 30.0))
x = np.linspace(-20, 20, 2001)
dog = lambda r: np.exp(-r ** 2 / 18.0) / (2 * np.pi * 9.0) - np.exp(-r ** 2 / 72.0) / (2 * np.pi * 36.0)
n0 = dog(np.array([0.0]))[0]
K0 = dog(x) / n0
dK = (dog(x - 0.1) - dog(x)) / n0
ax.axhline(0, color="#BBBBBB", lw=0.5)
ax.plot(x, K0, color="k", lw=1.0)
ax.plot(x, 20 * dK, color=BLUE, lw=1.3)
ax.set_xlim(-20, 20); ax.set_ylim(-0.75, 1.75); ax.set_xticks([-20, 0, 20]); ax.set_yticks([0, 1])
ax.set_xlabel("Position along δ (units)", labelpad=1); ax.set_ylabel("Coupling", labelpad=1)
ax.text(-19, 1.5, "K", fontsize=FS_TXT, ha="left", va="center")
ax.text(19, 1.5, "change\nwith δ, ×20", fontsize=FS_TXT, ha="right", va="center", color=BLUE)
LOG.append(f"c: cross-section of the DoG (3, 6) normalised to unit peak; change K(x - 0.1) - K(x) drawn x 20, max {20 * dK.max():.3f} "
           f"at x {x[np.argmax(dK)]:.2f}, min {20 * dK.min():.3f} at x {x[np.argmin(dK)]:.2f}")

# ------------------------------------------------------------------------------------------------ D: one cell
letter(0.0, 52.0, "D", "One cell as the pattern passes")
fig_text(100.0, 52.3, "activity, u", fontsize=FS_TXT, ha="left", va="top", color="k")
fig_text(122.0, 52.3, "adaptation, a", fontsize=FS_TXT, ha="left", va="top", color=VERM)
T = F.load_json("intuition_trace.json")
for i, (rec, lab) in enumerate([(T[0], "with the bias"), (T[1], "without the bias")]):
    ax = fig.add_axes(box(14.0, 62.0 + i * 19.0, 142.0, 13.0))        # 142 mm wide, so that the last tick label (3000) stays inside the 160 mm page
    fig_text(14.0, 61.0 + i * 19.0, lab, fontsize=FS_TXT, ha="left", va="bottom", color=GREY)
    t = np.array(rec["t"]); u = np.array(rec["u"]); a = np.array(rec["a"])
    sel = (t >= 2000) & (t <= 3000)
    ax.axhline(0, color="#BBBBBB", lw=0.5)
    ax.plot(t[sel], u[sel], color="k", lw=1.1)
    ax.plot(t[sel], a[sel], color=VERM, lw=1.3)
    ax.set_xlim(2000, 3000); ax.set_ylim(-0.55, 1.15); ax.set_yticks([0, 1])
    ax.set_xticks([2000, 2250, 2500, 2750, 3000])
    if i == 0:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("Time (τ)", labelpad=1)
    us = u[sel]
    LOG.append(f"d: {lab} (bias {rec['tilt']}): centre cell u over 2,000 to 3,000 tau min {us.min():.3f}, max {us.max():.3f}; "
               f"a min {a[sel].min():.3f}, max {a[sel].max():.3f} (intuition_trace.json)")

# ------------------------------------------------------------------------------------------------ E: sigmoid map
YE = 102.0
letter(0.0, YE, "E", "An ordinary sigmoid in place of the quadratic term")
M = {(r_["r0"], r_["g"]): r_ for r_ in F.load_json("open_map_sigmoid_recipe.json")}
GAINS = (1.02, 1.05, 1.1, 1.2, 1.4, 1.6)
R0S = (0.1, 0.2, 0.3, 0.4, 0.5)
TH, GAP, GX, GY = 12.2, 1.0, 34.0, YE + 9.0
crop = lambda z, h=50: z[z.shape[0] // 2 - h:z.shape[0] // 2 + h, z.shape[1] // 2 - h:z.shape[1] // 2 + h]
for i, r0 in enumerate(R0S):
    for j, gg in enumerate(GAINS):
        r_ = M[(r0, gg)]
        ax = fig.add_axes(box(GX + j * (TH + GAP), GY + i * (TH + GAP), TH, TH))
        sn = crop(np.array(r_.get("rep_snap", r_["snap"]), dtype=float))
        ax.imshow(sn, cmap="Greys_r", vmin=-1, vmax=1, interpolation="nearest")
        F.image_axis(ax)
        cnt = r_["counts"]; top = max(cnt, key=cnt.get)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(F.PC[top]); sp.set_linewidth(2.0)
        LOG.append(f"e: resting rate {r0}, loop gain {gg + 0.01:.2f} (g0 {gg}): classes over seeds 1 to 10 {cnt} (seed {r_.get('rep_seed', 1)} drawn; frame = {top}; quadratic coefficient "
                   f"{r_['beta_eff']}) (open_map_sigmoid_recipe.json)")
YT = GY + 5 * (TH + GAP)
for j, gg in enumerate(GAINS):
    fig_text(GX + j * (TH + GAP) + TH / 2, YT + 0.4, f"{gg + 0.01:.2f}", fontsize=FS_TXT, ha="center", va="top")
fig_text(GX + 3 * (TH + GAP) - GAP / 2, YT + 5.0, "Loop gain, g", fontsize=FS_LAB, ha="center", va="top")
for i, r0 in enumerate(R0S):
    fig_text(GX - 1.2, GY + i * (TH + GAP) + TH / 2, f"{r0:g}" + {0.1: " foot", 0.5: " middle"}.get(r0, ""), fontsize=FS_TXT, ha="right", va="center")
fig.text((GX - 27.0) / W_MM, 1 - (GY + 2.5 * (TH + GAP)) / H_MM, "Resting rate", fontsize=FS_LAB, rotation=90, ha="center", va="center")
LX, LY = GX + 6 * (TH + GAP) + 6.0, GY + 2.0
for lab, key in [("hexagonal lattice", "honeycomb"), ("bands", "bands"), ("other", "other")]:
    ax = fig.add_axes(box(LX, LY, 3.4, 3.4)); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor(F.PC[key]); sp.set_linewidth(2.0)
    fig_text(LX + 4.8, LY + 1.7, lab, fontsize=FS_TXT, va="center", ha="left")
    LY += 6.5
LOG.append(figscheme.fonts_line(fig))
F.save(fig, "figS8_v2", LOG)
