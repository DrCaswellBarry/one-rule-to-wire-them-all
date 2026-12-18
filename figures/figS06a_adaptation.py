"""Figure S6, page 1 (panels A to D): adaptation turns a propagating lattice, and the directional bias alone does not.

Serves Figure S6 (supplement page S6; Results, "Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus", and STAR Methods, "Adaptation and lattice orientation"). On the open disc, adaptation slowly turns a propagating hexagonal lattice towards an orientation with a row of bumps
along the bias and pulls its propagation towards a wavevector, whereas a directional bias alone leaves the orientation where it began.
Drawn 160 mm wide in a 2 x 2 grid. Panel A uses stronger adaptation (m 2, bias 0.05) than the paper's recipe (m 0.5, bias 0.1), as its heading says.
  A  Adaptation (m 2) and a bias (0.05 units at 13 deg): lattice orientation relative to the bias for lattices started at 0 to 25 deg
     from it (lines: open_rotation_probe_disc.json, every 500 tau for 20,000 tau; circles: the set-angle learning runs
     open_learn_dscan_ft_i<angle>.json, every 5,000 tau for 60,000 tau, where present).
  B  The bias alone (0.1 units at 13 deg, no adaptation): orientation relative to the bias for lattices started at 0 to 30 deg from it
     during learning (open_learn_dscan_t_i<angle>.json, every 5,000 tau for 30,000 tau) and four lattices formed from noise (grey
     dashed; open_learn_dhex_t_s<seed>.json, 60,000 tau).
  C  Adaptation and the bias: the direction of propagation against the direction of the bias, both measured from the nearest wavevector
     (median over the second half of the probe, open_rotation_probe_disc.json); points below the diagonal were pulled towards the
     wavevector. Squares: weak adaptation (m 0.5) with the bias of 0.1 units, lattices started 10 and 20 deg from it
     (open_recipe_probe_m0.5.json, 20,000 tau).
  D  The one recipe (weak adaptation m 0.5, bias 0.1 units): change in orientation of the 20 lattices formed from noise during learning
     (open_learn_L15hex_s<seed>.json, the confirmatory set, every 5,000 tau from 5,000 to 60,000 tau).
Inputs: the records named above in data/records/.
Outputs: out/figS5_v2.png, .pdf and .log (every number drawn; the file stem is the one used when the page was drawn).
Command that produced the paper's figure: python figures/figS06a_adaptation.py
The page in the supplement differs from the redrawn figure in small regions (see KNOWN_ISSUES.md).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json, glob, os
import numpy as np
import matplotlib.pyplot as plt
import figstyle as F
import figscheme

LOG = ["figS5_v2.log (figures/figS06a_adaptation.py)"]

# ----------------------------------------------------------------------------- page-size layout: sizes in mm and pt, set here
W_MM, H_MM = 160.0, 152.0
WC = 159.0                                                      # content spans 0 to WC mm; the saved file adds 0.5 mm of padding each side (160 mm)
FS_LET, FS_HEAD, FS_LAB, FS_TXT, FS_TICK = 12, 9.5, 9.5, 9.5, 8.5   # panel letters; headings, axis labels, legends, notes (one size); numeric tick labels
LW, MS, MEW = 1.3, 3.8, 1.0                                     # line width, marker size and marker edge width of the curves (pt)
plt.rcParams.update({"xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.labelsize": FS_LAB, "axes.titlesize": FS_HEAD,
                     "legend.fontsize": FS_TXT, "font.size": FS_TXT, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))


def box(x, y, w, h):
    """Axes rectangle from millimetres (x from the left, y from the top of the canvas)."""
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def head(x, y, let, title):
    """Panel letter (12 pt bold) and heading (9.5 pt) on one baseline, 4 mm below the top of the panel."""
    fig.text(x / W_MM, 1 - (y + 4.0) / H_MM, let, fontsize=FS_LET, fontweight="bold", va="baseline", ha="left")
    fig.text((x + 5.5) / W_MM, 1 - (y + 4.0) / H_MM, title, fontsize=FS_HEAD, va="baseline", ha="left")


X1, W1, XL2 = 15.5, 62.0, 81.5                                  # column 1: axes left and width; column 2: left edge of the letters
X2, W2 = 92.0, WC - 92.0                                        # column 2: axes left and width
YR1, H1 = 0.0, 50.0                                             # row 1: top and axes height
YR2, S = 70.0, 58.0                                             # row 2: top and axes height (C is square)
YLAB_R = 8.7                                                    # right edge of the y labels in column 1, mm from the left


def ylabel_at(ax, x_mm, ax_left_mm, ax_w_mm):
    ax.yaxis.set_label_coords((x_mm - ax_left_mm) / ax_w_mm, 0.5)


axs = [fig.add_axes(box(X1, YR1 + 7.0, W1, H1)), fig.add_axes(box(X2, YR1 + 7.0, W2, H1)),
       fig.add_axes(box(X1, YR2 + 7.0, S, S)), fig.add_axes(box(X2, YR2 + 7.0, W2, S))]
cols = plt.cm.viridis(np.linspace(0, 0.9, 7))
fold30 = lambda x: (np.asarray(x) + 30) % 60 - 30
d = F.load_json("open_rotation_probe_disc.json")
pull = []
for i, (rel, recs) in enumerate(zip(d["start_relative"], d["records"])):
    t = np.array([r["t"] for r in recs]) / 1000
    o_abs = np.array([r["orientation"] for r in recs])
    o = fold30(np.degrees(np.unwrap(np.radians(o_abs) * 6) / 6) - 13.0)
    dv = np.array([r["dev"] for r in recs])
    axs[0].plot(t, o, color=cols[i], lw=LW, label=f"start {rel:g}°")
    h = len(recs) // 2
    bias_k = np.abs(fold30(13.0 - o_abs[h:])); trav_k = np.abs(fold30(np.array([r["travel"] for r in recs])[h:] - o_abs[h:]))
    pull.append((rel, float(np.median(bias_k)), float(np.median(trav_k)), cols[i]))
    LOG.append(f"A: adaptation and bias, start {rel} deg: orientation relative to the bias {o[0]:.1f} -> {o[-1]:.1f}; propagation to the nearest line median "
               f"{np.median(dv):.1f}, last {dv[-1]:.1f} deg (open_rotation_probe_disc.json)")
for i, a in enumerate((0, 5, 10, 15, 20, 25)):
    f = F.data(f"open_learn_dscan_ft_i{a}.json")
    if not os.path.exists(f):
        continue
    r = json.load(open(f)); ck = r["checkpoints"]
    t = np.array([c["t"] for c in ck]) / 1000
    o = fold30(np.array([c["orientation"] for c in ck]) - 13.0)
    axs[0].plot(t, o, "o", color=cols[i], ms=MS, mfc="white", mew=MEW)
    LOG.append(f"A: learning run with adaptation and bias, start {a} deg: orientation relative to the bias {[round(float(x), 1) for x in o]} at {t.tolist()} "
               f"thousand tau; q {[round(c['q'], 4) for c in ck]} ({os.path.basename(f)})")
head(0.0, YR1, "A", "Strong adaptation (m = 2) and the bias")
axs[0].set_ylim(-2, 40); axs[0].set_yticks([0, 5, 10, 15, 20, 25, 30])
axs[0].legend(frameon=False, ncol=3, loc="upper left", handlelength=1.0, handletextpad=0.5, columnspacing=0.9, labelspacing=0.3, borderaxespad=0.2)
runs = sorted(glob.glob(F.data("open_learn_dscan_t_i*.json")), key=lambda f: float(json.load(open(f))["args"]["init_angle"]))
for i, f in enumerate(runs):
    r = json.load(open(f)); ck = r["checkpoints"]; al = r["args"]["init_angle"]
    t = np.array([c["t"] for c in ck]) / 1000
    o = fold30(np.array([c["orientation"] for c in ck]) - 13.0)
    dv = np.array([c["dev_to_line"] for c in ck])
    axs[1].plot(t, o, "o-", color=cols[i], ms=MS, lw=LW, label=f"start {al:g}°")
    LOG.append(f"B: bias alone, started {al} deg: orientation relative to the bias {o[0]:.1f} -> {o[-1]:.1f}; propagation to the nearest line {dv.tolist()} "
               f"({os.path.basename(f)})")
for f in sorted(glob.glob(F.data("open_learn_dhex_t_s*.json"))):
    r = json.load(open(f)); ck = r["checkpoints"]
    t = np.array([c["t"] for c in ck]) / 1000
    o = fold30(np.array([c["orientation"] for c in ck]) - 13.0)
    axs[1].plot(t, o, "--", color="#999999", lw=1.1)
    LOG.append(f"B: bias alone, formed from noise ({os.path.basename(f)}): orientation relative to the bias {o[0]:.1f} -> {o[-1]:.1f}; propagation to "
               f"the nearest line {[c['dev_to_line'] for c in ck]}")
head(XL2, YR1, "B", "The bias alone")
axs[1].set_ylim(-12, 50); axs[1].set_yticks([-10, 0, 10, 20, 30, 40])
axs[1].legend(frameon=False, ncol=3, loc="upper left", handlelength=1.0, handletextpad=0.5, columnspacing=0.9, labelspacing=0.3, borderaxespad=0.2)
axs[0].set_ylabel("Lattice orientation\nrelative to the bias (°)"); ylabel_at(axs[0], YLAB_R, X1, W1)
for k in range(2):
    axs[k].set_xlabel("Time (thousands of τ)", labelpad=2)
ax = axs[2]
ax.plot([0, 30], [0, 30], color="#BBBBBB", lw=0.9, ls=":")
for rel, b, tr, c in pull:
    ax.plot(b, tr, "o", color=c, ms=6.0, clip_on=False)
    LOG.append(f"C: start {rel} deg: bias {b:.1f} deg from the nearest wavevector, propagation {tr:.1f} deg (median, second half; pulled {b - tr:.1f} deg)")
pr = F.load_json("open_recipe_probe_m0.5.json") if os.path.exists(F.data("open_recipe_probe_m0.5.json")) else None
if pr:
    for s_ in pr["summary"]:
        if s_.get("kind") == "honeycomb" and abs(s_["tilt"] - 0.1) < 1e-9:
            ax.plot(s_["bias_from_wavevector"], s_["travel_from_wavevector"], "s", mfc="none", mec="k", ms=6.0, mew=1.1, clip_on=False)
            LOG.append(f"C: weak adaptation (m 0.5) and bias 0.1, start {s_['start']} deg: bias {s_['bias_from_wavevector']} and propagation "
                       f"{s_['travel_from_wavevector']} deg from the nearest wavevector; turned {s_['turned_deg']} deg in 20,000 tau (open_recipe_probe_m0.5.json)")
    ax.plot([], [], "s", mfc="none", mec="k", ms=6.0, mew=1.1, label="weak adaptation")
    ax.plot([], [], "o", color="#555555", ms=6.0, label="strong adaptation")
    ax.legend(frameon=False, loc="upper left", handlelength=1.0, handletextpad=0.5, borderaxespad=0.2)
ax.set_xlim(0, 30); ax.set_ylim(0, 30); ax.set_aspect("equal")
ax.set_xlabel("Bias from the wavevector (°)", labelpad=2); ax.set_ylabel("Propagation from the wavevector (°)"); ylabel_at(ax, YLAB_R, X1, S)
head(0.0, YR2, "C", "Propagation against the bias")
ax = axs[3]                                                     # D: the one recipe, 20 lattices from noise
n_d = 0
for f in sorted(glob.glob(F.data("open_learn_L15hex_s*.json"))):
    r = json.load(open(f)); ck = r["checkpoints"]
    t = np.array([c["t"] for c in ck]) / 1000
    o = np.array([c["orientation"] for c in ck]); o = np.degrees(np.unwrap(np.radians(o) * 6) / 6)
    ax.plot(t, o - o[0], "-", color="#0072B2", lw=1.0, alpha=0.8); n_d += 1
    LOG.append(f"D: weak adaptation (m 0.5) and bias 0.1, {os.path.basename(f)}: orientation {o[0]:.2f} -> {o[-1]:.2f} deg (change {o[-1] - o[0]:+.2f}) "
               f"from {t[0]:g} to {t[-1]:g} thousand tau")
ax.axhline(0, color="#BBBBBB", lw=0.8, ls=":")
ax.set_ylim(-3, 3); ax.set_xlabel("Time (thousands of τ)", labelpad=2); ax.set_ylabel("Change in orientation (°)", labelpad=2)
head(XL2, YR2, "D", f"Weak adaptation (m = 0.5) and the bias")
for k in range(4):
    F.tidy(axs[k])
LOG.append(figscheme.fonts_line(fig))
F.save(fig, "figS5_v2", LOG)
