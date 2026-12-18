"""Figure S5, page 1: the learned attractors hold activity where it is placed.

Serves Figure S5 (supplement page S5, panels A to D; Results, "Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus", and STAR Methods, "Tests of the learned connectivity"). Activity was placed at 64 positions spread evenly over each learned attractor and the sheet was left with the learning noise
and no input (experiments/open_place.py). Drawn 160 mm wide in a 2 x 2 grid.
  A  Drift from where activity was placed (median over the 64 placements, in wavelengths) against time, with the learned connectivity W
     (solid) and its translation average W_bar (dashed), for every tested network (open_place_<tag>.json): rings (vermilion), tori learned
     with the directional bias alone (dark blue) or with adaptation and the bias (light blue), and a ring of lattices (grey).
  B  The example torus (dhex_t_s1, W): each placement's phases at 10 tau (grey) and its displacement to 1,000 tau (blue).
  C  The example ring (dband_ft_s1, W): each placement's phase (in cycles) against time.
  D  Drift at 1,000 tau against the position-specific share q (median, bar to the 90th percentile), W; the band marks the range of W_bar.
Inputs: data/records/open_place_<tag>.json.
Outputs: out/figS3_v2.png, .pdf and .log (every number drawn; the file stem is the one used when the page was drawn).
Command that produced the paper's figure: python figures/figS05a_stability.py
The page in the supplement differs from the redrawn figure in small regions (see KNOWN_ISSUES.md).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, json, glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import figstyle as F
import figscheme

LOG = ["figS3_v2.log (figures/figS05a_stability.py)"]
RING, HC, HCF, GREY = F.PC["bands"], F.PC["honeycomb"], "#56B4E9", "#7F7F7F"
W_MM, H_MM = 160.0, 172.0                                # canvas; the saved image is cropped to the drawing (about 160 mm wide)
FS_LET, FS_LAB, FS_TXT, FS_TICK = 12, 9.5, 9.5, 8.5      # panel letters; axis labels, notes, legends (one size); numeric tick labels
plt.rcParams.update({"xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.labelsize": FS_LAB, "legend.fontsize": FS_TXT,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
                     "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5})
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
AH = 53.5                                                # axes height (mm), the same for the four panels
X1, W1, X2, W2 = 19.5, 64.0, 105.0, 53.5                 # left edges and widths of the two columns (mm)
Y1 = 12.5                                                # top of the first row of axes (mm from the top); the key for A sits above it
Y2 = Y1 + AH + 15.0                                      # top of the second row
Y_KEY = Y2 + AH + 15.5                                   # top of the colour key


def box(x, y, w, h):
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def letter(x, y_axes_top, s):
    fig.text(x / W_MM, 1 - (y_axes_top - 5.0) / H_MM, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


def plain(v, pos=None):
    """plain numbers on the log axes (0.0001, 0.01, 1, 100, 1,000) instead of powers of ten, so the exponents are not set small"""
    return f"{v:,.0f}" if v >= 1000 else f"{v:g}"


axs = [fig.add_axes(box(X1, Y1, W1, AH)), fig.add_axes(box(X2, Y1, W2, AH)), fig.add_axes(box(X1, Y2, W1, AH)), fig.add_axes(box(X2, Y2, W2, AH))]
letter(0.0, Y1, "A"); letter(88.0, Y1, "B"); letter(0.0, Y2, "C"); letter(88.0, Y2, "D")


def q_of(tag):
    for cand in (F.data(f"open_test_{tag}.json"), F.data(f"open_learn_{tag}.json")):
        if os.path.exists(cand):
            e = json.load(open(cand))
            return e.get("q_inner", e.get("final_q"))
    return None


RINGS, HCW = "#F4A582", "#009E73"                                      # ring with strong adaptation; torus with weak adaptation (the recipe)


def kind_of(la, q):
    if la.get("jitter", 0):
        return None                                                     # irregular matrix: reported in the text and Table S1
    m = la.get("m", 0)
    if la.get("beta", 0) == 0:
        return ("ring, weak adaptation and bias", RING) if m < 1 else ("ring, strong adaptation and bias", RINGS)
    if q is not None and q > 0.05:
        return "ring of lattices", GREY
    if m == 0:
        return "torus, bias alone", HC
    return ("torus, weak adaptation and bias", HCW) if m < 1 else ("torus, strong adaptation and bias", HCF)


runs = []
for f in sorted(glob.glob(F.data("open_place_*.json"))):
    d = json.load(open(f))
    if d["args"].get("out", "") or d.get("keep", "all") != "all" or d.get("hscale", False):
        continue
    if d["tag"].startswith(("rband_a13", "rhex_a13")):                 # first-set recipe (tau_w 10,000; 30,000 tau): superseded by the confirmatory set
        continue
    q = q_of(d["tag"])
    k = kind_of(d["learn_args"], q)
    if k is not None:
        runs.append((d["tag"], d, q) + k)

# --- a: drift against time ---------------------------------------------------------------------------------------------------------------
ax = axs[0]
for tag, d, q, kind, col in runs:
    for which, ls in (("W", "-"), ("Wbar", "--")):
        r = d["results"].get(which)
        if r is None:
            continue
        t, m = np.array(r["times"][1:]), np.array(r["drift_median"][1:])
        ax.loglog(t, np.maximum(m, 1e-4), ls, color=col, lw=1.3 if which == "W" else 0.95, marker="o" if which == "W" else None, ms=3.4, mew=0)
        LOG.append(f"a: {tag} {which}: drift median {r['drift_median']} p90 {r['drift_p90']} at {r['times']} tau; within 0.1 wavelength at "
                   f"{r['times'][-1]:g} tau {r['frac_within_0p1']}; occupancy first {r['occupancy_first']} last {r['occupancy_last']}; Betti by "
                   f"phases first {r['betti_first_phases']} last {r['betti_last_phases']} (open_place_{tag}.json; q {q})")
ax.axhline(0.1, color="k", lw=0.9, ls=":")
# key to the line styles (including the 0.1 wavelength line): above A, to the right of its letter
fig.legend(handles=[Line2D([], [], color="k", lw=1.3, marker="o", ms=3.4, mew=0, label="learned W"),
                    Line2D([], [], color="k", lw=0.95, ls="--", label="translation average W̄"),
                    Line2D([], [], color="k", lw=0.9, ls=":", label="0.1 wavelength")],
           loc="upper left", bbox_to_anchor=(X1 / W_MM, 1 - 0.8 / H_MM), ncol=2, frameon=False, handlelength=2.6, handletextpad=0.6,
           columnspacing=1.8, labelspacing=0.3, borderaxespad=0, borderpad=0)
ax.set_xlabel("Time since placement (τ)", labelpad=2); ax.set_ylabel("Drift (wavelengths, median)", labelpad=2)
ax.set_xlim(40, 1300); ax.set_ylim(1e-4, 1.5); F.tidy(ax)
ax.xaxis.set_major_formatter(FuncFormatter(plain)); ax.yaxis.set_major_formatter(FuncFormatter(plain))

# --- b: the example torus ----------------------------------------------------------------------------------------------------------------
ax = axs[1]
EX_T = next((f for f in (F.data("open_place_L15hex_s21.json"), F.data("open_place_rhex_a13_t0.1_s1.json"), F.data("open_place_dhex_t_s1_tracks.json")) if os.path.exists(f) and "phases_all" in json.load(open(f))["results"].get("W", {})), None)
fn = EX_T or ""
if EX_T:
    r = json.load(open(fn))["results"]["W"]
    P = np.array(r["phases_all"])                                  # (times, placements, 2)
    p0, p1 = np.mod(P[0], 2 * np.pi), P[-1]
    dp = np.angle(np.exp(1j * (p1 - P[0])))
    for a0, dd in zip(p0, dp):
        ax.plot([a0[0], a0[0] + dd[0]], [a0[1], a0[1] + dd[1]], color=HCW, lw=0.9)
    ax.plot(p0[:, 0], p0[:, 1], "o", color=GREY, ms=3.2, mew=0)
    ax.plot(p0[:, 0] + dp[:, 0], p0[:, 1] + dp[:, 1], "o", color=HCW, ms=4.0, mew=0)
    ax.add_patch(plt.Rectangle((0, 0), 2 * np.pi, 2 * np.pi, fill=False, lw=0.9, ls=":", color="k"))
    LOG.append(f"b: {os.path.basename(fn)} W: displacement 10 to 1,000 tau, median {np.median(np.hypot(dp[:, 0], dp[:, 1])):.3f} rad of phase (both phases), "
               f"{len(p0)} placements")
    ax.set_xlim(-0.8, 2 * np.pi + 0.8); ax.set_ylim(-0.8, 2 * np.pi + 0.8); ax.set_aspect("equal")
    ax.set_xticks([0, np.pi, 2 * np.pi]); ax.set_xticklabels(["0", "π", "2π"]); ax.set_yticks([0, np.pi, 2 * np.pi]); ax.set_yticklabels(["0", "π", "2π"])
    ax.set_xlabel("Phase along k₁", labelpad=2); ax.set_ylabel("Phase along k₂", labelpad=2); F.tidy(ax)
else:
    F.pending(ax, "Example torus:\nphases at 10 and 1,000 τ\n(record not available)")
    LOG.append("b: open_place_dhex_t_s1_tracks.json pending")

# --- c: the example ring -----------------------------------------------------------------------------------------------------------------
ax = axs[2]
EX_R = next((f for f in (F.data("open_place_L15bandR_s22.json"), F.data("open_place_L15bandR_s21.json"), F.data("open_place_rband_a13_t0.1_s2.json"), F.data("open_place_rband_a13_t0.1_s1.json"), F.data("open_place_dband_ft_s1_tracks.json")) if os.path.exists(f) and "phases_all" in json.load(open(f))["results"].get("W", {})), None)
fn = EX_R or ""
if EX_R:
    r = json.load(open(fn))["results"]["W"]
    P = np.array(r["phases_all"])[:, :, 0]                         # (times, placements)
    t = np.array(r["times"])
    U = np.unwrap(P, axis=0) / (2 * np.pi)
    U = U - np.floor(U[0])                                          # start each in [0, 1) cycles
    for j in range(U.shape[1]):
        ax.plot(t, U[:, j], color=RING, lw=0.65)
    LOG.append(f"c: {os.path.basename(fn)} W: phase change 10 to 1,000 tau, median {np.median(np.abs(U[-1] - U[0])):.4f} cycles, max {np.abs(U[-1] - U[0]).max():.4f}")
    ax.set_xscale("log"); ax.set_xlim(9, 1100); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Time since placement (τ)", labelpad=2); ax.set_ylabel("Phase (cycles)", labelpad=2); F.tidy(ax)
    ax.xaxis.set_major_formatter(FuncFormatter(plain))
else:
    F.pending(ax, "Example ring:\nphase against time\n(record not available)")
    LOG.append("c: open_place_dband_ft_s1_tracks.json pending")

# --- d: drift against q ------------------------------------------------------------------------------------------------------------------
ax = axs[3]
wb = []
for tag, d, q, kind, col in runs:
    r = d["results"].get("W")
    if "Wbar" in d["results"]:
        wb.append(d["results"]["Wbar"]["drift_median"][-1])
    if r is None or q is None:
        continue
    m, p90 = r["drift_median"][-1], r["drift_p90"][-1]
    ax.errorbar(q, m, yerr=[[0], [max(0.0, p90 - m)]], fmt="o", color=col, ms=5.2, lw=1.0, capsize=0, mew=0)
    LOG.append(f"d: {tag}: q {q:.4g}; W drift at {r['times'][-1]:g} tau median {m}, p90 {p90}")
if wb:
    lo_b = max(min(wb), 1e-4)
    ax.axhspan(lo_b, max(wb), color=GREY, alpha=0.25, lw=0)
    # the label sits inside the band (at the right, clear of the ring point at q 5e-4), in two lines: one line would be wider than the axes
    ax.text(0.135, np.sqrt(lo_b * max(wb)), f"translation average W̄\n({min(wb):.3f} to {max(wb):.3f})", fontsize=FS_TXT, ha="right", va="center", linespacing=1.15)
    LOG.append(f"d: W_bar drift at 1,000 tau, range {min(wb)} to {max(wb)} over {len(wb)} networks")
ax.axhline(0.1, color="k", lw=0.9, ls=":")
kinds = []
for _, _, _, kind, col in runs:
    if kind not in [k for k, _ in kinds]:
        kinds.append((kind, col))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(4e-5, 0.15); ax.set_ylim(5e-4, 1.5)
ax.set_xlabel("Position-specific share q", labelpad=2); ax.set_ylabel("Drift at 1,000 τ (wavelengths)", labelpad=2); F.tidy(ax)
ax.xaxis.set_major_formatter(FuncFormatter(plain)); ax.yaxis.set_major_formatter(FuncFormatter(plain))
# colour key (the colours are also those of A): below the panels, in two columns
fig.legend(handles=[Line2D([], [], color=c, marker="o", ls="", ms=5.5, mew=0, label=k) for k, c in kinds], loc="upper left",
           bbox_to_anchor=(X1 / W_MM, 1 - Y_KEY / H_MM), ncol=2, frameon=False, handletextpad=0.3, columnspacing=2.2, labelspacing=0.4,
           borderaxespad=0, borderpad=0)
LOG.append(figscheme.fonts_line(fig))
F.save(fig, "figS3_v2", LOG)
