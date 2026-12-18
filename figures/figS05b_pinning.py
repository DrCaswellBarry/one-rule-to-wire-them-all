"""Figure S5, page 2: a learned lattice is weakly pinned at rest, and the pinning comes mainly from the rim.

Serves Figure S5 (supplement page S5, panels A to C; Results, "Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus", and STAR Methods, "Tests of the learned connectivity" and "Two-dimensional drive test"). On the open disc, a learned hexagonal lattice is weakly pinned at rest, a moving input carries it unless it
is strongly pinned, and the pinning comes mainly from the rim. Drawn 160 mm wide, in three rows (A, B, C).
  A  At rest: phase-bin occupancy of 400 settled states relative to uniform sampling against the position-specific share q, for every
     tested learned lattice on the smooth-edged disc without an anchor (open_test_<tag>.json): the directional bias alone (dark blue),
     adaptation and the bias (light blue), and rings of lattices (grey; q above 0.05); filled, one circle of the torus; open, both circles.
  B  Under drive: the weaker of the two tracking gains of a moving lattice input (open_drive2d_<tag>.json; 6,000 tau) against q; marker
     area, the share of phase bins visited.
  C  q within 1.5 wavelengths of the inner square's edge and in its core (diagnostics/diag_<tag>.json, written by experiments/diag_run.py): the
     bias alone on a 10-wavelength disc (60,000 and 30,000 tau) and on a 15-wavelength disc (30,000 tau, matched to the second).
Inputs: data/records/open_test_<tag>.json, open_drive2d_<tag>.json and diagnostics/diag_<tag>.json.
Outputs: out/figS4_v2.png, .pdf and .log (every number drawn; the file stem is the one used when the page was drawn).
Command that produced the paper's figure: python figures/figS05b_pinning.py
The page in the supplement differs from the redrawn figure in small regions (see KNOWN_ISSUES.md).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, json, glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as F
import figscheme

LOG = ["figS4_v2.log (figures/figS05b_pinning.py)"]
SKIP = ("s20hex", "L30hex", "L60hex", "rhex_a13", "L15bandR", "L15dt", "L15hexb")   # runs left out: L15dt = later time-step checks and L15hexb = the beta 0.3 and 0.6 runs, which the glob finds but which are not in the figure; weak adaptation and bias: the confirmatory set only
HC, GREY = F.PC["honeycomb"], "#7F7F7F"
HCF, HCW = "#56B4E9", "#009E73"                                     # strong adaptation; weak adaptation (the recipe)
def colour(la, q):
    if q > 0.05:
        return GREY
    m = la.get("m", 0)
    return HC if m == 0 else (HCW if m < 1 else HCF)

# ----------------------------------------------------------------------------- page-size layout: sizes in mm and pt, set here
W_MM, H_MM = 160.0, 176.0
WC = 159.0                                                      # content spans 0 to WC mm; the saved file adds 0.5 mm of padding each side (160 mm)
FS_LET, FS_HEAD, FS_LAB, FS_TXT, FS_TICK = 12, 9.5, 9.5, 9.5, 8.5   # panel letters; headings, axis labels, legends, notes (one size); numeric tick labels
MS, MEW = 6.5, 1.4                                              # marker size (pt) and edge width of the scatter markers, A and the legends
plt.rcParams.update({"xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.labelsize": FS_LAB, "axes.titlesize": FS_TXT,
                     "legend.fontsize": FS_TXT, "font.size": FS_TXT, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.width": 0.5,
                     "xtick.minor.size": 1.5, "legend.labelspacing": 0.4})
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))


def box(x, y, w, h):
    """Axes rectangle from millimetres (x from the left, y from the top of the canvas)."""
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def letter(x, y, s):
    fig.text(x / W_MM, 1 - y / H_MM, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


X0 = 17.0                                                       # left edge of the axes (room for a two-line y label and the tick labels)
YLAB_R = 8.7                                                    # right edge of the two-line y labels, mm from the left: the three labels line up


def ylabel_at(ax, w_mm):
    ax.yaxis.set_label_coords((YLAB_R - X0) / w_mm, 0.5)


def q_of(tag):
    for cand in (F.data(f"open_test_{tag}.json"), F.data(f"open_learn_{tag}.json")):
        if os.path.exists(cand):
            e = json.load(open(cand))
            return e.get("q_inner", e.get("final_q"))
    return None


# --- a: at rest ------------------------------------------------------------------------------------------------------------------------
YA, HA = 0.0, 44.0
letter(0.0, YA, "A")
ax = fig.add_axes(box(X0, YA + 2.0, WC - X0, HA))
CB = []
for f in sorted(glob.glob(F.data("open_test_*.json"))):
    tag = os.path.basename(f)[len("open_test_"):-len(".json")]
    if tag.startswith(SKIP):
        continue
    d = json.load(open(f))
    la = d.get("learn_args", {})
    if "W_settle" not in d or la.get("beta", 0) == 0 or d.get("args", {}).get("starts") != 400 or la.get("geom") != "disc" or la.get("six", 0) or la.get("jitter", 0):
        continue
    q, cw, cb = d["q_inner"], d["W_settle"]["coverage_ratio"], d["Wbar_settle"]["coverage_ratio"]
    CB.append(cb)
    b1 = d["W_settle"]["betti_phase"][1]
    col = colour(la, q)
    ax.semilogx(q, cw, "o", color=col, ms=MS, mfc=(col if b1 <= 1 else "white"), mew=MEW)
    LOG.append(f"a: {tag}: q {q:.4g}, occupancy W {cw}, W_bar {cb}, Betti by phases {d['W_settle']['betti_phase']} (open_test_{tag}.json)")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
r2 = lambda v: str(__import__("decimal").Decimal(str(v)).quantize(__import__("decimal").Decimal("0.01"), rounding="ROUND_HALF_UP"))
ax.text(7e-4, 1.035, f"translation average W̄ ({r2(min(CB))} to {r2(max(CB))})" if CB else "translation average W̄", fontsize=FS_TXT)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=HCW, ms=MS, label="weak adaptation and bias"), Line2D([], [], marker="o", ls="", color=HC, ms=MS, label="bias alone"), Line2D([], [], marker="o", ls="", color=HCF, ms=MS, label="strong adaptation and bias"),
                   Line2D([], [], marker="o", ls="", color=GREY, ms=MS, label="ring of lattices"), Line2D([], [], marker="o", ls="", color="k", mfc="white", ms=MS, mew=MEW, label="open: both circles")],
          loc="center right", bbox_to_anchor=(1.0, 0.57), fontsize=FS_TXT, frameon=False)
ax.set_xlabel("Position-specific share q", labelpad=2); ax.set_ylabel("Phase occupancy at rest\n(of uniform)"); ylabel_at(ax, WC - X0)
ax.set_xlim(5e-4, 0.6); ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); F.tidy(ax)
ax.xaxis.set_major_formatter(figscheme.PLAIN)

# --- b: under drive --------------------------------------------------------------------------------------------------------------------
YB, HB = YA + 2.0 + HA + 12.5, 46.0
letter(0.0, YB, "B")
ax = fig.add_axes(box(X0, YB + 2.0, WC - X0, HB))
for f in sorted(glob.glob(F.data("open_drive2d_*.json"))):
    tag = os.path.basename(f)[len("open_drive2d_"):-len(".json")]
    if tag.startswith(SKIP):
        continue
    d = json.load(open(f))
    if "W" not in d.get("results", {}) or d["learn_args"].get("geom") != "disc" or d["learn_args"].get("six", 0) or d["learn_args"].get("jitter", 0):
        continue
    if float(d.get("args", {}).get("T", 2000.0)) != 6000.0:              # only drives of the pre-specified length
        continue
    q = q_of(tag)
    if q is None:
        continue
    r = d["results"]["W"]
    g1, g2 = np.median(r["tracking_gain_k1"]), np.median(r["tracking_gain_k2"])
    col = colour(d["learn_args"], q)
    cov = min(1.0, r["phase_bins_visited"] / r["template_bins_visited"]) if r.get("template_bins_visited") else r["phase_bins_visited"]
    ax.semilogx(q, min(g1, g2), "o", color=col, ms=3.5 + 7.5 * cov, alpha=0.85, mew=0)
    LOG.append(f"b: {tag}: q {q:.4g}, tracking k1 {g1:.3f}, k2 {g2:.3f}, bins {r['phase_bins_visited']}, Betti {r['betti_phases']} "
               f"(W_bar {np.median(d['results']['Wbar']['tracking_gain_k1']):.3f}/{np.median(d['results']['Wbar']['tracking_gain_k2']):.3f}) (open_drive2d_{tag}.json)")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.axvline(0.006, color="k", lw=0.8, ls="--")
ax.text(0.0066, -0.2, "q = 0.006", fontsize=FS_TXT)
ax.text(0.0066, 1.055, "translation average W̄", fontsize=FS_TXT)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=HC, ms=3.5 + 7.5 * v, mew=0, label=f"{int(100 * v)}% of the input's phases")
                   for v in (0.2, 0.6, 1.0)], loc="center right", bbox_to_anchor=(1.0, 0.71), fontsize=FS_TXT, frameon=False, labelspacing=0.55)
ax.set_xlabel("Position-specific share q", labelpad=2); ax.set_ylabel("Tracking gain under drive\n(weaker axis)"); ylabel_at(ax, WC - X0)
ax.set_xlim(5e-4, 0.6); ax.set_ylim(-0.25, 1.15); ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0]); F.tidy(ax)
ax.xaxis.set_major_formatter(figscheme.PLAIN)

# --- c: where the imprint sits ---------------------------------------------------------------------------------------------------------
YC, HGT_C = YB + 2.0 + HB + 12.5, 44.0
letter(0.0, YC, "C")
WCX = WC - X0                                                   # width of the bar axes
ax = fig.add_axes(box(X0, YC + 2.0, WCX, HGT_C))
runs = [("dhex_t_s1", "10λ disc,\n60,000 τ"), ("dscan_t_i15", "10λ disc,\n30,000 τ"), ("dhex_tbig_i15", "15λ disc,\n30,000 τ")]
x = np.arange(len(runs))
for i, (tag, lab) in enumerate(runs):
    fn = paths.rec("diagnostics", f"diag_{tag}.json")
    if not os.path.exists(fn):
        LOG.append(f"c: diag_{tag}.json pending"); continue
    dg = json.load(open(fn))
    qb, qc = dg["q_region"]["inner border 1.5 wavelengths"], dg["q_region"]["inner core"]
    ax.bar(i - 0.18, qb * 1e3, 0.34, color=HC, alpha=0.45, label="outer 1.5λ of the analysed interior" if i == 0 else None)
    ax.bar(i + 0.18, qc * 1e3, 0.34, color=HC, label="core" if i == 0 else None)
    LOG.append(f"c: {tag}: q border {qb}, core {qc}; imprint shares {dg['imprint_shares']} (diagnostics/diag_{tag}.json)")
ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in runs], fontsize=FS_TXT)
ax.set_ylabel("Position-specific share q\n(× 10⁻³)"); ylabel_at(ax, WCX); F.tidy(ax)
ax.legend(fontsize=FS_TXT, frameon=False, loc="upper right", borderaxespad=0.2)
LOG.append(figscheme.fonts_line(fig))
F.save(fig, "figS4_v2", LOG)
