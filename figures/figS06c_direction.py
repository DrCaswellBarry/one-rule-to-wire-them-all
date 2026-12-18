"""Figure S6, page 3: wave directions as variable as those of retinal waves.

Serves Figure S6 (supplement page S6; Results, "Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus", and STAR Methods, "Variable direction of propagation").
With the directional bias alone (0.1 units, no adaptation; tau_w 10,000 tau; 30,000 tau; seeds 1 and 2), the bias's direction was fixed
(R 1) or redrawn from a von Mises distribution about 13 deg with mean resultant length R 0.8 or 0.4 every 500 tau, or R 0.4 every 2,000
tau (experiments/open_learn.py --dir_Rs). Panels:
  A  Lattices started 15 deg from the mean direction (open_learn_ddir_t_seed1_*.json and open_learn_ddir_t_seed2_*.json; the fixed-direction
     control for seed 1 is the angle-scan network at 15 deg, open_learn_dscan_t_i15.json, same settings): q against time.
  B  Bands from noise (open_learn_dbdir_t_*.json; R 1 and 0.8 every 500 tau, R 0.4 every 2,000 tau): q against time.
  C  The lattices under a moving lattice input (open_drive2d_ddir_t_*.json): share of phase bins visited (bars) and the weaker tracking
     gain (diamonds).
  D  The directions drawn for R 0.4 every 500 tau (lattice, seed 1), with the lattice's lines every 30 deg.
Drawn 160 mm wide, A and B side by side with C and D each across the full width.
Inputs: the records named above in data/records/.
Outputs: out/figS7_v2.png, .pdf and .log (the file stem is the one used when the page was drawn).
Command that produced the paper's figure: python figures/figS06c_direction.py
The page in the supplement differs from the redrawn figure in small regions (see KNOWN_ISSUES.md).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json, glob, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import figstyle as F
import figscheme

LOG = ["figS7_v2.log (figures/figS06c_direction.py)"]
cols = {(1.0, 500.0): "k", (0.8, 500.0): "#0072B2", (0.4, 500.0): "#D55E00", (0.4, 2000.0): "#CC79A7"}

# ---- page-size layout (set here, not in figstyle.py): 160 mm wide, text 9.5 to 12 pt as in Figure 1
W_MM, H_MM = 160.0, 194.0
FS_LET, FS_HEAD, FS_LAB, FS_TXT, FS_TICK = 12, 9.5, 9.5, 9.5, 8.5    # panel letters; headings, axis labels, legends, notes (one size); numeric tick labels
LW, MS = 1.3, 4.6                                                  # data lines and markers
plt.rcParams.update({"font.family": ["Helvetica", "DejaVu Sans"],  # DejaVu Sans only supplies glyphs Helvetica lacks (the diamond)
                     "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.labelsize": FS_LAB, "axes.titlesize": FS_HEAD,
                     "legend.fontsize": FS_TXT, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                     "xtick.minor.width": 0.5, "ytick.minor.width": 0.5})
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))


def box(x, y, w, h):
    """Axes rectangle from millimetres measured from the top-left corner of the canvas."""
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def letter(x, y, s):
    fig.text(x / W_MM, 1 - y / H_MM, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


def lab(R, E):
    return "fixed direction" if R >= 1 else f"R = {R:g}, every {E:,.0f} τ"


def load(pattern):
    out = []
    for f in sorted(glob.glob(F.data(pattern))):
        d = json.load(open(f)); a = d["args"]
        out.append((a["dir_R"], a["dir_every"], a["seed"], d, os.path.basename(f)))
    fx = F.data("open_learn_dscan_t_i15.json")
    if pattern.startswith("open_learn_ddir_t") and os.path.exists(fx) and not any(r[0] >= 1 and r[2] == 1 for r in out):
        d = json.load(open(fx))                                       # fixed-direction control for seed 1: the 15 deg scan network
        out.append((1.0, 500.0, d["args"]["seed"], d, os.path.basename(fx)))
    out.sort(key=lambda r: (-r[0], r[1], r[2]))
    return out


# ------------------------------------------------------------------------------- A and B: q against time (side by side)
AW, AH, AY = 60.0, 56.0, 11.0                                         # axes width, height and top (mm); the title sits above
AX = (16.5, 99.5)                                                     # left edges of A and B
YLIM = ((1.0e-3, 0.9), (4.0e-3, 0.7))                                # headroom above the data for the legend
for k, (pattern, title) in enumerate((("open_learn_ddir_t_*.json", "Hexagonal lattice"), ("open_learn_dbdir_t_*.json", "Bands"))):
    ax = fig.add_axes(box(AX[k], AY, AW, AH)); seen = set()
    runs = load(pattern)
    for R, E, sd, d, fn in runs:
        t = [c["t"] / 1000 for c in d["checkpoints"]]; q = [c["q"] for c in d["checkpoints"]]
        key = (R, E)
        ax.semilogy(t, q, "o-" if sd == 1 else "s--", color=cols.get(key, "#7F7F7F"), ms=MS, lw=LW, label=lab(R, E) if key not in seen else None)
        seen.add(key)
        LOG.append(f"{'AB'[k]}: {fn}: q {[round(x, 5) for x in q]} at {t} thousand tau; final {d['final_q']:.5f}")
    if not runs:
        F.pending(ax, f"{title}\npending")
    ax.set_title(title, fontsize=FS_HEAD, pad=3); ax.set_xlabel("Time (thousands of τ)", labelpad=2); F.tidy(ax)
    ax.set_ylim(*YLIM[k]); ax.set_xlim(2.0, 33.0); ax.set_xticks([10, 20, 30])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())   # 0.001, 0.01, 0.1: no small superscripts
    if k == 0:
        ax.set_ylabel("Position-specific share q", labelpad=2)
    ax.legend(fontsize=FS_TXT, frameon=False, loc="upper right", handlelength=1.8, borderaxespad=0.2)
    letter((0.0, 83.0)[k], 0.5, "AB"[k])

# ------------------------------------------------------------------------------- C: the lattices under a moving lattice input
CX, CW = 17.5, 142.0                                                  # left edge and width (mm) of the full-width panels C and D
CY, CH = 88.0, 38.0
ax = fig.add_axes(box(CX, CY, CW, CH))
rows = []
for R, E, sd, d, fn in load("open_learn_ddir_t_*.json"):
    tag = fn[len("open_learn_"):-len(".json")]
    dv = F.data(f"open_drive2d_{tag}.json")
    if os.path.exists(dv):
        r = json.load(open(dv))["results"]["W"]
        g = min(np.median(r["tracking_gain_k1"]), np.median(r["tracking_gain_k2"]))
        rows.append((f"{'fixed' if R >= 1 else f'R {R:g}/{E/1000:g}k'}\ns{sd}", r["phase_bins_visited"], g, cols.get((R, E), "#7F7F7F")))
        LOG.append(f"C: {tag}: bins {r['phase_bins_visited']}, tracking k1 {np.median(r['tracking_gain_k1']):.3f}, k2 {np.median(r['tracking_gain_k2']):.3f}, "
                   f"Betti {r['betti_phases']} (open_drive2d_{tag}.json)")
if rows:
    x = np.arange(len(rows))
    ax.bar(x, [r[1] for r in rows], 0.6, color=[r[3] for r in rows], alpha=0.5)
    ax.plot(x, [r[2] for r in rows], "D", color="k", ms=MS + 1.4)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=FS_TXT); ax.set_ylim(-0.2, 1.1); ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylabel("Phase bins visited (bars);\nweaker tracking gain (◆)", labelpad=4)
else:
    F.pending(ax, "drives\npending")
F.tidy(ax); letter(0.0, CY - 5.2, "C")

# ------------------------------------------------------------------------------- D: the directions drawn for R 0.4 every 500 tau
DY, DH = CY + CH + 19.0, 36.0
ax = fig.add_axes(box(CX, DY, CW, DH))
for R, E, sd, d, fn in load("open_learn_ddir_t_*.json"):
    if abs(R - 0.4) < 1e-9 and E == 500.0 and sd == 1:
        h = np.array(d["args"]["dir_history"])
        ax.step(h[:, 0] / 1000, ((h[:, 1] + 180) % 360) - 180, where="post", color=cols[(R, E)], lw=LW)
        LOG.append(f"D: {fn}: {len(h)} directions drawn; resultant length {abs(np.mean(np.exp(1j * np.radians(h[:, 1])))):.2f}")
for line in range(-180, 181, 30):
    ax.axhline(line - 2, color="#BBBBBB", lw=0.6, zorder=0)              # the lattice (first wavevector at 13 + 15 = 28 deg) has lines at 28 + 30 n
ax.set_ylim(-180, 180); ax.set_yticks(range(-180, 181, 90)); ax.set_xlabel("Time (thousands of τ)", labelpad=2)
ax.set_ylabel("Direction of the bias (°)", labelpad=2); F.tidy(ax); letter(0.0, DY - 5.2, "D")
LOG.append(figscheme.fonts_line(fig))
F.save(fig, "figS7_v2", LOG)
