"""Figure S6, page 4 (panels N and O): the feedback test, with the direction of propagation measured by the unwhitened cross-correlation.

Serves Figure S6 (supplement page S6, panels N and O; STAR Methods, "Feedback during learning"). Panel B (S6O) reads the angle between the
direction of propagation and the nearest line of symmetry from fb_travel_xcorr.json (written by analysis/fb_travel_xcorr.py: the peak of the
UNWHITENED cross-correlation of interior snapshots 50 tau apart, mean over the 20 pairs before each checkpoint), instead of the whitened
phase correlation logged by open_learn.py, which is unreliable on states that carry static structure. Checkpoints at which the lattice no
longer moved (speed below 0.005 units per tau; L15hexfb_s23 from 50,000 tau) are left out of B, because a direction is then undefined.
Panel A (q against time) is read from the learning records. Letters are drawn as N and O.
Inputs: data/records/fb_travel_xcorr.json and open_learn_L15hexfb_s*.json.
Outputs: out/figS14_v3.png, .pdf and .log (the file stem is the one used when the page was drawn).
Command that produced the paper's figure: python figures/figS06d_feedback.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json
os.environ["LETTER_MAP"] = "A=N,B=O"; os.environ.pop("SAVE_AS", None)
import numpy as np
import matplotlib.pyplot as plt
import figstyle as F
import figscheme
from matplotlib.ticker import NullFormatter

FS_LET, FS, FS_TICK = 12, 9.5, 8.5
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
LOG = ["figS14_v3.log (figures/figS06d_feedback.py: B measured by the unwhitened cross-correlation, fb_travel_xcorr.json)"]
SEEDS = (21, 22, 23)
XC = json.load(open(paths.rec("fb_travel_xcorr.json")))
MOVING = 0.005


def q_series(tag):
    c = json.load(open(paths.rec(f"open_learn_{tag}.json")))["checkpoints"]
    return np.array([[r["t"], r["q"]] for r in c])


def travel_series(tag):
    rows = [r for r in XC[tag] if r["speed_xcorr"] > MOVING]
    dropped = [r["t"] for r in XC[tag] if r["speed_xcorr"] <= MOVING]
    return np.array([[r["t"], r["dev_xcorr"], r["speed_xcorr"]] for r in rows]), dropped


H_MM = 64.0
fig = plt.figure(figsize=(F.mm(160), F.mm(H_MM)))
mmy = lambda y_from_bottom: y_from_bottom / H_MM
axA = fig.add_axes([0.08, mmy(19.0), 0.38, mmy(39.6)]); axB = fig.add_axes([0.6, mmy(19.0), 0.38, mmy(39.6)])
fig.text(0.005, 0.985, "A", fontsize=FS_LET, fontweight="bold", va="top"); fig.text(0.525, 0.985, "B", fontsize=FS_LET, fontweight="bold", va="top")
for s in SEEDS:
    for tag, col, lab in ((f"L15hex_s{s}", "#0072B2", "learned synapses silent"), (f"L15hexfb_s{s}", "#D55E00", "learned synapses drive a tenth of the input")):
        qa = q_series(tag); tr, dropped = travel_series(tag)
        axA.semilogy(qa[:, 0] / 1000, qa[:, 1], "o-", color=col, ms=2.5, lw=1.0, label=lab if s == SEEDS[0] else None)
        axB.plot(tr[:, 0] / 1000, tr[:, 1], "o-", color=col, ms=2.5, lw=1.0)
        LOG.append(f"{tag}: final q {qa[-1, 1]:.3g}; propagation from the nearest line {tr[:, 1].min():.2f} to {tr[:, 1].max():.2f} deg (median "
                   f"{np.median(tr[:, 1]):.2f}) at {tr[:, 2].min():.4f} to {tr[:, 2].max():.4f} units per tau"
                   + (f"; no propagation (speed <= {MOVING}) at t = {dropped}, left out" if dropped else ""))
axA.set_xlabel("Time (thousands of τ)"); axA.set_ylabel("Position-specific share q")
hh, ll = axA.get_legend_handles_labels()
fig.legend(hh, ll, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, handlelength=1.8, columnspacing=2.5, borderaxespad=0.2, fontsize=FS)
axB.set_xlabel("Time (thousands of τ)"); axB.set_ylabel("Propagation from\nthe nearest line (°)"); axB.set_ylim(0, 30)
for ax in (axA, axB):
    F.tidy(ax); ax.set_xlim(0, 61)
axA.yaxis.set_major_formatter(figscheme.PLAIN); axA.yaxis.set_minor_formatter(NullFormatter())
LOG.append(figscheme.fonts_line(fig))
F.save(fig, "figS14_v3", LOG)
