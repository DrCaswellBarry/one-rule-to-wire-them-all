"""Canvas and helpers for the page-size drawing of Figure S9A and S9B (supplement page S9).

Serves Figure S9 (STAR Methods, "Forward models of published data"). This module is not run on its own: figS09a_gu_heys.py reads
this file and executes everything above the line "(1) the whole figure" to get the Canvas class (a 160 mm wide figure that holds named rows
of panels one under the other, with positions given in millimetres), read_rows, save_page and the shared style constants. The drawing of
the earlier version of Figure 4 that followed in the working copy is not part of the deposit.
Inputs: micromap_model.json (data/records/) and the digitised curves in data/published/.
Outputs: none by itself (save_page writes <stem>.png at 300 dpi, <stem>.pdf and <stem>.log to out/).
Command: none; see figS09a_gu_heys.py.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
# (the imports below are also used by figS09a_gu_heys.py, which executes this file)
import os
import json
import csv
import numpy as np
from scipy.special import j0
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import figstyle as F
from figstyle import C

LOG = []
mod = F.load_json("micromap_model.json")
MC = F.load_json("fig4_model_curves.json")                 # read by the panels of figS09a_gu_heys.py
GUF = F.load_json("gu_forward.json")
A1 = GUF["fit_A"]["primary"]

# ------------------------------------------------------------------------------------------------ page-size layout
W_MM = 160.0
FS_LET, FS_HEAD, FS_LAB, FS_TXT = 12, 10.5, 10, 9.5           # panel letters, headings, axis labels, ticks / legends / notes
LW, LW2, MS = 1.5, 1.0, 4.4                                   # main line width, thin line width, marker size (pt)
plt.rcParams.update({"xtick.labelsize": FS_TXT, "ytick.labelsize": FS_TXT, "axes.labelsize": FS_LAB, "legend.fontsize": FS_TXT,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
                     "axes.labelpad": 2.0, "legend.handlelength": 1.6, "legend.labelspacing": 0.25})

GAP = 3.0


class Canvas:
    """A figure W_MM wide that holds the given rows of panels (name, height in mm) one under the other, GAP apart. Boxes and text positions are
    given in mm, x from the left and y from the top of the canvas, so a row keeps the same mm position on every canvas that starts with it."""

    def __init__(self, rows):
        self.YR, y = {}, 0.0
        for name, h in rows:
            self.YR[name] = y
            y += h + GAP
        self.H_MM = y - GAP
        self.fig = plt.figure(figsize=(F.mm(W_MM), F.mm(self.H_MM)))

    def box(self, x, y, w, h):
        """[left, bottom, width, height] in figure fractions from a box given in mm (x from the left, y from the top)."""
        return [x / W_MM, 1 - (y + h) / self.H_MM, w / W_MM, h / self.H_MM]

    def ftext(self, x, y, s, **kw):
        self.fig.text(x / W_MM, 1 - y / self.H_MM, s, **kw)

    def letter(self, x, y, s):
        self.ftext(x, y, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


def read_rows(name):
    with open(F.data(name)) as f:
        return list(csv.DictReader(f))


def save_page(cv, stem, log):
    """F.save for a canvas (stem.png at 300 dpi, stem.pdf, stem.log), except that the horizontal extent is never narrower than the nominal page
    width W_MM plus the 0.02 in pad that F.save leaves. fig4's width is set by its full-width raster (161.0 mm); this makes fig4_main and fig5
    exactly as wide, whatever their content, so that both can be placed at the same width and keep the same text size. The vertical extent is
    the tight bounding box of the content, as in F.save."""
    pad = 0.02
    dpi0 = cv.fig.dpi
    cv.fig.set_dpi(F.DPI)                       # measure the text at the dpi it is saved at, as savefig(bbox_inches="tight") does
    try:
        tb = cv.fig.get_tightbbox(cv.fig.canvas.get_renderer()).padded(pad)
    finally:
        cv.fig.set_dpi(dpi0)
    bb = Bbox([[min(tb.x0, -pad), tb.y0], [max(tb.x1, F.mm(W_MM) + pad), tb.y1]])
    png, pdf = os.path.join(F.HERE, stem + ".png"), os.path.join(F.HERE, stem + ".pdf")
    cv.fig.savefig(png, dpi=F.DPI, bbox_inches=bb)
    cv.fig.savefig(pdf, bbox_inches=bb)
    from PIL import Image
    with Image.open(png) as im:
        wpx, hpx = im.size
    log = list(log) + [f"output: {stem}.png {wpx} x {hpx} px at {F.DPI} dpi = {wpx / F.DPI * 25.4:.1f} x {hpx / F.DPI * 25.4:.1f} mm "
                       f"(width {W_MM:g} mm plus pad, height tight to the content); {stem}.pdf"]
    with open(os.path.join(F.HERE, stem + ".log"), "w") as f:
        f.write("\n".join(str(l) for l in log) + "\n")
    print("wrote", png, "and .pdf")


# ================================================================================================================================
# (1) the whole figure: the drawing of the earlier Figure 4 that followed here is not part of the deposit. figS09a_gu_heys.py executes
# everything above this line.
