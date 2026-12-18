"""Vector digitisation of Gu et al. (2018) Figure 4G (published data).

Vector digitisation of Gu et al. (2018, Cell 175:736) Figure 4G, pairwise phase against physical distance of module 1 cells (the
published data used by Figures 4B to 4E and S9D to S9F; Methods, Re-plotted published data).

Source: the publisher's PDF of the paper, page 7 (journal page 741), panel G; the PDF is not distributed with this repository. Put it
in the folder named by the environment variable ARTICLES_DIR (default `articles/`) under the file name `Gu (2018) A Map-like
Micro-Organization of Grid Cells in the.pdf`.
Method: PyMuPDF `page.get_drawings()`; the axes are calibrated from the drawn tick strokes (x ticks 0 to 500 um; y ticks 0.25 to 0.40)
and the data are read from the exact path vertices (no pixel digitisation).
Outputs, in `published/` under OUT_DIR (the deposited files in `data/published/` are not overwritten): `gu2018_fig4g.csv`, `gu2018_fig4g_provenance.json` and `gu2018_fig4g_overlay.png` (the reading drawn
over the figure, as a check).
Command (from the repository root):
    ARTICLES_DIR=<folder of the publisher PDFs> python analysis/digitise/digitise_gu2018_fig4g.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pymupdf
from source_quotes import GU2018

ART = os.path.join(os.environ.get("ARTICLES_DIR", "articles"), "")      # folder holding the publishers' PDFs (not deposited)
PDF = ART + "Gu (2018) A Map-like Micro-Organization of Grid Cells in the.pdf"
OUT = os.path.join(paths.OUT_DIR, "published"); os.makedirs(OUT, exist_ok=True)   # not data/published/, which holds the deposited values
PAGE_IDX = 6                       # page 7 (1-based)
PANEL_BOX = (262.0, 318.0, 412.0, 450.0)   # PDF pts, generous box around panel G

doc = pymupdf.open(PDF)
page = doc[PAGE_IDX]
drs = page.get_drawings()


def in_box(r, box=PANEL_BOX, tol=0.05):
    return (r.x0 >= box[0] - tol and r.x1 <= box[2] + tol and r.y0 >= box[1] - tol and r.y1 <= box[3] + tol)


panel = [d for d in drs if in_box(d["rect"])]
strokes = [d for d in panel if d["type"] == "s"]


def is_vline(d, tol=0.02):
    return abs(d["rect"].x1 - d["rect"].x0) < tol and len(d["items"]) == 1


def is_hline(d, tol=0.02):
    return abs(d["rect"].y1 - d["rect"].y0) < tol and len(d["items"]) == 1


AXIS_COL = (0.283, 0.282, 0.278)


def colour_is(d, ref, tol=0.01):
    c = d.get("color")
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, ref))


# ---------------------------------------------------------------- calibration from ticks
x_ticks = sorted(d["rect"].x0 for d in strokes
                 if colour_is(d, AXIS_COL) and is_vline(d) and abs(d["rect"].y1 - d["rect"].y0 - 1.09) < 0.05
                 and d["rect"].y0 > 439)
y_ticks = sorted((d["rect"].y0 for d in strokes
                  if colour_is(d, AXIS_COL) and is_hline(d) and 0.9 < d["rect"].x1 - d["rect"].x0 < 1.2
                  and abs(d["rect"].x0 - 296.0) < 0.05), reverse=False)
x_vals = [0, 100, 200, 300, 400, 500]          # read from the (outlined) tick labels, verified on 500-dpi render
y_vals_top_to_bottom = [0.40, 0.35, 0.30, 0.25]
assert len(x_ticks) == 6, x_ticks
assert len(y_ticks) == 4, y_ticks

ax, bx = np.polyfit(x_ticks, x_vals, 1)       # um = ax * x_pt + bx
ay, by = np.polyfit(y_ticks, y_vals_top_to_bottom, 1)   # value = ay * y_pt + by
x_resid = np.array(x_vals) - (ax * np.array(x_ticks) + bx)
y_resid = np.array(y_vals_top_to_bottom) - (ay * np.array(y_ticks) + by)


def X(xp):
    return ax * xp + bx


def Y(yp):
    return ay * yp + by


# ---------------------------------------------------------------- real (black) polyline
real_line = [d for d in strokes if d["color"] == (0.0, 0.0, 0.0) and len(d["items"]) == 15
             and all(it[0] == "l" for it in d["items"])]
assert len(real_line) == 1
pts = [(real_line[0]["items"][0][1].x, real_line[0]["items"][0][1].y)]
for it in real_line[0]["items"]:
    pts.append((it[2].x, it[2].y))
assert len(pts) == 16

# ---------------------------------------------------------------- error bars (black vertical strokes w/ caps)
vbars = [d for d in strokes if d["color"] == (0.0, 0.0, 0.0) and is_vline(d) and abs(d["width"] - 0.866) < 0.01]
rows = []
for k, (xp, yp) in enumerate(pts):
    cand = [d for d in vbars if abs(d["rect"].x0 - xp) < 0.05]
    assert len(cand) == 1, (k, xp, len(cand))
    ytop, ybot = cand[0]["rect"].y0, cand[0]["rect"].y1
    mid = 0.5 * (ytop + ybot)
    rows.append(dict(k=k, x_pt=xp, y_pt=yp, ytop=ytop, ybot=ybot, asym_pt=yp - mid))

# ---------------------------------------------------------------- shuffle (grey): per-bin mean from the 16 grey caps
GREY = (0.777, 0.778, 0.777)
gcaps = [d for d in strokes if colour_is(d, GREY, 0.01) and is_hline(d) and 1.5 < d["rect"].x1 - d["rect"].x0 < 2.2]
shuf = []
for k, (xp, _) in enumerate(pts):
    c = [d for d in gcaps if abs(0.5 * (d["rect"].x0 + d["rect"].x1) - xp) < 0.1]
    ys = sorted(set(round(d["rect"].y0, 3) for d in c))
    assert len(ys) >= 1, (k, xp)
    shuf.append((ys[0], ys[-1], len(c)))

# grey polyline (curve-simplified between vertices 1 and 4) kept only for the overlay
grey_line = [d for d in strokes if colour_is(d, GREY, 0.01) and len(d["items"]) == 11]
assert len(grey_line) == 1

# ---------------------------------------------------------------- significance stars (red filled glyph groups)
RED = (0.889, 0.0222, 0.0674)
stars = []
for d in panel:
    if d["type"] == "f" and d.get("fill") and all(abs(a - b) < 0.01 for a, b in zip(d["fill"], RED)):
        r = d["rect"]
        # panel-G stars sit right of the y-axis (x>296) and below the legend (y>330)
        if r.x0 > 296 and r.y0 > 335:
            n_items = len(d["items"])
            nstar = round(n_items / 15)
            stars.append(dict(n=nstar, cx_pt=0.5 * (r.x0 + r.x1), cy_pt=0.5 * (r.y0 + r.y1), x0=r.x0, x1=r.x1, y0=r.y0, y1=r.y1))
for s in stars:
    s["cx_um"] = X(s["cx_pt"]); s["cy_val"] = Y(s["cy_pt"])
    # assign each star group to the bin whose error bar is nearest in 2D (distance from the star glyph box to the bar segment)
    dist = []
    for r_ in rows:
        dx = max(s["x0"] - r_["x_pt"], 0.0, r_["x_pt"] - s["x1"])
        dy = max(s["y0"] - r_["ybot"], 0.0, r_["ytop"] - s["y1"])
        dist.append(math.hypot(dx, dy))
    order = np.argsort(dist)
    s["nearest_bin_k"] = int(order[0])
    s["nearest_bin_um"] = 15 + 30 * s["nearest_bin_k"]
    s["dist_pt_to_bar"] = float(dist[order[0]])
    s["runner_up_bin_um"] = 15 + 30 * int(order[1])
    s["runner_up_dist_pt"] = float(dist[order[1]])

# ---------------------------------------------------------------- highlight box (<=120 um)
blue = [d for d in panel if d["type"] == "f" and d.get("fill") and abs(d["fill"][0] - 0.8217) < 0.01 and d["rect"].width > 20]
assert len(blue) == 1
blue_um = (X(blue[0]["rect"].x0), X(blue[0]["rect"].x1))

# ---------------------------------------------------------------- assemble
bin_centre_um = [15 + 30 * k for k in range(16)]
out = []
for r, bc, sh in zip(rows, bin_centre_um, shuf):
    out.append(dict(
        x_um=X(r["x_pt"]), x_nominal=bc,
        y=Y(r["y_pt"]), lower=Y(r["ybot"]), upper=Y(r["ytop"]),
        shuffle=Y(sh[0]), shuffle_hi=Y(sh[1]),
    ))
max_xdev = max(abs(o["x_um"] - o["x_nominal"]) for o in out)

csv_lines = ["x_um,y,series,lower,upper"]
for o in out:
    csv_lines.append(f"{o['x_nominal']},{o['y']:.5f},real,{o['lower']:.5f},{o['upper']:.5f}")
for o in out:
    csv_lines.append(f"{o['x_nominal']},{o['shuffle']:.5f},shuffle,,")
with open(os.path.join(OUT, "gu2018_fig4g.csv"), "w") as f:
    f.write("\n".join(csv_lines) + "\n")

prov = dict(
    figure="Gu et al. 2018, Cell 175:736-750, Figure 4G",
    file=os.path.basename(PDF),
    pdf_path=PDF,
    pdf_page_1based=PAGE_IDX + 1,
    journal_page=741,
    panel="G: pairwise phase versus physical distance, module-1 cell pairs, bin width 30 um; 10,246 cell pairs in 17 modules of six mice (legend)",
    method="vector extraction with PyMuPDF page.get_drawings(); axes calibrated from the drawn tick strokes; "
           "data read from exact path vertices (no pixel digitisation)",
    calibration=dict(
        x_ticks_pt=[round(v, 3) for v in x_ticks], x_ticks_um=x_vals,
        y_ticks_pt=[round(v, 3) for v in y_ticks], y_ticks_value=y_vals_top_to_bottom,
        x_fit=dict(um_per_pt=ax, offset_um=bx, max_abs_residual_um=float(np.abs(x_resid).max())),
        y_fit=dict(value_per_pt=ay, offset=by, max_abs_residual=float(np.abs(y_resid).max())),
        tick_label_identification="tick labels are outlined glyph paths (no text layer); values 0..500 and 0.25..0.40 read by eye from a 500-dpi render and "
                                   "confirmed by the overlay PNG; tick spacing is uniform to 0.01 pt",
    ),
    series=dict(
        real="black polyline: 16 vertices at the bin means; lower/upper = ends of the black vertical error bars (centred on the mean to <=0.002 pt); "
             "legend: 'Error bars: mean +- SEM' (Cell p.742) and Methods: mean and standard error of each 30-um bin",
        shuffle="grey: 16 per-bin means read from the 16 grey cap strokes (the grey polyline between the 45 and 195 um vertices is Bezier-simplified in the PDF, replacing the vertices at 75, 105, 135 and 165 um, so the caps are used instead); "
                "shuffle error bars have zero drawn length (upper cap = lower cap), so no lower/upper given",
    ),
    y_axis_units_inference="not stated in the text quoted: values behave as distances in a unit rhombus of side 1 (maximum possible 1/sqrt(3)=0.577); a Monte Carlo of uniformly random phase pairs "
                           "gives a mean periodic phase distance of 0.351, close to the plotted shuffle level 0.335 (non-uniform phase sampling lowers it)",
    x_bin_structure="30-um bins, centres 15,45,...,465 um (polyline vertices fall at 15.0+30k um to within %.3f um)" % max_xdev,
    highlight_box_um=[round(blue_um[0], 2), round(blue_um[1], 2)],
    significance_stars=[dict(n_stars=s["n"], centre_um=round(s["cx_um"], 1), centre_value=round(s["cy_val"], 4),
                             assigned_bin_um=s["nearest_bin_um"], gap_to_error_bar_pt=round(s["dist_pt_to_bar"], 2),
                             runner_up_bin_um=s["runner_up_bin_um"], runner_up_gap_pt=round(s["runner_up_dist_pt"], 2))
                        for s in sorted(stars, key=lambda s: s["cx_pt"])],
    star_note="stars (*p<=0.05, **p<=0.01, ***p<=0.001 vs the mean shuffled curve, legend p.8/PDF) are red glyph groups drawn beside the points; "
              "each group is assigned to the bin whose error bar is nearest in 2D; assignment is by proximity, not by any stored link, so treat it as approximate "
              "(the runner-up bin and gap are listed)",
    estimated_digitisation_error=dict(
        x_um="<= 0.05 um (path coordinates stored to 0.001-0.01 pt; 1 pt = 4.9 um)",
        y_value="<= 2e-5 (0.01 pt rounding x 1.84e-3 per pt); calibration residual %.1e" % float(np.abs(y_resid).max()),
        caveat="error here is the extraction error only; it does not include figure-rendering choices by the authors (e.g. what the plotted error bar is)",
    ),
    source_statistic_definitions=GU2018,
    script="scripts/digitise_gu2018_fig4g.py",
)
with open(os.path.join(OUT, "gu2018_fig4g_provenance.json"), "w") as f:
    json.dump(prov, f, indent=2)

# ---------------------------------------------------------------- overlay PNG
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

dpi = 600
clip = pymupdf.Rect(*PANEL_BOX)
pix = page.get_pixmap(dpi=dpi, clip=clip)
img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
fig = plt.figure(figsize=(pix.width / 150, pix.height / 150), dpi=150)
axp = fig.add_axes([0, 0, 1, 1])
axp.imshow(img, extent=(clip.x0, clip.x1, clip.y1, clip.y0), interpolation="lanczos")
# digitised points (in PDF pt coordinates, so they sit on the rendered panel)
inv_x = lambda um: (um - bx) / ax
inv_y = lambda v: (v - by) / ay
for o in out:
    xp = inv_x(o["x_nominal"])
    axp.plot([xp, xp], [inv_y(o["lower"]), inv_y(o["upper"])], "-", color="#00a0ff", lw=0.6, alpha=0.9)
    axp.plot([xp], [inv_y(o["y"])], "o", mfc="none", mec="#00c800", ms=5.5, mew=0.9)
    axp.plot([xp], [inv_y(o["shuffle"])], "s", mfc="none", mec="#ff00ff", ms=4.5, mew=0.9)
# calibration ticks
for xt, xv in zip(x_ticks, x_vals):
    axp.plot([xt], [440.28], "+", color="#ff8800", ms=8, mew=1)
    axp.text(xt, 447.6, f"{xv}", color="#ff8800", fontsize=7, ha="center", va="top", fontweight="bold")
for yt, yv in zip(y_ticks, y_vals_top_to_bottom):
    axp.plot([296.0], [yt], "+", color="#ff8800", ms=8, mew=1)
    axp.text(293.2, yt, f"{yv:.2f}", color="#ff8800", fontsize=7, ha="right", va="center", fontweight="bold")
axp.set_xlim(clip.x0, clip.x1); axp.set_ylim(clip.y1, clip.y0)
axp.axis("off")
fig.savefig(os.path.join(OUT, "gu2018_fig4g_overlay.png"), dpi=150)
print("wrote CSV/JSON/PNG; max |x - nominal| = %.4f um; y resid %.2e; x resid %.2e" % (max_xdev, np.abs(y_resid).max(), np.abs(x_resid).max()))
print("x fit: um/pt=%.5f off=%.4f | y fit: per pt=%.6f off=%.5f" % (ax, bx, ay, by))
print("asym (pt) of bars:", [round(r["asym_pt"], 3) for r in rows])
for o in out:
    print(f"{o['x_nominal']:4d}  real={o['y']:.4f} [{o['lower']:.4f},{o['upper']:.4f}]  shuffle={o['shuffle']:.4f}")
for s in sorted(stars, key=lambda s: s["cx_pt"]):
    print("stars", s["n"], "centre um %.1f val %.4f -> bin %d (gap %.2f pt) runner-up %d (gap %.2f pt)" % (
        s["cx_um"], s["cy_val"], s["nearest_bin_um"], s["dist_pt_to_bar"], s["runner_up_bin_um"], s["runner_up_dist_pt"]))
