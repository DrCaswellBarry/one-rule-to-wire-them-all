"""Vector digitisation of Gu et al. (2018) Figure S3J, module 2 (published data).

Vector digitisation of Gu et al. (2018, Cell 175:736) Figure S3J, pairwise phase against physical distance for module 2 (the second
smallest grid spacing in an animal); the supplement is bundled in the publisher's PDF (used by the fit of `gu_module2_fit.py`;
Methods, Re-plotted published data).

Source: the publisher's PDF, page 37 (PDF page numbering; the figure is S3 and its legend is on PDF page 38), panel J; the PDF is not
distributed with this repository. Put it in the folder named by ARTICLES_DIR (default `articles/`) under the file name `Gu (2018) A
Map-like Micro-Organization of Grid Cells in the.pdf`.
Method: PyMuPDF `page.get_drawings()`; the axes are calibrated from the drawn tick strokes (x ticks 0 to 400 um; y ticks 0.30, 0.35,
0.40) and the data are read from the exact path vertices. The conventions are those of `digitise_gu2018_fig4g.py`: the real series
(black polyline and SEM bars), the shuffle series (grey polyline with zero-length caps), the significance stars and the blue box up to
120 um.
Outputs, in `published/` under OUT_DIR (the deposited files in `data/published/` are not overwritten): `gu2018_figS3j.csv`, `gu2018_figS3j_provenance.json` and an overlay PNG.
Command (from the repository root; needs pymupdf):
    ARTICLES_DIR=<folder of the publisher PDFs> python analysis/digitise/digitise_gu2018_figS3j.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pymupdf
from source_quotes import GU2018

ART = os.path.join(os.environ.get("ARTICLES_DIR", "articles"), "")      # folder holding the publishers' PDFs (not deposited)
PDF = ART + "Gu (2018) A Map-like Micro-Organization of Grid Cells in the.pdf"
OUT = os.path.join(paths.OUT_DIR, "published"); os.makedirs(OUT, exist_ok=True)   # not data/published/, which holds the deposited values
PAGE_IDX = 36                       # PDF page 37 (1-based): the figure
LEGEND_PAGE_IDX = 37                # PDF page 38: the legend
PANEL_BOX = (322.0, 491.0, 417.0, 586.0)    # PDF pts, generous box around panel J (panel K starts at x = 417.2 and has its y axis at x = 433)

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
BLACK = (0.0, 0.0, 0.0)
GREY = (0.777, 0.778, 0.777)
RED = (0.889, 0.0222, 0.0674)


def colour_is(d, ref, tol=0.01):
    c = d.get("color")
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, ref))


# ---------------------------------------------------------------- calibration from ticks
x_ticks = sorted(d["rect"].x0 for d in strokes
                 if colour_is(d, AXIS_COL) and is_vline(d) and abs(d["rect"].y1 - d["rect"].y0 - 0.749) < 0.05 and d["rect"].y0 > 570)
y_ticks = sorted(d["rect"].y0 for d in strokes
                 if colour_is(d, AXIS_COL) and is_hline(d) and 0.7 < d["rect"].x1 - d["rect"].x0 < 0.85 and abs(d["rect"].x0 - 344.924) < 0.05)
x_vals = [0, 100, 200, 300, 400]               # read from the (outlined) tick labels, verified on a 600-dpi render
y_vals_top_to_bottom = [0.40, 0.35, 0.30]
assert len(x_ticks) == 5, x_ticks
assert len(y_ticks) == 3, y_ticks

ax, bx = np.polyfit(x_ticks, x_vals, 1)       # um = ax * x_pt + bx
ay, by = np.polyfit(y_ticks, y_vals_top_to_bottom, 1)   # value = ay * y_pt + by
x_resid = np.array(x_vals) - (ax * np.array(x_ticks) + bx)
y_resid = np.array(y_vals_top_to_bottom) - (ay * np.array(y_ticks) + by)
X = lambda xp: ax * xp + bx
Y = lambda yp: ay * yp + by

# axis end points (y-axis line from YLim top to bottom), kept for the record
yaxis = [d for d in strokes if colour_is(d, AXIS_COL) and is_vline(d) and d["rect"].y1 - d["rect"].y0 > 50 and abs(d["rect"].x0 - 344.924) < 0.05]
assert len(yaxis) == 1
ylim_pt = (yaxis[0]["rect"].y0, yaxis[0]["rect"].y1)

# ---------------------------------------------------------------- real (black) polyline: 13 vertices
real_line = [d for d in strokes if colour_is(d, BLACK) and len(d["items"]) == 12 and all(it[0] == "l" for it in d["items"])]
assert len(real_line) == 1
pts = [(real_line[0]["items"][0][1].x, real_line[0]["items"][0][1].y)]
for it in real_line[0]["items"]:
    pts.append((it[2].x, it[2].y))
assert len(pts) == 13

# ---------------------------------------------------------------- error bars: black vertical strokes + black caps
vbars = [d for d in strokes if colour_is(d, BLACK) and is_vline(d) and abs(d["width"] - 0.864) < 0.01 and d["rect"].y1 - d["rect"].y0 > 2.0]
bcaps = [d for d in strokes if colour_is(d, BLACK) and is_hline(d) and 1.0 < d["rect"].x1 - d["rect"].x0 < 1.3]
rows = []
for k, (xp, yp) in enumerate(pts):
    cand = [d for d in vbars if abs(d["rect"].x0 - xp) < 0.05]
    assert len(cand) == 1, (k, xp, len(cand))
    cc = [d for d in bcaps if abs(0.5 * (d["rect"].x0 + d["rect"].x1) - xp) < 0.1]
    assert len(cc) == 2, (k, xp, len(cc))
    ctop = min(d["rect"].y0 for d in cc)
    cbot = max(d["rect"].y0 for d in cc)
    vtop, vbot = cand[0]["rect"].y0, cand[0]["rect"].y1
    mid = 0.5 * (ctop + cbot)
    rows.append(dict(k=k, x_pt=xp, y_pt=yp, cap_top=ctop, cap_bot=cbot, vline_top=vtop, vline_bot=vbot,
                     asym_pt=yp - mid, top_mismatch_pt=ctop - vtop, bot_mismatch_pt=cbot - vbot))
# bars whose vertical stroke and cap ends disagree (clipping by the axes) are flagged, never silently corrected
flagged = [dict(bin_um=15 + 30 * r["k"], top_cap_minus_vertical_end_pt=round(r["top_mismatch_pt"], 3), bottom_cap_minus_vertical_end_pt=round(r["bot_mismatch_pt"], 3),
                asymmetry_pt=round(r["asym_pt"], 3)) for r in rows if abs(r["top_mismatch_pt"]) > 0.05 or abs(r["bot_mismatch_pt"]) > 0.05 or abs(r["asym_pt"]) > 0.05]

# ---------------------------------------------------------------- shuffle (grey polyline, 13 vertices) and the grey caps (cross-check)
grey_line = [d for d in strokes if colour_is(d, GREY, 0.01) and len(d["items"]) == 12 and all(it[0] == "l" for it in d["items"])]
assert len(grey_line) == 1
gpts = [(grey_line[0]["items"][0][1].x, grey_line[0]["items"][0][1].y)]
for it in grey_line[0]["items"]:
    gpts.append((it[2].x, it[2].y))
assert len(gpts) == 13
gcaps = [d for d in strokes if colour_is(d, GREY, 0.01) and is_hline(d) and 1.0 < d["rect"].x1 - d["rect"].x0 < 1.3]
cap_check = []
for k, (xp, yp) in enumerate(gpts):
    assert abs(xp - pts[k][0]) < 0.01, (k, xp, pts[k][0])
    c = [d for d in gcaps if abs(0.5 * (d["rect"].x0 + d["rect"].x1) - xp) < 0.1]
    assert len(c) == 2, (k, len(c))
    ys = sorted(d["rect"].y0 for d in c)
    cap_check.append(max(abs(ys[0] - yp), abs(ys[1] - yp)))
max_grey_cap_dev_pt = float(max(cap_check))

# ---------------------------------------------------------------- significance stars (red filled glyph groups, 15 path items per '*')
stars = []
for d in panel:
    if d["type"] == "f" and d.get("fill") and all(abs(a - b) < 0.01 for a, b in zip(d["fill"], RED)):
        r = d["rect"]
        stars.append(dict(n=round(len(d["items"]) / 15), cx_pt=0.5 * (r.x0 + r.x1), cy_pt=0.5 * (r.y0 + r.y1), x0=r.x0, x1=r.x1, y0=r.y0, y1=r.y1))
for s in stars:
    s["cx_um"] = X(s["cx_pt"]); s["cy_val"] = Y(s["cy_pt"])
    dist = []
    for r_ in rows:
        dx = max(s["x0"] - r_["x_pt"], 0.0, r_["x_pt"] - s["x1"])
        dy = max(s["y0"] - r_["cap_bot"], 0.0, r_["cap_top"] - s["y1"])
        dist.append(math.hypot(dx, dy))
    order = np.argsort(dist)
    s["nearest_bin_um"] = 15 + 30 * int(order[0])
    s["dist_pt_to_bar"] = float(dist[order[0]])
    s["runner_up_bin_um"] = 15 + 30 * int(order[1])
    s["runner_up_dist_pt"] = float(dist[order[1]])

# ---------------------------------------------------------------- highlight box (<=120 um)
blue = [d for d in panel if d["type"] == "f" and d.get("fill") and abs(d["fill"][0] - 0.69) < 0.01 and d["rect"].width > 10]
assert len(blue) == 1
blue_um = (X(blue[0]["rect"].x0), X(blue[0]["rect"].x1))

# ---------------------------------------------------------------- assemble
bin_centre_um = [15 + 30 * k for k in range(13)]
out = []
for r, bc, g in zip(rows, bin_centre_um, gpts):
    out.append(dict(x_um=X(r["x_pt"]), x_nominal=bc, y=Y(r["y_pt"]), lower=Y(r["cap_bot"]), upper=Y(r["cap_top"]), shuffle=Y(g[1])))
max_xdev = max(abs(o["x_um"] - o["x_nominal"]) for o in out)

csv_lines = ["x_um,y,series,lower,upper"]
for o in out:
    csv_lines.append(f"{o['x_nominal']},{o['y']:.5f},real,{o['lower']:.5f},{o['upper']:.5f}")
for o in out:
    csv_lines.append(f"{o['x_nominal']},{o['shuffle']:.5f},shuffle,,")
with open(os.path.join(OUT, "gu2018_figS3j.csv"), "w") as f:
    f.write("\n".join(csv_lines) + "\n")

# ---------------------------------------------------------------- quotes (verified against the text layer)
LIGA = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "µ": "m", "μ": "m", "’": "'", "‘": "'"}


def _norm(s):
    s = re.sub(r"-\n", "", s)                  # line-break hyphenation ('Fig-\nure')
    for a, b in LIGA.items():
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s)


page_text = {p: _norm(doc[p - 1].get_text()) for p in (5, 7, 8, 38)}
QUOTES = [
    dict(q="1536 cell pairs in 11 module 2 datasets of five mice", pdf_page=38, journal_page="Figure S3 legend, panel J",
         what="S3J: number of pairs and datasets (module 2); the legend of S3J begins 'Relationship of pairwise physical and phase distances of all module 2 cells'"),
    dict(q="module 2, which had the second smallest spacing in an animal", pdf_page=38, journal_page="Figure S3 legend, panel G",
         what="definition of module 2 (second smallest grid spacing within an animal); no absolute spacing is given"),
    dict(q="Similar results were true for modules with larger spacings", pdf_page=8, journal_page="742",
         what="main-text pointer to S3G-S3K as the module-2 counterpart of Fig 4E-H"),
    dict(q="no consistent relationship beyond 120 mm", pdf_page=8, journal_page="742",
         what="text layer 'mm' = micrometre; cites Figures 4G and S3J together for the range beyond 120 um"),
    dict(q="Error bars: mean ± SEM", pdf_page=38, journal_page="Figure S3 legend, last line", what="legend of the whole of Figure S3 (applies to S3J bars); also p-value rule (percent of shuffles) for H and J"),
    dict(q="716 cell pairs with small or large phase distances", pdf_page=38, journal_page="Figure S3 legend, panel K",
         what="S3K (module 2, <120 um, 15-um bins, <20th / >80th percentile); note the legend's '308 pairs for each distance group' does not add to 716"),
    dict(q="was 1.51 on average (Figure S2V)", pdf_page=5, journal_page="739",
         what="mean ratio of 2D grid spacing between successive modules, close to 1.42 in 2D real environments (Stensola 2012) - the only quantitative statement about module-2 versus module-1 spacing"),
]
for q in QUOTES:
    qn = _norm(q["q"])
    q["verified_in_text_layer"] = bool(qn in page_text[q["pdf_page"]]) if q["pdf_page"] in page_text else None
    assert q["verified_in_text_layer"], q

# ---------------------------------------------------------------- provenance
prov = dict(
    figure="Gu et al. 2018, Cell 175:736-750, Figure S3J (supplemental figure bundled in the same PDF)",
    file=os.path.basename(PDF),
    pdf_path=PDF,
    pdf_page_1based=PAGE_IDX + 1,
    legend_pdf_page_1based=LEGEND_PAGE_IDX + 1,
    journal_page="Figure S3 (supplement; figure on PDF p.37, legend on PDF p.38)",
    panel="J: pairwise phase versus physical distance of ALL module-2 cells (second smallest grid spacing in an animal), bin width 30 um; "
          "1,536 cell pairs in 11 module-2 datasets of five mice (legend). Real = black, shuffle = grey, blue box = distances <= 120 um.",
    legend_verbatim_location="Full legend text: PDF page 38, entry '(J)' of 'Figure S3'; the verified short quotations are in legend_quotes below (text layer exports the micro sign as 'm' and 'fi' as a ligature).",
    legend_quotes=QUOTES,
    method="vector extraction with PyMuPDF page.get_drawings(); axes calibrated from the drawn tick strokes; "
           "data read from exact path vertices (no pixel digitisation)",
    calibration=dict(
        x_ticks_pt=[round(v, 3) for v in x_ticks], x_ticks_um=x_vals,
        y_ticks_pt=[round(v, 3) for v in y_ticks], y_ticks_value=y_vals_top_to_bottom,
        x_fit=dict(um_per_pt=ax, offset_um=bx, max_abs_residual_um=float(np.abs(x_resid).max())),
        y_fit=dict(value_per_pt=ay, offset=by, max_abs_residual=float(np.abs(y_resid).max())),
        y_axis_extent_pt=[round(v, 3) for v in ylim_pt], y_axis_extent_value=[round(float(Y(v)), 4) for v in ylim_pt],
        tick_label_identification="tick labels are outlined glyph paths (no text layer); values 0..400 and 0.30, 0.35, 0.40 read by eye from a 600-dpi render and "
                                   "confirmed by the overlay PNG; the 13 polyline vertices fall at 15 + 30k um to 0.01 um, which is an independent check on the x calibration; "
                                   "y has only three ticks (one residual degree of freedom)",
    ),
    series=dict(
        real="black polyline: 13 vertices at the bin means; lower/upper = ends of the black caps of the vertical error bars (centred on the mean to <=0.003 pt except the last bin); "
             "legend: 'Error bars: mean +- SEM' (Figure S3 legend)",
        shuffle="grey polyline: 13 vertices (plain line segments, not Bezier-simplified as in Fig 4G), checked against the 26 grey cap strokes (max deviation %.3f pt); "
                "shuffle error bars have zero drawn length, so no lower/upper given" % max_grey_cap_dev_pt,
    ),
    flagged_error_bars=flagged,
    flagged_note="the 375-um bar is the only one whose vertical stroke ends 0.51 pt below its upper cap (stroke clipped at the top of the y axis, y = %.3f pt); the CSV carries the caps "
                 "(upper = %.4f) while the lower half-length gives SEM %.4f against (upper - lower)/2 = %.4f (%.1f%% apart, irrelevant to any fit: the bin has ~7 pairs)" % (
                     ylim_pt[0], out[-1]["upper"], out[-1]["y"] - out[-1]["lower"], 0.5 * (out[-1]["upper"] - out[-1]["lower"]),
                     100.0 * ((out[-1]["y"] - out[-1]["lower"]) / (0.5 * (out[-1]["upper"] - out[-1]["lower"])) - 1.0)),
    x_bin_structure="30-um bins, centres 15,45,...,375 um (13 bins; polyline vertices fall at 15.0+30k um to within %.3f um); no bin beyond 390 um is drawn" % max_xdev,
    highlight_box_um=[round(blue_um[0], 2), round(blue_um[1], 2)],
    significance_stars=[dict(n_stars=s["n"], centre_um=round(s["cx_um"], 1), centre_value=round(s["cy_val"], 4),
                             assigned_bin_um=s["nearest_bin_um"], gap_to_error_bar_pt=round(s["dist_pt_to_bar"], 2),
                             runner_up_bin_um=s["runner_up_bin_um"], runner_up_gap_pt=round(s["runner_up_dist_pt"], 2))
                        for s in sorted(stars, key=lambda s: s["cx_pt"])],
    star_note="stars (*p<=0.05, **p<=0.01, ***p<=0.001 vs the mean shuffled curve; legend p-values 'in (H) and (J)') are red glyph groups drawn beside the points; "
              "each group is assigned to the bin whose error bar is nearest in 2D; assignment is by proximity, not by any stored link (the runner-up bin and gap are listed)",
    estimated_digitisation_error=dict(
        x_um="<= 0.05 um (path coordinates stored to 0.001 pt; 1 pt = 6.39 um)",
        y_value="<= 3e-6 (0.001 pt rounding x 2.63e-3 per pt); calibration residual %.1e" % float(np.abs(y_resid).max()),
        caveat="error here is the extraction error only; it does not include figure-rendering choices by the authors (e.g. what the plotted error bar is)",
    ),
    module_identity_and_spacing=dict(
        module_2="second smallest grid spacing in an animal (Fig S3G legend); module 1 = smallest (Fig 3B / 4G legend)",
        absolute_spacing_stated_by_gu="none for module 1 or module 2 in the text or legends; the only quantitative statement is the mean ratio of 2D spacing between successive modules, 1.51 (Fig S2V; 1.42 in Stensola 2012)",
        spacing_inference_not_from_gu="the spacing of each of the 29 phase-cluster datasets is plotted on the x axis of Fig S4J (0.50-1.7 m, already digitised); this file does not use it, "
                                      "gu_module2_fit.py infers a module-2 pool from it and says so",
    ),
    other_module_specific_curves=[
        dict(panel="Fig S3H", content="pairwise phase versus physical distance (30-um bins) for the ten module-2 cells of one dataset (45 pairs, 4 bins <= 120 um)", digitised=False,
             why="a single-dataset example, presumably a subset of S3J's 1,536 pairs; 4 bins with huge error bars"),
        dict(panel="Fig S3K", content="percentage of module-2 pairs with small (<20th) and large (>80th percentile) phase distance against distance <120 um, 15-um bins", digitised=False,
             why="derived from the same pairs as S3J, short range only; not a mean phase distance, so not fittable with the Fig 4G machinery"),
        dict(panel="Fig 4E / 4H", content="module-1 only (nine-cell example; percentage small/large <10th / >90th percentile)", digitised=False, why="module 1"),
        dict(panel="Fig S4B-D", content="phase clusters of 18 module-2 cells (example)", digitised=False, why="not a distance curve"),
        dict(panel="Fig 3E/F", content="anatomical distances within and between modules 1 and 2", digitised=False, why="physical distances only, no phase distance"),
        dict(panel="module 3 or larger", content="no phase-versus-physical-distance curve is shown for any other module", digitised=False, why="not in the paper"),
    ],
    source_statistic_definitions=dict(
        citation=GU2018["citation"],
        same_statistic_as_fig4G=GU2018["fig4G_binning_error_bars_shuffle"],
        note="the S3J statistic is the Fig 4G statistic restricted to module-2 cells: binning, mean and SEM per 30-um bin, shuffle (100 permutations, mean curve) as listed above (STAR Methods e10)",
    ),
    script="scripts/digitise_gu2018_figS3j.py",
)
with open(os.path.join(OUT, "gu2018_figS3j_provenance.json"), "w") as f:
    json.dump(prov, f, indent=2)

# ---------------------------------------------------------------- overlay PNG
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dpi = 600
clip = pymupdf.Rect(PANEL_BOX[0], PANEL_BOX[1], PANEL_BOX[2], PANEL_BOX[3] + 7.0)      # a little more room below the x axis for the calibration labels
pix = page.get_pixmap(dpi=dpi, clip=clip)
img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
fig = plt.figure(figsize=(pix.width / 150, pix.height / 150), dpi=150)
axp = fig.add_axes([0, 0, 1, 1])
axp.imshow(img, extent=(clip.x0, clip.x1, clip.y1, clip.y0), interpolation="lanczos")
inv_x = lambda um: (um - bx) / ax
inv_y = lambda v: (v - by) / ay
for o in out:
    xp = inv_x(o["x_nominal"])
    axp.plot([xp, xp], [inv_y(o["lower"]), inv_y(o["upper"])], "-", color="#00a0ff", lw=0.6, alpha=0.9)
    axp.plot([xp], [inv_y(o["y"])], "o", mfc="none", mec="#00c800", ms=5.5, mew=0.9)
    axp.plot([xp], [inv_y(o["shuffle"])], "s", mfc="none", mec="#ff00ff", ms=4.5, mew=0.9)
for xt, xv in zip(x_ticks, x_vals):
    axp.plot([xt], [578.04], "+", color="#ff8800", ms=8, mew=1)
    axp.text(xt, 590.0, f"{xv}", color="#ff8800", fontsize=7, ha="center", va="top", fontweight="bold")
for yt, yv in zip(y_ticks, y_vals_top_to_bottom):
    axp.plot([344.924], [yt], "+", color="#ff8800", ms=8, mew=1)
    axp.text(342.2, yt, f"{yv:.2f}", color="#ff8800", fontsize=7, ha="right", va="center", fontweight="bold")
axp.set_xlim(clip.x0, clip.x1); axp.set_ylim(clip.y1, clip.y0)
axp.axis("off")
fig.savefig(os.path.join(OUT, "gu2018_figS3j_overlay.png"), dpi=150)
plt.close(fig)

print("wrote CSV/JSON/PNG; max |x - nominal| = %.4f um; y resid %.2e; x resid %.2e" % (max_xdev, np.abs(y_resid).max(), np.abs(x_resid).max()))
print("x fit: um/pt=%.5f off=%.4f | y fit: per pt=%.6f off=%.5f ; y-axis extent %.4f-%.4f" % (ax, bx, ay, by, Y(ylim_pt[1]), Y(ylim_pt[0])))
print("asym (pt) of bars:", [round(r["asym_pt"], 3) for r in rows])
print("flagged bars:", flagged)
print("max grey cap deviation from polyline vertex: %.4f pt" % max_grey_cap_dev_pt)
for o in out:
    print(f"{o['x_nominal']:4d}  real={o['y']:.4f} [{o['lower']:.4f},{o['upper']:.4f}] sem={0.5 * (o['upper'] - o['lower']):.4f}  shuffle={o['shuffle']:.4f}")
for s in sorted(stars, key=lambda s: s["cx_pt"]):
    print("stars", s["n"], "centre um %.1f val %.4f -> bin %d (gap %.2f pt) runner-up %d (gap %.2f pt)" % (
        s["cx_um"], s["cy_val"], s["nearest_bin_um"], s["dist_pt_to_bar"], s["runner_up_bin_um"], s["runner_up_dist_pt"]))
print("blue box um:", [round(v, 2) for v in blue_um])
print("quotes verified:", [q["verified_in_text_layer"] for q in QUOTES])
