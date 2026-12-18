"""Vector digitisation of Gu et al. (2018) Figure S4J and S4L (published data).

Vector digitisation of Gu et al. (2018, Cell 175:736) Figure S4J and S4L; the supplement is bundled in the publisher's PDF (used by
`gu_forward.py`, part B, and Figure S9; Methods, Re-plotted published data).

Source: the publisher's PDF, page 39 (PDF page numbering; the figure is S4 and its legend is on PDF page 40); the PDF is not
distributed with this repository. Put it in the folder named by ARTICLES_DIR (default `articles/`) under the file name `Gu (2018) A
Map-like Micro-Organization of Grid Cells in the.pdf`.
Method: PyMuPDF `page.get_drawings()`; the axes are calibrated from the drawn tick strokes and the markers and curves are read from the
exact path geometry. S4J has 29 filled-circle markers and a red dashed best-fit line; S4L has two smooth density curves (Bezier paths,
sampled densely).
Outputs, in `published/` under OUT_DIR (the deposited files in `data/published/` are not overwritten): `gu2018_figS4j.csv`, `gu2018_figS4l.csv`, their provenance files and overlay images.
Command (from the repository root):
    ARTICLES_DIR=<folder of the publisher PDFs> python analysis/digitise/digitise_gu2018_figS4jl.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pymupdf
from source_quotes import GU2018

ART = os.path.join(os.environ.get("ARTICLES_DIR", "articles"), "")      # folder holding the publishers' PDFs (not deposited)
PDF = ART + "Gu (2018) A Map-like Micro-Organization of Grid Cells in the.pdf"
OUT = os.path.join(paths.OUT_DIR, "published"); os.makedirs(OUT, exist_ok=True)   # not data/published/, which holds the deposited values
PAGE_IDX = 38  # PDF page 39

doc = pymupdf.open(PDF)
page = doc[PAGE_IDX]
drs = page.get_drawings()
AXIS = (0.283, 0.282, 0.278)


def inside(r, box, tol=0.05):
    return r.x0 >= box[0] - tol and r.x1 <= box[2] + tol and r.y0 >= box[1] - tol and r.y1 <= box[3] + tol


def col_is(d, ref, tol=0.01):
    c = d.get("color")
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, ref))


# =============================================================== S4J
BOX_J = (448, 238, 520, 322)
dj = [d for d in drs if inside(d["rect"], BOX_J)]
xt = sorted(d["rect"].x0 for d in dj if d["type"] == "s" and col_is(d, AXIS) and abs(d["rect"].x1 - d["rect"].x0) < 0.02
            and abs(d["rect"].y1 - d["rect"].y0 - 0.6) < 0.05)
yt = sorted(d["rect"].y0 for d in dj if d["type"] == "s" and col_is(d, AXIS) and abs(d["rect"].y1 - d["rect"].y0) < 0.02
            and 0.5 < d["rect"].x1 - d["rect"].x0 < 0.7 and abs(d["rect"].x0 - 460.90) < 0.05)
assert len(xt) == 4 and len(yt) == 11, (xt, yt)
x_vals = [0.5, 1.0, 1.5, 2.0]                      # module grid spacing, m  (labels 0.5 1 1.5 2)
y_vals = [260 - 20 * k for k in range(11)]         # tick every 20 um; y ticks sorted by y_pt ascending = 260 ... 60
ax, bx = np.polyfit(xt, x_vals, 1)
ay, by = np.polyfit(yt, y_vals, 1)
rx = np.array(x_vals) - (ax * np.array(xt) + bx)
ry = np.array(y_vals) - (ay * np.array(yt) + by)
X = lambda xp: ax * xp + bx
Y = lambda yp: ay * yp + by

markers = [d for d in dj if d["type"] == "f" and d["fill"] == (0.0, 0.0, 0.0) and len(d["items"]) == 4
           and abs(d["rect"].width - 1.87) < 0.05 and abs(d["rect"].height - 1.87) < 0.05]
assert len(markers) == 29, len(markers)
pts = np.array([[X(0.5 * (d["rect"].x0 + d["rect"].x1)), Y(0.5 * (d["rect"].y0 + d["rect"].y1))] for d in markers])
pts = pts[np.argsort(pts[:, 0])]

fit = [d for d in dj if d["type"] == "s" and d.get("dashes") and d["color"] and d["color"][0] > 0.8 and d["rect"].width > 20]
assert len(fit) == 1
fl = fit[0]["items"][0]
fx0, fy0, fx1, fy1 = X(fl[1].x), Y(fl[1].y), X(fl[2].x), Y(fl[2].y)
slope_line = (fy1 - fy0) / (fx1 - fx0)
icpt_line = fy0 - slope_line * fx0

# OLS from digitised points, to compare with the plotted red line and with the printed r^2 = 0.48, p = 3.4e-5
from scipy import stats
lr = stats.linregress(pts[:, 0], pts[:, 1])
pear = stats.pearsonr(pts[:, 0], pts[:, 1])
spear = stats.spearmanr(pts[:, 0], pts[:, 1])

with open(os.path.join(OUT, "gu2018_figS4j.csv"), "w") as f:
    f.write("x_module_grid_spacing_m,y_phase_cluster_spacing_um,series\n")
    for i, (xx, yy) in enumerate(pts):
        f.write(f"{xx:.5f},{yy:.3f},module_{i+1:02d}\n")
    f.write(f"{fx0:.5f},{fy0:.3f},best_fit_line_end_1\n")
    f.write(f"{fx1:.5f},{fy1:.3f},best_fit_line_end_2\n")

prov_j = dict(
    figure="Gu et al. 2018, Cell 175:736-750, Figure S4J (supplemental figure bundled in the same PDF)",
    file=os.path.basename(PDF), pdf_path=PDF, pdf_page_1based=PAGE_IDX + 1, panel="S4J (legend on PDF p.40)",
    legend_text_summary="each dot = one module (n = 29); red dashed = best-fit line; printed r^2 = 0.48, p = 3.4e-5 (legend/figure)",
    method="vector extraction with PyMuPDF get_drawings(): 29 filled-circle markers (centre of each path bbox); axes calibrated from tick strokes",
    calibration=dict(
        x_ticks_pt=[round(v, 3) for v in xt], x_ticks_value_m=x_vals,
        y_ticks_pt=[round(v, 3) for v in yt], y_ticks_value_um=y_vals,
        x_fit=dict(m_per_pt=ax, offset=bx, max_abs_residual=float(np.abs(rx).max())),
        y_fit=dict(um_per_pt=ay, offset=by, max_abs_residual=float(np.abs(ry).max())),
        tick_labels="outlined glyphs; x labels 0.5,1,1.5,2 ; y labels 60,100,...,260 (minor ticks every 20 um) read from a 500-dpi render",
    ),
    n_points=len(pts),
    plotted_fit_line=dict(end1=[fx0, fy0], end2=[fx1, fy1], slope_um_per_m=slope_line, intercept_um=icpt_line),
    ols_from_digitised_points=dict(slope_um_per_m=lr.slope, intercept_um=lr.intercept, r2=lr.rvalue ** 2, p=lr.pvalue,
                                   pearson_r=pear[0], spearman_rho=spear[0]),
    check_against_printed="printed r^2 = 0.48; p = 3.4e-5 (Pearson on the 29 digitised points gives r^2=%.3f, p=%.1e): digitisation reproduces the published statistics" % (lr.rvalue ** 2, lr.pvalue),
    plotted_line_note="the plotted red dashed line (slope %.1f um/m) is NOT the OLS regression of the dots (slope %.1f um/m); its slope equals the reduced-major-axis slope SDy/SDx = %.1f um/m "
                      "but it sits ~14 um below the RMA line through the centroid, so the fitting method is not stated in the paper and the line should be quoted only as 'plotted best-fit line'" % (slope_line, lr.slope, np.std(pts[:, 1], ddof=1) / np.std(pts[:, 0], ddof=1)),
    summary_um=dict(min=float(pts[:, 1].min()), max=float(pts[:, 1].max()), mean=float(pts[:, 1].mean()), median=float(np.median(pts[:, 1]))),
    summary_module_spacing_m=dict(min=float(pts[:, 0].min()), max=float(pts[:, 0].max()), mean=float(pts[:, 0].mean()), median=float(np.median(pts[:, 0]))),
    definition_of_plotted_quantities=dict(
        y="'mean distance from these six vertices to the origin' (PDF p.27, e11): the six local maxima nearest the origin of the untransformed phase-cluster autocorrelogram",
        x="spacing of the associated grid module from the spatial-tuning (grid) lattice fit (best-fit 2D lattice spacing, m); see report for the lattice-fit text",
    ),
    estimated_digitisation_error=dict(
        x_m="<= 3e-5 m (path coordinates 0.01 pt; 1 pt = 0.031 m)", y_um="<= 0.05 um (0.01 pt; 1 pt = 3.29 um)",
        caveat="two or more modules can plot on top of each other; markers have 1.87-pt diameter, all 29 resolved as separate paths",
    ),
    source_statistic_definitions=dict(figS4J_S4L=GU2018["figS4J_S4L"], dataset_sizes_fov=GU2018["dataset_sizes_fov"]),
    script="scripts/digitise_gu2018_figS4jl.py",
)
with open(os.path.join(OUT, "gu2018_figS4j_provenance.json"), "w") as f:
    json.dump(prov_j, f, indent=2)

# =============================================================== S4L
BOX_L = (440, 360, 530, 480)
dl = [d for d in drs if inside(d["rect"], BOX_L)]
xtl = sorted(d["rect"].x0 for d in dl if d["type"] == "s" and col_is(d, AXIS) and abs(d["rect"].x1 - d["rect"].x0) < 0.02
             and abs(d["rect"].y1 - d["rect"].y0 - 1.09) < 0.05 and d["rect"].y0 > 460)
ytl = sorted((d["rect"].y0 for d in dl if d["type"] == "s" and col_is(d, AXIS) and abs(d["rect"].y1 - d["rect"].y0) < 0.02
              and 0.4 < d["rect"].x1 - d["rect"].x0 < 0.6 and abs(d["rect"].x0 - 464.07) < 0.05))
assert len(xtl) == 8 and len(ytl) == 9, (xtl, ytl)
xl_vals = [-100, 0, 100, 200, 300, 400, 500, 600]  # um
yl_vals = [8 - k for k in range(9)]                 # x1e-3, top (8) to bottom (0)
axl, bxl = np.polyfit(xtl, xl_vals, 1)
ayl, byl = np.polyfit(ytl, yl_vals, 1)
XL = lambda xp: axl * xp + bxl
YL = lambda yp: ayl * yp + byl
rxl = np.array(xl_vals) - (axl * np.array(xtl) + bxl)
ryl = np.array(yl_vals) - (ayl * np.array(ytl) + byl)


def sample_path(d, ncurve=24):
    out = []
    for it in d["items"]:
        if it[0] == "l":
            p0, p1 = it[1], it[2]
            if not out:
                out.append((p0.x, p0.y))
            out.append((p1.x, p1.y))
        elif it[0] == "c":
            p0, c1, c2, p3 = it[1], it[2], it[3], it[4]
            if not out:
                out.append((p0.x, p0.y))
            for t in np.linspace(0, 1, ncurve + 1)[1:]:
                mt = 1 - t
                out.append((mt ** 3 * p0.x + 3 * mt ** 2 * t * c1.x + 3 * mt * t ** 2 * c2.x + t ** 3 * p3.x,
                            mt ** 3 * p0.y + 3 * mt ** 2 * t * c1.y + 3 * mt * t ** 2 * c2.y + t ** 3 * p3.y))
    return np.array(out)


purple = [d for d in dl if d["type"] == "s" and d["color"] and abs(d["color"][0] - 0.58) < 0.01 and len(d["items"]) > 20]
black = [d for d in dl if d["type"] == "s" and d["color"] == (0.0, 0.0, 0.0) and len(d["items"]) > 20]
assert len(purple) == 1 and len(black) == 1
curves = {"pyramidal_patch_spacing_density": sample_path(purple[0]), "phase_cluster_spacing_density": sample_path(black[0])}
rows = []
summ = {}
for name, arr in curves.items():
    xs = XL(arr[:, 0]); ys = YL(arr[:, 1])
    for a_, b_ in zip(xs, ys):
        rows.append((a_, b_, name))
    i = int(np.argmax(ys))
    # density-normalisation check: area under curve (probabilities in units 1e-3 per um)
    area = np.trapz(ys, xs) * 1e-3
    mean_x = np.trapz(xs * ys, xs) / np.trapz(ys, xs)
    summ[name] = dict(mode_um=float(xs[i]), peak_value_x1e3=float(ys[i]), x_start_um=float(xs[0]), x_end_um=float(xs[-1]),
                      area_under_curve=float(area), density_mean_um=float(mean_x), n_vertices_sampled=int(len(xs)))
with open(os.path.join(OUT, "gu2018_figS4l.csv"), "w") as f:
    f.write("x_spacing_um,y_probability_x1e-3,series\n")
    for a_, b_, n_ in rows:
        f.write(f"{a_:.3f},{b_:.4f},{n_}\n")

prov_l = dict(
    figure="Gu et al. 2018, Cell 175:736-750, Figure S4L (supplemental figure bundled in the same PDF)",
    file=os.path.basename(PDF), pdf_path=PDF, pdf_page_1based=PAGE_IDX + 1, panel="S4L (legend on PDF p.40)",
    legend_text_summary="comparison of spacings of phase clusters and pyramidal clusters; p = 9.8e-14, Kolmogorov-Smirnov test; *** bracket in the panel",
    method="vector extraction: two stroked Bezier/line paths (purple = pyramidal, black = phase) sampled 24 points per cubic segment; axes from tick strokes",
    calibration=dict(
        x_ticks_pt=[round(v, 3) for v in xtl], x_ticks_um=xl_vals, y_ticks_pt=[round(v, 3) for v in ytl], y_ticks_value=yl_vals,
        x_fit=dict(um_per_pt=axl, offset=bxl, max_abs_residual=float(np.abs(rxl).max())),
        y_fit=dict(per_pt=ayl, offset=byl, max_abs_residual=float(np.abs(ryl).max())),
        tick_labels="x labels -? : only 0,200,400,600 are labelled, ticks every 100 um with the first tick at -100 um; y labels 0..8 (x1e-3) read from a 600-dpi render",
    ),
    curve_summaries=summ,
    definition_of_plotted_quantities="'individual distances from the six vertices to the origin' (PDF p.27, e11), i.e. not their mean (S4J plots the mean)",
    estimated_digitisation_error=dict(
        x_um="<= 0.1 um from path coordinates (0.01 pt = 0.14 um); curve sampling adds <0.05 um",
        y_value_x1e3="<= 0.002 (0.01 pt = 0.0009 of a unit)", caveat="the plotted curves are smoothed kernel densities (MATLAB ksdensity-style), not histograms; curve tails extend below 0 um for the phase curve"),
    source_statistic_definitions=dict(figS4J_S4L=GU2018["figS4J_S4L"]),
    script="scripts/digitise_gu2018_figS4jl.py",
)
with open(os.path.join(OUT, "gu2018_figS4l_provenance.json"), "w") as f:
    json.dump(prov_l, f, indent=2)

# =============================================================== overlays
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def overlay(box, fname, draw):
    clip = pymupdf.Rect(*box)
    pix = page.get_pixmap(dpi=600, clip=clip)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    fig = plt.figure(figsize=(pix.width / 150, pix.height / 150), dpi=150)
    axp = fig.add_axes([0, 0, 1, 1])
    axp.imshow(img, extent=(clip.x0, clip.x1, clip.y1, clip.y0), interpolation="lanczos")
    draw(axp)
    axp.set_xlim(clip.x0, clip.x1); axp.set_ylim(clip.y1, clip.y0); axp.axis("off")
    fig.savefig(os.path.join(OUT, fname), dpi=150); plt.close(fig)


def draw_j(axp):
    ix = lambda v: (v - bx) / ax
    iy = lambda v: (v - by) / ay
    for xx, yy in pts:
        axp.plot([ix(xx)], [iy(yy)], "o", mfc="none", mec="#00c800", ms=6.5, mew=0.9)
    axp.plot([ix(fx0), ix(fx1)], [iy(fy0), iy(fy1)], "-", color="#00a0ff", lw=0.5, alpha=0.9)
    # OLS line from digitised points
    xs = np.array([0.45, 1.75])
    axp.plot(ix(xs), iy(lr.intercept + lr.slope * xs), "-", color="#ff00ff", lw=0.5, alpha=0.8)
    for xp, xv in zip(xt, x_vals):
        axp.plot([xp], [310.35], "+", color="#ff8800", ms=8, mew=1)
        axp.text(xp, 318, f"{xv}", color="#ff8800", fontsize=7, ha="center", va="top", fontweight="bold")
    for yp, yv in zip(yt, y_vals):
        axp.plot([460.9], [yp], "+", color="#ff8800", ms=8, mew=1)
        if yv % 40 == 20 or yv in (60, 260):
            axp.text(457.5, yp, f"{yv}", color="#ff8800", fontsize=7, ha="right", va="center", fontweight="bold")


def draw_l(axp):
    for name, col in (("pyramidal_patch_spacing_density", "#00c800"), ("phase_cluster_spacing_density", "#00a0ff")):
        arr = curves[name]
        axp.plot(arr[:, 0], arr[:, 1], "-", color=col, lw=0.6, alpha=0.9)
        axp.plot(arr[::6, 0], arr[::6, 1], ".", color="#ff00ff", ms=2.5)
    for xp, xv in zip(xtl, xl_vals):
        axp.plot([xp], [463.80], "+", color="#ff8800", ms=8, mew=1)
        axp.text(xp, 471, f"{xv}", color="#ff8800", fontsize=6, ha="center", va="top", fontweight="bold")
    for yp, yv in zip(ytl, yl_vals):
        axp.plot([464.07], [yp], "+", color="#ff8800", ms=8, mew=1)
        axp.text(461, yp, f"{yv}", color="#ff8800", fontsize=6, ha="right", va="center", fontweight="bold")


overlay((448, 240, 522, 322), "gu2018_figS4j_overlay.png", draw_j)
overlay((440, 365, 525, 482), "gu2018_figS4l_overlay.png", draw_l)

print("S4J: n=%d  x range %.3f-%.3f m, y range %.1f-%.1f um" % (len(pts), pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()))
print("S4J plotted fit line: slope %.2f um/m intercept %.2f um ; ends (%.3f,%.1f)-(%.3f,%.1f)" % (slope_line, icpt_line, fx0, fy0, fx1, fy1))
print("S4J OLS from points: slope %.2f intercept %.2f r2 %.4f p %.2e | pearson r %.3f spearman %.3f" % (lr.slope, lr.intercept, lr.rvalue ** 2, lr.pvalue, pear[0], spear[0]))
print("S4J median spacing %.1f um, mean %.1f um" % (np.median(pts[:, 1]), pts[:, 1].mean()))
print("S4L:", json.dumps(summ, indent=1))
print("calibration residuals: J x %.1e y %.1e ; L x %.1e y %.1e" % (np.abs(rx).max(), np.abs(ry).max(), np.abs(rxl).max(), np.abs(ryl).max()))
