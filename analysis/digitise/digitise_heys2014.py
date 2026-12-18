"""Digitisation of Heys et al. (2014) Figure 4B and 4C (published data).

Digitisation of Heys, Rangarajan and Dombeck (2014, Neuron 84:1079) Figure 4B and 4C, the distance dependence of grid-cell pair
correlations (used by `heys_forward.py` and Figures 4B to 4E and S9D to S9F; Methods, Re-plotted published data).

Sources: the publisher's PDF of the paper, page 6 (Neuron page 1084), where Figure 4 is one embedded raster image (JPEG, 2043 x 803 px,
300 dpi), and the supplementary PDF, page 6, where Figure S4A and S4B are fully vector and replot the same grid-cell curve (S4A) and
the same three grid-cell bars (S4B). The vector figures serve as a high-precision cross-check and as an additional exact series. The
PDFs are not distributed with this repository; put them in the folder named by ARTICLES_DIR (default `articles/`) under the file names
`Heys The Functional Micro-organization of Grid Cells Revealed by.pdf` and `Heys (2014) SI.pdf`.
Raster method: extract the native JPEG from the PDF (no resampling), calibrate on the drawn tick marks, track the thick black line (30 um
moving average) and the red shuffle band, and measure bar edges and error-bar caps with sub-pixel edge integration.
Vector method: PyMuPDF `page.get_drawings()`; tick strokes give the calibration and path vertices give the data.
Outputs, in `published/` under OUT_DIR (the deposited files in `data/published/` are not overwritten): `heys2014_fig4b.csv`, `heys2014_fig4c.csv`, their provenance files and overlay images.
Command (from the repository root; needs pymupdf and Pillow):
    ARTICLES_DIR=<folder of the publisher PDFs> python analysis/digitise/digitise_heys2014.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import csv, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pymupdf
from source_quotes import HEYS2014
from PIL import Image
from scipy import ndimage as ndi

ART = os.path.join(os.environ.get("ARTICLES_DIR", "articles"), "")      # folder holding the publishers' PDFs (not deposited)
HEYS = ART + "Heys The Functional Micro-organization of Grid Cells Revealed by.pdf"
SIPDF = ART + "Heys (2014) SI.pdf"
OUT = os.path.join(paths.OUT_DIR, "published"); os.makedirs(OUT, exist_ok=True)   # not data/published/, which holds the deposited values

# ========================================================================= helpers
def col_is(d, ref, tol=0.01):
    c = d.get("color")
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, ref))


def fill_is(d, ref, tol=0.01):
    c = d.get("fill")
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, ref))


def linfit(xs, ys):
    a, b = np.polyfit(xs, ys, 1)
    res = np.array(ys) - (a * np.array(xs) + b)
    return a, b, res


def num_spans(page, box):
    """numeric text spans (text layer) inside box -> list of (value, cx, cy)"""
    out = []
    for blk in page.get_text("dict", clip=pymupdf.Rect(*box))["blocks"]:
        if blk["type"] != 0:
            continue
        for ln in blk["lines"]:
            for sp in ln["spans"]:
                t = sp["text"].strip().replace("−", "-")
                try:
                    v = float(t)
                except ValueError:
                    continue
                r = sp["bbox"]
                out.append((v, 0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3])))
    return out


# ========================================================================= 1. VECTOR: SI Figure S4A and S4B
si = pymupdf.open(SIPDF)
sp6 = si[5]
sdr = sp6.get_drawings()

# ---- S4A axes ticks (panel A lies in x<260, y<260)
A_BOX = (95, 95, 262, 262)
def in_box(d, box):
    r = d["rect"]
    return r.x0 >= box[0] - .05 and r.x1 <= box[2] + .05 and r.y0 >= box[1] - .05 and r.y1 <= box[3] + .05
dA = [d for d in sdr if in_box(d, A_BOX)]
BLK = (0.0, 0.0, 0.0)
xticks_A = sorted(d["rect"].x0 for d in dA if d["type"] == "s" and col_is(d, BLK) and abs(d["width"] - 0.5) < 0.01
                  and abs(d["rect"].x1 - d["rect"].x0) < 0.02 and abs(d["rect"].y1 - d["rect"].y0 - 2.16) < 0.05)
yticks_A = sorted((d["rect"].y0 for d in dA if d["type"] == "s" and col_is(d, BLK) and abs(d["width"] - 0.5) < 0.01
                   and abs(d["rect"].y1 - d["rect"].y0) < 0.02 and abs(d["rect"].x1 - d["rect"].x0 - 2.16) < 0.05), reverse=True)
assert len(xticks_A) == 5 and len(yticks_A) == 3, (xticks_A, yticks_A)
xvals_A = [50, 100, 150, 200, 250]; yvals_A = [0.0, 0.1, 0.2]
# tick-label check against the text layer of the SI PDF
for xp, xv in zip(xticks_A, xvals_A):
    lab = [s for s in num_spans(sp6, (xp - 8, 241, xp + 8, 252)) if abs(s[1] - xp) < 4]
    assert lab and abs(lab[0][0] - xv) < 1e-9, ("S4A x label mismatch", xp, xv, lab)
for yp, yv in zip(yticks_A, yvals_A):
    lab = [s for s in num_spans(sp6, (85, yp - 6, 107, yp + 6)) if abs(s[2] - yp) < 4]
    assert lab and abs(lab[0][0] - yv) < 1e-9, ("S4A y label mismatch", yp, yv, lab)
axA, bxA, rxA = linfit(xticks_A, xvals_A)       # um = axA*x_pt + bxA
ayA, byA, ryA = linfit(yticks_A, yvals_A)       # value = ayA*y_pt + byA
XA = lambda x: axA * x + bxA
YA = lambda y: ayA * y + byA
# the x-axis origin (0 um) sits at the y-axis line x=108.37 and the axis bottom at y=240.46 is -0.05 (checked below)
axis_A = [d for d in dA if d["type"] == "s" and col_is(d, BLK) and abs(d["width"] - 0.75) < 0.01 and len(d["items"]) == 3][0]
x_origin_pt = axis_A["rect"].x0; y_bottom_pt = axis_A["rect"].y1
A_origin_check = dict(x_at_yaxis_um=XA(x_origin_pt), y_at_xaxis_value=YA(y_bottom_pt))

DARK = (0.137, 0.122, 0.125)      # grid-cell series colour in S4A
GRYBAR = (0.427, 0.431, 0.443)    # grid-cell error bars in S4A
thick = [d for d in dA if d["type"] == "s" and col_is(d, DARK) and abs(d["width"] - 1.0) < 0.01 and len(d["items"]) >= 200]
thin = [d for d in dA if d["type"] == "s" and col_is(d, DARK) and abs(d["width"] - 0.5) < 0.01 and 20 <= len(d["items"]) <= 30]
assert len(thick) == 1 and len(thin) == 1


def poly(d):
    P = []
    for it in d["items"]:
        assert it[0] == "l"
        if not P:
            P.append((it[1].x, it[1].y))
        P.append((it[2].x, it[2].y))
    return np.array(P)


PT = poly(thick[0])           # 242 points: 241 true (20..260 um) + 1 duplicated end point clipped at the axis end
PT = PT[:241]
PN = poly(thin[0])            # 25 vertices; the last one is the line clipped at the right axis limit
bars_A = [d for d in dA if d["type"] == "s" and col_is(d, GRYBAR) and abs(d["width"] - 0.5) < 0.01 and len(d["items"]) >= 100]
V = []
for d in bars_A:
    for it in d["items"]:
        x0, y0, x1, y1 = it[1].x, it[1].y, it[2].x, it[2].y
        if abs(x0 - x1) < 1e-4:
            V.append((x0, min(y0, y1), max(y0, y1)))
V.sort()
assert len(V) == 241
vx = np.array([v[0] for v in V]); vtop = np.array([v[1] for v in V]); vbot = np.array([v[2] for v in V])
assert np.max(np.abs(PT[:, 0] - vx)) < 0.02
bar_mid_dev_pt = float(np.max(np.abs(PT[:, 1] - 0.5 * (vtop + vbot))))
A_um_nominal = np.arange(20, 261)
A_y = YA(PT[:, 1]); A_lo = YA(vbot); A_hi = YA(vtop)           # lo = value at lower end of bar
A_x_actual = XA(PT[:, 0])
thin_x = XA(PN[:, 0]); thin_y = YA(PN[:, 1])
thin_keep = np.arange(len(PN)) < len(PN) - 1                 # drop the clipped end vertex
# the clipped end vertex check
thin_clip_x = float(thin_x[-1])

# ---- S4B
B_BOX = (322, 120, 525, 265)
dB = [d for d in sdr if in_box(d, B_BOX)]
ytick_seg = [d for d in dB if d["type"] == "s" and col_is(d, BLK) and len(d["items"]) == 7][0]
yt_B = sorted([it[1].y for it in ytick_seg["items"]])               # top (0.25) to bottom (-0.05)
yv_B = [0.25, 0.20, 0.15, 0.10, 0.05, 0.0, -0.05]
for yp, yv in zip(yt_B, yv_B):
    lab = [s for s in num_spans(sp6, (300, yp - 6, 330, yp + 6)) if abs(s[2] - yp) < 4]
    assert lab and abs(lab[0][0] - yv) < 1e-9, ("S4B y label mismatch", yp, yv, lab)
ayB, byB, ryB = linfit(yt_B, yv_B)
YB = lambda y: ayB * y + byB
zero_y = yt_B[5]
rects_B = [d for d in dB if d["type"] == "f" and len(d["items"]) == 1 and d["items"][0][0] == "re"]
gridbars = sorted([d for d in rects_B if fill_is(d, (0, 0, 0))], key=lambda d: d["rect"].x0)
ngbars = sorted([d for d in rects_B if fill_is(d, (0.0, 0.125, 0.376), 0.01)], key=lambda d: d["rect"].x0)
assert len(gridbars) == 3 and len(ngbars) == 3
ebars_B = [d for d in dB if d["type"] == "s" and col_is(d, BLK) and abs(d["width"] - 0.72) < 0.01 and len(d["items"]) == 4]
assert len(ebars_B) == 6


def bar_value(d):
    r = d["rect"]
    if abs(r.y1 - zero_y) < 0.05:      # positive bar: top at y0
        return YB(r.y0), 0.5 * (r.x0 + r.x1)
    assert abs(r.y0 - zero_y) < 0.05   # negative bar: bottom at y1
    return YB(r.y1), 0.5 * (r.x0 + r.x1)


def err_for(xc):
    c = [d for d in ebars_B if abs(0.5 * (d["rect"].x0 + d["rect"].x1) - xc) < 0.3]
    assert len(c) == 1
    r = c[0]["rect"]
    return YB(r.y1), YB(r.y0)       # (lower end, upper end) in value units


groups = [("20 to 50", 20, 50), ("111 to 147", 111, 147), ("200 to 256", 200, 256)]
vec4c = []
for kind, bars in (("grid_cells", gridbars), ("nongrid_cells", ngbars)):
    for (gname, lo, hi), d in zip(groups, bars):
        val, xc = bar_value(d)
        el, eh = err_for(xc)
        vec4c.append(dict(series=f"{kind}_vector_SI_S4B", distance_group=gname, x_lo_um=lo, x_hi_um=hi, y=val, lower=el, upper=eh,
                          sem=0.5 * (eh - el), mid_dev=0.5 * (eh + el) - val))

# ========================================================================= 2. RASTER: main-paper Figure 4 (page 6)
heys = pymupdf.open(HEYS)
hp = heys[5]
imgs = [im for im in hp.get_image_info(xrefs=True) if im["width"] > 1500]
assert len(imgs) == 1
imginfo = imgs[0]
ximg = imginfo["xref"]
nat = heys.extract_image(ximg)
assert nat["ext"] == "jpeg"
im = Image.open(__import__("io").BytesIO(nat["image"])).convert("RGB")
W, H = im.size
bb = imginfo["bbox"]
dpi_native = W / ((bb[2] - bb[0]) / 72.0)
A = np.asarray(im).astype(float)
R_, G_, B_ = A[..., 0], A[..., 1], A[..., 2]
GRAY = A.mean(axis=2)
SAT = A.max(axis=2) - A.min(axis=2)
DARKNESS = (255.0 - GRAY) / 255.0


def px_to_pt(col, row):
    """pixel-centre index coordinates -> PDF page points (image fills bbox)"""
    return bb[0] + (col + 0.5) / W * (bb[2] - bb[0]), bb[1] + (row + 0.5) / H * (bb[3] - bb[1])


def centroid_1d(profile, idx, floor=0.0):
    w = np.clip(profile - floor, 0, None)
    return float((idx * w).sum() / w.sum())


# ---- panel B calibration: the axes are drawn as dark lines with inner tick marks
sub = GRAY[150:720, 840:1400] < 90
y_axis_col = int(np.argmax(sub.sum(axis=0))) + 840        # first of the 3-px axis columns
axcols = np.arange(y_axis_col - 2, y_axis_col + 4)
y_axis_x = centroid_1d(DARKNESS[150:720, axcols].mean(axis=0), axcols, 0.2)
x_axis_row_guess = int(np.argmax(sub.sum(axis=1))) + 150
# y ticks (inside, to the right of the axis): columns axis+3 .. axis+8
tcols = slice(int(y_axis_x) + 3, int(y_axis_x) + 8)
prof = DARKNESS[150:720, tcols].mean(axis=1)
rows = np.where(prof > 0.35)[0] + 150
grp = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
yt_raw = []
for g in grp:
    if len(g) == 0:
        continue
    rr = np.arange(g[0] - 2, g[-1] + 3)
    yt_raw.append(centroid_1d(DARKNESS[rr, tcols].mean(axis=1), rr, 0.05))
yt_raw = [v for v in yt_raw if v < 700]
assert len(yt_raw) == 7, yt_raw
yv_Br = [0.25, 0.20, 0.15, 0.10, 0.05, 0.0, -0.05]
# x ticks (inside, above the x axis): rows axis-9 .. axis-2
rr_x = slice(x_axis_row_guess - 9, x_axis_row_guess - 1)
profx = DARKNESS[rr_x, 860:1420].mean(axis=0)
colsx = np.where(profx > 0.35)[0] + 860
gx = np.split(colsx, np.where(np.diff(colsx) > 1)[0] + 1)
xt_raw = []
for g in gx:
    if len(g) == 0:
        continue
    cc = np.arange(g[0] - 3, g[-1] + 4)
    xt_raw.append(centroid_1d(DARKNESS[rr_x, g[0] - 3:g[-1] + 4].mean(axis=0), cc, 0.05))
xt_raw = [v for v in xt_raw if v > y_axis_x + 20]
assert len(xt_raw) == 5, xt_raw
xt_B = [y_axis_x] + xt_raw                       # x = 0 sits at the y-axis line
xv_B = [0, 50, 100, 150, 200, 250]
cxB, bxB, rcB = linfit(xv_B, xt_B)                # col = cxB*um + bxB   (fit col on um)
ryB_, byB_, rrB = linfit(yt_raw, yv_Br)           # value = ryB_*row + byB_
col_of = lambda um: cxB * um + bxB
row_of = lambda v: (v - byB_) / ryB_
val_of_row = lambda r: ryB_ * r + byB_

# ---- thick black line (30-um moving average)
black = (GRAY < 55) & (SAT < 45)
msk = np.zeros_like(black)
msk[240:690, 905:1375] = True
msk[250:345, 1170:1375] = False        # legend text
msk[395:450, 1075:1165] = False        # '**' bar + stars
black &= msk
opened = ndi.binary_opening(black, structure=np.ones((3, 3)))


def runs_in_col(c):
    idx = np.where(opened[:, c])[0]
    if len(idx) == 0:
        return []
    return [(g[0], g[-1], g.mean()) for g in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)]


track = {}
prev = None
for c in range(int(col_of(20)) - 2, int(col_of(260)) + 3):
    rs = runs_in_col(c)
    if not rs:
        continue
    if prev is None:
        cand = [r for r in rs if 300 < r[2] < 400]
        if not cand:
            continue
        r = max(cand, key=lambda r: r[1] - r[0])
        prev = r[2]; track[c] = r[2]
    else:
        best = min(rs, key=lambda r: abs(r[2] - prev))
        if abs(best[2] - prev) < 45:
            track[c] = best[2]; prev = best[2]
r_um, r_y = [], []
for um in range(20, 261):
    c = col_of(um); c0 = int(np.floor(c)); f = c - c0
    if c0 in track and (c0 + 1) in track:
        row = (1 - f) * track[c0] + f * track[c0 + 1]
    elif int(round(c)) in track:
        row = track[int(round(c))]
    else:
        continue
    r_um.append(um); r_y.append(val_of_row(row))
r_um = np.array(r_um); r_y = np.array(r_y)

# ---- red shuffle band (thick red line = 30-um moving average of the shuffled data)
red = np.clip(R_ - np.maximum(G_, B_), 0, None)
redmask = red > 60
s_um, s_y = [], []
for um in range(20, 261):
    c = col_of(um); c0 = int(np.floor(c)); f = c - c0
    allrows = np.concatenate([np.where(redmask[420:640, cc])[0] + 420 for cc in (c0, c0 + 1)])
    if len(allrows) == 0:
        continue
    med = np.median(allrows)
    ww, rr = [], []
    for cc in (c0, c0 + 1):
        for r_ in range(int(med) - 8, int(med) + 9):
            ww.append(red[r_, cc]); rr.append(r_)
    ww = np.array(ww); rr = np.array(rr)
    ww = np.where(ww > 30, ww, 0)
    s_um.append(um); s_y.append(val_of_row((rr * ww).sum() / ww.sum()))
s_um = np.array(s_um); s_y = np.array(s_y)

# ---- raster-vs-vector comparison (thick line)
vmap = dict(zip(A_um_nominal.tolist(), A_y))
d1 = np.array([y - vmap[int(u)] for u, y in zip(r_um, r_y)])


def smooth_nan(x, w):
    k = np.ones(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.convolve(np.nan_to_num(x), k, "same") / np.convolve((~np.isnan(x)).astype(float), k, "same")


def full_series(um, y):
    out = np.full(241, np.nan)
    out[um - 20] = y
    return out


Rf = full_series(r_um, r_y); Vf = np.where(np.isnan(Rf), np.nan, A_y)
cmp_stats = {}
for w in (1, 3, 5, 9, 15):
    dd = (smooth_nan(Rf, w) - smooth_nan(Vf, w))
    dd = dd[~np.isnan(Rf)]
    cmp_stats[f"window_{w}_um"] = dict(mean=float(np.mean(dd)), rms=float(np.sqrt(np.mean(dd ** 2))), max_abs=float(np.max(np.abs(dd))))
corr = float(np.corrcoef(r_y, A_y[r_um - 20])[0, 1])
# x-shift scan (calibration check): shift the vector curve by dx um and find the minimum rms
shifts = np.arange(-2.0, 2.01, 0.1)
rms_sh = []
for s in shifts:
    vv = np.interp(r_um + s, A_um_nominal, A_y)
    rms_sh.append(float(np.sqrt(np.mean((r_y - vv) ** 2))))
best_shift = float(shifts[int(np.argmin(rms_sh))])
rms_at_zero = float(rms_sh[int(np.argmin(np.abs(shifts)))])
rms_min = float(np.min(rms_sh))
shift_scan = {f"{sh:+.1f}": round(r, 5) for sh, r in zip(shifts, rms_sh) if abs(sh * 5 - round(sh * 5)) < 1e-9 and abs(sh) <= 1.0}

# ---- thin line check: do the vector-predicted vertices fall on dark pixels in the main-paper raster?
thin_hits = []
for x_um, y_v in zip(thin_x[thin_keep], thin_y[thin_keep]):
    c, r = col_of(x_um), row_of(y_v)
    win = GRAY[int(round(r)) - 2:int(round(r)) + 3, int(round(c)) - 2:int(round(c)) + 3]
    thin_hits.append(float(win.min()))
thin_on_dark = float(np.mean(np.array(thin_hits) < 90))

# ---- panel C
dark_c = DARKNESS
sub = GRAY[80:720, 1480:2043] < 105
cax = int(np.argmax(sub.sum(axis=0))) + 1480
tcols_c = slice(cax + 3, cax + 12)
prof = dark_c[80:720, tcols_c].mean(axis=1)
rows = np.where(prof > 0.4)[0] + 80
grp = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
yt_c = []
for g in grp:
    if len(g) == 0:
        continue
    rr = np.arange(g[0] - 3, g[-1] + 4)
    yt_c.append(centroid_1d(dark_c[rr, tcols_c].mean(axis=1), rr, 0.08))
assert len(yt_c) == 7, yt_c
yv_c = [0.25, 0.20, 0.15, 0.10, 0.05, 0.0, -0.05]
ayC, byC, ryC = linfit(yt_c, yv_c)
YC = lambda r: ayC * r + byC
zero_row_c = yt_c[5]


def bar_columns():
    up = np.zeros(W, int); dn = np.zeros(W, int)
    zr = int(round(zero_row_c))
    for x in range(cax + 10, W):
        r = zr - 3
        while r > 0 and dark_c[r, x] > 0.7:
            r -= 1
        up[x] = zr - 3 - r
        r = zr + 4
        while r < H and dark_c[r, x] > 0.7:
            r += 1
        dn[x] = r - zr - 4

    def rng(arr, thr):
        xs = np.where(arr > thr)[0]
        if len(xs) == 0:
            return []
        return [(int(g[0]), int(g[-1])) for g in np.split(xs, np.where(np.diff(xs) > 1)[0] + 1) if g[-1] - g[0] > 30]
    return rng(up, 12), rng(dn, 6)


posb, negb = bar_columns()
assert len(posb) == 2 and len(negb) == 1, (posb, negb)
bars_raster = [posb[0], negb[0], posb[1]]          # left to right: 20-50 (+), 111-147 (-), 200-256 (+)


def cap_rows(xc, r0=100, r1=700):
    cols = list(range(xc - 12, xc - 3)) + list(range(xc + 4, xc + 13))
    prof = dark_c[r0:r1, cols].mean(axis=1)
    rws = np.where(prof > 0.35)[0]
    out = []
    for g in np.split(rws, np.where(np.diff(rws) > 1)[0] + 1):
        if len(g) == 0:
            continue
        rr = np.arange(r0 + g[0] - 2, r0 + g[-1] + 3)
        out.append(centroid_1d(dark_c[rr][:, cols].mean(axis=1), rr, 0.0))
    return out


ras4c = []
for (gname, lo, hi), (x0, x1) in zip(groups, bars_raster):
    xc = (x0 + x1) / 2.0
    flank = list(range(x0 + 8, int(xc) - 8)) + list(range(int(xc) + 8, x1 - 8))
    prof = dark_c[:, flank].mean(axis=1)
    if gname != "111 to 147":
        r = int(zero_row_c) - 8
        while prof[r] > 0.5:
            r -= 1
        a, b = r - 5, r + 5
        edge = (a - 0.5) + np.sum(1 - prof[a:b + 1])           # top edge, continuous row coordinate
        val = YC(edge)
        caps = [c for c in cap_rows(int(round(xc)), 100, int(zero_row_c) - 20) if c < edge - 3]
        cap = max(caps)                                         # lowest cap above the bar top
        sem = YC(cap) - val
        ras4c.append(dict(series="grid_cells_raster_main", distance_group=gname, x_lo_um=lo, x_hi_um=hi, y=val, sem=sem,
                          lower=val - sem, upper=val + sem, edge_row=edge, cap_row=cap, bar_cols=(x0, x1)))
    else:
        r = int(zero_row_c) + 10
        while prof[r] > 0.5:
            r += 1
        a, b = r - 5, r + 5
        edge = (a - 0.5) + np.sum(prof[a:b + 1])               # bottom edge
        val = YC(edge)
        caps = cap_rows(int(round(xc)), int(zero_row_c) - 60, int(zero_row_c) + 90)
        caps = [c for c in caps if abs(c - zero_row_c) > 6 and c < edge - 3 or c > edge + 8]
        top_cap, bot_cap = min(caps), max(caps)
        upper, lower = YC(top_cap), YC(bot_cap)
        ras4c.append(dict(series="grid_cells_raster_main", distance_group=gname, x_lo_um=lo, x_hi_um=hi, y=val, sem=0.5 * (upper - lower),
                          lower=lower, upper=upper, edge_row=edge, cap_rows=(top_cap, bot_cap), bar_cols=(x0, x1),
                          mid_dev=0.5 * (upper + lower) - val))

# ========================================================================= 3. write CSVs
with open(os.path.join(OUT, "heys2014_fig4b.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x_um", "y", "series", "lower", "upper"])
    for u, y in zip(r_um, r_y):
        w.writerow([int(u), f"{y:.5f}", "grid_movavg30_raster_main", "", ""])
    for u, y in zip(s_um, s_y):
        w.writerow([int(u), f"{y:.5f}", "shuffle_movavg30_raster_main", "", ""])
    for u, y, lo, hi in zip(A_um_nominal, A_y, A_lo, A_hi):
        w.writerow([int(u), f"{y:.5f}", "grid_movavg30_vector_SI_S4A", f"{lo:.5f}", f"{hi:.5f}"])
    for u, y in zip(thin_x[thin_keep], thin_y[thin_keep]):
        w.writerow([f"{u:.2f}", f"{y:.5f}", "grid_bin10_vector_SI_S4A", "", ""])

with open(os.path.join(OUT, "heys2014_fig4c.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["distance_group_um", "x_lo_um", "x_hi_um", "y", "series", "lower", "upper", "sem"])
    for rec in ras4c + [v for v in vec4c if v["series"].startswith("grid")] + [v for v in vec4c if v["series"].startswith("nongrid")]:
        w.writerow([rec["distance_group"], rec["x_lo_um"], rec["x_hi_um"], f"{rec['y']:.5f}", rec["series"],
                    f"{rec['lower']:.5f}", f"{rec['upper']:.5f}", f"{rec['sem']:.5f}"])

# ========================================================================= 4. provenance
def r5(x):
    return [round(float(v), 4) for v in x]

# 4C raster vs vector differences
c_diff = []
for r_, v_ in zip(ras4c, [v for v in vec4c if v["series"].startswith("grid")]):
    c_diff.append(dict(group=r_["distance_group"], d_y=r_["y"] - v_["y"], d_sem=r_["sem"] - v_["sem"]))

prov_b = dict(
    figure="Heys, Rangarajan & Dombeck 2014, Neuron 84:1079-1090, Figure 4B",
    file=os.path.basename(HEYS), pdf_path=HEYS, pdf_page_1based=6, journal_page=1084, panel="4B",
    vector_source=dict(file=os.path.basename(SIPDF), pdf_path=SIPDF, pdf_page_1based=6, si_printed_page=5, panels="Figure S4A (grid-cell + non-grid curves, vector) and S4B (bars, vector)"),
    error_statistic_note="the 4B legend and the SI S4A legend both say the light gray band is SEM, whereas Methods p.1088 says all figure data are mean +- SD except Figs 4C, S2C, S4B (SEM). "
                         "The legend reading (SEM) is the plausible one: a band half-width of ~0.03 around correlations whose pair-to-pair spread is of order 0.3 requires n of order 100 pairs per window.",
    legend_text_summary="mean pairwise correlation of mean track firing patterns vs distance between grid-cell pairs, all 16 imaging fields; thick dark line = 30-um moving average "
                        "with light bands (SEM per legend); thin dark line = 10-um bins; red = shuffled data",
    raster_method=dict(
        description="Figure 4 is a single embedded JPEG (xref %d, %dx%d px, %.0f dpi native). Extracted losslessly from the PDF (no resampling); digitised on the native pixels. "
                    "Rendering the page at 600 dpi would only interpolate this 300-dpi bitmap, so no extra information is gained." % (ximg, W, H, dpi_native),
        axes="inner tick marks of the drawn axes located by darkness-weighted centroids; x=0 sits on the y-axis line",
        thick_black_line="dark pixels (gray<55, neutral) -> 3x3 binary opening removes the thin binned line -> column-wise run tracking with continuity -> centroid per column, "
                         "linear interpolation to integer um; %d of 241 integer-um positions recovered, the others are hidden under the red shuffle band and are omitted (not interpolated)" % len(r_um),
        raster_thick_line_missing_um=sorted(set(range(20, 261)) - set(int(u) for u in r_um)),
        shuffle="red-ness (R - max(G,B) > 60) per column, centre of the thick red/orange band (+-8 px around the column median) by redness-weighted centroid; thin red binned line not digitised",
        not_digitised_from_raster="the 10-um thin black line and the SEM band: both are exactly available from the vector SI S4A (series *_vector_SI_S4A); the raster band is drawn "
                                  "as 1-um error bars with +-3.2 um wide caps, so a raster envelope would be biased outwards",
    ),
    calibration=dict(
        x_ticks_px=r5(xt_B), x_ticks_um=xv_B, y_ticks_px=r5(yt_raw), y_ticks_value=yv_Br,
        x_fit=dict(px_per_um=cxB, offset_px=bxB, max_abs_residual_px=float(np.abs(rcB).max())),
        y_fit=dict(value_per_px=ryB_, offset=byB_, max_abs_residual_value=float(np.abs(rrB).max()), px_per_0p05=0.05 / abs(ryB_)),
        tick_labels="read by eye from the figure: x 0,50,...,250 ; y -0.05,0,0.05,...,0.25",
    ),
    series=dict(
        grid_movavg30_raster_main="thick black line = moving average over a 30 um window centred on each micron for distances >20 um (Methods p.1088); integer um 20..260",
        shuffle_movavg30_raster_main="thick red line = same procedure on the shuffled data (1,000 shuffles); lower/upper not given",
        grid_movavg30_vector_SI_S4A="exact 241 vertices (20..260 um) of the grid-cell thick line in SI Fig S4A; lower/upper = ends of the light-gray SEM bars drawn at each micron "
                                    "(legend: 'light bands depicting SEM'); x given as nominal integer um (path x deviates <=%.3f um)" % float(np.max(np.abs(A_x_actual - A_um_nominal))),
        grid_bin10_vector_SI_S4A="exact vertices of the thin dark line in SI S4A (24 vertices; the 25th vertex in the PDF is the line clipped at the right axis limit, x=%.2f um, dropped); "
                                 "x as plotted: %.2f + %.3f k um (k=0..23), i.e. a step of %.3f um, not exactly 10 um" % (thin_clip_x, thin_x[0], np.mean(np.diff(thin_x[thin_keep])), np.mean(np.diff(thin_x[thin_keep]))),
    ),
    vector_calibration_SI_S4A=dict(
        x_ticks_pt=r5(xticks_A), x_ticks_um=xvals_A, y_ticks_pt=r5(yticks_A), y_ticks_value=yvals_A,
        x_fit_max_abs_residual_um=float(np.abs(rxA).max()), y_fit_max_abs_residual=float(np.abs(ryA).max()), origin_check=A_origin_check,
        label_check="tick labels matched against the SI PDF text layer (S4A x: 50..250; y: 0, 0.1, 0.2)",
        line_vs_errorbar_centre_max_dev_pt=bar_mid_dev_pt,
    ),
    cross_check_raster_vs_vector=dict(
        thick_line=cmp_stats, pearson_r=corr, n_compared=int(len(r_um)),
        x_shift_scan=dict(rms_vs_shift_um=shift_scan, rms_at_zero=rms_at_zero, rms_min_within_2um=rms_min, argmin_um=best_shift,
                          reading="W-shaped (minima at about -0.4 and +0.2..0.4 um, local maximum at 0): the 4-px stroke averages neighbouring micrometres, so a +-0.3 um blur lowers the rms; "
                                  "there is no systematic x offset above ~0.4 um (0.7 px); the 5-tick and 6-tick x calibrations differ by <=0.04 px"),
        interpretation="mean difference ~0 and r=%.4f across independent calibrations: the main-paper Fig 4B thick line and the SI S4A grid-cell line are the same data. "
                       "The residual rms at 1 um (%.4f) is the raster resolution limit: the vector line jitters by rms %.4f between neighbouring micrometres, which a 4-px wide "
                       "stroke sampled every 1.86 px cannot resolve." % (corr, cmp_stats['window_1_um']['rms'], float(np.sqrt(np.mean(np.diff(A_y) ** 2)))),
        thin_line_vertices_on_dark_pixels_in_main_raster=dict(fraction=thin_on_dark, n=int(thin_keep.sum()), criterion="min gray<90 within +-2 px of the vector vertex mapped through the main-figure calibration"),
    ),
    estimated_digitisation_error=dict(
        raster_thick_line_value="1 sigma ~ %.4f for a single 1-um value (rms vs exact vector), ~%.4f for 5-um averages, ~%.4f for 15-um averages; no bias (mean %.1e)" % (
            cmp_stats['window_1_um']['rms'], cmp_stats['window_5_um']['rms'], cmp_stats['window_15_um']['rms'], cmp_stats['window_1_um']['mean']),
        raster_thick_line_x="<= 0.4 um (tick centroid residual %.2f px = %.2f um; shift scan against the vector curve is flat within +-0.4 um, see x_shift_scan)" % (float(np.abs(rcB).max()), float(np.abs(rcB).max() / cxB)),
        raster_shuffle_value="~0.0015 (2 px; band centre; thin red line and black line crossings add up to ~1 px)",
        vector_series="<= 2e-5 in value, <= 0.02 um in x (path rounding 0.01 pt)",
    ),
    shuffle_summary=dict(mean=float(s_y.mean()), min=float(s_y.min()), max=float(s_y.max()), n=int(len(s_y))),
    source_statistic_definitions={k: v for k, v in HEYS2014.items() if k in ("citation", "fig4B_quantity_and_inclusion", "fig4B_moving_average_bins_shuffle", "dataset_sizes_fov", "SI")},
    script="scripts/digitise_heys2014.py",
)
prov_c = dict(
    figure="Heys, Rangarajan & Dombeck 2014, Neuron 84:1079-1090, Figure 4C",
    vector_source=dict(file=os.path.basename(SIPDF), pdf_path=SIPDF, pdf_page_1based=6, si_printed_page=5, panels="Figure S4B (bars, vector)"),
    file=os.path.basename(HEYS), pdf_path=HEYS, pdf_page_1based=6, journal_page=1084, panel="4C (bars: mean track firing pattern correlation of grid-cell pairs separated by 20-50, 111-147, 200-256 um; error bars SEM)",
    raster_method=dict(
        description="same embedded 300-dpi JPEG as Fig 4B. Bar tops (or the bottom for the negative bar) located by sub-pixel edge integration of the pixel coverage across the "
                    "white/black transition, averaged over the bar flanks (excluding the error-bar stem); error-bar cap rows by darkness-weighted centroid.",
    ),
    vector_cross_check="SI Figure S4B (vector) plots the same grid-cell bars (black) and, in navy, the non-grid-cell bars at the same three distance groups; "
                       "its y axis and rectangles were read exactly (7 y ticks, labels matched to the SI text layer).",
    calibration=dict(
        y_ticks_px=r5(yt_c), y_ticks_value=yv_c, y_fit=dict(value_per_px=ayC, offset=byC, px_per_0p05=0.05 / abs(ayC), max_abs_residual_value=float(np.abs(ryC).max())),
        zero_row_px=float(zero_row_c), tick_labels="read by eye: 0.25 ... -0.05 (step 0.05)",
    ),
    vector_calibration_SI_S4B=dict(y_ticks_pt=r5(yt_B), y_ticks_value=yv_B, y_fit=dict(value_per_pt=ayB, offset=byB, max_abs_residual=float(np.abs(ryB).max()))),
    error_bar_semantics="Methods: 'where error represents SEM' for Fig 4C, S2C, S4B (p.1088); legend 4C: 'Error bars indicate SEM'. Positive bars show only the upper half of the bar; sem = cap - bar top.",
    results=[dict(**{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in rec.items() if k in ("series", "distance_group", "x_lo_um", "x_hi_um", "y", "sem", "lower", "upper")}) for rec in ras4c + vec4c],
    raster_minus_vector_grid_bars=[dict(group=c["group"], d_y=round(c["d_y"], 5), d_sem=round(c["d_sem"], 5)) for c in c_diff],
    estimated_digitisation_error=dict(
        raster_bar_value="<= 2e-4 (max |raster - vector| = %.1e); 1 px = %.1e" % (max(abs(c['d_y']) for c in c_diff), abs(ayC)),
        raster_sem="<= 1e-3 (max |raster - vector| = %.1e)" % max(abs(c['d_sem']) for c in c_diff),
        vector_series="<= 1e-4 (path rounding 0.01 pt = 2.3e-5)"),
    source_statistic_definitions={k: v for k, v in HEYS2014.items() if k in ("citation", "fig4B_quantity_and_inclusion", "fig4C_bars", "dataset_sizes_fov", "SI")},
    script="scripts/digitise_heys2014.py",
)

# ========================================================================= 5. overlays
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_overlay(col0, row0, col1, row1, fname, draw, figscale=150):
    x0, y0 = px_to_pt(col0 - 0.5, row0 - 0.5)
    x1, y1 = px_to_pt(col1 - 0.5, row1 - 0.5)
    clip = pymupdf.Rect(x0, y0, x1, y1)
    pix = hp.get_pixmap(dpi=600, clip=clip)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    fig = plt.figure(figsize=(pix.width / figscale, pix.height / figscale), dpi=figscale)
    axp = fig.add_axes([0, 0, 1, 1])
    axp.imshow(img, extent=(clip.x0, clip.x1, clip.y1, clip.y0), interpolation="lanczos")
    draw(axp)
    axp.set_xlim(clip.x0, clip.x1); axp.set_ylim(clip.y1, clip.y0); axp.axis("off")
    fig.savefig(os.path.join(OUT, fname), dpi=figscale); plt.close(fig)


def pp(col, row):
    return px_to_pt(col, row)


def draw_b(axp):
    # exact vector S4A thick line mapped through the MAIN-figure calibration
    xs, ys = [], []
    for u, y in zip(A_um_nominal, A_y):
        xs.append(pp(col_of(u), row_of(y))[0]); ys.append(pp(col_of(u), row_of(y))[1])
    axp.plot(xs, ys, "-", color="#00c8ff", lw=0.35, alpha=0.95, label="SI S4A vector (mapped)")
    xs, ys = zip(*[pp(col_of(u), row_of(y)) for u, y in zip(thin_x[thin_keep], thin_y[thin_keep])])
    axp.plot(xs, ys, "s", mfc="none", mec="#ffd000", ms=3.5, mew=0.6)
    xs, ys = zip(*[pp(col_of(u), row_of(y)) for u, y in zip(r_um, r_y)])
    axp.plot(xs, ys, "o", mfc="none", mec="#00e000", ms=2.6, mew=0.5)
    xs, ys = zip(*[pp(col_of(u), row_of(y)) for u, y in zip(s_um, s_y)])
    axp.plot(xs, ys, "o", mfc="none", mec="#ff00ff", ms=2.6, mew=0.5)
    # calibration ticks
    for um, c in zip(xv_B, xt_B):
        px_, py_ = pp(c, x_axis_row_guess)
        axp.plot([px_], [py_], "+", color="#ff8800", ms=9, mew=1.1)
        axp.text(px_, py_ + 7, f"{um}", color="#ff8800", fontsize=7, ha="center", va="top", fontweight="bold")
    for v, r in zip(yv_Br, yt_raw):
        px_, py_ = pp(y_axis_x, r)
        axp.plot([px_], [py_], "+", color="#ff8800", ms=9, mew=1.1)
        axp.text(px_ - 6, py_, f"{v:g}", color="#ff8800", fontsize=7, ha="right", va="center", fontweight="bold")


def draw_c(axp):
    for rec, (x0, x1) in zip(ras4c, bars_raster):
        edge = rec["edge_row"]
        xa, ya = pp(x0 - 0.5, edge); xb, _ = pp(x1 + 0.5, edge)
        axp.plot([xa, xb], [ya, ya], "-", color="#00e000", lw=0.7)
        xc = pp(0.5 * (x0 + x1), 0)[0]
        if "cap_row" in rec:
            cy = pp(0, rec["cap_row"])[1]
            axp.plot([xc - 3.5, xc + 3.5], [cy, cy], "-", color="#ff00ff", lw=0.7)
        else:
            for cr in rec["cap_rows"]:
                cy = pp(0, cr)[1]
                axp.plot([xc - 3.5, xc + 3.5], [cy, cy], "-", color="#ff00ff", lw=0.7)
    # exact SI S4B values (grid bars) mapped through the main-figure calibration
    for rec, (x0, x1) in zip([v for v in vec4c if v["series"].startswith("grid")], bars_raster):
        row = (rec["y"] - byC) / ayC
        xa, ya = pp(x0 - 0.5, row); xb, _ = pp(x1 + 0.5, row)
        axp.plot([xa, xb], [ya, ya], "--", color="#00c8ff", lw=0.6)
        xc = pp(0.5 * (x0 + x1), 0)[0]
        for val in (rec["lower"], rec["upper"]):
            cy = pp(0, (val - byC) / ayC)[1]
            axp.plot([xc - 5, xc + 5], [cy, cy], "--", color="#ffd000", lw=0.6)
    for v, r in zip(yv_c, yt_c):
        px_, py_ = pp(cax, r)
        axp.plot([px_], [py_], "+", color="#ff8800", ms=9, mew=1.1)
        axp.text(px_ - 6, py_, f"{v:g}", color="#ff8800", fontsize=7, ha="right", va="center", fontweight="bold")


render_overlay(740, 150, 1400, 720, "heys2014_fig4b_overlay.png", draw_b)
render_overlay(1490, 90, 2040, 800, "heys2014_fig4c_overlay.png", draw_c)

prov_b["overlay_legend"] = ("orange + = calibration ticks; green circles = raster thick line; magenta circles = raster shuffle; "
                            "cyan line and yellow squares = exact SI S4A thick/thin lines mapped through the main-figure calibration (should sit on the drawn black lines)")
prov_c["overlay_legend"] = ("orange + = calibration ticks; green line = raster bar edge; magenta ticks = raster error-bar caps; "
                            "cyan dashed = exact SI S4B bar value, yellow dashed = exact SI S4B error-bar ends (bar value -/+ SEM; the lower half is not drawn on positive bars), "
                            "mapped through the main-figure calibration")
with open(os.path.join(OUT, "heys2014_fig4b_provenance.json"), "w") as f:
    json.dump(prov_b, f, indent=2, default=float)
with open(os.path.join(OUT, "heys2014_fig4c_provenance.json"), "w") as f:
    json.dump(prov_c, f, indent=2, default=float)

# ========================================================================= console summary
print("native image", W, H, "dpi", dpi_native, "xref", ximg, "bbox", [round(v, 3) for v in bb])
print("4B x fit px/um %.4f off %.3f resid %.2f px | y fit value/px %.6f off %.5f resid %.1e (px/0.05=%.3f)" % (cxB, bxB, np.abs(rcB).max(), ryB_, byB_, np.abs(rrB).max(), 0.05 / abs(ryB_)))
print("raster thick: %d/241 recovered; compare:" % len(r_um), json.dumps(cmp_stats))
print("corr %.4f ; shift scan rms@0 %.5f min %.5f at %.1f um ; thin vertices on dark: %.2f" % (corr, rms_at_zero, rms_min, best_shift, thin_on_dark))
print("shuffle mean %.4f min %.4f max %.4f" % (s_y.mean(), s_y.min(), s_y.max()))
print("4C y fit px/0.05 %.3f resid %.1e zero row %.2f" % (0.05 / abs(ayC), np.abs(ryC).max(), zero_row_c))
for r_ in ras4c:
    print("raster 4C", r_["distance_group"], "y=%.5f sem=%.5f lower=%.5f upper=%.5f" % (r_["y"], r_["sem"], r_["lower"], r_["upper"]))
for v_ in vec4c:
    print("vector S4B", v_["series"], v_["distance_group"], "y=%.5f sem=%.5f mid_dev=%.1e" % (v_["y"], v_["sem"], v_["mid_dev"]))
print("A origin check", A_origin_check, "bar-mid dev (pt)", bar_mid_dev_pt)
print("thin x spacing:", np.round(np.diff(thin_x[thin_keep])[:5], 3), "clip x", thin_clip_x)
