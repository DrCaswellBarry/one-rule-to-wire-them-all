"""Redraws Figure 3A and 3B, with the other panels of the same page, from the saved records.

Serves Figure 3 (Results, "Properties of the sheet determine which attractor forms and how complex it can be"; STAR Methods, "Ceiling of the sheet"). The paper's
panels A and B are the saved image records/fig3_AB.png, not the output of this script: the rows of this script's page that correspond to A and B
(rows 0 to 734) differ from the saved image in about 0.1% of pixels (see README.md). Panels:
  A  Six kinds of start end as bands, a hexagonal lattice or a mosaic: example final states at loop gain 1.1 for each kind of start,
     from the 240 runs of the ceiling (5 loop gains x 4 response asymmetries x 12 starts; open_basin.json, basin_finals.npz,
     pattern_complexity_local.json).
  B  The number of waves in windows 3 wavelengths across, in the final states of the ceiling runs: 60 for each response asymmetry
     (5 loop gains x 6 starts x 2 seeds), 240 in all.
  C  Betti numbers (loops, cavities) of every learned network under every analysis setting (tableS4_topology.csv).
  D  The three-dimensional case: two runs in a volume 10 wavelengths across (open3d_travel_big_*).
  E  Abrupt onset: the pattern amplitude against loop gain (ramp_panel.json).
Panels C to E are not in the paper's Figure 3 as drawn here (C is Figure 2D, E is Figure 3C, and D is Figure S8E).
Inputs: the records named above and data/records/open3d_travel/. Environment variables: D3_DIR (folder of the open3d_travel runs),
TABLE_S4 (an alternative Table S4 csv), RAMP_PANEL (an alternative ramp_panel.json).
Outputs: out/fig3_v17.png, out/fig3_v17.pdf and out/fig3_v17.log (layout checks, fonts and overlaps of the texts drawn).
Command: python figures/fig3_AB_draw.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, json, math, glob, csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.transforms import Affine2D
from matplotlib.text import Text
from matplotlib.axes import Axes
from scipy.ndimage import map_coordinates
import figstyle as F

LOG = ["fig3_v17.log (figures/fig3_AB_draw.py)"]
W_MM, H_MM = 160.0, 214.5
FS_LET, FS, FS_TICK = 12, 9.5, 8.5                  # panel letters (bold); all other text; tick labels (as Figure 1)
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "legend.fontsize": FS,
                     "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelpad": 2.0})
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
GREY = "#555555"
D3 = os.environ.get("D3_DIR") or paths.rec("open3d_travel")
GROUPS = {g: [] for g in "ABCDE"}                    # artists of each panel, for the spacing checks in the log


def reg(g, *arts):
    GROUPS[g].extend(arts)
    return arts[0] if len(arts) == 1 else arts


def box(x, y, w, h):
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def text(x, y, s, **kw):
    kw.setdefault("fontsize", FS)
    return fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


def letter(x, y, s):
    return text(x, y, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


TMM = Affine2D().scale(1 / W_MM, -1 / H_MM).translate(0, 1) + fig.transFigure       # millimetres from the top left of the page, for boxes, arrows and key markers


def marker(x, y, m, **kw):
    return fig.add_artist(Line2D([x], [y], marker=m, linestyle="none", transform=TMM, **kw))

# ======================================================================== A: the 2-D ceiling
reg("A", letter(0, 0.4, "A"))
LAM = 19.6; n = 200
yy, xx = np.mgrid[0:n, 0:n].astype(float); kc = 1 / LAM
wave = lambda t, q=0.0: np.cos(2 * np.pi * kc * (xx * math.cos(math.radians(t)) + yy * math.sin(math.radians(t))) + q)
rng = np.random.default_rng(101); th0 = 23.0
KINDS = ["noise", "stripes", "honeycomb", "squares", "quasi12", "random8"]
KLAB = {"noise": "noise", "stripes": "stripes", "honeycomb": "lattice", "squares": "squares", "quasi12": "12-fold", "random8": "8 waves"}
starts = {"noise": 0.1 * rng.standard_normal((n, n)), "stripes": 0.4 * wave(th0), "honeycomb": 0.4 / 3 * (wave(th0) + wave(th0 + 120) + wave(th0 + 240)),
          "squares": 0.2 * (wave(th0) + wave(th0 + 90)), "quasi12": 0.4 / 6 * sum(wave(th0 + 30 * j, rng.uniform(0, 6.28)) for j in range(6)),
          "random8": 0.05 * sum(wave(rng.uniform(0, 180), rng.uniform(0, 6.28)) for _ in range(8))}
IMG, PIT, PADA = 12.4, 14.4, 1.4                     # image size, pitch, padding inside the boxes (mm)
BX0, BY0, IMGY = 3.2, 1.2, 6.2
BX1 = BX0 + 2 * PADA + 5 * PIT + IMG
WAVES_IN = {"noise": "noise", "stripes": "1 wave", "honeycomb": "3 waves", "squares": "2 waves", "quasi12": "6 waves", "random8": "8 waves"}
for i, k in enumerate(KINDS):
    ax = fig.add_axes(box(BX0 + PADA + i * PIT, IMGY, IMG, IMG))
    ax.imshow(starts[k][:110, :110], cmap="gray", interpolation="nearest"); F.image_axis(ax)
    ax.set_title(WAVES_IN[k], fontsize=FS, pad=1.5); reg("A", ax)
reg("A", fig.add_artist(FancyBboxPatch((BX0, BY0), BX1 - BX0, IMGY + IMG + 1.4 - BY0, boxstyle="round,pad=0,rounding_size=1.8", fc="none", ec="#808080", lw=0.6, transform=TMM)))
reg("A", text(BX1 + 1.6, (BY0 + IMGY + IMG + 1.4) / 2, "start\nconditions", ha="left", va="center", color=GREY, linespacing=1.0))
meta = F.load_json("open_basin.json"); inits = [tuple(x) for x in meta["inits"]]
PC = json.load(open(paths.rec("pattern_complexity_local.json")))
WCOL = {1: F.PC["bands"], 2: "#9A9A9A", 3: F.PC["honeycomb"], 4: "#6E6E6E"}
FINS = np.load(paths.rec("basin_finals.npz"))
FY0 = IMGY + IMG + 6.4                               # top of the first row of finals
ROWH = IMG + 5.6
for r_i, (combo, lab) in enumerate((("g1.1_b0.0", "β = 0"), ("g1.1_b1.2", "β = 1.2"))):
    y0 = FY0 + r_i * ROWH; X = FINS[combo].astype(float); recs = PC["basin"][combo]
    for i, k in enumerate(KINDS):
        j = inits.index((k, 1)); m = recs[j]["modal"]; sh = recs[j]["share"]
        ax = fig.add_axes(box(BX0 + PADA + i * PIT, y0, IMG, IMG)); ax.imshow(X[j][:110, :110], cmap="gray", interpolation="nearest"); F.image_axis(ax)
        reg("A", ax, text(BX0 + PADA + i * PIT + IMG / 2, y0 + IMG + 0.5, f"{m} wave" + ("s" if m != 1 else ""), ha="center", va="top", color=WCOL[m]))
        LOG.append(f"A: final of {k} (seed 1) at {combo}: modal {m} waves per window, shares {sh}")
    reg("A", text(BX1 + 1.6, y0 + IMG / 2, lab, ha="left", va="center", color=GREY))
FB0, FB1 = FY0 - 1.4, FY0 + ROWH + IMG + 5.0
reg("A", fig.add_artist(FancyBboxPatch((BX0, FB0), BX1 - BX0, FB1 - FB0, boxstyle="round,pad=0,rounding_size=1.8", fc="none", ec="#808080", lw=0.6, transform=TMM)))
reg("A", text(BX1 + 1.6, FB1 - 1.0, "final states,\nloop gain 1.1", ha="left", va="bottom", color=GREY, linespacing=1.0))
ARX = BX0 + PADA + 2.5 * PIT + IMG / 2
reg("A", fig.add_artist(FancyArrowPatch((ARX, IMGY + IMG + 1.6), (ARX, FY0 - 1.6), arrowstyle="-|>", mutation_scale=10, lw=1.2, color="k", shrinkA=0, shrinkB=0, transform=TMM)))

# ======================================================================== B: waves per window over every final state of A; C: Betti numbers over every analysis
reg("B", letter(113.0, 0.4, "B"))
by = {}
for combo, rr in PC["basin"].items():
    b_ = combo.split("_b")[1]
    for r in rr:
        if r.get("share"):
            by.setdefault(b_, []).append([r["share"][w] for w in "1234"])
BETAS = sorted(by, key=float); M = np.array([100 * np.mean(by[b_], 0) for b_ in BETAS])      # rows beta, columns 1, 2, 3, 4+ waves
axw = fig.add_axes(box(126.0, 9.0, 30.0, 35.0))
SEG = [(0, WCOL[1], "1"), (1, "#C8C8C8", "2"), (2, WCOL[3], "3"), (3, "#6E6E6E", "4+")]
bottom = np.zeros(len(BETAS))
for k_, col_, lab_ in SEG:
    axw.bar(range(len(BETAS)), M[:, k_], bottom=bottom, color=col_, width=0.72, edgecolor="white", linewidth=0.4)
    bottom += M[:, k_]
axw.set_xticks(range(len(BETAS))); axw.set_xticklabels([("%g" % float(b_)) for b_ in BETAS]); axw.set_xlabel("Response asymmetry β")
axw.set_ylabel("Windows (%)"); axw.set_ylim(0, 100); axw.set_yticks([0, 50, 100]); F.tidy(axw); reg("B", axw)
kx_ = 121.0
for k_, col_, lab_ in SEG:
    fig.add_artist(Rectangle((kx_ / W_MM, 1 - 4.6 / H_MM), 2.6 / W_MM, 2.6 / H_MM, fc=col_, ec="none", transform=fig.transFigure))
    reg("B", text(kx_ + 3.3, 3.3, lab_, ha="left", va="center"))
    kx_ += 3.3 + 2.0 * len(lab_) + 3.2
reg("B", text(kx_ - 1.0, 3.3, "waves", ha="left", va="center"))
LOG.append("B: share of windows with 1, 2, 3 and 4+ waves by beta (60 finals each: 5 loop gains x 6 starts x 2 seeds): "
           + "; ".join(f"beta {b_}: {np.round(M[i_], 1).tolist()}" for i_, b_ in enumerate(BETAS)))

YBC = FB1 + 6.0
S4 = list(csv.DictReader(open(os.environ.get("TABLE_S4", paths.rec("tableS4_topology.csv")))))
SETS = ["Standard", "4 PCs", "8 PCs", "10 PCs", "400 states", "cut 0.2", "cut 0.3", "cut 0.4"]
SET_LAB = ["standard", "4 PCs", "8 PCs", "10 PCs", "400 states", "cut 0.2", "cut 0.3", "cut 0.4"]
CGROUPS = [("ring", "bands"), ("torus", "lattice, torus"), ("between", "between"), ("ring of lattices", "ring of\nlattices")]
cols = []
for crit, _ in CGROUPS:
    cols += [r for r in S4 if r["fixed criteria"] == crit]
NC, NR = len(cols), len(SETS)
reg("C", letter(0.0, YBC, "C"))
CW = min(5.4, 134.0 / NC); RH = 4.6; XC0 = 22.0
axr = fig.add_axes(box(XC0, YBC + 3.5, NC * CW, NR * RH))
CTOR, CRING, COTH = F.PC["honeycomb"], F.PC["bands"], "#DDDDDD"
n_all = n_tor = n_ring = n_oth = 0; extra = {}
for c_i, r in enumerate(cols):
    for s_i, st in enumerate(SETS):
        v = r[st].strip()
        if not v: continue
        b1, b2 = (int(x) for x in v.split(",")); n_all += 1
        col = CTOR if (b1, b2) == (2, 1) else CRING if (b1, b2) == (1, 0) else COTH
        n_tor += col == CTOR; n_ring += col == CRING; n_oth += col == COTH
        axr.add_patch(Rectangle((c_i, NR - 1 - s_i), 1, 1, fc=col, ec="white", lw=0.8))
        if col == COTH:
            axr.text(c_i + 0.5, NR - 1 - s_i + 0.5, f"{b1},{b2}", ha="center", va="center", fontsize=FS_TICK, color="k")
            extra.setdefault(r["network"], []).append(f"{st} ({b1},{b2})")
axr.set_xlim(0, NC); axr.set_ylim(0, NR); axr.set_yticks(np.arange(NR) + 0.5); axr.set_yticklabels(SET_LAB[::-1])
axr.set_xticks(np.arange(NC) + 0.5); axr.set_xticklabels([r["network"].split()[-1] for r in cols]); axr.tick_params(length=0, pad=1.5)
for s_ in axr.spines.values():
    s_.set_visible(False)
x_ = 0
for crit, lab in CGROUPS:
    n_ = sum(1 for r in cols if r["fixed criteria"] == crit)
    if n_:
        yb = YBC + 3.5 + NR * RH + 4.6
        fig.add_artist(Line2D([(XC0 + x_ * CW + 0.6) / W_MM, (XC0 + (x_ + n_) * CW - 0.6) / W_MM], [1 - yb / H_MM] * 2, color=GREY, lw=0.7))
        reg("C", text(XC0 + (x_ + n_ / 2) * CW, yb + 0.6, lab, ha="center", va="top", color=GREY, linespacing=1.0))
    x_ += n_
reg("C", axr)
YBC_KEY = YBC
kx = XC0 + 10.0
for col_, lab_ in ((CTOR, "torus (2, 1)"), (CRING, "ring (1, 0)"), (COTH, "other (loops, cavities)")):
    fig.add_artist(Rectangle(((kx) / W_MM, 1 - (YBC + 0.9) / H_MM), 3.0 / W_MM, 3.0 / H_MM, fc=col_, ec="none", transform=fig.transFigure))
    reg("C", text(kx + 4.2, YBC - 0.6, lab_, ha="left", va="center"))
    kx += 4.2 + 2.0 * len(lab_) + 6.0
LOG.append(f"C: {NC} learned networks x {NR} analysis settings (Table S4, push 0.4; the push 0.2 and 0.6 columns, run for a few networks only, are left out): "
           f"{n_all} analyses, torus (2,1) {n_tor}, ring (1,0) {n_ring}, other {n_oth}; 3-torus (3,3) in none")
for k_, v_ in extra.items():
    LOG.append(f"C: {k_}: other classes in {len(v_)} settings: {', '.join(v_)}")
axb = axr
NY, TL = 1, NR * RH + 9.5
# ======================================================================== D: the 3-D case
YB = YBC + NY * TL + 13.0
reg("D", letter(0, YB, "D"))
runs = {}
for f in sorted(glob.glob(os.path.join(paths.RECORDS, "open3d_travel", "open3d_travel_*.json"))):
    x = json.load(open(f)); runs[x["tag"]] = x
lam3 = runs["b12_g105_t05_m0"]["wavelength"]
Zs = {k: np.load(os.path.join(D3, f"open3d_travel_{k}.npz")) for k in ("b12_g105_t05_m0", "b12_g105_t00_m0_rest")}
Xstart = Zs["b12_g105_t05_m0"]["X_all"][0].astype(float)
Xrest = Zs["b12_g105_t00_m0_rest"]["X_all"][-1].astype(float)
Xtrav = Zs["b12_g105_t05_m0"]["X_all"][-1].astype(float)


def peaks(V, k=6):
    m = V.shape[0]; P = np.abs(np.fft.fftn((V - V.mean()) * np.einsum("i,j,k->ijk", *[np.hanning(m)] * 3), s=(64, 64, 64))) ** 2
    f = np.fft.fftfreq(64); FZ, FY, FX = np.meshgrid(f, f, f, indexing="ij"); FR = np.sqrt(FZ ** 2 + FY ** 2 + FX ** 2)
    P[(FR < 0.5 / lam3) | (FR > 1.6 / lam3)] = 0
    out = []
    for _ in range(k):
        i = np.unravel_index(np.argmax(P), P.shape); v = np.array([FZ[i], FY[i], FX[i]]); out.append(v)
        P[np.sqrt((FZ - v[0]) ** 2 + (FY - v[1]) ** 2 + (FX - v[2]) ** 2) < 0.3 / lam3] = 0
        P[np.sqrt((FZ + v[0]) ** 2 + (FY + v[1]) ** 2 + (FX + v[2]) ** 2) < 0.3 / lam3] = 0
    return np.array(out)


kv = peaks(Xtrav, 3)
axis = np.linalg.svd(kv)[2][-1]; axis /= np.linalg.norm(axis)                 # columns run perpendicular to the plane of their wavevectors
u1 = kv[0] - np.dot(kv[0], axis) * axis; u1 /= np.linalg.norm(u1); u2 = np.cross(axis, u1)
LOG.append(f"D: column axis of the propagating end state (z, y, x) {np.round(axis, 3).tolist()}; wavevectors {np.round(kv, 4).tolist()}")


def plane(V, e1, e2, half=15.0, n=61):
    c = (np.array(V.shape) - 1) / 2; s = np.linspace(-half, half, n); A_, B_ = np.meshgrid(s, s, indexing="ij")
    pts = c[:, None, None] + e1[:, None, None] * A_ + e2[:, None, None] * B_
    return map_coordinates(V, pts, order=1, mode="nearest")


IMD, PITR, PITC = 15.5, 17.0, 20.2                   # D images: size, row pitch, column pitch (mm)
YD0 = YB + 5.2                                       # top of the first row of images
XD0 = 9.2                                            # left edge of the first image column
cols = [("start", Xstart), ("at rest", Xrest), ("propagating", Xtrav)]
for j, (lab, V) in enumerate(cols):
    x0 = XD0 + j * PITC
    reg("D", text(x0 + IMD / 2, YD0 - 1.0, lab, ha="center", va="bottom", fontsize=FS))
    for r_, (e1, e2, nm) in enumerate(((u1, u2, "cross-\nsection"), (axis, u1, "side\nview"))):
        ax = fig.add_axes(box(x0, YD0 + r_ * PITR, IMD, IMD))
        ax.imshow(plane(V, e1, e2), cmap="gray", interpolation="bilinear"); F.image_axis(ax); reg("D", ax)
        if j == 0:
            reg("D", text(XD0 - 1.6, YD0 + IMD / 2 + r_ * PITR, nm, ha="right", va="center", fontsize=FS, rotation=90, linespacing=1.0))
# correlation with the ideal lattice
DH = PITR + IMD                                      # height of the image block
axt = fig.add_axes(box(85.0, YD0, 42.0, DH)); axr = fig.add_axes(box(134.0, YD0, 19.5, DH))
ntrav = 0; nbig = 0
for tag, x in sorted(runs.items()):
    if "ramp" in tag:
        continue
    cps = [c for c in x["checkpoints"] if c.get("bcc_corr") is not None]
    t = np.array([c["t"] for c in cps]); r = np.array([c["bcc_corr"] for c in cps])
    if tag.endswith("rest"):
        g = tag.split("_")[1][1:]; axr.plot(t / 1000, r, "-", lw=1.2, color={"103": "#0072B2", "105": "#56B4E9", "110": "#999999"}.get(g, "k"))
        axr.text(t[-1] / 1000, r[-1] + {"103": -0.08, "105": 0.08, "110": 0.0}.get(g, 0), f" {int(g) / 100:.2f}", fontsize=FS_TICK, va="center", ha="left")
    elif tag.startswith("big"):
        sp = x["summary"]["speed_median"]
        axt.plot(sp * t / lam3, r, "-", lw=1.4, color="#8C5A00", alpha=1.0); nbig += 1
    else:
        sp = x["summary"]["speed_median"]
        axt.plot(sp * t / lam3, r, "-", lw=0.9, color="#E69F00", alpha=0.75); ntrav += 1
    LOG.append(f"D: {tag}: bcc_corr {r[0]:.3f} -> {r[-1]:.3f}; speed {x['summary']['speed_median']}; final rank {x['summary']['final_rank']}")
LOG.append(f"D: lines drawn: {ntrav} runs in the 6-wavelength volume, {nbig} in the 10-wavelength volume")
axt.set_xlim(0, 20); axt.set_ylim(0, 1.05); axt.set_xlabel("Distance propagated (wavelengths)"); axt.set_ylabel("Correlation with\nthe ideal lattice", linespacing=1.0)
axt.text(19.7, 1.02, "volume 6λ across", ha="right", va="top", fontsize=FS, color="#B07800")
axt.text(19.7, 0.90, "volume 10λ across", ha="right", va="top", fontsize=FS, color="#8C5A00"); F.tidy(axt)
axr.set_xlim(0, 9.5); axr.set_ylim(0, 1.05); axr.set_yticklabels([]); axr.set_xlabel("Time (10³ τ)")
axr.set_title("at rest, by loop gain", fontsize=FS, color=GREY, pad=2.0); F.tidy(axr); reg("D", axt, axr)

# ======================================================================== E: abrupt onset
YC = YB + 50.6
reg("E", letter(0, YC, "E"))
RP = json.load(open(os.environ.get("RAMP_PANEL", paths.rec("ramp_panel.json"))))
XE, WE, HE = 17.0, 139.0, 35.0
axc = fig.add_axes(box(XE, YC + 1.2, WE, HE))
up12 = [r for r in RP if r["kind"] == "up" and r["beta"] == 1.2]; dn12 = [r for r in RP if r["kind"] == "down" and r["beta"] == 1.2][0]
up0 = [r for r in RP if r["kind"] == "up" and r["beta"] == 0.0][0]; dn0 = [r for r in RP if r["kind"] == "down" and r["beta"] == 0.0][0]
SH = {600.0: "#9ECAE1", 2400.0: "#4292C6", 9600.0: "#08306B"}
for r in sorted(up12, key=lambda r: r["T"]):
    axc.plot(r["gain"][10:], r["sd_median"][10:], color=SH[r["T"]], lw=1.3, zorder=3)
    on_ = np.median([o for o in r["onset"] if o]); LOG.append(f"E: beta 1.2 up-ramp over {r['T']:.0f} tau: onset median {on_:.4f}")
axc.plot(dn12["gain"], dn12["sd_median"], color="#4292C6", lw=1.3, ls=(0, (4, 2)), zorder=3)
axc.plot(up0["gain"][10:], up0["sd_median"][10:], color=WCOL[1], lw=1.3, zorder=2)
axc.plot(dn0["gain"], dn0["sd_median"], color=WCOL[1], lw=1.3, ls=(0, (4, 2)), zorder=2)
axc.axvline(1.0, color="#AAAAAA", lw=0.8, ls=(0, (1, 2)), zorder=1)
axc.set_xlim(0.9, 1.2); axc.set_ylim(0, 0.5); axc.set_xticks([0.9, 1.0, 1.1, 1.2])
axc.set_xlabel("Loop gain"); axc.tick_params(axis="x", pad=2.8)
axc.set_ylabel("Pattern amplitude\n(s.d. of activity)", linespacing=1.0, labelpad=3.5); F.tidy(axc); reg("E", axc)
# direct labels: the two patterns and the linear threshold (ramp speeds and solid/dashed explained in the legend)
reg("E", axc.text(0.915, 0.355, "lattice (β = 1.2)", color="#4292C6", fontsize=FS_TICK, ha="left", va="bottom"))
reg("E", axc.text(1.13, 0.10, "bands (β = 0)", color=WCOL[1], fontsize=FS_TICK, ha="left", va="center"))
reg("E", axc.text(1.002, 0.47, "linear threshold", color="#777777", fontsize=FS_TICK, ha="left", va="center"))
on0 = np.median([o for o in up0["onset"] if o]) if any(up0["onset"]) else None
LOG.append(f"E: beta 1.2 down-ramp over {dn12['T']:.0f} tau from the lattice at 1.2; beta 0 up/down over {up0['T']:.0f} tau, up onset median {on0}")

# ======================================================================== checks: spacing, fonts, overlaps (all written to the log)
fig.canvas.draw()
REND = fig.canvas.get_renderer(); S_MM = 25.4 / fig.dpi
_orig_draw = Text.draw; drawn = []


def _rec(self, renderer):
    if self.get_visible() and self.get_text().strip():
        drawn.append(self)
    return _orig_draw(self, renderer)


Text.draw = _rec
fig.canvas.draw()
Text.draw = _orig_draw


def axes_texts(a):
    """The texts drawn for an axes: axis labels, title, tick labels and notes."""
    cand = [a.xaxis.label, a.yaxis.label, a.title] + a.xaxis.get_majorticklabels() + a.yaxis.get_majorticklabels() + list(a.texts)
    ids = {id(t) for t in drawn}
    return [t for t in cand if id(t) in ids]


def ext(a):
    """Full bounding box (mm from the top left) of an artist; for an axes, its frame plus every text drawn for it (tick labels, axis labels, notes)."""
    if isinstance(a, Axes):
        bbs = [a.get_window_extent(REND)] + [Text.get_window_extent(t, REND) for t in axes_texts(a)]
    else:
        bbs = [a.get_tightbbox(REND)]
    return (min(b.x0 for b in bbs) * S_MM, H_MM - max(b.y1 for b in bbs) * S_MM, max(b.x1 for b in bbs) * S_MM, H_MM - min(b.y0 for b in bbs) * S_MM)


GB = {g: (min(ext(a)[0] for a in L_), min(ext(a)[1] for a in L_), max(ext(a)[2] for a in L_), max(ext(a)[3] for a in L_)) for g, L_ in GROUPS.items()}
for g, b in GB.items():
    LOG.append(f"layout: panel {g} spans x {b[0]:.1f} to {b[2]:.1f} mm, y {b[1]:.1f} to {b[3]:.1f} mm (letters, axes, tick labels, axis labels, keys)")
LOG.append(f"layout: gap A to the tops of B and C {min(GB['B'][1], GB['C'][1]) - GB['A'][3]:.1f} mm; B and C to D {GB['D'][1] - max(GB['B'][3], GB['C'][3]):.1f} mm; "
           f"D to E {GB['E'][1] - GB['D'][3]:.1f} mm; B's axes to the y label of C {Text.get_window_extent(axb.yaxis.label, REND).x0 * S_MM - axw.get_window_extent(REND).x1 * S_MM:.1f} mm")
alltxt = [Text.get_window_extent(t, REND) for t in drawn]
tbb = fig.get_tightbbox(REND); PADMM = 0.02 * 25.4                              # what savefig(bbox_inches="tight", pad_inches=0.02) crops to
sv = (tbb.x0 * 25.4 - PADMM, H_MM - tbb.y1 * 25.4 - PADMM, tbb.x1 * 25.4 + PADMM, H_MM - tbb.y0 * 25.4 + PADMM)
tx = (min(b.x0 for b in alltxt) * S_MM, H_MM - max(b.y1 for b in alltxt) * S_MM, max(b.x1 for b in alltxt) * S_MM, H_MM - min(b.y0 for b in alltxt) * S_MM)
LOG.append(f"layout: all panels lie within x {min(b[0] for b in GB.values()):.2f} to {max(b[2] for b in GB.values()):.2f} mm (page 0 to {W_MM:g}) and y {min(b[1] for b in GB.values()):.2f} to {max(b[3] for b in GB.values()):.2f} mm (page 0 to {H_MM:g}); "
           f"every text lies within x {tx[0]:.2f} to {tx[2]:.2f} mm, y {tx[1]:.2f} to {tx[3]:.2f} mm; the saved image covers x {sv[0]:.2f} to {sv[2]:.2f} mm, y {sv[1]:.2f} to {sv[3]:.2f} mm; "
           f"text clipped by the saved image: {'none' if (tx[0] >= sv[0] and tx[2] <= sv[2] and tx[1] >= sv[1] and tx[3] <= sv[3]) else 'YES'}")
sizes = {}
for t_ in drawn:
    sizes.setdefault(round(t_.get_fontsize(), 2), []).append(t_.get_text().replace("\n", " ")[:22])
LOG.append("fonts: sizes drawn (pt: number of texts) " + ", ".join(f"{k:g}: {len(v)}" for k, v in sorted(sizes.items())) +
           f"; bold 12 pt = panel letters {[t_.get_text() for t_ in drawn if t_.get_fontsize() == FS_LET]}")
pairs = []
for i_, a_ in enumerate(drawn):
    ba = Text.get_window_extent(a_, REND)
    for b_ in drawn[i_ + 1:]:
        bb_ = Text.get_window_extent(b_, REND)
        w_ = min(ba.x1, bb_.x1) - max(ba.x0, bb_.x0); h_ = min(ba.y1, bb_.y1) - max(ba.y0, bb_.y0)
        if w_ > 0 and h_ > 0 and w_ * h_ * S_MM * S_MM > 0.02:
            pairs.append((a_.get_text().replace("\n", " "), b_.get_text().replace("\n", " "), round(w_ * S_MM, 2), round(h_ * S_MM, 2)))
LOG.append(f"checks: {len(drawn)} texts drawn; overlapping text pairs (bounding boxes, mm): {pairs if pairs else 'none'}")
F.save(fig, "fig3_v17", LOG)
