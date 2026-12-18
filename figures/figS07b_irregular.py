"""Figure S7: robustness to irregular cell positions (A to C) and to cells that differ in response asymmetry beta (D to G).

Serves Figure S7 (supplement page S7; Results, "Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus", and STAR Methods, "Learning on an irregular matrix" and "Irregular cellular matrix"). Panels A to C are the page of the supplement: rows 0 to 575 of the
output are identical to it. Panels D to G lie below them and are not on that page. (Three noise realisations, seeds 41 to 43, on one irregular sheet per displacement; the displacement field comes from
default_rng(7), the jseed of every run).
  A  An 8 x 8 patch of the 320 x 320 array, each neuron displaced by N(0, sd^2) per axis (sd 0.1 or 0.2 spacings), as in
     opensheet.jittered_coupling.
  B  Persistence of the three longest loops and cavities of the states held under the push, relative to the cut
     (jitter_results/*/topo/*.jsonl).
  C  q after 30,000 tau (jitter_results/*/open_learn_*.json), coloured by the topology of those states.
  D  Example beta maps and the pattern each formed (hetbeta/hetbeta_patterns.json, seed 1 of each condition; the map is rebuilt with the
     rule of hetbeta_patterns.maps, default_rng(5000 + seed), and cropped to the classified interior, rows and columns 90 to 229).
  E  Pattern class of every sheet (5 seeds per condition) against the mean beta of the sheet; the halves condition is classed half by
     half (hetbeta_patterns.py: left and right 70 x 70 squares), each half placed at its own beta.
  F  Position-specific share q against time while learning on a mixed sheet (the lane records below), with the 20 uniform networks of
     each pattern in the confirmatory set (grey; open_learn_L15band_s21 to s40 and open_learn_L15hex_s21 to s40).
  G  Outcomes under the fixed criteria, as in Figure S3B (bands: drag tracking gain against occupancy at rest, open_test_<tag>.json;
     lattices: weaker tracking gain against phase bins visited relative to the input's own path, open_drive2d_<tag>.json), computed with
     the rule of analysis/s20_analysis.py; grey, the confirmatory set (L15_analysis.json).
Learning lanes (one beta map per lane, betamap.py --beta_seed 7): HBsd03band, bands with beta 0 + 0.3 N(0, 1); HBsd03hex, lattice with
beta 1.2 + 0.3 N(0, 1); HBmix50hex, lattice with half of the cells at beta 1.2 and half at 0; HBmix75hex, lattice with 75% of the cells
at beta 1.2 and 25% at 0. A lane whose records are missing is drawn as pending. The learners' logged propagation speed is a faulty
measure on these sheets and is not used.
Inputs: data/records/jitter_results/ and the lane records, found in data/records/hetbeta/ or in the folder named by the environment
variable HETBETA_DIR. The lane records are not in this folder, so panels F and G are drawn pending without them; D and E are drawn complete
from data/records/hetbeta_patterns.json. The code that gives each cell its own beta and learns on such a sheet (betamap.py,
hetbeta_patterns.py and the learning code that uses them) is not included in this folder.
Outputs: out/figSQ.png, .pdf and .log (every number drawn, with its source).
Command that produced the paper's figure: HETBETA_DIR=<folder of lane records> python figures/figS07b_irregular.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, glob, math, re
import numpy as np

HERE = paths.OUT_DIR
os.makedirs(HERE, exist_ok=True)
import figstyle as F                                                               # house palette, rcParams, helpers (not modified)
import figscheme
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter
from scipy.ndimage import gaussian_filter

HB = os.environ.get("HETBETA_DIR") or os.path.join(paths.RECORDS, "hetbeta")        # run records of the heterogeneous-beta networks
JR = os.path.join(paths.RECORDS, "jitter_results")
STEM = os.environ.get("SAVE_AS", "figSQ")

figscheme.apply_rc()
plt.rcParams.update({"axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "axes.labelpad": 2.0})
FS_LET, FS, FS_TICK = figscheme.LET, figscheme.BODY, figscheme.TICK
C_BAND, C_TOR, C_RHC, C_MID, C_OTHER = "#D55E00", "#0072B2", "#CC79A7", "#E69F00", "#7F7F7F"
C_REF = "#BDBDBD"                                                                  # the uniform sheets of the confirmatory set
W_MM, H_MM = 160.0, 224.0
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
LOG = ["figSQ.log (figures/figS07b_irregular.py): every number drawn, with its source", f"lane records read from {HB}"]
box = lambda x, y, w, h: [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def letter(x, y, s):
    fig.text(x / W_MM, 1 - y / H_MM, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


def txt(x, y, s, **kw):
    kw.setdefault("fontsize", FS)
    return fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


# ============================================================================== A to C: irregular cell positions (the page of the supplement)
CONDS = [("regular", "mini", "JIT2hex_j0_i15_s", "0"), ("j0.1h", "wm", "JIT2hex_j0.1_hsh_i15_s", "0.1"), ("j0.2h", "mini", "JIT2hex_j0.2_hsh_i15_s", "0.2")]
JSEEDS = (41, 42, 43)
OUTC = {"torus": F.C["torus"], "ring": F.C["ring"], "other": C_OTHER}


def topo_class(betti):
    b1, b2 = betti[1], betti[2]
    return "torus" if (b1, b2) == (2, 1) else "ring" if (b1, b2) == (1, 0) else "other"


for i, sd in enumerate((0.1, 0.2)):
    ax = fig.add_axes(box(3.0 + i * 21.0, 7.0, 19.0, 19.0)); rng = np.random.default_rng(7); n = 8
    xi = rng.normal(0.0, sd, (2, 320, 320))[:, 100:100 + n, 100:100 + n]
    yy, xx = np.mgrid[0:n, 0:n]
    ax.scatter(xx, yy, s=10, facecolor="none", edgecolor="#BBBBBB", lw=0.6)
    ax.scatter(xx + xi[1], yy + xi[0], s=6, color="k", lw=0)
    ax.set_xlim(-0.8, n - 0.2); ax.set_ylim(-0.8, n - 0.2); ax.set_aspect("equal"); F.image_axis(ax)
    txt(3.0 + i * 21.0 + 9.5, 27.5, f"s.d. {sd:g}", ha="center", va="top")
letter(0.0, 0.5, "A")
LOG.append("A: an 8 x 8 patch of the 320 x 320 array (rows and columns 100-107), displacement N(0, sd^2) per axis from default_rng(7), as in "
           "opensheet.jittered_coupling with jseed 7 (the field of every irregular-sheet run; the 0.2 field is the 0.1 field doubled)")

axb = fig.add_axes(box(58.0, 4.0, 40.0, 35.0)); xt = []
for k, (key, mach, pre, lab) in enumerate(CONDS):
    xt.append(lab)
    for j, s_ in enumerate(JSEEDS):
        tf = os.path.join(JR, mach, "topo", f"topo_{pre}{s_}.jsonl")
        if not os.path.exists(tf):
            LOG.append(f"B {lab} s{s_}: topology missing ({tf})"); continue
        r = json.loads(open(tf).readline())["ratio_to_cut"]; x0 = k + (j - 1) * 0.22
        axb.plot([x0 - 0.05] * 3, r["1"][:3], "o", ms=3.0, color=F.C["torus"], mfc=F.C["torus"])
        axb.plot([x0 + 0.05] * 3, r["2"][:3], "s", ms=3.0, color="#555555", mfc="white")
        LOG.append(f"B {lab} s{s_}: loops / cut {r['1'][:3]}, cavities / cut {r['2'][:3]} ({os.path.relpath(tf, paths.RECORDS)})")
axb.axhline(1.0, color="k", lw=0.7, ls="--", zorder=0)
axb.set_xticks(range(len(CONDS))); axb.set_xticklabels(xt); axb.set_xlim(-0.5, len(CONDS) - 0.5)
axb.set_ylim(0, 4.3); axb.set_yticks([0, 1, 2, 3, 4]); axb.set_ylabel("Persistence / cut"); axb.set_xlabel("Displacement (spacings)"); F.tidy(axb)
axb.text(0.5, 0.6, "loops", transform=axb.transAxes, ha="center", va="center", fontsize=FS, color=F.C["torus"])
axb.text(0.5, 0.5, "cavities", transform=axb.transAxes, ha="center", va="center", fontsize=FS, color="#555555")
letter(45.5, 0.5, "B")

axc = fig.add_axes(box(119.0, 4.0, 31.0, 35.0)); xt = []
for k, (key, mach, pre, lab) in enumerate(CONDS):
    xt.append(lab)
    for j, s in enumerate(JSEEDS):
        f = os.path.join(JR, mach, f"open_learn_{pre}{s}.json")
        d = jload(f)
        if d is None:
            LOG.append(f"C {lab} s{s}: learn record missing"); continue
        q = d["checkpoints"][-1]["q"]; t_end = d["checkpoints"][-1]["t"]
        tf = os.path.join(JR, mach, "topo", f"topo_{pre}{s}.jsonl")
        rec = json.loads(open(tf).readline()); betti = rec["betti"]; oc = topo_class(betti)
        if rec.get("marginal") and oc == "torus":
            axc.scatter([k + (j - 1) * 0.16], [q], s=18, facecolor="white", edgecolor=OUTC["torus"], lw=0.9, zorder=3); oc = "torus (marginal)"
        else:
            axc.scatter([k + (j - 1) * 0.16], [q], s=18, color=OUTC[oc], zorder=3)
        LOG.append(f"C {lab} s{s}: q {q:.5f} at {t_end:.0f} tau, Betti {betti}, {oc} ({os.path.relpath(f, paths.RECORDS)})")
axc.set_yscale("log"); axc.set_ylim(8e-4, 0.05); axc.set_xticks(range(len(CONDS))); axc.set_xticklabels(xt); axc.set_xlim(-0.5, len(CONDS) - 0.5)
axc.yaxis.set_major_formatter(figscheme.PLAIN); axc.yaxis.set_minor_formatter(NullFormatter())
axc.set_xlabel("Displacement (spacings)"); axc.set_ylabel("q after 30,000 τ"); F.tidy(axc)
letter(104.5, 0.5, "C")

# ============================================================================== D and E: pattern formation with beta varying between cells
HP = jload(paths.rec("hetbeta_patterns.json")) or []
BYNAME = {r["name"]: r for r in HP}
N_SHEET, INT = 320, slice(90, 230)                                                 # opensheet.Sheet(200, 60, geom="disc"): N 320, interior 90..229


def beta_map(kind, p, seed):
    """the per-cell beta of hetbeta_patterns.maps for one seed (same generator, same order of draws)"""
    N = N_SHEET; rng = np.random.default_rng(5000 + seed)
    if kind == "uniform": b = np.full((N, N), p[0])
    elif kind == "two": b = np.where(rng.random((N, N)) < p[0], 1.2, 0.0)
    elif kind == "spread": b = p[0] + p[1] * rng.standard_normal((N, N))
    elif kind == "patch":
        z = gaussian_filter(rng.standard_normal((N, N)), p[2], mode="wrap"); z = (z - z.mean()) / z.std(); b = p[0] + p[1] * z
    elif kind == "halves": b = np.zeros((N, N)); b[:, N // 2:] = 1.2
    elif kind == "gradient": b = np.tile(np.clip((np.arange(N) - 60) / 200.0, 0, 1) * 1.2, (N, 1))
    return b


PCOL = {"honeycomb": F.PC["honeycomb"], "bands": F.PC["bands"], "other": F.PC["other"], "none": F.PC["none"]}
PNAME = {"honeycomb": "lattice", "bands": "bands", "other": "other", "none": "no pattern"}
YD = 52.0
letter(0.0, YD, "D")
EXAMPLES = [("spread, mean 0, s.d. 0.3", "β 0, s.d. 0.3"), ("spread, mean 0, s.d. 0.6", "β 0, s.d. 0.6"),
            ("two types, 25% (mean 0.3)", "25% at β 1.2"), ("two types, 50% (mean 0.6)", "50% at β 1.2"), ("halves, 0 and 1.2", "β 0 | β 1.2")]
TH, GAP, X0, YM, YP = 21.0, 3.5, 15.0, YD + 7.0, YD + 7.0 + 21.0 + 2.5
txt(X0 - 1.5, YM + TH / 2, "β map", ha="right", va="center"); txt(X0 - 1.5, YP + TH / 2, "Pattern", ha="right", va="center")
im_b = None
for j, (name, title) in enumerate(EXAMPLES):
    r = BYNAME.get(name); x = X0 + j * (TH + GAP)
    txt(x + TH / 2, YD + 1.0, title, ha="center", va="top")
    if r is None:
        F.pending(fig.add_axes(box(x, YM, TH, TH)), "pending"); continue
    b = beta_map(r["kind"], r["p"], 1)[INT, INT]; snap = np.array(r["snap"], dtype=float)
    axm = fig.add_axes(box(x, YM, TH, TH))
    im_b = axm.imshow(b, cmap="BrBG", vmin=-1.2, vmax=1.2, interpolation="nearest"); F.image_axis(axm)
    for sp in axm.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#888888"); sp.set_linewidth(0.5)
    axp = fig.add_axes(box(x, YP, TH, TH))
    axp.imshow(snap, cmap="Greys_r", vmin=-1, vmax=1, interpolation="nearest"); F.image_axis(axp)
    s1 = r["seeds"][0]
    if r["kind"] == "halves":                                                      # frame: each half in the colour of its own class
        for sp in axp.spines.values():
            sp.set_visible(False)
        for xa, cl in ((0.0, s1["left"]), (0.5, s1["right"])):
            axp.add_patch(Rectangle((xa, 0), 0.5, 1, transform=axp.transAxes, fill=False, edgecolor=PCOL[cl], lw=2.0, clip_on=False))
        lab = f"{PNAME[s1['left']]} | {PNAME[s1['right']]}"
    else:
        for sp in axp.spines.values():
            sp.set_visible(True); sp.set_edgecolor(PCOL[s1["cls"]]); sp.set_linewidth(2.0)
        lab = PNAME[s1["cls"]]
    txt(x + TH / 2, YP + TH + 1.0, lab, ha="center", va="top")
    LOG.append(f"D: {name}: seed 1, beta map over the interior mean {b.mean():.3f}, s.d. {b.std():.3f}, range {b.min():.2f} to {b.max():.2f}; "
               f"class {s1['cls']}" + (f" (left half {s1['left']}, right half {s1['right']})" if 'left' in s1 else "") + " (hetbeta_patterns.json)")
if im_b is not None:
    cax = fig.add_axes(box(X0 + 5 * (TH + GAP) - GAP + 3.0, YM + 2.0, 2.2, TH - 4.0))
    cb = fig.colorbar(im_b, cax=cax, ticks=[-1.2, 0, 1.2]); cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=FS_TICK, width=0.7, length=2.0)
    cb.ax.set_yticklabels(["−1.2", "0", "1.2"])
    txt(X0 + 5 * (TH + GAP) - GAP + 4.1, YM + 0.6, "β", ha="center", va="bottom")

# ------------------------------------------------------------------------------ E: class of every sheet against its mean beta
YE = YD + 7.0 + 2 * TH + 2.5 + 7.5
letter(0.0, YE, "E")
ROWS = [("uniform", ["uniform 0", "uniform 0.15", "uniform 0.3", "uniform 0.6"]),
        ("two types", ["two types, 10% at 1.2 (mean 0.12)", "two types, 25% (mean 0.3)", "two types, 50% (mean 0.6)", "two types, 75% (mean 0.9)"]),
        ("spread, s.d. 0.3", ["spread, mean 0, s.d. 0.3"]),
        ("spread, s.d. 0.6", ["spread, mean 0, s.d. 0.6", "spread, mean 0.3, s.d. 0.6", "spread, mean 0.6, s.d. 0.6"]),
        ("patches, λ/4", ["patches of a quarter wavelength, mean 0.6, s.d. 0.6"]), ("patches, λ", ["patches of a wavelength, mean 0.6, s.d. 0.6"]),
        ("halves", ["halves, 0 and 1.2"]), ("gradient", ["gradient, 0 to 1.2"])]


def nominal_mean(r):
    k, p = r["kind"], r["p"]
    return {"uniform": lambda: p[0], "two": lambda: 1.2 * p[0], "spread": lambda: p[0], "patch": lambda: p[0], "gradient": lambda: 0.6}[k]()


EX0, EY0, EW, EH = 34.0, YE + 6.5, 72.0, 34.0
XL = (-0.09, 1.29)
axe = fig.add_axes(box(EX0, EY0, EW, EH))
mmx, mmy = (XL[1] - XL[0]) / EW, len(ROWS) / EH                                    # data units per mm (x: beta; y: rows)
SQ, SG = 1.5, 0.35                                                                 # square side and gap, mm
OFFS = [(-1, 0.5), (0, 0.5), (1, 0.5), (-0.5, -0.5), (0.5, -0.5)]                   # seeds 1-3 on top, 4-5 below


def five(x, yrow, classes):
    for (cx, cy), cl in zip(OFFS, classes):
        xc = x + cx * (SQ + SG) * mmx; yc = yrow + cy * (SQ + SG) * mmy
        axe.add_patch(Rectangle((xc - SQ / 2 * mmx, yc - SQ / 2 * mmy), SQ * mmx, SQ * mmy, facecolor=PCOL[cl], edgecolor="none"))


allcount = {}
for i, (rowlab, names) in enumerate(ROWS):
    yrow = len(ROWS) - 1 - i
    for name in names:
        r = BYNAME.get(name)
        if r is None:
            LOG.append(f"E: {name} missing"); continue
        seeds = r["seeds"]; maps_mean = [float(beta_map(r["kind"], r["p"], s)[INT, INT].mean()) for s in (1, 2, 3, 4, 5)]
        if r["kind"] == "halves":
            five(0.0, yrow, [s["left"] for s in seeds]); five(1.2, yrow, [s["right"] for s in seeds])
            LOG.append(f"E: {name}: left half (beta 0) classes {[s['left'] for s in seeds]}, right half (beta 1.2) {[s['right'] for s in seeds]}; whole interior "
                       f"{r['counts']} (hetbeta_patterns.json)")
        else:
            xm = nominal_mean(r); five(xm, yrow, [s["cls"] for s in seeds])
            LOG.append(f"E: {name}: plotted at mean beta {xm:g} (realised over the interior, seeds 1-5: {[round(m, 3) for m in maps_mean]}); classes "
                       f"{[s['cls'] for s in seeds]} = {r['counts']} (hetbeta_patterns.json)")
axe.set_xlim(*XL); axe.set_ylim(-0.5, len(ROWS) - 0.5)
axe.set_yticks(range(len(ROWS))); axe.set_yticklabels([r_[0] for r_ in ROWS][::-1], fontsize=FS)
axe.tick_params(axis="y", length=0, pad=3)
axe.set_xticks([0, 0.3, 0.6, 0.9, 1.2]); axe.set_xticklabels(["0", "0.3", "0.6", "0.9", "1.2"])
axe.set_xlabel("Mean β of the sheet (of each half for halves)")
for sp in ("left", "top", "right"):
    axe.spines[sp].set_visible(False)
F.tidy(axe)
kx = EX0
for lab, key in (("lattice", "honeycomb"), ("bands", "bands"), ("other", "other")):
    fig.patches.append(Rectangle(((kx) / W_MM, 1 - (YE + 3.3) / H_MM), 2.4 / W_MM, 2.4 / H_MM, transform=fig.transFigure, facecolor=PCOL[key], edgecolor="none"))
    txt(kx + 3.4, YE + 2.1, lab, ha="left", va="center")
    kx += 3.4 + {"lattice": 13.5, "bands": 12.5, "other": 11.0}[lab]
txt(kx + 1.0, YE + 2.1, "one square per seed", ha="left", va="center", color="#555555")

# ============================================================================== F and G: learning on mixed sheets
LANES = [dict(key="B", tag="HBsd03band", kind="band", label="β 0, s.d. 0.3", col=C_BAND, mk="o"),
         dict(key="A", tag="HBmix50hex", kind="hex", label="50% at β 1.2", col="#56B4E9", mk="s"),
         dict(key="C", tag="HBsd03hex", kind="hex", label="β 1.2, s.d. 0.3", col="#0072B2", mk="o"),
         dict(key="D", tag="HBmix75hex", kind="hex", label="75% at β 1.2", col="#003A63", mk="D")]
LSEEDS = (21, 22, 23)


def learn_curve(tag, s):
    """q every 5,000 tau: the learn record if it exists, else the learner's stdout (partial run, flagged)"""
    d = jload(os.path.join(HB, f"open_learn_{tag}_s{s}.json"))
    if d:
        return np.array([[c["t"], c["q"]] for c in d["checkpoints"]]), f"open_learn_{tag}_s{s}.json", True
    p = os.path.join(HB, f"learn_{tag}.stdout")
    if os.path.exists(p):
        rows = [(float(m.group(1)), float(m.group(2))) for m in re.finditer(rf"{tag}_s{s} t\s+(\d+) \| q ([0-9.e+-]+)", open(p).read())]
        if rows:
            return np.array(rows), f"learn_{tag}.stdout (partial)", False
    return None, None, False


def measures(L, s):
    """fixed-criteria readings of one network, by the rule of s20_analysis.py"""
    tag = f"{L['tag']}_s{s}"; rec = dict(seed=s)
    tp = os.path.join(HB, "topo", f"topo_{tag}.jsonl")
    if os.path.exists(tp):
        t_ = json.loads(open(tp).readline()); rec.update(betti=t_["betti"], marginal=t_.get("marginal"), ratio=t_["ratio_to_cut"])
    if L["kind"] == "band":
        T = jload(os.path.join(HB, f"open_test_{tag}.json"))
        if T:
            w, b = T.get("W_settle", {}), T.get("Wbar_settle", {}); dw, db = T.get("W_drag", {}), T.get("Wbar_drag", {})
            gw, occ = dw.get("tracking_gain_median"), w.get("coverage_ratio")
            rec.update(x=occ, y=gw, xb=b.get("coverage_ratio"), yb=db.get("tracking_gain_median"), q=T.get("q_inner"),
                       outcome="ring" if (gw >= 0.85 and occ >= 0.8) else ("pinned" if (gw < 0.5 or occ < 0.3) else "intermediate"))
    else:
        D = jload(os.path.join(HB, f"open_drive2d_{tag}.json"))
        if D and "W" in D.get("results", {}):
            r, rb = D["results"]["W"], D["results"].get("Wbar", {})
            g1, g2 = float(np.median(r["tracking_gain_k1"])), float(np.median(r["tracking_gain_k2"])); weak = min(g1, g2)
            inp = r.get("template_bins_visited"); cov = r["phase_bins_visited"] / inp
            rec.update(x=round(cov, 3), y=round(weak, 4), g1=round(g1, 4), g2=round(g2, 4), follow=r.get("following_fraction"), T=D["args"].get("T"),
                       outcome="torus" if (weak >= 0.9 and cov >= 0.8) else ("ring of lattices" if weak < 0.5 else "intermediate"))
            if rb:
                rec.update(yb=round(min(float(np.median(rb["tracking_gain_k1"])), float(np.median(rb["tracking_gain_k2"]))), 4),
                           xb=round(rb["phase_bins_visited"] / (rb.get("template_bins_visited") or inp), 3), follow_b=rb.get("following_fraction"))
    return rec


YF = EY0 + EH + 13.0
letter(0.0, YF, "F"); letter(78.0, YF, "G")
FY, FH = YF + 6.0, 31.0
axf = {"band": fig.add_axes(box(14.0, FY, 27.0, FH)), "hex": fig.add_axes(box(46.5, FY, 27.0, FH))}
axg = {"band": fig.add_axes(box(92.0, FY, 22.0, FH)), "hex": fig.add_axes(box(127.0, FY, 22.0, FH))}
REF = jload(paths.rec("L15_analysis.json")) or {"bands": [], "honeycombs": []}
for kind, pfx in (("band", "L15band"), ("hex", "L15hex")):
    qs = []
    for s in range(21, 41):
        d = jload(paths.rec(f"open_learn_{pfx}_s{s}.json"))
        if not d:
            continue
        t = np.array([c["t"] for c in d["checkpoints"]]); q = np.array([c["q"] for c in d["checkpoints"]]); qs.append(q[-1])
        axf[kind].semilogy(t / 1000, q, "-", color=C_REF, lw=0.6, zorder=1)
    LOG.append(f"F ({kind}, uniform): {len(qs)} networks {pfx}_s21-40, q at 60,000 tau {min(qs):.5f} to {max(qs):.5f}, median {np.median(qs):.5f} (open_learn_{pfx}_s*.json)")
for r in REF["bands"]:
    if r.get("drag_gain") is not None:
        axg["band"].plot(r["rest_occupancy"], r["drag_gain"], "o", color=C_REF, ms=3.4, mec="none", zorder=2)
for r in REF["honeycombs"]:
    if r.get("weaker_gain") is not None:
        axg["hex"].plot(r["coverage_rel"], r["weaker_gain"], "o", color=C_REF, ms=3.4, mec="none", zorder=2)
nb_ring = sum(r.get("outcome") == "ring" for r in REF["bands"]); nh_tor = sum(r.get("outcome") == "torus" for r in REF["honeycombs"])
LOG.append(f"G (uniform, L15_analysis.json): bands {nb_ring} of {len(REF['bands'])} rings; lattices {nh_tor} of {len(REF['honeycombs'])} tori")
counts, status = {}, {}
for L in LANES:
    curves = [learn_curve(L["tag"], s) for s in LSEEDS]; nfull = sum(c[2] for c in curves)
    for s, (arr, src, full) in zip(LSEEDS, curves):
        if arr is None:
            continue
        axf[L["kind"]].semilogy(arr[:, 0] / 1000, arr[:, 1], "-", color=L["col"], lw=1.1, marker=L["mk"], ms=2.4, mew=0, zorder=3)
        LOG.append(f"F lane {L['key']} {L['tag']}_s{s}: q {[float(f'{v:.3g}') for v in arr[:, 1]]} at t {arr[:, 0].astype(int).tolist()} ({src})")
    recs = [measures(L, s) for s in LSEEDS]; done = [r for r in recs if "outcome" in r]
    for r in done:
        a_ = axg[L["kind"]]
        if r.get("xb") is not None:
            a_.plot(r["xb"], r["yb"], L["mk"], mfc="none", mec=L["col"], ms=4.0, mew=0.9, zorder=3)
        a_.plot(r["x"], r["y"], L["mk"], color=L["col"], ms=4.4, mec="white", mew=0.4, zorder=4)
        LOG.append(f"G lane {L['key']} {L['tag']}_s{r['seed']}: " + ", ".join(f"{k} {v}" for k, v in r.items() if k not in ("seed", "ratio")) +
                   f"; persistence/cut {r.get('ratio')}")
    good = "ring" if L["kind"] == "band" else "torus"
    counts[L["key"]] = (sum(r["outcome"] == good for r in done), len(done)); status[L["key"]] = "done" if len(done) == 3 and nfull == 3 else ("pending" if not done and nfull == 0 else "partial")
    LOG.append(f"lane {L['key']} {L['tag']}: learn records {nfull} of 3, tests {len(done)} of 3, {counts[L['key']][0]} of {len(done)} {good}s; status {status[L['key']]}")
for kind, a_ in axf.items():
    a_.set_xlim(0, 62); a_.set_xticks([0, 20, 40, 60]); a_.set_ylim(1e-4, 1.0); F.tidy(a_)
    a_.yaxis.set_major_formatter(figscheme.PLAIN); a_.yaxis.set_minor_formatter(NullFormatter())
    a_.set_title("Bands" if kind == "band" else "Lattices", fontsize=FS, pad=2)
axf["hex"].set_yticklabels([])
axf["band"].set_ylabel("Position-specific\nshare q", labelpad=2)
txt(44.0, FY + FH + 5.0, "Time (thousands of τ)", ha="center", va="top")
ag = axg["band"]
ag.add_patch(Rectangle((0.8, 0.85), 0.5, 0.25, color=C_BAND, alpha=0.10, lw=0, zorder=0))
ag.set_xlim(0, 1.25); ag.set_ylim(0, 1.1); ag.set_xticks([0, 0.5, 1.0]); ag.set_yticks([0, 0.5, 1.0])
ag.set_xlabel("Occupancy at rest\n(of uniform)", labelpad=1); ag.set_ylabel("Drag tracking gain", labelpad=2); F.tidy(ag)
kb = counts.get("B", (0, 0))
ag.set_title(f"Bands:\n{kb[0]} of {kb[1]} rings" if kb[1] else "Bands:\npending", fontsize=FS, pad=2)
ag = axg["hex"]
ag.add_patch(Rectangle((0.8, 0.9), 0.6, 0.2, color=C_TOR, alpha=0.10, lw=0, zorder=0))
ag.set_xlim(0, 1.38); ag.set_ylim(-0.1, 1.1); ag.set_xticks([0, 0.5, 1.0]); ag.set_yticks([0, 0.5, 1.0])
ag.set_xlabel("Phase bins visited\n(relative to the input)", labelpad=1); ag.set_ylabel("Weaker tracking gain", labelpad=2); F.tidy(ag)
kh = [counts[k] for k in ("A", "C", "D") if counts.get(k, (0, 0))[1]]
ag.set_title(f"Lattices:\n{sum(k_[0] for k_ in kh)} of {sum(k_[1] for k_ in kh)} tori" if kh else "Lattices:\npending", fontsize=FS, pad=2)

# key for F and G, right of E
KX, KY = 109.5, YE + 7.0
txt(KX, KY, "Learning (F, G)", ha="left", va="center", color="#555555")
entries = [("uniform β (Figure S3)", C_REF, "o", "done")] + [(L["label"] + (" (pending)" if status[L["key"]] == "pending" else " (partial)" if status[L["key"]] == "partial" else ""),
                                                           L["col"], L["mk"], status[L["key"]]) for L in LANES]
for i, (lab, col, mk, st) in enumerate(entries):
    y = KY + 5.2 + i * 4.6
    kax = fig.add_axes(box(KX, y - 1.6, 6.0, 3.2)); kax.set_xlim(0, 1); kax.set_ylim(0, 1); kax.axis("off")
    kax.plot([0.0, 1.0], [0.5, 0.5], "-", color=col, lw=1.1 if i else 0.6)
    if i:
        kax.plot([0.5], [0.5], mk, color=col, ms=4.0, mec="white", mew=0.4)
    txt(KX + 7.5, y, lab, ha="left", va="center", color="#000000" if st != "pending" else "#7F7F7F")

LOG.append(figscheme.fonts_line(fig, "figS07b_irregular.py"))
png, pdf = os.path.join(HERE, STEM + ".png"), os.path.join(HERE, STEM + ".pdf")
from matplotlib.text import Text                                                    # the tight box of this matplotlib shrinks long axis labels
EXTRA = [t for ax in fig.axes for t in (ax.xaxis.label, ax.yaxis.label, ax.title, *ax.texts)] + list(fig.texts)   # (an axis label can otherwise be shortened)
EXTRA = [t for t in EXTRA if isinstance(t, Text) and t.get_visible() and t.get_text().strip()]                       # labels, titles and texts count in full
fig.savefig(png, dpi=F.DPI, bbox_inches="tight", pad_inches=0.02, bbox_extra_artists=EXTRA)
fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02, bbox_extra_artists=EXTRA)
from PIL import Image
with Image.open(png) as im:
    wpx, hpx = im.size
LOG.append(f"output: {STEM}.png {wpx} x {hpx} px at {F.DPI} dpi = {wpx / F.DPI * 25.4:.1f} x {hpx / F.DPI * 25.4:.1f} mm (tight bounding box); {STEM}.pdf")
open(os.path.join(HERE, STEM + ".log"), "w").write("\n".join(LOG) + "\n")
print("wrote", png); print("\n".join(LOG[-4:]))
