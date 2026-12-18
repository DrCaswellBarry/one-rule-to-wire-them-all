"""Figure S3: the tests of the learned connectivity under the criteria fixed in advance.

Serves Figure S3 (supplement page S3; Results, "Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus", and STAR Methods, "Quantification and statistical analysis"). Panels:
  A  Position-specific share q against time for the 40 networks of the confirmatory set.
  B  Outcomes by the fixed criteria (bands: drag tracking gain against relative occupancy; lattices: weaker tracking gain against the phase
     bins visited relative to the input's own path); filled, learned connectivity; open grey, translation average; shaded, ring or torus.
  C  q after 60,000 tau against the angle between the bias and the first wavevector (lattices from noise, filled; set angles, open squares).
  D  States visited on the phase torus under the moving input, for a torus (seed 21) and the ring of lattices (seed 31); grey, translation
     average.
Inputs: data/records/L15_analysis.json (written by analysis/s20_analysis.py --prefix L15), open_learn_L15*_s*.json,
open_learn_l15hex_i*.json (set-angle runs) and open_drive2d_L15hex_s*.json.
Outputs: out/figS9_v2.png, .pdf and .log (the file stem is the one used when the page was drawn).
Command that produced the paper's figure (the defaults of the arguments are the settings used, so no argument is needed):
    python figures/figS03_criteria.py --prefix L15 --torus 21 --ringhc 31 --setangle_glob 'open_learn_l15hex_i*.json' --name figS9_v2
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, json, glob, math, argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import figstyle as F
import figscheme
import opensheet as O

p = argparse.ArgumentParser()
p.add_argument("--torus", type=int, default=21, help="seed of the torus shown in A and E")
p.add_argument("--ringhc", type=int, default=31, help="seed of the ring of lattices shown in A and E")
p.add_argument("--band", type=int, default=1, help="seed of the bands shown in A")
p.add_argument("--name", default="figS9_v2", help="output name")
p.add_argument("--prefix", default="L15", help="run set: s20 (seeds 1 to 20) or L15 (confirmatory set, seeds 21 to 40)")
p.add_argument("--band_tag", default="", help="tag whose snapshot is drawn for the bands in A (default <prefix>band_s<band>)")
p.add_argument("--setangle_glob", default="open_learn_l15hex_i*.json", help="set-angle runs for D (L15 recipe: open_learn_l15hex_i*.json)")
a = p.parse_args()

LOG = ["figS9_v2.log (figures/figS03_criteria.py): every number drawn in Figure S3, with its source file"]
CACHES = [paths.OPEN_CACHE]
PFX = a.prefix
SEEDS = list(range(1, 21)) if PFX == "s20" else list(range(21, 41))
W_MM, H_MM = 160.0, 200.0
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
FS_LET, FS_HEAD, FS_LAB, FS_TXT, FS_TICK = 12, 9.5, 9.5, 9.5, 8.5   # panel letters; titles, axis labels, notes, legends (one size); numeric tick labels
GREY = "#333333"
plt.rcParams.update({"xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.labelsize": FS_LAB, "legend.fontsize": FS_TXT,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                     "xtick.minor.width": 0.5, "ytick.minor.width": 0.5})
C_BAND, C_TOR, C_RHC, C_MID, C_WB = "#D55E00", "#0072B2", "#CC79A7", "#E69F00", "#999999"
BIAS_DEG = 13.0


def box(x, y, w, h):
    """axes rectangle from millimetres measured from the top-left of the canvas"""
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def letter(x, y, s):
    fig.text(x / W_MM, 1 - y / H_MM, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


def cached(name):
    for c in CACHES:
        if os.path.exists(os.path.join(c, name)):
            return os.path.join(c, name)
    return None


def js(name):
    return F.load_json(name) if os.path.exists(F.data(name)) else None


def fold(orient):
    """angle of the bias to the lattice's first wavevector, folded to 0 (wavevector) .. 30 deg (row of bumps)"""
    r = (BIAS_DEG - orient) % 60.0
    return 60.0 - r if r > 30.0 else r


S20 = js(f"{PFX}_analysis.json") or {"bands": [], "honeycombs": []}
T_LEARN = None
for _s in SEEDS:
    _d = js(f"open_learn_{PFX}hex_s{_s}.json")
    if _d:
        T_LEARN = _d["args"]["T"]; break
T_TXT = f"{T_LEARN:,.0f} τ" if T_LEARN else "learning"
OUT = {r["seed"]: r.get("outcome") for r in S20["honeycombs"]}
COL = {"torus": C_TOR, "ring of honeycombs": C_RHC, "intermediate": C_MID, None: "#BBBBBB"}

# vertical layout, millimetres from the top of the canvas (the saved file is cropped to the content)
SA, YA = 28.0, -31.5                   # no snapshot row: the first row of panels starts at the top
YB = YA + SA + 4.0                     # top of row B
YC = YB + 49.5                         # top of row C, D
YE = YC + 54.0                         # top of row E, F

# ------------------------------------------------------------------------------------------------ B: q against time, 40 networks
letter(0.0, YB, "A")
axb = fig.add_axes(box(19.0, YB + 1.5, 103.0, 34.0))
nb = nh = 0
for kind, col0 in (("band", C_BAND), ("hex", None)):
    for s in SEEDS:
        d = js(f"open_learn_{PFX}{kind}_s{s}.json")
        if not d:
            continue
        t = np.array([c["t"] for c in d["checkpoints"]]); q = np.array([c["q"] for c in d["checkpoints"]])
        col = col0 or COL.get(OUT.get(s))
        axb.semilogy(t / 1000, np.maximum(q, 1e-7), "-", color=col, lw=1.0, alpha=0.8, marker="o", ms=2.2)
        LOG.append(f"B: {PFX}{kind}_s{s}: q at {t.tolist()} = {[float(f'{v:.3g}') for v in q]} (open_learn_{PFX}{kind}_s{s}.json)")
        nb += kind == "band"; nh += kind == "hex"
axb.set_xlabel("Time (thousands of τ)", labelpad=1); axb.set_ylabel("Position-specific share q", labelpad=2.5)
for lab, col in (("bands", C_BAND), ("lattice: torus", C_TOR), ("ring of lattices", C_RHC), ("between classes", C_MID)):
    axb.plot([], [], "-", color=col, lw=1.8, label=lab)
axb.legend(fontsize=FS_TXT, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.04), borderaxespad=0, handlelength=1.6); F.tidy(axb)
axb.yaxis.set_major_formatter(figscheme.PLAIN)
axb.text(1.025, 0.42, f"{nb} band and\n{nh} lattice networks", transform=axb.transAxes, fontsize=FS_TXT, color="#555555", va="top", ha="left")

# ------------------------------------------------------------------------------------------------ C: outcomes by the pre-specified criteria
letter(0.0, YC, "B")
axc1 = fig.add_axes(box(11.5, YC + 10.0, 29.0, 27.0))
rows = [r for r in S20["bands"] if r.get("drag_gain") is not None]
if rows:
    axc1.add_patch(plt.Rectangle((0.8, 0.85), 0.5, 0.25, color=C_BAND, alpha=0.10, lw=0))
    for r in rows:
        axc1.plot(r["rest_occupancy"], r["drag_gain"], "o", color=C_BAND, ms=4.2, mec="none")
        if r.get("rest_occupancy_Wbar") is not None and r.get("drag_gain_Wbar") is not None:
            axc1.plot(r["rest_occupancy_Wbar"], r["drag_gain_Wbar"], "o", mfc="none", mec=C_WB, ms=4.2, mew=0.8)
        LOG.append(f"C (bands): seed {r['seed']}: occupancy {r['rest_occupancy']}, drag gain {r['drag_gain']} (W_bar {r.get('rest_occupancy_Wbar')}, "
                   f"{r.get('drag_gain_Wbar')}); outcome {r.get('outcome')} ({PFX}_analysis.json)")
    axc1.set_xlim(0, 1.25); axc1.set_ylim(0, 1.1); axc1.set_xticks([0, 0.5, 1.0])
    k = sum(r.get("outcome") == "ring" for r in rows)
    axc1.set_title(f"Bands: {k} of {len(rows)} rings", fontsize=FS_HEAD, pad=2)
else:
    F.pending(axc1, "band tests\npending")
axc1.set_xlabel("Occupancy at rest\n(of uniform)", labelpad=1); axc1.set_ylabel("Drag tracking gain", labelpad=2); F.tidy(axc1)

axc2 = fig.add_axes(box(57.0, YC + 10.0, 29.0, 27.0))
rows = [r for r in S20["honeycombs"] if r.get("outcome")]
if rows:
    axc2.add_patch(plt.Rectangle((0.8, 0.9), 0.6, 0.2, color=C_TOR, alpha=0.10, lw=0))
    for r in rows:
        axc2.plot(r["coverage_rel"], r["weaker_gain"], "o", color=COL.get(r["outcome"]), ms=4.2, mec="none")
        if r.get("weaker_gain_Wbar") is not None and r.get("coverage_rel_Wbar") is not None:
            axc2.plot(r["coverage_rel_Wbar"], r["weaker_gain_Wbar"], "o", mfc="none", mec=C_WB, ms=4.2, mew=0.8)
        LOG.append(f"C (lattices): seed {r['seed']}: weaker tracking gain {r['weaker_gain']} (W_bar {r.get('weaker_gain_Wbar')}), coverage "
                   f"{r['coverage']} of bins against {r['input_coverage']} for the input ({r['coverage_rel']}); outcome {r['outcome']} ({PFX}_analysis.json)")
    axc2.set_xlim(0, 1.3); axc2.set_ylim(-0.1, 1.1); axc2.set_xticks([0, 0.5, 1.0])
    k = sum(r["outcome"] == "torus" for r in rows)
    axc2.set_title(f"Lattices: {k} of {len(rows)} tori", fontsize=FS_HEAD, pad=2)
else:
    F.pending(axc2, "drive tests\npending")
axc2.set_xlabel("Phase bins visited\n(of the input's)", labelpad=1); axc2.set_ylabel("Weaker tracking gain", labelpad=2); F.tidy(axc2)

# ------------------------------------------------------------------------------------------------ D: the oblique rule
letter(91.5, YC, "C")
axd = fig.add_axes(box(104.0, YC + 10.0, 55.5, 27.0))
for r in S20["honeycombs"]:
    if r.get("orientation") is None or r.get("q") is None:
        continue
    ang = fold(r["orientation"])
    axd.semilogy(ang, r["q"], "o", color=COL.get(r.get("outcome")), ms=4.2, mec="none")
    LOG.append(f"D: {PFX}hex_s{r['seed']}: orientation {r['orientation']} deg, bias {ang:.2f} deg from the first wavevector (folded), q {r['q']}, outcome {r.get('outcome')}")
pts = []
for f in sorted(glob.glob(F.data(a.setangle_glob))):
    d = json.load(open(f))
    ang_set = float(d["args"]["init_angle"]) if "init_angle" in d["args"] else float(os.path.basename(f).rsplit("_i", 1)[1][:-5])
    pts.append((ang_set, d["final_q"]))
    LOG.append(f"D: set angle {pts[-1][0]:g} deg: q after {d['args']['T']:,.0f} tau {pts[-1][1]:.3g} ({os.path.basename(f)})")
if pts:
    pts.sort(); axd.semilogy([p_[0] for p_ in pts], [p_[1] for p_ in pts], "s--", mfc="none", color="#333333", ms=5, lw=1.0, mew=1.0, label="set angle")
    axd.legend(fontsize=FS_TXT, frameon=False, loc="upper center")
axd.set_xlim(-1.5, 31.5); axd.set_xticks([0, 5, 10, 15, 20, 25, 30])
axd.set_xlabel("Angle of the bias to the\nlattice's first wavevector (°)", labelpad=1); axd.set_ylabel(f"q after {T_TXT}", labelpad=2.5)
axd.text(0, 1.02, "along a\nwavevector", transform=axd.get_xaxis_transform(), fontsize=FS_TXT, va="bottom")
axd.text(30, 1.02, "along a\nrow of bumps", transform=axd.get_xaxis_transform(), fontsize=FS_TXT, va="bottom", ha="right")
F.tidy(axd)
axd.yaxis.set_major_formatter(figscheme.PLAIN)

# ------------------------------------------------------------------------------------------------ E: driven states on the phase torus
letter(0.0, YE, "D")
SE = 27.0
for i, (s, lab, col) in enumerate([(a.torus, "Torus", C_TOR), (a.ringhc, "Ring of lattices", C_RHC)]):
    ax = fig.add_axes(box(7.0 + i * 38.0, YE + 10.2, SE, SE))
    dv = js(f"open_drive2d_{PFX}hex_s{s}.json")
    if dv is None or "visited_phases" not in dv.get("results", {}).get("W", {}):
        F.pending(ax, f"{lab}\npending"); LOG.append(f"E: {PFX}hex_s{s}: visited phases pending"); continue
    r = dv["results"]["W"]; ph = np.mod(np.array(r["visited_phases"]), 2 * np.pi)
    rb = dv["results"].get("Wbar", {})
    if "visited_phases" in rb:
        pb = np.mod(np.array(rb["visited_phases"]), 2 * np.pi)
        ax.plot(pb[:, 0], pb[:, 1], ".", ms=0.9, color=C_WB, alpha=0.5)
    ax.plot(ph[:, 0], ph[:, 1], ".", ms=1.3, color=col)
    ax.set_xlim(0, 2 * np.pi); ax.set_ylim(0, 2 * np.pi); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("Phase along k₁", fontsize=FS_LAB, labelpad=1); ax.set_ylabel("Phase along k₂", fontsize=FS_LAB, labelpad=2)
    ax.set_title(f"{lab} (seed {s}):\n{100 * r['phase_bins_visited']:.0f}% of bins", fontsize=FS_HEAD, pad=2)
    LOG.append(f"E: {PFX}hex_s{s}: driven trajectory of the first start ({len(ph)} samples), phase bins visited {r['phase_bins_visited']} "
               f"(input alone {r.get('template_bins_visited')}), tracking {np.median(r['tracking_gain_k1']):.3f} / {np.median(r['tracking_gain_k2']):.3f}, "
               f"T {dv['args'].get('T')} tau (open_drive2d_{PFX}hex_s{s}.json)")

LOG.append(figscheme.fonts_line(fig))
F.save(fig, a.name, LOG)
