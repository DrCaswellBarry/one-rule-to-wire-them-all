"""Figure S8, panels A to D: whatever it starts from, the open sheet ends as bands or a lattice, never squares or a quasipattern.

Serves Figure S8 (supplement page S8; Results, "Properties of the sheet determine which attractor forms and how complex it can be", and STAR Methods, "Ceiling of the sheet"). Whatever it starts from, the open sheet ends as bands or a hexagonal lattice (or a mosaic of the two still coarsening),
never squares or a quasipattern, so the attractors it can learn are a ring and a torus. Drawn 160 mm wide in three rows (A; B; C and D).
  A  The six kinds of start (one seed each): noise, ideal stripes, an ideal lattice, ideal squares (two waves at 90 deg), an ideal
     twelvefold quasipattern (six waves 30 deg apart), and a random superposition of eight waves on the critical ring.
  B  The final pattern of every start (rows; two seeds of each kind) at every loop gain and response asymmetry beta (columns), after
     1,500 tau without plasticity, bias or adaptation (experiments/open_basin.py), classed by shape (analysis/basin_morph.py): bands
     (locally one-dimensional, straight or curved), a lattice (spots with hexagonal bond order), squares (four-fold order; none found),
     a mosaic or labyrinth, or disordered.
  C  Examples: final states from square and twelvefold starts, with symmetric responses (beta 0) and asymmetric ones (beta 1.2).
  D  Share of final states in each class against beta, pooled over loop gains and starts.
Inputs: open_basin.json, basin_finals.npz and basin_morph.json (data/records/).
Outputs: out/figS1_v2.png, .pdf and .log (every number drawn; the file stem is the one used when the page was drawn).
Command that produced the paper's figure: python figures/figS08a_ceiling.py
The page in the supplement differs from the redrawn figure in about 2,700 pixels (see KNOWN_ISSUES.md).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import figstyle as F
import figscheme

LOG = ["figS1_v2.log (figures/figS08a_ceiling.py)"]
CLS = ["bands", "honeycomb", "mosaic", "squares", "other"]
CC = {"bands": F.PC["bands"], "honeycomb": F.PC["honeycomb"], "mosaic": "#9E8FC0", "squares": "#009E73", "other": "#7F7F7F"}
LABEL = {"bands": "bands", "honeycomb": "hexagonal lattice", "mosaic": "mosaic or labyrinth", "squares": "squares", "other": "disordered"}   # display labels only; the keys are the data classes
KINDS = ["noise", "stripes", "honeycomb", "squares", "quasi12", "random8"]
KLAB = {"noise": "noise", "stripes": "stripes", "honeycomb": "hexagonal lattice", "squares": "squares", "quasi12": "12-fold", "random8": "8 random waves"}
LAM = 19.6

# ----------------------------------------------------------------------------- page-size layout: sizes in mm and pt, set here
W_MM, H_MM = 160.0, 182.0
WC = 159.0                                                      # content spans 0 to WC mm; the saved file adds 0.5 mm of padding each side (160 mm)
FS_LET, FS_HEAD, FS_LAB, FS_TXT, FS_TICK = 12, 9.5, 9.5, 9.5, 8.5   # panel letters; headings, axis labels, legends, notes (one size); numeric tick labels
plt.rcParams.update({"xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.labelsize": FS_LAB, "axes.titlesize": FS_TXT,
                     "legend.fontsize": FS_TXT, "font.size": FS_TXT, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))


def box(x, y, w, h):
    """Axes rectangle from millimetres (x from the left, y from the top of the canvas)."""
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def letter(x, y, s):
    fig.text(x / W_MM, 1 - y / H_MM, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


meta = F.load_json("open_basin.json")
loc = F.load_json("basin_morph.json") if os.path.exists(F.data("basin_morph.json")) else None
fin = np.load(F.data("basin_finals.npz")) if os.path.exists(F.data("basin_finals.npz")) else None
gains = sorted({r["gain"] for r in meta["results"]}); betas = sorted({r["beta"] for r in meta["results"]})
inits = [tuple(x) for x in meta["inits"]]


def local_class(r):
    """Class of a final state from its shape measures (basin_morph.py): locally one-dimensional over at least 80% of the interior =
    bands (straight or curved); at most 20% = two-dimensional, a hexagonal lattice if its spots have hexagonal bond order (|psi6| >= 0.8 and
    |psi4| < 0.5), squares if four-fold (|psi4| >= 0.8), otherwise disordered; in between = a mosaic of the two or a labyrinth with spots."""
    if r["one_d"] >= 0.8:
        return "bands"
    if r["one_d"] <= 0.2:
        if r["psi6"] is not None and r["psi6"] >= 0.8 and r["psi4"] < 0.5:
            return "honeycomb"
        if r["psi4"] is not None and r["psi4"] >= 0.8:
            return "squares"
        return "other"
    return "mosaic"


cls_of = {}
for r in (loc["results"] if loc else []):
    cls_of[(r["combo"], r["init"], r["seed"])] = (local_class(r), {k: r[k] for k in ("one_d", "psi6", "psi4")})

# --- a: the starts (row 1) --------------------------------------------------------------------------------------------------------------
YA, IMG_A = 0.0, 22.0
PITCH_A = (WC - 12.4 - IMG_A / 2) / 5                          # the last title (8 random waves, 24.6 mm wide, centred) must end inside WC
letter(0.0, YA, "A")
n = 200
yy, xx = np.mgrid[0:n, 0:n].astype(float)
kc = 1 / LAM
wave = lambda t, q=0.0: np.cos(2 * np.pi * kc * (xx * math.cos(math.radians(t)) + yy * math.sin(math.radians(t))) + q)
rng = np.random.default_rng(101)
th0 = 23.0
starts = {"noise": 0.1 * rng.standard_normal((n, n)), "stripes": 0.4 * wave(th0), "honeycomb": 0.4 / 3 * (wave(th0) + wave(th0 + 120) + wave(th0 + 240)),
          "squares": 0.2 * (wave(th0) + wave(th0 + 90)), "quasi12": 0.4 / 6 * sum(wave(th0 + 30 * j, rng.uniform(0, 6.28)) for j in range(6)),
          "random8": 0.05 * sum(wave(rng.uniform(0, 180), rng.uniform(0, 6.28)) for _ in range(8))}
for i, k in enumerate(KINDS):
    ax = fig.add_axes(box(i * PITCH_A, YA + 6.0, IMG_A, IMG_A))
    ax.imshow(starts[k][:120, :120], cmap="gray", interpolation="nearest")
    F.image_axis(ax); ax.set_title(KLAB[k], fontsize=FS_TXT, pad=2)

# --- b: final class matrix (row 2) ------------------------------------------------------------------------------------------------------
YB = YA + 6.0 + IMG_A + 5.0                                     # top of panel B (letter)
XB0, ROW = 30.5, 4.5                                           # left edge of the matrix; height of one row
HB = ROW * len(inits)
letter(0.0, YB, "B")
axb = fig.add_axes(box(XB0, YB + 6.5, WC - XB0, HB))
combos = [(g, b) for b in betas for g in gains]
M = np.full((len(inits), len(combos)), np.nan)
for j, (g, b) in enumerate(combos):
    key = f"g{g}_b{b}"
    for i, (kind, sd) in enumerate(inits):
        if (key, kind, sd) in cls_of:
            c = cls_of[(key, kind, sd)][0]
        else:
            r = next((r for r in meta["results"] if r["gain"] == g and r["beta"] == b and r["init"] == kind and r["seed"] == sd), None)
            c = (r["cls"] if r and r["cls"] in ("bands", "honeycomb") else "other") if r else None
        if c is not None:
            M[i, j] = CLS.index(c)
            LOG.append(f"b: gain {g} beta {b} start {kind} seed {sd}: {c}" + (f" (shape measures {cls_of[(key, kind, sd)][1]})" if (key, kind, sd) in cls_of else " (whole-interior class)"))
cmap = ListedColormap([CC[c] for c in CLS])
axb.imshow(M, cmap=cmap, vmin=-0.5, vmax=len(CLS) - 0.5, aspect="auto", interpolation="nearest")
axb.set_yticks(range(len(inits))); axb.set_yticklabels([f"{KLAB[k]} {s}" for k, s in inits], fontsize=FS_TXT)
axb.set_xticks(range(len(combos))); axb.set_xticklabels([f"{g:g}" for g, b in combos], fontsize=FS_TICK, rotation=90)
for k, b in enumerate(betas):
    axb.text((k + 0.5) * len(gains) - 0.5, -0.65, f"β = {b:g}", ha="center", va="bottom", fontsize=FS_TXT)
    if k:
        axb.axvline(k * len(gains) - 0.5, color="white", lw=1.6)
axb.set_xlabel("Loop gain", labelpad=4)
axb.legend(handles=[Patch(color=CC[c], label=LABEL[c]) for c in CLS], loc="upper center", bbox_to_anchor=((WC / 2 - XB0) / (WC - XB0), -(14.5 / HB)),
           ncol=5, fontsize=FS_TXT, handlelength=1.0, handletextpad=0.5, columnspacing=1.2, borderaxespad=0.0)

# --- c: examples (row 3, left) ----------------------------------------------------------------------------------------------------------
YC = YB + 6.5 + HB + 14.5 + 6.0 + 3.0                           # top of row 3 (letter)
IMG_C, XC0, GAP_C, TITLE_C = 27.0, 6.0, 3.0, 5.0
letter(0.0, YC, "C")
ex = [("squares", 1, betas[0]), ("quasi12", 1, betas[0]), ("squares", 1, betas[-1]), ("quasi12", 1, betas[-1])]
for q, (kind, sd, b) in enumerate(ex):
    ax = fig.add_axes(box(XC0 + (q % 2) * (IMG_C + GAP_C), YC + 1.5 + TITLE_C + (q // 2) * (IMG_C + TITLE_C + GAP_C), IMG_C, IMG_C))
    g = 1.1 if 1.1 in gains else gains[len(gains) // 2]
    key = f"g{g}_b{b}"
    if fin is not None and key in fin.files:
        X = fin[key][inits.index((kind, sd))].astype(float)
        ax.imshow(X[:120, :120], cmap="gray", interpolation="nearest")
        LOG.append(f"c: {kind} seed {sd}, gain {g}, beta {b}: s.d. {X.std():.3f}; class {cls_of.get((key, kind, sd), ('?',))[0]}")
    else:
        ax.text(0.5, 0.5, "pending", ha="center", va="center", fontsize=FS_TXT, transform=ax.transAxes)
    F.image_axis(ax)
    ax.set_title(f"{KLAB[kind]}, β {b:g}", fontsize=FS_TXT, pad=2)

# --- d: shares against beta (row 3, right) ----------------------------------------------------------------------------------------------
XD, WD, HD = 98.0, WC - 98.0, 48.0                                  # left edge, width and height of the bar axes
letter(XD - 17.0, YC, "D")
axd = fig.add_axes(box(XD, YC + 1.5 + TITLE_C, WD, HD))
bottom = np.zeros(len(betas))
for c in CLS:
    v = np.array([np.mean([M[i, j] == CLS.index(c) for i in range(len(inits)) for j, (g, b) in enumerate(combos) if b == bb and not np.isnan(M[i, j])])
                  if np.any(~np.isnan(M[:, [j for j, (g, b) in enumerate(combos) if b == bb]])) else 0.0 for bb in betas])
    axd.bar(range(len(betas)), v, bottom=bottom, color=CC[c], width=0.7)
    bottom += v
    LOG.append(f"d: share {c} at beta {betas}: {np.round(v, 3).tolist()}")
axd.set_xticks(range(len(betas))); axd.set_xticklabels([f"{b:g}" for b in betas]); axd.set_xlabel("β", labelpad=2)
axd.set_ylabel("Share of final states", labelpad=3); axd.set_ylim(0, 1); F.tidy(axd)
LOG.append(figscheme.fonts_line(fig))
F.save(fig, "figS1_v2", LOG)
