"""Figure 2: the learned connectivity, driven by a push, gives a ring or a torus whose cells fire like head direction and grid cells.

Serves Figure 2 of the paper (Results, "Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus", and STAR Methods, "Dimensionality and topology", "Firing maps"). Panels:
  A  Moving activity: three frames (0, 15 and 30 tau) of the sheet under a push, for five networks (the coupling of the sheet for
     bands and for a lattice; the connectivity learned from bands; learned from a lattice, pushed obliquely and along a row).
  B  UMAP embedding of each network's population states, coloured by the phase of the first wave.
  C  Variance explained by the first ten principal components.
  D  Numbers of loops and cavities (Betti numbers b1 and b2) of every learned network, 20 from bands and 40 from a lattice (Table S4,
     tableS4_topology_all.csv), with the boxes of a ring (1, 0), a torus (2, 1) and a 3-torus (3, 3).
  E  Predicted firing of single cells: rate map, autocorrelogram and direction tuning for a head direction cell (ring learned from
     bands), a grid cell (torus learned from a lattice) and a band cell (ring of lattices).

Inputs: the push clouds and analyses in data/records/fig2push (fig2push/<net>.npz, fig2an_<net>.npz and .json,
umap_sub1500_<net>.npz), the firing-map records in data/records/pushmapB (pushmapB_*.npz, hdB_*.npz) and tableS4_topology_all.csv.
The two large folders are deposited separately (see README.txt in the deposit of large data). The learned weights are not needed.
Outputs: out/fig2.png, out/fig2.pdf and out/fig2.log (every number drawn, with its source; output size; fonts).
Command that produced the paper's figure: python figures/fig2.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa
import figstyle as F
import figscheme
from analyse_pushmapB import firing_map, scores
import ratemap_metrics as RM

HERE = paths.OUT_DIR
TABLE_S4 = paths.rec("tableS4_topology_all.csv")
PUSH = "0.4"
RING_C, TORUS_C, PINK = "#D55E00", "#0072B2", "#CC79A7"
NETS = [("coupling of the\nsheet, bands", f"push_L15bandR_s21_K_d{PUSH}", "#999999", "K"),
        ("coupling of the\nsheet, lattice", f"push_L15hex_s31_K_d{PUSH}", "#555555", "K"),
        ("learned from\nbands", f"push_L15bandR_s21_W_d{PUSH}", RING_C, "ring"),
        ("learned from a\nlattice, oblique", f"push_L15hex_s21_W_d{PUSH}", TORUS_C, "torus"),
        ("learned from a\nlattice, along a row", f"push_L15hex_s31_W_d{PUSH}", PINK, "ring of lattices")]
YC = 62.0                                               # top of the C | E row
YE = YC + 52.0                                          # top of E
ROWH = 26.0                                             # row pitch of E
W_MM, H_MM = 160.0, YE + 8.0 + 3 * ROWH + 0.5
FS_LET, FS, FS_SMALL = 12, 9.5, 8.5
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.0})
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
log = ["fig2.log (figures/fig2.py): numbers drawn, with sources; panel letters D (population grid) and E (firing maps)"]
OUTLINE = [pe.withStroke(linewidth=2.4, foreground="black")]


def box(x, y, w, h):
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def text(x, y, s, **kw):
    kw.setdefault("fontsize", FS)
    return fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


def letter(x, y, s):
    text(x, y, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


def load(name):
    z = paths.rec("fig2push", name + ".npz"); a = paths.rec("fig2push", "fig2an_" + name + ".npz"); j = paths.rec("fig2push", "fig2an_" + name + ".json")
    return np.load(z), np.load(a), json.load(open(j))


data = [load(n) for _, n, _, _ in NETS]

# ---------------------------------------------------------------- A: moving activity; B: embeddings
YA, FR, FG = 8.2, 9.6, 0.6
YB = 22.0
letter(0, 0.5, "A"); letter(0, YB, "B")
GW = W_MM / len(NETS)
for g, ((title, name, col, kind), (Z, A, J)) in enumerate(zip(NETS, data)):
    x0 = g * GW
    xf0 = x0 + (GW - (3 * FR + 2 * FG)) / 2 + 1.0
    text(xf0 + 1.5 * FR + FG, 0.6, title, ha="center", va="top", color=col, linespacing=1.0, fontsize=FS)
    X = Z["X"]; nfr = len(np.unique(Z["t"])); n0 = len(X) // nfr
    s0 = 3; th = float(Z["theta"].reshape(n0, nfr)[s0, 0])
    for j, (f, lab) in enumerate(((0, "0 τ"), (3, "15 τ"), (6, "30 τ"))):
        xf = xf0 + j * (FR + FG)
        ax = fig.add_axes(box(xf, YA, FR, FR))
        im = X[s0 * nfr + f].astype(float)[17:52, 17:52]
        ax.imshow(im, cmap="Greys_r", vmin=-1, vmax=1, interpolation="nearest"); F.image_axis(ax)
        cr, = ax.plot([17], [17], "+", color="#FFD400", ms=6, mew=1.5); cr.set_path_effects(OUTLINE)
        if j == 0:
            e_ = np.array([np.cos(th), np.sin(th)]); n_ = np.array([-np.sin(th), np.cos(th)]); c_ = np.array([17.0, 17.0]) + 9.5 * n_
            ann = ax.annotate("", xy=tuple(c_ + 7.5 * e_), xytext=tuple(c_ - 7.5 * e_),
                              arrowprops=dict(arrowstyle="-|>", color="#FFD400", lw=1.7, mutation_scale=8, shrinkA=0, shrinkB=0))
            ann.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.3, foreground="black")])
        text(xf + FR / 2, YA + FR + 0.5, lab, ha="center", va="top", fontsize=FS_SMALL, color="#555555")
    log.append(f"A: {name}: start {s0}, frames 0, 15, 30 tau after the transient; push direction {np.degrees(th):.1f} deg (array coordinates)")
    U = A["umap"]; ph = A["ph"]
    sub = paths.rec("fig2push", f"umap_sub1500_{name}.npz")
    if os.path.exists(sub):
        S_ = np.load(sub); U = S_["U"]; ph = ph[S_["idx"]] if ph.size else ph
    ax = fig.add_axes(box(x0 - 1.5, YB + 0.5, GW + 3.0, 31.0), projection="3d")
    ax.patch.set_alpha(0.0)
    if kind == "K" or ph.size == 0:
        ax.scatter(U[:, 0], U[:, 1], U[:, 2], c="#999999", s=1.4, alpha=0.6, linewidths=0)
    else:
        ax.scatter(U[:, 0], U[:, 1], U[:, 2], c=ph[:, 0], cmap="twilight", s=1.4, alpha=0.7, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.view_init(elev=60, azim=90)
    ax.set_box_aspect(None, zoom=1.32)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.pane.set_visible(False); a_.line.set_color((0, 0, 0, 0.0))
    b = J["betti"]
    text(x0 + GW / 2, YB + 30.2, f"Betti {b[0]}, {b[1]}, {b[2]}", ha="center", va="top", fontsize=FS)
    log.append(f"B: {name}: Betti {b}; thresholds {J['topo']['threshold']}; top {J['topo']['top']}; phase colouring: "
               f"{'none (grey)' if (kind == 'K' or ph.size == 0) else 'phase of the first wave'} (ph array size {ph.size})")

# ---------------------------------------------------------------- C: principal components (left half of the row)
letter(0, YC, "C")
axp = fig.add_axes(box(15.0, YC + 6.0, 47.0, 27.0))
for (title, name, col, kind), (Z, A, J) in zip(NETS, data):
    v = np.array(J["var_ratio"][:10]) * 100
    axp.plot(np.arange(1, len(v) + 1), v, "o-", color=col, ms=2.4, lw=0.9)
    log.append(f"C: {name}: variance of PCs 1-10 (%) {np.round(v, 2).tolist()}")
axp.set_yscale("log"); axp.set_ylim(0.1, 100); axp.set_xlim(0.5, 10.5); axp.set_xticks([1, 2, 4, 6, 8, 10])
axp.yaxis.set_major_formatter(figscheme.POW10)
axp.set_xlabel("Principal component"); axp.set_ylabel("Variance (%)"); F.tidy(axp)

# ---------------------------------------------------------------- D: loops and cavities of every learned network
rows = list(csv.DictReader(open(TABLE_S4)))
def b12(r):
    return tuple(int(x) for x in r["Standard"].split(","))
learned_from = lambda r: "bands" if r["network"].startswith("bands") else "lattice"
nB = sum(1 for r in rows if learned_from(r) == "bands"); nL = sum(1 for r in rows if learned_from(r) == "lattice")
XE, CELL = 66.0, 8.4                                   # x of the letter D; grid cell size (mm)
GX0, GY0 = 79.0, YC + 6.0                               # top-left of the grid
nx, ny = 6, 4                                           # loops 0..4 and 5 or more; cavities 0..3
letter(XE, YC, "D")
axe = fig.add_axes(box(GX0, GY0, nx * CELL, ny * CELL))
axe.set_xlim(-0.5, nx - 0.5); axe.set_ylim(-0.5, ny - 0.5)
for x in np.arange(-0.5, nx): axe.axvline(x, color="#E6E6E6", lw=0.6, zorder=0)
for y in np.arange(-0.5, ny): axe.axhline(y, color="#E6E6E6", lw=0.6, zorder=0)
for (bx, by), col in (((1, 0), RING_C), ((2, 1), TORUS_C), ((3, 3), "#555555")):
    axe.add_patch(Rectangle((bx - 0.5, by - 0.5), 1, 1, fc=col, alpha=0.10, ec="none", zorder=0.5))
    axe.add_patch(Rectangle((bx - 0.5, by - 0.5), 1, 1, fc="none", ec=col, lw=1.0, zorder=0.6))
axe.text(1, 0.44, "ring", ha="center", va="top", fontsize=FS, color=RING_C, zorder=3)
axe.text(2, 1.44, "torus", ha="center", va="top", fontsize=FS, color=TORUS_C, zorder=3)
axe.text(3, 3.56, "3-torus", ha="center", va="bottom", fontsize=FS, color="#555555", zorder=3, clip_on=False)
cells = {}
for r in rows:
    b1, b2 = b12(r)
    cells.setdefault((min(b1, 5), min(b2, 3)), []).append(r)
for (bx, by), items in sorted(cells.items()):
    items = sorted(items, key=lambda r: (learned_from(r) != "bands", int(r["network"].split()[-1])))
    n = len(items); per = 6 if n > 12 else 5 if n > 4 else n; nrow = (n + per - 1) // per
    dx, dy = 0.15, 0.135
    top = by + 0.02 if (bx, by) in ((1, 0), (2, 1)) else by + (nrow - 1) * dy / 2
    for i, r in enumerate(items):
        rr, cc = divmod(i, per); k = min(per, n - rr * per)
        axe.plot(bx + (cc - (k - 1) / 2) * dx, top - rr * dy, "o", ms=3.0, mfc=RING_C if learned_from(r) == "bands" else TORUS_C, mec="none", zorder=4)
    log.append(f"D cell (b1 {bx}{'+' if bx == 5 else ''}, b2 {by}): {n}: " + ", ".join(f"{r['network']} [{r['fixed criteria']}]" for r in items))
axe.set_xticks(range(nx)); axe.set_xticklabels(["0", "1", "2", "3", "4", "5+"]); axe.set_yticks(range(ny))
axe.set_xlabel("Number of loops (Betti number b$_1$)"); axe.set_ylabel("Number of cavities\n(Betti number b$_2$)", linespacing=1.0)
axe.tick_params(length=0)
for s_ in axe.spines.values(): s_.set_visible(False)
KX = GX0 + nx * CELL + 3.5
for i, (col, lab) in enumerate(((RING_C, f"learned from\nbands ({nB})"), (TORUS_C, f"learned from a\nlattice ({nL})"))):
    y = GY0 + 1.5 + i * 10.0
    fig.add_artist(Line2D([(KX + 1.2) / W_MM], [1 - (y + 1.6) / H_MM], marker="o", ms=3.6, mfc=col, mec="none", transform=fig.transFigure))
    text(KX + 3.2, y, lab, ha="left", va="top", fontsize=FS, linespacing=1.0)
cnt = lambda sel, b: sum(1 for r in rows if sel(r) and b12(r) == b)
log.append(f"D: {nB} networks learned from bands, {nL} from a lattice (Table S4, standard analysis = 6 PCs, 600 states, cut = larger of the longest "
           f"shuffled bar and a quarter of the longest loop). Bands: ring (1, 0) {cnt(lambda r: learned_from(r) == 'bands', (1, 0))} of {nB}. "
           f"Lattices: torus (2, 1) {cnt(lambda r: learned_from(r) == 'lattice', (2, 1))} of {nL}, ring (1, 0) {cnt(lambda r: learned_from(r) == 'lattice', (1, 0))}, "
           f"3-torus (3, 3) {sum(1 for r in rows if b12(r) == (3, 3))}; networks with >= 3 loops and >= 3 cavities: "
           f"{[r['network'] for r in rows if b12(r)[0] >= 3 and b12(r)[1] >= 3] or 'none'}")

# ---------------------------------------------------------------- E: predicted firing of single cells (three rows)
letter(0, YE, "E")
CM_MAP = plt.get_cmap("jet").copy(); CM_MAP.set_bad("white")
VMAX = 0.75
MAPW, ACW, POLW, CGAP = 22.0, 17.0, 17.0, 8.0
G1, G2 = 2.0, 3.0
CELLW = MAPW + G1 + ACW + G2 + POLW
XC = [27.5, 27.5 + CELLW + CGAP]
YR = [YE + 8.0 + i * ROWH for i in range(3)]


def hd_curve(hd, a, nb=60):
    e = np.linspace(0, 2 * np.pi, nb + 1); i = np.clip(np.digitize(np.mod(hd, 2 * np.pi), e) - 1, 0, nb - 1)
    act = np.bincount(i, weights=np.clip(a, 0, None), minlength=nb); occ = np.bincount(i, minlength=nb)
    c = act / np.maximum(occ, 1)
    k = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2); k /= k.sum()
    c = np.convolve(np.r_[c[-3:], c, c[:3]], k, mode="same")[3:-3]
    ctr = 0.5 * (e[1:] + e[:-1])
    R = np.abs(np.sum(c * np.exp(1j * ctr))) / max(np.sum(c), 1e-12)
    return ctr, c, R


def draw_cell(x0, y0, mp, hdc, colour):
    ax1 = fig.add_axes(box(x0, y0, MAPW, MAPW))
    ax1.imshow(np.ma.masked_invalid(mp), cmap=CM_MAP, vmin=0, vmax=VMAX, interpolation="nearest"); F.image_axis(ax1)
    ac = RM.autocorr(mp); cc = np.array(ac.shape) // 2; h = int(2.2 * 8)
    ax2 = fig.add_axes(box(x0 + MAPW + G1, y0 + (MAPW - ACW) / 2, ACW, ACW))
    ax2.imshow(ac[cc[0] - h:cc[0] + h + 1, cc[1] - h:cc[1] + h + 1], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax2.set_xticks([]); ax2.set_yticks([])
    for s_ in ax2.spines.values():
        s_.set_visible(True); s_.set_linewidth(0.8); s_.set_color("#333333")
    ax3 = fig.add_axes(box(x0 + MAPW + G1 + ACW + G2, y0 + (MAPW - POLW) / 2, POLW, POLW), projection="polar")
    ctr, c, R = hdc
    ax3.plot(np.r_[ctr, ctr[0]], np.r_[c, c[0]] / max(c.max(), 1e-12), color=colour, lw=1.1)
    ax3.set_ylim(0, 1.08); ax3.set_xticks([]); ax3.set_yticks([]); ax3.grid(False)
    ax3.spines["polar"].set_linewidth(0.6); ax3.spines["polar"].set_color("#999999")
    return ac


def caption(x0, y0, grid, R):
    num = lambda v: f"{v:.2f}".replace("-", "−")
    text(x0 + MAPW + G1 + ACW / 2, y0 + (MAPW + ACW) / 2 + 0.5, f"gridness {num(grid)}", ha="center", va="top", fontsize=FS_SMALL)
    text(x0 + CELLW - POLW / 2, y0 + (MAPW + POLW) / 2 + 0.5, f"R {num(R)}", ha="center", va="top", fontsize=FS_SMALL)


ROWS = [("head direction\ncell, ring learned\nfrom bands", RING_C), ("grid cell, torus\nlearned from\na lattice", TORUS_C),
        ("band cell, ring\nof lattices", PINK)]
for i, (lab, col) in enumerate(ROWS):
    text(0.0, YR[i] + MAPW / 2, lab, ha="left", va="center", color=col, fontsize=FS, linespacing=1.05)
for x0 in XC:
    for xc, lab in ((x0 + MAPW / 2, "rate map"), (x0 + MAPW + G1 + ACW / 2, "auto-\ncorrelogram"), (x0 + CELLW - POLW / 2, "direction")):
        text(xc, YR[0] - 0.6, lab, ha="center", va="bottom", fontsize=FS, color="#555555", linespacing=1.0)

QS = (0.75, 0.9)


def pick(vals, q, act=None):
    vals = np.array(vals, float).copy()
    if act is not None:
        vals[np.asarray(act) < np.median(act)] = np.nan
    o = np.argsort(np.where(np.isnan(vals), np.inf, vals)); n_ok = int(np.sum(~np.isnan(vals)))
    return o[min(n_ok - 1, int(q * n_ok))]


EXAMPLES = {"L15hex_s31": [(1, 6), (2, 4)]}             # the example cells drawn for this network


def lattice_cells(tag, delta, key, qs):
    z = np.load(paths.rec("pushmapB", f"pushmapB_{tag}.npz")); D = z["delta"]; sel = np.where(np.isclose(D, delta))[0]
    L = float(z["arena"]) * float(z["lam"]); nb = int(round(float(z["arena"]) * 8)); A = z["A"].astype(np.float32); X = z["X"]
    cells = []
    for b in sel:
        hd = np.arctan2(-np.gradient(X[:, b, 0]), np.gradient(X[:, b, 1]))
        for k in range(A.shape[2]):
            mp = firing_map(X[:, b], A[:, b, k], L, nb); s = scores(mp); hdc = hd_curve(hd, A[:, b, k])
            s.update(b=int(b), k=k, mp=mp, hdc=hdc, R=hdc[2]); cells.append(s)
    vals = np.array([c[key] if c[key] is not None else np.nan for c in cells], float)
    Rv = np.array([c["R"] for c in cells]); act = np.array([np.nanmean(c["mp"]) for c in cells])
    if tag in EXAMPLES:
        chosen = [next(c for c in cells if (c["b"] - sel[0], c["k"]) == bk) for bk in EXAMPLES[tag]]
    else:
        chosen = [cells[pick(vals, q, act)] for q in qs]
    return chosen, vals, Rv, act, cells


hz = np.load(paths.rec("pushmapB", "hdB_L15bandR_s21.npz")); swsel = np.where(np.isclose(hz["sw"], 0.1))[0]
L = float(hz["arena"]) * float(hz["lam"]); nb = int(round(float(hz["arena"]) * 8)); HA = hz["A"].astype(np.float32)
hcells = []
for b in swsel:
    for k in range(HA.shape[2]):
        mp = firing_map(hz["X"][:, b], HA[:, b, k], L, nb); hdc = hd_curve(hz["H"][:, b], HA[:, b, k])
        hcells.append(dict(mp=mp, hdc=hdc, R=hdc[2], grid=scores(mp)["gridness"]))
Rv = np.array([c["R"] for c in hcells]); Gv = np.array([c["grid"] for c in hcells], float); Av = np.array([np.nanmean(c["mp"]) for c in hcells])
for j, q in enumerate(QS):
    c = hcells[pick(Rv, q, Av)]
    draw_cell(XC[j], YR[0], c["mp"], c["hdc"], RING_C); caption(XC[j], YR[0], c["grid"], c["R"])
    log.append(f"E (head direction) cell {j}: vector length {c['R']:.3f} (quantile {q} of the more active half), gridness {c['grid']:.3f}")
log.append(f"E (head direction): hdB_L15bandR_s21, angular velocity s.d. 0.1 rad/tau, {len(hcells)} cells; vector length median "
           f"{np.median(Rv):.3f} (range {Rv.min():.3f} to {Rv.max():.3f}); gridness median {np.nanmedian(Gv):.3f}; phase per head turn "
           f"{np.round(hz['gain'][swsel], 3).tolist()}")
for row, (tag, key) in ((1, ("L15hex_s21", "gridness")), (2, ("L15hex_s31", "band_score"))):
    cs, vals, Rv_, act, allc = lattice_cells(tag, 0.4, key, QS)
    for j, c in enumerate(cs):
        draw_cell(XC[j], YR[row], c["mp"], c["hdc"], ROWS[row][1]); caption(XC[j], YR[row], c["gridness"], c["R"])
        rank = float(np.mean(vals[~np.isnan(vals)] <= c[key]))
        log.append(f"E ({tag} push 0.4) cell {j} (path {c['b']}, cell {c['k']}): {key} {c[key]:.3f} (fraction of the 36 at or below it {rank:.2f}), "
                   f"gridness {c['gridness']:.3f}, vector length {c['R']:.3f}")
    log.append(f"E ({tag} push 0.4): {key} median {np.nanmedian(vals):.3f} (range {np.nanmin(vals):.3f} to {np.nanmax(vals):.3f}); "
               f"vector length median {np.median(Rv_):.3f} (range {Rv_.min():.3f} to {Rv_.max():.3f}) over {len(Rv_)} cells")
    miss = [int(np.isnan(c['mp']).sum()) for c in cs]
    log.append(f"E ({tag}): white (unvisited) bins in the drawn maps {miss} of {cs[0]['mp'].size}")
log.append(f"E: rate-map colour scale 0 to {VMAX} (activity relative to rest, clipped at zero; jet), autocorrelogram -1 to 1 (RdBu_r), polar "
           "plots normalised to their peak; animal speed = push = 0.4 units per tau (constant; drive_pushmap_batch.py), 20,000 tau per path")
log.append(figscheme.fonts_line(fig, who="fig2.py"))
png, pdf = os.path.join(HERE, "fig2.png"), os.path.join(HERE, "fig2.pdf")
fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.02); fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
from PIL import Image
with Image.open(png) as im:
    wpx, hpx = im.size
log.append(f"output: fig2.png {wpx} x {hpx} px at 300 dpi = {wpx / 300 * 25.4:.1f} x {hpx / 300 * 25.4:.1f} mm (tight bounding box); fig2.pdf; "
           f"page set at {W_MM:.0f} x {H_MM:.1f} mm")
open(os.path.join(HERE, "fig2.log"), "w").write("\n".join(log) + "\n")
print("\n".join(log[-12:]))
