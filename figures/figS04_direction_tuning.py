"""Figure S4: why cells of a ring of lattices are tuned to running direction.

Serves Figure S4 (supplement page S4; Results, "Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus", and STAR Methods, "Firing maps"). It also
explains, more weakly, the tuning of networks whose lattice propagated close to a line of symmetry. "Held axis" is the axis along which
the learned connectivity holds the lattice; "running direction" is the animal's; "propagate" is used only for the pattern. Panels:
  A  Cartoon: the pattern slides along its rows and is held across them; running along the held axis leans the pattern towards or
     away from a cell beside a row.
  B  The band cell of Figure 2E (ring of lattices L15hex_s31, path 1 at push 0.4, cell 6): rate maps from all runs and from runs within
     60 deg of each direction along the held axis (one colour scale), and mean activity against running direction from the held axis.
  C  The same path: positions of the animal and of the pattern along the held axis over a 900-tau window (the window with the largest
     excursions), and the pattern position enlarged, shaded by running direction.
  D  Lean of the pattern along its held axis (displacement less the part that followed the path, high-passed over 2,001 tau) against
     running direction, means over four paths at push 0.4, six networks.
  E  Preferred running direction of every tuned cell at push 0.4 relative to the held axis of its path, over the full circle (tuning as in
     Figure 2E: 6-deg bins smoothed by one bin; tuned = vector length above the 95th percentile of 20 copies shifted in time by at least
     2,000 tau, as the STAR Methods state).
  F  Gain along the held axis against running speed, six networks.
  G  The stretched grid as the milder case: two cells of L15hex_s38 at push 0.4, chosen by rule as the two of the more active half
     nearest the median ellipticity and band score of the 36.
Inputs: data/records/pushmapB/pushmapB_<tag>.npz (written by experiments/drive_pushmap_batch.py; 16 paths per network: pushes 0.4, 0.5,
0.6, 0.8 x 4; 20,000 tau each).
Outputs: out/figSX4_v3.png (300 dpi), .pdf and .log (every number, with its source).
Command that produced the paper's figure: python figures/figS04_direction_tuning.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from scipy.ndimage import uniform_filter1d, gaussian_filter
import figstyle as F
import figscheme
_argv = sys.argv; sys.argv = sys.argv[:1]
from analyse_pushmapB import firing_map, scores
import ratemap_metrics as RM
sys.argv = _argv
HERE = paths.OUT_DIR
FS_LET, FS, FS_SMALL = 12, 9.5, 8.5
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelpad": 2.0,
                     "xtick.major.pad": 2.0, "ytick.major.pad": 2.0})
BLUE, ORANGE, PINK, YEL, GREY = "#0072B2", "#E69F00", "#CC79A7", "#F0E442", "#555555"
NETS = [("L15hex_s21", "torus", BLUE), ("L15hex_s25", "torus", BLUE), ("L15hex_s38", "line", ORANGE), ("L15hex_s30", "line", ORANGE),
        ("L15hex_s31", "rol", PINK), ("L15hex_s36", "rol", PINK)]
CLASS_NAME = {"torus": "torus topology", "line": "propagated close to a line", "rol": "ring of lattices"}
log = ["figSX4_v3.log (figures/figS04_direction_tuning.py): numbers drawn or quoted, with sources (pushmapB/pushmapB_<tag>.npz)"]
rng = np.random.default_rng(20261112)
Z = {}
for tag, cls, col in NETS:
    z = np.load(paths.rec("pushmapB", f"pushmapB_{tag}.npz")); Z[tag] = {k: z[k] for k in z.files}
    log.append(f"{tag} ({cls}): pushes {sorted(set(np.round(Z[tag]['delta'], 2).tolist()))}, T {float(Z[tag]['T']):.0f} tau, arena "
               f"{float(Z[tag]['arena']):g} wavelengths, lambda {float(Z[tag]['lam'])} units, samples {Z[tag]['X'].shape[0]}")


def mapangle(d):                                              # direction of a vector (d0 = rows, down; d1 = columns) in the frame of the rate maps
    return np.arctan2(-d[..., 0], d[..., 1])


def held_axis(G):
    """SVD of the 2 x 2 gain matrix: input direction followed least (the held axis, X coordinates), its output direction, both gains.
    Sign: the held axis points into the right half of the rate-map frame (angle in (-90, 90] deg)."""
    u, s, vt = np.linalg.svd(G); v, w = vt[1].copy(), u[:, 1].copy()
    if not (-np.pi / 2 < mapangle(v) <= np.pi / 2):
        v, w = -v, -w
    return v, w, s


def hd_curve(hd, a, nb=60):                                   # as in fig2.py (6-deg bins, Gaussian of one bin, activity-weighted vector)
    e = np.linspace(0, 2 * np.pi, nb + 1); i = np.clip(np.digitize(np.mod(hd, 2 * np.pi), e) - 1, 0, nb - 1)
    act = np.bincount(i, weights=np.clip(a, 0, None), minlength=nb); occ = np.bincount(i, minlength=nb)
    c = act / np.maximum(occ, 1)
    k = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2); k /= k.sum()
    c = np.convolve(np.r_[c[-3:], c, c[:3]], k, mode="same")[3:-3]
    ctr = 0.5 * (e[1:] + e[:-1]); zc = np.sum(c * np.exp(1j * ctr))
    return ctr, c, np.abs(zc) / max(np.sum(c), 1e-12), np.angle(zc)


# ======================================================================== analysis (all at push 0.4 unless stated)
A_ = {}
for tag, cls, col in NETS:
    z = Z[tag]; D = z["delta"]; sel = np.where(np.isclose(D, 0.4))[0]; n = z["X"].shape[0]; lam = float(z["lam"])
    cells, amp, prof = [], [], []
    NBD = 16; ed = np.linspace(-np.pi, np.pi, NBD + 1); cen = 0.5 * (ed[1:] + ed[:-1])
    for b in sel:
        X = z["X"][:, b].astype(float); V = np.gradient(X, axis=0); G = z["G"][b]; v, w, s = held_axis(G)
        th = mapangle(V); th_h = float(mapangle(v))
        for k in range(z["A"].shape[2]):
            a = z["A"][:, b, k].astype(float)
            _, _, R, pref = hd_curve(th, a)
            null = [hd_curve(th, np.roll(a, int(rng.integers(2000, n - 2000))))[2] for _ in range(20)]
            cells.append(dict(b=int(b), k=k, R=R, pref=pref, rel=float(np.angle(np.exp(1j * (pref - th_h)))), thr=float(np.percentile(null, 95))))
        # D: lean along the held axis against running direction
        P = z["P"][:, b].astype(float)
        Rr = P - X @ G.T; Rr = Rr - uniform_filter1d(Rr, 2001, axis=0, mode="nearest"); r2 = Rr @ w / lam
        rel = np.angle(np.exp(1j * (np.arctan2(V[:, 1], V[:, 0]) - np.arctan2(v[1], v[0]))))
        ix = np.clip(np.digitize(rel, ed) - 1, 0, NBD - 1); m_ = np.array([np.mean(r2[ix == i]) for i in range(NBD)])
        prof.append(m_); amp.append(2 * np.mean(m_ * np.cos(cen)))
    tuned = [c for c in cells if c["R"] > c["thr"]]
    gains = {d: np.round(np.median(z["gains"][np.isclose(D, d)], 0), 3).tolist() for d in sorted(set(D.tolist()))}
    A_[tag] = dict(cls=cls, col=col, cells=cells, tuned=tuned, amp=amp, prof=np.mean(prof, 0), cen=cen, gains=gains)
    within = lambda deg: sum(1 for c in tuned if min(abs(c["rel"]), np.pi - abs(c["rel"])) < np.radians(deg))
    log.append(f"{tag} ({cls}) push 0.4: 36 cells, vector length median {np.median([c['R'] for c in cells]):.3f}; tuned {len(tuned)} of 36 "
               f"(R above the 95th percentile of 20 copies shifted by >= 2,000 tau); tuned cells preferring a direction within 15 deg of the held "
               f"axis {within(15)}, within 30 deg {within(30)}; preferring the + / - direction along it "
               f"{sum(1 for c in tuned if abs(c['rel']) < np.pi / 2)} / {sum(1 for c in tuned if abs(c['rel']) >= np.pi / 2)}")
    log.append(f"  D (lean): cosine amplitude of the displacement along the held axis per path (wavelengths) {np.round(amp, 3).tolist()}, mean "
               f"{np.mean(amp):.3f}; profile (16 bins from -180 deg) {np.round(np.mean(prof, 0), 3).tolist()}")
    log.append(f"  F (gains, median over 4 paths, [followed, held]) by push {gains}")

# ---------------------------------------------------------------- B and C: the band cell of Figure 2E and its path
zb = Z["L15hex_s31"]; bB, kB = 1, 6; lamB = float(zb["lam"])
XB = zb["X"][:, bB].astype(float); aB = np.clip(zb["A"][:, bB, kB].astype(float), 0, None); GB = zb["G"][bB]
VB = np.gradient(XB, axis=0); spB = np.linalg.norm(VB, axis=1) + 1e-12
vB, wB, sB = held_axis(GB)
alongB = (VB @ vB) / spB
plus, minus = alongB > 0.5, alongB < -0.5                       # within 60 deg of each direction along the held axis
if aB[plus].mean() < aB[minus].mean():
    vB, wB = -vB, -wB; alongB = -alongB; plus, minus = minus, plus
LB = float(zb["arena"]) * lamB; nbB = int(round(float(zb["arena"]) * 8))
m_all, m_p, m_m = firing_map(XB, aB, LB, nbB), firing_map(XB[plus], aB[plus], LB, nbB), firing_map(XB[minus], aB[minus], LB, nbB)
relB = np.angle(np.exp(1j * (mapangle(VB) - mapangle(vB))))
eB = np.linspace(-np.pi, np.pi, 25); iB = np.clip(np.digitize(relB, eB) - 1, 0, 23)
tunB = np.bincount(iB, weights=aB, minlength=24) / np.maximum(np.bincount(iB, minlength=24), 1); cenB = np.degrees(0.5 * (eB[1:] + eB[:-1]))
log.append(f"B: L15hex_s31 path {bB} (push {zb['delta'][bB]}), cell {kB}: mean activity running the preferred way along the held axis "
           f"{aB[plus].mean():.3f}, the other way {aB[minus].mean():.3f} (ratio {aB[plus].mean() / aB[minus].mean():.2f}); share of time within "
           f"60 deg of each way {plus.mean():.2f} and {minus.mean():.2f}; gains of the path (followed, held) {np.round(sB, 3).tolist()}; "
           f"tuning curve peak {tunB.max():.3f} at {cenB[np.argmax(tunB)]:.0f} deg, minimum {tunB.min():.3f} at {cenB[np.argmin(tunB)]:.0f} deg")
# C
PB = zb["P"][:, bB].astype(float)
u_, s_, vt_ = np.linalg.svd(GB)
af, ah = (XB - XB[0]) @ vt_[0] / lamB, (XB - XB[0]) @ vt_[1] / lamB
pf, ph = PB @ u_[:, 0] / lamB, PB @ u_[:, 1] / lamB
vh = np.gradient(ah); vs = np.convolve(vh, np.ones(21) / 21, "same")
up, dn = vs > 0.5 * np.abs(vs).max() * 0.6, vs < -0.5 * np.abs(vs).max() * 0.6
WN = 900; best = max(range(0, len(ah) - WN, 50), key=lambda i: np.ptp(ah[i:i + WN]) + np.ptp(af[i:i + WN])); sl = slice(best, best + WN)
log.append(f"C: same path, all 20,000 tau: range along the held axis, animal {np.ptp(ah):.2f} wavelengths, pattern {np.ptp(ph):.2f}; along the "
           f"followed axis, animal {np.ptp(af):.2f}, pattern {np.ptp(pf):.2f}; correlation of the pattern position along the held axis with the "
           f"running velocity along it (smoothed over 21 tau) {np.corrcoef(ph, vs)[0, 1]:.2f}; median pattern position running one way "
           f"{np.median(ph[up]):+.3f}, the other way {np.median(ph[dn]):+.3f} wavelengths (half-difference {0.5 * (np.median(ph[up]) - np.median(ph[dn])):.3f}); "
           f"window drawn tau {best} to {best + WN}: animal range {np.ptp(ah[sl]):.2f}, pattern range {np.ptp(ph[sl]):.2f} wavelengths")

# ---------------------------------------------------------------- G: stretched grid examples (L15hex_s38, push 0.4)
zs = Z["L15hex_s38"]; selS = np.where(np.isclose(zs["delta"], 0.4))[0]; LS = float(zs["arena"]) * float(zs["lam"]); nbS = int(round(float(zs["arena"]) * 8))
scell = []
for b in selS:
    X = zs["X"][:, b].astype(float); th = mapangle(np.gradient(X, axis=0)); v, w, s = held_axis(zs["G"][b])
    for k in range(zs["A"].shape[2]):
        mp = firing_map(X, zs["A"][:, b, k], LS, nbS); sc = scores(mp); hc = hd_curve(th, zs["A"][:, b, k].astype(float))
        scell.append(dict(b=int(b), p=int(b - selS[0]), k=k, mp=mp, ell=sc["ellipticity"], band=sc["band_score"], grid=sc["gridness"], hc=hc,
                          th_h=float(mapangle(v)), act=float(np.nanmean(mp))))
actm = np.median([c["act"] for c in scell])
allE = np.sort([c["ell"] for c in scell if c["ell"] is not None]); allBd = np.sort([c["band"] for c in scell])
rk = lambda v_, ref: np.searchsorted(ref, v_) / len(ref)
okc = [c for c in scell if c["act"] >= actm and c["ell"] is not None]
for c in okc:
    c["dist"] = abs(rk(c["ell"], allE) - 0.5) + abs(rk(c["band"], allBd) - 0.5)
exS = sorted(okc, key=lambda c: c["dist"])[:2]
log.append(f"G: L15hex_s38 push 0.4, 36 cells: ellipticity median {np.median(allE):.2f}, band score median {np.median(allBd):.2f}, gridness median "
           f"{np.nanmedian([c['grid'] for c in scell if c['grid'] is not None]):.2f}, vector length median {np.median([c['hc'][2] for c in scell]):.3f}; "
           "examples (more active half, nearest the medians of ellipticity and band score): " +
           "; ".join(f"path {c['p']} cell {c['k']}: ellipticity {c['ell']:.2f}, band score {c['band']:.2f}, gridness {c['grid']:.2f}, R {c['hc'][2]:.3f}" for c in exS))

# ======================================================================== figure
W_MM, H_MM = 160.0, 222.0
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
box = lambda x, y, w, h: [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]
def text(x, y, s, **kw):
    kw.setdefault("fontsize", FS); return fig.text(x / W_MM, 1 - y / H_MM, s, **kw)
def letter(x, y, s):
    text(x, y, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")

# ---------------------------------------------------------------- A: cartoon
def pattern(shift_y, n=220, span=3.2):
    row = np.sqrt(3) / 2
    y, x = np.mgrid[span / 2:-span / 2:n * 1j, -span / 2:span / 2:n * 1j]
    kk = 4 * np.pi / np.sqrt(3)
    p = sum(np.cos(kk * (np.cos(t) * x + np.sin(t) * (y - shift_y * row))) for t in np.radians([90, 210, 330]))
    return np.clip((p + 1.5) / 4.5, 0, 1) ** 1.6, span, row

letter(0, 0.5, "A")
cellpos = (0.0, -0.30 * np.sqrt(3) / 2)                         # the cell sits 0.3 of a row spacing below a row of bumps
LEAN = 0.18                                                      # drawn lean, in row spacings (= wavelengths; measured 0.12 to 0.18, panel D)
PW, YT = 31.0, 10.0
XS = [16.0, 68.0, 120.0]
heads = [("at rest", 0.0, None), ("running down the held axis", -LEAN, "down"), ("running up the held axis", +LEAN, "up")]
for i, (t, sh, way) in enumerate(heads):
    ax = fig.add_axes(box(XS[i], YT, PW, PW))
    p, span, row = pattern(sh)
    ax.imshow(p, cmap="Greys_r", vmin=0, vmax=1, extent=[-span / 2, span / 2, -span / 2, span / 2], interpolation="bilinear")
    ax.axhline(sh * row, color=PINK, lw=0.9, ls=(0, (4, 3)))
    if sh != 0:
        ax.axhline(0, color="#BBBBBB", lw=0.7, ls=(0, (1, 2)))
        ax.add_patch(FancyArrowPatch((1.25, 0), (1.25, sh * row * 2.0), arrowstyle="-|>", mutation_scale=9, color=PINK, lw=1.5, shrinkA=0, shrinkB=0, zorder=6))
        yy = -0.75 if way == "down" else 0.75                   # the animal's running direction, beside the panel
        ax.annotate("", xy=(1.95, yy), xytext=(1.95, -yy), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, mutation_scale=9), annotation_clip=False)
    ax.add_patch(Circle(cellpos, 0.085, fc=YEL, ec="k", lw=0.9, zorder=5))
    ax.set_xticks([]); ax.set_yticks([])
    text(XS[i] + PW / 2, YT - 1.5, t, ha="center", va="bottom")
    if i == 0:
        ax.annotate("", xy=(1.5, -1.78), xytext=(-1.5, -1.78), arrowprops=dict(arrowstyle="<|-|>", color="k", lw=1.0), annotation_clip=False)
        text(XS[0] + PW / 2, YT + PW + 3.6, "slides along its rows", ha="center", va="top")
        ax.annotate("", xy=(-1.78, 1.0), xytext=(-1.78, -1.0), arrowprops=dict(arrowstyle="<|-|>", color=PINK, lw=1.0), annotation_clip=False)
        text(XS[0] - 7.6, YT + PW / 2, "held axis", rotation=90, ha="center", va="center", color=PINK)
        ax.annotate("a cell", xy=(cellpos[0] + 0.09, cellpos[1] - 0.06), xytext=(0.45, -1.30), fontsize=FS, color=YEL,
                    arrowprops=dict(arrowstyle="-", color=YEL, lw=0.8))
    else:
        lab = "its row leans towards the cell,\nwhich fires more" if way == "down" else "its row leans away from the cell,\nwhich fires less"
        text(XS[i] + PW / 2, YT + PW + 1.2, lab, ha="center", va="top", linespacing=1.05)
        text(XS[i] + PW + 6.4, YT + PW / 2, "running", rotation=90, ha="center", va="center", fontsize=FS_SMALL, color="k")

# ---------------------------------------------------------------- B: the band cell split by running direction
YB_ = 52.0; letter(0, YB_, "B")
text(7.0, YB_ + 0.3, "band cell of Figure 2E (one colour scale)", va="top", color="#444444")
VMAXB = np.nanpercentile(m_p, 99.5)
CMB = plt.get_cmap("jet").copy(); CMB.set_bad("white")
MAPB, XB0 = 25.0, 7.0
for i, (m, t, d, val) in enumerate(((m_all, "all runs", None, aB.mean()), (m_p, "running one way", vB, aB[plus].mean()),
                                     (m_m, "the other way", -vB, aB[minus].mean()))):
    x0 = XB0 + i * (MAPB + 4.0)
    ax = fig.add_axes(box(x0, YB_ + 9.0, MAPB, MAPB))
    ax.imshow(np.ma.masked_invalid(m), cmap=CMB, vmin=0, vmax=VMAXB, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    text(x0 + MAPB / 2, YB_ + 8.4, t, ha="center", va="bottom")
    text(x0 + MAPB / 2, YB_ + 9.0 + MAPB + 0.6, f"mean {val:.2f}", ha="center", va="top", fontsize=FS_SMALL)
    if d is not None:
        c = (nbB - 1) / 2; dd = np.array(d) * nbB * 0.30
        ax.annotate("", xy=(c + dd[1], c + dd[0]), xytext=(c - dd[1], c - dd[0]), arrowprops=dict(arrowstyle="-|>", color="w", lw=1.8, mutation_scale=13))
axt = fig.add_axes(box(108.0, YB_ + 9.0, 48.0, 21.0))
axt.plot(cenB, tunB, color=PINK, lw=1.4, zorder=3)
axt.set_xlim(-180, 180); axt.set_xticks([-180, -90, 0, 90, 180]); axt.set_ylim(0, None)
axt.set_xlabel("Running direction from\nthe held axis (deg)", linespacing=1.0); axt.set_ylabel("Mean activity"); F.tidy(axt)

# ---------------------------------------------------------------- C: the pattern leans and does not propagate
YC_ = 93.0; letter(0, YC_, "C")
t_ = np.arange(WN)
axc1 = fig.add_axes(box(20.0, YC_ + 5.5, 136.0, 14.0))
a0 = ah[sl] - np.median(ph); p0 = ph[sl] - np.median(ph)
axc1.plot(t_, a0 - a0.mean() + 0.0, color="k", lw=1.0)
axc1.plot(t_, p0, color=PINK, lw=1.8)
yl = np.ceil(np.max(np.abs(a0 - a0.mean())) * 2) / 2
axc1.set_xlim(0, WN); axc1.set_ylim(-yl, yl); axc1.set_xticklabels([]); axc1.set_ylabel("Held axis\n(λ)", linespacing=1.0); F.tidy(axc1)
axc1.text(430, -yl * 0.62, "animal", color="k", ha="left", va="center", fontsize=FS)
axc1.text(6, 0.18 * yl, "pattern", color=PINK, ha="left", va="bottom", fontsize=FS)
axc2 = fig.add_axes(box(20.0, YC_ + 25.5, 136.0, 14.0))
axc2.fill_between(t_, -0.3, 0.3, where=vs[sl] > 0, color="#E3E3E3", lw=0, step="mid")
axc2.plot(t_, p0, color=PINK, lw=1.4); axc2.axhline(0, color="#888888", lw=0.6, ls=(0, (2, 2)))
axc2.set_xlim(0, WN); axc2.set_ylim(-0.3, 0.3); axc2.set_yticks([-0.2, 0, 0.2]); axc2.set_xlabel("Time (τ)", labelpad=1.0)
axc2.set_ylabel("Pattern\n(λ)", linespacing=1.0); F.tidy(axc2)
text(20.0, YC_ + 0.6, "positions along the held axis", va="top", color="#444444")
text(20.0, YC_ + 20.6, "the pattern enlarged (grey, running one way along the held axis; white, the other way)", va="top", color="#444444")

# ---------------------------------------------------------------- D: lean against running direction
YD_ = 144.0; letter(0, YD_, "D")
axd = fig.add_axes(box(17.0, YD_ + 4.0, 56.0, 25.0))
for tag, cls, col in NETS:
    r_ = A_[tag]; cen = r_["cen"]; pm = r_["prof"]
    axd.plot(np.degrees(np.r_[cen, cen[0] + 2 * np.pi]), np.r_[pm, pm[0]], "-", color=col, lw=1.0)
axd.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
axd.set_xlim(-180, 180); axd.set_xticks([-180, -90, 0, 90, 180]); axd.set_ylim(-0.3, 0.32); axd.set_yticks([-0.2, 0, 0.2])
axd.set_xlabel("Running direction from\nthe held axis (deg)", linespacing=1.0); axd.set_ylabel("Lean (λ)"); F.tidy(axd)

# ---------------------------------------------------------------- E: preferred running direction over the full circle
letter(80.0, YD_, "E")
axe = fig.add_axes(box(84.0, YD_ + 2.0, 36.0, 36.0), projection="polar")
NBE = 36; bottom = np.zeros(NBE); cE = np.radians(np.arange(NBE) * 10.0)          # 10-deg bins centred on 0, 10, ... 350 deg (0 and 180 on the held axis)
for key, col in (("rol", PINK), ("line", ORANGE), ("torus", BLUE)):
    vals = [c["rel"] for tag, cls, _ in NETS if cls == key for c in A_[tag]["tuned"]]
    h = np.bincount(((np.degrees(vals) + 5.0) % 360.0 // 10.0).astype(int), minlength=NBE)[:NBE]
    axe.bar(cE, h, width=2 * np.pi / NBE * 0.92, bottom=bottom, color=col, lw=0, zorder=3)
    bottom += h
    log.append(f"E: {CLASS_NAME[key]}: {len(vals)} tuned cells at push 0.4 (of {36 * sum(1 for t in NETS if t[1] == key)}); preferred direction "
               f"within 30 deg of either direction along the held axis {sum(1 for v_ in vals if min(abs(v_), np.pi - abs(v_)) < np.radians(30))}")
rmax = bottom.max()
axe.plot([0, 0], [0, rmax * 1.12], color=PINK, lw=0.8, ls=(0, (2, 1.5)), zorder=2); axe.plot([np.pi, np.pi], [0, rmax * 1.12], color=PINK, lw=0.8, ls=(0, (2, 1.5)), zorder=2)
axe.set_ylim(0, rmax * 1.12); axe.set_yticks([]); axe.set_xticks(np.radians([0, 180])); axe.set_xticklabels(["0°", "180°"])
axe.tick_params(axis="x", pad=0.5); axe.grid(False); axe.spines["polar"].set_color("#999999"); axe.spines["polar"].set_linewidth(0.6)
log.append(f"E: outer ring of the polar histogram = {int(rmax)} cells per 10-deg bin (largest stacked bin)")
for i, (lab, col) in enumerate((("ring of lattices", PINK), ("propagated close\nto a line", ORANGE), ("torus topology", BLUE))):
    text(127.0, YD_ + 6.0 + i * 8.5, lab, color=col, va="top", linespacing=1.0)
text(127.0, YD_ + 32.0, "tuned cells at push 0.4;\ndashed, the held axis", va="top", fontsize=FS_SMALL, color="#444444", linespacing=1.0)

# ---------------------------------------------------------------- F: gain along the held axis against running speed
YF_ = 186.0; letter(0, YF_, "F")
axf = fig.add_axes(box(17.0, YF_ + 4.0, 33.0, 24.0))
for tag, cls, col in NETS:
    g_ = A_[tag]["gains"]; ds = sorted(g_); axf.plot(ds, [g_[d][1] for d in ds], "o-", color=col, ms=2.4, lw=0.9)
axf.set_xlim(0.35, 0.85); axf.set_xticks([0.4, 0.6, 0.8]); axf.set_ylim(0, 1.08); axf.set_yticks([0, 0.5, 1])
axf.set_xlabel("Running speed\n(units per τ)", linespacing=1.0); axf.set_ylabel("Gain along\nthe held axis", linespacing=1.0); F.tidy(axf)

# ---------------------------------------------------------------- G: the stretched grid, the milder case
letter(54.0, YF_, "G")
text(60.5, YF_ + 0.3, "stretched grid cells, lattice propagated close to a line", va="top", color=ORANGE)
MW_, AW_, PW_ = 18.0, 13.5, 13.5
CM_MAP = plt.get_cmap("jet").copy(); CM_MAP.set_bad("white")
for j, c in enumerate(exS):
    x0 = 60.0 + j * 50.0; y0 = YF_ + 7.0
    ax1 = fig.add_axes(box(x0, y0, MW_, MW_)); ax1.imshow(np.ma.masked_invalid(c["mp"]), cmap=CM_MAP, vmin=0, vmax=0.75, interpolation="nearest"); F.image_axis(ax1)
    ac = RM.autocorr(c["mp"]); cc = np.array(ac.shape) // 2; h = int(2.2 * 8)
    ax2 = fig.add_axes(box(x0 + MW_ + 1.5, y0 + (MW_ - AW_) / 2, AW_, AW_))
    ax2.imshow(ac[cc[0] - h:cc[0] + h + 1, cc[1] - h:cc[1] + h + 1], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"); ax2.set_xticks([]); ax2.set_yticks([])
    for s_ in ax2.spines.values():
        s_.set_visible(True); s_.set_linewidth(0.8); s_.set_color("#333333")
    ax3 = fig.add_axes(box(x0 + MW_ + 1.5 + AW_ + 2.0, y0 + (MW_ - PW_) / 2, PW_, PW_), projection="polar")
    ctr, cv, R, pref = c["hc"]
    ax3.plot([c["th_h"], c["th_h"] + np.pi], [1.08, 1.08], color=PINK, lw=0.0)
    ax3.plot([c["th_h"], c["th_h"]], [0, 1.08], color=PINK, lw=0.8, ls=(0, (2, 1.5))); ax3.plot([c["th_h"] + np.pi] * 2, [0, 1.08], color=PINK, lw=0.8, ls=(0, (2, 1.5)))
    ax3.plot(np.r_[ctr, ctr[0]], np.r_[cv, cv[0]] / max(cv.max(), 1e-12), color=ORANGE, lw=1.1)
    ax3.set_ylim(0, 1.08); ax3.set_xticks([]); ax3.set_yticks([]); ax3.grid(False)
    ax3.spines["polar"].set_linewidth(0.6); ax3.spines["polar"].set_color("#999999")
    num = lambda v_: f"{v_:.2f}".replace("-", "−")
    text(x0 + MW_ + 1.5 + AW_ / 2, y0 + MW_ + 0.5, f"ellipticity {num(c['ell'])}", ha="center", va="top", fontsize=FS_SMALL)
    text(x0 + MW_ + 1.5 + AW_ + 2.0 + PW_ / 2, y0 + MW_ + 0.5, f"R {num(c['hc'][2])}", ha="center", va="top", fontsize=FS_SMALL)

log.append(figscheme.fonts_line(fig, who="figS04_direction_tuning.py"))
png, pdf = os.path.join(HERE, "figSX4_v3.png"), os.path.join(HERE, "figSX4_v3.pdf")
fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.02); fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
from PIL import Image
with Image.open(png) as im:
    wpx, hpx = im.size
log.append(f"output: figSX4_v3.png {wpx} x {hpx} px at 300 dpi = {wpx / 300 * 25.4:.1f} x {hpx / 300 * 25.4:.1f} mm (tight bounding box); figSX4_v3.pdf")
open(os.path.join(HERE, "figSX4_v3.log"), "w").write("\n".join(log) + "\n")
print("\n".join(log))
