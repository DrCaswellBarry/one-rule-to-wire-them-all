"""Figure S9, panel C: the angular structure of phase similarity would distinguish a banded map from a lattice.

Serves Figure S9 (supplement page S9; Results, "Learned connectivity predicts a periodic map of grid phase, which is supported by published data", and STAR Methods, "Angular structure"). The panel shows three plots (one per shell of distance) of the expected angular profile for a banded map and for a lattice, the
profile of a pooled Gu-like simulation with every field's map axis at angle 0, and the detection power.
An earlier form of this panel is a saved raster, data/records/angular_structure_panel_v2.png, drawn by analysis/angular_structure.py
(make_figures, "compact panel", 88 x 46 mm at 300 dpi). This script draws the same three plots as vectors at 160 mm with panel text at the
text scheme's sizes (labels, titles and notes 9.5 pt; numeric tick labels 8.5 pt; the Gu and Heys tick labels, names with a number,
9.5 pt). Everything drawn is computed exactly as in angular_structure.py:
  * the curves are expected_profile (analytic) at the fitted amplitude G = 0.18 (angular_structure_v2.json, meta.model);
  * the circles in the two left plots are aligned_profile: the pooled Gu-like simulation with every field's map axis at angle 0, seeded by
    the same key as before, so identical to the raster's;
  * the detection-power plot is OUT["headline"] of angular_structure_v2.json (filled circle, fitted noise, with its 95% bootstrap interval;
    open circles, noise 2x more or less, joined by a line; dashed line, false-positive rate 0.05).
The run behind the saved record was made with AS_G_FIT=0.18 AS_LAMBDAS=210 AS_TAG=_v2 AS_PANEL_LETTER="" (the environment is set below
before the module is imported).
Fidelity check: draw(..., legacy sizes and geometry) reproduces angular_structure_panel_v2.png (see the log: pixel difference).
The raster's note is kept, at 9.5 pt, on one line under the figure; there is no panel letter.
Inputs: data/records/angular_structure_v2.json and angular_structure_panel_v2.png (the fidelity check only); the simulation in
analysis/angular_structure.py.
Outputs: out/figS11_v2.png, .pdf and .log (the file stem is the one used when the page was drawn).
Command that produced the paper's figure: python figures/figS09b_angular.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json
os.environ.setdefault("AS_G_FIT", "0.18")
os.environ.setdefault("AS_LAMBDAS", "210")
os.environ.setdefault("AS_TAG", "_v2")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import figstyle as F
import figscheme
import angular_structure as AS              # module-level constants and _gen_pairs; main() is not run on import

W_MM = 160.0
FS_LET, FS, FS_TICK = 12, 9.5, 8.5
S = 1.89                                      # the enlargement of the raster; lines, markers and ticks are scaled by it so the plots look as before
C_RING, C_TORUS = F.C["ring"], F.C["torus"]
OUT = json.load(open(paths.rec("angular_structure_v2.json")))
LAMBDAS = AS.LAMBDAS
SHELL_NAMES, SHELL_CENTRES, SHELL_HW = AS.SHELL_NAMES, AS.SHELL_CENTRES, AS.SHELL_HW
DESIGNS, SIGMA_PHI = AS.DESIGNS, AS.SIGMA_PHI
pr_fit = AS.level_params(LAMBDAS[-1], "fitted", "half-half")
G_fit = AS.G_FIT


def expected_profile(kind, lo, hi, G=None, nth=181, nr=200):
    """angular_structure.make_figures.expected_profile, as in angular_structure.py: expected S(r, t) averaged over the shell (weights r), minus its mean."""
    r = np.linspace(lo, hi, nr)[:, None]; th = np.linspace(0, np.pi, nth)[None, :]; k = 2 * np.pi
    dx, dy = r * np.cos(th), r * np.sin(th)
    s2 = SIGMA_PHI ** 2
    if kind == "band":
        a = 1.0 if G is None else G * np.exp(-s2)
        Sx = a * np.cos(k * dx)
    else:
        a1 = a2 = 1.0 if G is None else G * np.exp(-s2)
        a3 = 1.0 if G is None else G * np.exp(-2 * s2)
        Sx = (a1 * np.cos(k * dx) + a2 * np.cos(k * (0.5 * dx + np.sqrt(3) / 2 * dy)) + a3 * np.cos(k * (-0.5 * dx + np.sqrt(3) / 2 * dy))) / 3
    prof = (Sx * r).sum(0) / r.sum()
    return np.degrees(th[0]), prof - prof.mean()


def aligned_profile(kind, lam, D=250, nbins=18):
    """angular_structure.make_figures.aligned_profile, as in angular_structure.py: pooled Gu-like simulation with every field's map axis at t = 0."""
    rng = np.random.default_rng(AS.seed_from_key(f"fig|aligned|{kind}|{lam}"))
    sx, pi = pr_fit["sigma_x_um"] * lam / LAMBDAS[-1], pr_fit["pi"]
    acc = {sn: [np.zeros(nbins), np.zeros(nbins)] for sn in SHELL_NAMES}
    for _ in range(D // 50):
        d, u, Sx, pv = AS._gen_pairs(rng, AS.GU, lam, kind, sx, pi, SIGMA_PHI, 50, fixed_rot=True)
        t = np.mod(np.angle(u), np.pi)
        for si, (sn, ctr) in enumerate(zip(SHELL_NAMES, SHELL_CENTRES)):
            m = pv & (d >= (ctr - SHELL_HW) * lam) & (d < (ctr + SHELL_HW) * lam)
            b = np.minimum((t[m] / np.pi * nbins).astype(int), nbins - 1)
            acc[sn][0] += np.bincount(b, weights=Sx[m], minlength=nbins); acc[sn][1] += np.bincount(b, minlength=nbins)
    out = {}
    for sn in SHELL_NAMES:
        mu = acc[sn][0] / np.maximum(acc[sn][1], 1)
        out[sn] = (np.linspace(0, 180, nbins, endpoint=False) + 90 / nbins, mu - np.sum(acc[sn][0]) / np.sum(acc[sn][1]))
    return out


PROF = {k: aligned_profile(k, LAMBDAS[-1]) for k in ("band", "lattice")}

# the sizes and line scales of the raster (legacy, for the fidelity check) and of the scheme (new)
LEGACY = dict(lab=6, tick=5, title=5.2, word=5.4, hdr=5.0, cat=4.6, note=3.4, k=1.0)
NEW = dict(lab=FS, tick=FS_TICK, title=FS, word=FS, hdr=FS, cat=FS, note=None, k=S)


def draw(fig, rects, st, log=None):
    """The three plots of angular_structure.make_figures' compact panel on three axes rectangles (figure fractions), with sizes from st."""
    k = st["k"]
    axs = []
    for col, (sn, ctr) in enumerate(zip(SHELL_NAMES, SHELL_CENTRES)):
        ax = fig.add_axes(rects[col]); axs.append(ax)
        lo, hi = ctr - SHELL_HW, ctr + SHELL_HW
        for kind, colr in (("band", C_RING), ("lattice", C_TORUS)):
            th, ex = expected_profile(kind, lo, hi, G=G_fit)
            ax.plot(th, ex, color=colr, lw=0.8 * k)
            xa, ya = PROF[kind][sn]
            ax.plot(xa, ya, "o", color=colr, ms=1.7 * k, mfc="white", mew=0.5 * k)
            if log is not None:
                log.append(f"{sn}: {kind}: aligned profile {[round(float(v), 4) for v in ya]} at {[round(float(v), 1) for v in xa]} deg; expected curve range {ex.min():.4f} to {ex.max():.4f}")
        ax.axhline(0, color="#CCCCCC", lw=0.4 * k)
        ax.set_xlim(0, 180); ax.set_xticks([0, 90, 180]); ax.set_ylim(-0.32, 0.35) if col == 0 else ax.set_ylim(-0.32, 0.20)
        ax.set_xlabel("Angle from map axis (°)")
        ax.set_title(f"{ctr:.1f} λ: " + ("two-fold test" if col == 0 else "six-fold test"), fontsize=st["title"], pad=2 * (1 if k == 1.0 else 1.3))
        if col == 0:
            ax.set_ylabel("Similarity − shell mean")
            ax.text(155, 0.2, "ring", color=C_RING, fontsize=st["word"], ha="center"); ax.text(155, 0.07, "torus", color=C_TORUS, fontsize=st["word"], ha="center")
    ax = fig.add_axes(rects[2]); axs.append(ax)
    dnames = [(dn, lam) for dn in DESIGNS for lam in LAMBDAS]
    xs_ = [i + 0.35 * (i // len(LAMBDAS)) for i in range(len(dnames))]
    HM = OUT["headline"]
    for (dn, lam), x0 in zip(dnames, xs_):
        h = HM[dn][f"lambda_{int(lam)}"]
        for off, key, colr in ((-0.17, "two_fold", C_RING), (0.17, "six_fold", C_TORUS)):
            vals = {lv: h[lv]["half-half"][key] for lv in ("lower", "fitted", "higher")}
            ax.plot([x0 + off] * 2, [vals["higher"]["power"], vals["lower"]["power"]], color=colr, lw=0.9 * k, alpha=0.5, solid_capstyle="butt")
            ax.plot(x0 + off, vals["higher"]["power"], marker="o", ms=1.8 * k, color=colr, mfc="white", mew=0.6 * k)
            ax.plot(x0 + off, vals["lower"]["power"], marker="o", ms=1.8 * k, color=colr, mfc="white", mew=0.6 * k)
            ci = vals["fitted"]["power_ci"]
            ax.plot([x0 + off] * 2, ci, color=colr, lw=0.6 * k)
            ax.plot(x0 + off, vals["fitted"]["power"], marker="o", ms=3.0 * k, color=colr, mfc=colr, mew=0.0)
            if log is not None:
                log.append(f"power: {dn} {int(lam)} um, {key}: fitted noise {vals['fitted']['power']:.3f} (95% interval {ci[0]:.3f} to {ci[1]:.3f}); noise 2x more {vals['higher']['power']:.3f}, "
                           f"2x less {vals['lower']['power']:.3f}; false-positive rate at fitted noise {vals['fitted']['fpr']:.3f} (angular_structure_v2.json, headline)")
    ax.axhline(0.05, color="#888888", lw=0.5 * k, ls=(0, (2, 1.5)))
    ax.set_xticks(xs_); ax.set_xticklabels([f"{dn.split('-')[0]}\n{lam:.0f}" for dn, lam in dnames], fontsize=st["cat"])
    ax.set_ylim(-0.2, 1.04); ax.set_xlim(-0.5, xs_[-1] + 0.5); ax.set_ylabel("Detection power")
    ax.set_yticks([0, 0.5, 1.0]); ax.spines["left"].set_bounds(0, 1.04)
    ax.set_xlabel("Sampling, λ (µm)")
    ax.text(0.0, 1.03, "two-fold", color=C_RING, fontsize=st["hdr"], va="bottom", ha="left", transform=ax.transAxes)
    ax.text(0.36 if k == 1.0 else 0.42, 1.03, "six-fold", color=C_TORUS, fontsize=st["hdr"], va="bottom", ha="left", transform=ax.transAxes)
    return axs


def legacy_figure():
    """The compact panel as angular_structure.py drew it (88 x 46 mm, its rcParams), for the fidelity check."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 6, "axes.labelsize": 6, "xtick.labelsize": 5, "ytick.labelsize": 5,
                         "legend.fontsize": 5, "legend.frameon": False, "axes.linewidth": 0.5, "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(F.COL, F.mm(46)))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1.3], left=0.135, right=0.995, top=0.86, bottom=0.25, wspace=0.62)
    rects = [gs[0, c].get_position(fig).bounds for c in range(3)]
    axs = draw(fig, rects, LEGACY)
    axs[2].text(0.5, 0.075, "filled: fitted noise; open: 2x more or less\ndashed: false-positive rate", transform=axs[2].transAxes, fontsize=LEGACY["note"], ha="center", va="center",
                color="#444444", linespacing=1.3)
    return fig


if __name__ == "__main__":
    LOG = ["figS11_v2.log (figures/figS09b_angular.py): Figure S9C redrawn natively from angular_structure_v2.json and the simulation of angular_structure.py "
           "(compact panel); lambda 210 um, G 0.18, sigma_phi {:.4f} rad".format(SIGMA_PHI)]
    # --- fidelity check against the raster in the paper
    from PIL import Image
    rc0 = dict(plt.rcParams)
    fig0 = legacy_figure()
    chk = os.path.join(F.HERE, "_figS11_legacy_check.png")
    fig0.savefig(chk, dpi=300)
    plt.close(fig0)
    plt.rcParams.update(rc0)                                               # figstyle's rcParams back, then the scheme's
    if os.path.exists(chk):
        a = np.asarray(Image.open(chk).convert("RGB")).astype(float); b = np.asarray(Image.open(F.data("angular_structure_panel_v2.png")).convert("RGB")).astype(float)
        if a.shape == b.shape:
            d = np.abs(a - b).max(axis=2)
            LOG.append(f"fidelity check: this code at the raster's size (88 x 46 mm, 5 to 6 pt text) against angular_structure_panel_v2.png: {a.shape[1]} x {a.shape[0]} px, "
                       f"{100 * float((d > 40).mean()):.3f}% of pixels differ by more than 40 grey levels, mean absolute difference {float(d.mean()):.3f}")
        else:
            LOG.append(f"fidelity check: shapes differ {a.shape} {b.shape}")
        os.remove(chk)
    # --- the figure at 160 mm, in the scheme
    figscheme.apply_rc()
    plt.rcParams.update({"axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.0, "axes.spines.top": False, "axes.spines.right": False})
    H_MM = 77.0
    fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))
    mmbox = lambda x, y, w, h: [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]
    YT, AH = 9.0, 48.0                                                      # top of the axes (titles above), axes height
    rects = [mmbox(12.0, YT, 38.5, AH), mmbox(62.0, YT, 38.5, AH), mmbox(116.0, YT, 43.0, AH)]
    draw(fig, rects, NEW, LOG)
    fig.text(W_MM / W_MM, 1 - 72.0 / H_MM, "filled: fitted noise; open: 2x more or less; dashed: false-positive rate", fontsize=FS, ha="right", va="top", color="#444444")
    LOG.append(figscheme.fonts_line(fig))
    F.save(fig, "figS11_v2", LOG)
