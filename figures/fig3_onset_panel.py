"""The onset panel of Figure 3 (panel C of the paper): the amplitude of the pattern against loop gain, ramped up and down, with snapshots.

Serves Figure 3C (Results, "Properties of the sheet determine which attractor forms and how complex it can be"; STAR Methods, "Onset of patterning"). make_D2 draws, on one plot, the
pattern amplitude of a lattice (beta = 1.2) and of bands (beta = 0) as the loop gain is ramped up (solid) and down (dashed) over 2,400 tau,
with three snapshots of the sheet for each. The panel is drawn with the letter D here; fig3.py relabels it C (LETTER_MAP="D=C").
This module is imported by fig3.py; it has no main program.
Inputs: ramp_snaps.npz (experiments/ramp_snaps.py, loaded at import) and, through fig3_design.e_load, ramp_panel.json
(experiments/ramp_panel.py).
Outputs: the panel page <name>.png (300 dpi) in the folder set in fig3_design (fig3.py sets it to out/work).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys
import numpy as np
HERE = paths.OUT_DIR
import fig3_design as D                                         # noqa: E402  (house style, Page, loaders)
D.OUT = HERE
plt, F = D.plt, D.F
FS, FS_TICK = D.FS, D.FS_TICK
RING, TORUS = D.RING, D.TORUS
LOG = D.LOG
LOG[:] = ["fig3_onset_panel.log"]

# ================================================================================================ D
Z = np.load(paths.rec("ramp_snaps.npz"))
CROP = slice(90, 150)                       # central 60 x 60 units of the 240-unit sheet, about three wavelengths


def snap(tag, g):
    sg = Z[f"{tag}_snap_g"]
    i = int(np.argmin(np.abs(sg - g)))
    LOG.append(f"D snapshot {tag} at loop gain {sg[i]:.4f} (s.d. over the interior {Z[f'{tag}_sd'][np.argmin(np.abs(Z[f'{tag}_g'] - sg[i]))]:.3f})")
    return Z[f"{tag}_snaps"][i].astype(np.float32)[CROP, CROP], float(sg[i])


def thumb(P, img, x, y, s, edge):
    a = P.ax(x, y, s, s)
    a.imshow(img, cmap="gray", vmin=-0.75, vmax=0.75, interpolation="bilinear")
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color(edge); sp.set_linewidth(1.0)
    return a


def make_D2(up12, dn12, up0, dn0, name="fig3D_2_one_axis_snapshots"):
    """Both patterns on one plot (2,400 tau up solid, down dashed) and two rows of pictures (lattice above, bands below)."""
    P = D.Page(160.0, 52.0)
    P.letter("D")
    ax = P.ax(19.0, 7.0, 62.0, 33.0)
    upL = up12[1]
    ax.plot(upL["g"], upL["s"], color=TORUS, lw=1.4, zorder=3); ax.plot(dn12["g"], dn12["s"], color=TORUS, lw=1.4, ls=(0, (4, 2)), zorder=3)
    ax.plot(up0["g"], up0["s"], color=RING, lw=1.4, zorder=3); ax.plot(dn0["g"], dn0["s"], color=RING, lw=1.4, ls=(0, (4, 2)), zorder=3)
    D.arrow_on(ax, upL, 1.12, TORUS); D.arrow_on(ax, dn12, 0.955, TORUS); D.arrow_on(ax, up0, 1.15, RING); D.arrow_on(ax, dn0, 1.012, RING)
    D.e_axes_common(ax, thr_y=0.2)
    for t in list(ax.texts):
        if t.get_text() == "threshold":
            t.remove()
    ax.text(1.0, 0.585, "threshold", color="#777777", ha="center", va="bottom", fontsize=7.5)
    ax.text(0.996, 0.545, "noise decays", color="#888888", ha="right", va="center", fontsize=7.0)
    ax.text(1.004, 0.545, "noise grows", color="#888888", ha="left", va="center", fontsize=7.0)
    ax.annotate("", xy=(0.958, 0.515), xytext=(0.993, 0.515), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="#999999", lw=0.7))
    ax.annotate("", xy=(1.042, 0.515), xytext=(1.007, 0.515), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="#999999", lw=0.7))
    ax.set_ylim(0, 0.6)
    ax.text(0.905, 0.43, "lattice", color=TORUS, ha="left", va="bottom", fontsize=FS_TICK)
    ax.text(1.17, 0.30, "bands", color=RING, ha="center", va="top", fontsize=FS_TICK)
    ax.plot([1.105, 1.13], [0.12, 0.12], color="#555555", lw=1.2); ax.text(1.135, 0.12, "up", va="center", fontsize=FS_TICK)
    ax.plot([1.105, 1.13], [0.06, 0.06], color="#555555", lw=1.2, ls=(0, (4, 2))); ax.text(1.135, 0.06, "down", va="center", fontsize=FS_TICK)
    s, gap = 12.0, 3.2
    rows = ((TORUS, "lattice", (("lat_up", 1.01, "i"), ("lat_up", 1.03, "ii"), ("lat_down", 0.92, "iii"))),
            (RING, "bands", (("band_up", 1.03, "iv"), ("band_up", 1.10, "v"), ("band_down", 0.98, "vi"))))
    x0 = 96.0
    for ri, (col, rname, picks) in enumerate(rows):
        yt = 3.0 + ri * (s + 6.5)
        for j, (tag, g, lab) in enumerate(picks):
            img, gs = snap(tag, g)
            xt = x0 + j * (s + gap)
            thumb(P, img, xt, yt, s, col)
            P.text(xt + s / 2, yt + s + 0.4, f"{lab}  {'up' if 'up' in tag else 'down'} {gs:.2f}", ha="center", va="top", fontsize=7.5, color="#444444")
            r = upL if tag == "lat_up" else dn12 if tag == "lat_down" else up0 if tag == "band_up" else dn0
            gg, ss = (r["g"], r["s"]) if r["g"][0] < r["g"][-1] else (r["g"][::-1], r["s"][::-1])
            yv = float(np.interp(gs, gg, ss))
            ax.plot(gs, yv, "o", ms=3.4, mfc="white", mec="k", mew=0.8, zorder=6)
            off = {"i": (-2, 5), "ii": (-3, 4), "iii": (-3, 4), "iv": (4, -1), "v": (2, -9), "vi": (-3, 3)}[lab]
            ax.annotate(lab, (gs, yv), xytext=off, textcoords="offset points", fontsize=7.5,
                        ha="right" if off[0] < 0 else "left", color="#222222", zorder=7)
        P.text(x0 + 3 * (s + gap) + 0.5, yt + s / 2, rname, ha="left", va="center", fontsize=FS_TICK, color=col)
    P.save(name)
