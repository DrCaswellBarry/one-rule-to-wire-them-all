"""Panels of Figure 3 and Figure S8E: the three-dimensional test, and the loaders and house style of the onset panel.

Serves Figure S8E (the three-dimensional volume of a propagating lattice, make_D1; Results, "Properties of the sheet determine which attractor forms and how complex it can be",
and STAR Methods, "Three-dimensional sheets"), and Figure 3C (the module supplies Page, e_load, arrow_on and e_axes_common to
fig3_onset_panel.py, which fig3.py calls). make_E1 draws the onset panel in an earlier layout (two small plots side by side).

    python figures/fig3_design.py D1 E1      # a subset; with no argument, D1 and E1 are drawn
    LETTER_MAP="D=E" python figures/fig3_design.py D1       # the command that produced Figure S8E (the letter D is relabelled E)

Inputs: data/records/open3d_travel/*.json (checkpoints) and open3d_travel_*.npz (u_full is the last full volume; the two runs named in
d_render_pair) for D1; data/records/ramp_panel.json for E1 and e_load.
Outputs, in out/: fig3D_option1_renders_distance.png (Figure S8E), fig3D_render_variants.png, fig3E_option1_split.png and fig3_design.log.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, glob, math
import numpy as np

OUT = paths.OUT_DIR
import figstyle as F                                     # noqa: E402  (sets Agg, palette, base rcParams)
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402

# ------------------------------------------------------------------------------------------------ house style of Figure 3
FS_LET, FS, FS_TICK = 12, 9.5, 8.5
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "legend.fontsize": FS,
                     "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.labelpad": 2.0})
TORUS, RING, GREY = "#0072B2", "#D55E00", "#555555"
LOG = ["fig3_design.log"]


class Page:
    """A figure laid out in millimetres from the top left."""
    def __init__(self, w, h):
        self.W, self.H = w, h
        self.fig = plt.figure(figsize=(F.mm(w), F.mm(h)))

    def box(self, x, y, w, h):
        return [x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H]

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes(self.box(x, y, w, h), **kw)

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", FS)
        return self.fig.text(x / self.W, 1 - y / self.H, s, **kw)

    def letter(self, s, x=0.0, y=0.4):
        return self.text(x, y, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")

    def hline(self, x0, x1, y, **kw):
        self.fig.add_artist(Line2D([x0 / self.W, x1 / self.W], [1 - y / self.H] * 2, **kw))

    def save(self, stem):
        p = os.path.join(OUT, stem + ".png")
        self.fig.savefig(p, dpi=300)                     # fixed page size (no tight crop), so the stated mm are the real mm
        plt.close(self.fig)
        LOG.append(f"wrote {stem}.png ({self.W:g} x {self.H:g} mm at 300 dpi)")
        print("wrote", p)


# ================================================================================================ D: the 3-D test
LAM3 = 8.169731480341255                                 # wavelength in the 3-D runs ("wavelength" in the open3d_travel json)
D3DIR = paths.rec("open3d_travel")


def d_runs():
    runs = {}
    for f in sorted(glob.glob(os.path.join(paths.RECORDS, "open3d_travel", "open3d_travel_*.json"))):
        x = json.load(open(f))
        runs[x["tag"]] = x
    return runs


def d_peaks(V, k=6):
    """Strong spectral peaks of a block."""
    m = V.shape[0]
    P = np.abs(np.fft.fftn((V - V.mean()) * np.einsum("i,j,k->ijk", *[np.hanning(m)] * 3), s=(64, 64, 64))) ** 2
    f = np.fft.fftfreq(64)
    FZ, FY, FX = np.meshgrid(f, f, f, indexing="ij")
    FR = np.sqrt(FZ ** 2 + FY ** 2 + FX ** 2)
    P[(FR < 0.5 / LAM3) | (FR > 1.6 / LAM3)] = 0
    out = []
    for _ in range(k):
        i = np.unravel_index(np.argmax(P), P.shape)
        v = np.array([FZ[i], FY[i], FX[i]])
        out.append(v)
        P[np.sqrt((FZ - v[0]) ** 2 + (FY - v[1]) ** 2 + (FX - v[2]) ** 2) < 0.3 / LAM3] = 0
        P[np.sqrt((FZ + v[0]) ** 2 + (FY + v[1]) ** 2 + (FX + v[2]) ** 2) < 0.3 / LAM3] = 0
    return np.array(out)


def d_frame(Xcols):
    """Orthonormal frame (e1, e2, e3) in array (z, y, x) order with e3 along the columns of a column end state."""
    kv = d_peaks(Xcols, 3)
    e3 = np.linalg.svd(kv)[2][-1]
    e3 /= np.linalg.norm(e3)
    e1 = kv[0] - np.dot(kv[0], e3) * e3
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(e3, e1), e3


def render_cube(U, frame, h=14.0, n=56, level=0.45, elev=16, azim=-58, px=900, base=(0.64, 0.71, 0.80), soft=False, taper=0.25):
    """Isosurface (activity = level) of the volume U resampled on a cube of half-width h voxels in the given frame (e3 drawn vertical),
    rendered with matplotlib only: skimage marching cubes -> Poly3DCollection with Lambert shading, perspective camera; faces cut by the
    cube walls are drawn darker. Returns an RGBA image (white background cropped)."""
    from scipy.ndimage import map_coordinates
    from skimage.measure import marching_cubes
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    e1, e2, e3 = frame
    c = (np.array(U.shape) - 1) / 2
    s = np.linspace(-h, h, n)
    A, B, Cc = np.meshgrid(s, s, s, indexing="ij")
    pts = c[:, None, None, None] + e1[:, None, None, None] * A + e2[:, None, None, None] * B + e3[:, None, None, None] * Cc
    V = map_coordinates(U.astype(float), pts.reshape(3, -1), order=1).reshape(n, n, n)
    if soft:                                             # raised-cosine window over the outer `taper` of the half-width: closed shapes, no cut faces
        def w1(x):
            a = np.abs(x) / h
            return np.where(a < 1 - taper, 1.0, np.where(a > 1, 0.0, 0.5 * (1 + np.cos(np.pi * (a - 1 + taper) / taper))))
        W = w1(A) * w1(B) * w1(Cc)
        V = V * W + (1 - W) * (level - 0.75)
    step = 2 * h / (n - 1)
    Vp = np.pad(V, 1, constant_values=min(V.min(), level - 1))
    verts, faces, _, _ = marching_cubes(Vp, level=level, spacing=(step,) * 3)
    verts = verts - step - h
    tri = verts[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    cam = np.array([math.cos(math.radians(elev)) * math.cos(math.radians(azim)), math.cos(math.radians(elev)) * math.sin(math.radians(azim)),
                    math.sin(math.radians(elev))])
    Lk = cam + np.array([-0.35, 0.25, 0.75])
    Lk /= np.linalg.norm(Lk)
    lam = np.abs(nrm @ Lk)
    cut = np.all(np.abs(np.abs(tri) - h) < 0.6 * step, axis=(1, 2)) | np.any(np.all(np.abs(np.abs(tri) - h) < 0.6 * step, axis=1), axis=1)
    cut = np.zeros(len(tri), bool)
    for d in range(3):                                   # a face lying in a cube wall: all three vertices on the same wall
        for sgn in (-1, 1):
            cut |= np.all(np.abs(tri[:, :, d] - sgn * h) < 0.75 * step, axis=1)
    b = np.array(base)
    cols = np.clip(b[None, :] * (0.42 + 0.68 * lam[:, None]), 0, 1)
    cols[cut] = np.clip(b * 0.62, 0, 1)
    fig = plt.figure(figsize=(px / 300, px / 300), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.set_proj_type("persp", focal_length=0.55)
    ax.computed_zorder = False
    # cube outline: the three edges at the hidden corner first (covered by the surface), the other nine on top
    corners = np.array([[i, j, k] for i in (-h, h) for j in (-h, h) for k in (-h, h)], float)
    edges = [(a, b_) for a in range(8) for b_ in range(a + 1, 8) if np.sum(corners[a] != corners[b_]) == 1]
    hidden = np.argmin(corners @ cam)
    for a, b_ in ([] if soft else edges):
        back = hidden in (a, b_)
        ax.plot(*corners[[a, b_]].T, color="#B5B5B5" if back else "#8C8C8C", lw=0.5 if back else 0.6, zorder=1 if back else 5)
    ax.add_collection3d(Poly3DCollection(tri, facecolors=cols, edgecolors=cols, linewidths=0.08, zorder=3))
    ax.set_xlim(-h, h); ax.set_ylim(-h, h); ax.set_zlim(-h, h)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    m = np.where(np.any(img[:, :, :3] < 250, axis=2))
    pad = 4
    img = img[max(m[0].min() - pad, 0):m[0].max() + pad, max(m[1].min() - pad, 0):m[1].max() + pad]
    return img, len(tri)


def d_curves(runs):
    """Per run: t, correlation with the ideal lattice, distance propagated (lambda), and the end state."""
    out = {}
    for tag, x in runs.items():
        cps = [c for c in x["checkpoints"] if c.get("bcc_corr") is not None]
        t = np.array([c["t"] for c in cps], float)
        r = np.array([c["bcc_corr"] for c in cps], float)
        sp = x["summary"]["speed_median"]
        last = x["checkpoints"][-1]
        end = "lattice" if (last["rank"] == 3 and last["n_peaks"] == 6) else "columns" if (last["rank"] == 2 and last["n_peaks"] == 3) else "patchwork"
        out[tag] = dict(t=t, r=r, d=sp * t / LAM3, speed=sp, g=x["args"]["g0"], beta=x["args"]["beta"], end=end,
                        kind="ramp" if tag.startswith("ramp") else "rest" if tag.endswith("rest") else "big" if tag.startswith("big") else "travel")
    return out


def d_render_pair():
    zr = np.load(os.path.join(D3DIR, "open3d_travel_b12_g105_t00_m0_rest.npz"))
    zt = np.load(os.path.join(D3DIR, "open3d_travel_b12_g105_t02_m0.npz"))
    frame = d_frame(zt["X_all"][-1].astype(float))
    LOG.append(f"D renders: column axis of b12_g105_t02_m0 at 8,000 tau (z, y, x) {np.round(frame[2], 3).tolist()}; cube 28 voxels = "
               f"{28 / LAM3:.1f} wavelengths across, centred in the open volume; isosurface at activity 0.45 (max about 1.05)")
    imr, nr = render_cube(zr["u_full"], frame, h=16.0, n=60, soft=True)
    imt, nt = render_cube(zt["u_full"], frame, h=16.0, n=60, soft=True)
    LOG.append(f"D renders: {nr} and {nt} triangles (rest, propagating); soft-edged cube window, half-width 16 voxels with a raised-cosine taper "
               f"over the outer quarter (full weight within {0.75 * 32 / LAM3:.1f} wavelengths)")
    # variants sheet: hard-cut cube with outline vs soft window, for the README
    hr, _ = render_cube(zr["u_full"], frame)
    ht, _ = render_cube(zt["u_full"], frame)
    Pv = Page(160, 44)
    for k, (im, lab) in enumerate(((hr, "hard cut, at rest"), (ht, "hard cut, propagating"), (imr, "soft edge, at rest"), (imt, "soft edge, propagating"))):
        ax = Pv.ax(2 + k * 39.5, 6.0, 36.0, 36.0 * im.shape[0] / im.shape[1])
        ax.imshow(im, interpolation="lanczos"); F.image_axis(ax)
        Pv.text(2 + k * 39.5 + 18.0, 5.0, lab, ha="center", va="bottom", fontsize=FS_TICK)
    Pv.save("fig3D_render_variants")
    return imr, imt


def place_renders(P, imr, imt, x0, y0, w, gap, labels=("at rest", "propagating")):
    for k, (im, lab) in enumerate(((imr, labels[0]), (imt, labels[1]))):
        hh = w * im.shape[0] / im.shape[1]
        ax = P.ax(x0 + k * (w + gap), y0, w, hh)
        ax.imshow(im, interpolation="lanczos")
        F.image_axis(ax)
        P.text(x0 + k * (w + gap) + w / 2, y0 - 0.8, lab, ha="center", va="bottom")
    return y0 + w * imr.shape[0] / imr.shape[1]


def make_D1(runs, imr, imt):
    """Renders + correlation with the ideal lattice against distance propagated, with the time-matched rest control as a band
    (for each propagating run and checkpoint, the correlation of the resting lattice at the same loop gain at the same time, plotted at that
    run's distance; the band spans these values), and the start from noise at rest as a point at distance 0."""
    P = Page(160, 52)
    P.letter("D")
    cur = d_curves(runs)
    W_R, GAP_R, XR, YR = 31.0, 3.0, 4.0, 8.0
    yb = place_renders(P, imr, imt, XR, YR, W_R, GAP_R)
    ax = P.ax(92.0, 4.5, 60.0, 34.0)
    rest = {cur[k]["g"]: cur[k] for k in cur if cur[k]["kind"] == "rest"}
    dgrid = np.linspace(0, 20, 401)
    ghosts = []
    ntr = 0
    for tag, c in sorted(cur.items()):
        if c["kind"] not in ("travel", "big"):
            continue
        ntr += 1
        rr = rest.get(c["g"]) if c["beta"] == 1.2 else None
        if rr is not None:                               # the resting lattice at the same gain, at this run's checkpoint times
            g_r = np.interp(c["t"], rr["t"], rr["r"])
            ghosts.append(np.interp(dgrid, c["d"], g_r, right=np.nan))
        big = c["kind"] == "big"
        ax.plot(c["d"], c["r"], "-", color="#8C5A00" if big else "#E69F00", lw=1.3 if big else 0.85, alpha=1.0 if big else 0.8, zorder=3 if big else 2)
    G = np.array(ghosts)
    lo, hi = np.nanmin(G, 0), np.nanmax(G, 0)
    ok = np.isfinite(lo)
    ax.fill_between(dgrid[ok], lo[ok], hi[ok], color="#9E9E9E", alpha=0.45, lw=0, zorder=1)
    LOG.append(f"D1: {ntr} propagating runs drawn; time-matched rest band from {len(ghosts)} runs with a rest control at their loop gain "
               f"(b20 has none); band at 5 wavelengths {lo[100]:.2f} to {hi[100]:.2f}, over 2 to 20 wavelengths {np.nanmin(lo[40:]):.2f} to {np.nanmax(hi[40:]):.2f}")
    # the start from noise at rest (a separate run, not in the records: 8 spectral peaks, correlation 0.32, typed in here)
    NOISE_CORR = 0.32
    ax.plot([0.0], [NOISE_CORR], marker="x", ms=4.5, mew=1.1, color="k", zorder=5, clip_on=False)
    ax.text(0.5, NOISE_CORR, "from noise", ha="left", va="center", fontsize=FS_TICK)
    ax.text(19.8, 0.965, "at rest, same time", ha="right", va="center", fontsize=FS_TICK, color="#6E6E6E")
    ax.text(19.8, 0.62, "propagating", ha="right", va="center", fontsize=FS_TICK, color="#C78500")
    ax.text(19.8, 0.115, "volume 10λ across", ha="right", va="center", fontsize=FS_TICK, color="#8C5A00")
    ax.set_xlim(0, 20); ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 5, 10, 15, 20]); ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Distance propagated (wavelengths)")
    ax.set_ylabel("Correlation with\nideal 3-D lattice", linespacing=1.0)
    F.tidy(ax)
    for tag, c in sorted(cur.items()):
        LOG.append(f"D {tag}: kind {c['kind']}, gain {c['g']}, beta {c['beta']}, speed {c['speed']}, distance by the end {c['d'][-1]:.1f} lambda, "
                   f"corr {c['r'][0]:.3f} -> {c['r'][-1]:.3f}, end state {c['end']}")
    P.save("fig3D_option1_renders_distance")


# ================================================================================================ E: onset
SH = {600.0: "#9ECAE1", 2400.0: "#4292C6", 9600.0: "#08306B"}           # ramp durations, light to dark


def e_load():
    RP = json.load(open(paths.rec("ramp_panel.json")))
    get = lambda kind, beta, T=None: [r for r in RP if r["kind"] == kind and r["beta"] == beta and (T is None or r["T"] == T)]
    up12 = sorted(get("up", 1.2), key=lambda r: r["T"])
    dn12, up0, dn0 = get("down", 1.2)[0], get("up", 0.0)[0], get("down", 0.0)[0]
    for r in RP:
        g, sd = np.array(r["gain"]), np.array(r["sd_median"])
        r["g"], r["s"] = (g[10:], sd[10:]) if r["kind"] == "up" else (g, sd)        # up-ramps: skip the first 10 tau (the start noise decaying)
        if r["kind"] == "down":
            r["off"] = float(g[np.argmax(sd < 0.1)]) if (sd < 0.1).any() else None
    for r in up12 + [up0]:
        LOG.append(f"E: up-ramp beta {r['beta']} over {r['T']:.0f} tau: onset (s.d. > 0.1) median {np.median([o for o in r['onset'] if o]):.4f}, "
                   f"range {min(o for o in r['onset'] if o):.4f} to {max(o for o in r['onset'] if o):.4f}")
    for r in (dn12, dn0):
        LOG.append(f"E: down-ramp beta {r['beta']} over {r['T']:.0f} tau: falls below s.d. 0.1 at {r['off']} (s.d. at 0.9: {r['s'][-1]:.3f})")
    return up12, dn12, up0, dn0


def arrow_on(ax, r, gx, col, scale=9):
    """An arrowhead on curve r at loop gain gx, pointing in the direction of the ramp (a short segment of the curve with a head)."""
    g, s_ = r["g"], r["s"]
    i = int(np.argmin(np.abs(g - gx)))
    k = max(3, len(g) // 150)
    j = min(i + k, len(g) - 1)
    ax.annotate("", xy=(g[j], s_[j]), xytext=(g[i], s_[i]), zorder=6,
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color=col, lw=1.0, mutation_scale=scale, shrinkA=0, shrinkB=0))


def e_axes_common(ax, ylab=True, xmax=1.2, thr_y=0.17):
    ax.axvline(1.0, color="#AAAAAA", lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.text(0.9965, thr_y, "threshold", color="#888888", ha="right", va="center", fontsize=FS_TICK, rotation=90)
    ax.set_xlim(0.9, xmax); ax.set_ylim(0, 0.56)
    ax.set_xticks([x for x in (0.9, 1.0, 1.1, 1.2) if x <= xmax + 1e-9]); ax.set_yticks([0, 0.25, 0.5])
    ax.set_xlabel("Loop gain")
    if ylab:
        ax.set_ylabel("Pattern amplitude\n(s.d. of activity)", linespacing=1.0, labelpad=3)
    F.tidy(ax)


def make_E1(up12, dn12, up0, dn0):
    """Lattice and bands in two small plots side by side (same axes): up-ramps solid (lattice: 600, 2,400 and 9,600 tau, light to
    dark), down-ramps dashed (2,400 tau), arrowheads give the ramp direction; dotted line = linear threshold."""
    P = Page(160, 50)
    P.letter("E")
    YA, HA, WA = 4.5, 33.0, 60.0
    axL = P.ax(19.0, YA, WA, HA)
    axR = P.ax(93.0, YA, WA, HA)
    for r in up12:
        axL.plot(r["g"], r["s"], color=SH[r["T"]], lw=1.3, zorder=3)
    axL.plot(dn12["g"], dn12["s"], color=SH[2400.0], lw=1.3, ls=(0, (4, 2)), zorder=3)
    arrow_on(axL, up12[2], 1.13, SH[9600.0])
    arrow_on(axL, dn12, 0.96, SH[2400.0])
    axR.plot(up0["g"], up0["s"], color=RING, lw=1.3, zorder=3)
    axR.plot(dn0["g"], dn0["s"], color=RING, lw=1.3, ls=(0, (4, 2)), zorder=3)
    arrow_on(axR, up0, 1.15, RING)
    arrow_on(axR, dn0, 1.012, RING)
    e_axes_common(axL, thr_y=0.17)
    e_axes_common(axR, ylab=False, thr_y=0.33)
    axR.set_yticklabels([])
    axL.text(1.198, 0.545, "lattice (β = 1.2)", color=TORUS, ha="right", va="top", fontsize=FS_TICK)
    axR.text(0.905, 0.545, "bands (β = 0)", color=RING, ha="left", va="top", fontsize=FS_TICK)
    # ramp key inside the lattice plot (lower right)
    kx, ky = 1.085, 0.235
    for i_, (T, lab) in enumerate(((600.0, "600 τ"), (2400.0, "2,400 τ"), (9600.0, "9,600 τ"))):
        y = ky - i_ * 0.058
        axL.plot([kx, kx + 0.022], [y, y], color=SH[T], lw=1.3)
        axL.text(kx + 0.028, y, lab, ha="left", va="center", fontsize=FS_TICK)
    y = ky - 3 * 0.058
    axL.plot([kx, kx + 0.022], [y, y], color=SH[2400.0], lw=1.3, ls=(0, (4, 2)))
    axL.text(kx + 0.028, y, "down", ha="left", va="center", fontsize=FS_TICK)
    axR.text(1.0405, 0.085, "up", color=RING, ha="left", va="center", fontsize=FS_TICK)
    axR.text(0.979, 0.06, "down", color=RING, ha="right", va="center", fontsize=FS_TICK)
    P.save("fig3E_option1_split")


# ================================================================================================ main
if __name__ == "__main__":
    want = set(sys.argv[1:]) or {"D1", "E1"}
    if "D1" in want:
        runs = d_runs()
        imr, imt = d_render_pair()
        make_D1(runs, imr, imt)
    if "E1" in want:
        up12, dn12, up0, dn0 = e_load()
        make_E1(up12, dn12, up0, dn0)
    with open(os.path.join(OUT, "fig3_design.log"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")
