"""Figure S6, page 2: a sharp edge holds the rows of a lattice in place and the rule learns them; an edge that fades does not.

Serves Figure S6, panels E to I of the supplement (this script labels them A to E; the page is drawn with LETTER_MAP="A=E,B=F,C=G,D=H,E=I";
Results, "Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus", and STAR Methods, "Edge of the open sheet"). A sharp edge holds the rows of a hexagonal
lattice in place and the rule learns them; an edge that fades over a few wavelengths does not hold the lattice.
  A  Edge profiles: the 'sharp' edge (raised cosine over 20 units, one wavelength) and the 'smooth' one (infinitely differentiable step
     over 60 units, three wavelengths) (opensheet._profile).
  B  Sharp-edged square, lattice learning run (open_learn ohex_ft_s1; adaptation and bias): the lattice-scale part of each cell's
     time-averaged activity over the last 30,000 tau (time average minus its one-wavelength Gaussian blur), as a fraction of the pattern's
     s.d.: stripes parallel to the edges, strongest at the edge and still present in the middle.
  C  The position-specific part of the learned connectivity, D(x, 0) = W(x, 0) - W_bar(0), over the inner units, relative to W_bar(0),
     and its power spectrum (inset): stripes parallel to the top and bottom edges at the lattice's sqrt(3) harmonic.
  D  How much imprint the sheet tolerates (open_imprint_scan_ohex_ft_s1.json): tracking gain of a released drag (eps 0.2) against the
     position-specific share q of W_bar + s D, s 0.1 to 1, and with D kept only near the edge or only in the interior.
  E  Edge pinning at test time (open_edge_drag.json): tracking gain of the anatomical coupling K and of the learned translation average
     W_bar on sheets with a sharp or smooth edge, square or disc.
Panels B and C are rebuilt from images, not recomputed. The snapshot file (open_ohex_ft_s1_snaps.npz) and the learned network
(open_ohex_ft_s1.pt) of the run were not kept. The three rasters (B, C and the spectrum inset of C) are read back from the images embedded
in the saved PDF of the earlier version of the figure (records/edge_fig_source/edge_fig.pdf) and the numbers from the log of that run
(edge_fig.log in the same folder). Panel C's raster is returned to its 152 x 152 grid first (it is a nearest-neighbour upsampling), and
the colour bar of B is redrawn with the script's colormap and limits (RdBu_r, +-0.3). The rebuild is checked in the log: the band-by-band
r.m.s. of B and the sqrt(3)-harmonic share of C are recomputed from the images and printed beside the logged values. If the snapshot file
and the network are present in OPEN_CACHE the original code path is used instead and nothing is rebuilt.
Inputs: the records named above in data/records/ (edge_fig_source/, open_imprint_scan_ohex_ft_s1.json, open_edge_drag.json).
Outputs: out/figS6_v2.png, .pdf and .log (the file stem is the one used when the page was drawn).
Command that produced the supplement page: LETTER_MAP="A=E,B=F,C=G,D=H,E=I" python figures/figS06b_edge.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, json, re, ast, io, zlib, struct
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter
import figstyle as F
import figscheme
import opensheet as O

C = paths.OPEN_CACHE
LOG = ["figS6_v2.log (figures/figS06b_edge.py): every number drawn, with its source"]

# ---- page-size layout (set here, not in figstyle.py): 160 mm wide, text 9.5 to 12 pt as in Figure 1
W_MM, H_MM = 160.0, 192.0
FS_LET, FS_HEAD, FS_LAB, FS_TXT, FS_TICK = 12, 9.5, 9.5, 9.5, 8.5    # panel letters; headings, axis labels, legends, notes (one size); numeric tick labels
LW, MS = 1.5, 5.0                                                  # data lines and markers
plt.rcParams.update({"font.family": ["Helvetica", "DejaVu Sans"],  # DejaVu Sans only supplies glyphs Helvetica lacks
                     "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "axes.labelsize": FS_LAB, "axes.titlesize": FS_HEAD,
                     "legend.fontsize": FS_TXT, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                     "xtick.minor.width": 0.5, "ytick.minor.width": 0.5})
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM)))


def box(x, y, w, h):
    """Axes rectangle from millimetres measured from the top-left corner of the canvas."""
    return [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]


def fig_text(x, y, s, **kw):
    fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


def letter(x, y, s):
    fig_text(x, y, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


IMG = 50.0                                                           # side of the two map panels b and c (mm)

# ------------------------------------------------------------------------------- a: profiles
Y1 = 10.5                                                            # top of the first row of panels, below the headings
letter(0.0, 0.5, "A")
ax = fig.add_axes(box(12.5, Y1, 64.0, 40.0))
d = np.linspace(0, 80, 400)
ax.plot(d / O.LAM, O._profile(d, 20, "cos"), color="#444444", lw=LW, label="sharp: 1 wavelength")
ax.plot(d / O.LAM, O._profile(d, 60, "smooth"), color=F.PC["honeycomb"], lw=LW, label="smooth: 3 wavelengths")
ax.set_xlabel("Distance inside the rim (wavelengths)", labelpad=2); ax.set_ylabel("Output scale", labelpad=2)
ax.set_ylim(-0.03, 1.05); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(fontsize=FS_TXT, loc="lower right", frameon=False, handlelength=1.5, borderaxespad=0.1); F.tidy(ax)
LOG.append("a: opensheet._profile, cos M 20 and smooth M 60, lambda 19.6 units")


# ------------------------------------------------------------------------------- b and c: the maps (original path, or rebuilt)
def pdf_images(path):
    """The image XObjects of a matplotlib PDF as RGB uint8 arrays {name: array}. Matplotlib stores each image as PNG-predictor data,
    which PyPDF2's own decoder cannot read for the indexed ones, so each stream is wrapped in a PNG container and read with PIL."""
    try:
        import PyPDF2
    except ImportError:
        import pypdf as PyPDF2
    from PIL import Image

    def chunk(typ, data):
        return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF)

    out = {}
    xo = PyPDF2.PdfReader(path).pages[0]["/Resources"]["/XObject"].get_object()
    for name, ref in xo.items():
        o = ref.get_object()
        if o.get("/Subtype") != "/Image":
            continue
        w, h, cs = int(o["/Width"]), int(o["/Height"]), o["/ColorSpace"]
        if isinstance(cs, list):                                       # [/Indexed /DeviceRGB n palette]
            head, pal = struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0), chunk(b"PLTE", bytes(cs[3]))
        else:                                                          # /DeviceRGB
            head, pal = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0), b""
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + pal + chunk(b"IDAT", o._data) + chunk(b"IEND", b"")
        out[str(name)] = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    return out


def rdbu_values(rgb, lim):
    """Values behind an RdBu_r image drawn with limits +-lim: the nearest of the colormap's 256 colours, entry 0 to 255 -> -lim to +lim."""
    cmap = np.round(plt.get_cmap("RdBu_r")(np.linspace(0, 1, 256))[:, :3] * 255)
    flat = rgb.reshape(-1, 3).astype(float)
    idx = np.concatenate([np.abs(flat[s:s + 20000, None, :] - cmap[None]).sum(2).argmin(1) for s in range(0, len(flat), 20000)])
    return -lim + idx.reshape(rgb.shape[:2]) * 2 * lim / 255.0


def band_rms(lat):
    yy, xx = np.mgrid[0:200, 0:200]
    dist = np.minimum.reduce([yy, xx, 199 - yy, 199 - xx])
    return [round(float(np.sqrt(np.mean(lat[(dist >= a_) & (dist < a_ + 20)] ** 2))), 3) for a_ in (0, 20, 40, 60, 80)]


def sqrt3_share(D0):
    P = np.abs(np.fft.fftshift(np.fft.fft2((D0 - D0.mean()) * O.hann2(D0.shape[0]), s=(512, 512)))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(512))
    fy, fx = np.meshgrid(f, f, indexing="ij")
    kr = np.hypot(fy, fx) * O.LAM
    return float(P[(kr >= 1.6) & (kr < 1.9)].sum() / P.sum()), P, f


SNAPS, PT = f"{C}/open_ohex_ft_s1_snaps.npz", f"{C}/open_ohex_ft_s1.pt"
if os.path.exists(SNAPS) and os.path.exists(PT):
    # ---- original code path: panels b and c from the learning run's snapshot file and network 
    z = np.load(SNAPS)
    S, T = z["snaps"].astype(np.float32), z["t"]
    sel = T > T[-1] - 30000
    ub, sd = S[sel].mean(0), float(S[sel].std(0).mean())
    lat = (ub - gaussian_filter(ub, O.LAM, mode="nearest")) / sd
    LOG.append(f"b: open_ohex_ft_s1_snaps.npz, last 30,000 tau; r.m.s. standing / s.d. by 20-unit band inside the edge: {band_rms(lat)}")
    blob = torch.load(PT)
    W = blob["W"]
    Sh = O.Sheet(blob["args"]["L"], blob["args"]["M"], device="cpu")
    Wi = W[:, Sh.inner, Sh.inner].reshape(O.KW * O.KW, -1)
    Wbar = Wi.mean(1)
    k0 = (O.KW * O.KW) // 2
    D0 = ((W[k0] - Wbar[k0]) / Wbar[k0]).numpy()[Sh.inner, Sh.inner]
    del W, Wi
    vm = float(np.abs(D0).max())
    share, P, f = sqrt3_share(D0)
    LOG.append(f"c: open_ohex_ft_s1.pt; share of the imprint's power at |k| lambda 1.6 to 1.9 (sqrt 3 harmonic): {share:.3f}; |D(x,0)/W_bar(0)| max {vm:.3f}")

    def draw_b(ax):
        ax.imshow(lat, cmap="RdBu_r", vmin=-0.3, vmax=0.3, origin="lower")

    def draw_c(ax):
        ax.imshow(D0, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="lower")

    def draw_inset(ax):
        ax.imshow(np.log10(P / P.max() + 1e-6), extent=[f[0], f[-1], f[-1], f[0]], cmap="viridis", vmin=-4, vmax=0)
        ax.set_xlim(-0.12, 0.12); ax.set_ylim(-0.12, 0.12)
else:
    # ---- REBUILT b and c: the run's snapshot file and network were not kept (see the docstring). The rasters are read back from the
    # images embedded in edge_fig.pdf (an earlier version of the figure) and the numbers from edge_fig.log.
    OLD = os.path.join(paths.RECORDS, "edge_fig_source")
    imgs = pdf_images(os.path.join(OLD, "edge_fig.pdf"))
    b_rgb, c530, inset_rgb = imgs["/I1"], imgs["/I3"], imgs["/I4"]       # b 530 x 530 RGB; c 530 x 530 indexed; spectrum inset 140 x 140
    assert b_rgb.shape == (530, 530, 3) and c530.shape == (530, 530, 3) and inset_rgb.shape == (140, 140, 3)
    rows = [0] + [i for i in range(1, 530) if np.any(c530[i] != c530[i - 1])]          # c is a nearest-neighbour upsampling: one pixel per block
    cols_ = [0] + [j for j in range(1, 530) if np.any(c530[:, j] != c530[:, j - 1])]
    c_rgb = c530[np.ix_(rows, cols_)]
    assert c_rgb.shape == (152, 152, 3)
    old = open(os.path.join(OLD, "edge_fig.log")).read().splitlines()
    log_b = next(l for l in old if l.startswith("b: ")); log_c = next(l for l in old if l.startswith("c: "))
    prof_old = ast.literal_eval(log_b.split("inside the edge: ")[1])
    share_old = float(re.search(r"\(sqrt 3 harmonic\): ([0-9.]+)", log_c).group(1)); vm = float(re.search(r"max ([0-9.]+)$", log_c).group(1))
    tail = " [rebuilt: numbers copied from the log of the original run (edge_fig.log); the maps are the images embedded in edge_fig.pdf]"
    LOG.append(log_b + tail)
    LOG.append(log_c + tail)
    # check the rebuild: recompute both logged quantities from the images
    from PIL import Image
    lat_img = np.asarray(Image.fromarray(rdbu_values(b_rgb, 0.3).astype(np.float32)).resize((200, 200), Image.BOX))
    prof_img = band_rms(lat_img)
    share_img = sqrt3_share(rdbu_values(c_rgb, vm))[0]
    LOG.append(f"b check: r.m.s. standing / s.d. by 20-unit band recomputed from the embedded image {prof_img} (logged {prof_old}; saturates at +-0.3)")
    LOG.append(f"c check: sqrt 3 harmonic share recomputed from the embedded image {share_img:.3f} (logged {share_old:.3f}); colour limits +-{vm:.3f} from the log")
    if max(abs(a - b) for a, b in zip(prof_img, prof_old)) > 0.003 or abs(share_img - share_old) > 0.003:
        print("WARNING: the rebuilt b or c does not reproduce the logged numbers")

    def draw_b(ax):
        ax.imshow(b_rgb)

    def draw_c(ax):
        ax.imshow(c_rgb, interpolation="nearest")

    def draw_inset(ax):
        ax.imshow(inset_rgb)

# b: standing activity at the sharp edge, with its colour bar
BX = 85.5                                                            # left edge of the image of b (mm)
letter(80.0, 0.5, "B")
fig_text(BX, 0.9, "Sharp edge: time-averaged activity,\nlattice-scale part (last 30,000 τ)", fontsize=FS_HEAD, va="top", ha="left", linespacing=1.15)
axb = fig.add_axes(box(BX, Y1, IMG, IMG))
draw_b(axb); F.image_axis(axb)
cax = fig.add_axes(box(BX + IMG + 2.5, Y1 + 0.065 * IMG, 2.8, 0.87 * IMG))
cb = fig.colorbar(ScalarMappable(norm=Normalize(-0.3, 0.3), cmap="RdBu_r"), cax=cax)
cb.ax.tick_params(labelsize=FS_TICK, width=0.7, length=2.5); cb.outline.set_linewidth(0.7)
cb.set_label("Standing activity / s.d.", fontsize=FS_LAB, labelpad=3)

# c: the learned imprint, with its power spectrum as an inset
Y2 = 64.5                                                            # top of the second row
letter(0.0, Y2, "C")
fig_text(5.5, Y2 + 0.4, "Learned imprint D(x, 0) / W̄(0),\ninner units", fontsize=FS_HEAD, va="top", ha="left", linespacing=1.15)
axc = fig.add_axes(box(5.5, Y2 + 10.0, IMG, IMG))
draw_c(axc); F.image_axis(axc)
INS = 0.264 * IMG                                                    # the inset is 26% of the image, in its lower right corner
axi = fig.add_axes(box(5.5 + IMG - 0.8 - INS, Y2 + 10.0 + IMG - 0.8 - INS, INS, INS))
draw_inset(axi); axi.set_xticks([]); axi.set_yticks([])

# ------------------------------------------------------------------------------- d: imprint tolerance
I = F.load_json("open_imprint_scan_ohex_ft_s1.json")["variants"]
letter(60.5, Y2, "D")
ax = fig.add_axes(box(77.5, Y2 + 15.5, 81.0, 44.5))
alls = [v for v in I if v["region"] == "all" and v["scale"] > 0]
ax.plot([v["q"] for v in alls], [v["tracking_gain_median"] for v in alls], "o-", color=F.PC["honeycomb"], ms=MS, lw=LW, label="W̄ + s D (s 0.1 to 1)")
PLACE = {0.1: ((4, -2), "left", "top"), 0.25: ((4, 3), "left", "bottom"), 0.5: ((-5, 0), "right", "center"), 1.0: ((0, 5), "center", "bottom")}
for v in alls:
    off, ha, va = PLACE.get(v["scale"], ((3, 3), "left", "bottom"))
    ax.annotate(f"s {v['scale']:g}", (v["q"], v["tracking_gain_median"]), textcoords="offset points", xytext=off, ha=ha, va=va, fontsize=FS_TXT)
    LOG.append(f"d: s {v['scale']}, q {v['q']}, tracking {v['tracking_gain_median']} (range {v['tracking_gain_range']}), coverage {v['coverage_ratio']} of uniform (open_imprint_scan_ohex_ft_s1.json)")
w0 = next(v for v in I if v["region"] == "all" and v["scale"] == 0)
ax.axhline(w0["tracking_gain_median"], color="#999999", lw=1.0, ls="--")
ax.text(0.056, w0["tracking_gain_median"] - 0.035, "W̄ alone on the\nsharp-edged sheet", fontsize=FS_TXT, color="#666666", ha="right", va="top", linespacing=1.1)
for reg, mk, col in (("edge", "s", "#E69F00"), ("centre", "D", "#009E73")):
    v = next(v for v in I if v["region"] == reg)
    ax.plot(v["q"], v["tracking_gain_median"], mk, color=col, ms=MS + 1.5, label=f"D kept {'within 2 wavelengths of the edge' if reg == 'edge' else 'only further in'}")
    LOG.append(f"d: {reg} only, q {v['q']}, tracking {v['tracking_gain_median']}, coverage {v['coverage_ratio']}")
ax.set_xscale("log"); ax.set_xlim(1e-4, 0.06); ax.set_ylim(-0.12, 1.0)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(NullFormatter())   # 0.0001, 0.001, 0.01: no small superscripts
ax.set_xlabel("Position-specific share q", labelpad=2); ax.set_ylabel("Tracking gain (drag ε 0.2)", labelpad=2)
ax.legend(fontsize=FS_TXT, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, frameon=False, handlelength=1.8); F.tidy(ax)

# ------------------------------------------------------------------------------- e: edge pinning at test time
E = F.load_json("open_edge_drag.json")
Y3 = Y2 + 73.0                                                       # top of the third row
letter(0.0, Y3, "E")
ax = fig.add_axes(box(17.5, Y3 + 7.0, 142.0, 41.0))
cfgs = [("square", "cos", 20, "square,\nsharp"), ("square", "smooth", 60, "square,\nsmooth"), ("disc", "smooth", 60, "disc,\nsmooth"), ("disc", "smooth", 100, "disc, smooth\n(5 wavelengths)")]
xs = np.arange(len(cfgs))
for j, (kern, col, lab) in enumerate((("K", "#999999", "anatomical K"), ("ohex_ft_s1", F.PC["honeycomb"], "learned W̄"))):
    vals = []
    for geom, shape, M, _ in cfgs:
        r = [e for e in E if e.get("kernel", "K") == kern and e["geom"] == geom and e["shape"] == shape and e["M"] == M]
        vals.append(r[-1]["tracking_gain_median"] if r else np.nan)
        LOG.append(f"e: {kern} {geom} {shape} M {M}: tracking {vals[-1]} (open_edge_drag.json)")
    ax.bar(xs + (j - 0.5) * 0.36, vals, width=0.34, color=col, label=lab)
ax.set_xticks(xs); ax.set_xticklabels([c[3] for c in cfgs], fontsize=FS_TXT); ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("Tracking gain (drag ε 0.2)", labelpad=2)
ax.legend(fontsize=FS_TXT, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.2, columnspacing=2.0); F.tidy(ax)
LOG.append(figscheme.fonts_line(fig))
F.save(fig, "figS6_v2", LOG)
