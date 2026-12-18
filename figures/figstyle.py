"""Shared style, palette, statistics and helpers for the figure scripts.

Serves every figure and table script in this folder (it is imported, not run). Figure conventions: 160 mm wide, sans-serif text of
8.5 to 12 pt, bold panel letters, no titles inside panels, a colour-blind-safe palette (Okabe-Ito), Wilson
95% intervals on proportions, and per-seed points wherever a yield or a distribution is plotted.

Inputs: saved records, found through paths.py (data(), load_json()). Outputs: save() writes <stem>.png (300 dpi), <stem>.pdf and an
optional <stem>.log of the numbers drawn to OUT_DIR.

Environment variables: LETTER_MAP="A=E,B=F" relabels bold single-letter panel labels; SAVE_AS=<stem> makes save() write that stem
instead of the script's own.

Command: none; this module has no main program.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json, os, re, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import fisher_exact, binom, norm

HERE = paths.OUT_DIR                              # figures and their logs are written here
ROOT = paths.RECORDS


def data(name):
    """Path of a record (your own output if there is one, otherwise the deposited record)."""
    if name.startswith("published/"):
        return paths.published(name[len("published/"):])
    return paths.rec(name)


def load_json(name):
    with open(data(name)) as f:
        return json.load(f)


def read_log(name):
    with open(data(name)) as f:
        return f.read()


# ----------------------------------------------------------------------------- sizes
MM = 1.0 / 25.4
FULL = 180 * MM
COL = 88 * MM
DPI = 300


def mm(x):
    return x * MM


# ----------------------------------------------------------------------------- palette
# Okabe-Ito, validated with the dataviz palette checker (adjacent-pair CVD separation passes).
# Fixed assignment by entity, never cycled.
C = {
    "torus": "#0072B2",      # blue
    "ring": "#D55E00",       # vermilion
    "point": "#7F7F7F",      # neutral grey: no structure
    "other": "#CC79A7",      # reddish purple
    "box80": "#0072B2",      # blue: 80 x 69 box (same hue as torus; the two never share a panel axis)
    "learned": "#0072B2",
    "isotropic": "#E69F00",
    "model": "#0072B2",
    "data": "#000000",
    "stable": "#009E73",
    "unstable": "#D55E00",
    "hex": "#0072B2",
    "stripe": "#D55E00",
    "uniform": "#7F7F7F",
    "v1": "#E69F00",
    "v2": "#0072B2",
    "pending_face": "#E6E6E6",
    "pending_edge": "#9E9E9E",
}
ETA_COLOURS = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#CC79A7"]   # for 5 to 6 ordered levels
MANIFOLD_COLOURS = {"point": "#7F7F7F", "ring": "#D55E00", "torus": "#0072B2"}


def outcome(betti):
    """Classify a Betti triple into the paper's four outcome classes."""
    b = list(betti)
    if b == [1, 2, 1]:
        return "torus"
    if b == [1, 1, 0]:
        return "ring"
    if b == [1, 0, 0]:
        return "point"
    return "other"


# ----------------------------------------------------------------------------- rcParams
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 6,
    "axes.labelsize": 6,
    "axes.titlesize": 6,
    "xtick.labelsize": 5,
    "ytick.labelsize": 5,
    "legend.fontsize": 5,
    "legend.frameon": False,
    "legend.handlelength": 1.2,
    "legend.borderpad": 0.2,
    "legend.labelspacing": 0.25,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "lines.linewidth": 0.8,
    "lines.markersize": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": DPI,
    "figure.dpi": 100,
    "axes.unicode_minus": True,
})


# ----------------------------------------------------------------------------- panel-letter remapping
# LETTER_MAP="A=E,B=F" relabels bold single-letter panel labels drawn by Figure.text or Axes.text; SAVE_AS="name" makes save() write that stem
# instead, so that a sub-figure can be redrawn with new letters for a composite page.
_LMAP = dict(p_.split("=", 1) for p_ in os.environ.get("LETTER_MAP", "").split(",") if "=" in p_)
if _LMAP:
    import matplotlib.figure as _mfig, matplotlib.axes as _maxes
    def _relabel(orig):
        def text(self, *args, **kw):
            args = list(args)
            bold = str(kw.get("fontweight", kw.get("weight", ""))).lower() in ("bold", "heavy", "700", "800", "900")
            if bold and len(args) >= 3 and isinstance(args[2], str) and args[2] in _LMAP:
                args[2] = _LMAP[args[2]]
            elif bold and isinstance(kw.get("s"), str) and kw["s"] in _LMAP:
                kw["s"] = _LMAP[kw["s"]]
            return orig(self, *args, **kw)
        return text
    _mfig.Figure.text = _relabel(_mfig.Figure.text)
    _maxes.Axes.text = _relabel(_maxes.Axes.text)


# ----------------------------------------------------------------------------- helpers
def panel_label(ax, letter, dx=-0.18, dy=1.04):
    ax.text(dx, dy, letter.upper(), transform=ax.transAxes, fontsize=8, fontweight="bold",
            va="bottom", ha="right")


def fig_label(fig, letter, x, y):
    """Panel letter in figure fractions (for schematic or image panels)."""
    fig.text(x, y, letter, fontsize=8, fontweight="bold", va="bottom", ha="right")


def pending(ax, text, letter=None):
    """Grey placeholder box for a panel that is not drawn."""
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=C["pending_face"],
                           edgecolor=C["pending_edge"], linewidth=0.5, hatch="///", alpha=1.0))
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=5.5,
            color="#444444", wrap=True)
    if letter:
        panel_label(ax, letter)


def pending_note(ax, text, x=0.5, y=0.5):
    """Small grey note box inside a drawn panel."""
    ax.text(x, y, text, transform=ax.transAxes, ha="center", va="center", fontsize=5,
            color="#444444", bbox=dict(boxstyle="round,pad=0.3", facecolor=C["pending_face"],
                                      edgecolor=C["pending_edge"], linewidth=0.5))


def tidy(ax):
    ax.tick_params(direction="out")


def image_axis(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, stem, log_lines=None):
    """Write PNG (300 dpi) and PDF to OUT_DIR, plus an optional log of computed values."""
    stem = os.environ.get("SAVE_AS", stem)
    os.makedirs(HERE, exist_ok=True)
    png = os.path.join(HERE, stem + ".png")
    pdf = os.path.join(HERE, stem + ".pdf")
    fig.savefig(png, dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    if log_lines is not None:
        try:
            from PIL import Image
            with Image.open(png) as im:
                wpx, hpx = im.size
            log_lines = list(log_lines) + [f"output: {stem}.png {wpx} x {hpx} px at {DPI} dpi = {wpx / DPI * 25.4:.1f} x {hpx / DPI * 25.4:.1f} mm (tight bounding box); {stem}.pdf"]
        except Exception as e:                     # size is a convenience, never a reason to fail
            log_lines = list(log_lines) + [f"output size not read: {e}"]
        with open(os.path.join(HERE, stem + ".log"), "w") as f:
            f.write("\n".join(str(l) for l in log_lines) + "\n")
    print("wrote", png, "and .pdf")


# ----------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    """Wilson 95% interval for a proportion k/n; returns (lo, hi)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def wilson_err(k, n):
    """Asymmetric error-bar array [[lower], [upper]] around k/n."""
    lo, hi = wilson(k, n)
    p = k / n if n else float("nan")
    return np.array([[max(0.0, p - lo)], [max(0.0, hi - p)]])


def cochran_armitage(ks, ns, scores):
    """Cochran-Armitage trend test for proportions ks/ns at ordered scores; returns (z, p two-sided)."""
    ks, ns, scores = map(np.asarray, (ks, ns, scores))
    N = ns.sum()
    K = ks.sum()
    pbar = K / N
    T = np.sum(scores * (ks - ns * pbar))
    sbar = np.sum(scores * ns) / N
    var = pbar * (1 - pbar) * np.sum(ns * (scores - sbar) ** 2)
    z = T / math.sqrt(var)
    return z, 2 * norm.sf(abs(z))


def mcnemar_exact(b, c):
    """Exact two-sided McNemar P from the discordant counts b (gained) and c (lost)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * binom.cdf(k, n, 0.5))


def fisher(k1, n1, k2, n2):
    return fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]


def logistic_slope(x, y):
    """Logistic regression of binary y on x (Newton's method); returns (b0, b1, se1)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None])
        g = X.T @ (y - p)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ b))
    W = p * (1 - p) + 1e-9
    cov = np.linalg.inv(X.T @ (X * W[:, None]))
    return b[0], b[1], math.sqrt(cov[1, 1])


def jitter(n, width=0.08, seed=0):
    return np.random.default_rng(seed).uniform(-width, width, n)


def yield_axis(ax, ylabel="Torus yield"):
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_ylabel(ylabel)


# ----------------------------------------------------------------------------- pattern classes
# The classification rule of the Methods ("Pattern classification and the pattern map"): none (no pattern) if the activity's
# spatial standard deviation is below 0.1; bands if the second-peak balance b2 < 0.3; a hexagonal lattice if the
# third-peak balance b3 >= 0.3 and the three peaks close (min over signs |k1 +- k2 +- k3| < 0.25 k_c);
# other otherwise. The class strings ("honeycomb" for a hexagonal lattice) are the names used in the saved records. Colours follow the
# entity: lattice blue (as the torus it gives), bands vermilion (as the ring), other reddish purple, none grey.
PATTERN_CLASSES = ("honeycomb", "bands", "other", "none")
PC = {"honeycomb": "#0072B2", "bands": "#D55E00", "other": "#CC79A7", "none": "#7F7F7F"}
KC = 1.0 / 19.6                      # continuum critical wavenumber, cycles per unit
STD_NONE = 0.1                       # pattern s.d. threshold


def closure_residual(peaks, shape):
    """Minimum over sign patterns of |k1 +- k2 +- k3| / k_c for the top three
    stored peaks [ky, kx, |k|, rel. height] (integer cycles per box), shape = (Ny, Nx)."""
    if peaks is None or len(peaks) < 3:
        return None
    Ny, Nx = shape
    ks = [np.array([p[0] / Ny, p[1] / Nx], float) for p in peaks[:3]]
    best = min(np.linalg.norm(ks[0] + s2 * ks[1] + s3 * ks[2]) for s2 in (1, -1) for s3 in (1, -1))
    return round(float(best / KC), 4)          # rounded as in the saved records


def pattern_class(pattern_std, balance2, balance3, peaks, shape):
    """Pattern class of one run from its stored record. pattern_std None means not stored: the s.d.
    gate is then not applied here and the caller must say how 'none' was excluded."""
    if pattern_std is not None and pattern_std < STD_NONE:
        return "none"
    if balance2 < 0.3:
        return "bands"
    res = closure_residual(peaks, shape)
    if balance3 >= 0.3 and res is not None and res < 0.25:
        return "honeycomb"
    return "other"


BOX_SHAPE = {"64x64": (64, 64), "80x69": (69, 80), "160x138": (138, 160)}   # (Ny, Nx)

# mathtext in the house font (upright Helvetica), so symbols such as tau_w, W_ij and sigma_i match the text
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica",
                     "mathtext.bf": "Helvetica:bold", "mathtext.sf": "Helvetica"})
