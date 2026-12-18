"""The text scheme of the figures as numbers, and a check that a finished matplotlib figure obeys it.

Used by Figure 2, Figure 4 and the supplementary figure scripts (it is imported, not run); figstyle.py holds the shared style.

The scheme (the text sizes of Figures 1 to 4):
  panel letters  12 pt bold
  every label, heading, axis label, legend or key entry, title and annotation  9.5 pt, one size inside any one label
  numeric tick labels  8.5 pt (category names printed at tick positions count as labels and are 9.5 pt)
  tiny per-item numbers (counts printed under points) may also be 8.5 pt
  nothing else; figure width 160 mm so the sizes are true at page size

    import figscheme
    figscheme.apply_rc()                 # rcParams in the scheme (call before creating the figure)
    ...
    LOG.append(figscheme.fonts_line(fig))      # one line for the .log: the sizes actually drawn, by role, and any violation

Inputs: none. Outputs: none (it returns the log line). Command: none.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import re, math, collections
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter

LET, BODY, TICK = 12.0, 9.5, 8.5
_NUM = re.compile(r"^[\s0-9.,;:/+\-−×°%π·eE⁰¹²³⁴⁵⁶⁷⁸⁹⁻₀₁₂₃₄₅₆₇₈₉≥≈<>±()\[\]]*$")


def apply_rc(**extra):
    """rcParams of the scheme (everything not a tick label is 9.5 pt; tick labels 8.5 pt)."""
    rc = {"font.size": BODY, "axes.labelsize": BODY, "axes.titlesize": BODY, "legend.fontsize": BODY, "xtick.labelsize": TICK,
          "ytick.labelsize": TICK, "figure.titlesize": BODY, "figure.labelsize": BODY}
    rc.update(extra)
    plt.rcParams.update(rc)


def numeric_like(s):
    s = s.strip()
    return bool(_NUM.match(s)) or bool(re.match(r"^[\s0-9.,−\-+]*(π|10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]*)?[\s0-9.,−\-+]*$", s))


def collect(fig):
    """(Text, role) for every visible, non-empty text of the figure (ticks actually drawn, axis labels, titles, legends, texts)."""
    items, seen = [], set()

    def add(t, role):
        if id(t) in seen or not isinstance(t, Text) or not t.get_visible() or not t.get_text().strip():
            return
        seen.add(id(t)); items.append((t, role))
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            try:
                ticks = axis._update_ticks()
            except Exception:
                ticks = []
            for tk in ticks:
                for lab in (tk.label1, tk.label2):
                    if lab.get_visible() and lab.get_text().strip():
                        add(lab, "tick")
            add(axis.label, "axis label")
            try:
                add(axis.offsetText, "tick")
            except Exception:
                pass
        for t in (ax.title, ax._left_title, ax._right_title):
            add(t, "title")
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                add(t, "legend")
            add(lg.get_title(), "legend")
        for t in ax.texts:
            add(t, "text")
    for lg in fig.legends:
        for t in lg.get_texts():
            add(t, "legend")
    for t in fig.texts:
        add(t, "text")
    ticklabs = set()                                  # every tick label object, drawn or not (undrawn ones, outside the view limits, are not text on the page)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for minor in (False, True):
                for tk in axis.get_ticklabels(minor=minor):
                    ticklabs.add(id(tk))
            for tk in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
                ticklabs.add(id(tk.label1)); ticklabs.add(id(tk.label2))
    for t in fig.findobj(Text):
        if id(t) not in ticklabs:
            add(t, "other")
    return items


def _bold(t):
    w = str(t.get_fontweight())
    return w in ("bold", "heavy", "black", "semibold") or (w.isdigit() and int(w) >= 600)


def ok_size(t, role):
    s, fs = t.get_text().strip(), t.get_fontsize()
    if _bold(t) and len(s) <= 2 and s.isalpha():
        return abs(fs - LET) < 0.05
    if role == "tick":
        return abs(fs - TICK) < 0.05 if numeric_like(s) else (abs(fs - BODY) < 0.05)
    if abs(fs - BODY) < 0.05:
        return True
    return abs(fs - TICK) < 0.05 and numeric_like(s) and len(s) <= 12


def check(fig):
    """Draw the figure and return (sizes_by_role dict, list of violations (role, size, text))."""
    fig.canvas.draw()
    by, bad = collections.defaultdict(set), []
    for t, role in collect(fig):
        by[role].add(round(t.get_fontsize(), 2))
        if not ok_size(t, role):
            bad.append((role, round(t.get_fontsize(), 2), t.get_text().replace("\n", " / ")[:50]))
    return by, bad


def fonts_line(fig, who="figS*.py"):
    by, bad = check(fig)
    sizes = sorted({v for s in by.values() for v in s})
    txt = "; ".join(f"{k} {sorted(v)}" for k, v in sorted(by.items()))
    return (f"fonts: sizes drawn {sizes} pt ({txt}); scheme = panel letters 12 bold, every label/heading/legend entry/note 9.5, numeric tick labels 8.5, "
            f"tiny per-item numbers 8.5; text objects off-scheme: {len(bad)}" + ("".join(f" [{b[0]} {b[1]} '{b[2]}']" for b in bad[:6])))


# ----------------------------------------------------------------------------- powers of ten in one size
_SUP = str.maketrans("-+0123456789", "⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹")


def _pow10(v, pos=None):
    """10 followed by Unicode superscript digits (10⁻³), so a log tick label is one text at one size (matplotlib's default is mathtext,
    whose exponent is set at 70% of the size). Not on a power of ten: the plain number."""
    if v <= 0:
        return ""
    e = math.log10(v)
    return "10" + str(int(round(e))).translate(_SUP) if abs(e - round(e)) < 1e-9 else f"{v:g}"


POW10 = FuncFormatter(_pow10)               # ax.xaxis.set_major_formatter(figscheme.POW10)


def _plain(v, pos=None):
    """Plain numbers on a log axis (0.0001, 0.01, 1, 100, 1,000) as Figure S3 does: one text at one size, nothing set small."""
    if v <= 0:
        return ""
    return f"{v:,.0f}" if v >= 1000 else np.format_float_positional(v, trim="-")


PLAIN = FuncFormatter(_plain)               # ax.xaxis.set_major_formatter(figscheme.PLAIN)
