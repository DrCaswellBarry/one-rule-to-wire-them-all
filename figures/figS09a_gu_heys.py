"""Figure S9, panels A and B: two checks on reading a developmental wavelength from published maps.

Serves Figure S9 (supplement page S9; Results, "Learned connectivity predicts a periodic map of grid phase, which is supported by published data", and STAR Methods, "Forward models of published data"). The panel functions run on the Canvas of figS09_canvas.py, whose head this script executes.
  A  Gu et al. (2018) Fig S4J (digitised): spacing of the lattice of phase clusters against module grid spacing, with the same-phase
     spacing 2 lambda / sqrt 3 expected from the fit of Figure 4C and Gu's analysis re-implemented on the fitted map.
  B  Measurement model (lambda 300 um): fitted against predicted amplitude, and fitted wavelength, for displaced cell bodies and random
     phases.
Inputs: data/published/gu2018_figS4j.csv, micromap_model.json, fig4_model_curves.json, gu_forward.json (data/records/).
Outputs: out/figS10_v2.png, .pdf and .log (the file stem is the one used when the page was drawn).
Command that produced the paper's figure: python figures/figS09a_gu_heys.py
micromap_model.json is read as saved; its producer script is not included (see KNOWN_ISSUES.md).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figscheme

HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, "figS09_canvas.py")).read()
_head = _src[:_src.index("# (1) the whole figure")]
_head = _head[:_head.rindex("# =====")]
_ns = {"__name__": "figS09_canvas", "__file__": os.path.join(HERE, "figS09_canvas.py")}
exec(compile(_head, os.path.join(HERE, "figS09_canvas.py"), "exec"), _ns)
globals().update({k: v for k, v in _ns.items() if not k.startswith("__")})   # read_rows, Canvas, save_page, C, LW, MS, mod, A1, GUF and the other names used below come from the canvas module
FS_LET, FS_HEAD, FS_LAB, FS_TXT, FS_TICK = 12, 9.5, 9.5, 9.5, 8.5          # panel letters; headings, axis labels, legends, notes (one size); numeric tick labels
figscheme.apply_rc()                                                       # labels, titles and legends 9.5, tick labels 8.5
plt.rcParams.update({"axes.labelsize": FS_LAB, "legend.fontsize": FS_TXT, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK})


def panel_clusters(cv, log, row, x0, lett, ref):
    """Gu's phase-cluster lattice (Fig S4J) against the same-phase spacing expected from the fitted wavelength."""
    fig, box, letter = cv.fig, cv.box, cv.letter
    Y = cv.YR[row]
    letter(x0, Y + 0.2, lett)
    axd = fig.add_axes(box(x0 + 19.5, Y + 4.5, 70.0, 36.0))
    s4 = [r for r in read_rows("published/gu2018_figS4j.csv") if r["series"].startswith("module_")]
    xs4 = np.array([float(r["x_module_grid_spacing_m"]) for r in s4]); ys4 = np.array([float(r["y_phase_cluster_spacing_um"]) for r in s4])
    iv95 = A1["intervals"]["scaled_95"]
    a_mid = 2 / np.sqrt(3) * A1["lambda_um"]; a_lo, a_hi = (2 / np.sqrt(3) * v for v in iv95)
    axd.axhspan(a_lo, a_hi, color=C["model"], alpha=0.15, lw=0)
    axd.axhline(a_mid, color=C["model"], lw=LW)
    iv_var = GUF["pipeline_B"]["implementation_variants"]
    meds = [v["ridge_lam218"]["S_median"] for v in iv_var.values()]
    axd.axhspan(min(meds), max(meds), color="#999999", alpha=0.25, lw=0)
    axd.plot(xs4, ys4, "o", color=C["data"], ms=MS - 0.6, mfc=C["data"], mew=0)
    axd.text(0.47, a_hi + 3, f"same-phase spacing expected from {ref}", fontsize=FS_TXT, color=C["model"], va="bottom")
    axd.text(0.47, min(meds) - 3, "Gu's analysis on the fitted map", fontsize=FS_TXT, color="#555555", va="top")
    axd.set_xlim(0.45, 1.75); axd.set_ylim(0, 320); axd.set_xticks([0.5, 1.0, 1.5])
    axd.set_yticks([0, 100, 200, 300])
    axd.set_xlabel("Module grid spacing (m)"); axd.set_ylabel("Spacing of phase\nclusters (µm)")
    s4s = GUF["pipeline_B"]["S4J"]
    log.append(f"{lett}: Gu Fig S4J digitised: {s4s['n']} modules, spacing {s4s['min']:.0f} to {s4s['max']:.0f} um, median {s4s['median']:.0f}; "
               f"expected same-phase spacing 2 lambda / sqrt 3 = {a_mid:.0f} um ({a_lo:.0f} to {a_hi:.0f}); Gu's analysis on the fitted map "
               f"returned medians of {min(meds):.0f} to {max(meds):.0f} um over {len(meds)} implementation variants")


def panel_measure(cv, log, row, x0, lett):
    """Measurement model."""
    fig, box, letter = cv.fig, cv.box, cv.letter
    Y = cv.YR[row]
    HEF, TOPEF = 30.0, 14.5
    letter(x0, Y + 0.2, lett)
    axf1 = fig.add_axes(box(x0 + 16.0, Y + TOPEF, 34.0, HEF)); axf2 = fig.add_axes(box(x0 + 70.0, Y + TOPEF, 88.0 - x0, HEF))
    dc = [d for d in mod["derivation_check"] if d.get("shear", 0) == 0]
    A_fit = np.array([d["A_fit"] for d in dc]); A_pred = np.array([d["A_pred"] for d in dc])
    lam_fit = np.array([d["lam_fit"] for d in dc])
    cols = [C["torus"] if d["pi"] == 0 else (C["ring"] if d["sigma_x_over_lam"] == 0 else C["other"]) for d in dc]
    axf1.plot([0, 1], [0, 1], color="#BBBBBB", lw=1.0)
    axf1.scatter(A_pred, A_fit, s=30, c=cols, linewidths=0)
    axf1.set_xlabel("Predicted amplitude\nexp(−k²σ²)(1 − π)²\n× phase-noise factor", linespacing=1.15); axf1.set_ylabel("Fitted amplitude")
    axf1.set_xlim(0, 1); axf1.set_ylim(0, 1)
    axf1.set_xticks([0, 0.5, 1.0]); axf1.set_yticks([0, 0.5, 1.0])
    h = [Line2D([], [], marker="o", ls="", color=C["torus"], ms=MS + 0.4, label="somatic displacement σ only"),
         Line2D([], [], marker="o", ls="", color=C["ring"], ms=MS + 0.4, label="random-phase fraction π only"),
         Line2D([], [], marker="o", ls="", color=C["other"], ms=MS + 0.4, label="both")]
    axf1.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.15, handletextpad=0.3)
    axf2.scatter(np.arange(len(dc)), lam_fit, s=30, c=cols, linewidths=0)
    axf2.axhline(300, color="#BBBBBB", lw=1.0)
    axf2.set_xticks(np.arange(len(dc))); axf2.set_xticklabels([f"{d['sigma_x_over_lam']:g}\n{d['pi']:g}" for d in dc], fontsize=FS_TICK, linespacing=1.1)
    axf2.set_xlabel("σ/λ (top), π (bottom)"); axf2.set_ylabel("Fitted λ (µm)")
    axf2.set_xlim(-0.45, len(dc) - 0.55)
    axf2.set_ylim(295, 305)
    axf2.set_yticks([296, 298, 300, 302, 304])
    axf2.text(0.02, 0.98, "true λ = 300 µm; ratio 1.831 in every condition", transform=axf2.transAxes, fontsize=FS_TXT, va="top", ha="left")
    log.append(f"{lett}: fitted lambda range {lam_fit.min():.1f} to {lam_fit.max():.1f} um (shear-free conditions, {len(dc)} conditions)")


# Figure S10: A; B
LOG10 = ["figS10_v2.log (figures/figS09a_gu_heys.py): Figure S9A and S9B"]
cv = Canvas([("A", 49.4), ("B", 60.7)])
panel_clusters(cv, LOG10, "A", 0.0, "A", "Figure 4C")
panel_measure(cv, LOG10, "B", 0.0, "B")
LOG10.append(figscheme.fonts_line(cv.fig))
save_page(cv, "figS10_v2", LOG10)
