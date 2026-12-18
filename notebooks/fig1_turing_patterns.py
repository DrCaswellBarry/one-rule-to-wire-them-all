# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Figure 1. A developing sheet forms bands or a hexagonal lattice
#
# **What the figure shows.**
# - **A** The model. (i) The coupling K, an excitatory Gaussian minus a broader inhibitory one, and the edge profile s.
#   (ii) A hexagonal lattice at the end of learning. (iii) Pattern propagates: the bias moves the pattern (blue outlines mark earlier
#   positions, the arrow the direction of propagation) while a Hebbian rule acts at each synapse, without feedback onto activity.
#   (iv) The translation average of the learned connectivity, beside the autocorrelation of the pattern in (ii).
# - **B** The pattern map of the full model after 1,000 tau, one seed for each loop gain and response asymmetry, framed by the class that
#   most of 10 seeds reached.
# - **C** Hexagonal lattices and bands at three widths of inhibition, formed without adaptation or bias.
# - **D** Snapshots below threshold (g = 0.99) and far above it (g = 3.01).
#
# **Methods paragraphs and scripts.** Model and Coupling (`experiments/open_learn.py`, `model/opensheet.py`); Pattern formation
# without plasticity (`experiments/open_map_gpu.py`, `experiments/open_map_recipe.py`, `experiments/open_patterns.py`); Wavelength
# of the coupling (`experiments/measure_wavelengths.py`). Figure script: `figures/fig1.py`.
#
# **What this notebook does.** Section 1 redraws the figure from the saved records and compares it, pixel by pixel, with Figure 1 in
# `expected/`. Section 2 reruns the static pattern map (the map of Table S2, without adaptation or bias; not the full model of
# Figure 1B, which is `experiments/open_map_recipe.py`) on a smaller sheet (100 x 100 units, 3 seeds, 400 tau, on the CPU, about a
# minute) with the paper's classifier, and compares its majority classes with the saved static map on the square sheet. `FULL=1` also
# reruns that static map (200 x 200 interior on the smooth-edged disc, 10 seeds, 1,000 tau, 30 conditions; hours on a graphics
# processor) into `out/notebooks/full/`. Neither section reruns the map of Figure 1B itself.
#
# **Not rerun here.** Panels A(ii) and A(iii) are drawn from `fig1_recipe_snap.json`, a saved snapshot of a learning run (seed 13 of the
# first set); no script in the repository writes that file, so the panels cannot be regenerated from a learning run without
# repeating it by hand.

# %%
import os, sys
for _p in ([os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []) + [os.getcwd(), os.path.join(os.getcwd(), "notebooks")]:
    if os.path.exists(os.path.join(_p, "nbcommon.py")):
        sys.path.insert(0, _p)
        break
from nbcommon import *          # REPO, OUT, QUICK, FULL, need, redraw, run_cli, save_show, paths
print("mode:", "QUICK" if QUICK else "FULL", "| repository:", REPO, "| output:", OUT)

# %% [markdown]
# ## 1. Redraw Figure 1 from the saved records

# %%
need(REPO / "figures" / "fig1.py", RECORDS / "open_learn_s20hex_s13.json", RECORDS / "open_map_gpu_map_disc.json",
     RECORDS / "open_map_recipe_ext.json", RECORDS / "open_map_recipe_allseeds.npz", RECORDS / "open_patterns_spacing.json",
     RECORDS / "fig1_recipe_snap.json", RECORDS / "measure_wavelengths.json", EXPECTED / "Figure1.png", what="Figure 1")
cmp1 = redraw(REPO / "figures" / "fig1.py", "fig1", EXPECTED / "Figure1.png")
check_identical(cmp1, "cmp1")

# %% [markdown]
# ## 2. Cut-down simulation of the static pattern map (Table S2)
# The static sheet, without adaptation or bias (`open_map_gpu.run_batch`), and the paper's classifier (`open_patterns.classify`), on a
# smaller sheet with fewer seeds and a shorter run. Figure 1B itself is the full model with adaptation and bias. The classes should follow the saved static map: bands at beta = 0, a hexagonal lattice at large beta, and a mixture in
# between and at high gain. (The code names the lattice class "honeycomb"; see the glossary in the README.)

# %%
import numpy as np, json
import matplotlib.pyplot as plt
import opensheet as O
from open_map_gpu import run_batch
from open_patterns import classify

if QUICK:
    L, T, SEEDS = 100, 400.0, [1, 2, 3]
    BETAS, GAINS = (0.0, 0.3, 0.6, 1.2), (1.05, 1.1, 1.4, 1.6)
else:   # FULL: the paper's map, written to out/notebooks/full/; the saved records are not touched
    (OUT / "full").mkdir(exist_ok=True)
    run_cli(REPO / "experiments" / "open_map_gpu.py", ["map"], outdir=OUT / "full",
            env={"SHEET_GEOM": "disc", "SHEET_SHAPE": "smooth", "SHEET_M": "60", "OUT_SUFFIX": "_disc"})
    print("FULL map written to", OUT / "full" / "open_map_gpu_map_disc.json")
    L, T, SEEDS, BETAS, GAINS = 100, 400.0, [1, 2, 3], (0.0, 1.2), (1.1,)   # the cut-down map below still runs as a quick check

with Timer() as tm:
    res = {}
    for beta in BETAS:
        for g in GAINS:
            X, _ = run_batch(L, 20, g, beta, SEEDS, T=T)
            cls = [classify(x, O.LAM)[0] for x in X]
            res[(beta, g)] = (X[0], cls)
print(f"cut-down map: {len(res)} conditions x {len(SEEDS)} seeds, {tm.dt:.0f} s on {O.DEV}")

# %%
paper = {(r["beta"], r["g"]): r["counts"] for r in json.load(open(paths.rec("open_map_gpu_map.json")))}   # square sheet, L 200, 10 seeds
COL = {"bands": "#D55E00", "honeycomb": "#0072B2", "other": "#999999", "none": "#FFFFFF"}
fig, axs = plt.subplots(len(BETAS), len(GAINS), figsize=(2.2 * len(GAINS), 2.3 * len(BETAS)), squeeze=False)
agree = 0
for i, beta in enumerate(BETAS):
    for j, g in enumerate(GAINS):
        snap, cls = res[(beta, g)]
        top = max(set(cls), key=cls.count)
        pc = paper.get((beta, g)); ptop = max(pc, key=pc.get) if pc else None
        agree += (top == ptop)
        ax = axs[i, j]; ax.imshow(snap, cmap="Greys_r", vmin=-1, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(COL[top]); sp.set_linewidth(3)
        ax.set_title(f"beta {beta}, g {g}\n{top} ({cls.count(top)}/{len(cls)}); paper: {ptop}", fontsize=7)
fig.suptitle("Cut-down static pattern map: frame = majority class (red bands, blue lattice, grey other)", fontsize=9)
save_show(fig, "fig1_quick_map")
print(f"majority class agrees with the paper's map in {agree} of {len(res)} conditions")
# bands at beta = 0 and a lattice at beta = 1.2 (g 1.1) are the two anchors of Figure 1B
assert max(set(res[(0.0, 1.1)][1]), key=res[(0.0, 1.1)][1].count) in ("bands", "other")
assert max(set(res[(1.2, 1.1)][1]), key=res[(1.2, 1.1)][1].count) == "honeycomb"
