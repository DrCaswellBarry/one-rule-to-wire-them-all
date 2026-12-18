# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Figure 3. With single-scale coupling and a fixed-orientation pattern, a sheet configures at most a torus
#
# **What the figure shows.**
# - **A** Six kinds of start (noise, bands, a hexagonal lattice, squares, a twelvefold quasipattern, eight random waves) and the state each
#   reached at loop gain 1.1, each labelled by the number of waves it holds.
# - **B** The share of windows about three wavelengths across that hold one, two, three, or four or more waves in the final states at each
#   response asymmetry, pooled over five loop gains, six starts and two seeds.
# - **C** Pattern amplitude as the loop gain is ramped up over 2,400 tau and back down, without adaptation or bias, for a hexagonal lattice
#   (beta = 1.2) and for bands (beta = 0), with the central 60 x 60 units at six marked points.
#
# **Methods paragraphs and scripts.** Ceiling of the sheet and Pattern formation without plasticity (`experiments/open_map_gpu.py`,
# `experiments/open_basin.py`, `analysis/basin_morph.py`, `experiments/open_patterns.py`); Local wave count
# (`analysis/pattern_complexity_local.py`); Onset of patterning (`experiments/open_map_gpu.py ramp`, `experiments/ramp_rates.py`,
# `experiments/ramp_panel.py`, `experiments/ramp_snaps.py`); Volumes (`model/open3d.py`, `experiments/open3d_travel.py`).
# Figure script: `figures/fig3.py`.
#
# **What this notebook does.** Section 1 redraws the figure and compares it with Figure 3 in `expected/`. Sections 2 and 3 run cut-down
# simulations on a 100 x 100-unit sheet on the CPU (about a minute in all): a ramp of loop gain from 0.9 to 1.2 over 600 tau to find the
# onset (paper: 1.040, range 1.0385 to 1.0410), and final patterns from noise over a grid of loop gain and response asymmetry with the
# single recipe, all of which should be bands, a lattice or a mixture. `FULL=1` reruns the 200 x 200 ramp (`open_map_gpu.py ramp`, 10
# seeds) into `out/notebooks/full/`.
#
# **Not redrawn from data.** Panels A and B are the top 735 pixel rows of a saved image, `fig3_AB.png` in the records; `figures/fig3.py`
# redraws only panel C, from `ramp_panel.json` and `ramp_snaps.npz`. The scripts that drew A and B (`figures/fig3_AB_draw.py`) are
# included, but the chain from the saved records to that image is not a single runnable script. The 240-run ceiling
# (`experiments/open_basin.py`), the three-dimensional volumes and the quasipattern runs are described in RECIPES.md and not rerun here.

# %%
import os, sys
for _p in ([os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []) + [os.getcwd(), os.path.join(os.getcwd(), "notebooks")]:
    if os.path.exists(os.path.join(_p, "nbcommon.py")):
        sys.path.insert(0, _p)
        break
from nbcommon import *          # REPO, OUT, QUICK, FULL, need, redraw, run_cli, save_show, paths
print("mode:", "QUICK" if QUICK else "FULL", "| repository:", REPO, "| output:", OUT)

# %% [markdown]
# ## 1. Redraw Figure 3 (panel C; A and B from the saved image)

# %%
need(REPO / "figures" / "fig3.py", REPO / "figures" / "fig3_design.py", REPO / "figures" / "fig3_onset_panel.py",
     RECORDS / "fig3_AB.png", RECORDS / "ramp_snaps.npz", RECORDS / "ramp_panel.json", EXPECTED / "Figure3.png", what="Figure 3")
cmp3 = redraw(REPO / "figures" / "fig3.py", "fig3", EXPECTED / "Figure3.png")
check_identical(cmp3, "cmp3")

# %% [markdown]
# ## 2. Cut-down simulation: onset of patterning on a ramp of loop gain (Figure 3C)

# %%
import json
import numpy as np
import matplotlib.pyplot as plt
import opensheet as O
from open_map_gpu import run_batch
from open_patterns import classify

if FULL:
    (OUT / "full").mkdir(exist_ok=True)
    run_cli(REPO / "experiments" / "open_map_gpu.py", ["ramp"], outdir=OUT / "full",
            env={"SHEET_GEOM": "disc", "SHEET_SHAPE": "smooth", "SHEET_M": "60", "OUT_SUFFIX": "_disc"})
    full = json.load(open(OUT / "full" / "open_map_gpu_ramp_disc.json"))
    print("FULL ramp onset gains:", [r["onset_gain"] for r in full])
SEEDS = [1, 2, 3, 4, 5]
with Timer() as t:
    X, tr = run_batch(100, 20, None, 1.2, SEEDS, T=600.0, ramp=(0.9, 1.2), trace=True)
gg = np.array([r[1] for r in tr])
onset = []
for i in range(len(SEEDS)):
    sd = np.array([r[2][i] for r in tr])
    onset.append(float(gg[np.argmax(sd > 0.1)]) if (sd > 0.1).any() else None)
paper = [r["onset_gain"] for r in json.load(open(paths.rec("open_map_gpu_ramp_disc.json")))]
print(f"cut-down ramp ({t.dt:.0f} s): onset gains {onset}; classes {[classify(x, O.LAM)[0] for x in X]}")
print(f"paper (200 x 200 disc, 10 seeds): median {np.median(paper):.4f}, range {min(paper)} to {max(paper)}")
assert all(o is not None and 1.0 < o < 1.1 for o in onset), onset      # above the linear threshold of 1, near 1.04

# %% [markdown]
# ## 3. Cut-down simulation: what the sheet ends as (Figure 3A, small)
# The final interior after 500 tau from noise, with the single recipe of the paper (adaptation m = 0.5, bias 0.1 units), at three response
# asymmetries and two loop gains, four seeds each. The paper (240 runs at full size) finds bands, a hexagonal lattice, or a mosaic of the
# two, and never squares. Bent bands on a small sheet are classed 'other'.

# %%
BETAS, GAINS, SEEDS = (0.0, 0.6, 1.2), (1.1, 1.6), [1, 2, 3, 4]
counts, snaps = {}, {}
with Timer() as t:
    for beta in BETAS:
        for g in GAINS:
            X, _ = run_batch(100, 20, g, beta, SEEDS, T=500.0, m=0.5, taua=50.0, tilt=0.1, angle=13.0)
            cls = [classify(x, O.LAM)[0] for x in X]
            counts[(beta, g)] = {c: cls.count(c) for c in sorted(set(cls))}; snaps[(beta, g)] = X[0]
            print(f"beta {beta}, g {g}: {counts[(beta, g)]}")
print(f"{len(counts) * len(SEEDS)} runs, {t.dt:.0f} s")
fig, axs = plt.subplots(len(GAINS), len(BETAS), figsize=(2.4 * len(BETAS), 2.5 * len(GAINS)), squeeze=False)
for j, beta in enumerate(BETAS):
    for i, g in enumerate(GAINS):
        axs[i, j].imshow(snaps[(beta, g)], cmap="Greys_r", vmin=-1, vmax=1); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[i, j].set_title(f"beta {beta}, g {g}\n{counts[(beta, g)]}", fontsize=7)
save_show(fig, "fig3_quick_ceiling")
allcls = {c for d in counts.values() for c in d}
assert allcls <= {"bands", "honeycomb", "other"}, allcls       # no 'none' (all patterned) and nothing outside the ceiling
assert counts[(1.2, 1.1)].get("honeycomb", 0) >= 3 and counts[(0.0, 1.1)].get("bands", 0) >= 2
