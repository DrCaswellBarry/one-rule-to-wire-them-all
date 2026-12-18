# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Figure 4. Learned connectivity predicts a periodic map of grid phase, which is supported by published data
#
# **What the figure shows.**
# - **A** The predicted map of grid phase: the phase similarity of every cell to the marked cell in a learned torus (left) and a learned
#   ring (right), with the embedding of each attractor above.
# - **B** Phase similarity against distance under a periodic map, J0(2 pi r / lambda), which has no fitted parameter and which three
#   learned tori and a learned ring followed, and under three accounts without periodicity (a surround without recovery, a smooth
#   fall-off, no map).
# - **C** The three published curves (Heys et al. 2014; the two groups of modules in Gu et al. 2018) weighted equally, each set to 0 at
#   its shuffled level and scaled by its fitted similarity at the shortest distance, averaged in 30 um bins up to 240 um, with the fits of
#   each account treated alike.
# - **D** The misfit of each account without periodicity relative to the periodic map, per curve and for the three together, with the
#   95% range of sums simulated under each account and the probability P.
# - **E** The wavelength fitted to each curve and the one shared by the three, with the range implied by the reach of
#   parvalbumin-positive inhibition (Fernandez et al. 2022).
# The separate fits to each curve are Figure S9D to S9F (`figures/figS09c_forward_rivals.py`).
#
# **Methods paragraphs and scripts.** Phase map (`experiments/open_maps.py`, `experiments/open_phasemap.py`,
# `experiments/open_ringmaps.py`); Forward models of published data (`analysis/heys_forward.py`, `analysis/gu_forward.py`,
# `analysis/gu_module2_fit.py`); Rival accounts of the published curves (`analysis/rivals/r1_fits.py`, `t2_pools_dog.py`,
# `r2_boot_dog.py`, `r2_combined.py`, `r2_shared.py`); Width of inhibition (`analysis/rivals/r3_anatomy.py`). Figure script:
# `figures/fig4.py`.
#
# **What this notebook does.** Section 1 redraws the figure from the saved fits and the Figure 2 embeddings and compares it with
# Figure 4 in `expected/`. Section 2 refits the three curves (`r1_fits.py`, about a minute on a laptop CPU) and the anatomy wavelengths
# (`r3_anatomy.py`). Section 3 reruns the pooled test (`r2_combined.py`) and the shared wavelength (`r2_shared.py`) from the saved pools.
# Each output is compared with the saved record. `FULL=1` also reruns the per-curve parametric bootstrap (`r2_boot_dog.py`, about 1.5
# minutes).
#
# **Not rerun here.** The 1,000-data-set pools (`analysis/rivals/t2_pools.py`, `t2_pools_dog.py`) and the phase maps of the learned sheets
# (`experiments/open_phasemap.py`, `open_ringmaps.py`, which need the learned weights and a graphics processor and take hours) are not
# rerun; their saved outputs are used. The values read off the published figures (`data/published/`) were digitised by
# `analysis/digitise/`, which needs the publishers' PDFs and is not run.

# %%
import os, sys
for _p in ([os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []) + [os.getcwd(), os.path.join(os.getcwd(), "notebooks")]:
    if os.path.exists(os.path.join(_p, "nbcommon.py")):
        sys.path.insert(0, _p)
        break
from nbcommon import *          # REPO, OUT, QUICK, FULL, need, redraw, run_script, save_show, json_diff, paths
print("mode:", "QUICK" if QUICK else "FULL", "| repository:", REPO, "| output:", OUT)

# %% [markdown]
# ## 1. Redraw Figure 4 from the saved fits

# %%
RIV = RECORDS / "fig4_rivals"
FIG2PUSH = RECORDS / "fig2push"
need(REPO / "figures" / "fig4.py", REPO / "figures" / "fig4_common.py", RECORDS / "heys_forward.json", RECORDS / "gu_forward.json",
     RECORDS / "gu_module2_fit.json", RECORDS / "fig4_alternatives_alt.json", EXPECTED / "Figure4.png",
     *[FIG2PUSH / f for f in ("fig2an_push_L15bandR_s21_W_d0.4.npz", "fig2an_push_L15hex_s21_W_d0.4.npz",
                              "umap_sub1500_push_L15bandR_s21_W_d0.4.npz", "umap_sub1500_push_L15hex_s21_W_d0.4.npz")],
     what="Figure 4")
cmp4 = redraw(REPO / "figures" / "fig4.py", "fig4", EXPECTED / "Figure4.png")
check_identical(cmp4, "cmp4")

# %% [markdown]
# ## 2. Refit the published curves (Figure 4C to 4E)
# `r1_fits.py` fits the periodic map and the accounts without periodicity to the Heys and Gu curves through the forward model. It
# executes at import, so it is run with `run_script`, which sends `r1_fits.json` and its log to `out/notebooks/fig4_rivals/` and leaves
# the saved records untouched. The new fits are compared with the saved ones.

# %%
import json
need(REPO / "analysis" / "rivals" / "r1_fits.py", RIV / "r1_fits.json", RIV / "t2_fits.json", RECORDS / "fig4_model_curves.json",
     what="the refit of Figure 4C to 4E")
with Timer() as t1:
    run_script(REPO / "analysis" / "rivals" / "r1_fits.py")
new = json.load(open(OUT / "fig4_rivals" / "r1_fits.json")); old = json.load(open(RIV / "r1_fits.json"))
d = json_diff(new, old, tol=1e-6)
print(f"r1_fits.py: {t1.dt:.0f} s; differences from the saved r1_fits.json: {len(d)}")
print("\n".join(d[:10]))
assert not d, "the refit differs from the saved fits"

# %%
with Timer() as t3:
    run_script(REPO / "analysis" / "rivals" / "r3_anatomy.py")          # reads r1_fits.json (the refit above)
new = json.load(open(OUT / "fig4_rivals" / "r3_anatomy.json")); old = json.load(open(RIV / "r3_anatomy.json"))
d = json_diff(new, old, tol=1e-6)
print(f"r3_anatomy.py: {t3.dt:.0f} s; differences from the saved r3_anatomy.json: {len(d)}")
assert not d

# %% [markdown]
# ## 3. The pooled test and the shared wavelength (Figure 4D and 4E)
# `r2_combined.py` sums, over the three curves, the misfit of each account relative to the periodic map (each scaled by the misfit of its
# curve) and compares the sum with sums over data sets simulated under each account (the saved pools in `fig4_rivals/pools/`).
# `r2_shared.py` finds the one wavelength shared by the three curves. Both are deterministic.

# %%
need(REPO / "analysis" / "rivals" / "r2_combined.py", REPO / "analysis" / "rivals" / "r2_shared.py", RIV / "pools", RIV / "r2_combined.json",
     RIV / "r2_shared.json", what="the pooled test")
for name in ("r2_combined", "r2_shared"):
    with Timer() as t:
        run_script(REPO / "analysis" / "rivals" / f"{name}.py")
    d = json_diff(json.load(open(OUT / "fig4_rivals" / f"{name}.json")), json.load(open(RIV / f"{name}.json")), tol=1e-6)
    print(f"{name}.py: {t.dt:.0f} s; differences from the saved {name}.json: {len(d)}")
    print("\n".join(d[:10]))
    assert not d, f"{name} differs from the saved output"
_log = OUT / "fig4_rivals" / "r2_combined.log"
print(_log.read_text()[-1200:] if _log.exists() else "")

# %% [markdown]
# ## 4. FULL only: the per-curve parametric bootstrap (Figure S9D to S9F; Methods, Rival accounts of the published curves)
# `r2_boot_dog.py` fits every data set of the 1,000-data-set pools in `fig4_rivals/pools/`, about 1.5 minutes.

# %%
if FULL:
    need(REPO / "analysis" / "rivals" / "r2_boot_dog.py", RIV / "pools", RIV / "r2_boot_dog.json", what="the bootstrap")
    with Timer() as t2:
        run_script(REPO / "analysis" / "rivals" / "r2_boot_dog.py")
    d = json_diff(json.load(open(OUT / "fig4_rivals" / "r2_boot_dog.json")), json.load(open(RIV / "r2_boot_dog.json")))
    print(f"r2_boot_dog.py: {t2.dt:.0f} s; differences from saved: {len(d)}")
    assert not d
else:
    print("QUICK: the per-curve bootstrap is skipped (set FULL=1)")
