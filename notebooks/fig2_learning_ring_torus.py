# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Figure 2. Propagating bands give rise to a ring, and an obliquely propagating lattice to a torus
#
# **What the figure shows.**
# - **A** One start under each connectivity (the learned ring, the learned tori, and the coupling of the sheet itself) at 0, 15 and 30 tau of
#   a gentle push of activity across the sheet.
# - **B** UMAP embeddings of 1,500 of the states visited, coloured by the phase of the first wave, with their Betti numbers (connected
#   pieces, loops, cavities).
# - **C** The variance of the first ten principal components: a ring occupies two, a torus six.
# - **D** The loops and cavities (Betti numbers b1 and b2) of the states visited by every learned network, 20 learned from bands and 40
#   from lattices, counted above the cut that separates them from noise.
# - **E** Two example cells of each kind: rate map, autocorrelogram and gridness, and firing against direction and vector length.
#
# **Methods paragraphs and scripts.** Learning (`experiments/open_learn.py`, `model/opensheet.py`); Tests of the learned connectivity
# (`experiments/open_test.py`, `experiments/open_drive2d.py`, `experiments/open_place.py`); Sampling the attractor
# (`experiments/settle_push.py`); Dimensionality and topology (`analysis/fig2_analysis.py`, `analysis/topology_robust.py`,
# `analysis/topo_rescore.py`, `model/manifold.py`); Firing maps (`experiments/drive_pushmap_batch.py`, `experiments/drive_hd_batch.py`,
# `analysis/analyse_pushmapB.py`, `analysis/ratemap_metrics.py`). Figure script: `figures/fig2.py`.
#
# **What this notebook does.** Section 1 redraws the figure from the saved pushed-state clouds, embeddings and firing-map records and
# compares it with Figure 2 in `expected/`. Section 2 reruns the principal component and persistent homology analysis on 1,500 states of
# the saved ring and torus clouds. Section 3 runs a cut-down Hebbian learning run (120 x 120 units, 8,000 tau, on the CPU, about a minute
# for each of bands and a lattice) and checks that the translation average of the learned weights holds one pair of waves (ring) or three
# (torus). `FULL=1` reruns the paper's learning (200 x 200 disc, 60,000 tau, tau_w 15,000, five seeds in one batch; hours on a graphics
# processor) into `out/notebooks/full/`.
#
# **Not rerun here.** The learned weights (about 1 GB each) are not deposited, so the pushed clouds of panel A cannot be regenerated
# without repeating the learning (`experiments/settle_push.py` reads the weights). The UMAP step (`analysis/fig2_analysis.py`) needs
# the second environment, `requirements-umap.txt`; its saved output is used. The tests, the push sampling and the firing-map batches are
# not run by this notebook; RECIPES.md gives their commands.

# %%
import os, sys
for _p in ([os.path.dirname(os.path.abspath(__file__))] if "__file__" in globals() else []) + [os.getcwd(), os.path.join(os.getcwd(), "notebooks")]:
    if os.path.exists(os.path.join(_p, "nbcommon.py")):
        sys.path.insert(0, _p)
        break
from nbcommon import *          # REPO, OUT, QUICK, FULL, need, redraw, run_cli, save_show, paths
print("mode:", "QUICK" if QUICK else "FULL", "| repository:", REPO, "| output:", OUT)

# %% [markdown]
# ## 1. Redraw Figure 2 from the saved records
# Inputs (the 65 files of `fig2push/`, about 525 MB, are deposited with the data and not in the code archive): the five
# pushed clouds `push_*_d0.4.npz`, their analyses `fig2an_*` and embeddings `umap_sub1500_*`, the firing-map records in `pushmapB/` and
# `tableS4_topology_all.csv`.

# %%
NETS = ["L15bandR_s21_K", "L15hex_s31_K", "L15bandR_s21_W", "L15hex_s21_W", "L15hex_s31_W"]
FIG2_INPUTS = ([RECORDS / "fig2push" / f"{pre}{n}_d0.4{ext}" for n in NETS
                for pre, ext in (("push_", ".npz"), ("fig2an_push_", ".npz"), ("fig2an_push_", ".json"), ("umap_sub1500_push_", ".npz"))]
               + [RECORDS / "pushmapB" / f for f in ("hdB_L15bandR_s21.npz", "pushmapB_L15hex_s21.npz", "pushmapB_L15hex_s31.npz")]
               + [RECORDS / "tableS4_topology_all.csv"])
need(REPO / "figures" / "fig2.py", EXPECTED / "Figure2.png", *FIG2_INPUTS, what="Figure 2")
cmp2 = redraw(REPO / "figures" / "fig2.py", "fig2", EXPECTED / "Figure2.png")
check_identical(cmp2, "cmp2")

# %% [markdown]
# ## 2. Rerun the topology analysis on the saved ring and torus clouds
# 1,500 of the 12,100 states of each pushed cloud (push of 0.4 units; learned from bands, seed 21, and from a lattice, seed 21), principal
# components, Vietoris-Rips persistent homology (ripser) with a shuffle null. The paper's counts are a ring (1, 1, 0) and a torus
# (1, 2, 1).

# %%
import numpy as np
if not have("ripser"):
    sys.exit("ripser is not installed (pip install ripser); see requirements.txt")
from topology_robust import betti_robust
from sklearn.decomposition import PCA

EXPECT = {"L15bandR_s21_W": ("ring (learned from bands)", [1, 1, 0]), "L15hex_s21_W": ("torus (learned from a lattice)", [1, 2, 1])}
topo = {}
for net, (label, expect) in EXPECT.items():
    with Timer() as t:
        X = np.load(RECORDS / "fig2push" / f"push_{net}_d0.4.npz")["X"]
        idx = np.linspace(0, len(X) - 1, 1500).astype(int)
        Fm = X[idx].reshape(len(idx), -1).astype(np.float32)
        betti, info = betti_robust(Fm, m=400, shuffles=10)
        var = PCA(n_components=8, svd_solver="randomized", random_state=0).fit(Fm - Fm.mean(0)).explained_variance_ratio_
    topo[net] = (betti, var)
    print(f"{label}: Betti {betti} (paper {expect}); variance in first 2/4/6 PCs: "
          f"{var[:2].sum():.2f}/{var[:4].sum():.2f}/{var[:6].sum():.2f}; {t.dt:.0f} s")
    assert list(betti) == expect, (net, betti)

# %% [markdown]
# ## 3. Cut-down learning: what the Hebbian rule writes into the weights
# `experiments/open_learn.py` run as a command (records to `out/notebooks/work/`, weights to `out/notebooks/cache/`). The sheet is much
# smaller and the run far shorter than the paper's, so the position-specific share q is higher than the paper's (about 0.001). The
# translation average of the weights, W-bar, is what to look at: bands give a single pair of peaks in its spectrum, a lattice three.

# %%
import json
import matplotlib.pyplot as plt
need(REPO / "experiments" / "open_learn.py", REPO / "model" / "opensheet.py", REPO / "model" / "sheet_kernel.py", what="the learning run")
if QUICK:
    ARGS = ["--L", "120", "--M", "20", "--T", "8000", "--tauw", "3000", "--ck", "2000", "--seed", "1"]
    where = OUT / "work"
else:      # the confirmatory recipe (Methods, Learning runs): smooth-edged disc, tau_w 15,000, 60,000 tau, seeds 21 to 25 batched
    ARGS = ["--L", "200", "--M", "60", "--geom", "disc", "--shape", "smooth", "--T", "60000", "--tauw", "15000", "--m", "0.5",
            "--taua", "50", "--g0", "1.10", "--tilt", "0.1", "--angle", "13", "--ck", "5000", "--seeds", "21,22,23,24,25"]
    where = OUT / "full"                     # outputs <tag>_s21 to <tag>_s25
SUFFIX = "" if QUICK else "_s21"            # the batched FULL run writes one file per seed; the first is shown
runs = {}
for tag, beta in (("quick_bands", 0.0), ("quick_lattice", 1.2)):
    with Timer() as t:
        run_cli(REPO / "experiments" / "open_learn.py", ["--beta", beta, "--tag", tag, *ARGS], outdir=where)
    runs[tag] = json.load(open(where / f"open_learn_{tag}{SUFFIX}.json"))
    print(f"{tag}: learned in {t.dt:.0f} s; position-specific share q = {runs[tag]['final_q']:.3g}")

for f in (OUT / "cache").glob("open_quick_*.pt"):      # the per-unit weights (about 250 MB each) are not needed below
    f.unlink()


def wavevector_pairs(Wbar, frac=0.5):
    """Number of distinct +/-k peaks (above frac of the maximum) in the spectrum of the symmetrised translation average."""
    from scipy import ndimage
    W = 0.5 * (np.array(Wbar) + np.array(Wbar)[::-1, ::-1])
    P = np.abs(np.fft.fftshift(np.fft.fft2(W, s=(256, 256))))
    lab, n = ndimage.label(P > frac * P.max())
    return n // 2, P

saved = {"saved ring (L15bandR_s21)": "open_learn_L15bandR_s21.json", "saved torus (L15hex_s21)": "open_learn_L15hex_s21.json"}
fig, axs = plt.subplots(2, 4, figsize=(11, 5.6))
rows = [("quick_bands", runs["quick_bands"]), ("quick_lattice", runs["quick_lattice"])]
for i, (name, r) in enumerate(rows):
    pairs, P = wavevector_pairs(r["Wbar"])
    axs[i, 0].imshow(np.array(r["Wbar"]), cmap="RdBu_r"); axs[i, 0].set_title(f"cut-down {name}: W-bar", fontsize=8)
    axs[i, 1].imshow(P[64:192, 64:192], cmap="magma"); axs[i, 1].set_title(f"spectrum: {pairs} wave-vector pair(s)", fontsize=8)
    print(f"{name}: {pairs} wave-vector pair(s) in the learned W-bar (expect {1 if i == 0 else 3})")
    assert pairs == (1 if i == 0 else 3), (name, pairs)
for i, (name, f) in enumerate(saved.items()):
    if (RECORDS / f).exists():
        r = json.load(open(RECORDS / f)); pairs, P = wavevector_pairs(r["Wbar"])
        axs[i, 2].imshow(np.array(r["Wbar"]), cmap="RdBu_r"); axs[i, 2].set_title(f"{name}: W-bar (q {r['final_q']:.1g})", fontsize=8)
        axs[i, 3].imshow(P[64:192, 64:192], cmap="magma"); axs[i, 3].set_title(f"spectrum: {pairs} pair(s)", fontsize=8)
for a in axs.ravel():
    a.set_xticks([]); a.set_yticks([])
save_show(fig, "fig2_quick_learning")
