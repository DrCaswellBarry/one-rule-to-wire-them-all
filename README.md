# Code and data for "One rule to wire them all: head direction rings and grid tori"

This folder holds the simulation and analysis code, the saved run records and the figure and table scripts behind the paper. It is a
copy made for deposit; it holds only what the paper needs.

Licence: to be chosen by the author.

Deposits (UCL Research Data Repository): code, 10.5522/04/35400418; large data files and learned weights, 10.5522/04/35400421.

Contact: Caswell Barry (caswell.barry@ucl.ac.uk).

The paper declares the use of generative AI in writing and running the code (see its declaration of generative AI use).

## Quick check

```
python3.14 -m venv env
env/bin/pip install -r requirements.txt     # then activate the environment: source env/bin/activate
python tools/check_inputs.py                # which input files each figure, table and notebook needs, and which are missing
python notebooks/run_all.py                 # the five notebooks in QUICK mode on the CPU; exit status 0 if all pass
```

Run everything with the interpreter of that environment. To open a notebook in JupyterLab (`pip install jupyterlab`), choose the kernel of
the same environment: another Python may carry other package versions, and the pixel comparison then fails.

The notebooks redraw Figures 1 to 4 from the saved records, compare them pixel by pixel with the figures of the paper in `expected/`, run
cut-down simulations that should land on the paper's results, and rebuild Tables S1 and S4. The large files of the data deposit
(`records/fig2push/` and `records/pushmapB/`, see Data below) are needed by Figures 2, 4, S2 and S4: with this folder alone, notebooks 1
and 3 and `networks_and_tables` pass, and notebooks 2 and 4 stop with MISSING INPUT, so that `run_all.py` reports 3 of 5 passed and exits
with status 1. With the deposit copied into `data/` all five pass. On the Mac used for the checks, on the CPU and with the deposit copied in, the
five took 383 s as scripts and 386 s as notebooks (`expected/run_all_summary.json`, `expected/run_all_summary_as_notebooks.json`).

## What is here

| folder | contents |
|---|---|
| `paths.py` | the only module that holds locations: the repository root, `DATA_DIR`, `OPEN_CACHE` and `OUT_DIR`, from environment variables with defaults inside the repository |
| `model/` | the sheet (`opensheet.py`, `sheet_kernel.py`), the topology readings (`manifold.py`), the three-dimensional sheet (`open3d.py`) and the plain Hebbian rules of the control (`hebb_rules.py`) |
| `experiments/` | the simulations: learning (`open_learn.py`), the tests of a learned connectivity (`open_test.py`, `open_drive2d.py`, `open_place.py`, `open_static_test.py`), the pushes and firing maps, the pattern map and the ramps, the three-dimensional volumes, the controls on the sheet, and `two_scale/` (the two-length-scale test) |
| `analysis/` | classification of the runs (`s20_analysis.py`), topology, the forward models of the published data (`heys_forward.py`, `gu_forward.py`, `gu_module2_fit.py`, `micromap_model.py`), the rival accounts (`rivals/`), the chain behind Table S4 (`table_s4/`), the digitising scripts (`digitise/`) |
| `figures/` | one script per main figure (`fig1.py` to `fig4.py`), one per supplementary figure panel group (`figS01_...` to `figS09c_...`), `tables_S1_S4.py`, and the shared style (`figstyle.py`, `figscheme.py`) |
| `notebooks/` | five notebooks (Jupytext `.py` files that run as scripts and open as notebooks), `nbcommon.py` and `run_all.py` |
| `data/records/` | run records and saved outputs that the figures and tables read |
| `data/published/` | values read off published figures, with their provenance |
| `data/criteria/` | the classification criteria written before the confirmatory runs, with their SHA-256 hashes |
| `expected/` | Figures 1 to 4 and Tables S1 and S4 as in the paper, for comparison |
| `tools/` | `check_inputs.py`, `make_manifest.py`, `input_map.json` |
| `RECIPES.md` | the command of each record and figure, with its arguments, and the commands that could not be recovered |
| `MANIFEST.md` | every file, what it is, what uses it, its size and checksum |
| `KNOWN_ISSUES.md` | defects found and not fixed, the output file name of each script, and what could not be rerun |

## Requirements

Python 3.14 with the packages in `requirements.txt` (NumPy 2.4.2, SciPy 1.17.1, Matplotlib 3.10.8, scikit-learn 1.8.0, PyTorch 2.14.1,
ripser 0.6.14, Pillow; openpyxl for the tables, pypdf for one supplementary panel, jupytext, ipykernel and nbconvert to run the notebooks
as notebooks). The UMAP embeddings of Figures 2B and 4A come from a second environment, `requirements-umap.txt` (Python 3.13.12, NumPy
2.5.4, SciPy 1.18.1, ripser 0.6.15, scikit-learn 1.9.1, umap-learn 0.5.12), used only by `analysis/fig2_analysis.py`; its saved output
is in the records. The checks described here ran on an Apple M-series Mac, on the CPU, with Python 3.14.6, NumPy 2.4.2, SciPy 1.17.1,
Matplotlib 3.10.8, scikit-learn 1.8.0, PyTorch 2.14.1 and ripser 0.6.14. The code uses the Apple Metal graphics processor when PyTorch
finds one and the CPU otherwise. Nothing was run on Linux or on CUDA.

## Notebooks

Each notebook opens with the panels of its figure, the Methods paragraphs and scripts it rests on, and what it does. Run one with
`python notebooks/fig2_learning_ring_torus.py`, or open the `.py` file as a notebook (`jupytext --to ipynb`, or right-click, Open With,
Notebook in JupyterLab). `python notebooks/run_all.py --as-notebook` runs each as a real notebook. Results go to `out/notebooks/`.

| notebook | covers | does not cover |
|---|---|---|
| `fig1_turing_patterns.py` | redraws Figure 1 from the saved records and compares it with the paper's; reruns the static pattern map (without adaptation or bias, Table S2) on a smaller sheet | A(ii) and A(iii), which are drawn from a saved snapshot that no script here writes; the map of 1B itself (adaptation and bias, `experiments/open_map_recipe.py`); the paper-size static map (`FULL=1`, hours on a graphics processor) |
| `fig2_learning_ring_torus.py` | redraws Figure 2; reruns the principal components and persistent homology on the saved ring and torus clouds; a cut-down learning run that gives one wave pair for bands and three for a lattice | the pushed clouds of 2A (they need the learned weights), the UMAP step, the topology of all 60 networks (panel 2D is drawn from its saved table), the firing-map batches |
| `fig3_ceiling.py` | redraws Figure 3C and shows the saved image for A and B; cut-down onset ramp and cut-down pattern grid | A and B are a saved image, not redrawn; the 240-run ceiling and the three-dimensional volumes |
| `fig4_phase_map.py` | redraws Figure 4; refits the published curves, the anatomy wavelengths, the pooled test and the shared wavelength and compares each with the saved record | the phase maps of the learned sheets (4A; weights and a graphics processor), the 1,000-data-set pools, the digitising of the published figures |
| `networks_and_tables.py` | recounts 18 of 20 rings, 25 of 40 tori, the counts by angle (0 of 8, 3 of 5, 22 of 27), 21 of 25 tori by topology and the Wilson intervals; rebuilds Tables S1 and S4 and compares them cell by cell with the paper's | the classes themselves, which come from the saved tests of each network |

## From figure panel to script to input

Paths are relative to `data/` unless they begin with a folder of the code. "Saved" means the file is in the records and no script here
regenerates it without the learned weights.

| panel | script | main inputs |
|---|---|---|
| 1A(i) | `figures/fig1.py` | analytic |
| 1A(ii, iii) | `figures/fig1.py` | `records/fig1_recipe_snap.json` (a snapshot of a first-set learning run; no producer script) |
| 1A(iv) | `figures/fig1.py` | `records/open_learn_s20hex_s13.json` (`experiments/open_learn.py`) |
| 1B, D | `figures/fig1.py` | `records/open_map_recipe_allseeds.npz` (no script in this folder writes it), `records/open_map_recipe_ext.json` (`experiments/open_map_recipe.py`) |
| 1C | `figures/fig1.py` | `records/open_patterns_spacing.json`, `records/measure_wavelengths.json` (`experiments/open_patterns.py`, `experiments/measure_wavelengths.py`) |
| 2A | `figures/fig2.py` | `records/fig2push/push_*_d0.4.npz` (`experiments/settle_push.py`; needs the learned weights to rerun) |
| 2B, C | `figures/fig2.py` | `records/fig2push/fig2an_*`, `umap_sub1500_*` (`analysis/fig2_analysis.py`, second environment; `analysis/topology_robust.py`) |
| 2D | `figures/fig2.py` | `records/tableS4_topology_all.csv` (`analysis/table_s4/`, `analysis/topo_rescore.py`) |
| 2E | `figures/fig2.py` | `records/pushmapB/` (`experiments/drive_pushmap_batch.py`, `experiments/drive_hd_batch.py`, `analysis/analyse_pushmapB.py`, `analysis/ratemap_metrics.py`) |
| 3A, B | none (saved image) | `records/fig3_AB.png`; drawn from `records/open_basin.json`, `basin_finals.npz`, `basin_morph.json`, `basin_local.json` by `figures/fig3_AB_draw.py` |
| 3C | `figures/fig3.py` | `records/ramp_panel.json`, `records/ramp_snaps.npz` (`experiments/ramp_panel.py`, `experiments/ramp_snaps.py`) |
| 4A | `figures/fig4.py` | `records/open_phasemap_L15hex_s21_W_image.npz`, `records/open_ringmaps_L15bandR_s21_W_image.npz` (`experiments/open_phasemap.py`, `experiments/open_ringmaps.py`; weights and a graphics processor) |
| 4B to E | `figures/fig4.py` | `records/fig4_rivals/r1_fits.json`, `r2_combined.json`, `r2_shared.json`, `r3_anatomy.json`, `records/heys_forward.json`, `gu_forward.json`, `gu_module2_fit.json` (`analysis/rivals/`, `analysis/heys_forward.py`, `analysis/gu_forward.py`, `analysis/gu_module2_fit.py`) |
| Table S1 | `figures/tables_S1_S4.py` | `records/open_learn_*`, `open_test_*`, `open_drive2d_*`, `records/jitter_results/`, `records/mini_more/`, `records/band15air/`, `records/wm_band15/`, `records/fb_travel_xcorr.json` |
| Table S4 | `figures/tables_S1_S4.py` | `records/tableS4_topology_all.csv` |
| Tables S2, S3, M1 | typed in the paper | none |
| S1 | `figures/figS01_model_terms.py` | `records/open_map_sigmoid_recipe.json`, `records/intuition_trace.json` |
| S2 | `figures/figS02_sampling.py` | `records/fig2push/fig2an_*` |
| S3 | `figures/figS03_criteria.py` | `records/open_learn_*`, `open_test_*`, `open_drive2d_*`, `records/L15_analysis.json` (`analysis/s20_analysis.py`) |
| S4 | `figures/figS04_direction_tuning.py` | `records/pushmapB/` |
| S5 | `figures/figS05a_stability.py`, `figures/figS05b_pinning.py` | `records/open_place_*`, `open_test_*`, `open_drive2d_*`, `records/diagnostics/` (`experiments/diag_run.py`) |
| S6 | `figures/figS06a_adaptation.py` (A to D), `figS06b_edge.py` (E to I), `figS06c_direction.py` (J to M), `figS06d_feedback.py` (N, O) | rotation probes, `open_edge_drag.json`, `open_standing.json`, `open_imprint_scan_*`, `fb_travel_xcorr.json` |
| S7 (A to C, the page of the supplement) | `figures/figS07b_irregular.py` | `records/jitter_results/` |
| S8 | `figures/figS08a_ceiling.py` (A to D), `figures/fig3_design.py D1` (E), `figures/figS08c_two_scale.py` (F to L) | `records/open_basin.json`, `basin_finals.npz`, `records/open3d_travel/`, `records/two_scale/` |
| S9 | `figures/figS09a_gu_heys.py`, `figS09b_angular.py` (A to C), `figS09c_forward_rivals.py` (D to F) | `data/published/`, `records/heys_forward.json`, `gu_forward.json`, `angular_structure_v2.json` |

The supplementary pages were assembled by hand from the panel images these scripts write, some of them run with a changed panel
lettering (`LETTER_MAP`, see `figures/figstyle.py`); KNOWN_ISSUES.md says which pages the scripts redraw exactly. No script here
assembles the pages.

## Data

`data/records/` holds the run records (JSON) and saved outputs the figures and tables read, about 190 MB in this folder. The large
files are in the data deposit and not in the code archive: the pushed clouds and their analyses in `records/fig2push/` (65 files, about 525 MB, read
by Figures 2, 4A and S2) and the firing-map records in `records/pushmapB/` (7 files, about 68 MB, read by Figures 2E and S4). Copy them into
`data/records/` keeping the folder names (`rsync -a <deposit>/data/ data/`); `python tools/check_inputs.py` then reports nothing missing for
Figures 1 to 4. The address of the deposit is not yet known (open item; the author will add it here). The files and their checksums are
listed at the end of MANIFEST.md.

Files in `out/` are read in preference to the deposited records of the same name (`paths.rec()`), so a file that a run writes there
replaces the deposited one in later runs. Empty `out/` to go back to the deposited records.

The learned weights (`open_<tag>.pt`, about 1 GB each) are deposited only for the three networks of Figure 2 (`open_L15hex_s21.pt`,
`open_L15hex_s31.pt`, `open_L15bandR_s21.pt`, in the data deposit); the others, and the per-run snapshots, are not. They are written to
`OPEN_CACHE` by `experiments/open_learn.py`. Everything that tests a learned connectivity (`open_test.py`, `open_drive2d.py`, `open_place.py`,
`settle_push.py`, `drive_pushmap_batch.py`, `drive_hd_batch.py`, `open_maps.py`, `open_ringmaps.py`) starts from those weights, so
none of it can be rerun from this folder, except for those three networks, without first repeating the learning (RECIPES.md, the learning commands).

`data/published/` holds values read off published figures (Heys et al. 2014, Figure 4 and its supplement; Gu et al. 2018, Figures 4 and
S3, S4) as CSV files with a provenance file for each. The figures and PDFs they were read from are not included.

## What cannot be rerun from this folder

- Learning at paper size (200 x 200 units, 60,000 tau; about 40 minutes to 5 hours for a batch of five seeds on a graphics processor (median 111 minutes over the 18 batches in the records, which ran on different machines)). The
  commands are in RECIPES.md. Nothing in this folder starts one.
- Anything that starts from a learned connectivity, listed above.
- Figure 3A and 3B, which are a saved image (`records/fig3_AB.png`). `figures/fig3_AB_draw.py` redraws them from the saved records; its rows 0 to 734 differ from the saved image in about 0.1% of pixels, and the saved image is the one in the paper.
- Figure 1A(ii, iii), drawn from a saved snapshot.
- Figure S6E to S6I, whose panels b and c are read back from an image embedded in a saved PDF (`records/edge_fig_source/`) because the
  run's weights and snapshots were not kept.
- Figure S7D to S7G, which `figures/figS07b_irregular.py` draws below the page of the supplement (A to C, which it reproduces exactly). F and G
  need the lane records of learning on sheets whose cells differ in response asymmetry (`records/hetbeta/`), which are not in this folder; D
  and E are drawn from `records/hetbeta_patterns.json`. The code for those experiments (the maps of response asymmetry, `hetbeta_patterns.py`
  and the learning that uses them) is not in this folder either.
- Figure 1B and 1D: redrawn from `records/open_map_recipe_allseeds.npz`, which no script here writes.
- `analysis/table_s4/compile_tableS4.py` (it stops: the topology files of 15 of the 60 networks are not here; the finished table is deposited).
- The two-length-scale learning-free runs can be repeated (`experiments/two_scale/`), but the scripts that chose their starting conditions and summarised them are not included.
- The digitising of the published figures (`analysis/digitise/`), which needs the publishers' PDFs.
- The UMAP step of Figure 2B, which needs the second environment.

## Defaults are not the paper's settings

Several scripts have defaults that differ from the paper's recipe (for example `open_learn.py` defaults to adaptation m = 2, bias 0.05
units, a square sheet, tau_w 30,000 and T 120,000; `settle_push.py` to a push of 0.8; `drive_pushmap_batch.py` to T = 16,000). Take the
arguments from RECIPES.md, which rebuilds each command from the `args` stored in the saved run record, not from the defaults. The pattern
map and `open_map_gpu.py ramp` take the sheet from environment variables (`SHEET_GEOM`, `SHEET_SHAPE`, `SHEET_M`, `OUT_SUFFIX`) that
their records do not store; RECIPES.md gives the values (a smooth-edged disc with margin 60). `ramp_panel.py`, `ramp_rates.py` and
`ramp_snaps.py` (Figure 3C) use the disc with a raised-cosine margin of 20, fixed in the code; they ignore `SHEET_M`.

`experiments/open_test.py` and `analysis/s20_analysis.py` also contain an older push measure of the speed of a pattern; it is superseded
by the re-measurement in `analysis/push_remeasure.py`, and the paper uses the latter.

## Reproducibility

Results reproduce on one machine when the same batches are run in the same order. They do not reproduce bit for bit across machines
(Apple Metal against CPU, and different library versions differ at the level of single precision). The checks here compare redrawn
figures with the paper's pixel for pixel, which holds because the figures are drawn from the saved records and not from new simulations.
It also holds only with the same fonts: `figures/figstyle.py` asks for Helvetica, then Arial, then DejaVu Sans. With DejaVu Sans the text is
larger and the images differ in size. When Helvetica is not installed the notebooks print `fonts differ` and skip the pixel comparison; the
rest of each notebook runs, and the figures are redrawn.
The cut-down simulations in the notebooks are not expected to match the paper's numbers, only its classes and counts.

## Pre-specified criteria

The criteria that classify the learned networks were written and hashed (SHA-256) before the confirmatory runs. The files and their
hashes are in `data/criteria/`:

```
91aae24fb86a9d68403b4a07b876d03fe25a293c1b2da5250ae5e5a24cd0ef9a  PRESPECIFIED_CRITERIA_L15.md
fa15bb62bd75b0b5da36eee7debb7a73851812ec6255d537ef9621de343e9166  PRESPECIFIED_CRITERIA_s20.md
```

`(cd data/criteria && shasum -a 256 -c *.sha256)` checks them. The files are kept exactly as written, because the hashes are quoted in the
paper, in the vocabulary and with the references to working notes of the time (see the glossary). The s20 file was written before any test
result of that set was read; the L15 file before any run of the confirmatory set started.

## Glossary: words in the code and in the records

The paper's words are used in the comments and labels of the code. Saved JSON keys, run tags and record file names keep their older
words, because renaming them would break the link between the code and the records.

| in the records and run tags | in the paper |
|---|---|
| honeycomb, `hex` | hexagonal lattice |
| fatigue, `ft`, `m` | adaptation (adaptation number m) |
| travel, `travel_*` keys, `open3d_travel*` | propagation, propagate |
| tilt (`--tilt`, `--angle`) | directional bias (its size in units and its direction in degrees) |
| wired | learned |
| ring of honeycombs | ring of lattices |
| `W` and `W_bar` (`Wbar`) | the learned connectivity and its translation average |
| `q` | the position-specific share of the learned connectivity |
| `K` (as in `push_<tag>_K_...`) | the coupling of the sheet |

Run tags: `s20band`, `s20hex` are the first set of 20 seeds (tau_w 10,000, T 30,000); `L15band`, `L15hex` the confirmatory set (seeds 21
to 40, tau_w 15,000, T 60,000, in batches of five); `L15bandR` the band networks relearned so that weights and clouds exist (seeds 21 to
40); `L15hex_s41` to `s60` the 20 further lattices; `L30hex`, `L60hex` the same recipe with tau_w 30,000 and 60,000; `L15hexfb` learning
with feedback of the learned connectivity (eta 0.1); `JIT`, `JIT2` an irregular arrangement of the cells (`j` the displacement, `hsh`
with input scaling and homeostasis); `HS` the plain Hebbian control with subtractive normalisation; `<tag>_s<seed>` one seed of a
batch. Tags that begin with `d`, `o`, `r` or `b15` are development variants, and the meaning of some is not recorded.

## Citation of the data of others

The values in `data/published/` were read from Heys, Rangarajan and Dombeck (2014, Neuron) and Gu et al. (2018, Cell); the reach of
parvalbumin-positive inhibition used in Figure 4E comes from Fernandez et al. (2022) and Huang et al. (2024). The reference list of the
paper gives them in full. Third-party images and the Gardner et al. (2022) data are not included.
