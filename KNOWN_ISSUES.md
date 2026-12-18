# Known issues

Defects found in the code and records and not fixed, what cannot be rerun from this folder, and the output file of each figure script. No
equation, parameter, threshold, seed, order of random numbers or statistic was changed in preparing this folder. See README.md for what the
notebooks cover.

## What cannot be rerun from this folder

- Learning at paper size, and every test that starts from a learned connectivity (the learned weights `open_<tag>.pt`, about 1 GB each, are
  deposited only for the three networks of Figure 2, L15hex_s21, L15hex_s31 and L15bandR_s21, in the data deposit). The commands are in RECIPES.md.
- The pushed clouds of the 60 networks, the topology files of 15 of the band networks (`topo_L15bandR_s26` to `s40`, `sweep_band15_*`) and the
  intermediate files of the Table S4 chain. The finished `tableS4_topology_all.csv` is deposited. `analysis/table_s4/compile_tableS4.py` stops
  with a message because of the missing files; `make_tableS4_extended.py` needs two of its input files (`topo_sweep_mini.jsonl`,
  `travel_winding_L15hex.json`) that are not here.
- Producers of saved records that are not in this folder: `fig1_recipe_snap.json` (a snapshot of the first-set run s20hex_s13),
  `open_map_recipe_allseeds.npz` (the final states of every seed of the pattern map of Figure 1B), `micromap.json` (the periodic map read by
  `analysis/micromap_model.py`), `t2_fits.json` (read by `analysis/rivals/t2_pools.py`; the saved pools make it unnecessary), the saved image of
  Figure 3A and B (`fig3_AB.png`), and the lane records and code of the experiments with a different response asymmetry for each cell
  (`hetbeta/`, `betamap.py`, `hetbeta_patterns.py`).
- Figure S6E to S6I: panels b and c are read back from an image embedded in a saved PDF (`records/edge_fig_source/`), because the weights and
  snapshots of that run were not kept.
- The digitising of published figures (`analysis/digitise/`), which needs the publishers' PDFs (`ARTICLES_DIR`).
- The UMAP step of Figure 2B, which needs the second environment (`requirements-umap.txt`).
- The records of the rotation probe (`open_rotation_probe_*.json`) cannot be reproduced exactly. The probe draws its initial noise before it
  seeds the generator, and running it twice gives different records (about 0.01 degree in a 1,000-tau trial run, on Metal and on the CPU).
- Nothing was run on Linux, on CUDA or on a second machine. The checks ran on one Apple M-series Mac, on the CPU, also in a new environment
  installed from `requirements.txt` alone.

## Defects found, not fixed

- `experiments/open_rotation_probe.py`: see above. The initial noise (`torch.randn_like`) is drawn before `torch.manual_seed(5)`, so the
  starting states depend on the state of the generator at that point and not on the seed.
- `data/records/s20_analysis.json` has a key, `travel_from_line_median`, in each of its 20 lattice entries that `analysis/s20_analysis.py` does
  not write. Rerunning the script gives the same classes and counts. `L15_analysis.json` is reproduced exactly (`python
  analysis/s20_analysis.py --prefix L15`).
- `model/manifold.py`: `_validate_betti()` fails on its three-torus case (it returns (1, 0, 0, 0), not (1, 3, 3, 1)), with the original code as
  well as this copy, under ripser 0.6.14 and Python 3.14. The circle, the two-torus and the noise cases pass. The paper's analyses read rings and
  two-tori only; the cause was not examined.
- `analysis/validate_topology_open.py` seeds its generators with `hash(kind)`, which changes from one process to the next unless PYTHONHASHSEED
  is set, so its counts can differ from run to run. It takes more than 10 minutes with the default 10 draws.
- `analysis/push_remeasure.py` stores zeros as `v_paper` (the older whitened measure is not computed there) and sets `classes_settled` to
  None; the settled classes it computes are printed, not saved. The deposited records (`records/push_remeasure/`) were written by an earlier copy
  of the script that stored the older measure.
- `experiments/open_test.py`, `open_test_long.py` and `analysis/s20_analysis.py` keep the older push measure (`shift_test`, `push_ratio`),
  labelled as superseded by `analysis/push_remeasure.py`, whose speeds the paper reports.
- `analysis/micromap_model.py` reads `micromap.json`, whose producer is not here. `heys_forward.py` and `gu_forward.py` execute the functions of
  `micromap_model.py` by reading its source file, so renaming a function there breaks them.
- `analysis/ratemap_metrics.py` reads `ratemap_<tag>.npz` files whose producer is not here (`analyse_pushmapB.py`, which imports its
  functions, reads the `pushmapB_*.npz` records instead).
- `analysis/angular_structure.py` keeps `BASE_SEED = "angular_structure_2026-10-27"` as the key of its random numbers; it is a seed, and
  changing it would change the draws. The record of Figure S9C (`angular_structure_v2.json`) needs the environment variables given in RECIPES.md.
- `figures/fig1.py`: if `fig1_recipe_snap.json` is missing, panels A(ii) and A(iii) fall back to another snapshot but panel A(iv) then fails.
  No result is affected while the record is present.
- `figures/fig2.py`: the text "fraction of the 36" in the log of panel E is a fixed number, not computed from the number of cells.
- `figures/fig3_AB_draw.py` draws panels C to E of an earlier layout; only A and B (rows 0 to 734) correspond to the paper's saved image. C is
  Figure 2D, E is Figure 3C (drawn by `fig3_onset_panel.py`) and D is Figure S8E (drawn by `fig3_design.py D1`). Its rows 0 to 734 differ from
  the saved image in 1,360 pixels (0.1%). The saved image is the one in the paper.
- `figures/fig3.py check` compares the re-rendered onset page with rows 1409 onward of `records/fig3_AB.png`; it was not run.
- `figures/figS09b_angular.py` carries its own enlargement factor (`S = 1.89`) for the raster, and its fidelity check reads
  `angular_structure_panel_v2.png`; neither affects a result.
- `figures/tables_S1_S4.py`: the title cell of Table S1 says "generated by make_supp_tables_v7.py", a file that is not in this folder. It is
  left unchanged because the notebook compares the workbook with the paper's cell by cell; the title should be changed in the supplement and in
  the script together.
- The files `data/criteria/PRESPECIFIED_CRITERIA_*.md` refer to working notes that are not in this folder and use the older vocabulary. They
  are kept byte for byte because their hashes are quoted in the paper.
- `experiments/two_scale/q2s_run.py` writes to the folder given by `--out`, relative to the current directory, and
  `experiments/two_scale/q2s_timecourse.py` writes into `out/two_scale/`; other scripts write to `OUT_DIR`.
- A learning run that stops early leaves no record; `records/open_learn_stopped_runs.json` collects what the logs of two such runs show.

## Output file of each figure script, and how well it reproduces the supplement

Scripts keep the file stems of their earlier names; the log of each names every number drawn and its source file. Pixels that differ by more
than 8 grey levels between the redrawn figure and the page in the supplement:

| script | output | page of the supplement | result |
|---|---|---|---|
| `figS02_sampling.py` | `figS_methods.png` | S2 | identical |
| `figS03_criteria.py` | `figS9_v2.png` | S3 | identical |
| `figS04_direction_tuning.py` | `figSX4_v3.png` | S4 | identical |
| `figS06b_edge.py` with `LETTER_MAP="A=E,B=F,C=G,D=H,E=I"` | `figS6_v2.png` | S6 page 2 | identical |
| `figS06d_feedback.py` | `figS14_v3.png` | S6 page 4 | identical |
| `figS07b_irregular.py` | `figSQ.png` | S7 | rows 0 to 575 (panels A to C) identical; D to G are below the page |
| `figS09c_forward_rivals.py` | `figSX9b_v4.png` | S9 page 2 | identical |
| `figS01_model_terms.py` | `figS8_v2.png` | S1 | text only (12,730 pixels) |
| `figS05a_stability.py`; `figS05b_pinning.py` with `LETTER_MAP="A=E,B=F,C=G"` | `figS3_v2.png`, `figS4_v2.png` | S5 pages 1 and 2 | text only (6,526 and 6,576 pixels) |
| `figS06a_adaptation.py`; `figS06c_direction.py` with `LETTER_MAP="A=J,B=K,C=L,D=M"` | `figS5_v2.png`, `figS7_v2.png` | S6 pages 1 and 3 | text only (7,820 and 10,746 pixels) |
| `figS08a_ceiling.py` | `figS1_v2.png` | S8 page 1 | text only (2,659 pixels) |
| `figS08c_two_scale.py`, `figS09a_gu_heys.py`, `figS09b_angular.py` | | S8 page 2, S9 page 1 | write a figure; the paper's page is a stack or crop of several outputs, so there was nothing to compare directly |

The pages of the supplement were assembled by hand from such outputs; the letters of several pages were changed after the panels were drawn
(the `LETTER_MAP` mechanism in `figstyle.py`; RECIPES.md gives the maps). In the pages marked "text only" every plotted line, point, bar and
image is the same, and some numerals and labels are shifted by a fraction of a pixel. The cause of the shift was not traced; a difference in
how the text was laid out when the pages were drawn is likely.

## Words kept from the records

Run tags, JSON keys, class strings and the names of a few files keep the older words (`honeycomb`, `fatigue`, `travel`, `tilt`, `wired`),
because changing them would break the link with the saved records; the glossary in README.md gives the paper's words. Scripts also keep the
stems of their older output names, and `open3d_travel*.py`, `fb_travel_xcorr.py` and `travel_winding.py` their names.
