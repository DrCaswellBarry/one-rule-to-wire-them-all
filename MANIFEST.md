# Manifest

Every file of the repository, with what it is, what uses it, its size in bytes and its SHA-256. Written by `python tools/make_manifest.py`; 
the descriptions of code come from the first line of each file's docstring. Run `python tools/make_manifest.py` again after any change.

## Code, documents and tools

| file | what it is | used by | bytes | SHA-256 |
|---|---|---|---|---|
| `KNOWN_ISSUES.md` | known defects, output file names, what cannot be rerun |  | 9328 | `1487f79640eefe47d4a521b5b0c988e13934e6fc5980924abcd146a3a72ca36f` |
| `README.md` | what this folder is, how to check it, the panel to script to input table, the glossary |  | 19961 | `06f047f03792464d62018b7c2695e4ae5374d934037258301209712e42d0b3f3` |
| `RECIPES.md` | the command of each record and figure, with its arguments |  | 82683 | `ecebf512fcc247db0e58819889dd362c332d3f0ce930f9a0c4affe9ff66f6451` |
| `paths.py` | Where everything lives. | analyse_pushmapB.py, angular_structure.py, band_alignment.py, basin_morph.py, check_input_range.py, check_inputs.py, check_turnover_map.py, compile_tableS4.py, diag_run.py, digitise_gu2018_fig4g.py, digitise_gu2018_figS3j.py, digitise_gu2018_figS4jl.py, digitise_heys2014.py, drive_hd_batch.py, drive_pushmap_batch.py, fb_travel_xcorr.py, fig1.py, fig2.py, fig2_analysis.py, fig3.py, fig3_AB_draw.py, fig3_design.py, fig3_onset_panel.py, fig4.py, fig4_common.py, figS01_model_terms.py, figS02_sampling.py, figS03_criteria.py, figS04_direction_tuning.py, figS05a_stability.py, figS05b_pinning.py, figS06a_adaptation.py, figS06b_edge.py, figS06c_direction.py, figS06d_feedback.py, figS07b_irregular.py, figS08a_ceiling.py, figS08c_two_scale.py, figS09_canvas.py, figS09a_gu_heys.py, figS09b_angular.py, figS09c_forward_rivals.py, figscheme.py, figstyle.py, gu_forward.py, gu_module2_fit.py, heys_forward.py, make_manifest.py, make_tableS4_extended.py, measure_wavelengths.py, micromap_model.py, mobility_all.py, mobility_dir.py, nbcommon.py, open3d.py, open3d_basin.py, open3d_travel.py, open3d_travel_axis.py, open_band_speed.py, open_bands_time.py, open_basin.py, open_drive2d.py, open_edge_drag.py, open_imprint_scan.py, open_learn.py, open_learn_hebb.py, open_map_gpu.py, open_map_recipe.py, open_map_sigmoid.py, open_maps.py, open_patterns.py, open_phasemap.py, open_place.py, open_recipe_probe.py, open_ringmaps.py, open_rotation_probe.py, open_shift_sweep.py, open_standing.py, open_static_test.py, open_test.py, open_test_long.py, pattern_complexity_local.py, pattern_complexity_shuffle.py, push_remeasure.py, q2s_analysis.py, q2s_kernel.py, q2s_lib.py, q2s_run.py, q2s_tables.py, q2s_timecourse.py, q2s_triad.py, r1_fits.py, r2_boot_dog.py, r2_combined.py, r2_shared.py, r3_anatomy.py, ramp_panel.py, ramp_rates.py, ramp_snaps.py, ratemap_metrics.py, rivals_common.py, rivals_figcommon.py, rivals_sim.py, s20_analysis.py, settle_push.py, source_quotes.py, sweep_dir.py, t2_pools.py, t2_pools_dog.py, tables_S1_S4.py, topo_rescore.py, topology_robust.py, travel_winding.py, validate_topology_open.py | 3324 | `b1d11783cd8cef596b1e749daaf26596d17bf77a76ef4bef060000ef443f565e` |
| `requirements-umap.txt` | second environment (UMAP embeddings) |  | 278 | `44e42b2959057b030f4a58a25d610cf6b1bb62877e73b4a6b686c68496791127` |
| `requirements.txt` | main environment |  | 1040 | `43c7622b2fe04241a5bc0660af1319fdaf02f9f5cf5bdaadd64aa1131e8ef2ae` |
| `analysis/analyse_pushmapB.py` | Firing maps, gridness and gains of the push-driven runs of learned lattice networks (Figure 2E). | fig2.py, figS04_direction_tuning.py | 3467 | `7a601a453bf326328ba127934dc6267c34ed61704981c433df9915a7473772b0` |
| `analysis/angular_structure.py` | Two-fold against six-fold angular structure of phase similarity, with matched nulls (Figure S9A to S9C). | figS09b_angular.py | 88605 | `dd7604fd455fed0587e434a7b971f3969642c1a637d042af61dfa54ee896672a` |
| `analysis/basin_morph.py` | Spots, stripes and bond-orientational order in the final states of the 240-run ceiling test (Figure S8). | run as a command | 8075 | `88b330d735d9dfbb70550f85b1d359b72135ed1897530bb59f49c96ab8a35d0d` |
| `analysis/fb_travel_xcorr.py` | Direction of propagation of the lattice during learning with feedback, by unwhitened cross-correlation (Table S1; Fig... | run as a command | 4311 | `ae261850ff7dfca74f58317fcdd8212f1a5f4810da4dba1497dc101059907044` |
| `analysis/fig2_analysis.py` | Principal components, UMAP, Betti numbers and orientation of the clouds of pushed states (Figures 2B, 2C). | run as a command | 4881 | `b4c5b70a1f2c266fac028b01f37ae7e8386d467f413b99bb6207e32428f79eef` |
| `analysis/gu_forward.py` | Forward model of Gu et al. (2018) Figures 4G and S4J on the periodic phase map (Figures 4B to 4E, S9). | gu_module2_fit.py, rivals_common.py | 122318 | `3986c4541731cc88d737c13d635a4fb856de5c89c231fb703b4eb4f034aabdc1` |
| `analysis/gu_module2_fit.py` | Fit of the wavelength to Gu et al. (2018) Figure S3J, module 2, against module 1 (Figures 4B to 4E). | rivals_common.py | 73884 | `d49bc13c4bedfedc5398e30e25b470dedc41b0ff44ef6f0473d46a10b7e89194` |
| `analysis/heys_forward.py` | Forward model of Heys et al. (2014) Figure 4B and 4C on the periodic phase map (Figures 4B to 4E, S9). | gu_forward.py, rivals_common.py | 116327 | `bf198db419c31c2fd598801857160b4dea93dc27d9ebf8aea440a17422f98517` |
| `analysis/micromap_model.py` | Measurement model of the periodic phase map and the profile-shape test (Figure S9B). | run as a command | 60785 | `a1060986dbd59e10339f13f12ab7c7c28d781b4043b398b596c1ac6592399b3a` |
| `analysis/pattern_complexity_local.py` | Local wave count in windows of each final pattern (Figure S8). | run as a command | 3095 | `3f15631dcd450eacd17f270c9e53c0681252f6a96b97028eddee008790d1fc81` |
| `analysis/pattern_complexity_shuffle.py` | Local wave count with a shuffle-based significance threshold (Figure S8). | run as a command | 3860 | `b86db83ea502e0b3ba18d84a12480d10194df2d94cfda9843806e06dfe3b5257` |
| `analysis/push_remeasure.py` | Push test as reported: speed of the pattern of a learned connectivity under a displaced input (Table S1; Figures S3, ... | run as a command | 12826 | `a3816eddc6291ca2850f6e4542895eb9fd13c7e09118490e795e716c2948ffb7` |
| `analysis/ratemap_metrics.py` | Gridness, ellipticity and band score of simulated firing maps (Figure 2E). | analyse_pushmapB.py, fig2.py, figS04_direction_tuning.py | 4872 | `850908737bfd7ac37e7195857f27d4640cd6d4f30329a8956626e08c75f60c64` |
| `analysis/s20_analysis.py` | Outcome class of each learning run of the 20-seed sets, by the criteria fixed in advance (Table S1; Figure S3). | run as a command | 12092 | `8f6e353ac3109f32a7b997a9f97b694b6ad88ef66b40ce10902fd3770b04312e` |
| `analysis/topo_rescore.py` | Final topology of every sampled cloud at the standard setting (Figure 2D, Table S4). | run as a command | 2793 | `df5558fd7935f50ca59a24a2d4e1b834e06a921acd8ef10440ded9c998078879` |
| `analysis/topology_robust.py` | Betti numbers of a cloud of states with a shuffle-based significance threshold (Figure 2B to 2D). | fig2_analysis.py, fig2_learning_ring_torus.py, topo_rescore.py | 5520 | `a24ad66c4c47d502985dadd26e0e6891e65daa182d7977cfd9dc6ce564b809b3` |
| `analysis/travel_winding.py` | Winding of each wave of a propagating lattice within one plasticity window (Table S4). | run as a command | 4707 | `9f4fdbd8c367dac9e2ca49726b9f75889f2e5f639b66193f146186bb28181cec` |
| `analysis/validate_topology_open.py` | Validation of the topology read-out on synthetic rings, tori and bands. | run as a command | 4929 | `b96def98656d2dfe38d0532a7bb9c9affc62699f52ed0074bc13f675fd3a88ea` |
| `analysis/digitise/digitise_gu2018_fig4g.py` | Vector digitisation of Gu et al. (2018) Figure 4G (published data). | run as a command | 13906 | `9eaeb55999df554d81b046f40ccf1d2cb3177b9daeb10be6d4c05f0f3218347b` |
| `analysis/digitise/digitise_gu2018_figS3j.py` | Vector digitisation of Gu et al. (2018) Figure S3J, module 2 (published data). | run as a command | 21459 | `790cbe70a93be5f7f2d4bd00ac629ea20b861e0b0f9707b5ca221c2cb517c629` |
| `analysis/digitise/digitise_gu2018_figS4jl.py` | Vector digitisation of Gu et al. (2018) Figure S4J and S4L (published data). | run as a command | 15862 | `63bc41481becda322e50b53a8b252b5d6a57fdfbd952066a94e62f64959381cc` |
| `analysis/digitise/digitise_heys2014.py` | Digitisation of Heys et al. (2014) Figure 4B and 4C (published data). | run as a command | 37258 | `fc2528d9cc85c068f30e959d6b6ece589e953dcb0505c2b395a43e20c19172f5` |
| `analysis/digitise/source_quotes.py` | Short quotations that define the published statistics, with page references (provenance of the digitised data). | digitise_gu2018_fig4g.py, digitise_gu2018_figS3j.py, digitise_gu2018_figS4jl.py, digitise_heys2014.py | 10848 | `16a480a02effa781fe0a573467cb99adf0438e60c6b418f3cf6b27253c78813b` |
| `analysis/rivals/r1_fits.py` | Fits of rival accounts to the three published distance curves (Figures 4B to 4E). | run as a command | 9837 | `19491f4ae457734c6cfb34d63b4470f4224a61b95604bf245a02c5f24fd60eae` |
| `analysis/rivals/r2_boot_dog.py` | Parametric bootstrap: which accounts can the published curves tell apart (Figures 4B to 4E). | run as a command | 7796 | `233838db85e86d8e5d19a41be70b14fd5d1a615e7af138414ea1cc7f7bf612ff` |
| `analysis/rivals/r2_combined.py` | Combined evidence over the three published curves for or against the periodic map (Figures 4B to 4E). | run as a command | 3521 | `96ae8ebf17318846f9819d68a335d9c07b0ebe6bf3223ab6591372864306cf8e` |
| `analysis/rivals/r2_shared.py` | One length shared by the three published curves (Figures 4B to 4E). | run as a command | 2170 | `cf742fc71924ee05bb34937da7028287558a4fbd7c3f65cf33101ecf74a82d99` |
| `analysis/rivals/r3_anatomy.py` | Wavelength predicted from the reach of inhibition, against the fitted wavelengths (Figure 4). | run as a command | 5928 | `aed55eb5addba3dc4c0588cfdf503d3582246cb2c2ae5449c767a4af4aa1c79c` |
| `analysis/rivals/rivals_common.py` | Shared machinery for the rival accounts of the published curves. | rivals_figcommon.py, rivals_sim.py, t2_pools.py, t2_pools_dog.py | 15933 | `15676f3d048f8a09d1eecb9026665f712405899d7551fdaaf8556ef8304d9de3` |
| `analysis/rivals/rivals_figcommon.py` | Output helpers for the scripts of the rival accounts. | fig4.py, fig4_common.py, figS09c_forward_rivals.py, r1_fits.py, r2_boot_dog.py, r2_combined.py, r2_shared.py, r3_anatomy.py | 1744 | `ee61b8ecaaa61055e3dfba2d197c134e19ca6df3092c56a4e5da076a1c777be9` |
| `analysis/rivals/rivals_sim.py` | Simulation of data sets of each published design under each account. | t2_pools.py, t2_pools_dog.py | 12315 | `e12e6532a917a479873dd9b750840d257b104cad5de0afa639a8553ff856f8aa` |
| `analysis/rivals/t2_pools.py` | Simulated data sets for the parametric bootstrap under the first four accounts. | run as a command | 1984 | `76055cde521f937a6853dd513869f236a8b10b054acf00ad230d6586d8d48668` |
| `analysis/rivals/t2_pools_dog.py` | Simulated data sets for the parametric bootstrap under the dog account. | run as a command | 1686 | `d150c3bc7125ab9c4905d30c44c6c32168673b64eadf20e7ccad4a621951b726` |
| `analysis/table_s4/compile_tableS4.py` | Table S4 and the grid of Figure 2D with every learned network. | run as a command | 10015 | `4e16d9597af9570e372b864f5ffeddbe674754f666f73542a435cda4ccc7c27d` |
| `analysis/table_s4/make_tableS4_extended.py` | Table S4 extended by the further lattice networks (seeds 41 to 60). | run as a command | 12343 | `a03e9d2819cb0879af5102be49d935f0e5f276d33e4f37ab5dab466e937d3084` |
| `analysis/table_s4/mobility_all.py` | Two-axis mobility from the saved push clouds of a folder (Table S4). | run as a command | 1986 | `3781721ec4a4eaa80c64d0671d7321c3577ff8f1c9b4de335ccaa626c443c383` |
| `analysis/table_s4/mobility_dir.py` | Two-axis mobility from saved push clouds, files given on the command line (Table S4). | run as a command | 1930 | `500acb804462d64f79d11637aca98e62a41aba0fca5043cdce96d6d8898eb529` |
| `analysis/table_s4/sweep_dir.py` | Varied analysis settings of Table S4 for any set of push clouds. | run as a command | 3945 | `0d9353257c5c4cc5d46820fa4c7b46ec62c01a3e17f07ad61869ef408c68fa69` |
| `analysis/two_scale/q2s_analysis.py` | Wave counts per window on two rings, for patterns with one or two length scales (Figure S8F to S8L). | q2s_run.py, q2s_timecourse.py, q2s_triad.py | 14148 | `9bf18ded4bd631bc4d3183c56e9428ec07b06fac8df78b83840b7aceff3b08cd` |
| `analysis/two_scale/q2s_tables.py` | Compact tables from the summary of a two-length-scale run (Figure S8F to S8L). | run as a command | 2070 | `eb3f5eef1922df3bf0c03e287ba9dfbde61361357cf8473184726f2752d93016` |
| `expected/Figure1.png` | the paper's figure or table, for comparison | notebooks | 869011 | `03b15c6278c0fd5e1758f92991dd35dc28f9ded1fb01107c2a4aedc86d04d307` |
| `expected/Figure2.png` | the paper's figure or table, for comparison | notebooks | 745420 | `9efe555f6056c0749dff0f06767461fb4d25b3caf4c32539d59d8558956d50dc` |
| `expected/Figure3.png` | the paper's figure or table, for comparison | notebooks | 557300 | `8b6a7beb399427249c76f8b562b656d2f629cba3dec7f9e533414abf5c2842de` |
| `expected/Figure4.png` | the paper's figure or table, for comparison | notebooks | 466366 | `efc82b84ac225bcae4ad91505ac4e6e36968cf039c8ccede661b68f419c885f0` |
| `expected/Tables S1 and S4.xlsx` | the paper's figure or table, for comparison | notebooks | 31672 | `32f2830e8dda1cddf90ecf652632a5035c50af988d9e6ed03dafbdfef1b43a8e` |
| `expected/run_all_summary.json` | the paper's figure or table, for comparison | notebooks | 411 | `e927abe3bce7546eb995619ffbfd53dbf4db556385b0a0de37ee777353cdffd7` |
| `expected/run_all_summary_as_notebooks.json` | the paper's figure or table, for comparison | notebooks | 411 | `76ae015a222870fbcb0e93f06a46cdfe2b6ad413bfe4a1a14c3a5480e946d5e9` |
| `experiments/band_alignment.py` | band_alignment.py: do propagating bands on the open disc turn until their stripes lie along the direction of propagat... | run as a command | 3129 | `a3fcc731082022423105806506743aa7833a351ee095417f3d2b3121e1fe1ba9` |
| `experiments/check_input_range.py` | check_input_range.py: does the recurrent input of a propagating hexagonal lattice stay above the turnover of the resp... | run as a command | 2175 | `d2c24e7804d0d531fb857cf6a7a73243e14bf4cbd20da4bfe66499a91cf4bf56` |
| `experiments/check_turnover_map.py` | check_turnover_map.py: how many units of the pattern map (Figure 1B) receive an input past the turnover of the response. | run as a command | 2293 | `bb148794b344f34c79be8bbbd7e4bee84367fe991d31f5013907543931038b3e` |
| `experiments/diag_run.py` | diag_run.py: one page of diagnostics for a learning run of the open sheet, to see why its learned connectivity is or ... | run as a command | 7381 | `bf307874874ebb6bbb7472ab254b0db8b1513fe8bb4aac72c7891e7277d42f3b` |
| `experiments/drive_hd_batch.py` | drive_hd_batch.py: head direction firing of a ring learned from bands, driven by a simulated head turning. | run as a command | 7949 | `35c005bdaba13f8523fdf8489d1557f45db5add97194f9c99b22387407299846` |
| `experiments/drive_pushmap_batch.py` | drive_pushmap_batch.py: push-driven firing maps for one learned network, 16 paths at once. | run as a command | 9434 | `43926c13a25986ec32f2c73fe7c0cbfa44aa02f7d4b5258b17864cd80ede00a0` |
| `experiments/measure_wavelengths.py` | measure_wavelengths.py: the realised wavelength of the patterns in Figure 1C. | run as a command | 1891 | `981996577462a31cb6fcfb8dc0924003b0cdacab9e2f9d29bc3c81209eecc7ad` |
| `experiments/open3d_basin.py` | open3d_basin.py: the ceiling of the sheet in three dimensions. Which patterns does an open volume end in, whatever it... | run as a command | 8486 | `7da7cb957b46d73175c160c6d8e6948cd44cdc2c6bdec1f6d25a47787b7a6b2d` |
| `experiments/open3d_travel.py` | open3d_travel.py: does the open volume sustain a propagating three-dimensional lattice, without plasticity? | open3d_travel_axis.py | 30205 | `e42a49216f0db89db6ad768983acda39018e4dfa771f2ecaa524f4ef3502b6a2` |
| `experiments/open3d_travel_axis.py` | open3d_travel_axis.py: the three-dimensional volume of open3d_travel.py with the directional bias along a symmetry ax... | run as a command | 2128 | `abe9346eab02b8fe88813a58d149f1d1d111c19853cab7dd4d20ebf82d47a8ae` |
| `experiments/open_band_speed.py` | open_band_speed.py: do bands propagate across their stripes, and how fast? | run as a command | 5371 | `79ae42a259d04de694049ca0d916546a3e79d828c987c58fae739759fdf5e875` |
| `experiments/open_bands_time.py` | open_bands_time.py: do bands straighten on the open sheet, and is it propagation that straightens them? | run as a command | 3670 | `dc3481a476f9d3c0c1c3792991709a6b5c44dbc45c2adf7e124c90f8d0cf3372` |
| `experiments/open_basin.py` | open_basin.py: the ceiling of the sheet. Whatever the sheet starts from, does it end as bands or a hexagonal lattice? | run as a command | 5453 | `f37de0ed20e2134cc3e3be06fa37163432857d16da87fed75008a60dd375b403` |
| `experiments/open_drive2d.py` | open_drive2d.py: can an input move the learned network's pattern over the whole phase torus, as self-motion would mov... | run as a command | 9779 | `f888b1f021065b12d8a56da3fc0b05aeffcf70948f896b232df2a7114cf8970f` |
| `experiments/open_edge_drag.py` | open_edge_drag.py: how much does the edge of an open sheet pin a hexagonal lattice? | run as a command | 6446 | `d38108261e295fbf2b4eb2d71c7dd99c89d3d65142dc638e9daa7af0eeaf5e9c` |
| `experiments/open_imprint_scan.py` | open_imprint_scan.py: how much position-specific structure can a learned connectivity carry and still hold a movable ... | run as a command | 6521 | `fdac181e521148edd194d616b0fd89af6d973b751b87b7e7bb504274ccbcd040` |
| `experiments/open_learn.py` | open_learn.py: online Hebbian learning on the open sheet (opensheet.py; no periodic boundary). | run as a command | 15733 | `018907f3906712055364ecb3a06f586554c17ae0a8a411b1ce58698a92de6baa` |
| `experiments/open_learn_hebb.py` | open_learn_hebb.py: online learning on the open sheet with the covariance rule or with a plain Hebbian rule (--rule). | run as a command | 17213 | `a13cb98b4684704018117f88277308898157ac874bf5c7d4fb034b5ae1f36cb8` |
| `experiments/open_map_gpu.py` | open_map_gpu.py: pattern formation on the open sheet, batched over seeds on the GPU (opensheet.Sheet; open_patterns.c... | fig1_turing_patterns.py, fig3_ceiling.py, open_map_recipe.py, ramp_rates.py | 9477 | `f355357e0760583dd6876a622a5afe77e12fb34bfbca3488787e7c803f3ae701` |
| `experiments/open_map_recipe.py` | open_map_recipe.py: the pattern map of Figure 1B run with the full single-recipe dynamics, adaptation and the directi... | run as a command | 3229 | `8bd85d45e00bc4cb3bd00681a361b6b9ab0328f0f410526003672b21deadf1eb` |
| `experiments/open_map_sigmoid.py` | open_map_sigmoid.py: the pattern map of Figure 1B with an ordinary sigmoid in place of tanh(g c + beta c^2). | run as a command | 5068 | `a1baa44b9b3ad98efbce108bf6cf86d5d9c3a28a163fb90980eda39559ccffb5` |
| `experiments/open_maps.py` | open_maps.py: what would each cell's firing map look like, near the sheet's edge and in its middle, if the sheet's pa... | run as a command | 11503 | `8b05875afb39398a7e4fcf1ce35fed45f15c98e54b672539be95ab492098d42e` |
| `experiments/open_patterns.py` | open_patterns.py: pattern formation on the open sheet (no periodic boundary), on the CPU (numpy), and the pattern cla... | fig1_turing_patterns.py, fig3_ceiling.py, open_band_speed.py, open_bands_time.py, open_map_gpu.py, open_map_recipe.py, open_map_sigmoid.py, open_recipe_probe.py, ramp_panel.py | 8288 | `b93165b018dd075451fadf9837ec2e332a25e5aba7f31e1e38c1aafe85c0d12c` |
| `experiments/open_phasemap.py` | open_phasemap.py: the periodic map of grid phase across the tissue, from an open-sheet learned torus. | run as a command | 4580 | `0295646ef36899b008d84312fffffdc32d306f19fbfbbdf91ca1cf34679c430f` |
| `experiments/open_place.py` | open_place.py: is the learned attractor stable where it is put? | run as a command | 10645 | `029bee046c0cdeddc8280d8db07dab58d5e1d56b13265a6dd554acca7468829c` |
| `experiments/open_recipe_probe.py` | open_recipe_probe.py: does one recipe serve both attractors? | run as a command | 6902 | `f26ac776656df3bdbcfbf0bb45dd3463ba5eb4c194f6fd138391af7644db88b9` |
| `experiments/open_ringmaps.py` | open_ringmaps.py: the anatomical map of phase across the tissue for a learned ring (bands). | run as a command | 46857 | `ecf8d3c6f74380fa2c391c04b72c6059eb1e1a5b87c50404270f0c19ed916685` |
| `experiments/open_rotation_probe.py` | open_rotation_probe.py: does a propagating hexagonal lattice on an open sheet turn its lines towards its direction of... | run as a command | 5638 | `09c90cc8c536c65289d2757ecf0e00adc8b31770275b251faddec1c6fbb1f582` |
| `experiments/open_shift_sweep.py` | open_shift_sweep.py: how strong must a velocity-like push be to move a learned attractor? | run as a command | 4973 | `281b88385f89b4f6fdf6ff1cbeddd05c75d32e029b40e20b6fd457461c16a615` |
| `experiments/open_standing.py` | open_standing.py: does the sheet's edge make part of the propagating pattern stand still? | run as a command | 6927 | `1ad7e1ef3999db9f85da70481eadf9842e734a2645133ea414eb05f74bb4c335` |
| `experiments/open_static_test.py` | open_static_test.py: a pattern that stands still is learned at one point; several such patterns are learned at severa... | run as a command | 5523 | `dc34f77b7ffed8adf24091d5f8a5c9d5cacf0f358645896136b0f0454e4ad074` |
| `experiments/open_test.py` | open_test.py: test a connectivity learned on the open sheet (open_learn.py) as an attractor, on the same open sheet. | run as a command | 15511 | `71f32b787991ee91172e84f44a5477b695dd2e38b33c97dab7464b02ede31083` |
| `experiments/open_test_long.py` | open_test_long.py: open_test.py with a settling time that can be changed (--settle), for the divisive-normalisation c... | run as a command | 14627 | `4ae179145798ae58ce71662033b7c687df0604a972720ff93f3d6ea5e5f4e357` |
| `experiments/ramp_panel.py` | ramp_panel.py: the data for the onset panel of Figure 3C. | run as a command | 3581 | `aed977a0cae3d6f908a658fc2de0a87c1fb66431fbda0ace5eee630d86884337` |
| `experiments/ramp_rates.py` | ramp_rates.py: why the pattern of Figure 3C appears at a loop gain of about 1.04 rather than at the linear threshold ... | run as a command | 2311 | `b4fbae062d98dd473bb4c7e9ec06527c6fd24cc367e229781bed878bebe2bc29` |
| `experiments/ramp_snaps.py` | ramp_snaps.py: the snapshots of the onset ramps in Figure 3C (right). | run as a command | 2790 | `88d338ba9f5e69f62f32588a7f6fd08eda1ab9a6b51a7fb2a8819e873be9c033` |
| `experiments/settle_push.py` | settle_push.py: the states a learned network visits when settled from random starts and then pushed across the sheet ... | run as a command | 10112 | `43a80714a8165f5ea6310c7e9f32b88643ccc4f8807e7768b2d2bb2d9f3a1959` |
| `experiments/two_scale/q2s_kernel.py` | q2s_kernel.py: the couplings of the two-length-scale test of the quasipattern ceiling. | figS08c_two_scale.py, q2s_run.py | 8744 | `3dff9c0ed75ab837512e0520031ac9ced79bbebb374a19eb12112679167e386b` |
| `experiments/two_scale/q2s_lib.py` | q2s_lib.py: the sheet of the two-length-scale test, a batched integrator and the start fields. | q2s_run.py | 11531 | `f501f0f9418042ec65be708608825e34da0815480351db7405ecdc598e4d272f` |
| `experiments/two_scale/q2s_run.py` | q2s_run.py: batch runner of the two-length-scale quasipattern test. | run as a command | 9150 | `006b7de6b3d5a1ebb9944016bbf413e4a31dd549a709e6c691eae7bf101f6045` |
| `experiments/two_scale/q2s_timecourse.py` | q2s_timecourse.py: window wave counts and global-spectrum peak counts at every stored snapshot time (and the final) f... | run as a command | 2585 | `2f45f167fc0b38e518f0b1acd64d7bdba88cc157decf2f8e1105833f3cbced5a` |
| `experiments/two_scale/q2s_triad.py` | q2s_triad.py: phase locking between the two rings of a (quasi)pattern. For each ring-2 spectral peak K (strong, on ri... | q2s_run.py | 5770 | `59fa0925665b99977d7bfabfe02b70e6a1eb88726fdae0b7ab59be60d4933494` |
| `figures/fig1.py` | Figure 1: an open cortical sheet forms bands or a hexagonal lattice, set by its loop gain and response asymmetry. | run as a command | 16629 | `a5000fb34485d74552446dd9e7c51d168bcba59fe9b2458f6831c86f653ae49f` |
| `figures/fig2.py` | Figure 2: the learned connectivity, driven by a push, gives a ring or a torus whose cells fire like head direction an... | run as a command | 19188 | `157a08f781b8aea0043836720a6e97a28d0fe0f34653a669c31fe78d7e9fad1a` |
| `figures/fig3.py` | Figure 3: panels A and B (a saved image) joined to panel C (the onset of the pattern), redrawn from the saved ramp re... | run as a command | 3693 | `cd305683996740110b889fe7cfc3793da0e14e87b94fbee63351228e874c603a` |
| `figures/fig3_AB_draw.py` | Redraws Figure 3A and 3B, with the other panels of the same page, from the saved records. | run as a command | 22890 | `66cd79c296f44551a53e730ebf2babf57996658d1fde9662919c7d3cb1190ade` |
| `figures/fig3_design.py` | Panels of Figure 3 and Figure S8E: the three-dimensional test, and the loaders and house style of the onset panel. | compile_tableS4.py, fig3.py, fig3_onset_panel.py | 19551 | `2847d2451bdd14b649299d99e39e22fd23bb9bddafda823456111829f4848b37` |
| `figures/fig3_onset_panel.py` | The onset panel of Figure 3 (panel C of the paper): the amplitude of the pattern against loop gain, ramped up and dow... | fig3.py | 5527 | `c4aca90b61e984d7a807bde028c604db4a157dc26c37ac26acda4a8b1d840929` |
| `figures/fig4.py` | Figure 4: the predicted map of grid phase against published mouse entorhinal data. | run as a command | 19932 | `128790f1e9a338ddb62429e2367e913bdc8da8e964ba27885cada597b8c3a113` |
| `figures/fig4_common.py` | Shared code of Figure 4 and Figure S9 (page 2): the pooled curve, the shaded windows and the three fit panels. | fig4.py | 10831 | `ca8fc1187dbd7080ee2abc5f17777b28a42c846193541ff252415e8b78277873` |
| `figures/figS01_model_terms.py` | Figure S1: what each term of the model does, and the same patterns from an ordinary sigmoid. | run as a command | 11743 | `a8a9a150c573048ec751957f2f13629272369ed755000289457b515d4fb94d03` |
| `figures/figS02_sampling.py` | Figure S2: which way of driving activity around the manifold samples each attractor fairly. | run as a command | 4541 | `d9c66c1be0c086b49b33f3acf3fc685875100dfa57f78884944a6c7185c76233` |
| `figures/figS03_criteria.py` | Figure S3: the tests of the learned connectivity under the criteria fixed in advance. | run as a command | 12547 | `32b6789e847471d0fba37bdeeb10f16246a4caafb903d638af3ce1cc914a9f81` |
| `figures/figS04_direction_tuning.py` | Figure S4: why cells of a ring of lattices are tuned to running direction. | run as a command | 24787 | `0d685f85070afa53765615ef5d8b285d060bce01877ce4ab8584f55545139f8c` |
| `figures/figS05a_stability.py` | Figure S5, page 1: the learned attractors hold activity where it is placed. | run as a command | 12591 | `b249ad6845bf5cfe2e0f657b28fd1d82de7cbb32d64598655cf6b6609348681a` |
| `figures/figS05b_pinning.py` | Figure S5, page 2: a learned lattice is weakly pinned at rest, and the pinning comes mainly from the rim. | run as a command | 10645 | `355b03eb8521fe22041b13b804e66ea44bad1167f10100aa265940790d56e2c8` |
| `figures/figS06a_adaptation.py` | Figure S6, page 1 (panels A to D): adaptation turns a propagating lattice, and the directional bias alone does not. | run as a command | 11115 | `0e88ed5505e09072de29fde7734a0fef7e57d6da2ac64702ddc5a6ed9b557b34` |
| `figures/figS06b_edge.py` | Figure S6, page 2: a sharp edge holds the rows of a lattice in place and the rule learns them; an edge that fades doe... | run as a command | 17706 | `10fb8e84a42e67a32cf5f5e0a2b965a64c9e0867025df1c212f28d4cf3496667` |
| `figures/figS06c_direction.py` | Figure S6, page 3: wave directions as variable as those of retinal waves. | run as a command | 8460 | `71beb2edee6fc90422ecbb3b8821ee215047804b41161017bcb07959c3345793` |
| `figures/figS06d_feedback.py` | Figure S6, page 4 (panels N and O): the feedback test, with the direction of propagation measured by the unwhitened c... | run as a command | 4251 | `e42f3ee31716f958bd18b00665a14609f7a301da2f7862608df012915e5d1da1` |
| `figures/figS07b_irregular.py` | Figure S7: robustness to irregular cell positions (A to C) and to cells that differ in response asymmetry beta (D to G). | run as a command | 26625 | `ec1579aceed2fd78a0b99c1d546bffb22f0a8fe5362a3582ef6f91296cdea42e` |
| `figures/figS08a_ceiling.py` | Figure S8, panels A to D: whatever it starts from, the open sheet ends as bands or a lattice, never squares or a quas... | run as a command | 10849 | `2de8611be845cb2adeef3e57c8632ac8e4155b7ddc47c9efa7ae21880ceb4de0` |
| `figures/figS08c_two_scale.py` | Figure S8, panels F to L: a coupling with two preferred wavelengths and the loophole in "a sheet learns at most a tor... | run as a command | 10395 | `d9784aa4696c27a29d406c3e9d77a5b6d64026360edd571751009a0e2e279904` |
| `figures/figS09_canvas.py` | Canvas and helpers for the page-size drawing of Figure S9A and S9B (supplement page S9). | run as a command | 5294 | `1fc4a31d73c541b400311da9e07440b4b0a1c3938b9e2481585116e12bd3124d` |
| `figures/figS09a_gu_heys.py` | Figure S9, panels A and B: two checks on reading a developmental wavelength from published maps. | run as a command | 6934 | `9586715df3d50c71eeee869d75b756ec58a6d3de8c5cd0c2a4896b1e21d0d3d7` |
| `figures/figS09b_angular.py` | Figure S9, panel C: the angular structure of phase similarity would distinguish a banded map from a lattice. | run as a command | 12735 | `ace36c105f1c7c917a57ddbee94b4e915106ade5733053f0d8a9e20937999780` |
| `figures/figS09c_forward_rivals.py` | Figure S9, page 2 (panels D to F): each published curve with its best periodic and best non-periodic fit through the ... | run as a command | 14175 | `224b6536a297685b1b83e61deb26aa9969a463746540f97a72cc44f9eb6d2b7a` |
| `figures/figscheme.py` | The text scheme of the figures as numbers, and a check that a finished matplotlib figure obeys it. | fig2.py, fig4.py, figS01_model_terms.py, figS03_criteria.py, figS04_direction_tuning.py, figS05a_stability.py, figS05b_pinning.py, figS06a_adaptation.py, figS06b_edge.py, figS06c_direction.py, figS06d_feedback.py, figS07b_irregular.py, figS08a_ceiling.py, figS09a_gu_heys.py, figS09b_angular.py, figS09c_forward_rivals.py | 6484 | `89fc8b05317de876c583be0fef5ee48a3db003643c5d66161afafb58b2349282` |
| `figures/figstyle.py` | Shared style, palette, statistics and helpers for the figure scripts. | angular_structure.py, fig1.py, fig2.py, fig3_AB_draw.py, fig3_design.py, fig4.py, fig4_common.py, figS01_model_terms.py, figS02_sampling.py, figS03_criteria.py, figS04_direction_tuning.py, figS05a_stability.py, figS05b_pinning.py, figS06a_adaptation.py, figS06b_edge.py, figS06c_direction.py, figS06d_feedback.py, figS07b_irregular.py, figS08a_ceiling.py, figS08c_two_scale.py, figS09_canvas.py, figS09b_angular.py, figS09c_forward_rivals.py | 12647 | `eb9417bbce21d0962e96ef767928e9ba21a0b17a1269663ca5f8cda34e99032a` |
| `figures/tables_S1_S4.py` | Tables S1 and S4 of the paper as one spreadsheet (two sheets), built from the saved run records. | run as a command | 12670 | `e4f0a08d3393d93e9fe19ec84c2ce0ee024e62de5671485ecdfa27ed5b9d03e7` |
| `model/hebb_rules.py` | hebb_rules.py: the two plain Hebbian rules of the normalisation controls, as drop-in replacements for opensheet.local... | open_learn_hebb.py | 3230 | `845289356183c7dddfb2b9f41c165ffdd7b3a9e7d842ccedf4dc74252d0e00aa` |
| `model/manifold.py` | manifold.py: the topology read-out applied to the settled states of a learned network. | open3d.py, open_drive2d.py, open_place.py, open_test.py, open_test_long.py, validate_topology_open.py | 6336 | `614981a72109e5d8967fa406da7f4f1b88b861e966fd46025ca666a04ab9f73e` |
| `model/open3d.py` | open3d.py: learning on an open three-dimensional sheet, and the rank and the test of the learned average connectivity. | run as a command | 14743 | `c3406847c57259747d4c429eaac0a01040e9622a665f08b9c766cd98fe5a44d3` |
| `model/opensheet.py` | opensheet.py: the developing sheet of cells with open edges, run on the GPU (PyTorch, Apple Metal) or the CPU. | band_alignment.py, check_input_range.py, diag_run.py, drive_hd_batch.py, drive_pushmap_batch.py, fb_travel_xcorr.py, fig1_turing_patterns.py, fig3_ceiling.py, figS03_criteria.py, figS06b_edge.py, hebb_rules.py, open_band_speed.py, open_bands_time.py, open_basin.py, open_drive2d.py, open_edge_drag.py, open_imprint_scan.py, open_learn.py, open_learn_hebb.py, open_map_gpu.py, open_map_recipe.py, open_map_sigmoid.py, open_maps.py, open_phasemap.py, open_place.py, open_recipe_probe.py, open_ringmaps.py, open_rotation_probe.py, open_shift_sweep.py, open_standing.py, open_static_test.py, open_test.py, open_test_long.py, push_remeasure.py, q2s_lib.py, ramp_panel.py, ramp_snaps.py, settle_push.py | 20868 | `dc96f037d71284c524feda5e9d1d9961377909b277d8792b22d47b736288b0b2` |
| `model/sheet_kernel.py` | sheet_kernel.py: the coupling kernel K of the sheet, a difference of Gaussians (a 'Mexican hat'). | figS08c_two_scale.py, opensheet.py, q2s_run.py | 1765 | `1d87a1b1ed1a76b47688787b4694ff6c0c2e05f4c0e7ad2a2ab93ed0ed6ea4e4` |
| `notebooks/fig1_turing_patterns.py` | notebook | run as a command or opened as a notebook | 6567 | `512149fb7bc4c9aa13bb863f3313ecbb702d56da7dfa5cc60563f0057d7df1ba` |
| `notebooks/fig2_learning_ring_torus.py` | notebook | run as a command or opened as a notebook | 9325 | `f9a63bd4191b89622ace7833d0f89f7419f3c6ea4042f38f55ac037bd975d06c` |
| `notebooks/fig3_ceiling.py` | notebook | run as a command or opened as a notebook | 6530 | `c2e0b58bf578c37c1c373606ddaf885e12e5c811db6822c104fababc4f071f41` |
| `notebooks/fig4_phase_map.py` | notebook | run as a command or opened as a notebook | 7581 | `ed9226a4044a51d08125336a286c9b4bdf959c3be9531876885055b8325dc5ef` |
| `notebooks/nbcommon.py` | Shared helpers for the notebooks. | fig1_turing_patterns.py, fig2_learning_ring_torus.py, fig3_ceiling.py, fig4_phase_map.py, networks_and_tables.py | 8866 | `fecc01da8a652e32cb6d43069b7d53ce8494b5feb91298955fe4b93fa9c4b023` |
| `notebooks/networks_and_tables.py` | notebook | run as a command or opened as a notebook | 6678 | `60b62fb06593df8a2a74ba21ad3b0f94c0ff79d728a34c28ef99079825993d2e` |
| `notebooks/run_all.py` | Run every notebook top to bottom in QUICK mode, report pass or fail and the runtime, and write the figures to out/not... | run as a command | 3648 | `b7462bdf6b816ed3782e9a5737a3c2a461317f6f931dd1b5c247538cee37ad20` |
| `tools/check_inputs.py` | Check that every input file read by a figure, table or notebook is present (the completeness check of the data in `da... | run as a command | 2276 | `67496f0f0bc522656a6fa30ae3ca5c0ec668cd1b39a19802305b8aeecc6785d8` |
| `tools/input_map.json` | inputs read by each figure, table and notebook |  | 76487 | `f71f069d576f838135eab1e7ddf0bf586d8af31ce761ebc346773d8e97597aa6` |
| `tools/make_manifest.py` | Write MANIFEST.md, a table of every file in the repository with what it is, what uses it, its size and its SHA-256. | run as a command | 11364 | `86cd8e7808f93e7d38e54714fdcf39fa58262bcdb6c99ffa33f4d2b914fa3f5e` |
| `tools/stripped_json.txt` | records whose private paths were removed |  | 12350 | `ae784bd7b42fb9a81d4ff70d1f3e1b1481b9f2271a102cbca08480ae95aa2983` |

## Data in this folder (`data/`)

| file | what it is | read by | bytes | SHA-256 |
|---|---|---|---|---|
| `data/criteria/PRESPECIFIED_CRITERIA_L15.md` | classification criteria of the confirmatory set, written before any run started (kept as written, in the vocabulary of the time) | listed in RECIPES.md | 2041 | `91aae24fb86a9d68403b4a07b876d03fe25a293c1b2da5250ae5e5a24cd0ef9a` |
| `data/criteria/PRESPECIFIED_CRITERIA_L15.sha256` | SHA-256 hash of the criteria file | listed in RECIPES.md | 95 | `cdec8669889c1f50df8b83be81ac419ad46b42d7d0b8676e1ade532ea3c15512` |
| `data/criteria/PRESPECIFIED_CRITERIA_s20.md` | classification criteria of the first set of 20 seeds, written before any test result was read (kept as written, in the vocabulary of the time) | listed in RECIPES.md | 2046 | `fa15bb62bd75b0b5da36eee7debb7a73851812ec6255d537ef9621de343e9166` |
| `data/criteria/PRESPECIFIED_CRITERIA_s20.sha256` | SHA-256 hash of the criteria file | listed in RECIPES.md | 95 | `27e1959b6f2e15b249615db6502f1df7c32b600543b962e39edae6cf628be0e4` |
| `data/published/gu2018_fig4g.csv` | values read off a published figure | fig4, figS09c, notebook fig4 | 900 | `febe64068180e5d6dfec912c949063789fe3d206ef756e63f4d5aac37d6abe97` |
| `data/published/gu2018_fig4g_provenance.json` | provenance of the values read off a published figure (private paths removed) | listed in RECIPES.md | 11159 | `569b7c9d45e3498f2288701067fbf24140ef63ae89e0da834a1fb80b21c1b926` |
| `data/published/gu2018_figS3j.csv` | values read off a published figure | figS09c | 735 | `9be8ca5ae0a858e8d75761f9189bc42f3f84fea889fb9c07a509cef521c2d443` |
| `data/published/gu2018_figS3j_provenance.json` | provenance of the values read off a published figure (private paths removed) | listed in RECIPES.md | 11739 | `9ad0d17e06f4fc5423326bcfecfb630243743ddb37f463425fe3cbb28f2eefb8` |
| `data/published/gu2018_figS4j.csv` | values read off a published figure | fig4, figS09a, figS09c, notebook fig4 | 874 | `029ebdadc14925d8d01d6b5f696fb8362df806719ddef359ea38d168013383d5` |
| `data/published/gu2018_figS4j_provenance.json` | provenance of the values read off a published figure (private paths removed) | listed in RECIPES.md | 5917 | `242db7786a96e3c22fef88d9bcf6ea89d9dcde76a2ca00ff979fd0427f40054b` |
| `data/published/gu2018_figS4l.csv` | values read off a published figure | fig4, figS09c, notebook fig4 | 17183 | `88c83eac479bc842cab5c24aaa197622862a677171516cf82489f1d7f7793793` |
| `data/published/gu2018_figS4l_provenance.json` | provenance of the values read off a published figure (private paths removed) | listed in RECIPES.md | 3932 | `495247dd66c63f78a874bdd54d267637915a45162901cc2057ce6c2c67a336a9` |
| `data/published/heys2014_fig4b.csv` | values read off a published figure | figS09c | 34060 | `a61810e186f5b57af89b1d78e183e13d6ed56807bef9a7d2319b031ad5eb6112` |
| `data/published/heys2014_fig4b_provenance.json` | provenance of the values read off a published figure (private paths removed) | listed in RECIPES.md | 14137 | `1d8859486b6b594a47f00f5bb9e0b799120338d9da9239772da873f494d16d10` |
| `data/published/heys2014_fig4c.csv` | values read off a published figure | listed in RECIPES.md | 738 | `6ec68f48bc4cb8de1c5b21ccfc90f407eb2ac6ea6ad3eaf875e22aaf0e5b0308` |
| `data/published/heys2014_fig4c_provenance.json` | provenance of the values read off a published figure (private paths removed) | listed in RECIPES.md | 10033 | `5a79fce6a0ede61b6c304f751ffd393a5dbb74654b69dacfad70a5c8b495472a` |
| `data/records/L15_analysis.json` | classification of the runs by the fixed criteria | figS03, figS07b | 23503 | `06c82e22a028d56aa3aae595882e71127feb0aa0ec991923fafaf019a4d97a8f` |
| `data/records/L30_screen_analysis.json` | classification of the runs by the fixed criteria | listed in RECIPES.md | 6711 | `8db44d8d5186c39410c1a77b9ca8b34fdfc7a944b97d34825e1c6a022986bd22` |
| `data/records/L60_screen_analysis.json` | classification of the runs by the fixed criteria | listed in RECIPES.md | 8565 | `508655ec48dde22c733a6087974a891fe29e320ffeebed19f9fe1095404e89b3` |
| `data/records/angular_structure.json` | angular structure of the learned and periodic maps | listed in RECIPES.md | 1209624 | `26a5448e77b3de95d9b35e9996d012977e482aa4ee13383186a033b3c3944164` |
| `data/records/angular_structure_panel_v2.png` | angular structure of the learned and periodic maps | figS09a, figS09b | 94638 | `b02e5c6e61939cc627239c498559b1b2838524b644fd05af98a7b23fa2f06005` |
| `data/records/angular_structure_v2.json` | angular structure of the learned and periodic maps | figS09b | 647486 | `14f3e40f20a9fd0b91ebf5b62f1e62ab5ba0807e9e9910479782fe141a592eab` |
| `data/records/band_alignment.json` |  | listed in RECIPES.md | 4776 | `1cfb1d07f790b9a3cbdaea4be917304569cf931229a010129a839edb49e4949c` |
| `data/records/basin_finals.npz` | final patterns and classification of the 240-run ceiling | figS08a | 8032738 | `5193f864d20baf9999ccca11e606fe69674b1f5bb3a237be33f5302171cb5c27` |
| `data/records/basin_local.json` | final patterns and classification of the 240-run ceiling | listed in RECIPES.md | 38920 | `a1da620051a869dec78e900302784a625481c2a029282349dc6acb16a989e37b` |
| `data/records/basin_morph.json` | final patterns and classification of the 240-run ceiling | figS08a | 54345 | `af1967885a71885ba8d7eff3ab15fc357c4d802fc54619e4823cda2fe7f4dd3f` |
| `data/records/check_input_range.json` |  | listed in RECIPES.md | 158 | `3ffc30d963ab1faeb46c4fd073e192047a4eb8a0572f1540fc1750dd0317198f` |
| `data/records/check_input_range_recipe.json` |  | listed in RECIPES.md | 81 | `32c8f9e3dfc461ac6de955fbcb08d66917e6324adc422b7cb7267e9243b99aeb` |
| `data/records/check_turnover_map.json` |  | listed in RECIPES.md | 4907 | `787d31695111275c6d946b6853ccfc81596afbebe963967cf7a19db9436aaad9` |
| `data/records/fb_travel_xcorr.json` |  | figS06d, notebook networks, tables | 20151 | `ad5e3d45091ec9c13c9bf84eda81b55fb033af9c4ea45b2faef5ade35ed3e29c` |
| `data/records/fig1_recipe_snap.json` |  (private paths removed) | fig1, notebook fig1 | 75512 | `c64f684bb1941f7487328684277bac126272263f2faa16e1ead693da9742c10b` |
| `data/records/fig3_AB.png` | saved image of Figure 3A and B | fig3, notebook fig3 | 665425 | `882d5e99158f2d703b446b6ae8fa46a1e07fcac57d020ff4b47ab3ab26aa3b10` |
| `data/records/fig4_alternatives_alt.json` |  | listed in RECIPES.md | 689687 | `ad5d67bec4e6d23156b8ad85dcf6c43e4d78abe1d94686ce577600c114a03508` |
| `data/records/fig4_model_curves.json` |  | figS09a, figS09c, notebook fig4 | 28297 | `e0004c1554fb97c3d5a88e0c19e6534a1bf35c7c59f2916356808eb0faff05ff` |
| `data/records/gu_forward.json` | forward model of a published measurement | fig4, figS09a, figS09c, notebook fig4 | 457579 | `693bf797ea9576f15230f78d2ee39b2cf40e40ba0601304a523b04337f23635e` |
| `data/records/gu_module2_fit.json` | fit of the second group of modules in Gu et al. | fig4, figS09c, notebook fig4 | 115482 | `251147183d6378cf2b26844f0ee4e9ca58a9858baf5aea13a1c9d1083920cfd2` |
| `data/records/hetbeta_patterns.json` |  | figS07b | 5037770 | `443148042afc759e89820b60fe2b044c8cafe39c9b5940751fe47558f552ab4b` |
| `data/records/heys_forward.json` | forward model of a published measurement (private paths removed) | fig4, figS09c, notebook fig4 | 218865 | `72718706b33140f633db8dc6dc56cc4bd60371878956618c38262251d91d5955` |
| `data/records/intuition_trace.json` |  | figS01 | 905648 | `94968113435403109eb62446458b00c76187069e1aa617bb9d42d4cc8c17eb22` |
| `data/records/measure_wavelengths.json` |  | fig1, notebook fig1 | 1123 | `c2217b34cc6fa82bedffcf1eef7630f5b452c73cfea4f75b7c74576e9f3f1fd3` |
| `data/records/micromap.json` | periodic micro-map and its measurement model | listed in RECIPES.md | 434471 | `6930b255f469306b58a64b03071629910fd167a415487d45009696b15be47dbf` |
| `data/records/micromap_model.json` | periodic micro-map and its measurement model (private paths removed) | fig4, figS09a, figS09b, figS09c, notebook fig4 | 36338 | `3164d54e075fdbc06f79a5b414d0f4c35bc1ba816aacb7ef631232bd05615c4d` |
| `data/records/mobility_all.txt` |  | listed in RECIPES.md | 1920 | `4fd92cc9fd5bd85404a82c3c6dfc9e96c55748e41eaa8b7bd76a5a16f0d0cc7b` |
| `data/records/open3d_basin.json` |  | listed in RECIPES.md | 9258 | `87a955eded09a9013be6e9fb552ad37ed4fb4faef299e2bf77388c757f4a20dd` |
| `data/records/open_band_speed.json` |  | listed in RECIPES.md | 2751 | `72612766eab6c486ff85bae6ead502067bd6fa5937761450b3aff2f2111b14e9` |
| `data/records/open_bands_time.json` |  | listed in RECIPES.md | 8411 | `db492539bec177083ff5406293800f52893b5b1555c9c85cab41495da70d490c` |
| `data/records/open_bands_time_disc.json` |  | listed in RECIPES.md | 8353 | `046d9947dcae6b4f62381585063104ffc6b5b442964eef1fb51b36f720bfd476` |
| `data/records/open_basin.json` | the ceiling runs (240 starts) | figS08a | 35360 | `d574e4a344d78db03fdc1994bbb8af5bc0ec5a6f27ec29437cde28555d1c489d` |
| `data/records/open_drive2d_L15dt05_s21.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39555 | `692a4e42688a2b70e095dd622d4f6b7799d5e90bd51cae904f8a4fe80c680e28` |
| `data/records/open_drive2d_L15dt10_s21.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39570 | `f8d5e124f597b5af6eac5a3638dfcbd713536c273c30719f30d77b73ee7aeea9` |
| `data/records/open_drive2d_L15hex_s21.json` | two-dimensional drive test of a learned lattice network | figS03, figS05b, notebook networks, tables | 39566 | `3e6ba402e0b6b4fe50999aa6612bc6dc867d44d15da0091b6cda3d9f1949198f` |
| `data/records/open_drive2d_L15hex_s22.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39573 | `329fdff537da5dec09f36e06e01189fc36718e45345ec65145b41182776be3a5` |
| `data/records/open_drive2d_L15hex_s23.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39555 | `32f2e683358ba35a4f2ae984c5943308cf8053127b75b38225d00e6ca3df4ab3` |
| `data/records/open_drive2d_L15hex_s24.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39567 | `14282b2b5f69f791400b779e00c0bb3afb8a9221798af7c01e65f972692a6379` |
| `data/records/open_drive2d_L15hex_s25.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39609 | `d567e9269d37a248de852631c09cca9ac8a24719954df1f79c75e589abbf86a2` |
| `data/records/open_drive2d_L15hex_s26.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39583 | `25b4c624f6c2a2775c5f07b1592f39474ccabf7c724a87027b2caaeb115a86ee` |
| `data/records/open_drive2d_L15hex_s27.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39556 | `9f249c490bca47eeaad7e6456804cbafdb9c9f64f4a303286ebc9d12d160bd7e` |
| `data/records/open_drive2d_L15hex_s28.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39580 | `875d3a2af30f5bc020602eb489ca6a001889bd45e608f81161b29a27d344de78` |
| `data/records/open_drive2d_L15hex_s29.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39577 | `18d276e7295b1c6792734f00c8fcb30e0e8c75eccf1b0a9551b324d2adce450e` |
| `data/records/open_drive2d_L15hex_s30.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39568 | `a238790c03951390966f0cfa621cea19ffcf49424c148372b0f483557869afa7` |
| `data/records/open_drive2d_L15hex_s31.json` | two-dimensional drive test of a learned lattice network | figS03, figS05b, notebook networks, tables | 39602 | `b2901c9601e32da67b536ef5c0728ad0655d2c941b89d693760874a4992507d0` |
| `data/records/open_drive2d_L15hex_s32.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39572 | `94a56ad7c981f1874c337b06057c0108bd424603fc3e8bb96a56ec952b307567` |
| `data/records/open_drive2d_L15hex_s33.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39591 | `6ad5e06f578ec63207f37c9f2c1c9d81cfa8ace4d8c315137ff68359924d02ed` |
| `data/records/open_drive2d_L15hex_s34.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39581 | `5a22c6b2883b150b3dba9924a227b4282c7512de37e452f63c7397b02cbfde85` |
| `data/records/open_drive2d_L15hex_s35.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39562 | `9a7921df0e0f64adacdd3b539dc4f9e97ea9d08b9600e6e78bd446bc4e776b27` |
| `data/records/open_drive2d_L15hex_s36.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39621 | `152424a1f51c3082e19481e230b5497eb91c9ab5fbe92e4f33dd9963d1dccb0c` |
| `data/records/open_drive2d_L15hex_s37.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39538 | `7fa664f367e49ff8ba0db0763a506b75d47581dce1413eda8dcb94919ba64a70` |
| `data/records/open_drive2d_L15hex_s38.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39587 | `aa9ee53dde0738871e5fdc47f518bebf0b0c6abf834d92f78557b2be2e80edd4` |
| `data/records/open_drive2d_L15hex_s39.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39561 | `ee3ef74f25d1dfa356497d7404172dbce88be207af08cdbd885bcf297b78e4b8` |
| `data/records/open_drive2d_L15hex_s40.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39592 | `38230722e33827c009dd7e6b5d8c1f38c3d325613fd3050f0ee4ff074a6f7923` |
| `data/records/open_drive2d_L15hexb0.3_s21.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39590 | `001668e855fec4bc7b373b5167b7892b4cfd15b32fb4ebee788abd2981a2b19a` |
| `data/records/open_drive2d_L15hexb0.3_s22.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39597 | `9e5847000fcecc56d22acb7fae82db5afdfa2dc8e6faf7cea2b4daf05d4bb46b` |
| `data/records/open_drive2d_L15hexb0.3_s23.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39589 | `af39d8cdac57e92897533ab2d585bd287fa1bff33279f36533a359bdc2954e80` |
| `data/records/open_drive2d_L15hexb0.6_s21.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39577 | `9f13235abc7d6f7053749abcfec27a8cab6d8e348266284adeb81081d7dd184d` |
| `data/records/open_drive2d_L15hexb0.6_s22.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39593 | `8bde10113bdddc1bcb23fe11ecbab14b812a95522022c4b127860ff87d7f878c` |
| `data/records/open_drive2d_L15hexb0.6_s23.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39593 | `c174b1639e57ed816c48424098812619ddae40620956688f6db3f64f38ec7866` |
| `data/records/open_drive2d_L30hex_s25.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39604 | `a9a659d2608972ab017bc614589c67d462cdb88d7c4cde50d8b50022651df5af` |
| `data/records/open_drive2d_L30hex_s29.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39592 | `d80595204c5c350160b9c1c5c6c63d5b37900758f581890d7d47cee80ae5b961` |
| `data/records/open_drive2d_L30hex_s30.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39579 | `3ce2323035fa0133d5a8d050e8857d83457710efe9016986fee42a69aff68776` |
| `data/records/open_drive2d_L30hex_s31.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39624 | `9ad6ad24c107ea6e851ce44b50b7ff45eac2c1682634b5df79698496b4d5658b` |
| `data/records/open_drive2d_L30hex_s36.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39613 | `e0eab305ff14cf8fe3231f40983fea295d913d584b308ccf1b97abd1bc164fa5` |
| `data/records/open_drive2d_L30hex_s38.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39581 | `846f09120eace19e348fba0fa0c79a2b09cbcc2bbe3a18d7c4e7d1899b80c1ef` |
| `data/records/open_drive2d_L60hex_s25.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39586 | `e4139bed1199afd92e3e15a249b598ab04cececa11e1e8a328341cb8c092f905` |
| `data/records/open_drive2d_L60hex_s29.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39566 | `6ecb801ed250454dd6275a127217f5fe751b1a0cdcd5f61305df172337408646` |
| `data/records/open_drive2d_L60hex_s30.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39565 | `466cdaa4271d18965b3d8ecb14e6f1a034951cace15d3464c7a089f85d52335b` |
| `data/records/open_drive2d_L60hex_s31.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39590 | `60ad6cd78c7ee65a19e42902b3f24e66979234aca3229659dededaad87334704` |
| `data/records/open_drive2d_L60hex_s36.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39584 | `1dc36e1ee517e7326360e478a8daeea394e9a3e80d29dccb9ba24fdbc2cd2c0f` |
| `data/records/open_drive2d_L60hex_s38.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39588 | `4ecd483a82e42c321838a7235e34b8046ed3606451408f9c0a672eb492a5bc32` |
| `data/records/open_drive2d_b15hex_i20_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14355 | `b9477f81735f66c3f0d5391e47f2a4dc704c320312f3b6728c37447eaa3d5002` |
| `data/records/open_drive2d_b15hex_i22.5_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14349 | `5234ef3b4c7ac351e3f59354124cfe9d2ab125456af4175962bf2cc1eb3dd059` |
| `data/records/open_drive2d_b15hex_i25_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14343 | `7d37a5ec3cdba9a34676c6543172f7d5c1b10e3b6d44af2ee6530146b0933245` |
| `data/records/open_drive2d_b15hex_i28_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14375 | `eeaba2c8ab304bcdec72b101edb2fb022bc84ceb6f0e1bdf9db952f53768fa0b` |
| `data/records/open_drive2d_b15hex_i2_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14368 | `ad59ac4a4e8d94c4650dbbab9d410b6de57a97ceb69cd00794894bae05a71865` |
| `data/records/open_drive2d_b15hex_i4_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14348 | `cccba88e5e56fed16d26235edf7433d93af29f4f3021395e9fae7243a81988c5` |
| `data/records/open_drive2d_b2hex_i20_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14357 | `58457ac0c6e63c217a2baa876b25e44a7b83fc384dc3aa49b0b51fff9a793d7c` |
| `data/records/open_drive2d_b2hex_i22.5_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14367 | `b3bfc764d66e71b37f579f7ce3592c07d719d2bbd8773c4579b3f8fcc5ea2cf5` |
| `data/records/open_drive2d_b2hex_i25_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14352 | `89d0b052a01a291b9630f59249cfd3583d9f3149e8f8bc2795a9406f16f4fc24` |
| `data/records/open_drive2d_b2hex_i28_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14357 | `bc569813dc2025c0dfd7b11856a448ffe220a78c5eb5758de13a12c5de9888f7` |
| `data/records/open_drive2d_b2hex_i2_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14387 | `5fa723b4f36e51b4ce02a60dd09658092f9b6e494aaa6a7e66f3af3ec23cafe5` |
| `data/records/open_drive2d_b2hex_i4_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14354 | `da0d4a90291a6cba34f305fc5b807670790e4c0bfcb61ad97b6ada0d18682486` |
| `data/records/open_drive2d_ddir2_R0.4_e500.json` | two-dimensional drive test of a learned lattice network | figS05b | 2397 | `8d332ff9711466e17321afab64c55ee9bb17b2393e4d64221c797e3750e8a659` |
| `data/records/open_drive2d_ddir2_R0.8_e500.json` | two-dimensional drive test of a learned lattice network | figS05b | 2374 | `f43668cb9d4993cdd123460e8bdabab7b539659137178fa7329b19f700cf0640` |
| `data/records/open_drive2d_ddir_R0.4_e2000.json` | two-dimensional drive test of a learned lattice network | figS05b | 1603 | `65bfda0b424647dcaeec474f640314fa348bd082bccbbbc326058f544dd58397` |
| `data/records/open_drive2d_ddir_R0.4_e500.json` | two-dimensional drive test of a learned lattice network | figS05b | 2414 | `b4b2e283708cc12fdf718d1e829528d5796dbffa122a1cf696d7abd6a24e016e` |
| `data/records/open_drive2d_ddir_R0.8_e500.json` | two-dimensional drive test of a learned lattice network | figS05b | 2385 | `c132feef5f3428bd1c4cc60109d0a8bd3ddecfb93db0648cd16a09f9e70972c1` |
| `data/records/open_drive2d_ddir_R1_e500.json` | two-dimensional drive test of a learned lattice network | figS05b | 1306 | `5a0ed86ff59c5662a6b73c5836d2672fbc351c2fbb3d2876ad2d6694302d1005` |
| `data/records/open_drive2d_ddir_t_seed1_R0.4_e2000.json` | two-dimensional drive test of a learned lattice network | figS05b, figS06c, notebook networks, tables | 20635 | `eb92ceac23f8235058966a2c69029ce3716a290aec9d13d42e5d407f80d6a245` |
| `data/records/open_drive2d_ddir_t_seed1_R0.4_e500.json` | two-dimensional drive test of a learned lattice network | figS05b, figS06c, notebook networks, tables | 21480 | `e3f39da5cd14499888414bf7606a98c946f5ea280225b767994f798e510090f4` |
| `data/records/open_drive2d_ddir_t_seed1_R0.8_e500.json` | two-dimensional drive test of a learned lattice network | figS05b, figS06c, notebook networks, tables | 21439 | `fec0bd68f522b8d4a0b7f2d450dc7ff1557c2cd12828c85df3ebcc40e0a50c1d` |
| `data/records/open_drive2d_ddir_t_seed2_R0.4_e2000.json` | two-dimensional drive test of a learned lattice network | figS05b, figS06c, notebook networks, tables | 20646 | `cd9f1c24988892337fa30c3249a61ebe7e96a4c47970dd6b85f087a05cf4d576` |
| `data/records/open_drive2d_ddir_t_seed2_R0.4_e500.json` | two-dimensional drive test of a learned lattice network | figS05b, figS06c, notebook networks, tables | 21475 | `0aeb6f0665a2597d1f13caad26b1738d030d83ab48db9c44e68988be249f1f5a` |
| `data/records/open_drive2d_ddir_t_seed2_R0.8_e500.json` | two-dimensional drive test of a learned lattice network | figS05b, figS06c, notebook networks, tables | 21429 | `95de764cfaf3137bdb284a07e3556a5eae48135465c7ad9bdc496cb7c52ae7a5` |
| `data/records/open_drive2d_ddir_t_seed2_R1_e500.json` | two-dimensional drive test of a learned lattice network | figS05b, figS06c, notebook networks, tables | 20382 | `ee424c17fe59eb43582b650718323888cf3b144b6103ed0a1b6fcbaa0ba25f6b` |
| `data/records/open_drive2d_dhex_ftshort_s1.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 1224 | `43b1a9a1e6bc648421f36680a499a1eeb471e2ed4f4114a4bbc3cbaaef72cb50` |
| `data/records/open_drive2d_dhex_ftsix_s1.json` | two-dimensional drive test of a learned lattice network | figS05b | 1123 | `8d5be413a55a0ac72e44145f4d7841c9b4bf72b39dfad058b87daa8a74bbf8db` |
| `data/records/open_drive2d_dhex_t_s1.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 20183 | `3384d98c11c31b88f54343e813581d928adb1583dd9b488bd4b9cd547f0f3a3a` |
| `data/records/open_drive2d_dhex_t_s2.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 1206 | `404e68b93b1d39cf66294b5fbe4c313f0301f7704e87d8b12c3e33e06e48ca5f` |
| `data/records/open_drive2d_dhex_t_s3.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 1206 | `d44bbb8497244322c49242137a3b63b961d5977710c5d267d912ae91722a03a7` |
| `data/records/open_drive2d_dhex_t_s4.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 1207 | `13554087c6324e2c14db771701b196c2c34b9d248d8fca24410a5b4733322b92` |
| `data/records/open_drive2d_dhex_tbig_i15.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 1247 | `543d4e997cba9a2cbd6ed03649572596d067f99a69e99442eccfb848ad8a8fbc` |
| `data/records/open_drive2d_dhex_tsix_s1.json` | two-dimensional drive test of a learned lattice network | figS05b | 1144 | `f1dddb26c2f8213dc22c9788db7a11b51e127798c10774423da2d4b29b041f4a` |
| `data/records/open_drive2d_dhex_tsixbig_s1.json` | two-dimensional drive test of a learned lattice network | figS05b | 1160 | `923960b4429361b8bf0a6c41f937fca1b78b63adfdaa0f29731db305c2d65776` |
| `data/records/open_drive2d_dscan_ft_i10.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 20235 | `65a325051eb974707ce9d780673dee3190f34da17828b302a9071b6e39245b2c` |
| `data/records/open_drive2d_dscan_ft_i15.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 20239 | `0a838de9448a5916cb7e7b45fcc0a352cae9284474f3e780ab5847b462269dc3` |
| `data/records/open_drive2d_dscan_ft_i20.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 20235 | `61956377642504d4db3869089ca8ff6548ce0783aba35a6de30c516627657dbf` |
| `data/records/open_drive2d_dscan_ft_i25.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 20250 | `83169e01784cd17f2462e40378504dd9746e21b4e630544f5956e30b2ba7d562` |
| `data/records/open_drive2d_dscan_ft_i5.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 20222 | `9b00fce43d2d5c6601ccd605e618f812841d7e78af6ef69f7c7760c5dbe19385` |
| `data/records/open_drive2d_dscan_t_i0.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 20223 | `54233a0d004b1f62d53e02d281584c7140079fd1f1e7d4441b424d99bb332bff` |
| `data/records/open_drive2d_dscan_t_i15.json` | two-dimensional drive test of a learned lattice network | figS05b, figS06c, notebook networks, tables | 20222 | `d6d3a7fa1f5a33c494f87446df48979c34fe8eb20a7e31f50004bb524e61df13` |
| `data/records/open_drive2d_dscan_t_i30.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 20243 | `48a83a06bd589c9cffd8f39d8372937e76e5fc3f8d238157f721f4ffeff26f04` |
| `data/records/open_drive2d_dsixmore_a13_t0.05_s4.json` | two-dimensional drive test of a learned lattice network | figS05b | 1204 | `b47668d90f4e61dc86d5a857d6713a366dda2ac23f36d7fdcc76fb9acc7bf7e5` |
| `data/records/open_drive2d_dsixmore_a13_t0.05_s5.json` | two-dimensional drive test of a learned lattice network | figS05b | 1204 | `8ba1e12aa8cfd776cf5a94674814af8e88073c6323aaa764aca0048e8ac1d117` |
| `data/records/open_drive2d_dsixmore_a13_t0_s1.json` | two-dimensional drive test of a learned lattice network | figS05b | 1197 | `d1fec1887c3e3a25463f8e60876e84d6e36a516741ac0576a1b666bfa91eabd9` |
| `data/records/open_drive2d_hjitL_hex.json` | two-dimensional drive test of a learned lattice network | figS05b | 7623 | `0fc19ea18e3225ce08cdf341197658d62cb7c98ee03f423e24cef212c98b4670` |
| `data/records/open_drive2d_l15hex_i20_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14349 | `ebffd682ac9e547d0a64c3a4c6ccb638b738b798994d63cce3ed9c8fe385a903` |
| `data/records/open_drive2d_l15hex_i22.5_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14366 | `bbae0713420522ce67db354d733c0d08297a6a9c615598a678e505c2fc18ebda` |
| `data/records/open_drive2d_l15hex_i25_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14341 | `930bf2c61779a0917a6530c34862fde4566475d82edb35b34504dbf254654633` |
| `data/records/open_drive2d_l15hex_i28_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14365 | `b2591c32e2725126ca49e3f35504bb31712868d43b1a14c02a9e6d6b46de2de1` |
| `data/records/open_drive2d_l15hex_i2_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14358 | `638fef0e991ab3b5294669b1af1d12cedfb76d4b35549fe173e5e110fbedb511` |
| `data/records/open_drive2d_l15hex_i4_scr.json` | two-dimensional drive test of a learned lattice network | figS05b | 14353 | `ac432387b9d637ebe552185fa58c7b4d4c23261fe02bc7e1a96582233328c7e1` |
| `data/records/open_drive2d_ohex_ft_s1.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 951 | `2faff3a4b516d9dc23cfeeaf93a4a2830315e4b56779ac025829a0dfd45213a8` |
| `data/records/open_drive2d_ohex_ft_wide_s1.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 961 | `bee12581d3837a360d602e7c643ac2f89677f5a45720656bc7d087fedbcc96b6` |
| `data/records/open_drive2d_rsq_sharp_s1.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39501 | `55f82ccc0e66e4becad1bd4462f12b4099da4e27e7db8c82040d7547fdee30bf` |
| `data/records/open_drive2d_rsq_sharp_s2.json` | two-dimensional drive test of a learned lattice network | figS05b, notebook networks, tables | 39573 | `85d7915a0b1a4ba13fe9666a9a1800e6869a7c1a598407778dc20c83ef37b119` |
| `data/records/open_drive2d_s20hex_s1.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39571 | `f862cc03ebeb8fcb2520754022c45ccdaad702d49bff0c3b1a6a29d213cfe180` |
| `data/records/open_drive2d_s20hex_s10.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39552 | `5f7f74aca26fbc878f27555c64f63180e72316923e2adc294ae388fe4442f40a` |
| `data/records/open_drive2d_s20hex_s11.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39566 | `e685353698139ab1ae2e583bc075a19ab103a9be73a640131fec5f9fd145b0d7` |
| `data/records/open_drive2d_s20hex_s11_T2000.json` | two-dimensional drive test of a learned lattice network | listed in RECIPES.md | 7638 | `03568ec4d8ad9ebd799e0bd93cb4770ea4dfa69571dc2401f8f01f3740d8e672` |
| `data/records/open_drive2d_s20hex_s12.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 20524 | `7a6ec52d4240c3be859fdfb92bfbfeb70b307724dfc2438082fa841e0e069da8` |
| `data/records/open_drive2d_s20hex_s13.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 20500 | `a07f64b947fc87d90500414672d42b1b347f1928a66c66402747c819b4e4d9f7` |
| `data/records/open_drive2d_s20hex_s14.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39557 | `faa83436196ced227458e17707e1e0fb956879cf71646f6c36ad8828c7839e88` |
| `data/records/open_drive2d_s20hex_s15.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39585 | `edcad44270aa8b722d353bbae32c589ae673a6e965d3b5574e72a92ea3939483` |
| `data/records/open_drive2d_s20hex_s16.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39524 | `962101826ecc8da72a40e618fcf0bef2c849e783a0a73d283e7a6f4b0ef08c34` |
| `data/records/open_drive2d_s20hex_s16_T2000.json` | two-dimensional drive test of a learned lattice network | listed in RECIPES.md | 7622 | `a3df456b9dcf2489fb8e6b3ba95af985298a93d0dfbd77689e219d2484ce21fd` |
| `data/records/open_drive2d_s20hex_s17.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39597 | `7f6e343a6c119d053df77dbdfecbb5b70d3e342b8bfee9d3c183c3a5c1d8c2a6` |
| `data/records/open_drive2d_s20hex_s17_nooverlap.json` | two-dimensional drive test of a learned lattice network | listed in RECIPES.md | 20551 | `405b9f4a2c84b37666cea49682dece3d256d6e0e467a20bd261c83cb7e07980d` |
| `data/records/open_drive2d_s20hex_s18.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 20524 | `3fd441ac0ca7f3ef3c9cbf3c086a7fc2981703e874d4d3265f7ba12bbcdd2879` |
| `data/records/open_drive2d_s20hex_s19.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39556 | `2e00ba5424d23ebc903e4ad87017a17c67cab0f3d4bf63d9fbaaafa696e9d769` |
| `data/records/open_drive2d_s20hex_s2.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39551 | `99d49d28f4b4ba12a56d6d02cb8abd40b7989d9f08b2b65d7e656d932cba62b1` |
| `data/records/open_drive2d_s20hex_s20.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39560 | `acbf6b5a6ddfd9921c147962fb25994602d5132daf7856c8fb32e631e4bd47c3` |
| `data/records/open_drive2d_s20hex_s3.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39593 | `0d57fc626289a832674c92e6ee2050ccfac818552480dc03b0ba18c6687088bc` |
| `data/records/open_drive2d_s20hex_s4.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39549 | `a4d2850992904121386ca3a4c461f5496e19c05a2abaa25b4c11bc19f00411e4` |
| `data/records/open_drive2d_s20hex_s5.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39533 | `7cf6e90c858f55cf2d581185242785c34b54414e55f10525e386d5416647e6f0` |
| `data/records/open_drive2d_s20hex_s6.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39567 | `6dafe42abb3bfc3bd801ad1d37b13e510acd1261df9c8a3844d1b6d87654627e` |
| `data/records/open_drive2d_s20hex_s7.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39547 | `54ded81085fd46c016426dce7becef81c6ec1cd32dec7d88cf2a72ad8c5c895e` |
| `data/records/open_drive2d_s20hex_s8.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39523 | `ef44048929c0e1b6425a08a317334c11285b9e14d54a1d649a41c13472b5ef71` |
| `data/records/open_drive2d_s20hex_s9.json` | two-dimensional drive test of a learned lattice network | notebook networks, tables | 39569 | `1fe785845203d83ea5c417570988522a2c147b03dc4d5f99453595dd33429a36` |
| `data/records/open_edge_drag.json` |  | figS06b | 8194 | `6ed438678a9ea58f13f27aa7806ca738d1e1beb12677ea5845403b42dd74eb62` |
| `data/records/open_imprint_scan_ohex_ft_s1.json` |  | figS06b | 1791 | `c891b618b4571eb21aa566addf78967501c156b1353c4de1820f05c05484df9f` |
| `data/records/open_learn_L15bandR_s21.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05a, notebook fig2, notebook networks, tables | 55809 | `61860663f9a3eab26bbfdc5eb729bbd2c91253a0b210665120346655cf31c974` |
| `data/records/open_learn_L15bandR_s22.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05a, notebook networks, tables | 55766 | `b920b7fb60004c8c7360b2f765accf00f62612f4719ca92c6dddb73de75836aa` |
| `data/records/open_learn_L15bandR_s23.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55733 | `af92bb59307871990b965e14a747cff9627f8bde66fc948766d9996bd3dbf268` |
| `data/records/open_learn_L15bandR_s24.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56256 | `16a0d9f1b96c1fa216914fe80199ccbfc02755ef394cd1f1106f6ef9603906d6` |
| `data/records/open_learn_L15bandR_s25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55716 | `a5ccdf8d8853018a207e499f249d417823ec4b48009c25005980e5d42e05271b` |
| `data/records/open_learn_L15band_s21.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55649 | `041df60878094f35d295b4a912acd8c85ebf464997baba6b7474f2f3f378143c` |
| `data/records/open_learn_L15band_s22.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55672 | `bfbe04f830322f237830670454f48a35cc34793d4f35b83279e45a82cda17ed6` |
| `data/records/open_learn_L15band_s23.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55935 | `236956f0c0beae7dccd182ebd364d11448cc678855bc761b12228cd757e8e9f3` |
| `data/records/open_learn_L15band_s24.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55675 | `8e6974a6b8c693d5ded54ba03f600aecf691b61732f1b59993b78b82b3e79535` |
| `data/records/open_learn_L15band_s25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55449 | `15f45b25a6b42015dc14418101bf08e2f8a84716d00ca59a27e410a8c4933bec` |
| `data/records/open_learn_L15band_s26.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55693 | `f009d92eebe2a038abc42e2ec8c1d4741934c69f3972b95d2bd9264e7c6db038` |
| `data/records/open_learn_L15band_s27.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55726 | `0198a385d4c01e793100da57d1dd0e966d4992abedcec37aaa8ec2959f17377f` |
| `data/records/open_learn_L15band_s28.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55805 | `987e81f2e8f989448edca097fe702467a0f5e1495df7f00072c34e6f14cfdd5e` |
| `data/records/open_learn_L15band_s29.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55771 | `c05cf77ab17dd5a2fc8197a75356b9e9e195fe1f3380950391962b83b0d6ddf3` |
| `data/records/open_learn_L15band_s30.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 56151 | `a40918a23b5baf93d24205aae23758af9b345f33e94ff60f7152197e452f96eb` |
| `data/records/open_learn_L15band_s31.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55368 | `9d0133704d78351fcb3824a13f6bbdf15894b9dd45aa28832f857af0536f7d4c` |
| `data/records/open_learn_L15band_s32.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55791 | `44d37ba851879e02036961fd88a4e13c5245c63fea31dabdc7e6c612c8a5ebfd` |
| `data/records/open_learn_L15band_s33.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 56153 | `a90886762c33a3f3b113c5297703cfa71a9c33b4f42347734f4a4279ef428655` |
| `data/records/open_learn_L15band_s34.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55734 | `c7aa53bd5557fe820090638b0eebdefcb0574445f9f75f9c50053beaafcec061` |
| `data/records/open_learn_L15band_s35.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55877 | `0a72db429e214df1dc3c997d4b76d7264bfba28a9c09d55da197e5bcd9ce70f1` |
| `data/records/open_learn_L15band_s36.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55999 | `f9909a73ad831f48ca449b66019fec17ba6af067193f0824f60ec1bd47d407fc` |
| `data/records/open_learn_L15band_s37.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 56092 | `f82fe626e47a0b442d74b8b0c2180d278b3e2379d3fd55662a81b153251bd3dd` |
| `data/records/open_learn_L15band_s38.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55682 | `0d9363fc42f4014380710906179aef32c34767ad4c37cdc91687ff81c6c9bd4a` |
| `data/records/open_learn_L15band_s39.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55884 | `7d53cdac188bcb3802ddd27cd27c6709cb2daef3e3fa493856bbdd6a164fa0f7` |
| `data/records/open_learn_L15band_s40.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS07b, notebook networks, tables | 55381 | `629bcb00536fd5f88d24d532e4d816cd0ca36f8b49885a7a9837d5eb11713cc0` |
| `data/records/open_learn_L15dt05_s21.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56328 | `f663730fa28cec99c88a62cfb7788778832d71b2ce7242bf8ebaf2562af96948` |
| `data/records/open_learn_L15dt10_s21.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56351 | `b8886ec67ae56cc3382e5a92ae0501c6832c1a44e72fe84bcf5195a9aae3543d` |
| `data/records/open_learn_L15hex_s21.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS06d, figS07b, notebook fig2, notebook networks, tables | 56447 | `d53697735033be4bd8c3c82103b233fa99a64b21d7e5874c802edd7916968215` |
| `data/records/open_learn_L15hex_s22.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS06d, figS07b, notebook networks, tables | 56412 | `c60f18c0f49bf6d179869646e52eb537653ba8ff8b5fbfdf38f23cbd7380aa11` |
| `data/records/open_learn_L15hex_s23.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS06d, figS07b, notebook networks, tables | 56447 | `cb17ebd6acd101f82af1d0b85d2e9335f4eb1c282f5bc6c92e5dff0c524bbf9d` |
| `data/records/open_learn_L15hex_s24.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56460 | `108acb66c3707de2e01d517d76a5222fa77b82d6c7b10a755d31e83f92be6786` |
| `data/records/open_learn_L15hex_s25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56387 | `0e744f7759cf6f676202157e1f235ba3bb453fc7e212b4061952fbb1338b069f` |
| `data/records/open_learn_L15hex_s26.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56453 | `bb7a4c51560ef0c0d9d0560c7bb9ab63aece4243a007ab995110cc5c241c3499` |
| `data/records/open_learn_L15hex_s27.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56446 | `1d25bfd2877f740c2397f36ade9c9b72d10422c1abcc014bdfb56ff121aad619` |
| `data/records/open_learn_L15hex_s28.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56406 | `2a4f925b7467e25faa255392a362d64e21b9f5fda6109aa17b85d33e536bf68e` |
| `data/records/open_learn_L15hex_s29.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56479 | `5742279ce3e9b0f118a3674e631b71163ca428ed65651fbd423809d1d3ccca95` |
| `data/records/open_learn_L15hex_s30.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56426 | `9af115d99bcb15984c59e44d2a37ac52286438f9625261f7b8356136ed9b625f` |
| `data/records/open_learn_L15hex_s31.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56451 | `61274972f2e932e7a59a2dd3641e26f02e68d6dc9faed34f6406a0be56dde3ad` |
| `data/records/open_learn_L15hex_s32.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56442 | `5149a91f4362e34c8b9ec51417ef1dd2d763aa04de6fd4e6802c95afcf2d1bc8` |
| `data/records/open_learn_L15hex_s33.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56427 | `49dad318233f831e3fe9a0416303a7f8872abd4ea0f529f9319f7d56c3cfe82f` |
| `data/records/open_learn_L15hex_s34.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56396 | `d191d4cf52d13063dcc70a58a341b90a67205e5b41500f1c0e14d749bd05177d` |
| `data/records/open_learn_L15hex_s35.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56377 | `1e763662833ca78ba589f4d3eb23ca0a2a2ddacc7e20d45c13d499609ce1c1b2` |
| `data/records/open_learn_L15hex_s36.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56445 | `584517b8d19c8960c4a696916125d5f5cf80de6648b9acc1302783fd3680dd09` |
| `data/records/open_learn_L15hex_s37.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56421 | `5dc3fe8feee5fc2db4229aaf255dec44ffab237a7c50c4399f503560d8132c0e` |
| `data/records/open_learn_L15hex_s38.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56458 | `b5d0f804c173bb83728ee212f7132614265115e5986c762ab1464c808aa67ffa` |
| `data/records/open_learn_L15hex_s39.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56429 | `93fd3c87ab3da8c3eb93beed04d225341122bf0c78ba6c19b86e9ab5f2db3b93` |
| `data/records/open_learn_L15hex_s40.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, figS06a, figS07b, notebook networks, tables | 56427 | `ca66676309a9a9cdf786fe660e1cbe5012c10274475bad3ae9a16e7c797462ef` |
| `data/records/open_learn_L15hexb0.3_s21.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56643 | `bed76c6f5aa00690a4fa6e80e68ca9e5c4c9b57918c0f121812e888aaca1ad0d` |
| `data/records/open_learn_L15hexb0.3_s22.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56519 | `8985df926c1d93a6d087dc1e423bd58d7d046d2f83adc9d2d3437e78fcae26cc` |
| `data/records/open_learn_L15hexb0.3_s23.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56500 | `389b2055c8084601bd4fef132a7dd3b709287e730af0bf6dfae847c04815a89f` |
| `data/records/open_learn_L15hexb0.6_s21.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56600 | `9701e1c6b1f0c910dc7ac608e5e262d2a61da69ca0de72b68f5748755ec6f3d6` |
| `data/records/open_learn_L15hexb0.6_s22.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56478 | `19028df57f1f842883ec9afec4c028cc0854345f5d9180a97468955537a288c8` |
| `data/records/open_learn_L15hexb0.6_s23.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56368 | `3b6a1f69875e4da260ff1275050c7816853e623e4d4a92ef85ed6f0f3f99e6dc` |
| `data/records/open_learn_L15hexfb_s21.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06d, notebook networks, tables | 56319 | `eaa19e8c5ff8df7075609848c66bddcfa30efdba4122a7d4779970f5655043f9` |
| `data/records/open_learn_L15hexfb_s22.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06d, notebook networks, tables | 56406 | `d9fb3648d311d6be2d0f595a7d6d27bca2579eaaac313380ddb7e134d307310e` |
| `data/records/open_learn_L15hexfb_s23.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06d, notebook networks, tables | 56932 | `31038f52c4e2fd33180f45c62e6f3c7e18b285da33d41c977a89b86392620124` |
| `data/records/open_learn_L30hex_s25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59621 | `9b098e218bf6ccf7c79c16d607568fba5f7c677082ed91d227295974b1d1d8bd` |
| `data/records/open_learn_L30hex_s29.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59665 | `ab873ef6c078237a76511372d3fa892f6e6b2141a5fda16e879713f656828451` |
| `data/records/open_learn_L30hex_s30.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59648 | `cc7cca6476bcd4068d1e5d1f015c929942403df15cbe64251a5a03e4916d7c43` |
| `data/records/open_learn_L30hex_s31.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59636 | `7263d71c57cfe7b290aa0bbd9f15e5b40b3ad06aa2b361323d265ade8fdf346f` |
| `data/records/open_learn_L30hex_s36.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59695 | `8ff103bff5c260d0108a23073fa89b1aa440aa9066a0d1766a0f71fed23cc4d1` |
| `data/records/open_learn_L30hex_s38.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59664 | `c67bf7b398a352ab4aaa6da509ec0b921c8efd83813676d9b3db460ddf1bd0fd` |
| `data/records/open_learn_L60band_s30.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59341 | `69f93a6784b609b4b07eaf57545dcb185a2e746553278f9a914f28b68f58e982` |
| `data/records/open_learn_L60band_s33.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59169 | `20fc58bb028dd6cde37f423ff421f9d31a3744050964aa9d212922f91dbdb2b8` |
| `data/records/open_learn_L60band_s36.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59204 | `8304f5e155ca17f3446302090b091b0dca968bd4850fd0cc3876b787fccc6478` |
| `data/records/open_learn_L60band_s37.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59241 | `c4ddbd063ea0d754ad60f7592ba3fa3ddd6aaa4d1fef20e78cd4cfe461167a37` |
| `data/records/open_learn_L60band_s39.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59012 | `bc58842a713c768d978119817577c903de1efc9b08e040fa109d1fbd375e11ea` |
| `data/records/open_learn_L60hex_s25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59786 | `42feaa7bafa4a9a5e2f416d25d22cf0895cca73783b6471d82e5928eb3a37127` |
| `data/records/open_learn_L60hex_s29.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59868 | `5971ee71693464acc50ec27771c24a683e8534005e32447d96bd55f978c2d669` |
| `data/records/open_learn_L60hex_s30.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59845 | `26f9c18cb8dd97f3bfb0557922295cda3d1cf4ac53616bcd007727484e0e72c9` |
| `data/records/open_learn_L60hex_s31.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59851 | `6d45b2d89471d39c1a66199e1f767ec00f95300a7bdaf6cc80111064f0394a5a` |
| `data/records/open_learn_L60hex_s36.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59829 | `96fc4988542ae39f150347f85e2b2df916acb3ed414c4c62dfee39260d5632b9` |
| `data/records/open_learn_L60hex_s38.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 59822 | `115979f6e5436ccdcbb6793470c13bd4e3bec9bae3484784d07bb7ed82d44c07` |
| `data/records/open_learn_NAhex_i15.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56410 | `1f060c6fa2ead03782c0549c4135f5d7dfd163122f74fae9aa195762d937a83c` |
| `data/records/open_learn_NAhex_i2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56363 | `390e5068b452127e085b2a9f9cb904f025b561a5702cf26cfb31ea6ec6e26a75` |
| `data/records/open_learn_NAhex_i26.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56457 | `6520d3afc3a91a52cd63b0836789e5d8db6c584beb5770f8cb73d18dfffb5c93` |
| `data/records/open_learn_NAhex_i27.5.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56467 | `b0488f8a88b36422a2137a7ae430492d995ef42756432d638ee157b622300831` |
| `data/records/open_learn_NAhex_i29.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56492 | `23bd44939c3808cc68c4a471d724ec5209466d127576e8873b4c5b030cd1a5d8` |
| `data/records/open_learn_b15band_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 53969 | `a53cf92625fbe688416854be4fa11abf44f946f3589f6eae0eb43864950df4d1` |
| `data/records/open_learn_b15band_s12.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 53993 | `c1a3cf0af8d7b61db15dfb310efc0d1a723d4d405a60a63f25ca31377606f474` |
| `data/records/open_learn_b15band_s13.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54084 | `216a7a95336d36f9ad3e2517ce2117d8ba1ad6d366e8f66adb0e30d77cb719d5` |
| `data/records/open_learn_b15band_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 53983 | `eccd6b816697232b209087c46875ee84393b708a2e4e90833c3ff0dd80580398` |
| `data/records/open_learn_b15band_s8.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 53991 | `2590aa71ea597ca6389e1d2242430f6c6588785e15845bec3d61cd7b4560ea3a` |
| `data/records/open_learn_b15hex_i2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54966 | `7ba9e387d3ddd909e5341577568411472609d003e05a8924506dd8e342e71a48` |
| `data/records/open_learn_b15hex_i20.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54902 | `f95260d225d4cd9a00a60be1d933a41c6eaced6674c96c0df5748be8c0052e00` |
| `data/records/open_learn_b15hex_i22.5.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54885 | `6cf801a865e059ed12a5d7b1c13d8ebbc5cba1fd88cca6c2ac0aa631c8c0db35` |
| `data/records/open_learn_b15hex_i25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54926 | `6416bda44351bf0c1988face7ae29db05c04b8ec66ac5ebe6594d606c1c57079` |
| `data/records/open_learn_b15hex_i28.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54942 | `2729120dcbab39c117ac1199bd407cb2f96cc6aed28c56820843358520fc8236` |
| `data/records/open_learn_b15hex_i4.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54956 | `a3c13fcecc4f0b1496d63f8d4a1bc77467e2e37a9543339835f0f53a67b7543e` |
| `data/records/open_learn_b2band_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54358 | `60b4635cb1931ebde96712682c619a102c49989b692aa3362cd0b4b203a45ef1` |
| `data/records/open_learn_b2band_s12.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 53988 | `eb46a0a59a69df1407714195f140b078f7250d6c042ad28969de2618afb9c12d` |
| `data/records/open_learn_b2band_s13.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54343 | `403b342012987c2cc60181bb8c5c63e12c1d96c859206d8725def2b027a38138` |
| `data/records/open_learn_b2band_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54355 | `7a9628f118aa35d217b4cd3e16f6f8135402fd7abb46e8512a63aace1102f642` |
| `data/records/open_learn_b2band_s8.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54394 | `90688ccdf2578bdc57f699f3ecaa542fbbff9ee84055c0b94290b8b8c3f5a4c0` |
| `data/records/open_learn_b2hex_i2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54917 | `d37b8e7bb3ec0dc734a01261713e3b10cc0c55f466c39e87ca6635376c0238ce` |
| `data/records/open_learn_b2hex_i20.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54896 | `8e9446f0e5718265886680667c027887a4cb77b2f21caf8ec973698ac42d1bde` |
| `data/records/open_learn_b2hex_i22.5.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54933 | `9c3efc8f2e07d67d8c1f169a377ccb41459dc6dc2d14252944c9a192f02ceaa7` |
| `data/records/open_learn_b2hex_i25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54958 | `d3e8b3b045564347ec012df6423215c9f76068c8cec31a149030ed9b45be983d` |
| `data/records/open_learn_b2hex_i28.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54898 | `9e4a961ecde19859ef60f3605009eb5b23820c4de4e7c79a7abe080effc41065` |
| `data/records/open_learn_b2hex_i4.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54897 | `ef73cbfcf8cbc7118d5e00c8076883d1578ec5b73c2f90fdfeb41bce0251228a` |
| `data/records/open_learn_conv_dt0.05_i10.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54975 | `38d27e6680f5f901194b129fdbf800309e25436ed9e46d513d51f49ef16c8fde` |
| `data/records/open_learn_conv_dt0.1_i10.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55008 | `b1190b7bf705a3340ced2db02dbf7a20bbb5003e278e06e099dbf47e06d5f3ec` |
| `data/records/open_learn_dband_ft10_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 53856 | `51750a0330bbe4d51da08d43c41be1de7a98e4e4643d5007e92ccf3f41b7d686` |
| `data/records/open_learn_dband_ft10_s3.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54671 | `3f01f03adbb84931c2cb9c87a55921cda8b57c2d3ed0f870d4908bc2258f146d` |
| `data/records/open_learn_dband_ft_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54884 | `f7233f86ee66bd660e3ada51c2641dfea8ba071190261973a6ed80d3c85e7dd9` |
| `data/records/open_learn_dband_t.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55467 | `e35358b0d180cdeea381f278c32d2ac808d73936bd1929a4fa453b12c5588b68` |
| `data/records/open_learn_dbdir_t_R0.4_e2000_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06c, notebook networks, tables | 55362 | `adcd7ed065b925bee2da637be6dad85841e4c7fb348d5a721eb1c9a4322d3f71` |
| `data/records/open_learn_dbdir_t_R0.4_e2000_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06c, notebook networks, tables | 55114 | `ce8a4dc550053993a1ae62313b46bf20878eedb993ce3a3daeeb7aa113099b46` |
| `data/records/open_learn_dbdir_t_R0.8_e500_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06c, notebook networks, tables | 55490 | `966f0fc37e3fad58808ff33d7b57448624e3137ec911bc05d8c447c349727a01` |
| `data/records/open_learn_dbdir_t_R0.8_e500_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06c, notebook networks, tables | 55984 | `eebfe37c20638ed0e050d821d52e7135d7408056f9ad98fcfbc48f67f6830d3c` |
| `data/records/open_learn_dbdir_t_R1_e500_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06c, notebook networks, tables | 54143 | `e0719b461fb3aee3ac125bb50f7ca9cad5a538b15b14913cc329d9b749e5ad0b` |
| `data/records/open_learn_dbdir_t_R1_e500_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06c, notebook networks, tables | 54258 | `a437202149096e08ce08bddbc3382022fb3589735ba7818d8e8ee720922bcfd2` |
| `data/records/open_learn_ddir_t_seed1_R0.4_e2000.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05b, figS06c, notebook networks, tables | 55228 | `7f82035883ba5fd839eb1975e60b8864da129205ca9ea4c81e9735d11fcef731` |
| `data/records/open_learn_ddir_t_seed1_R0.4_e500.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05b, figS06c, notebook networks, tables | 56087 | `f034d7d9d4d2836c12c3e9e806c1cc0ddc53c76155d697e3bd63bc3dc1c9a980` |
| `data/records/open_learn_ddir_t_seed1_R0.8_e500.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05b, figS06c, notebook networks, tables | 56032 | `63ed06ed754644fefa103e79b4eac7cbc95b77c2f98434cc5b98b3a06e3e845f` |
| `data/records/open_learn_ddir_t_seed2_R0.4_e2000.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05b, figS06c, notebook networks, tables | 55329 | `d43a5c3ff61a7507a192fe84d02455df70f1adc99726c408082b523b0dcfa15f` |
| `data/records/open_learn_ddir_t_seed2_R0.4_e500.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05b, figS06c, notebook networks, tables | 56050 | `4716b7fec083a2391d64ce4cd7752b46355b6743d33333eab534040109a4d7a5` |
| `data/records/open_learn_ddir_t_seed2_R0.8_e500.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05b, figS06c, notebook networks, tables | 56050 | `47ba6cbf9ec1d9c095034e4e6f31979362df81a341e680dddca1d6ca468030cd` |
| `data/records/open_learn_ddir_t_seed2_R1_e500.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05b, figS06c, notebook networks, tables | 55035 | `c3d5b0011a6c5395c625714d5045a4ff9fb6e0430679ef13b98e6adfa98d71c5` |
| `data/records/open_learn_dhex_ftshort_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS05b, notebook networks, tables | 54767 | `251aad633808d5640a1b1b84cca76d76107fce4badc144ebe382be9287426f7e` |
| `data/records/open_learn_dhex_ftshort_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54653 | `819ac5e55ba44d0d3e3fef153d2123d69e9743e247cbf4f4cfd3d49ba06d06d1` |
| `data/records/open_learn_dhex_ftshort_s3.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54730 | `8e2a85fd967a68cabaff8ba82e102fe713743013c36c71b52f50990261e8fe88` |
| `data/records/open_learn_dhex_ftshort_s4.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54746 | `58cef20abcf2a7acd27a9b58f57aaec7dcd9e564665dd1a47976ae263990259a` |
| `data/records/open_learn_dhex_t_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 56306 | `a676b776746dc376af8ca4cb423ba7d02f3754126801e33118916510c70bf7fc` |
| `data/records/open_learn_dhex_t_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 56347 | `151f89c41a0305ba40e9519dca0a01e8ef1096a516121d576a5642583b0af7ae` |
| `data/records/open_learn_dhex_t_s3.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 56343 | `978a1bcc051ecda262ae1535d5070d82a334a3014a646b5afa1c82ee3818b103` |
| `data/records/open_learn_dhex_t_s4.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 56346 | `f2abacc00343720366885049dc136d959029d967d0e8ab4aa228320aeb92e547` |
| `data/records/open_learn_dhex_tbig_i15.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54755 | `79403b51cbb664cf21efc5aa89ef4d7594cc0724b34196a7e9ab27e89064f755` |
| `data/records/open_learn_dscan_ft_i10.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 56340 | `b093657dd9e665ed41b7edec7203fdafb727fd868fe6f03aa28546c7fb0ea88b` |
| `data/records/open_learn_dscan_ft_i15.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 56401 | `933ab129472a5bf5f894ee98f76056769368bdc2774a5f2a80d606233cc8f70d` |
| `data/records/open_learn_dscan_ft_i20.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 56403 | `1faa058e7bc651cf20f86288d40a0f8c9e73a175068075b2dd1eb643e4fa873f` |
| `data/records/open_learn_dscan_ft_i25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 56391 | `3c799cda4c631db7c1390f9ed4becc24f671da35694b605da91eb2585b5134df` |
| `data/records/open_learn_dscan_ft_i5.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 56375 | `fed8f62bb9cc21dc13eedcc8895e67d89a07e599121281bcbe5b14afeeaae489` |
| `data/records/open_learn_dscan_t_i0.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 54820 | `b6eb421f648761806f923eabdf748f139d999ee3d19b5bf2a90c372f36cb2b15` |
| `data/records/open_learn_dscan_t_i10.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 54814 | `bd376282f88fa9854b7d0e5f6b4220f56f97f821ee227f102df2202d0cbde316` |
| `data/records/open_learn_dscan_t_i15.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, figS06c, notebook networks, tables | 54837 | `f142cef20c14ec358ffb4ff89c2ce5c8a42ec0b0614bb4323ba0c0ff9d91d204` |
| `data/records/open_learn_dscan_t_i20.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 54803 | `4461d5efb27e1e7c4d9cae0b21a891a39e6145045bdf4d8eb2a8f2cb39f55d3f` |
| `data/records/open_learn_dscan_t_i25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 54813 | `cbf2be4f0ca7519d9460d0f874c4dbbbf0c00e4b10d6ae7fe9b4c9b43ae253ba` |
| `data/records/open_learn_dscan_t_i30.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 55025 | `b292608d3a258133223f7622214fb5780462be3da07b8e86a72479a1feaa7fe5` |
| `data/records/open_learn_dscan_t_i5.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS06a, notebook networks, tables | 54791 | `9fd37038851af0c5dbfef85b8bf216862b6f6b701af3d3151b9f1120a3adea9f` |
| `data/records/open_learn_dstatic_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56303 | `5d9f6fd5414c7ac4c49b1679d190dce4f836bb5106ae0227b4ba8b6d68185dbc` |
| `data/records/open_learn_dstatic_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56642 | `b2d05ab1904e0171550e92af2f9b0bfb97d84788988fe70ea82e7643541293fe` |
| `data/records/open_learn_dstatic_s3.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56057 | `9149f7d394c2274a71662ee216f5d5df8c4365a2606da1de70d8dc4e79836269` |
| `data/records/open_learn_dstatic_s4.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56320 | `dc9469a3a2e8459e7db7e392f0895a9214ed73c4b1770256b4aa89edbe920b3a` |
| `data/records/open_learn_dstatic_s5.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 57256 | `fa954350fee43a846c75286d4969996df66194626f2692242354c5169dd85f4a` |
| `data/records/open_learn_hjitL_band.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54203 | `5ddaab7a34d8d3cfe67389c3c60f188aac851caefb542bf909ee0643d3562300` |
| `data/records/open_learn_hjitL_hex.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54920 | `adebb338fc3bf2e8bdb6923aee3762ab5be2897c8747f4f53585833010926cd1` |
| `data/records/open_learn_hjitt02.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54875 | `a138203e823959c5b723ca27fd7d51ff34acbb95b336eda912cdefe9d1cfea7a` |
| `data/records/open_learn_hjitt02t02.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54924 | `46c44daf6d0a6956351662c3122294562f440425e3bfd7284c6974a564c3515c` |
| `data/records/open_learn_jitt005.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54835 | `fd7983b0dd833791bc8a0cd1f35b350dc81a63890ab9a1087b1b3593225b3378` |
| `data/records/open_learn_jitt02.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54860 | `5d43aba2c01afc4d1c6fc7810120af501778a75714023d596b5f6fcbae08047e` |
| `data/records/open_learn_jitt02t03.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54892 | `63f3bf082d0e70e13ce66aa938c94815a6f8522f440f9233aa214b16318a4cc5` |
| `data/records/open_learn_jitt05.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55041 | `81e726370cc549b6dc10f6d2c034a3b23f10b6685891215a6ff1f65bedea8c93` |
| `data/records/open_learn_jittft02.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54802 | `bd4d649ed8b8a125b06a9ac7f92bd6d10ed82dcdda4ff34f237e103bb1371480` |
| `data/records/open_learn_jittft05t01.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54911 | `55ccddefce26e4524e1d791da0f535c0ffc7342f4d834b07d9fa3bc7b1ad56dd` |
| `data/records/open_learn_l15band_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55719 | `80e2e1c84ba5b11c8c38f173d958cd9564472f3dfacf32c035caf8e0fc5bd31f` |
| `data/records/open_learn_l15band_s12.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55669 | `9d95b2a5013f278f690293fcb90f19afd875285a81d76df916650004bf698d3f` |
| `data/records/open_learn_l15band_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55812 | `2f98bf5f85d3d0a33dfb1cbfd45bb7077392e5e624d11b169f2870eb708888df` |
| `data/records/open_learn_l15band_s6.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55760 | `ca4feec9f25d80b4c890c50e4b39b88869e1b9b41ef0dd42fff37cd82fe928bc` |
| `data/records/open_learn_l15band_s8.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55714 | `9cdba5dd4d62a7bdcb880b6c43524d72a6e75a256af93a4262c56f3103f8f531` |
| `data/records/open_learn_l15hex_i2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, notebook networks, tables | 56419 | `7807fa6bdf3ccb2d75ae15af62d04fd3867807e1c72d4af46644b33080018c07` |
| `data/records/open_learn_l15hex_i20.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, notebook networks, tables | 56445 | `fc1c34039365863369c22307cc100042ab49eab65deced6e5f34edfe19256a4e` |
| `data/records/open_learn_l15hex_i22.5.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, notebook networks, tables | 56426 | `fd5375c1c9019e4f18b680f64f9eb2de97deab3d8f224c03c1d14311e7fd6d22` |
| `data/records/open_learn_l15hex_i25.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, notebook networks, tables | 56371 | `9b9d3207b10d2c8ee3eaefbeabeceb70ed88da1c3f8bd6406e7178a58cfd42cc` |
| `data/records/open_learn_l15hex_i28.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, notebook networks, tables | 56499 | `c128cc79974ac2f9d90d95f66fe2241d600f80cc14bc72a0d430882cfbe1ad47` |
| `data/records/open_learn_l15hex_i4.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | figS03, notebook networks, tables | 56415 | `f0e664739e828bb981f9d5c88327bbfcb12c629052dec5030601fd744aa07dbf` |
| `data/records/open_learn_oband_ft_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55032 | `fda5014aafe16a62e324a326fb3983578812bcdb18d67979b2ae1d895ebe05bd` |
| `data/records/open_learn_ohex_f_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56034 | `3bd93bdd1483ce342d503386f123ad1f4fe779749694136543e64df19d47d9a2` |
| `data/records/open_learn_ohex_ft_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55935 | `67a0d4d5b0a567281edc1ad192adda0d8055037820401fef390ba992a34708c6` |
| `data/records/open_learn_ohex_ft_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 55962 | `00c2ad563614c39693690465956e44a46b6fc79c8876d99b7a19626ed99c8291` |
| `data/records/open_learn_ohex_ft_s3.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56103 | `6067b0da5b67798bd4014b1bc1b07c2ab4326a07de6918ebb8dc88ce32e3b9e1` |
| `data/records/open_learn_ohex_ft_wide_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 56072 | `6d2675b1005b0251be3b21dd16c3bbf37b308bc0e14d014501b4c71c9b20b774` |
| `data/records/open_learn_rband_a13_t0.05_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54286 | `28ed28d9d8902135f00a15c93436aba55610918c0be872bb19a05176925da1ee` |
| `data/records/open_learn_rband_a13_t0.05_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54001 | `a058bee07e22062138378a1759ca8324469c6dbef28c9ac9bca96f882485a09c` |
| `data/records/open_learn_rband_a13_t0.1_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54433 | `b99a181344d203ca203c29bc7dfa7a455a0f71f56607264eec12b9bd5457ac9b` |
| `data/records/open_learn_rband_a13_t0.1_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54106 | `84b4bf8080e91a9ec284db4c861f7983cb9b1046f07305210901bbc16d2204f3` |
| `data/records/open_learn_rhex_a13_t0.05_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54930 | `d1998aadb6b472096aa5950e0c03d3005c9ddda82173f6ce67fd62671487636e` |
| `data/records/open_learn_rhex_a13_t0.05_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54932 | `eabe75d434da6fd889d3d62542ccf813c09817124be9aa76ceb017b77a8e2ad7` |
| `data/records/open_learn_rhex_a13_t0.1_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54902 | `2e01ea01a1ee1fcbd4460bec7cf9ce0374fcf3062d2bec5e01ce5d692856b62a` |
| `data/records/open_learn_rhex_a13_t0.1_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54910 | `86d83f4e89f308b4bf2ed58dca1ee2697bad67eccc54dd1531a701d3c5408e2d` |
| `data/records/open_learn_rjit_band_j0.05.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54236 | `1abaecfcc922189d49e945970ec8afb75ee40f8c5bcdb234ba0c8d8c32682bed` |
| `data/records/open_learn_rjit_band_j0.1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54017 | `9741ff1f0d5608dabbc8d4a27f682cfdbd837bdd0d1ce7f33604fd969da928a4` |
| `data/records/open_learn_rsq_sharp_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54977 | `0cbc599ec92a4b4ad1d5e6be2c86566b2006839a4fe93ea685c43c16ceffa2ce` |
| `data/records/open_learn_rsq_sharp_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54797 | `8f7e66204656a08ca5ff1bcc6b0daa26f7f308faf5aa6afdde28cb8ccbd19271` |
| `data/records/open_learn_s20band_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54150 | `6fe68c431d57d6dffec421618994f4532eb400c9747782f60cbb5889ef268d84` |
| `data/records/open_learn_s20band_s10.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54410 | `8ff627b956a611e2849e8b241a29c753116d1436059795f31362f8c38617324a` |
| `data/records/open_learn_s20band_s11.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54226 | `c4116764d455214c6e88fa9a3d92888e02373e155e3a60499c35a142294c8c38` |
| `data/records/open_learn_s20band_s12.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54566 | `0c15e2c345945115e36dcde8c37b903e8240711ffed1a339773203fae27d3409` |
| `data/records/open_learn_s20band_s13.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54164 | `64f7c4349faa2fc4bbc75c66f8000dd08c7a2b1d2994e0815d9fdd3f7083b3f8` |
| `data/records/open_learn_s20band_s14.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54152 | `d47a9c670a9154eef00ab73347494c162b4a0f3b54c5a8b72159cd80034bd68e` |
| `data/records/open_learn_s20band_s15.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54645 | `e58c8705c9c2fd82a7427a3fea33466602f740df547a3b734ffaa81e74aed775` |
| `data/records/open_learn_s20band_s16.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54025 | `63255f7d1351fa304438484ab1a42ecd5cbf66105677ed2e397956d47120858f` |
| `data/records/open_learn_s20band_s17.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54053 | `e546431a099fa36d8c64b6b3ac4bc315b067c2e57f2f0e5bfe3c35fc73b06295` |
| `data/records/open_learn_s20band_s18.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54090 | `afee531525196df52e2169c2708349067c72313144d5a1724436aaf6fd9e0232` |
| `data/records/open_learn_s20band_s19.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54180 | `d4caaf8b9245d4f9c5860e9d36db778f716d31cdafe917284901d43b6b2d822e` |
| `data/records/open_learn_s20band_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54261 | `7ec0b4d401c5685accc78dde8a1c9d31297504e29c21341b68da83a1ac2a1427` |
| `data/records/open_learn_s20band_s20.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54185 | `fbaa0b7fbce11a72f9ad61d0d79ebc39042adcac774fe7039f79596d179dfb8f` |
| `data/records/open_learn_s20band_s3.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 53912 | `0256ce065137922d3cc943d1d15182788ac47e26d0dc0da92a22f4aba11461b4` |
| `data/records/open_learn_s20band_s4.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 53883 | `c4ab152744c8854c2356c9a98ad426db1e8fb6e44cccf08c856a0f591ee76439` |
| `data/records/open_learn_s20band_s5.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 53857 | `2ea9ed312ab0099449b35fa8313be88e040a1a7906bc5fb806d36cce3c7d4608` |
| `data/records/open_learn_s20band_s6.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54437 | `b7615f46a2ac2b79e58e13e4a973c98f9b9ba7d8093a775c72ec7122fa21b865` |
| `data/records/open_learn_s20band_s7.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54167 | `9cff283c94050950cef323d19f3a96c3ff61eb1bbbc7fe0de388b9c3fb32f7ae` |
| `data/records/open_learn_s20band_s8.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54232 | `d40abc9abf3806156bd3d01a6360294962cc1810c6edd6590c675b0b5c2dfba2` |
| `data/records/open_learn_s20band_s9.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54040 | `11a1fb5fcd713626232d5d56149ef86fa257631aef8ff930aefc56434d40687e` |
| `data/records/open_learn_s20hex_s1.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54857 | `95b5b617c9988015d5e55df433ff9320a7ab5b8e137f7400d8d1be05149774c9` |
| `data/records/open_learn_s20hex_s10.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54922 | `645dade1bc567a4094f4a7954c53cc0dd157f94f6227a383625ec3be3bafc536` |
| `data/records/open_learn_s20hex_s11.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54846 | `dcf4181cc0aafc31f91891a8cd9ecd3a7bf3edfb16f5ca9a6df5b1194c42d087` |
| `data/records/open_learn_s20hex_s12.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54851 | `8237050f4d5affe70cec9edfba82cb5aa26c5b2f206f61a07fedb66eb6aba71a` |
| `data/records/open_learn_s20hex_s13.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | fig1, notebook fig1, notebook networks, tables | 54908 | `edc04fa031311c73fc4823fcb052f34f5b6de9e7beb37ce8057e9277e0823447` |
| `data/records/open_learn_s20hex_s14.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54859 | `bbbb143ac94b238bdf74f4803ddbafc18e168f6ac2492a31a7c65e0c58e489f2` |
| `data/records/open_learn_s20hex_s15.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54900 | `ba801d78ccf41de9b029da23accd0839f075a6637796f3a5af7eb72e1b6e14b0` |
| `data/records/open_learn_s20hex_s16.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54828 | `5b4deb69180c9c3099ae654a9766e9b904af20f2de57c2d912293d16d0701a55` |
| `data/records/open_learn_s20hex_s17.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54871 | `2a535895391bc4d7f2e1cc691cb481cf7ff66e0c798daa66d9c0b3193609e86e` |
| `data/records/open_learn_s20hex_s18.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54891 | `2ca07bc14fefd666fc013d843aad8dcd428eeea9e7aa79a8a70ee2fe9f60e97a` |
| `data/records/open_learn_s20hex_s19.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54836 | `b8fcd28ef53b0ecf57cd552ba021c1c40a9ac7f951ef02c290bccc5f9dadecb0` |
| `data/records/open_learn_s20hex_s2.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54904 | `92018f70c1aaab286d3de68500603a7ccb7215be9805f1354dc5d509fb15072f` |
| `data/records/open_learn_s20hex_s20.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54858 | `bad878dbb82fefce1c50507c62203e2de653a4a7bf19e5b5c0c603bfe434d3f1` |
| `data/records/open_learn_s20hex_s3.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54868 | `1f9199dc8ae57dfff357520aa3ccf40930001c61076d4160343639b12632548d` |
| `data/records/open_learn_s20hex_s4.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54883 | `d263aa1822f4aaf3229c7799c3e39d280452454971f69ba4760f5bb0c1bef307` |
| `data/records/open_learn_s20hex_s5.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54834 | `809f39365d2fc05a7936002fdeec9fc407ca3ce2018ff943b204fe0781febf80` |
| `data/records/open_learn_s20hex_s6.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54822 | `ea3fa27abd34e0c1d092ed1280d3a3baff005bb2f207ab896d03a4f3770b290a` |
| `data/records/open_learn_s20hex_s7.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54898 | `4fb00cd84023af5db27c83db6a0abbc65b5cd197baea3b5d9b6fc414bbdb61ae` |
| `data/records/open_learn_s20hex_s8.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54884 | `ac1d11b5ac1fa287e1653937eed13d3dc553140804ec4ce502689f690cca9c93` |
| `data/records/open_learn_s20hex_s9.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 54899 | `d5df8580e9fc44ad6ea2e4255b1d36c49271e4a1450a8130ef897757818af777` |
| `data/records/open_learn_stopped_runs.json` | learning run: arguments, checkpoints, translation average of the learned connectivity (private paths removed) | notebook networks, tables | 2806 | `03852e01d4a8e5c0ff422107b0158c3df94dabab7ed9bad3ed1131a5004af6c2` |
| `data/records/open_map_gpu_hyst_disc.json` | pattern map or onset ramp without plasticity | listed in RECIPES.md | 760 | `045818cf5b807f3255fbd34a3e7b8fc97d9254e4d953296c34549328a4bd4a82` |
| `data/records/open_map_gpu_map.json` | pattern map or onset ramp without plasticity | notebook fig1 | 19085759 | `0bebd3726c6025443963f06d05a2db08a365094ebaae13403473171728dff91c` |
| `data/records/open_map_gpu_map_disc.json` | pattern map or onset ramp without plasticity | listed in RECIPES.md | 9375992 | `7e305459a88fafd0947821382a8b4b970f7380336ce7a171afe4b08eac33d928` |
| `data/records/open_map_gpu_ramp_disc.json` | pattern map or onset ramp without plasticity | notebook fig3 | 171432 | `054fa479856753a40014e5a47c97553d598968cbec825713297297a719174f08` |
| `data/records/open_map_recipe_allseeds.npz` | pattern map with the single recipe (adaptation and bias) | fig1, notebook fig1 | 11409550 | `c87196db5ff225ff06c7cbae0ed6b0a27aeedeb478e58f0d874400da76e308d8` |
| `data/records/open_map_recipe_ext.json` | pattern map with the single recipe (adaptation and bias) | fig1, notebook fig1 | 11282812 | `9ba05f175b82c16a2f945c6d77233bcba9dba52c42456026d24d3aa72542a7d3` |
| `data/records/open_map_recipe_ext.stdout` | pattern map with the single recipe (adaptation and bias) | listed in RECIPES.md | 2793 | `030723abe8d4135aef76228c3a9a4161d94ac6b3c5351b625d971792a9c491f6` |
| `data/records/open_map_sigmoid_recipe.json` |  | figS01 | 10434426 | `a8a80d4396d13aa7024496c67c9a696a8e6b5a917d911a814ce14ef42d06177a` |
| `data/records/open_maps_L15hex_s21_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34627 | `60440f67087c98e7eaf5660dd261fd49dbd529fb4c4c51609b5f4296504d4aa6` |
| `data/records/open_maps_L15hex_s39_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34668 | `198011c3ee6efc3d5eed93f9f5520ddcc3308987eb6034f28a73071efc0e8482` |
| `data/records/open_maps_dhex_ftsix_s1_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34458 | `80ce049c0075b21cb2a474991a7453110c74272a2fef9ebacb1b4699e8efc9d1` |
| `data/records/open_maps_dhex_ftsix_s2_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34481 | `fe6d66dc8f1dd13385a68644fa9ffe5cb52a66008c8c3e0441743a13cb4a683d` |
| `data/records/open_maps_dhex_ftsix_s3_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34595 | `f2ebcbe52b2812d41a27791180d667acf8c297990bc2162066b36309e8a7a966` |
| `data/records/open_maps_dhex_t_s1_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34559 | `e1d06fe1cc1216075658dc6b51cbde583b61053feba5831e5c5d060324147863` |
| `data/records/open_maps_dhex_t_s4_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34548 | `2ce73cdb791b233555fe898f82e104cd81ac6789646438bfc712f663c9dbb2d6` |
| `data/records/open_maps_dhex_tsix_s1_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34529 | `b034be586c4e6fafadcfd72965c40f6fa484011a9083106d3fa15b25e132af26` |
| `data/records/open_maps_dhex_tsix_s2_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34518 | `fcaa5148eacbf7ae507a3e6539cb153f22202e94a4ce9840b1a4120ae5a19e5f` |
| `data/records/open_maps_dscan_ft_i10_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34324 | `9b5fffea04360fbbebfe00cf3fd063f59479cee5952a2d14adc23facec25c3d2` |
| `data/records/open_maps_dsixmore_a13_t0.05_s4_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34664 | `307fea04b5748b8313f23b98dc2082716453a362ba778624c971fc45ab9c3fda` |
| `data/records/open_maps_dsixmore_a13_t0.05_s5_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34631 | `d7adda26966913397e0ea665de3d20f63f15646240776b23822ff0937ff78165` |
| `data/records/open_maps_dsixmore_a13_t0.05_s6_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34687 | `ad4140675f8ad1536654054ae8143a510033ff6db96dac41a6280505d0e42060` |
| `data/records/open_maps_dsixmore_a13_t0_s1_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34031 | `1450ae4bfc6bc00cad16a80fd2f9b3f053799268c240554a88b5252906d738e1` |
| `data/records/open_maps_ohex_ft_s1_W.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34478 | `f0d731c6562f39e51d88a90155b1b1d4bbd895ae0657b1a9992b51b12ed6939c` |
| `data/records/open_maps_ohex_ft_s1_Wbar.json` | response maps over the phase torus of a learned network | listed in RECIPES.md | 34297 | `d1173b004d2908fae7b7d1f2d75ca8be4f1c3c97ba12d840c0fa9cf2aa69b0c2` |
| `data/records/open_patterns_spacing.json` |  | fig1, notebook fig1 | 3866237 | `69eaa7293c64ad9bb9f3b9bebf4cf978da4364bcb7525e68298e431c2e3d7355` |
| `data/records/open_phasemap_L15hex_s21_W.json` | phase map of a learned network: similarity to the centre cell | fig4, notebook fig4 | 1741 | `366056519988af51f77979973b4b2103c134548517751290ecaf766c584af5ed` |
| `data/records/open_phasemap_L15hex_s21_W_image.npz` | phase map of a learned network: similarity to the centre cell | fig4, notebook fig4 | 58796 | `fcc663908e26107b50dc9f7d9a51ecafe6da03c5506e019447898dc6a46fc98d` |
| `data/records/open_phasemap_L15hex_s39_W.json` | phase map of a learned network: similarity to the centre cell | fig4, notebook fig4 | 1729 | `d7d54c074106cb701ba6f953dfe7b72fb15c624c6feda72d15bd21910bd321c2` |
| `data/records/open_phasemap_L15hex_s39_W_image.npz` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 58123 | `d2348b1be29b5049cebb6ecbbad7515f2b5a6f41c369e781bb78cc2286df20eb` |
| `data/records/open_phasemap_dhex_ftsix_s1_W.json` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 1745 | `38a48e8e285891e0d598f818ebc2fbf9ec0c7e28dd9fd6e5d0940b3ef2620d03` |
| `data/records/open_phasemap_dhex_ftsix_s1_W_image.npz` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 58587 | `d560bfebb6eb1034420b45ccee31bae68475b7afb636c0e4b517e54fef2561ec` |
| `data/records/open_phasemap_dhex_ftsix_s2_W.json` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 1740 | `b61ad5dbc235709192ec35a038bb4a0e59f7c79e7a7cc481d1c30cff1f81d311` |
| `data/records/open_phasemap_dhex_ftsix_s2_W_image.npz` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 58415 | `eaa11bf5c652ca5aaa3df661a684ff68296b58268e49c3b5282c5f700f820a25` |
| `data/records/open_phasemap_dhex_t_s1_W.json` | phase map of a learned network: similarity to the centre cell | fig4, notebook fig4 | 1743 | `c5c49d52eb220842be712facb9a786da720420a8a3dcc82f233ecffe29100a39` |
| `data/records/open_phasemap_dhex_t_s1_W_image.npz` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 58794 | `47c1733130523466909c74e94f22eb62e6451a1d7d03bf4cfb26b7450b5da12e` |
| `data/records/open_phasemap_dhex_t_s4_W.json` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 1747 | `5e7ac944b3c2d41557d0a74a9d36d0179b3ea0fc7c9078088391ff4acc00a22f` |
| `data/records/open_phasemap_dhex_t_s4_W_image.npz` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 58758 | `cf25dee96b1390219838850f71d6a488c438351d62c8e9bdc72aad5a548a9015` |
| `data/records/open_phasemap_dhex_tsix_s1_W.json` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 1743 | `8c90b7c5b070b1708d3aee75acfb26196403f37f98ea1cd6b4c03225c3f15f83` |
| `data/records/open_phasemap_dhex_tsix_s1_W_image.npz` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 58372 | `a7211a33b4b0de9bf777a108a77b58a416b905b980a203692ef8f8655c7fd155` |
| `data/records/open_phasemap_dscan_ft_i10_W.json` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 1722 | `42e6a8b276901bb8165a55b74ecfc582a0eb9c6b30033444779e3e64ce6bc9df` |
| `data/records/open_phasemap_dscan_ft_i10_W_image.npz` | phase map of a learned network: similarity to the centre cell | listed in RECIPES.md | 58442 | `94e9e7dbc578e63f256856bec3819aead84d55e5d65178466770f774082409fd` |
| `data/records/open_place_L15bandR_s21.json` | placement test of a learned network | figS05a | 10904 | `15f9f2f88a24f3b5c0c06393e689673094405a66452086f1f06bd375d5c0152e` |
| `data/records/open_place_L15bandR_s22.json` | placement test of a learned network | figS05a | 10903 | `e9c8d58e46ef7a234e50b2edb3fe70b9f7a4410f03d6cbf49d45e60bf4ee1130` |
| `data/records/open_place_L15hex_s21.json` | placement test of a learned network | figS05a | 17343 | `e3e20c204e06dc7fdcfdb067ad3d4f7a694ee292c809fbbd921efb9700efc13d` |
| `data/records/open_place_L15hex_s39.json` | placement test of a learned network | figS05a | 17242 | `4d73c37234bf68ccb696bd08c40f31c194930fed44c3cd149436afd8b981ca91` |
| `data/records/open_place_dband_ft10_s2.json` | placement test of a learned network | figS05a | 2744 | `6aa46c1cbe17dfe462799ee1318ed8a5cda794360386d8a93c17f622278ddc55` |
| `data/records/open_place_dband_ft_s1.json` | placement test of a learned network | figS05a | 2492 | `10b858562cb70744a7572d0abe6ffb94f6f0fcd1f5714e7b90c24f3224495ea4` |
| `data/records/open_place_dband_ft_s1_tracks.json` | placement test of a learned network | figS05a | 10585 | `3e2b77a744ec8ce717a4eeede966c6f05c6a5cf15504d2afb23c31e7b0793558` |
| `data/records/open_place_dhex_t_s1.json` | placement test of a learned network | figS05a | 2803 | `d12aef482d9101e1a203b2df98fc5aa6cb670e2f53a4b052e372eb30112eaca6` |
| `data/records/open_place_dhex_t_s1_core.json` | placement test of a learned network | figS05a | 1890 | `8e49fff94244234a5866c25fa943e8aa5382f36ab637dd40d45dea8499c3f3e4` |
| `data/records/open_place_dhex_t_s1_rim.json` | placement test of a learned network | figS05a | 1884 | `d7fe36c59cbae413d4b420923d0e861b9f634f8903a9a810d9ccb6eae20eb27a` |
| `data/records/open_place_dhex_t_s1_tracks.json` | placement test of a learned network | figS05a | 17380 | `13de1e7fd93e561f4618344f20a49e6f7620be7e19f1b43e0d203dea8dc70688` |
| `data/records/open_place_dhex_t_s2.json` | placement test of a learned network | figS05a | 17289 | `207763bb20c43664397df5e99be26ba08f1cf1fa2e623da28a3e3bef3df2b006` |
| `data/records/open_place_dhex_t_s3.json` | placement test of a learned network | figS05a | 17252 | `34fc78236535a1f0f950a09db82b6b69c1b949b9d73d65a736e0724427ec0dea` |
| `data/records/open_place_dhex_t_s4.json` | placement test of a learned network | figS05a | 2843 | `348c62979d1c9d556c9bbf10928088e38ecbd476a5a2b989b8bbeb42a0367a81` |
| `data/records/open_place_dscan_ft_i10.json` | placement test of a learned network | figS05a | 17235 | `fd707f19ea1b5dc017af02d8f430da86912ea4f81075b7a24000851b078ff90e` |
| `data/records/open_place_dscan_ft_i25.json` | placement test of a learned network | figS05a | 17378 | `a4d99cf15cc3a1304b1e656425a5a9f5bed122e8224201d36b84377c4fa115d6` |
| `data/records/open_place_dscan_ft_i5.json` | placement test of a learned network | figS05a | 17396 | `1345fa27b0a110c104366ec9ee791d471e83a2cd12691582b2ca3dfc7ff8a5e8` |
| `data/records/open_place_hjitL_band.json` | placement test of a learned network | figS05a | 10885 | `c5e0841a7d486cb9bdb4534671d471bb1081139d157a3d88f6d19d4db292ab22` |
| `data/records/open_place_hjitL_hex.json` | placement test of a learned network | figS05a | 17393 | `3e6aa9c4f10a263f84ee667e0bd690aa3c2ff24e658070fb90dd3ae91ca8023d` |
| `data/records/open_place_rband_a13_t0.1_s1.json` | placement test of a learned network | figS05a | 10938 | `2d96c0ed1ec7e07f25c735af5734028e0a258025f0ee066a9fa2028553af2657` |
| `data/records/open_place_rband_a13_t0.1_s2.json` | placement test of a learned network | figS05a | 10913 | `443b6c209cb9dbef6a5d55d1c4d45d2935aeb38618d6c0cae29b535a54c90742` |
| `data/records/open_place_rhex_a13_t0.1_s1.json` | placement test of a learned network | figS05a | 17463 | `8e5a24b96a1d7e621536596f0c37f88641bb5d89edaa1a10be0690b1239e3d0f` |
| `data/records/open_place_rhex_a13_t0.1_s2.json` | placement test of a learned network | figS05a | 17450 | `eef82fb3a47f7a3fc1ffcb0eb09b4677d0b0ecb6d34aeb0f38d1a5dbd81e3c72` |
| `data/records/open_recipe_probe_m0.5.json` |  | figS06a | 82605 | `836f439d2a79cae1f732409ebd7e09738ff6936f4a54217922652f742a411fae` |
| `data/records/open_ringmaps_L15bandR_s21_W.json` | phase map of the ring learned from bands (private paths removed) | fig4, notebook fig4 | 16390 | `2bd8f0ee9295e3327206feed073e444ef7803908ab1acbfaea2a2caa3f4cd26d` |
| `data/records/open_ringmaps_L15bandR_s21_W_image.npz` | phase map of the ring learned from bands | fig4, notebook fig4 | 358008 | `f8b7509e031f429a1550af457c65d53f49c89d8402dc9b8386fc43d3927da6d9` |
| `data/records/open_ringmaps_L15bandR_s21_Wbar_image.npz` | phase map of the ring learned from bands | listed in RECIPES.md | 318865 | `c15ea425425084917e081619a9e33a4b174a85c1f003dbb4bc0a269a96edad68` |
| `data/records/open_ringmaps_L15bandR_s22_W.json` | phase map of the ring learned from bands (private paths removed) | listed in RECIPES.md | 16351 | `b1874006725cae176a6c92f95441d6fae304461c9d52d657a9bba43c119c5754` |
| `data/records/open_ringmaps_L15bandR_s22_W_image.npz` | phase map of the ring learned from bands | listed in RECIPES.md | 362292 | `a8309b8b3207dea3db10f405fab76fb5ecfbba1df0ac8749800cb4ebc45200d7` |
| `data/records/open_rotation_probe_disc.json` |  | figS06a | 29922 | `f45397ca6b709e5344216e27a53e7e06f2b1df48c5741f69a7afeb8800f7c8ce` |
| `data/records/open_rotation_probe_disc_ell05.json` |  | listed in RECIPES.md | 29690 | `31659a603d1ec17ad35eef6e5c5f514e84eafbb3f4a04b997db65689dbd866fb` |
| `data/records/open_rotation_probe_disc_six01.json` |  | listed in RECIPES.md | 29680 | `798979e19c373c9737905b10ffba991f86e46e098408aa3418535c0188b01000` |
| `data/records/open_rotation_probe_disc_six02.json` |  | listed in RECIPES.md | 29622 | `576d5018140738425738846f380f803c97ee6cde2e9e9d870a97487fb4d132f6` |
| `data/records/open_rotation_probe_rotm2t0.1.json` |  | listed in RECIPES.md | 29940 | `5270783d9c38f6f278c9762406d83351437af77192a325a1143bcc24c2dee6ed` |
| `data/records/open_rotation_probe_rotm2t0.2.json` |  | listed in RECIPES.md | 30095 | `1ff9e3a3a10c515813c39899fb1f4041eef2b060470d7b7cba8273615c15f454` |
| `data/records/open_shift_sweep_L15bandR_s21.json` |  | listed in RECIPES.md | 1004 | `4235b807fbe1eebc354f3c68b393fb1adc65a312d34cab4003fdbf1f94516d45` |
| `data/records/open_shift_sweep_L15hex_s21.json` |  | listed in RECIPES.md | 992 | `b5d8a8242028e92b6fa3c9f5a144d9f59702d7eff4bd790c23e39a8afc75462f` |
| `data/records/open_shift_sweep_dband_ft_s1.json` |  | listed in RECIPES.md | 581 | `8dfada9fc03f5cc19d78dd26af7ed2454217c9ea29c7b7364015d93df8672e26` |
| `data/records/open_standing.json` |  | listed in RECIPES.md | 12090 | `42f72ed77794cf62e726d85268d3887f1f6ee8c5840deca18a510d232a71fa12` |
| `data/records/open_static_test_dstatic.json` |  | listed in RECIPES.md | 1188 | `28c7b4ecf86ed467a9fdcd7259c54f5bfa86add131813cf04bf573a61af17251` |
| `data/records/open_static_test_dstatic_v2.json` |  | listed in RECIPES.md | 2360 | `799cae2e274026d8159c870b639629a4bc44ae5df986e411066cfe3692cbae17` |
| `data/records/open_test_L15band_s21.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11859 | `fe66db5715ff291dda6ab727d58770378ced7c309fbd1aa338b7bf36bf75c5d0` |
| `data/records/open_test_L15band_s22.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11833 | `809f1fb144b8b0463999b10cd9106b1d1f0341fe7f4061dbc5dccd656fc425e3` |
| `data/records/open_test_L15band_s23.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11853 | `b76a8e9ce31c14f79c11ead8a444cc2767025851aaf0cfc77394c15d5fda9fc0` |
| `data/records/open_test_L15band_s24.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11875 | `e39e2882f40edecdcd6ce5e948dcef36778f8eeba3ef9d8323fb4d180339d7ca` |
| `data/records/open_test_L15band_s25.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11865 | `42de188576a7d7d79d429f18d5e65043335c7fe9bef58317cc6dbfb47e12dc83` |
| `data/records/open_test_L15band_s26.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11903 | `107526d8013953598419d924f3f5fe0487c43396774dfb27172ec73e750dc925` |
| `data/records/open_test_L15band_s27.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11887 | `2f4cf6702cd4e3b2fb9f466d730246294a92a6366c5874813482c4e802bb14fc` |
| `data/records/open_test_L15band_s28.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11844 | `f35e454ee1f9c1e0d549023e473e99e78ed442d6f29ae6125c153ab8e916ddd2` |
| `data/records/open_test_L15band_s29.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11867 | `ce142af27a35f0d12b83100d05ec2f2b5418241db4f0d124239a3795bb81e069` |
| `data/records/open_test_L15band_s30.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11805 | `38c2867631dc1c1b403dfb401e19fe2e3060203945790cec61df6a7044979e54` |
| `data/records/open_test_L15band_s31.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11874 | `4f32685b36fa68b7bf6a2910b7c1fa367be26289556f9ed91ac6c14e8d5d47cc` |
| `data/records/open_test_L15band_s32.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11835 | `35f199ee1161a766f14a72f9dd03edd991bb7faf1ef89df6774e1749bb62f49d` |
| `data/records/open_test_L15band_s33.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11870 | `a0b4e026e1f8e60bfd334719e1515ab854cc0a5ec47274c8ad2b854fc4b6ec7d` |
| `data/records/open_test_L15band_s34.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11847 | `f154e4bae0c6a5bb423892e5d07a1fbe89e25760c3d7c5fee6ca2d2db782ebca` |
| `data/records/open_test_L15band_s35.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11877 | `e96a39f0908977cbe2852a2afcf1f9a03a3241d908e82c9ccdb2f8a4dea46ef7` |
| `data/records/open_test_L15band_s36.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11855 | `8418bc8f0fbe1e6010aefd33d79b07757936902781970f3a41cebf2b3823a9f5` |
| `data/records/open_test_L15band_s37.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11794 | `5f02837b35acbe890e09f6d29936e00224a40d0328bb8940b00853f771e7cb1c` |
| `data/records/open_test_L15band_s38.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11900 | `1890d96c4430cb0d2f94d9571c47194ca8fbe264977a62bfe05adce6c5c14ce2` |
| `data/records/open_test_L15band_s39.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11853 | `d096e5ec135582ebdd665dee1c7b2f872b0c2a9f42b2e004eb97ea80da3e343e` |
| `data/records/open_test_L15band_s40.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11820 | `50ff8531f3e3548d0ed9195a80c7089e2d252f8c019b2dccc26f3f40cec854a9` |
| `data/records/open_test_L15dt05_s21.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18415 | `0b87a984e93fb27c5027c87eab52cac8350fb00c857a31b88e4121a5c89bf71e` |
| `data/records/open_test_L15dt10_s21.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18585 | `d7e81cba0dd6fc7c63e6adaa77d76920d9513b620970fe2d0ae07e847e6893c1` |
| `data/records/open_test_L15hex_s21.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 18630 | `7fcea0321b9f29109b0e33a90bdaab7cdd24df342c8269ba9a34f739e7035220` |
| `data/records/open_test_L15hex_s22.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18402 | `72e41f0de0a15bd039b6d63958a894ed010ef78bde77fac9f15d6b12356a65a9` |
| `data/records/open_test_L15hex_s23.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18588 | `da64c1c24ea4f587b7cbfffe3526129b40c71088d4c4f06f0b0b61396c369c96` |
| `data/records/open_test_L15hex_s24.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18579 | `60c9d1d4ee267b7c1dd71f803930212c260eb12b86829af170b87c2320cd8d6e` |
| `data/records/open_test_L15hex_s25.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18700 | `1554d24f4cfbc347e6a40eeb8a995b4d2cb17d2eb9c051427f10c92782e52d6a` |
| `data/records/open_test_L15hex_s26.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18616 | `a3aaf0ca343cf50e27831236cdf9b3712c9d4c3c5868fc1d77c55025d991ae72` |
| `data/records/open_test_L15hex_s27.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18425 | `cb97f166db919dedb75c3ff12026aa3ee535b53bfd1e37d14821ffcf3a06d1de` |
| `data/records/open_test_L15hex_s28.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18602 | `383950be8ad0c2bac3740cce2822d5b07014ed66e678e0813ff8c791d36ff537` |
| `data/records/open_test_L15hex_s29.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18593 | `d40cb5e63a416f093c546d910955c0c38fad632450f7e86d4d23f93ffa8265de` |
| `data/records/open_test_L15hex_s30.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18597 | `52d7a19a2363c654962e4c841eab8527d9f265e0f9f703ed3cf9acd51303086b` |
| `data/records/open_test_L15hex_s31.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18623 | `ccb0a88fb53c4f4415e3fbbe7efbc53cb4e22aa46bf2c6d470968b0c4424461a` |
| `data/records/open_test_L15hex_s32.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18630 | `2ea3cfd7dd6f40ffebb3f83612312855dc6a49bd22331de3684af859a0465ae5` |
| `data/records/open_test_L15hex_s33.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18395 | `4415c0afaee7738fb2a1f67909e9f398b551c001f0e11f648dae1319bfacec2c` |
| `data/records/open_test_L15hex_s34.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18584 | `d277f27607316a3db69b720fec1785f28765248abcee625eef1c8733cc8e1a82` |
| `data/records/open_test_L15hex_s35.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18619 | `5a9b0217c3f00e3e7c8445c27233542b33798cdf59962565733fbdb2a6bbd2a6` |
| `data/records/open_test_L15hex_s36.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18598 | `e79badb123af05f67bc1f53132f50cb3ebf79b8aa4b27eb210525490445423a0` |
| `data/records/open_test_L15hex_s37.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18624 | `8381b7d14b1cb41aead91519253d3c522b10443ec4047b1ae25bebf357b50eed` |
| `data/records/open_test_L15hex_s38.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18639 | `6617081d1c57f87d3e20d0e1b37402a2e572a57ff333d063ebd35046b8eda04f` |
| `data/records/open_test_L15hex_s39.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 18667 | `b9d048e5611fe0fc67d7ee0dfc82e57bb2877cc968c6c9fdce60929d54fdd615` |
| `data/records/open_test_L15hex_s40.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18594 | `2f436b53069c60c1c787f11234548c3295a595babe2b076dec5d0d9e2ebf4892` |
| `data/records/open_test_L15hexb0.3_s21.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18604 | `2ab47d0b6554f43e340f047d7ea80d7986a12c0bd8c33840e9c88a5434e739be` |
| `data/records/open_test_L15hexb0.3_s22.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18666 | `bdcf3bc512150878fa499097cd6dcdd7c326a8a83cab54e20cb231964b9d3ed3` |
| `data/records/open_test_L15hexb0.3_s23.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18525 | `0ccab96abb09a3cc3d871a7fd3d1b046a99df94946f781f6210ca642c75cfe0d` |
| `data/records/open_test_L15hexb0.6_s21.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18598 | `e983bb145397944735a2bfc1b6c481bc124f31eee9166506adfb8d583a806ec0` |
| `data/records/open_test_L15hexb0.6_s22.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18425 | `51a08c16df636938ba5e3204ef1e0cfca2418790db870eeae28c902bf344fc29` |
| `data/records/open_test_L15hexb0.6_s23.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18636 | `5bb23db51fbbe8cf3ce58cdf82eb8cfcf579d4bd64a109625a873b6d422d1116` |
| `data/records/open_test_L30hex_s25.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18546 | `e39e3cccf14094fc0876cee9aed7393e5e9b57d05fd2ca144e62044bbd01709e` |
| `data/records/open_test_L30hex_s29.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18599 | `53acdce338932533a11d33a414c1b3bdc32615d2f1f61191385a47a97dc33981` |
| `data/records/open_test_L30hex_s30.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18546 | `7079f0335255eea828a42fdcdbc0e37029955c3f7df737accc700a15bc908473` |
| `data/records/open_test_L30hex_s31.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18620 | `77644f22eb907c36e9931618f7d9219c1128c1f0389e4ba6e2d4833612304a60` |
| `data/records/open_test_L30hex_s36.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18619 | `a99d215673854217f93d03f069593412829354c75d24dd9ede57aeb95e6d5afe` |
| `data/records/open_test_L30hex_s38.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18700 | `0e8f532e3bff9e28d27b8baa8a4cfa1e58a8ee21e6a678a3eecb2b9544709f2a` |
| `data/records/open_test_L60band_s30.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11850 | `cb32ffa48f0f00726b92330dbd1bd7f693e6ab98ca7ddafdc553fb735db887b5` |
| `data/records/open_test_L60band_s33.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11845 | `6188455c1cb5fa6778c853d2a855ae4f7f3241a1f7ccdc5f6d39e24d67eac769` |
| `data/records/open_test_L60band_s36.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11865 | `9f6e0e4739ee4f0e775b7167226fd3c5d35d7bbf40ccb28f12454386369f072d` |
| `data/records/open_test_L60band_s37.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11871 | `59489277004bdeef7e884d0ddadfffe78586f2265def290a38b2f8084d76c13f` |
| `data/records/open_test_L60band_s39.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11869 | `4765633eccda574d8f1529227fa68db60052170196632a5d665d8c148280af65` |
| `data/records/open_test_L60hex_s25.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18555 | `69531d13f442ef39bd40d887fb54288426036b37847c0d57d069b5ca7092fbc5` |
| `data/records/open_test_L60hex_s29.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18568 | `18a505d314d23059241faf261960ba3b70a480064f8e55a11311cc70c4369486` |
| `data/records/open_test_L60hex_s30.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18578 | `3506e75ae77de3dea0d4d2246edf17f487abf2b54e33c4491be58d60548e7223` |
| `data/records/open_test_L60hex_s31.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18588 | `faaf14981952692ff7f1380b52dc7437be343fc5f1bf4becc49bb573199c0fd5` |
| `data/records/open_test_L60hex_s36.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18629 | `f430208c51e9f0886fa948965e02c0d273fb4f870c51a8ccc839ff4a55a06609` |
| `data/records/open_test_L60hex_s38.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18695 | `fac2314d02350311b1ae0a7d753c1fb55dd0dd429319b87864401326c84ed6b8` |
| `data/records/open_test_b15band_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11866 | `84c0f9a68b88d22c8523850bb42f61085b70f14dd1544200c93bd5809d070632` |
| `data/records/open_test_b15band_s12.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11878 | `c805a93a02de73a047ffa19cf953ef4afdb087898dbe0327550a98192567021c` |
| `data/records/open_test_b15band_s13.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11875 | `32199f17e08b2d361f65cbaf02c9176c762daa2d060def9d6da8d54551bd79b9` |
| `data/records/open_test_b15band_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11838 | `891bc3fec8ee2ad9d4582423bcd8ba3e31071e485523540d668f5cd2c2ea20ac` |
| `data/records/open_test_b15band_s8.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11880 | `de7e8bfb372dc520bd2d85d1fe488fce530026def92192b13e793f49f90ee719` |
| `data/records/open_test_b2band_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11877 | `f07d36b5fda8e4dca3c187b36051339392ac30bc355d0548dc6f43a6e289d2c9` |
| `data/records/open_test_b2band_s12.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11890 | `4641de802ad9e63b4202675b1329b73e75dc44f6104aac1a4d66737e2881edee` |
| `data/records/open_test_b2band_s13.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11841 | `ba1523c2d315bbe2068669f6e97bad0ea5ed6f9e6379bf3946d0161cd777791c` |
| `data/records/open_test_b2band_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11864 | `d78519b1868ff199c726809186fe67ab07cbfccfeac6558bfa7fe18c7c34d35b` |
| `data/records/open_test_b2band_s8.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11848 | `5cb504b47c5f9da2945765e012bf14129a418e4fa2d761a2311ff4b8d82dc794` |
| `data/records/open_test_dband_ft10_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 11808 | `d04532dcf90f92360c28b1fedd751d666dadb488bd218ed0737c10b91ebd1ca4` |
| `data/records/open_test_dband_ft10_s3.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11803 | `b8ff84f41ad3034a8adc388b2dcb137fb9622bee831e361020f681855ccec461` |
| `data/records/open_test_dband_ft_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 11511 | `8be74fa88e5b5205c6ef6f53f68ab32ff3570ebbba68b1b72ab78e82a4def40c` |
| `data/records/open_test_dband_t.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11667 | `a5791cd389773169e074db8d8d82c2f94f359d247b411eeecea36b152ab27632` |
| `data/records/open_test_ddir2_R0.4_e500.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 19594 | `edb0c3117fc7989aba3600d7cd527556c64b0094ae013201f125b363f5e834cc` |
| `data/records/open_test_ddir2_R0.8_e500.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 19761 | `7d9fd16ca760775413052ca0008748a7c45d9dc67d20cdaaa146ef41c0823334` |
| `data/records/open_test_dhex_ftsix_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18446 | `fee5400676ec3c894f3d0422a4453309ec13e15bf5be68f3320a8a645c3dd614` |
| `data/records/open_test_dhex_ftsix_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18487 | `e3cbef0737e51e25a794b8ae57fafbee4d21c4c30420945b756105e3664261cc` |
| `data/records/open_test_dhex_ftsix_s3.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18487 | `c7260153c2f77fb0013b8cc97cc2296cd5610b326be32e1e47fc61f0e8bcf49c` |
| `data/records/open_test_dhex_t_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 18616 | `a6f9aaa956c6cf2e18a0a2e7d339d81f750aac9182599b8b6dd61cda610bbb1b` |
| `data/records/open_test_dhex_t_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 18502 | `33986bc0f0f98bfd79f9ba3610ad66d15b5986124e3e40738379315e4dbe6e4a` |
| `data/records/open_test_dhex_t_s3.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 18500 | `495d48da8d6039b598fde29f0c939d1b0443ec776d6db917dfb43cb3c6699192` |
| `data/records/open_test_dhex_t_s4.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 18552 | `507ad2d5ddb4a66054a530e47d5c9ea11bb1447bccfb136773aa903ebc5acd0a` |
| `data/records/open_test_dhex_tbig_i15.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18562 | `247ba0fc572b4fa17b871e65961cfe1407714a77bcb83f9c60cd2904f4ba5896` |
| `data/records/open_test_dhex_tsix_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18479 | `5a024fe01f9722f57c9484c2210f45c10232a1911b2887b1eba77d1639854db2` |
| `data/records/open_test_dhex_tsix_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18436 | `f0e6bc772e0bdf0287474a59307a566b5b1ff5927aea76eb77957dfddd549260` |
| `data/records/open_test_dhex_tsixbig_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18407 | `e5ce1270b9b109f3ff24de6cd6014d97fa756c9372635459776f9cd7a152f77c` |
| `data/records/open_test_dhex_tsixlong_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18435 | `abbf9ebb8f7330cf25b53e863ac5d4a48021c987229a81e51cd9210837b370f7` |
| `data/records/open_test_dscan_ft_i10.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 18477 | `3d2cda15f73d69751e9a7b8f06f973b4172c98c0535e16309b73ff6b08e87e0e` |
| `data/records/open_test_dscan_ft_i15.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18562 | `a0a85900be7452f4130ebf16db7bddaf2ce11c042ed1e04233696316ed6ed956` |
| `data/records/open_test_dscan_ft_i20.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18591 | `07290ea0a3fb5e7e8585a1eb490065f8e4b72f62768b36c404c5310904c516b9` |
| `data/records/open_test_dscan_ft_i25.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 18547 | `069ad7c73bd65514347fdf8a13d8d9444962f26ca4261d2a431d3f3c01dfdf75` |
| `data/records/open_test_dscan_ft_i5.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b, notebook networks, tables | 18675 | `cc669dfd745364c1a0641b9b7f3ca6dff83130c284e5e05554d11bcf4234038f` |
| `data/records/open_test_dscan_t_i0.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18632 | `aed9268f29d4d21815cbb8ac0c865eb0f9398c3bf7e15c7c2856244c8ac86836` |
| `data/records/open_test_dscan_t_i15.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18569 | `df4665431cf6dc08bdb361bc0689c110aad20d33fcb8668f8fec7dff72922e8a` |
| `data/records/open_test_dscan_t_i30.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18527 | `762c32eb7e6168baf9c797a97d3800b7b2403086a04c0d71e46ef53cb3edbbd1` |
| `data/records/open_test_dsixmore_a13_t0.05_s4.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18490 | `1c956bb29fc11f31256386702476619553dbcc2101c8ecfdbbd2aa6e6e9ab4e9` |
| `data/records/open_test_dsixmore_a13_t0.05_s5.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18488 | `7c8e0559547246b6203d03cc33000618fd44f02545d75078bd473d52b2678a9b` |
| `data/records/open_test_dsixmore_a13_t0.05_s6.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18554 | `9ccee4e5ead7b9fefe2b57db3a27310d56fe6c497af6137f88bafe184d8c1f6e` |
| `data/records/open_test_dsixmore_a13_t0_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 18504 | `783dee15ed6c8a8d20d699899b59bbe89a72cbedd7e0377489559541383aee22` |
| `data/records/open_test_hjitL_band.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b | 11842 | `3c6c202effe7d1979f45f04cc22d132fe1523f70a166bd2df496fbcaf5aedf73` |
| `data/records/open_test_hjitL_hex.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05a, figS05b | 18538 | `3bc3345ef157eacd0304664c05b1ce80b8eb825ce0e92290820ae09b3b8c928f` |
| `data/records/open_test_l15band_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11884 | `a5fda43bd13f97852298c54225faf8acadaeda80555185ed4b92a44669042316` |
| `data/records/open_test_l15band_s12.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11835 | `393d280c00252f7e055c415356f9efdc67a7aa90438485c87567c93780374688` |
| `data/records/open_test_l15band_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11855 | `f9f5a9f3f8f4365e5ea732f745a8b163493ab2037b4f5239fd62f204f94385d0` |
| `data/records/open_test_l15band_s6.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11858 | `274aa9b74554a618260651deb2d60b43da4f3a2dc7ff8df057136ffce0c8393a` |
| `data/records/open_test_l15band_s8.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11850 | `ee1638488d9aa8cd3a45cec2c81112e746b84ecee53ba71bc57d9fbb601fdc78` |
| `data/records/open_test_oalign1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 1945 | `405b1f07daaa980022449a60176c54b58cbdd47c2115e4663f53614e5506c66e` |
| `data/records/open_test_oband_ft_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 5025 | `e61a2bbd80031f3e4ba7c567aa052bcf9dc89f7137250d8957b0d975bae94485` |
| `data/records/open_test_oband_ft_s1_shift.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 818 | `558fe330963fa2ccc0020099594c14e71fc830e01db1ac18198e5cc9b145c726` |
| `data/records/open_test_ohex_f_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 7271 | `ba88f95a001509ec4e163dcd0ed7ffadf5a0021efc5824347d66abbafd4422cf` |
| `data/records/open_test_ohex_ft_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 7193 | `601c664ba9c69c4de93ddb847c59743a29f21fff12bd649aa3106f8bf02147e8` |
| `data/records/open_test_ohex_ft_s1_shift.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 802 | `babf48da5e178175ced53c9611693d35c7622091353e2d45f255fec66af27773` |
| `data/records/open_test_ohex_ft_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 7161 | `f99ecf2392010b45b3ed2588f57cfdb3b0790894c3c09e76d533ed997137947c` |
| `data/records/open_test_ohex_ft_s3.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 7153 | `0fb3d886c4bfdc18f233cabdc1a6fdd31fffe9904bc6264c348990833ee51b59` |
| `data/records/open_test_ohex_ft_wide_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18277 | `9845344b104e7e848c8a286d5cf47605590a465f9eda87ef9bfd0897a9863469` |
| `data/records/open_test_rband_a13_t0.1_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11891 | `8232a252fe48addd7867f4fdef747cee3e457e219a5fdaab02ec1ad4b6f4dc23` |
| `data/records/open_test_rjit_band_j0.05.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 11872 | `4b4bd94644ee7771bb58ab60a14a9c560d13419f58276162ff09424c3cec9e35` |
| `data/records/open_test_rjit_band_j0.1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b | 11797 | `7c00059cc3127d435abf50c43f2507094f957143271a53c41d53c45a44ba7b8f` |
| `data/records/open_test_rsq_sharp_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18566 | `b441b7a79cfeb238a9030aafef69ee2f9384323a6ca41ba6acc258d23dce890a` |
| `data/records/open_test_rsq_sharp_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 18588 | `7c3b62c361e610c0d580ca6814338aebc8078e1230dc5bf23911b3ea59787d24` |
| `data/records/open_test_s20band_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11747 | `947be79e2c1850608cf8015ca5478292965e82dfe67efe22f1022c7da2e6230c` |
| `data/records/open_test_s20band_s10.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11831 | `268de08fc5dcf3447401f1171639138ed765ea111ec30001d533a782289d54bb` |
| `data/records/open_test_s20band_s11.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11904 | `58c4c3ab9f47f184b40c2d9df5abf45d15c58ced5352d8fd3bad0b5741529046` |
| `data/records/open_test_s20band_s12.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11764 | `c21c3439115346f5779dabbb4555cccd48d4718ca7f4206f4113b923e2c323eb` |
| `data/records/open_test_s20band_s13.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11772 | `6849d909a111db538021636b60e06ae9e6b6d45327493ca734985cd3e0c7f561` |
| `data/records/open_test_s20band_s14.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11865 | `626e1a76dc6f160acd496e13f47a6205b99cb412c352fdb9d2da3d1aba97f5bb` |
| `data/records/open_test_s20band_s15.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11862 | `1ac7bde9011b4c46f79ac5fa0977733d31af40f12fffbc6229e459c8016982a8` |
| `data/records/open_test_s20band_s16.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11834 | `dbeb21962bd2450b58de1402f2407dcb4e3704274c61aa14a8ded9287b37b3d3` |
| `data/records/open_test_s20band_s17.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11874 | `0a7f6e15860637e37f10284b997dc957a184d08df0da94c25a9bda702daa5b53` |
| `data/records/open_test_s20band_s18.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11787 | `71396631163585eeacda18ad5939b3aec4c990d2570d8a331e1b5f53282c1450` |
| `data/records/open_test_s20band_s19.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11793 | `e11f33c70c10e7c0260ddfc67a20af8687ad46e40ad42c9064941d8a07dd3305` |
| `data/records/open_test_s20band_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11782 | `a107c13826baafc16a97f58f86ee3ac617d9a0c57f4987037ba125ed2d5a4a0f` |
| `data/records/open_test_s20band_s20.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11867 | `89ae2fa9c861c0eff48d4b2a497ff6a735926dffd31101fe3ac83f999640d8c6` |
| `data/records/open_test_s20band_s3.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11841 | `7d9d1138b40cb5f4acb84a051e23d85774ddc2b8685ccef45aca08ccfdf8485a` |
| `data/records/open_test_s20band_s4.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11833 | `df4019b3abb5e991b58a4a3d5fce7574c9e0e46c5a6dd4983140d39c17e0d7ac` |
| `data/records/open_test_s20band_s5.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11815 | `d55614237063409306b1a050b0e01cdc6e59b21cbbc556c48e32372397e97685` |
| `data/records/open_test_s20band_s6.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11815 | `e08710ed03c4818212cc8fad975025d8bc8912dc8fd0a808236b3b387cc51fb1` |
| `data/records/open_test_s20band_s7.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11853 | `20972b63fd922fbd5653a15cb122ec9a10dacae684a6790963e9438891eaec29` |
| `data/records/open_test_s20band_s8.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11809 | `bfbe703b4fca30994d7c5a12ed7eafbd73f4ea299770e003ee02731ff878e52a` |
| `data/records/open_test_s20band_s9.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | figS05b, notebook networks, tables | 11856 | `bf81ea45c7cafe20b7bf7adab826b697b4baae6ea196b9f84a25918bfb47532f` |
| `data/records/open_test_s20hex_s1.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18522 | `19d363b646944de90e34c92954dd83a144bdced406c1864bda0d8eab211727ce` |
| `data/records/open_test_s20hex_s10.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18634 | `c214b39d32cc88600adf761bdba750475ece3997c333b89aaf0233cc2f0bc421` |
| `data/records/open_test_s20hex_s11.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18537 | `54698fae9b77594d909549b73f1057d5e6698204e74c6bbdcbe4649f7901d5b5` |
| `data/records/open_test_s20hex_s12.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18590 | `637db123b7b1033d7f22c8322c2f284e9d202f5822c456dc8282da3d2ed23b20` |
| `data/records/open_test_s20hex_s13.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18462 | `18b353c97f846dc7c6227638241c0afcb77d49f6bb3e46dd00d8a28a39fe6870` |
| `data/records/open_test_s20hex_s14.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18566 | `9f600aa5dbec9822b23a9579894370d3de82610d51ead80cdf82c4be6f39eefd` |
| `data/records/open_test_s20hex_s15.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18692 | `3a85c8675b7605bd9e16de12b6f3d38006b7647b6a37b350e210a547d1b82174` |
| `data/records/open_test_s20hex_s16.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18631 | `f8c00b8fdb287c41e753a278fe86557d9d1c29ad81b3b265cb02e76b2b451aa6` |
| `data/records/open_test_s20hex_s17.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18552 | `9e6ba951724141b99cd432ff9a8647223626c6d129b177291f9187731b12531a` |
| `data/records/open_test_s20hex_s18.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18656 | `a9131ed971aaaaf4db5021927d6a349272c8fc9d237dd9b98831c238a07a73c2` |
| `data/records/open_test_s20hex_s19.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18572 | `3a71144d36dbc4df42dbf5fb62105620ca0140f8831c7db0bfa1890df57bdef0` |
| `data/records/open_test_s20hex_s2.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18634 | `afd1618517657e854b24edd175aee17a4b6857b4817088aa112bb645b691eac0` |
| `data/records/open_test_s20hex_s20.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18564 | `4784a0117835f641ee900f266bcfc807ea2947cc852384b5537725ba00e66969` |
| `data/records/open_test_s20hex_s3.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18666 | `106791b2bdc22bf17bd4307fef35d36eebbb8bba6c3d5f4992b8fcca063e7388` |
| `data/records/open_test_s20hex_s4.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18527 | `3793c62cc9b08fb4dd5123622ed1c587a07e7055cbcaeac3000292296638af77` |
| `data/records/open_test_s20hex_s5.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18657 | `092627537d4597f5c49a7048c02ca1e637bcb6af536ab48e509f6c98fef33cbc` |
| `data/records/open_test_s20hex_s6.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18652 | `141e0c9199a2e173bf998019b5b9d19ab2ba54188b717a250bdb1990b90bac19` |
| `data/records/open_test_s20hex_s7.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18705 | `a40a542e723ed419699611a341c7b30e2e87ff95d43cc648678447ea8755ad1e` |
| `data/records/open_test_s20hex_s8.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18425 | `e36d295a428c093e378db3932e74b886e554c62837d75a3d5996e68711926de0` |
| `data/records/open_test_s20hex_s9.json` | tests of a learned connectivity: settling, drag and push on W and W_bar | notebook networks, tables | 18616 | `680b7bc219a3ef292382ee20a1e21cdc87c6a27a74205227dc307c0df1a2bc0f` |
| `data/records/pattern_complexity_local.json` | local wave counts | listed in RECIPES.md | 38766 | `a9c2d8b83367c2c1ff663f24c95c46cbaaabf9edd9856acc4af99bc4ffde7529` |
| `data/records/pattern_complexity_shuffle.json` | local wave counts | listed in RECIPES.md | 174897 | `9e8a8bb6740f0c0897f9a982180b08cf1713600a8d12d4694a3e6827de86418f` |
| `data/records/ramp_panel.json` | onset ramps of loop gain and their snapshots | fig3, notebook fig3 | 1407963 | `755d9b352700ad6072ed5fb413f29bbb084224ecf1587f0a2bf9b93ef64189bd` |
| `data/records/ramp_rates.json` | onset ramps of loop gain and their snapshots | listed in RECIPES.md | 1081 | `1518d1dd9c5c6a7fde2c8a09611eb4b72f8c46c5a1d2afe8d9088f9168d5a414` |
| `data/records/ramp_snaps.npz` | onset ramps of loop gain and their snapshots | fig3, notebook fig3 | 40699062 | `8a037a4ec4f50d794cf91b5bc0e73ffa19f0eff5d59f196776071310cd0d0df2` |
| `data/records/s20_analysis.json` | classification of the runs by the fixed criteria | listed in RECIPES.md | 22914 | `e45897f816f63380b31940d530c4479ed0049dc473328f90efecb23cb8cf0295` |
| `data/records/tableS4_topology.csv` | topology of the learned networks (Table S4) | listed in RECIPES.md | 2538 | `a8a8a72644c03f11456e8e7fea00896a13d8e0ba43e7749baabed24cbf4b20fa` |
| `data/records/tableS4_topology_all.csv` | topology of the learned networks (Table S4) | fig2, notebook fig2, notebook networks, tables | 5641 | `1011f206ae412cdb989d9bb9c2e2bbc7d4763820947de5d8c2da23fe18879ea9` |
| `data/records/band15air/open_learn_L15bandR_s36.json` | learning and test records of band networks 36 to 40 (private paths removed) | notebook networks, tables | 56008 | `3028b1e595df9a1887889d97c74d038d6c473f790e6cf05a012ad65da0d795cd` |
| `data/records/band15air/open_learn_L15bandR_s37.json` | learning and test records of band networks 36 to 40 (private paths removed) | notebook networks, tables | 56102 | `847c98783c3b16ad8c46df7704ef6d62fbe94dcafacd7920600a96e7f20c0379` |
| `data/records/band15air/open_learn_L15bandR_s38.json` | learning and test records of band networks 36 to 40 (private paths removed) | notebook networks, tables | 55692 | `ce79458c4c05a1a7acf6edbd2ca2596abda49ed509a9437d9e8a8c9fa673e078` |
| `data/records/band15air/open_learn_L15bandR_s39.json` | learning and test records of band networks 36 to 40 (private paths removed) | notebook networks, tables | 55894 | `c779c31019a8a169a1e62db0d767b7d53e103cd4c6a916f97fb820b88981ff66` |
| `data/records/band15air/open_learn_L15bandR_s40.json` | learning and test records of band networks 36 to 40 (private paths removed) | notebook networks, tables | 55391 | `cbdc8df6175699c56e2d022880a7112939fe1b3f684a58761f7386d928c79a68` |
| `data/records/band15air/open_test_L15bandR_s36.json` | learning and test records of band networks 36 to 40 | notebook networks, tables | 11859 | `217b753a4f0fef626cacb46cf225ccae7e0e9856478987e68d14231db70df8bb` |
| `data/records/band15air/open_test_L15bandR_s37.json` | learning and test records of band networks 36 to 40 | notebook networks, tables | 11798 | `e9d70e95c8789d58acb548e2135091fe5d3916bf83a2b23fac46763f7ce648f0` |
| `data/records/band15air/open_test_L15bandR_s38.json` | learning and test records of band networks 36 to 40 | notebook networks, tables | 11904 | `26f00389d0a249f14cb3b7b26a6bb781c9884719534f41f71219714a84a940fd` |
| `data/records/band15air/open_test_L15bandR_s39.json` | learning and test records of band networks 36 to 40 | notebook networks, tables | 11857 | `0ee0cc34065fba4be9bb517a680636abbfda312a501ba478099c9bc79a971a13` |
| `data/records/band15air/open_test_L15bandR_s40.json` | learning and test records of band networks 36 to 40 | notebook networks, tables | 11823 | `77d082ef8fc8972f42486e6339ae310dd99f80e1f5de1fb61ccc161906f30883` |
| `data/records/diagnostics/diag_dhex_t_s1.json` | diagnostics of a learning run (q by region, standing activity, imprint) | figS05b | 422 | `c3f544b69d484161567f96223a02b9e0210d82131fa8100b78433f446daef24f` |
| `data/records/diagnostics/diag_dhex_tbig_i15.json` | diagnostics of a learning run (q by region, standing activity, imprint) | figS05b | 427 | `06ca6d3fa0201d3a7e1fef3afec98544a8e6aa7403a195ecb96f56031d340e93` |
| `data/records/diagnostics/diag_dscan_t_i15.json` | diagnostics of a learning run (q by region, standing activity, imprint) | figS05b | 429 | `19f9ad576de17809b30e8e6f62f486aa768990d2243ff169f1d4283e901d473c` |
| `data/records/edge_fig_source/edge_fig.log` | saved PDF and log from which Figure S6E to S6I are rebuilt (private paths removed) | figS06b | 1666 | `70c0f2870df7ae18b73efcd10bf961563bf7538c80ccf17996937265fb4407a4` |
| `data/records/edge_fig_source/edge_fig.pdf` | saved PDF and log from which Figure S6E to S6I are rebuilt | figS06b | 304389 | `8fecbed9e58b07576174161ea4134a44fb31349409d435e4c779cda711477cca` |
| `data/records/fig4_rivals/r1_fits.json` | fits and tests of the accounts of the published curves (private paths removed) | fig4, figS09c, notebook fig4 | 592829 | `0991a6f9f999c9156005e31a9b2c134fc0bf900ae5cef72aa82f5020944917e2` |
| `data/records/fig4_rivals/r2_boot_dog.json` | fits and tests of the accounts of the published curves (private paths removed) | notebook fig4 | 61365 | `d9db166d67bead5ece37dde468c2d637ae78db36f478058eb8e15f14afbe6216` |
| `data/records/fig4_rivals/r2_combined.json` | fits and tests of the accounts of the published curves | fig4, notebook fig4 | 1336 | `8f370bf885422b933938d67357984f0522c612ee61251948510b3be0b7ea2696` |
| `data/records/fig4_rivals/r2_shared.json` | fits and tests of the accounts of the published curves | fig4, notebook fig4 | 609 | `089884edf89700ba4600ad0d74d175fc93c89d06e447a030dfb99e0a107e5e55` |
| `data/records/fig4_rivals/r3_anatomy.json` | fits and tests of the accounts of the published curves | fig4, figS09c, notebook fig4 | 2345 | `a1f871eede7fea5769a69a090096f966f8e1dc79e33a70d64ca909fb98fdf96d` |
| `data/records/fig4_rivals/t2_fits.json` | fits and tests of the accounts of the published curves | notebook fig4 | 463990 | `c26e9f896cefbdb50b31c8a0b1c77d17614199f4a7f41531f96734cbc775c2fb` |
| `data/records/fig4_rivals/pools/pool_gu1_damped.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 289973 | `6ef350f5b8042b39b16f470a9ebaed64df79c20b749e514fcdd785e1231e43c2` |
| `data/records/fig4_rivals/pools/pool_gu1_dog.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 289855 | `a170a29e2274b2686f0ea647af80dc28bd088476b759ae6bafc989301c2cc178` |
| `data/records/fig4_rivals/pools/pool_gu1_gauss.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 289586 | `0992472fcfc35508fa59c5e0ca55efa70ce6e97f0e73084aa81c4aa45f885cb7` |
| `data/records/fig4_rivals/pools/pool_gu1_none.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 288340 | `3101fe9a8c4515e45e0e414f44244eeb463b9c41ee79bbbe92c71a85b122f420` |
| `data/records/fig4_rivals/pools/pool_gu1_periodic.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 289798 | `ab90207eb226af964816b007d4a41092c85be358b601c509c602520d68a05d3d` |
| `data/records/fig4_rivals/pools/pool_gu2_damped.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 233211 | `e70863f7e4950d449af408684b727ec520c1dcefc68373691e70ca13036d9261` |
| `data/records/fig4_rivals/pools/pool_gu2_dog.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 233285 | `3b98b4e977742401e21981280ac31e87e37d6139ab51d2534288271b7ce733b6` |
| `data/records/fig4_rivals/pools/pool_gu2_gauss.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 233248 | `e120731434477e224c70a88b5ed893996e5953d35a0f3288a04521076f706cc5` |
| `data/records/fig4_rivals/pools/pool_gu2_none.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 232644 | `4ea7f2a83aba4410a3dba9d59eda5d7bb266029641d0a30f39b7b4ef1e808f9e` |
| `data/records/fig4_rivals/pools/pool_gu2_periodic.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 233669 | `e0f16f3637b0ab88c88d97ba7da3a6fc91453dcd860b03615b8847ec8c28520a` |
| `data/records/fig4_rivals/pools/pool_heys_damped.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 572239 | `9ff9525350e5560886645596def09fbca2674d723583157f9c371379d3a85991` |
| `data/records/fig4_rivals/pools/pool_heys_dog.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 572745 | `f01a556b4e9e70cbe3dd2e657156954b5207bcc19d880e5331f9486dd32cfd22` |
| `data/records/fig4_rivals/pools/pool_heys_gauss.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 571522 | `61890b98a97f249ccfa314cb80dc0ece0d720e5efd49c0798597d6f85d90b88d` |
| `data/records/fig4_rivals/pools/pool_heys_none.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 569690 | `f2351fa244a2ae7b99b90f2044dfe7663f911f0d03044b524232d7e147cad2ed` |
| `data/records/fig4_rivals/pools/pool_heys_periodic.npz` | simulated data sets of the published designs under one account (parametric bootstrap) | notebook fig4 | 573020 | `5377523cbece67a7ec1e827c970ec4a44429c59ace7beaaad3ae56da2ac098cf` |
| `data/records/hebb_norm/open_drive2d_L15hexHS_s21.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 39562 | `7559684d7f637d449a8a5ec912766f503b01a48c360ef2f66465855fc1ea0cd5` |
| `data/records/hebb_norm/open_drive2d_L15hexHS_s22.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 39591 | `9826ea80924a91b40be07128e2d22c4f11e1643d7ea8784c362d35d57caefef6` |
| `data/records/hebb_norm/open_drive2d_L15hexHS_s23.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 39590 | `9b3f4ede0e6f19174cfb0cba213776ee97cac1296b1daf2bc0aa2dc222e30609` |
| `data/records/hebb_norm/open_drive2d_L15hexHS_s24.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 39588 | `558bbfb5573998b6f719c170386d079c1efb4807709db982d3b27445db2b5f69` |
| `data/records/hebb_norm/open_drive2d_L15hexHS_s25.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 39634 | `7f0a1a272df3167f0045de2c0691c3747b4c641a3c5d2235089c20ac999a55e5` |
| `data/records/hebb_norm/open_learn_L15bandRHS_s21.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 55789 | `0a1c9b38cbe526aba4b0ece46308a577b961c2744f43329a3cf8ad5bbe6bf361` |
| `data/records/hebb_norm/open_learn_L15bandRHS_s22.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 55775 | `4bc6e479318989f0f8a6e0669be4a6f19827312a76efa440dc9497bc1afa2f55` |
| `data/records/hebb_norm/open_learn_L15bandRHS_s23.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 55781 | `569b105677e26414556b578ce1498c5da8204fb08587007804931587d73b25a1` |
| `data/records/hebb_norm/open_learn_L15bandRHS_s24.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 56360 | `f5bd575562c2dd5120e3b8d460f3a608ac6876fb24673137ef203a2145539dd4` |
| `data/records/hebb_norm/open_learn_L15bandRHS_s25.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 55731 | `e3a9a3633fbdd6789356a601ed37a1b74d31ff2003b5aa801c0180de8a81e2ff` |
| `data/records/hebb_norm/open_learn_L15hexHS_s21.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 56395 | `a801f874007d02eac969ebf14f56b1c86a606543ff3261a64985c51243cbfb32` |
| `data/records/hebb_norm/open_learn_L15hexHS_s22.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 56376 | `223dc8a18282bbb1a5a987849a4a0716f9f914fb3ee4ee8ebfe5eca04611c475` |
| `data/records/hebb_norm/open_learn_L15hexHS_s23.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 56423 | `32c44a47734f375cf0190d209c76ffef28621fc0580273b16047295d91573fba` |
| `data/records/hebb_norm/open_learn_L15hexHS_s24.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 56470 | `a553e5dbc84de62c665c037197442ea0f72d64c32b428413126d83bc9e931e69` |
| `data/records/hebb_norm/open_learn_L15hexHS_s25.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 56406 | `bf65644accf5a4637d54df12dd145014664b4d8bfcd4af5db299c943fe33b8b0` |
| `data/records/hebb_norm/open_test_L15bandRHS_s21.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 11904 | `058f753b60fbc381f4c4f9c3c26ba35b543ebe72aec892f10d1f8c563d9a8eef` |
| `data/records/hebb_norm/open_test_L15bandRHS_s22.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 11897 | `cf8155b1e261f976481d03c78ce7e95bd49374b41252df74f5adf09c1ebe8d39` |
| `data/records/hebb_norm/open_test_L15bandRHS_s23.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 11918 | `bd2009d966de4bec915cc9a49df633a3a5e99e6c6d0648365105630352cbcd36` |
| `data/records/hebb_norm/open_test_L15bandRHS_s24.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 11894 | `1599395350e05327b8100d51de6d5f7fec2d9cf174ee466ae9ca29b52e59054e` |
| `data/records/hebb_norm/open_test_L15bandRHS_s25.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 11914 | `2d38ca8e00f0b563e601c8b2bc69b7203c3461ddfca5fa62c1b5b864c52cc4b8` |
| `data/records/hebb_norm/open_test_L15hexHS_s21.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 18688 | `4f35f2485f69b4526338733354b5f3ffa2ab1e5dbbafabd627086b3a80f41a68` |
| `data/records/hebb_norm/open_test_L15hexHS_s22.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 18427 | `b877076add429b05690ddab820263ce6c81fc037aefb8fd3caa2481d73b7f223` |
| `data/records/hebb_norm/open_test_L15hexHS_s23.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 18619 | `361b58033aafa903b2529a73ac0bc4cc24dfa98b7aa260614327bb583dde377a` |
| `data/records/hebb_norm/open_test_L15hexHS_s24.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 18633 | `78d9494d6f59d8693e4db36826c92d8accc6c574b9c794b73156bd5850ce1717` |
| `data/records/hebb_norm/open_test_L15hexHS_s25.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 18730 | `10f37c2890ce716cab0b2f3712c2df518cd2ed65bc35df9cccb952bb59ec8438` |
| `data/records/hebb_norm/push_L15bandRHS_s21_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 221 | `9b4999b67cd536b28a81eb1e681322a868061d52f8827bf93e86dbd4eaed8d8a` |
| `data/records/hebb_norm/push_L15bandRHS_s22_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 221 | `ad13e5210bba041aa7e9553db8419feff0a33dd323dc92ddf3ab5e82d3e56cd6` |
| `data/records/hebb_norm/push_L15bandRHS_s23_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 221 | `530638fa1481ac6a5d0be4e089713aaf30934fcf6c4b50ca00ccab0f72eb35e1` |
| `data/records/hebb_norm/push_L15bandRHS_s24_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 221 | `d9610d6d6f584c87e000c4deec629541687acb2feac16ad5f6ec83e346d6a657` |
| `data/records/hebb_norm/push_L15bandRHS_s25_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 221 | `d0113f70b23048c3ed447344b4a09bca08c07bb5872cb4574bd1f2e090f1f161` |
| `data/records/hebb_norm/push_L15hexHS_s21_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 218 | `d0bceef64762b3786268d0b91155f670da204935367539c353f30add8394e287` |
| `data/records/hebb_norm/push_L15hexHS_s22_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 219 | `2a9bc84f76e4165254d85370f90d3fefa741bb1b15cb01611c523b2f97d07838` |
| `data/records/hebb_norm/push_L15hexHS_s23_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 219 | `9b2fdd8c1025f6dbc852a1dadb40a319a63928e14199abf2acd6bc49c056085c` |
| `data/records/hebb_norm/push_L15hexHS_s24_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 218 | `89fa4b1eef2ca98b2b55001b91c43cea26d3ed04127d64feb1070a316f911ce5` |
| `data/records/hebb_norm/push_L15hexHS_s25_W_d0.4.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 219 | `1fd421b51ccd8f49f9872bcb0c7a385fb312fa1da504e6232819e1ada39f413d` |
| `data/records/hebb_norm/quick2/open_learn_Q2_band_cov.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 53259 | `97ea8a599a63c45d3a62700e9e46a2d7732a9d51c2b8ecf490725de6c231b89c` |
| `data/records/hebb_norm/quick2/open_learn_Q2_band_hebb_div.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 58030 | `727369b9c9712c4a126da5ba2d47315c406c941c238d448e8578c10d4878bd7e` |
| `data/records/hebb_norm/quick2/open_learn_Q2_band_hebb_sub.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 53506 | `f1d0c277a4732902b82a04ca5013ac2f6ffa373c6525dc811f9184b7232480dc` |
| `data/records/hebb_norm/quick2/open_learn_Q2_hex_cov.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 54472 | `a3e76eee1d7d513bd41f34eb338920ac2230c2839e3b8b58356a3f21d0491b1d` |
| `data/records/hebb_norm/quick2/open_learn_Q2_hex_hebb_div.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 58092 | `633e927e1b3d560e91a114cef389d9695f5c1533c7276f8c9703eb440f0d4547` |
| `data/records/hebb_norm/quick2/open_learn_Q2_hex_hebb_sub.json` | plain Hebbian control: learning, test and drive records (private paths removed) | listed in RECIPES.md | 54267 | `79f13c9cd621fc9cc0348ec87e7b4b5eaf8e807c8d1f13b8af7e8b357aa24d34` |
| `data/records/hebb_norm/quick2/open_test_Q2_band_cov.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 4213 | `6374fd7a66302a08255939062188e65ebaa3022d43fcabe60b1a56285b53015e` |
| `data/records/hebb_norm/quick2/open_test_Q2_band_hebb_div.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 4212 | `189a07f4ad9d42deab88fa1cd7c6d37cc86c66d0d0aa3f929f38384b777ee62b` |
| `data/records/hebb_norm/quick2/open_test_Q2_band_hebb_sub.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 4247 | `4c98a94e444884f8c69cb7aa94c7d9fa7620bb06d609c265fe1f23a4f2f89c47` |
| `data/records/hebb_norm/quick2/open_test_Q2_hex_cov.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 5297 | `b45c49b32d1814d035f61ee77236dc5304c3fb567e606ab7a5c7f8aee6156a9b` |
| `data/records/hebb_norm/quick2/open_test_Q2_hex_hebb_div.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 5204 | `c5106c3bae5a86eac56a7f90a3220b5bef059264ecbea024c99681f114e5ecb9` |
| `data/records/hebb_norm/quick2/open_test_Q2_hex_hebb_sub.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 5314 | `5e01bdab6e2184972277ebb5fb611546d30c5394ada075e0e9f0c27b5c004fbe` |
| `data/records/hebb_norm/quick2_long/open_test_Q2_band_cov.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 4223 | `592e167ed41eb408e30ef5e8561f8ba85521d8a9fc5ed04aad17cc300db3adc5` |
| `data/records/hebb_norm/quick2_long/open_test_Q2_band_hebb_div.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 4253 | `2618f8b9d68d08f50f333fa8c2f3f20c6755fc8f3d48bf816ded756857284290` |
| `data/records/hebb_norm/quick2_long/open_test_Q2_band_hebb_sub.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 4251 | `88f52da0a9a530fdeb615c8938b2b43fa9d9db7a69486399bcfcead42925f328` |
| `data/records/hebb_norm/quick2_long/open_test_Q2_hex_cov.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 5309 | `b59ebafaef841ddad4558c8f185b63cc499896bbd95f568c1677a3b75f4b9999` |
| `data/records/hebb_norm/quick2_long/open_test_Q2_hex_hebb_div.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 5121 | `d6fd3de8eebd5eb746fd83c9202a0a3b4b0ac2ce4e87f51984fac33604260d87` |
| `data/records/hebb_norm/quick2_long/open_test_Q2_hex_hebb_sub.json` | plain Hebbian control: learning, test and drive records | listed in RECIPES.md | 5326 | `59a1f680a165f26ec2fb2f5b9026bc82d586bdc8ec3facaa42cfb062cfa21716` |
| `data/records/jitter_results/mini/open_learn_JIT2hex_j0.2_hsh_i15_s41.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | figS07b, notebook networks, tables | 55247 | `724b30d659c6ae0a8b1393a11ee035954b790a7b68eedc47827a00758a0be9d1` |
| `data/records/jitter_results/mini/open_learn_JIT2hex_j0.2_hsh_i15_s42.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | figS07b, notebook networks, tables | 55261 | `e86513dc0f41a129fe9d7aeebc4d6d1952d01b81e21b06d2e264ab48cb7fe020` |
| `data/records/jitter_results/mini/open_learn_JIT2hex_j0.2_hsh_i15_s43.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | figS07b, notebook networks, tables | 55232 | `80798724e4b8d811400d81e55bc0236644ba30d205ff65fd3435606d5aed5ba5` |
| `data/records/jitter_results/mini/open_learn_JIT2hex_j0_i15_s41.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | figS07b, notebook networks, tables | 55001 | `b8ea4be5b15902604cefc023ba4dcd2a4b9310a1f01bdf2516787837b4746012` |
| `data/records/jitter_results/mini/open_learn_JIT2hex_j0_i15_s42.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | figS07b, notebook networks, tables | 54946 | `200571ec31ae6ad6c80ba8ca0dfe59bc671f7109c120f42cf5d8481e53e9c3c1` |
| `data/records/jitter_results/mini/open_learn_JIT2hex_j0_i15_s43.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | figS07b, notebook networks, tables | 54993 | `a80591e4804dba4217cb839f2f07639777c598e71f9a7ba9ded8ef07ba8341dd` |
| `data/records/jitter_results/mini/topo/topo_JIT2hex_j0.2_hsh_i15_s41.jsonl` | learning runs on an irregular arrangement of cells, with their topology | figS07b | 344 | `ac29c9322a73abd9d7afdedaf8da023afe09befd3fec80cb9f643abe56c8d756` |
| `data/records/jitter_results/mini/topo/topo_JIT2hex_j0.2_hsh_i15_s42.jsonl` | learning runs on an irregular arrangement of cells, with their topology | figS07b | 344 | `01d06ffe2207f74e04c31a47854c0656e5b2bf39bc08bafe1460bf82e659f006` |
| `data/records/jitter_results/mini/topo/topo_JIT2hex_j0.2_hsh_i15_s43.jsonl` | learning runs on an irregular arrangement of cells, with their topology | figS07b | 341 | `a2ceed939464c41f8ce2866243e49f3844a22ac42e79a09b1b7719042b23cc02` |
| `data/records/jitter_results/mini/topo/topo_JIT2hex_j0_i15_s41.jsonl` | learning runs on an irregular arrangement of cells, with their topology | figS07b | 336 | `59529a29a73b1c352fd6635776baa59c0cc79c89b2f4a407fe4b8bc5e74bdeaf` |
| `data/records/jitter_results/mini/topo/topo_JIT2hex_j0_i15_s42.jsonl` | learning runs on an irregular arrangement of cells, with their topology | figS07b | 338 | `388331c34801a0767c75a7f7c00861a56e74764c3226aa6e0aaccf93c66a38b5` |
| `data/records/jitter_results/mini/topo/topo_JIT2hex_j0_i15_s43.jsonl` | learning runs on an irregular arrangement of cells, with their topology | figS07b | 338 | `79b2dec3163669ac6668e16619b32399559e266fa19053216d474c4df66ea99d` |
| `data/records/jitter_results/wm/open_learn_JIT2band_j0.1_hsh_s41.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | notebook networks, tables | 54191 | `8ecbdcc0c5e356a7d55e0d1f9d09dacf404acc9815b716a35c04d5c6abd03b9e` |
| `data/records/jitter_results/wm/open_learn_JIT2band_j0.1_hsh_s42.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | notebook networks, tables | 54161 | `24f11eee79fe30faab074fa657f167bd1f7ce8d50ef93d720c3558758b048a18` |
| `data/records/jitter_results/wm/open_learn_JIT2band_j0.1_hsh_s43.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | notebook networks, tables | 54149 | `8b8e2b93e551618e08df22507ecdebd57be5dd42136825c32d0ae1f154b66f85` |
| `data/records/jitter_results/wm/open_learn_JIT2band_j0.2_hsh_s41.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | notebook networks, tables | 54174 | `da7a53aaf2b23a377608fab0f54b9e4ed01c72dd05261a6111902bb51d1c56ca` |
| `data/records/jitter_results/wm/open_learn_JIT2band_j0.2_hsh_s42.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | notebook networks, tables | 54207 | `65eeb9c2ed14ad56784f9109d46e42cccc7e5ab99fe0de09b1437230103085b8` |
| `data/records/jitter_results/wm/open_learn_JIT2band_j0.2_hsh_s43.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | notebook networks, tables | 54227 | `fd25643c37421f6f1e1855e7bb400ef463b4bf4e28b1a912ebfb1e9f9de64639` |
| `data/records/jitter_results/wm/open_learn_JIT2hex_j0.1_hsh_i15_s41.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | figS07b, notebook networks, tables | 55177 | `1b4ccb0a228f4849075224369a51e2483e2db85ddf8ddd92b1c65331431b437b` |
| `data/records/jitter_results/wm/open_learn_JIT2hex_j0.1_hsh_i15_s42.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | figS07b, notebook networks, tables | 55174 | `83a5a672aa1e622a6050018f4cc7c5199639be577068f4e275aef6bfc1eecf06` |
| `data/records/jitter_results/wm/open_learn_JIT2hex_j0.1_hsh_i15_s43.json` | learning runs on an irregular arrangement of cells, with their topology (private paths removed) | figS07b, notebook networks, tables | 55234 | `f116649ebd79c087753ab16d37eb3b3eb6faf966ca1bd82ed1302a79d5e5fb4a` |
| `data/records/jitter_results/wm/topo/topo_JIT2band_j0.1_hsh_s41.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 338 | `c22ff71cdc93c266d98be7aaf18209d7930f36bd41818aa25f9f7ba1cdde61fb` |
| `data/records/jitter_results/wm/topo/topo_JIT2band_j0.1_hsh_s42.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 339 | `12efab45e401f970fbab930ac8a7c9e511f348afc0817f733682007842c411b7` |
| `data/records/jitter_results/wm/topo/topo_JIT2band_j0.1_hsh_s43.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 338 | `bd395cd5bd9dd1e4b017f39f63bb50e0285341a1db002c36257b67065dce294c` |
| `data/records/jitter_results/wm/topo/topo_JIT2band_j0.2_hsh_s41.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 334 | `4cd029d73b1deb8e8b03dd56b92f9a3977a616f9271fee99b17b25c3f0449695` |
| `data/records/jitter_results/wm/topo/topo_JIT2band_j0.2_hsh_s42.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 336 | `4083f0df6823055d26d47c7f9e796c97e65e697abbe2aa877a14879362c4a439` |
| `data/records/jitter_results/wm/topo/topo_JIT2band_j0.2_hsh_s43.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 338 | `91baf3e0b850eb0bed11071939d709bf807b12039cf3596fe7d6c76f6b728c30` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.05_hs_i15_s41.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 345 | `b65d98b852e915cfd2597596a8d02ab96972b369b006fa3a31877ec4c5160223` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.05_hs_i15_s42.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 343 | `a057d4cc8312879728c95281f0be0752ee6f39ae82b6dbf242e2a8a26ae4167c` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.05_hs_i15_s43.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 341 | `2226aca31e4fb257df7aea226f5325a68c971432c48d83130513cdf7a1fd5849` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.1_hs_i15_s41.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 342 | `bc5d0fd4bfb93c4d015feeaf1ba21ccf0d2a40d056603cb98cd99977ce290d7d` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.1_hs_i15_s42.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 342 | `139bab9ad1672068a77207a77a711f7166c2a069357eed34ee36c4f1ef55ff12` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.1_hs_i15_s43.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 342 | `0aad0f6af093da233bca837f9bd1509fc1282a81345ec71d74c5c62668044216` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.1_hsh_i15_s41.jsonl` | learning runs on an irregular arrangement of cells, with their topology | figS07b | 343 | `c0d0ec0858b470277a028e43f67dddce7433e74872cf712a1c554f04595b4560` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.1_hsh_i15_s42.jsonl` | learning runs on an irregular arrangement of cells, with their topology | figS07b | 342 | `4d130ae94e243ef23f81f8e4538edf9bd7a841562f109dbf757e18069f429908` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.1_hsh_i15_s43.jsonl` | learning runs on an irregular arrangement of cells, with their topology | figS07b | 343 | `24edb55f7575693f1a83631d5cb9356746a86400cf887da1abd5f062f631e717` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.2_hs_i15_s41.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 345 | `0608e8eecdacd80a3c5d3788d12e3db1e8d79f665fb986519c3a28c5ee91a5bc` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.2_hs_i15_s42.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 342 | `fb577c93b60049ef245719cc7763f30804c927e23b58d1b3348ee0f1433b7ea4` |
| `data/records/jitter_results/wm/topo/topo_JIT2hex_j0.2_hs_i15_s43.jsonl` | learning runs on an irregular arrangement of cells, with their topology | listed in RECIPES.md | 344 | `5aa8ffc01b8440fe8212cba0c76e0e00b17f7a194dc64e7b6ab7c04cfa64e934` |
| `data/records/mini_more/open_drive2d_L15hex_s41.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39562 | `d31cf7d0f3799af4847379e3b1529a4569b322a9966f555683c072d9b6e2a9c6` |
| `data/records/mini_more/open_drive2d_L15hex_s42.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39600 | `a22758bb471e60a26bafe8b44885555211f26749a416339f1764e860d5e1bb59` |
| `data/records/mini_more/open_drive2d_L15hex_s43.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39577 | `a236691da482490e7db4f927dd1b43e5d8cbe8cb7b00ce1fe3fccc77860cabf4` |
| `data/records/mini_more/open_drive2d_L15hex_s44.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39558 | `016c92f3fd7217d5416cd5d744e1074ffe6fff002dfd4681d1327286a66038af` |
| `data/records/mini_more/open_drive2d_L15hex_s45.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39562 | `7539a4a2302bff3bcf87d44ec482b685eb495203d97545b658d86b398c3411ea` |
| `data/records/mini_more/open_drive2d_L15hex_s46.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39573 | `14589048c525c718199962cb5650d1fa1611cb76fa96e2fc150187106737f0dc` |
| `data/records/mini_more/open_drive2d_L15hex_s47.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39529 | `7332cd89163c71706c92b494b6c9809468de67fb37ea076fa3dfdd5806b60e38` |
| `data/records/mini_more/open_drive2d_L15hex_s48.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39584 | `ba37a9fa6d900a3931f79666d5a1b702a2999590a1bef184112d9f15d6ca5f03` |
| `data/records/mini_more/open_drive2d_L15hex_s49.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39597 | `1a4f9e9494f062b1057d3817ffbe400f98017ab57502147768570caf7753b280` |
| `data/records/mini_more/open_drive2d_L15hex_s50.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39607 | `e80914b13916b73a8f4860a43891a5624934cb00149c30f4ab548725c50a6620` |
| `data/records/mini_more/open_drive2d_L15hex_s51.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39628 | `5fc523744810d5e462459124f024991dcb4b71602fdbb4a2981edeeee4e95659` |
| `data/records/mini_more/open_drive2d_L15hex_s52.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39521 | `ddb79bbb2be7880f65ee1b1f9f5651df8e22ead6818d141eceea82f21057ece6` |
| `data/records/mini_more/open_drive2d_L15hex_s53.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39574 | `020e6d609ee9fd75e2cf87db8a9a24aef66485b357445dc875454c71c6041aac` |
| `data/records/mini_more/open_drive2d_L15hex_s54.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39573 | `6901ae5b6d0870f3e0ce88a8b85a8797242fbb6267cef008763f476b786aa059` |
| `data/records/mini_more/open_drive2d_L15hex_s55.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39612 | `dd70081b2c395a97ff3be05f971ef34bcf00526c39f3645f15e425718ce94f76` |
| `data/records/mini_more/open_drive2d_L15hex_s56.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39569 | `9617b12d95e23a11a6a46a1f1012ee9ac0fd5ee55d246d0d54474ae7528e98d4` |
| `data/records/mini_more/open_drive2d_L15hex_s57.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39547 | `6cc71b9019a2909cbdd22207683ac4a7bc995feb1dc6d6fdaded9bbcd99dce40` |
| `data/records/mini_more/open_drive2d_L15hex_s58.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39560 | `42321c347d248f0639effa3410fcd661888b570f03b2533d29320763b2734c63` |
| `data/records/mini_more/open_drive2d_L15hex_s59.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39565 | `c4a70e44eb54fc1e1c1defff433395b893c5771d33c3c3aad1f815b751ce668e` |
| `data/records/mini_more/open_drive2d_L15hex_s60.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 39580 | `94fd210435b964fb0729207e7a046c2298ad8addacb3fa2c7607b5a7d14c5a33` |
| `data/records/mini_more/open_learn_L15hex_s41.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56411 | `57da6d3e431e6ba2216f825098a639093b09d0b6f2cda21c0011ef693aaddcd8` |
| `data/records/mini_more/open_learn_L15hex_s42.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56464 | `18e9fa389089f6d221487cd7cd2a60ef5e682a081e36b7fa05ab797238c355b7` |
| `data/records/mini_more/open_learn_L15hex_s43.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56438 | `482744eadb3ce99115f27c4d41891b050f4164763e15466717fe92b5ae35529d` |
| `data/records/mini_more/open_learn_L15hex_s44.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56490 | `9e3b880192410f4a276a5835357364ca79ccd9565a6dcca31cddf18c5e52392a` |
| `data/records/mini_more/open_learn_L15hex_s45.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56467 | `a8382094e2663ed4e01d5214c2beb6b61d20499582b9b36a8ac74ff2b1bfc2b0` |
| `data/records/mini_more/open_learn_L15hex_s46.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56421 | `ac7f785d00478a9e2244c8bdb787fb453306627ba3e16ebaaf1661170d476302` |
| `data/records/mini_more/open_learn_L15hex_s47.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56387 | `4888330c7a051bdcfb53272d129c835aeefb688c695b58d5c5b3c566ec1eb4d9` |
| `data/records/mini_more/open_learn_L15hex_s48.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56514 | `790ce2832864adaa46f7603b556969e89bfb11c6dcfe0b96b391a020e8dd1317` |
| `data/records/mini_more/open_learn_L15hex_s49.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56447 | `ffb98e43af061d435350a0dec98157900d4c165725eb3f651f9cfd8bfb41fb77` |
| `data/records/mini_more/open_learn_L15hex_s50.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56439 | `cb8c44a9fd7c719aada0dd15f562dcfba5c2457afe259184c66d12b4d48dc02d` |
| `data/records/mini_more/open_learn_L15hex_s51.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56488 | `d3cdad7663d739aec0fa06fbc1adee2ce90341edeffebdf65cae6869d0dca2be` |
| `data/records/mini_more/open_learn_L15hex_s52.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56440 | `92b318fd0804cdad55ebebd65e3d06ab40b41e624722720277c76b4d7e9ea2d7` |
| `data/records/mini_more/open_learn_L15hex_s53.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56439 | `ce5890e0764821ae808feef6640eede4c34ef2b78ee8226b92264ef2ceb12ad1` |
| `data/records/mini_more/open_learn_L15hex_s54.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56415 | `8acb8ccf21017fc62994cdda9dd451ee0c99f98ba33a43c84578c8430ec3767a` |
| `data/records/mini_more/open_learn_L15hex_s55.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56416 | `9309e31f4aaa40c47752bb909d20ea4670e553c4dc96470875145cc79ef6a7d5` |
| `data/records/mini_more/open_learn_L15hex_s56.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56492 | `157aad094fb6b3b161d86429faeee261b36363126a975b3278ed9967a9c36880` |
| `data/records/mini_more/open_learn_L15hex_s57.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56414 | `0569d96a3473b0fa308410d4e854cf04da34ae520c259a453afec3519d021185` |
| `data/records/mini_more/open_learn_L15hex_s58.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56393 | `9de0e800c55d4f48fae1b3929bb0334818e62b0a1fe2bc74f2d5f4780bacdbaa` |
| `data/records/mini_more/open_learn_L15hex_s59.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56479 | `d43b37c25bd5bb965c531f465790222ef72e9af389328a68ab06164d90f3e9f0` |
| `data/records/mini_more/open_learn_L15hex_s60.json` | learning records of the 20 further lattices (seeds 41 to 60) (private paths removed) | notebook networks, tables | 56445 | `a09ffdfcc827996d9173df4d736004a550117f72b05c8cfa131231b4403350ab` |
| `data/records/mini_more/open_test_L15hex_s41.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18505 | `5996097ca933322aaab8c89a24c3eec55b25d039b33f346675357139f8a36784` |
| `data/records/mini_more/open_test_L15hex_s42.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18667 | `73aa31364fe8a993e1c5ca8347dcd66bfbe6bc460ad4938a48ec79ff00c4c33d` |
| `data/records/mini_more/open_test_L15hex_s43.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18571 | `ced173c1bbc6166f08b243e1b92624c40e7f291e3895388dc23c0c16664f884e` |
| `data/records/mini_more/open_test_L15hex_s44.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18590 | `b8d3a23e30e5f3569e6e5c586a825764a5fb0351e1a39f98089ee53f37b71cde` |
| `data/records/mini_more/open_test_L15hex_s45.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18640 | `0f8668908c7430d4e14ad0bc0ef7605c6102c0f7114aae83a5588195b0efde5b` |
| `data/records/mini_more/open_test_L15hex_s46.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18611 | `e8bfbca3ee9e23580bf36e2f44c137ef14f7852f830336e9554b82bba52b369d` |
| `data/records/mini_more/open_test_L15hex_s47.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18558 | `57c19c5a10a9bc2ad365ae7cfae48c92f67f850e35a3930eca51cb06130cbe45` |
| `data/records/mini_more/open_test_L15hex_s48.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18675 | `020bfd0c6415c4e6075100c40430735c793ee2a3bfb1d046b8b7fff25092a1d7` |
| `data/records/mini_more/open_test_L15hex_s49.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18648 | `0270686d355fc2a2a7ba55248bf40c9bd29a463b0f47a94b6aac20849d89556d` |
| `data/records/mini_more/open_test_L15hex_s50.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18673 | `ca29093a3b2639d6e1c5d5912160ef7712bfc6c7c5763487bcecc932aabf1ec4` |
| `data/records/mini_more/open_test_L15hex_s51.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18696 | `9968b1993e4eb21036df36baadce13ba6f4f14dd0836443abb7b6ab5cc3d8949` |
| `data/records/mini_more/open_test_L15hex_s52.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18718 | `2fa607e863e704fbb4f0cf3b3fa5192ba007bbbe9f187812844e76d509b03dbc` |
| `data/records/mini_more/open_test_L15hex_s53.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18593 | `966ee2977677fe5a734e86c8ce19f74e8df1082b003b5524ddeb23f649925dd2` |
| `data/records/mini_more/open_test_L15hex_s54.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18539 | `f00117f571aa1f554a8eac57bf15f163a91bb0d359b8c17b3a0a06faa70f0ddf` |
| `data/records/mini_more/open_test_L15hex_s55.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18599 | `166cbab19f34f32bf298a996b36cec7231f0c7e9da175ea7644cb3fa9ac2f111` |
| `data/records/mini_more/open_test_L15hex_s56.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18524 | `29b8eba769fee48e7ef6bd4cdf35b5f11e4d8a8aba78901d74ce039e0f0ad542` |
| `data/records/mini_more/open_test_L15hex_s57.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18571 | `ac7930db10f927ba9085658b9f29ffe4063bc29eec51351ffe79e1bc55065593` |
| `data/records/mini_more/open_test_L15hex_s58.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18556 | `ec086dcefc4fbe6d2889144f22b59dd82f03e68f9077d5c23c72c1e682293e8b` |
| `data/records/mini_more/open_test_L15hex_s59.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18577 | `de1c0afc630f108dbaba1dcffe40c99952048698817447d21942e4524a24745b` |
| `data/records/mini_more/open_test_L15hex_s60.json` | learning records of the 20 further lattices (seeds 41 to 60) | notebook networks, tables | 18653 | `10e18ed8a7c165de7e5ce5f2d7f9a542805f34d571156ba782e3b0dcf862faed` |
| `data/records/open3d_travel/open3d_travel_axis100_b12_g105_t05_M3.json` | three-dimensional volume runs without plasticity (private paths removed) | listed in RECIPES.md | 15380 | `5a581a7ac8a1312738484bf2519e003408af3d768bce9cdc481ceba80bcfd822` |
| `data/records/open3d_travel/open3d_travel_axis111_b12_g105_t05_M3.json` | three-dimensional volume runs without plasticity (private paths removed) | listed in RECIPES.md | 15337 | `a934163b549734da952e28d98eac30253f8c80f1cc11ffd7ff2b4a295a9528a2` |
| `data/records/open3d_travel/open3d_travel_b12_g103_t005_m0_M3.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15238 | `ccd1e2d1913ade97c06e585a38da39886c69f6ef1c58e71fb449c54d7e575ee4` |
| `data/records/open3d_travel/open3d_travel_b12_g103_t00_m0_rest.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15166 | `4012a122e2d4184847b92e2db978777faa039c28145e24055740f4855a773245` |
| `data/records/open3d_travel/open3d_travel_b12_g103_t00_m0_rest.npz` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 3294395 | `54d264752be0eed34ea1783616d17099f91c2c97a04a4cae9a5d10cb73821485` |
| `data/records/open3d_travel/open3d_travel_b12_g103_t01_m0_M3.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15278 | `7c0ebe0fe5de499156ed660a917a43709cdc11e842a47052531f8facfe935565` |
| `data/records/open3d_travel/open3d_travel_b12_g103_t02_m0_M3.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15270 | `239d3514863e1987bff0540fac80c796d66d772768c22f42c5b9259b211779bd` |
| `data/records/open3d_travel/open3d_travel_b12_g103_t10_m0.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15296 | `7841a85fc270e9b6520e8f37b9de4c4bbc0a2b9725ffb24a096b8d2fd775b9c6` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t005_m0_M3.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15254 | `450a5ac6d81e76d899dc6e5929044244fe72182878ffe63c1e68c3516d2b097b` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t00_m0_rest.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15111 | `b16bc51b4100a7e77df0291b432a208b4d614b93884c77dfdf892d27821515cb` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t00_m0_rest.npz` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 3296688 | `84818d17bd23514ec38dcc07a2ab82009b07c1c7afff0444554d5b707cf7db74` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t01_m0_M3.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15258 | `c16e21d2e503fd4b9337128b70863a8ea090a8092497fc2574a822580fcb30d2` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t02_m0.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15284 | `f54481eeaeb076d9a6148d8b9fad294156b312ae2aae716f63ef252f9f3377ae` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t02_m0.npz` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 3273855 | `ad72db2e4cf29232e1cf86317a64b9455a93c9d34284790bdb14728313715fa0` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t05_m0.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15277 | `93fece244824977ab68f5cf7d953e3b0387ecbdccdc1bf0c0cdec16387544e5c` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t05_m0.npz` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 3276872 | `1cd5625f0544f375e0aea79e24b1a44a3c12e8961a610d0fd9ee6a09518dccfd` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t05_m05.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15298 | `909285d65d83f5243df0258ec12d662886316d4a383c8bb54a754e8470c4d6c5` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t05_m0_M3.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15282 | `3721da0e81fd6b8f8e63f9b4a4d8efa27d1e42fb76cf9c293398c29f8fbbb488` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t05_m2.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15344 | `4ef62dc9ec5ea581e4ee99df98494bc0a5fe0fa2a586bcb02bb77c54208cfdb9` |
| `data/records/open3d_travel/open3d_travel_b12_g105_t10_m0.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15322 | `e56b9ab92068373f4140611b20ac64c46c632510b2b858087caf374693a17306` |
| `data/records/open3d_travel/open3d_travel_b12_g110_t00_m0_rest.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15129 | `1a695a1e2045f72d9dbb72c32def7370e5bf4a131d04e57616c1168a152edba8` |
| `data/records/open3d_travel/open3d_travel_b12_g110_t05_m0.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15242 | `f9cb7399f4078f9a13d77d388264a799a8c9375ed21b6d8c578efb93bfb1ca5c` |
| `data/records/open3d_travel/open3d_travel_b12_g110_t10_m0.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15277 | `f155f2ee3f6fd52c6b508702f7dad957b1419be1b9b0fc20e5e2f7064a0215a8` |
| `data/records/open3d_travel/open3d_travel_b12_g110_t10_m0_M3.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15297 | `6b543742ceb007908b3dcb84b1a1a41bb90d5755eb08d4f4f942ace458d8293a` |
| `data/records/open3d_travel/open3d_travel_b20_g105_t05_m0.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 15410 | `7ddf54bb9814f54c20d7101e12e7f94d247aebd027e0bbd24a8e91e9f98d9707` |
| `data/records/open3d_travel/open3d_travel_big_b12_g105_t02_M3.json` | three-dimensional volume runs without plasticity (private paths removed) | listed in RECIPES.md | 15276 | `f19b4014dee174db065e89e66f1ec651ff84194029371bd0cef4c737b1a7d89b` |
| `data/records/open3d_travel/open3d_travel_big_b12_g105_t05_M3.json` | three-dimensional volume runs without plasticity (private paths removed) | listed in RECIPES.md | 8415 | `737feaf63794e118ba87c8167095d9fe430584649b8a0b39cf1169ce64d94ae2` |
| `data/records/open3d_travel/open3d_travel_ramp_b12_t02_m0_M3.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 13940 | `fee651f2124294e246947142f69a95f711ad69e926411a214348dec0d50859c4` |
| `data/records/open3d_travel/open3d_travel_ramp_b12_t05_m0.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 13975 | `1a5a395e77543e6e569997a59ce6b148817c627c1e836227a1b8bdc8c04d2ec1` |
| `data/records/open3d_travel/open3d_travel_ramp_b20_t05_m0.json` | three-dimensional volume runs without plasticity | listed in RECIPES.md | 14120 | `28a3341d8965f86c2f2c745b39a548894b4a57b570662bc45b75261afb66187c` |
| `data/records/push_remeasure/push_remeasure_L15bandR_s24_0.0.json` | push speeds of learned networks, measured three ways (W and its translation average) | listed in RECIPES.md | 1986 | `4b5d6070fcbfcc0fba13250defad07c6b90158e680c80177b30e67fb9f101e89` |
| `data/records/push_remeasure/push_remeasure_L15bandR_s24_0.05_0.02.json` | push speeds of learned networks, measured three ways (W and its translation average) | listed in RECIPES.md | 8340 | `ce5e6d941fd255d8273368c016c696be14ba26b2ea4964ff5d9eb9ac59179cf1` |
| `data/records/push_remeasure/push_remeasure_L15bandR_s25_0.05.json` | push speeds of learned networks, measured three ways (W and its translation average) | listed in RECIPES.md | 4294 | `8b0d8a1491e46d47430452d9711e25efd2190a2242f1f455b51f0741bb9d4d53` |
| `data/records/push_remeasure/push_remeasure_L15hex_s33_0.0.json` | push speeds of learned networks, measured three ways (W and its translation average) | listed in RECIPES.md | 2489 | `6a4dd8a1e8c98c97272f45365b948212b1945ccecbdbfba8fb648cad306213d4` |
| `data/records/push_remeasure/push_remeasure_L15hex_s33_0.05.json` | push speeds of learned networks, measured three ways (W and its translation average) | listed in RECIPES.md | 4723 | `83a2bb76328d7481ead042a54f2cd60284cbcf7e32a15b58a385a1ee699e2af8` |
| `data/records/push_remeasure/push_remeasure_L15hex_s33_0.1_0.2.json` | push speeds of learned networks, measured three ways (W and its translation average) | listed in RECIPES.md | 9091 | `1098a6fb2501c1e8d031f7df5efbf5cf8988a5dc14f5b7db3061b064571f75c3` |
| `data/records/push_remeasure/push_remeasure_L15hex_s39_0.0.json` | push speeds of learned networks, measured three ways (W and its translation average) | listed in RECIPES.md | 2465 | `3105d2c4e0a62b1b23dc9d0009d30870cafc070563f2f20af15d4987e8d50ff5` |
| `data/records/push_remeasure/push_remeasure_L15hex_s39_0.05_0.02.json` | push speeds of learned networks, measured three ways (W and its translation average) | listed in RECIPES.md | 9304 | `d9e94be551af2a1aa0f1a1dfdc66b431ea29fb6bee85333293c63cf750af4c26` |
| `data/records/push_remeasure/push_remeasure_L15hex_s40_0.05_0.1.json` | push speeds of learned networks, measured three ways (W and its translation average) | listed in RECIPES.md | 9156 | `7bd32f8b7e0b287f3e0f8f3762928a3729f6eb389520bdde44576675b39486ba` |
| `data/records/table_s4/L15_analysis_new.json` | inputs of the Table S4 chain | listed in RECIPES.md | 17875 | `7862428fe2fe5d8ef28c71eed5b2008edf12f8b038843a0871e0f6f0942aba77` |
| `data/records/table_s4/mobility_new.txt` | inputs of the Table S4 chain | listed in RECIPES.md | 1920 | `852587734890e7da68166fc0fe9d8d400b88ad36519f9b8323c652d237c85833` |
| `data/records/table_s4/sweep_new_out.jsonl` | inputs of the Table S4 chain | listed in RECIPES.md | 30218 | `ab092544eadb7d8607f6c60f0f151e84be6c47d75142556a39e807a5466ed451` |
| `data/records/table_s4/tableS4_topology_extended.csv` | inputs of the Table S4 chain | listed in RECIPES.md | 4440 | `b878c319ac174089e9b792a81ee006122da2528a4d2e115d2e7f7fa3caeebb65` |
| `data/records/table_s4/tableS4_topology_extended_counts.csv` | inputs of the Table S4 chain | listed in RECIPES.md | 2659 | `9c1020cff5a2718b33fe094b16118c55365b48b35520f6780173b82eca5d04ad` |
| `data/records/table_s4/tableS4_topology_extended_summary.txt` | inputs of the Table S4 chain | listed in RECIPES.md | 3923 | `ac550ba484286113ae83714cbe2fe29bc8ab1a0fb146fe39268ef13bc2ce4520` |
| `data/records/table_s4/topo_d04_new.jsonl` | inputs of the Table S4 chain | listed in RECIPES.md | 6570 | `3059e418f105ad077443bef19fd759e5b9eb4643ecb4e24b513f771a5b54b888` |
| `data/records/table_s4/travel_winding_L15hex_new.json` | inputs of the Table S4 chain | listed in RECIPES.md | 10624 | `e145b3d71be7efe61228ee864424bbf0df9d575b9ed9220a9199ba03c2e680fd` |
| `data/records/topology/sweep_all_out.jsonl` | persistent homology records of the pushed clouds | listed in RECIPES.md | 37883 | `e14adfde099cf9e4db141d3b437e54ea5d813b1261aee4cee886a54d95c35ae2` |
| `data/records/topology/topo_d04_air.jsonl` | persistent homology records of the pushed clouds | listed in RECIPES.md | 3617 | `2b451d53753c19944b9c773ca97347b71e8e5236d55928ce08bff66266a09f76` |
| `data/records/topology/topo_d04_examples.jsonl` | persistent homology records of the pushed clouds | listed in RECIPES.md | 1647 | `7cbbc320be177e50849682c0f188b9f1cf890b3291eda389a65ab6c5dc3b9555` |
| `data/records/topology/topo_d04_final.jsonl` | persistent homology records of the pushed clouds | listed in RECIPES.md | 3617 | `2b451d53753c19944b9c773ca97347b71e8e5236d55928ce08bff66266a09f76` |
| `data/records/topology/topo_d04_mini.jsonl` | persistent homology records of the pushed clouds | listed in RECIPES.md | 3604 | `1add8854a87c83f9ec97bf920a04283e5f9ce061efffda29164f6adcaee2faec` |
| `data/records/two_scale/kernel_report.json` | two-length-scale test: kernels, final patterns and summaries | figS08c | 3107 | `ac605f7fc2264b6c8d7d3cabc0ee249da214dba904301f880d0bc5aa32c5b57e` |
| `data/records/two_scale/kernel_ring_w0.012.npy` | two-length-scale test: kernels, final patterns and summaries | figS08c | 75400 | `792cc6dee8d567e63e654131f1c5d15ac8b65e0ab8fbf0b84479c242e4a4ba44` |
| `data/records/two_scale/picks_ext.json` | two-length-scale test: kernels, final patterns and summaries | listed in RECIPES.md | 980 | `cf51370791b6883f32bfebc10662a91c114cec6d7ed8d1c87f7ab7b1b64b6f8b` |
| `data/records/two_scale/picks_travel.json` | two-length-scale test: kernels, final patterns and summaries | listed in RECIPES.md | 1042 | `aefa4bf07e212580af782147c1d1e5d52409619d5731669a0a5b42d4c0dea7ae` |
| `data/records/two_scale/picks_travel_noise.json` | two-length-scale test: kernels, final patterns and summaries | listed in RECIPES.md | 220 | `8c54eb074b0caa3320cb58af45ec0c379f355d49415657bbe7d98f4cf0c70855` |
| `data/records/two_scale/res/extended_disc/travel.json` | two-length-scale test: kernels, final patterns and summaries | figS08c | 19810 | `3954f9ffbb3acdfdb1bc983558cb014ebe2c53f3d6b559d5077ec99adcc702d6` |
| `data/records/two_scale/res/rest_disc/grp_g1.02.npz` | two-length-scale test: kernels, final patterns and summaries | figS08c | 7363875 | `8cadff58ec06577d37c6aa12309437a1a6ab5d0a0852a212c6bf81c261b99f4d` |
| `data/records/two_scale/res/rest_disc/summary.json` | two-length-scale test: kernels, final patterns and summaries | figS08c | 104451 | `d4d885bef6d79a521ade358921e4baffacb70b2d9091ca53bad9bb633c1d2f41` |
| `data/records/two_scale/res/rest_disc/timecourse.json` | two-length-scale test: kernels, final patterns and summaries | figS08c | 132984 | `6dcd6bf789c7445df8cf2329d4e3e0ea67945198eb7375bd7c966c90bcd5f3fa` |
| `data/records/two_scale/res/travel_disc/grp_all.npz` | two-length-scale test: kernels, final patterns and summaries | figS08c | 8433334 | `a3332b65f017cfb5a02eb633fffb398c73cf38c71a51a98782f63a7ad457ccf6` |
| `data/records/two_scale/res/travel_disc/travel.json` | two-length-scale test: kernels, final patterns and summaries | figS08c | 46194 | `2d165310bc1d0fa3c7db745b7e3d030c466fdf80a0ebe8e241138848f8f762f6` |
| `data/records/two_scale/res/travel_noise_disc/travel.json` | two-length-scale test: kernels, final patterns and summaries | figS08c | 11512 | `356b1fcc7bb2b3b74621cdccbe1699c913074557301238b4c998f78de31811a3` |
| `data/records/wm_band15/open_learn_L15bandR_s26.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55748 | `083d0f8749d7566e58856967bc1ce272a1de171d09e65214448bdf0cf69b624e` |
| `data/records/wm_band15/open_learn_L15bandR_s27.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55554 | `9b1a162b4568f87435c8eff07a80fdf63dfada9484756b64153586bbcefd50f2` |
| `data/records/wm_band15/open_learn_L15bandR_s28.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55807 | `2ad46202cb4b660eb3188ac1ea425773fbd9f8214274b4f37f851dd3aa703a8b` |
| `data/records/wm_band15/open_learn_L15bandR_s29.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55763 | `36f8f51247ca5d420392d72aebc9f3c1e2ac83c7dc2a30ce258e048961e35b70` |
| `data/records/wm_band15/open_learn_L15bandR_s30.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55769 | `76b87fe3d33bea041727fa46c9a890338818e258dacf1ef01ebb5bc148451bdc` |
| `data/records/wm_band15/open_learn_L15bandR_s31.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55658 | `7febafb45842503e46d58645d27d4d28d638b6047418ee0840268c8efc3119f8` |
| `data/records/wm_band15/open_learn_L15bandR_s32.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55730 | `c8aed9713bc5fd2271c5bc9d57ef288f2ff2a1f6fbf501f74fef2aee0c4c0236` |
| `data/records/wm_band15/open_learn_L15bandR_s33.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55638 | `455a80ea3a07fdc860bb7a88963ccd964d302d22a743d2bcb285ca72facf6b53` |
| `data/records/wm_band15/open_learn_L15bandR_s34.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55970 | `81dc1c9e4e284af8caaa5accebf1ef2fab81c0dad635beb3fea5bc9356d52a05` |
| `data/records/wm_band15/open_learn_L15bandR_s35.json` | learning and test records of band networks 26 to 35 (private paths removed) | notebook networks, tables | 55893 | `3e216aff20a95f700cba8fb05080cc3a35b29a893dbc286340d89c236898cc84` |
| `data/records/wm_band15/open_test_L15bandR_s26.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11857 | `bbae8e0aa7cba98f4fb75ba86e59c4879b01420b606f4a0b6d4052cc7eb3e3ce` |
| `data/records/wm_band15/open_test_L15bandR_s27.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11853 | `6f61b71938e075555f673e03a42a64e07d2c0ee6d9178f019b7fe7afc94e719b` |
| `data/records/wm_band15/open_test_L15bandR_s28.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11871 | `c12cb20cfb0b058bb9a4df6e53c4254c2104aae33e777ef368da9010a5344b74` |
| `data/records/wm_band15/open_test_L15bandR_s29.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11840 | `e8a1bf6703c86ccfdff41edd85b56a2f8b6f26668db9d0177b8858480ab0837b` |
| `data/records/wm_band15/open_test_L15bandR_s30.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11857 | `af3c4eb442112a1bfb57c6fe57a92c884698478421182e50720d78ff4c13a3de` |
| `data/records/wm_band15/open_test_L15bandR_s31.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11921 | `b9cb3da9ff982ef8ece0a8f59d1378fca9668c6d1af8a3e423197c49f416083f` |
| `data/records/wm_band15/open_test_L15bandR_s32.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11830 | `d530888bee0d27dc72c7fc88ab6c81c6f421f2d2703a5f5f08b6448c722e48c5` |
| `data/records/wm_band15/open_test_L15bandR_s33.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11885 | `d8670761308d99ca3fb01d6b3937dfbd6e3c4931dfc8fa7735ba88bc952451f2` |
| `data/records/wm_band15/open_test_L15bandR_s34.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11823 | `225cefd0a71cf0faee6e3dafde586443f7873fd1ff40ef6c8621bf96ce770508` |
| `data/records/wm_band15/open_test_L15bandR_s35.json` | learning and test records of band networks 26 to 35 | notebook networks, tables | 11800 | `afb058c38b6e8ec09832f6fc55d4ce8826df58e3517a53114879f39c4a3515c8` |

## Data kept outside the code archive (the data deposit)

These files go in `data/` with the folder names shown. They are not in this folder because together they bring it above 200 MB.

| file | what it is | read by | bytes | SHA-256 |
|---|---|---|---|---|
| `data/records/fig2push/fig2an_L15bandR_s21_W_4000.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 697 | `a05e97a7b19dd80e2fe7858e52fbbcdbb4a4268dba42f4a9c0581c6d6fead8a5` |
| `data/records/fig2push/fig2an_L15bandR_s21_W_4000.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 234566 | `4597596196616df1481a57353417fe2f01352a050fabd819657d63029dfd6c41` |
| `data/records/fig2push/fig2an_L15hex_s21_W_4000.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 813 | `d5ce6d7a65c08c85508f0f4ed28c718019dbb6d4c77399cd8d11c12993e5c242` |
| `data/records/fig2push/fig2an_L15hex_s21_W_4000.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 250081 | `e9f6a1f02938054195054462d1f654aa7dbcb9254c96ed6e0cc931a5c931070e` |
| `data/records/fig2push/fig2an_L15hex_s21_Wbar_1000.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 817 | `e898b1330bfa4545a168a0aeeab1e2af3811fcd4cecca67a8ff5ec683d68d226` |
| `data/records/fig2push/fig2an_L15hex_s21_Wbar_1000.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 61939 | `3a0bd0f02010b390cc61632e035bdefadd802eef626c219a30a9e251efa92da4` |
| `data/records/fig2push/fig2an_L15hex_s31_K_1000.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 811 | `5270ede9f5c17682d0ac91bda9365b5ec8e6cf2b79c0009efc021a3902e0156c` |
| `data/records/fig2push/fig2an_L15hex_s31_K_1000.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 65970 | `d26c750840b089df214fc6a76153ebfd09b509194d6545d2df958371a4ad4b62` |
| `data/records/fig2push/fig2an_push_L15bandR_s21_K_d0.4.json` | principal components, embedding and Betti numbers of a pushed cloud | fig2, notebook fig2 | 812 | `b1527bf028bae1d1f261724df51ea35eb0807aec3f212f91231f73bf1f10fbe8` |
| `data/records/fig2push/fig2an_push_L15bandR_s21_K_d0.4.npz` | principal components, embedding and Betti numbers of a pushed cloud | fig2, notebook fig2 | 723649 | `069f44833d1e3767454b1da27859823e65e60d4574f558baeb1e740191fa6f06` |
| `data/records/fig2push/fig2an_push_L15bandR_s21_W_d0.4.json` | principal components, embedding and Betti numbers of a pushed cloud | fig2, figS02, notebook fig2 | 795 | `1f29b12d51f91cd61c29b347ffd73fa8d16cb8d2dda7a5fa1d2b00b15b042fe5` |
| `data/records/fig2push/fig2an_push_L15bandR_s21_W_d0.4.npz` | principal components, embedding and Betti numbers of a pushed cloud | fig2, fig4, figS02, notebook fig2, notebook fig4 | 711878 | `f1d3c8aba8705a5bd27c72ece36b00a20f850f5e976d56baa54f7f341bc004d9` |
| `data/records/fig2push/fig2an_push_L15bandR_s21_W_d0.8.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 826 | `b823cd72ed3b7cf5c084b17a7ff89519e2b2498f01f6566b97632070594011fb` |
| `data/records/fig2push/fig2an_push_L15bandR_s21_W_d0.8.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 715275 | `5217019acfdaeb9357142075e6b9ac9566fcd3d3bd1c5928f31519ed9eaaa7d3` |
| `data/records/fig2push/fig2an_push_L15bandR_s21_W_d0.8_rel.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 667 | `d089f79e9d88a04ed1ad53f79298c32dd4373782e7358e6550c4c3c60fe02bcf` |
| `data/records/fig2push/fig2an_push_L15bandR_s21_W_d0.8_rel.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 331178 | `5d79adc8667fbcff014af74b2f87e4180470b4c38b86263d2cdd335f1cf6be1d` |
| `data/records/fig2push/fig2an_push_L15hex_s21_W_d0.4.json` | principal components, embedding and Betti numbers of a pushed cloud | fig2, figS02, notebook fig2 | 815 | `240d7ea5e3cf55e9e1ac2d73788c2ebeb8f27ba211068e6d9c7a2622952b0d6d` |
| `data/records/fig2push/fig2an_push_L15hex_s21_W_d0.4.npz` | principal components, embedding and Betti numbers of a pushed cloud | fig2, fig4, figS02, notebook fig2, notebook fig4 | 761430 | `a515c7d811faad748901bc9f602b4522310dbd6abcd86eb1e41bba3b4644bd1d` |
| `data/records/fig2push/fig2an_push_L15hex_s21_W_d0.8.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 816 | `59f58df1bac015dda9f877c5a77c59d6a02fae724ddd504e4aad0036ce060182` |
| `data/records/fig2push/fig2an_push_L15hex_s21_W_d0.8.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 761917 | `76b790b94a45e603471fd00a30eba65a00f7b3c46a7f0ffd37d63f468680dcbb` |
| `data/records/fig2push/fig2an_push_L15hex_s21_W_d0.8_rel.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 816 | `6fdd98d12c7b0ab6c173cdbfea74c824dee05ef3dbf024a9620b26bc89a82022` |
| `data/records/fig2push/fig2an_push_L15hex_s21_W_d0.8_rel.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 353388 | `e479124ecb0e19b926603129dcb004c4bbf9533d98605cef47658aa563a3aacc` |
| `data/records/fig2push/fig2an_push_L15hex_s21_Wbar_d0.4.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 820 | `56479be3965da0c38870ea953e74058635433ed62d0ac277a323ae33b23b705c` |
| `data/records/fig2push/fig2an_push_L15hex_s21_Wbar_d0.4.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 747005 | `41f4cf734081b832752d7910d80e6577e576a02502b4557e411f4fc6444e6732` |
| `data/records/fig2push/fig2an_push_L15hex_s21_Wbar_d0.8.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 822 | `1aaf29ffbe82e6a168c932ba7829e955a49e371d7413d7778a3f706e15ce8f54` |
| `data/records/fig2push/fig2an_push_L15hex_s21_Wbar_d0.8.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 749499 | `c2eea11309866c0978f5b1492fa5f47be68d10f3b91d22d79e86a918c45fe020` |
| `data/records/fig2push/fig2an_push_L15hex_s21_Wbar_d0.8_rel.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 818 | `0dcc89a745609d5732658b1b8eec29fd80df0ddcec20d93a453de839e6b02818` |
| `data/records/fig2push/fig2an_push_L15hex_s21_Wbar_d0.8_rel.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 341809 | `88a9b5025e888f60c8e2a7d9833a5b9a325c3616bf40be1ed9a95d5a5c57cb84` |
| `data/records/fig2push/fig2an_push_L15hex_s31_K_d0.4.json` | principal components, embedding and Betti numbers of a pushed cloud | fig2, figS02, notebook fig2 | 815 | `2fdab60c73db530ac5c202c053544e6c038026dab4416eb3b2979bddd57d3112` |
| `data/records/fig2push/fig2an_push_L15hex_s31_K_d0.4.npz` | principal components, embedding and Betti numbers of a pushed cloud | fig2, figS02, notebook fig2 | 761538 | `247264fab5e1c205816e466d975af71f0f0f5f93e845f73d48cf3fc924744207` |
| `data/records/fig2push/fig2an_push_L15hex_s31_K_d0.8.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 812 | `4362ba5bb5b4983c2fb3a3c9d7cbdc3aaf7ce6d9c3732d21c2fbd062eea95324` |
| `data/records/fig2push/fig2an_push_L15hex_s31_K_d0.8.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 759157 | `54e0297a68b4aa341832d1ce216c65d6fb0132d4195dd79a587aa31ca1e6f551` |
| `data/records/fig2push/fig2an_push_L15hex_s31_K_d0.8_rel.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 813 | `217652bf08fc03b4528b1607c009c9b0d15d8c5710ac1f37cf1b1b842e72e83d` |
| `data/records/fig2push/fig2an_push_L15hex_s31_K_d0.8_rel.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 353323 | `963ee80596cf66ebc62450bf76ab8cd71001d84f43cb5ab31f086aa12ce424e5` |
| `data/records/fig2push/fig2an_push_L15hex_s31_W_d0.4.json` | principal components, embedding and Betti numbers of a pushed cloud | fig2, figS02, notebook fig2 | 810 | `afcbc8d0692b40e68814fe1cd52f11540d729de4233cceedf439143c5c655f95` |
| `data/records/fig2push/fig2an_push_L15hex_s31_W_d0.4.npz` | principal components, embedding and Betti numbers of a pushed cloud | fig2, figS02, notebook fig2 | 757674 | `3329d190d4538720b4075df097fcb29703dd31a9e9a790d8287c52e4782c8682` |
| `data/records/fig2push/fig2an_push_L15hex_s31_W_d0.8.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 809 | `c139768d0f4f82088f1b5a644f583ab2b391cdde8a7a81b19598ce6b67b081e2` |
| `data/records/fig2push/fig2an_push_L15hex_s31_W_d0.8.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 764481 | `3955e9420a717afb076fd116f32904cf32620770d807cac377761e23126ddbd0` |
| `data/records/fig2push/fig2an_push_L15hex_s31_W_d0.8_rel.json` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 807 | `4278bc79031e3f59f23174a17ed21386807b2d0496c6e560fa663cbefece4cbe` |
| `data/records/fig2push/fig2an_push_L15hex_s31_W_d0.8_rel.npz` | principal components, embedding and Betti numbers of a pushed cloud | figS02 | 353458 | `6ab586639537aba6ec1dffbe283a00162baac19a1128775db37692f07f0193b8` |
| `data/records/fig2push/push_L15bandR_s21_K_d0.4.npz` | pushed states of a connectivity (the cloud that is embedded and analysed) | fig2, notebook fig2 | 102368257 | `19441eea8b8fec42c924b6e569c5ba83e90e16fff82b4c977b090302dda6fe82` |
| `data/records/fig2push/push_L15bandR_s21_W_d0.4.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 219 | `a81246f5692c95df0244a7ede20443637e11a03c38ba0bba4e25215aa52f413b` |
| `data/records/fig2push/push_L15bandR_s21_W_d0.4.npz` | pushed states of a connectivity (the cloud that is embedded and analysed) | fig2, notebook fig2 | 105591553 | `fbea94888987a4eb0ef9f29a4ec5b3266216b317d8bfff44bc1b9afe3a342d60` |
| `data/records/fig2push/push_L15bandR_s21_W_d0.8.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 217 | `7fef88e2d78fd1d288fcf0e4aae9f0850fde11e8bdedd6baf564dc8fd0356619` |
| `data/records/fig2push/push_L15bandR_s21_W_d0.8_rel.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 219 | `a7390cc6f19f6f2787fe2d20a3b8681f68e2d1aef562bbfe37b0b2006045a47d` |
| `data/records/fig2push/push_L15hex_s21_W_d0.4.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 217 | `f94b772efc3799326fa4ba1995dea6176588f149a7f699f3c784713fd0bcf004` |
| `data/records/fig2push/push_L15hex_s21_W_d0.4.npz` | pushed states of a connectivity (the cloud that is embedded and analysed) | fig2, notebook fig2 | 103569157 | `46745a84038b4c1f082d87825f720305b539f1290ae340b76cd03c2640d4f1ca` |
| `data/records/fig2push/push_L15hex_s21_W_d0.8.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 198 | `2ff8380faa0937395efed0bc7c0a679f45fcc8a030ad349d073ac1935592b1b3` |
| `data/records/fig2push/push_L15hex_s21_W_d0.8_rel.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 220 | `06b9680be71e3348726daebed914e948c573499bd46c22a9bb8cbd73cef49fec` |
| `data/records/fig2push/push_L15hex_s21_Wbar_d0.4.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 219 | `64ef71b2137d0082c95b847fad1e784a8792746448f30d5db2ea296b39f46f06` |
| `data/records/fig2push/push_L15hex_s21_Wbar_d0.8.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 219 | `7a234ea2abca826b775ca93d1b3895ed30f5a962cbcac5c34c892066d4141c36` |
| `data/records/fig2push/push_L15hex_s21_Wbar_d0.8_rel.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 222 | `e3586549ece1a138f248bd949f83f0f35b5be599814ead2ef95a1ad2d9abb103` |
| `data/records/fig2push/push_L15hex_s31_K_d0.4.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 216 | `d9eb2cf0e27237ba26149d62df7c68aaa48a8e645adf28e1ba6c089c58cbec27` |
| `data/records/fig2push/push_L15hex_s31_K_d0.4.npz` | pushed states of a connectivity (the cloud that is embedded and analysed) | fig2, notebook fig2 | 100639056 | `c9e15481473c826bbf26070abeb4e25d643053d1a5a3b1555bce0ae638ad2a25` |
| `data/records/fig2push/push_L15hex_s31_K_d0.8.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 216 | `a7f57a6c931a7ef32bc4ef228473b71fad69947ec53f8302361b351526025cd8` |
| `data/records/fig2push/push_L15hex_s31_K_d0.8_rel.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 219 | `b1c46ed322d367eac7d2b73506d891ca0730f91ecd6216f5b96cb31eb1d2c1cc` |
| `data/records/fig2push/push_L15hex_s31_W_d0.4.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 219 | `cc11c1e6c312aa6fea23cd5757f466c00072b69e62cec20f6b1d2329ccddca05` |
| `data/records/fig2push/push_L15hex_s31_W_d0.4.npz` | pushed states of a connectivity (the cloud that is embedded and analysed) | fig2, notebook fig2 | 102517212 | `38df7d23cc92617f3e4880e21ab18c7ddb3e73b03f2514c3e49c53bdf83f7c8d` |
| `data/records/fig2push/push_L15hex_s31_W_d0.8.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 217 | `eab3391c86f421a289d7d0078d0b23a901ad617281989229b72fa9f7cfd0eec4` |
| `data/records/fig2push/push_L15hex_s31_W_d0.8_rel.json` | pushed states of a connectivity (the cloud that is embedded and analysed) | figS02 | 220 | `98c6eb8758e2a464bd232db7f48abfce85d5d1099050a4e5bd46c5ef1bde2190` |
| `data/records/fig2push/umap_sub1500_push_L15bandR_s21_K_d0.4.npz` | UMAP embedding of 1,500 pushed states | fig2, notebook fig2 | 30494 | `c59b91e31e7a425f73b46110aa1258a688a01a5309aa4c5c5a55d08554b6d72e` |
| `data/records/fig2push/umap_sub1500_push_L15bandR_s21_W_d0.4.npz` | UMAP embedding of 1,500 pushed states | fig2, fig4, notebook fig2, notebook fig4 | 30494 | `ffc89555729524408c9d8f231d3357deb0db582cc5cfb1f6d99afe5bc7ca6917` |
| `data/records/fig2push/umap_sub1500_push_L15hex_s21_W_d0.4.npz` | UMAP embedding of 1,500 pushed states | fig2, fig4, notebook fig2, notebook fig4 | 30494 | `88fe95fd54bf65beec3500899473967e798ac6d5d6566592713e57802501288f` |
| `data/records/fig2push/umap_sub1500_push_L15hex_s31_K_d0.4.npz` | UMAP embedding of 1,500 pushed states | fig2, notebook fig2 | 30494 | `46a027a60dc899056fc6e3f305b7467c38bb5a17e5ecc45e75e4af64685eb835` |
| `data/records/fig2push/umap_sub1500_push_L15hex_s31_W_d0.4.npz` | UMAP embedding of 1,500 pushed states | fig2, notebook fig2 | 30494 | `8bbb6fca2ac8dbdf7a47ada2ddb0a83ab1e3475c10c5a5076cf63d58c85cde93` |
| `data/records/pushmapB/hdB_L15bandR_s21.npz` | firing maps along a simulated path, or against head direction | fig2, notebook fig2 | 9763193 | `ce28081fb3741c2c2450b09a20c9a70d48ed506054b5fd08f75336c1b273ceff` |
| `data/records/pushmapB/pushmapB_L15hex_s21.npz` | firing maps along a simulated path, or against head direction | fig2, figS04, notebook fig2 | 9706521 | `15d236efaaf3113216a27936bcdf23518f4b71e000eafac924f6379abf86c5aa` |
| `data/records/pushmapB/pushmapB_L15hex_s25.npz` | firing maps along a simulated path, or against head direction | figS04 | 9669538 | `c559a4a572b6c360f9765a9576b728e41aea58005ffb07a75a719bbf9eaf8842` |
| `data/records/pushmapB/pushmapB_L15hex_s30.npz` | firing maps along a simulated path, or against head direction | figS04 | 9685555 | `ef1aa4948b91b4fb463e039e54be94ccc2a4fcd782424e24735ee761b6de6d4d` |
| `data/records/pushmapB/pushmapB_L15hex_s31.npz` | firing maps along a simulated path, or against head direction | fig2, figS04, notebook fig2 | 9739297 | `05c48924f9785a57a8c32ee517aece20b20cc34f3ae886105a9b4ff03fd63a5f` |
| `data/records/pushmapB/pushmapB_L15hex_s36.npz` | firing maps along a simulated path, or against head direction | figS04 | 9714500 | `342ccbc2e64bc6e8d7c74b5a3e3cc1603ea975de727e4c71cafffee6d0ee9034` |
| `data/records/pushmapB/pushmapB_L15hex_s38.npz` | firing maps along a simulated path, or against head direction | figS04 | 9751507 | `b8a259edd52579272ee6d2c2e3689413bf352f57901abedc7ac5c98721dad665` |

## Records whose private paths were removed

The text of these records had paths of the machines they were written on (the `cache` field of a learning record, the folders of
a provenance file) or the name of a private folder or machine replaced by the file name or a neutral description; no number was changed.

- `data/published/gu2018_fig4g_provenance.json`
- `data/published/gu2018_figS3j_provenance.json`
- `data/published/gu2018_figS4j_provenance.json`
- `data/published/gu2018_figS4l_provenance.json`
- `data/published/heys2014_fig4b_provenance.json`
- `data/published/heys2014_fig4c_provenance.json`
- `data/records/band15air/open_learn_L15bandR_s36.json`
- `data/records/band15air/open_learn_L15bandR_s37.json`
- `data/records/band15air/open_learn_L15bandR_s38.json`
- `data/records/band15air/open_learn_L15bandR_s39.json`
- `data/records/band15air/open_learn_L15bandR_s40.json`
- `data/records/edge_fig_source/edge_fig.log`
- `data/records/fig1_recipe_snap.json`
- `data/records/fig4_rivals/r1_fits.json`
- `data/records/fig4_rivals/r2_boot_dog.json`
- `data/records/hebb_norm/open_learn_L15bandRHS_s21.json`
- `data/records/hebb_norm/open_learn_L15bandRHS_s22.json`
- `data/records/hebb_norm/open_learn_L15bandRHS_s23.json`
- `data/records/hebb_norm/open_learn_L15bandRHS_s24.json`
- `data/records/hebb_norm/open_learn_L15bandRHS_s25.json`
- `data/records/hebb_norm/open_learn_L15hexHS_s21.json`
- `data/records/hebb_norm/open_learn_L15hexHS_s22.json`
- `data/records/hebb_norm/open_learn_L15hexHS_s23.json`
- `data/records/hebb_norm/open_learn_L15hexHS_s24.json`
- `data/records/hebb_norm/open_learn_L15hexHS_s25.json`
- `data/records/hebb_norm/quick2/open_learn_Q2_band_cov.json`
- `data/records/hebb_norm/quick2/open_learn_Q2_band_hebb_div.json`
- `data/records/hebb_norm/quick2/open_learn_Q2_band_hebb_sub.json`
- `data/records/hebb_norm/quick2/open_learn_Q2_hex_cov.json`
- `data/records/hebb_norm/quick2/open_learn_Q2_hex_hebb_div.json`
- `data/records/hebb_norm/quick2/open_learn_Q2_hex_hebb_sub.json`
- `data/records/heys_forward.json`
- `data/records/jitter_results/mini/open_learn_JIT2hex_j0.2_hsh_i15_s41.json`
- `data/records/jitter_results/mini/open_learn_JIT2hex_j0.2_hsh_i15_s42.json`
- `data/records/jitter_results/mini/open_learn_JIT2hex_j0.2_hsh_i15_s43.json`
- `data/records/jitter_results/mini/open_learn_JIT2hex_j0_i15_s41.json`
- `data/records/jitter_results/mini/open_learn_JIT2hex_j0_i15_s42.json`
- `data/records/jitter_results/mini/open_learn_JIT2hex_j0_i15_s43.json`
- `data/records/jitter_results/wm/open_learn_JIT2band_j0.1_hsh_s41.json`
- `data/records/jitter_results/wm/open_learn_JIT2band_j0.1_hsh_s42.json`
- `data/records/jitter_results/wm/open_learn_JIT2band_j0.1_hsh_s43.json`
- `data/records/jitter_results/wm/open_learn_JIT2band_j0.2_hsh_s41.json`
- `data/records/jitter_results/wm/open_learn_JIT2band_j0.2_hsh_s42.json`
- `data/records/jitter_results/wm/open_learn_JIT2band_j0.2_hsh_s43.json`
- `data/records/jitter_results/wm/open_learn_JIT2hex_j0.1_hsh_i15_s41.json`
- `data/records/jitter_results/wm/open_learn_JIT2hex_j0.1_hsh_i15_s42.json`
- `data/records/jitter_results/wm/open_learn_JIT2hex_j0.1_hsh_i15_s43.json`
- `data/records/micromap_model.json`
- `data/records/mini_more/open_learn_L15hex_s41.json`
- `data/records/mini_more/open_learn_L15hex_s42.json`
- `data/records/mini_more/open_learn_L15hex_s43.json`
- `data/records/mini_more/open_learn_L15hex_s44.json`
- `data/records/mini_more/open_learn_L15hex_s45.json`
- `data/records/mini_more/open_learn_L15hex_s46.json`
- `data/records/mini_more/open_learn_L15hex_s47.json`
- `data/records/mini_more/open_learn_L15hex_s48.json`
- `data/records/mini_more/open_learn_L15hex_s49.json`
- `data/records/mini_more/open_learn_L15hex_s50.json`
- `data/records/mini_more/open_learn_L15hex_s51.json`
- `data/records/mini_more/open_learn_L15hex_s52.json`
- `data/records/mini_more/open_learn_L15hex_s53.json`
- `data/records/mini_more/open_learn_L15hex_s54.json`
- `data/records/mini_more/open_learn_L15hex_s55.json`
- `data/records/mini_more/open_learn_L15hex_s56.json`
- `data/records/mini_more/open_learn_L15hex_s57.json`
- `data/records/mini_more/open_learn_L15hex_s58.json`
- `data/records/mini_more/open_learn_L15hex_s59.json`
- `data/records/mini_more/open_learn_L15hex_s60.json`
- `data/records/open3d_travel/open3d_travel_axis100_b12_g105_t05_M3.json`
- `data/records/open3d_travel/open3d_travel_axis111_b12_g105_t05_M3.json`
- `data/records/open3d_travel/open3d_travel_big_b12_g105_t02_M3.json`
- `data/records/open3d_travel/open3d_travel_big_b12_g105_t05_M3.json`
- `data/records/open_learn_L15bandR_s21.json`
- `data/records/open_learn_L15bandR_s22.json`
- `data/records/open_learn_L15bandR_s23.json`
- `data/records/open_learn_L15bandR_s24.json`
- `data/records/open_learn_L15bandR_s25.json`
- `data/records/open_learn_L15band_s21.json`
- `data/records/open_learn_L15band_s22.json`
- `data/records/open_learn_L15band_s23.json`
- `data/records/open_learn_L15band_s24.json`
- `data/records/open_learn_L15band_s25.json`
- `data/records/open_learn_L15band_s26.json`
- `data/records/open_learn_L15band_s27.json`
- `data/records/open_learn_L15band_s28.json`
- `data/records/open_learn_L15band_s29.json`
- `data/records/open_learn_L15band_s30.json`
- `data/records/open_learn_L15band_s31.json`
- `data/records/open_learn_L15band_s32.json`
- `data/records/open_learn_L15band_s33.json`
- `data/records/open_learn_L15band_s34.json`
- `data/records/open_learn_L15band_s35.json`
- `data/records/open_learn_L15band_s36.json`
- `data/records/open_learn_L15band_s37.json`
- `data/records/open_learn_L15band_s38.json`
- `data/records/open_learn_L15band_s39.json`
- `data/records/open_learn_L15band_s40.json`
- `data/records/open_learn_L15dt05_s21.json`
- `data/records/open_learn_L15dt10_s21.json`
- `data/records/open_learn_L15hex_s21.json`
- `data/records/open_learn_L15hex_s22.json`
- `data/records/open_learn_L15hex_s23.json`
- `data/records/open_learn_L15hex_s24.json`
- `data/records/open_learn_L15hex_s25.json`
- `data/records/open_learn_L15hex_s26.json`
- `data/records/open_learn_L15hex_s27.json`
- `data/records/open_learn_L15hex_s28.json`
- `data/records/open_learn_L15hex_s29.json`
- `data/records/open_learn_L15hex_s30.json`
- `data/records/open_learn_L15hex_s31.json`
- `data/records/open_learn_L15hex_s32.json`
- `data/records/open_learn_L15hex_s33.json`
- `data/records/open_learn_L15hex_s34.json`
- `data/records/open_learn_L15hex_s35.json`
- `data/records/open_learn_L15hex_s36.json`
- `data/records/open_learn_L15hex_s37.json`
- `data/records/open_learn_L15hex_s38.json`
- `data/records/open_learn_L15hex_s39.json`
- `data/records/open_learn_L15hex_s40.json`
- `data/records/open_learn_L15hexb0.3_s21.json`
- `data/records/open_learn_L15hexb0.3_s22.json`
- `data/records/open_learn_L15hexb0.3_s23.json`
- `data/records/open_learn_L15hexb0.6_s21.json`
- `data/records/open_learn_L15hexb0.6_s22.json`
- `data/records/open_learn_L15hexb0.6_s23.json`
- `data/records/open_learn_L15hexfb_s21.json`
- `data/records/open_learn_L15hexfb_s22.json`
- `data/records/open_learn_L15hexfb_s23.json`
- `data/records/open_learn_L30hex_s25.json`
- `data/records/open_learn_L30hex_s29.json`
- `data/records/open_learn_L30hex_s30.json`
- `data/records/open_learn_L30hex_s31.json`
- `data/records/open_learn_L30hex_s36.json`
- `data/records/open_learn_L30hex_s38.json`
- `data/records/open_learn_L60band_s30.json`
- `data/records/open_learn_L60band_s33.json`
- `data/records/open_learn_L60band_s36.json`
- `data/records/open_learn_L60band_s37.json`
- `data/records/open_learn_L60band_s39.json`
- `data/records/open_learn_L60hex_s25.json`
- `data/records/open_learn_L60hex_s29.json`
- `data/records/open_learn_L60hex_s30.json`
- `data/records/open_learn_L60hex_s31.json`
- `data/records/open_learn_L60hex_s36.json`
- `data/records/open_learn_L60hex_s38.json`
- `data/records/open_learn_NAhex_i15.json`
- `data/records/open_learn_NAhex_i2.json`
- `data/records/open_learn_NAhex_i26.json`
- `data/records/open_learn_NAhex_i27.5.json`
- `data/records/open_learn_NAhex_i29.json`
- `data/records/open_learn_b15band_s1.json`
- `data/records/open_learn_b15band_s12.json`
- `data/records/open_learn_b15band_s13.json`
- `data/records/open_learn_b15band_s2.json`
- `data/records/open_learn_b15band_s8.json`
- `data/records/open_learn_b15hex_i2.json`
- `data/records/open_learn_b15hex_i20.json`
- `data/records/open_learn_b15hex_i22.5.json`
- `data/records/open_learn_b15hex_i25.json`
- `data/records/open_learn_b15hex_i28.json`
- `data/records/open_learn_b15hex_i4.json`
- `data/records/open_learn_b2band_s1.json`
- `data/records/open_learn_b2band_s12.json`
- `data/records/open_learn_b2band_s13.json`
- `data/records/open_learn_b2band_s2.json`
- `data/records/open_learn_b2band_s8.json`
- `data/records/open_learn_b2hex_i2.json`
- `data/records/open_learn_b2hex_i20.json`
- `data/records/open_learn_b2hex_i22.5.json`
- `data/records/open_learn_b2hex_i25.json`
- `data/records/open_learn_b2hex_i28.json`
- `data/records/open_learn_b2hex_i4.json`
- `data/records/open_learn_conv_dt0.05_i10.json`
- `data/records/open_learn_conv_dt0.1_i10.json`
- `data/records/open_learn_dband_ft10_s2.json`
- `data/records/open_learn_dband_ft10_s3.json`
- `data/records/open_learn_dband_ft_s1.json`
- `data/records/open_learn_dband_t.json`
- `data/records/open_learn_dbdir_t_R0.4_e2000_s1.json`
- `data/records/open_learn_dbdir_t_R0.4_e2000_s2.json`
- `data/records/open_learn_dbdir_t_R0.8_e500_s1.json`
- `data/records/open_learn_dbdir_t_R0.8_e500_s2.json`
- `data/records/open_learn_dbdir_t_R1_e500_s1.json`
- `data/records/open_learn_dbdir_t_R1_e500_s2.json`
- `data/records/open_learn_ddir_t_seed1_R0.4_e2000.json`
- `data/records/open_learn_ddir_t_seed1_R0.4_e500.json`
- `data/records/open_learn_ddir_t_seed1_R0.8_e500.json`
- `data/records/open_learn_ddir_t_seed2_R0.4_e2000.json`
- `data/records/open_learn_ddir_t_seed2_R0.4_e500.json`
- `data/records/open_learn_ddir_t_seed2_R0.8_e500.json`
- `data/records/open_learn_ddir_t_seed2_R1_e500.json`
- `data/records/open_learn_dhex_ftshort_s1.json`
- `data/records/open_learn_dhex_ftshort_s2.json`
- `data/records/open_learn_dhex_ftshort_s3.json`
- `data/records/open_learn_dhex_ftshort_s4.json`
- `data/records/open_learn_dhex_t_s1.json`
- `data/records/open_learn_dhex_t_s2.json`
- `data/records/open_learn_dhex_t_s3.json`
- `data/records/open_learn_dhex_t_s4.json`
- `data/records/open_learn_dhex_tbig_i15.json`
- `data/records/open_learn_dscan_ft_i10.json`
- `data/records/open_learn_dscan_ft_i15.json`
- `data/records/open_learn_dscan_ft_i20.json`
- `data/records/open_learn_dscan_ft_i25.json`
- `data/records/open_learn_dscan_ft_i5.json`
- `data/records/open_learn_dscan_t_i0.json`
- `data/records/open_learn_dscan_t_i10.json`
- `data/records/open_learn_dscan_t_i15.json`
- `data/records/open_learn_dscan_t_i20.json`
- `data/records/open_learn_dscan_t_i25.json`
- `data/records/open_learn_dscan_t_i30.json`
- `data/records/open_learn_dscan_t_i5.json`
- `data/records/open_learn_dstatic_s1.json`
- `data/records/open_learn_dstatic_s2.json`
- `data/records/open_learn_dstatic_s3.json`
- `data/records/open_learn_dstatic_s4.json`
- `data/records/open_learn_dstatic_s5.json`
- `data/records/open_learn_hjitL_band.json`
- `data/records/open_learn_hjitL_hex.json`
- `data/records/open_learn_hjitt02.json`
- `data/records/open_learn_hjitt02t02.json`
- `data/records/open_learn_jitt005.json`
- `data/records/open_learn_jitt02.json`
- `data/records/open_learn_jitt02t03.json`
- `data/records/open_learn_jitt05.json`
- `data/records/open_learn_jittft02.json`
- `data/records/open_learn_jittft05t01.json`
- `data/records/open_learn_l15band_s1.json`
- `data/records/open_learn_l15band_s12.json`
- `data/records/open_learn_l15band_s2.json`
- `data/records/open_learn_l15band_s6.json`
- `data/records/open_learn_l15band_s8.json`
- `data/records/open_learn_l15hex_i2.json`
- `data/records/open_learn_l15hex_i20.json`
- `data/records/open_learn_l15hex_i22.5.json`
- `data/records/open_learn_l15hex_i25.json`
- `data/records/open_learn_l15hex_i28.json`
- `data/records/open_learn_l15hex_i4.json`
- `data/records/open_learn_oband_ft_s1.json`
- `data/records/open_learn_ohex_f_s1.json`
- `data/records/open_learn_ohex_ft_s1.json`
- `data/records/open_learn_ohex_ft_s2.json`
- `data/records/open_learn_ohex_ft_s3.json`
- `data/records/open_learn_ohex_ft_wide_s1.json`
- `data/records/open_learn_rband_a13_t0.05_s1.json`
- `data/records/open_learn_rband_a13_t0.05_s2.json`
- `data/records/open_learn_rband_a13_t0.1_s1.json`
- `data/records/open_learn_rband_a13_t0.1_s2.json`
- `data/records/open_learn_rhex_a13_t0.05_s1.json`
- `data/records/open_learn_rhex_a13_t0.05_s2.json`
- `data/records/open_learn_rhex_a13_t0.1_s1.json`
- `data/records/open_learn_rhex_a13_t0.1_s2.json`
- `data/records/open_learn_rjit_band_j0.05.json`
- `data/records/open_learn_rjit_band_j0.1.json`
- `data/records/open_learn_rsq_sharp_s1.json`
- `data/records/open_learn_rsq_sharp_s2.json`
- `data/records/open_learn_s20band_s1.json`
- `data/records/open_learn_s20band_s10.json`
- `data/records/open_learn_s20band_s11.json`
- `data/records/open_learn_s20band_s12.json`
- `data/records/open_learn_s20band_s13.json`
- `data/records/open_learn_s20band_s14.json`
- `data/records/open_learn_s20band_s15.json`
- `data/records/open_learn_s20band_s16.json`
- `data/records/open_learn_s20band_s17.json`
- `data/records/open_learn_s20band_s18.json`
- `data/records/open_learn_s20band_s19.json`
- `data/records/open_learn_s20band_s2.json`
- `data/records/open_learn_s20band_s20.json`
- `data/records/open_learn_s20band_s3.json`
- `data/records/open_learn_s20band_s4.json`
- `data/records/open_learn_s20band_s5.json`
- `data/records/open_learn_s20band_s6.json`
- `data/records/open_learn_s20band_s7.json`
- `data/records/open_learn_s20band_s8.json`
- `data/records/open_learn_s20band_s9.json`
- `data/records/open_learn_s20hex_s1.json`
- `data/records/open_learn_s20hex_s10.json`
- `data/records/open_learn_s20hex_s11.json`
- `data/records/open_learn_s20hex_s12.json`
- `data/records/open_learn_s20hex_s13.json`
- `data/records/open_learn_s20hex_s14.json`
- `data/records/open_learn_s20hex_s15.json`
- `data/records/open_learn_s20hex_s16.json`
- `data/records/open_learn_s20hex_s17.json`
- `data/records/open_learn_s20hex_s18.json`
- `data/records/open_learn_s20hex_s19.json`
- `data/records/open_learn_s20hex_s2.json`
- `data/records/open_learn_s20hex_s20.json`
- `data/records/open_learn_s20hex_s3.json`
- `data/records/open_learn_s20hex_s4.json`
- `data/records/open_learn_s20hex_s5.json`
- `data/records/open_learn_s20hex_s6.json`
- `data/records/open_learn_s20hex_s7.json`
- `data/records/open_learn_s20hex_s8.json`
- `data/records/open_learn_s20hex_s9.json`
- `data/records/open_learn_stopped_runs.json`
- `data/records/open_ringmaps_L15bandR_s21_W.json`
- `data/records/open_ringmaps_L15bandR_s22_W.json`
- `data/records/wm_band15/open_learn_L15bandR_s26.json`
- `data/records/wm_band15/open_learn_L15bandR_s27.json`
- `data/records/wm_band15/open_learn_L15bandR_s28.json`
- `data/records/wm_band15/open_learn_L15bandR_s29.json`
- `data/records/wm_band15/open_learn_L15bandR_s30.json`
- `data/records/wm_band15/open_learn_L15bandR_s31.json`
- `data/records/wm_band15/open_learn_L15bandR_s32.json`
- `data/records/wm_band15/open_learn_L15bandR_s33.json`
- `data/records/wm_band15/open_learn_L15bandR_s34.json`
- `data/records/wm_band15/open_learn_L15bandR_s35.json`
