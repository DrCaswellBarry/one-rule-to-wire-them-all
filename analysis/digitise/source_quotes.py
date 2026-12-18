"""Short quotations that define the published statistics, with page references (provenance of the digitised data).

Short quotations (under 15 words each) from the two publications that define the plotted statistics, with page references. They are
imported by the digitising scripts, which write them into the provenance files in `data/published/`.

Every quotation was matched by program against the text layer of the publisher PDFs (whitespace and ligatures normalised). Notes on the
text layer: the micro sign is exported as "m" (so "30 mm" in the layer is 30 um on the page); "3" stands for the multiplication sign;
line-break hyphenation was removed. `pdf_page` is the page index inside the PDF file (1-based); `journal_page` is the printed page (the
STAR Methods pages of Gu et al. are e1 to e16; the main-text pages of Heys et al. are 1079 to 1090 and their supplement is printed 1 to
15).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)

GU2018 = {
    "citation": "Gu Y, et al. (2018) A Map-like Micro-Organization of Grid Cells in the Medial Entorhinal Cortex. Cell 175:736-750. doi:10.1016/j.cell.2018.08.066",
    "fig4G_quantity_and_inclusion": [
        dict(q="Pairwise phase versus physical distances of all module 1 cells", pdf_page=7, journal_page="741", what="Fig 4G legend: module 1 = module with the smallest spacing"),
        dict(q="10,246 cell pairs in 17 modules of six", pdf_page=7, journal_page="741", what="number of pairs / modules (legend continues 'mice')"),
        dict(q="we computed all physical distances between cell pairs in a given FOV", pdf_page=26, journal_page="e10", what="physical distance X: all pairs within each FOV, concatenated across FOVs"),
        dict(q="the distance of their starting points in the same unit-rhombus", pdf_page=26, journal_page="e10", what="phase distance Y between two co-modular cells"),
        dict(q="calculated as the shortest distance between the starting point of cell a", pdf_page=26, journal_page="e10", what="minimum over the nine lattice-equivalent positions of cell b"),
        dict(q="to parallel slices in a 2D triangular lattice", pdf_page=24, journal_page="e8", what="phases are estimated by fitting each cell's 1D DF/F response on the VR track (best-fit slice start point)"),
        dict(q="quantified by the Pearson's linear correlation coefficient between them", pdf_page=25, journal_page="e9", what="slice-fit score (data vs modelled 1D slice)"),
        dict(q="absolute error: 0.08 ± 0.01", pdf_page=8, journal_page="742", what="accuracy of 1D-derived vs 2D 'ground truth' phase distances (linear correlation r^2 = 0.71)"),
    ],
    "fig4G_binning_error_bars_shuffle": [
        dict(q="binned the elements of X using a bin width of 30 µm", pdf_page=26, journal_page="e10", what="30-um bins of physical distance; curve plotted against bin centres (15, 45, ... um)"),
        dict(q="the mean and standard errors of each group were calculated", pdf_page=26, journal_page="e10", what="per-bin mean and standard error of Y"),
        dict(q="Error bars: mean ± SEM", pdf_page=8, journal_page="742", what="legend of Fig 4 (applies to 4G bars)"),
        dict(q="randomly permuting the elements of Y with respect to X", pdf_page=26, journal_page="e10", what="shuffle: permute phase distances over pairs, pooled across FOVs"),
        dict(q="generated 100 such shuffled (binned) curves and took their average", pdf_page=26, journal_page="e10", what="grey curve = mean of 100 shuffled binned curves"),
        dict(q="further (in absolute value) from the value of the mean shuffled curve", pdf_page=26, journal_page="e10", what="significance rule per bin (95% of shuffled curves)"),
        dict(q="percentage of shuffled data points that are below", pdf_page=8, journal_page="742", what="legend: p-values in (E),(G); *p<=0.05, **p<=0.01, ***p<=0.001"),
    ],
    "dataset_sizes_fov": [
        dict(q="410 × 410 µm FOV", pdf_page=20, journal_page="e4", what="field of view 410 x 410 um (512 x 512 px); 'size of the FOV was 410 um x 410 um (0.168 mm2)' on PDF p.19"),
        dict(q="294 grid and 631 non-grid cells in 18 FOVs of six mice", pdf_page=5, journal_page="739", what="Fig 2D: all grid cells (the module-1 subset in 4G is not itemised)"),
        dict(q="among the 33 identified modules with at least 14 cells", pdf_page=8, journal_page="742", what="29 of these modules had >=5 autocorrelogram maxima (used in S4J, n = 29)"),
        dict(q="a grid cell must have at least two spatial fields on a track", pdf_page=23, journal_page="e7", what="1D grid-cell classifier, criterion 1 of 5 (classifier follows Domnisoru 2013 / Yoon 2016)"),
        dict(q="non-overlapping 5cm bins", pdf_page=21, journal_page="e5", what="mean DF/F vs track position, 5-cm bins; frames below a per-session speed threshold excluded"),
    ],
    "figS4J_S4L": [
        dict(q="Each dot represents one module (n = 29)", pdf_page=40, journal_page="Figure S4 legend", what="S4J: one dot per module; red dashed = best-fit line; p = 3.4e-5"),
        dict(q="mean distance from these six vertices to the origin", pdf_page=27, journal_page="e11", what="S4J y: spacing of phase clusters (six autocorrelogram maxima nearest the origin of the phase-cluster autocorrelogram)"),
        dict(q="individual distances from the six vertices to the origin", pdf_page=27, journal_page="e11", what="S4L: individual (not mean) vertex distances"),
        dict(q="spacing of this lattice and the angle of the best fit slices", pdf_page=25, journal_page="e9", what="S4J x: spacing of the best-fit (spatial-tuning) lattice of the module, from the slice fits"),
    ],
}

HEYS2014 = {
    "citation": "Heys JG, Rangarajan KV, Dombeck DA (2014) The Functional Micro-organization of Grid Cells Revealed by Cellular-Resolution Imaging. Neuron 84:1079-1090. doi:10.1016/j.neuron.2014.10.048",
    "fig4B_quantity_and_inclusion": [
        dict(q="computed as the Pearson's correlation between the mean DF/F versus track position traces", pdf_page=10, journal_page="1088", what="the correlated quantity: mean DF/F vs 5-cm track-position profile of each cell ('mean track firing pattern')"),
        dict(q="function of linear track position in 5 cm bins", pdf_page=10, journal_page="1088", what="track profile resolution"),
        dict(q="continuous running periods greater than 30 cm in length", pdf_page=10, journal_page="1088", what="time points kept only during running bouts >30 cm ..."),
        dict(q="running velocity was greater than 1 cm/s", pdf_page=10, journal_page="1088", what="... with velocity >1 cm/s"),
        dict(q="grid cells were defined based on the classifier developed and outlined", pdf_page=10, journal_page="1088", what="grid-cell inclusion (Domnisoru et al. 2013): >=3 in/out-of-field transitions; in-field mean DF/F >= 2x out-of-field; 30% of bins assigned; widest field <100 cm"),
        dict(q="the widest grid field was less than 100 cm", pdf_page=10, journal_page="1088", what="criterion (4) of the grid-cell classifier"),
        dict(q="Euclidean distance between the centroids of each neuron's ROI", pdf_page=10, journal_page="1088", what="anatomical distance between two cells (2D, in the imaging plane)"),
        dict(q="from neurons separated by more than 20 microns were included", pdf_page=10, journal_page="1088", what="pairs closer than 20 um are excluded (possible signal cross-talk)"),
        dict(q="combined the results from all 16 imaging fields", pdf_page=6, journal_page="1084", what="all pairs from all 16 fields pooled for Fig 4B"),
    ],
    "fig4B_moving_average_bins_shuffle": [
        dict(q="within a 30 micron pairwise distance window centered upon each micron", pdf_page=10, journal_page="1088", what="thick dark line: 30-um moving average at every micron, for distances >20 um"),
        dict(q="binning the pairwise distances into 10 micron bins", pdf_page=10, journal_page="1088", what="thin dark line: mean correlation in each 10-um bin"),
        dict(q="randomly assigned the mean track firing pattern of a different grid cell", pdf_page=10, journal_page="1088", what="shuffle: positions fixed, track profiles reassigned among grid cells within each imaging field"),
        dict(q="within each imaging field the grid cells were left in the same location", pdf_page=10, journal_page="1088", what="shuffle is within field"),
        dict(q="randomization procedure was repeated 1,000 times", pdf_page=10, journal_page="1088", what="1,000 shuffles; the same sliding-window procedure is applied to each"),
        dict(q="number of times the real data mean correlation was greater than", pdf_page=10, journal_page="1088", what="bootstrap p per 30-um window (or 'less than'), divided by 1,000"),
        dict(q="light bands depicting SEM", pdf_page=6, journal_page="1084", what="Fig 4B legend: the gray band is SEM"),
        dict(q="All data in the figures are presented as mean ± SD", pdf_page=10, journal_page="1088", what="Methods general statement; the exceptions listed are 4C, S2C and S4B only - INCONSISTENT with the 4B legend, see report"),
        dict(q="where error represents SEM", pdf_page=10, journal_page="1088", what="completes the sentence: '... except in reference to the plots shown in Figures 4C, S2C, and S4B, where error represents SEM'"),
    ],
    "fig4C_bars": [
        dict(q="position bins were chosen containing all micron steps in contiguous regions", pdf_page=6, journal_page="1084", what="bins 20-50, 111-147, 200-256 um chosen from the contiguous stretches where real vs shuffle was above / below / not different"),
        dict(q="Error bars indicate SEM", pdf_page=6, journal_page="1084", what="Fig 4C legend (ANOVA p<1e-9; post hoc Tukey-Kramer **p<0.01 given in the text)"),
    ],
    "dataset_sizes_fov": [
        dict(q="we identified 259 neurons as grid cells (out of 1,122 identified active neurons)", pdf_page=2, journal_page="1080", what="grid cells / active neurons, 16 imaging fields, 7 mice"),
        dict(q="range of 9–34 grid cells/field", pdf_page=2, journal_page="1080", what="grid cells per field 16 ± 7 (mean ± SD)"),
        dict(q="380–450 µm medial-lateral by 300–370 µm dorsal-ventral", pdf_page=2, journal_page="1080", what="field-of-view size (16 fields in 7 mice)"),
    ],
    "SI": [
        dict(q="Thin dark line represents mean of data binned at 10 micron increments", pdf_page=11, journal_page="SI 10", what="SI Fig S4A legend (same plot for grid cells, plus non-grid cells in blue)"),
        dict(q="light bands depicting SEM", pdf_page=11, journal_page="SI 10", what="SI Fig S4A legend"),
        dict(q="Error bars indicate SEM", pdf_page=12, journal_page="SI 11", what="SI Fig S4B legend (grid and non-grid bars)"),
    ],
}
