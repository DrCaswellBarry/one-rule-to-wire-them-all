"""Figure S8, panels F to L: a coupling with two preferred wavelengths and the loophole in "a sheet learns at most a torus".

Serves Figure S8 (supplement page S8; Results, "Properties of the sheet determine which attractor forms and how complex it can be", and STAR Methods, "Two length scales").
A coupling with two preferred wavelengths in the ratio 2 cos 15 deg can sustain a twelvefold quasipattern, which has four independent
phases, but only just above threshold, and the quasipattern did not form while propagating. This script labels the panels A to G; the
supplement page uses the letters F to L (LETTER_MAP="A=F,B=G,C=H,D=I,E=J,F=K,G=L", with SAVE_AS=cmpS7_c).
  A  Radial Fourier transform of the coupling used throughout and of the two-wavelength coupling (two narrow rings).
  B, C  A quasipattern that formed from noise at rest (loop gain 1.02, beta 0.3) and its power spectrum.
  D, E  A quasipattern after 3,000 tau of propagation under the learning recipe's adaptation and bias (loop gain 1.02, beta 0.3).
  F  Share of windows holding four or more waves against time for noise starts at loop gain 1.02 and beta 0.3, at rest and while
     propagating.
  G  Share of the twelve ideal starts that persisted at rest for 1,500 tau, by loop gain and beta; circles, noise starts that formed one.
Inputs: data/records/two_scale/ (the results of the two-scale test; its code is in experiments/two_scale/).
Outputs: out/figS17_quasi2scale.png, .pdf and .log (the file stem is the one used when the page was drawn; SAVE_AS renames it).
Command that produced the supplement panels: LETTER_MAP="A=F,B=G,C=H,D=I,E=J,F=K,G=L" SAVE_AS=cmpS7_c python figures/figS08c_two_scale.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, json, glob
import numpy as np
import matplotlib.pyplot as plt
import figstyle as F
Q2 = os.path.join(paths.RECORDS, "two_scale")
import q2s_kernel as QK
from sheet_kernel import dog_kernel_fine
FS, FS_SMALL, FS_LET = 9.5, 8.5, 12
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelpad": 2.0})
TWO = "#D55E00"
W_MM, H_MM = 160.0, 100.0
fig = plt.figure(figsize=(F.mm(W_MM), F.mm(H_MM))); log = ["figS17_quasi2scale.log (figures/figS08c_two_scale.py)"]
box = lambda x, y, w, h: [x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM]
letter = lambda x, y, s: fig.text(x / W_MM, 1 - y / H_MM, s, fontsize=FS_LET, fontweight="bold", va="top", ha="left")


def field(res, g, beta, kind, seed):
    for f in sorted(glob.glob(os.path.join(Q2, "res", res, "grp_*.npz"))):
        z = np.load(f, allow_pickle=True)
        for b, r in enumerate(json.loads(str(z["index"]))):
            if r["g"] == g and r["beta"] == beta and r["kind"] == kind and r["seed"] == seed:
                return z["final"][b].astype(np.float64)
    raise KeyError((res, g, beta, kind, seed))


def show(axf, axs, x):
    x = x - x.mean(); v = np.percentile(np.abs(x), 98)
    axf.imshow(x, cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest"); F.image_axis(axf)
    n = x.shape[0]; axf.plot([6, 6 + 40], [n - 7] * 2, color="k", lw=1.6, solid_capstyle="butt")
    P = np.abs(np.fft.fftshift(np.fft.fft2(x * np.outer(np.hanning(n), np.hanning(n)), s=(512, 512)))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(512)); m = np.abs(f) <= 0.13
    axs.imshow(np.log10(P[np.ix_(m, m)] + 1e-3 * P.max()), cmap="Greys", extent=(-0.13, 0.13, 0.13, -0.13), interpolation="nearest"); F.image_axis(axs)
    return n


# ----------------------------------------------------------------------------- A  the two couplings
axa = fig.add_axes(box(14.0, 6.0, 36.0, 30.0))
for K, col in ((dog_kernel_fine()[0], "k"), (np.load(os.path.join(Q2, "kernel_ring_w0.012.npy")), TWO)):
    k, mean, _, _ = QK.radial_profile(K); axa.plot(k, mean / mean.max(), color=col, lw=1.2)
axa.set_xlim(0, 0.14); axa.set_xticks([0, 0.05, 0.1]); axa.set_ylim(0, 1.08); axa.set_yticks([0, 0.5, 1])
axa.set_xlabel("Spatial frequency (per unit)"); axa.set_ylabel("Coupling (Fourier)"); F.tidy(axa)
axa.text(0.135, 1.0, "one\nwavelength", ha="right", va="top", fontsize=FS_SMALL)
axa.text(0.135, 0.62, "two", ha="right", va="top", fontsize=FS_SMALL, color=TWO)
letter(2.0, 2.0, "A")
kr = json.load(open(os.path.join(Q2, "kernel_report.json")))
log.append(f"A: two-ring coupling (Gaussian rings, s.d. 0.012 cycles per unit) at k1 = {QK.K1:.5f}, k2 = {QK.K2:.5f} cycles per unit (wavelengths "
           f"{1 / QK.K1:.2f} and {1 / QK.K2:.2f} units, ratio {QK.QRATIO:.4f}); kernel_report.json keys {sorted(kr)[:8]}")

# ----------------------------------------------------------------------------- B-E  fields and spectra
xr = field("rest_disc", 1.02, 0.3, "noise", 2); xt = field("travel_disc", 1.02, 0.3, "q1", 1)
n = show(fig.add_axes(box(60.0, 5.0, 30.0, 30.0)), fig.add_axes(box(93.0, 5.0, 30.0, 30.0)), xr)
show(fig.add_axes(box(60.0, 56.0, 30.0, 30.0)), fig.add_axes(box(93.0, 56.0, 30.0, 30.0)), xt)
for y, s in ((2.0, "B"), (53.0, "D")):
    letter(55.0, y, s)
for y, s in ((2.0, "C"), (53.0, "E")):
    letter(91.0, y, s)
fig.text(75.0 / W_MM, 1 - 37.0 / H_MM, "at rest", ha="center", va="top", fontsize=FS)
fig.text(75.0 / W_MM, 1 - 88.0 / H_MM, "after 3,000 τ of propagation", ha="center", va="top", fontsize=FS)
fig.text(108.0 / W_MM, 1 - 37.0 / H_MM, "spectrum", ha="center", va="top", fontsize=FS)
fig.text(108.0 / W_MM, 1 - 88.0 / H_MM, "spectrum", ha="center", va="top", fontsize=FS)
S = [s for s in json.load(open(os.path.join(Q2, "res", "rest_disc", "summary.json"))) if s.get("nwin")]
sB = next(s for s in S if s["g"] == 1.02 and s["beta"] == 0.3 and s["kind"] == "noise" and s["seed"] == 2)
TR = json.load(open(os.path.join(Q2, "res", "travel_disc", "travel.json")))
tD = next(r for r in TR if r["g"] == 1.02 and r["beta"] == 0.3 and r["kind"] == "q1" and r["seed"] == 1)
log.append(f"B, C: rest_disc g 1.02 beta 0.3 noise seed 2: {sB['label']}, share of windows with 4+ waves {sB['ndom_ge4']}, peaks per ring "
           f"{sB['glob']['n1_glob']} and {sB['glob']['n2_glob']} (half-ring counts), ring-2 offset {sB['glob']['offset2_mean']} deg; field {n} x {n} units, bar 40 units")
log.append(f"D, E: travel_disc g 1.02 beta 0.3 ideal q1 seed 1 after 3,000 tau: share with 4+ waves {tD['timecourse'][-1]['ndom_ge4']}; velocity "
           f"{tD['velocity']['speed']:.3f} per tau along {tD['velocity']['direction_deg']:.1f} deg")

# ----------------------------------------------------------------------------- F  formation from noise, rest against propagation
axf = fig.add_axes(box(14.0, 57.0, 36.0, 29.0))
tc = json.load(open(os.path.join(Q2, "res", "rest_disc", "timecourse.json")))
rest = []
for sd in (1, 2):
    r = sorted([o for o in tc if o["g"] == 1.02 and o["beta"] == 0.3 and o["kind"] == "noise" and o["seed"] == sd], key=lambda o: o["t"])
    rest.append(([0] + [o["t"] for o in r], [0] + [o["ndom_ge4"] for o in r]))
for r in json.load(open(os.path.join(Q2, "res", "extended_disc", "travel.json"))):
    if r["g"] == 1.02 and r["beta"] == 0.3 and r["kind"] == "noise":
        rest.append(([0] + [q["t"] for q in r["timecourse"]], [0] + [q["ndom_ge4"] for q in r["timecourse"]]))
trav = []
for r in json.load(open(os.path.join(Q2, "res", "travel_noise_disc", "travel.json"))) + TR:
    if r["g"] == 1.02 and r["beta"] == 0.3 and r["kind"] == "noise":
        trav.append(([0] + [q["t"] for q in r["timecourse"]], [0] + [q["ndom_ge4"] for q in r["timecourse"]]))
for t_, v_ in rest:
    axf.plot(t_, v_, color="k", lw=0.8, alpha=0.8)
for t_, v_ in trav:
    axf.plot(t_, v_, color=TWO, lw=0.8, alpha=0.8)
axf.set_xlim(0, 3000); axf.set_xticks([0, 1000, 2000, 3000]); axf.set_ylim(-0.03, 1.05); axf.set_yticks([0, 0.5, 1])
axf.set_xlabel("Time (τ)"); axf.set_ylabel("Windows, 4+ waves"); F.tidy(axf)
axf.text(2950, 0.80, "at rest", ha="right", va="center", fontsize=FS_SMALL)
axf.text(2950, 0.22, "propagating", ha="right", va="center", fontsize=FS_SMALL, color=TWO)
letter(2.0, 53.0, "F")
log.append(f"F: noise starts at g 1.02, beta 0.3: at rest {len(rest)} runs (main sweep seeds 1-2 to 1,500 tau; replicate seeds 1-6 to 3,000 tau), final shares "
           f"{[round(v_[-1], 2) for t_, v_ in rest]}; propagating {len(trav)} runs, final shares {[round(v_[-1], 2) for t_, v_ in trav]}")
allnoise = [r for r in json.load(open(os.path.join(Q2, "res", "travel_noise_disc", "travel.json"))) + TR if r["kind"] == "noise"]
log.append(f"   all noise starts under propagation: {len(allnoise)}, final shares with 4+ waves {[(r['g'], r['beta'], r['seed'], r['timecourse'][-1]['ndom_ge4']) for r in allnoise]}")

# ----------------------------------------------------------------------------- G  where it persisted
axg = fig.add_axes(box(137.0, 6.0, 22.0, 80.0))
gains = sorted({s["g"] for s in S}); betas = sorted({s["beta"] for s in S}); BC = {0.0: "#000000", 0.3: TWO, 1.2: "#7F7F7F"}
for b in betas:
    fr, nz = [], []
    for g in gains:
        idl = [s for s in S if s["g"] == g and s["beta"] == b and s["kind"] != "noise"]
        noi = [s for s in S if s["g"] == g and s["beta"] == b and s["kind"] == "noise"]
        fr.append(np.mean([s["ndom_ge4"] >= 0.5 for s in idl])); nz.append(sum(s["ndom_ge4"] >= 0.5 for s in noi))
        log.append(f"G: g {g} beta {b}: ideal starts persisted {sum(s['ndom_ge4'] >= 0.5 for s in idl)}/{len(idl)}, noise formed {nz[-1]}/{len(noi)}")
    axg.plot(range(len(gains)), fr, "-", color=BC[b], lw=1.0)
    axg.scatter(range(len(gains)), fr, s=12, color=BC[b], zorder=3)
    for j, k_ in enumerate(nz):
        if k_:
            axg.scatter([j], [fr[j]], s=60, facecolor="none", edgecolor=BC[b], lw=0.9, zorder=4)
    lx, ly = {0.0: (1.0, 0.5), 0.3: (0.7, 0.2), 1.2: (1.0, 0.06)}[b]
    axg.text(lx, ly, f"β = {b:g}", color=BC[b], ha="left", va="center", fontsize=FS_SMALL)
axg.set_xticks(range(len(gains))); axg.set_xticklabels([f"{g:g}" for g in gains], fontsize=FS_SMALL - 0.5); axg.set_xlim(-0.35, len(gains) - 0.65)
axg.set_ylim(-0.04, 1.0); axg.set_yticks([0, 0.5, 1]); axg.set_xlabel("Loop gain"); axg.set_ylabel("Ideal starts that persisted"); F.tidy(axg)
letter(124.0, 2.0, "G")
F.save(fig, "figS17_quasi2scale", log)
