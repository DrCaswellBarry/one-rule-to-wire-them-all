"""measure_wavelengths.py: the realised wavelength of the patterns in Figure 1C.

Serves Figure 1C and Methods, Coupling. The wavelength quoted for a pattern is measured on the pattern, not taken from the spectral
peak of the kernel (`lam` in the record).
Input: data/records/open_patterns_spacing.json (final 200 x 200 interiors on the sharp-edged square at sigma_i of 4, 6 and 8 units,
sigma_e = sigma_i / 2, bands at beta 0 and hexagonal lattices at beta 1.2).
Method: each interior is mean-subtracted, Hann-windowed and zero-padded eightfold. The wavelength is 1 / |k| at the peak of the power
spectrum (excluding |k| below half the kernel's critical wavenumber) and, as a check, at the power-weighted centroid of |k| within 20% of
the peak.
Output: measure_wavelengths.json in OUT_DIR, and text on standard output.
Command:
    python experiments/measure_wavelengths.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json
import numpy as np
D = json.load(open(paths.rec("open_patterns_spacing.json")))
out = []
for r in D:
    x = np.array(r["snap"], float); x -= x.mean()
    n = x.shape[0]; w = np.hanning(n)
    P = np.abs(np.fft.fft2(x * np.outer(w, w), s=(8 * n, 8 * n))) ** 2
    f = np.fft.fftfreq(8 * n)
    KX, KY = np.meshgrid(f, f); K = np.hypot(KX, KY)
    P[K < 0.5 / r["lam"]] = 0.0
    i = np.unravel_index(np.argmax(P), P.shape); kp = K[i]
    m = np.abs(K - kp) < 0.2 * kp
    kc = float((P[m] * K[m]).sum() / P[m].sum())
    rec = dict(sigma_i=r["si"], beta=r["beta"], pattern=r["cls"], kernel_peak_wavelength=r["lam"], wavelength_peak=round(1 / kp, 2),
               wavelength_centroid=round(1 / kc, 2), ratio_to_sigma_i=round(1 / kp / r["si"], 3))
    out.append(rec); print(rec)
json.dump(out, open(paths.out("measure_wavelengths.json"), "w"), indent=1)
