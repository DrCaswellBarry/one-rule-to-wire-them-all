"""band_alignment.py: do propagating bands on the open disc turn until their stripes lie along the direction of propagation, where a
directional bias no longer moves them?

Serves a control on the band networks (supplementary; the record is data/records/band_alignment.json).
Input: the stored interior snapshots of a learning run of bands (open_<tag>_snaps.npz in OPEN_CACHE, one every 50 tau; the learned
weights are not needed, but the snapshots come from the learning run, which this folder cannot rerun at full size).
Method: the band normal is the direction of the peak of the Hann-windowed power spectrum (zero-padded to 512 x 512 for angular
resolution), given relative to the bias direction (13 deg) and folded to 0 to 90 deg (90 deg: stripes along the direction of propagation).
The speed across the stripes is the phase-correlation shift between snapshots 50 tau apart projected on the band normal, averaged over
1,000-tau blocks.
Output: band_alignment.json in OUT_DIR (merged, one entry per tag), and text on standard output.
Command:
    python experiments/band_alignment.py TAG [TAG ...]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json, os, sys
import numpy as np
import opensheet as O

CACHE = paths.OPEN_CACHE
BA_JSON = paths.out("band_alignment.json")
out = json.load(open(BA_JSON)) if os.path.exists(BA_JSON) else {}
for tag in sys.argv[1:]:
    z = np.load(os.path.join(CACHE, f"open_{tag}_snaps.npz"))
    S, T = z["snaps"], z["t"]
    n = S.shape[-1]
    win = np.hanning(n)[:, None] * np.hanning(n)[None, :]
    P0 = 512
    fy = np.fft.fftfreq(P0)[:, None]; fx = np.fft.fftfreq(P0)[None, :]
    ang, spd, tt = [], [], []
    for i in range(len(T)):
        x = S[i].astype(np.float64)
        F = np.abs(np.fft.fft2((x - x.mean()) * win, s=(P0, P0))) ** 2
        F[0, 0] = 0
        iy, ix = np.unravel_index(np.argmax(F), F.shape)
        nvec = np.array([fy[iy, 0], fx[0, ix]])
        a = (np.degrees(np.arctan2(nvec[0], nvec[1])) - 13.0) % 180.0
        a = min(a, 180.0 - a)
        ang.append(round(float(a), 2))
        if i:
            d = O.shift(S[i - 1].astype(np.float64), x)
            u = nvec / (np.linalg.norm(nvec) + 1e-12)
            spd.append(abs(float(d[0] * u[0] + d[1] * u[1])) / float(T[i] - T[i - 1]))
        tt.append(float(T[i]))
    blk = int(round(1000 / float(T[1] - T[0])))
    sb = [round(float(np.mean(spd[k:k + blk])), 5) for k in range(0, len(spd) - blk + 1, blk)]
    out[tag] = dict(t=tt[::blk], normal_to_bias_deg=ang[::blk], speed_across_stripes_per_1000tau=sb,
                    source=f"open_{tag}_snaps.npz", note="normal folded to 0-90 deg relative to the bias at 13 deg; 90 = stripes along the direction of propagation")
    print(f"{tag}: normal to the bias (deg) at {tt[0]:.0f}, {tt[len(tt) // 4]:.0f}, {tt[len(tt) // 2]:.0f}, {tt[-1]:.0f} tau: "
          f"{ang[0]}, {ang[len(ang) // 4]}, {ang[len(ang) // 2]}, {ang[-1]}; speed across stripes, first and last 1,000 tau: {sb[0]}, {sb[-1]}", flush=True)
json.dump(out, open(BA_JSON, "w"))
