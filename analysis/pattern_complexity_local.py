"""Local wave count in windows of each final pattern (Figure S8).

Local complexity of each pattern: the number of independent waves in windows about three wavelengths across, so that curved bands and
multi-domain lattices are judged by their local structure (Figure S8A to S8D; Methods, Local wave count).

Each final interior (`open_map_recipe_allseeds.npz`, `basin_finals.npz`) is tiled with 64 x 64 windows at a stride of 19 units. In each,
the Hann-windowed spectrum (zero-padded to 256) on the ring of the critical wavenumber gives peaks by non-maximum suppression (at least
30 degrees apart over a half-plane); a peak is a wave if its power is at least 0.3 of the strongest. Windows with little pattern
(standard deviation below 0.05) are skipped. Reported per final: the share of windows with 1, 2, 3 and 4 or more waves, and the modal count.

Output: `pattern_complexity_local.json` in OUT_DIR.
Command (from the repository root):
    python analysis/pattern_complexity_local.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json
import numpy as np
LAM, WIN, STRIDE, PAD, FRAC, SEP = 19.6, 64, 19, 256, 0.3, 30.0
f = np.fft.fftfreq(PAD); KY, KX = np.meshgrid(f, f, indexing="ij"); KR = np.hypot(KY, KX)
RING = (np.abs(KR - 1 / LAM) < 0.3 / LAM) & ((KY > 0) | ((KY == 0) & (KX > 0)))
IDX = np.where(RING.ravel())[0]; ANG = np.degrees(np.arctan2(KY.ravel()[IDX], KX.ravel()[IDX])) % 180.0
HW = np.outer(np.hanning(WIN), np.hanning(WIN))
def nwaves(p):
    if p.std() < 0.05: return None
    P = (np.abs(np.fft.fft2((p - p.mean()) * HW, s=(PAD, PAD))) ** 2).ravel()[IDX]
    peaks = []
    for i in np.argsort(-P):
        a = ANG[i]
        if all(min(abs(a - b), 180 - abs(a - b)) >= SEP for b, _ in peaks): peaks.append((a, P[i]))
        if len(peaks) >= 6: break
    return sum(1 for _, q in peaks if q >= FRAC * peaks[0][1])
out = {}; summ = {}
for name, path in [("map", paths.rec("open_map_recipe_allseeds.npz")), ("basin", paths.rec("basin_finals.npz"))]:
    z = np.load(path, allow_pickle=True); recs = {}; modal = {}
    for key in z.files:
        X = z[key]
        if key == "meta" or X.ndim != 3: continue
        rr = []
        for x in X.astype(np.float64):
            n = x.shape[0]; c = []
            for i in range(0, n - WIN + 1, STRIDE):
                for j in range(0, n - WIN + 1, STRIDE):
                    w = nwaves(x[i:i + WIN, j:j + WIN])
                    if w is not None: c.append(min(w, 4))
            if not c: rr.append(dict(modal=0, share={})); modal[0] = modal.get(0, 0) + 1; continue
            sh = {k: round(c.count(k) / len(c), 3) for k in (1, 2, 3, 4)}
            m = max(sh, key=sh.get); modal[m] = modal.get(m, 0) + 1
            rr.append(dict(modal=m, share=sh))
        recs[key] = rr
    out[name] = recs; summ[name] = dict(sorted(modal.items()))
    print(name, "modal local wave count over finals:", summ[name], flush=True)
out["summary"] = summ
json.dump(out, open(paths.out("pattern_complexity_local.json"), "w"))
