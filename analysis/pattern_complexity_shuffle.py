"""Local wave count with a shuffle-based significance threshold (Figure S8).

Local wave count with a significance threshold from a shuffle (Figure S8A to S8D; Methods, Local wave count).

As `pattern_complexity_local.py` (64 x 64 windows at a stride of 19 units, Hann window, zero-padded to 256, the ring of the critical
wavenumber 1/lambda +- 30%, peaks at least 30 degrees apart over a half-plane, windows with standard deviation below 0.05 skipped),
except that a peak counts as a wave when its power exceeds the 99th percentile of the largest ring power of the same window with its
pixels shuffled (20 shuffles), instead of 0.3 of the strongest peak. Reported per final: the share of windows with 1, 2, 3 and 4 or more
waves, the modal count, and per window the ratio of each counted peak to the threshold.

Input: `basin_finals.npz`. Output: `pattern_complexity_shuffle.json` in OUT_DIR.
Command (from the repository root):
    python analysis/pattern_complexity_shuffle.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json, time
import numpy as np
LAM, WIN, STRIDE, PAD, SEP, NSH, Q = 19.6, 64, 19, 256, 30.0, 20, 99.0
f = np.fft.fftfreq(PAD); KY, KX = np.meshgrid(f, f, indexing="ij"); KR = np.hypot(KY, KX)
RING = (np.abs(KR - 1 / LAM) < 0.3 / LAM) & ((KY > 0) | ((KY == 0) & (KX > 0)))
IDX = np.where(RING.ravel())[0]; ANG = np.degrees(np.arctan2(KY.ravel()[IDX], KX.ravel()[IDX])) % 180.0
HW = np.outer(np.hanning(WIN), np.hanning(WIN))
rng = np.random.default_rng(20261109)

def ring_power(p):
    return (np.abs(np.fft.fft2((p - p.mean()) * HW, s=(PAD, PAD))) ** 2).ravel()[IDX]

def nwaves(p):
    if p.std() < 0.05: return None, None, None
    P = ring_power(p)
    flat = p.ravel()
    null = np.array([ring_power(rng.permutation(flat).reshape(p.shape)).max() for _ in range(NSH)])
    thr = np.percentile(null, Q)
    peaks = []
    for i in np.argsort(-P):
        if P[i] < thr: break
        a = ANG[i]
        if all(min(abs(a - b), 180 - abs(a - b)) >= SEP for b, _ in peaks): peaks.append((a, P[i]))
        if len(peaks) >= 6: break
    ratio = [round(float(q / thr), 1) for _, q in peaks]
    frac = [round(float(q / peaks[0][1]), 3) for _, q in peaks] if peaks else []
    return len(peaks), ratio, frac

t0 = time.time(); z = np.load(paths.rec("basin_finals.npz"), allow_pickle=True); recs = {}; modal = {}; allfrac = {k: [] for k in range(1, 7)}
for key in z.files:
    X = z[key]
    if key == "meta" or X.ndim != 3: continue
    rr = []
    for x in X.astype(np.float64):
        n = x.shape[0]; c = []; fr = []
        for i in range(0, n - WIN + 1, STRIDE):
            for j in range(0, n - WIN + 1, STRIDE):
                w, ratio, frac = nwaves(x[i:i + WIN, j:j + WIN])
                if w is not None:
                    c.append(min(w, 4)); fr.append(frac)
                    if w: allfrac[min(w, 6)].append(frac[-1])
        if not c: rr.append(dict(modal=0, share={})); modal[0] = modal.get(0, 0) + 1; continue
        sh = {k: round(c.count(k) / len(c), 3) for k in (0, 1, 2, 3, 4)}
        m = max((1, 2, 3, 4), key=lambda k: sh[k]); modal[m] = modal.get(m, 0) + 1
        rr.append(dict(modal=m, share=sh, weakest_over_strongest=fr))
    recs[key] = rr
    print(key, f"{time.time() - t0:.0f}s", flush=True)
summ = dict(sorted(modal.items()))
weak = {k: (round(float(np.median(v)), 3) if v else None, len(v)) for k, v in allfrac.items()}
print("modal local wave count over finals:", summ)
print("weakest counted peak / strongest, median by count:", weak)
json.dump({"basin": recs, "summary": {"basin": summ}, "weakest_over_strongest_by_count": weak,
           "settings": dict(LAM=LAM, WIN=WIN, STRIDE=STRIDE, PAD=PAD, SEP=SEP, NSH=NSH, Q=Q)}, open(paths.out("pattern_complexity_shuffle.json"), "w"))
