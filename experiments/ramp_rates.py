"""ramp_rates.py: why the pattern of Figure 3C appears at a loop gain of about 1.04 rather than at the linear threshold of 1.

Serves Figure 3C and Methods, Onset of patterning. Near threshold a pattern grows at a rate proportional to the excess of the loop gain
over 1, so a ramp outruns the growth. If that is the reason, the gain at onset (interior s.d. first above 0.1) must fall towards 1 as the
ramp slows, and a pattern must form from noise at any fixed gain above 1 given time.
Inputs: none. Ramps from 0.9 to 1.2 over 600 tau (as Figure 3C), 2,400 and 9,600 tau, and the loop gain held at 1.01, 1.02 and 1.03
for 3,000 tau from noise. Disc sheet as Figure 3C, beta 1.2, seeds 1 to 10, with open_map_gpu.run_batch. The environment variable
SHEET_GEOM selects the sheet geometry (the paper's is the disc).
Output: ramp_rates.json in OUT_DIR, and text on standard output.
Command:
    SHEET_GEOM=disc python experiments/ramp_rates.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json, time
import numpy as np
import open_map_gpu as G

t0 = time.time(); out = []
for T in (600.0, 2400.0, 9600.0):
    X, tr = G.run_batch(200, 20, None, 1.2, list(range(1, 11)), T=T, ramp=(0.9, 1.2), trace=True)
    gg = np.array([r[1] for r in tr]); on = []
    for i in range(10):
        sd = np.array([r[2][i] for r in tr]); on.append(float(gg[np.argmax(sd > 0.1)]) if (sd > 0.1).any() else None)
    out.append(dict(exp="ramp", T=T, rate_per_tau=0.3 / T, onset=on))
    print(f"ramp 0.9-1.2 over {T:.0f} tau: onset gains {on} ({(time.time() - t0) / 60:.1f} min)", flush=True)
for g in (1.01, 1.02, 1.03):
    X, tr = G.run_batch(200, 20, g, 1.2, list(range(1, 11)), T=3000.0, trace=True)
    tt = np.array([r[0] for r in tr]); res = []
    for i in range(10):
        sd = np.array([r[2][i] for r in tr]); res.append(float(tt[np.argmax(sd > 0.1)]) if (sd > 0.1).any() else None)
    out.append(dict(exp="fixed", g=g, T=3000.0, time_to_sd_0p1=res, final_sd=[round(float(np.std(x)), 4) for x in X]))
    print(f"fixed gain {g}: time to s.d. 0.1 {res} ({(time.time() - t0) / 60:.1f} min)", flush=True)
json.dump(out, open(paths.out("ramp_rates.json"), "w"))
print("done", f"{(time.time() - t0) / 60:.1f} min")
