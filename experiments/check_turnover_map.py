"""check_turnover_map.py: how many units of the pattern map (Figure 1B) receive an input past the turnover of the response.

Serves the check on the quadratic term of the response (supplementary note on the input range; Methods, Pattern formation without
plasticity). The drive g c + beta c^2 is lowest at c = -g / (2 beta) and rises again for more negative input. For each map condition
with beta > 0, the stored seed-1 interior after 1,000 tau (open_map_gpu_map_disc.json: 140 x 140 units, no bias, no adaptation) is
convolved with the coupling (a 49 x 49 difference of Gaussians, sigma_e 3, sigma_i 6, normalised to unit fine-FFT peak). Only the
inner 92 x 92 units, whose whole kernel lies inside the stored interior, are counted.
Input: data/records/open_map_gpu_map_disc.json.
Outputs: check_turnover_map.json in OUT_DIR and a table on standard output.
Command:
    python experiments/check_turnover_map.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json
import numpy as np
from scipy.signal import fftconvolve


def dog_kernel_fine(n=49, se=3.0, si=6.0, nfine=512):
    x = np.arange(n) - n // 2
    X, Y = np.meshgrid(x, x, indexing="ij")
    r2 = X ** 2 + Y ** 2
    ge = np.exp(-r2 / (2 * se ** 2)); ge /= ge.sum()
    gi = np.exp(-r2 / (2 * si ** 2)); gi /= gi.sum()
    K = ge - gi
    big = np.zeros((nfine, nfine)); big[:n, :n] = K
    return K / np.abs(np.fft.fft2(big)).max()


K = dog_kernel_fine()
rows = []
for e in json.load(open(paths.rec("open_map_gpu_map_disc.json"))):
    if e["beta"] == 0:
        continue
    u = np.array(e["snap"], dtype=float)
    c = fftconvolve(u, K, mode="valid")          # symmetric kernel, delta = 0 in the map
    turn = -e["g"] / (2 * e["beta"])
    rows.append(dict(g=e["g"], beta=e["beta"], min_input=round(float(c.min()), 4), turnover=round(turn, 4),
                     percent_past=round(100 * float((c < turn).mean()), 3), n_units=int(c.size), classes=e["counts"]))
    r = rows[-1]
    print(f"g {r['g']:.2f}  beta {r['beta']:.2f}  min input {r['min_input']:+.3f}  turnover {r['turnover']:+.3f}  "
          f"past {r['percent_past']:.2f}%")
json.dump(rows, open(paths.out("check_turnover_map.json"), "w"), indent=1)
