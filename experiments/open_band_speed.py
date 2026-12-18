"""open_band_speed.py: do bands propagate across their stripes, and how fast?

Serves a control on the speed of bands (Methods, Pattern formation without plasticity; supplementary text on propagation). Speeds read
from snapshots 50 tau apart are ambiguous for bands (a shift is defined only modulo a wavelength across the stripes and not at all
along them), so the phase of each element's dominant wave is tracked every 5 tau and unwrapped. Bands (beta 0) form from noise, seeds 1
and 2, at each adaptation number m and bias delta (13 deg; the code's `tilt`), on the smooth-edged disc without plasticity: T_settle
tau to form and straighten, then T_meas tau of measurement, with the dominant wavevector re-read every 250 tau. Reported per element:
the net speed across the stripes (units per tau, signed, from the unwrapped phase), the fraction of 5-tau steps moving in the net
direction (1 for steady propagation, about 0.5 for back-and-forth jitter), the band normal relative to the bias, and |Psi2| at the end.
Inputs: none. Outputs: open_band_speed<tag>.json in OUT_DIR, and text on standard output.
Command that produced the record (all arguments are the defaults):
    python experiments/open_band_speed.py --ms 0,0.5,1,2 --tilts 0.05,0.1 --angle 13.0 --T_settle 3000.0 --T_meas 3000.0 --taua 50.0
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math, time
import numpy as np
import torch
import opensheet as O
from open_patterns import coherence

p = argparse.ArgumentParser()
p.add_argument("--ms", default="0,0.5,1,2")
p.add_argument("--tilts", default="0.05,0.1")
p.add_argument("--angle", type=float, default=13.0)
p.add_argument("--T_settle", type=float, default=3000.0)
p.add_argument("--T_meas", type=float, default=3000.0)
p.add_argument("--taua", type=float, default=50.0)
p.add_argument("--tag", default="")
a = p.parse_args()
t0 = time.time()
ms = [float(x) for x in a.ms.split(",")]; tilts = [float(x) for x in a.tilts.split(",")]
elems = [(m, tl, sd) for m in ms for tl in tilts for sd in (1, 2)]
B = len(elems)
S = O.Sheet(200, 60, np.array([e[1] for e in elems]), np.full(B, a.angle), shape="smooth", geom="disc")
N, dev = S.N, O.DEV
Ja = torch.tensor([e[0] / a.taua for e in elems], dtype=torch.float32, device=dev)[:, None, None]
g = 1.10 + Ja
dt, sq = 0.1, 0.1 ** 0.5
u = torch.stack([0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(sd)) for _, _, sd in elems]).to(dev) * S.taper
ad = torch.zeros_like(u)
torch.manual_seed(13)
n_set, n_meas, every, reread = int(round(a.T_settle / dt)), int(round(a.T_meas / dt)), int(round(5 / dt)), int(round(250 / dt))
ks, prev_ph, cum, steps_pos, steps_all, normals = [None] * B, [None] * B, np.zeros(B), np.zeros(B), np.zeros(B), [[] for _ in range(B)]


def wave_phase(ui, k):
    n = ui.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    w = O.hann2(n)
    return float(np.angle(((ui - ui.mean()) * w * np.exp(-2j * np.pi * (k[0] * yy + k[1] * xx))).sum()))


inc_hist = [[] for _ in range(B)]
for s in range(n_set + n_meas):
    c = S.conv(u)
    u = u + dt * (-u + S.taper * torch.tanh(g * c - Ja * ad)) + 0.02 * sq * torch.randn_like(u) * S.taper
    ad = ad + (dt / a.taua) * (u - ad)
    if s >= n_set and (s - n_set) % every == 0:
        X = u[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
        for b in range(B):
            if ks[b] is None:
                ks[b] = O.spectrum_peaks(X[b], 1)[0][0]
                normals[b].append(float(np.degrees(np.arctan2(ks[b][0], ks[b][1])) % 180.0))
                prev_ph[b] = wave_phase(X[b], ks[b])
                continue
            ph = wave_phase(X[b], ks[b])
            dph = math.remainder(ph - prev_ph[b], 2 * math.pi)
            # a pattern u(x - v t) has phase k.x - k.v t at wavevector k: the phase falls as the pattern moves along k
            dx = -dph / (2 * math.pi * float(np.linalg.norm(ks[b])))
            cum[b] += dx
            inc_hist[b].append(dx)
            prev_ph[b] = ph
            if (s - n_set) % reread == 0:                          # re-read the wavevector, keep its sign, re-reference the phase
                k_new = O.spectrum_peaks(X[b], 1)[0][0]
                if float(k_new @ ks[b]) < 0:
                    k_new = -k_new
                ks[b] = k_new
                normals[b].append(float(np.degrees(np.arctan2(k_new[0], k_new[1])) % 180.0))
                prev_ph[b] = wave_phase(X[b], k_new)
X = u[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
out = dict(args=vars(a), results=[])
for b, (m, tl, sd) in enumerate(elems):
    v = cum[b] / a.T_meas
    inc = np.array(inc_hist[b])
    frac = float(np.mean(np.sign(inc) == np.sign(cum[b]))) if len(inc) else float("nan")
    rel = [min((nr - a.angle) % 180.0, 180.0 - (nr - a.angle) % 180.0) for nr in normals[b]]
    r = dict(m=m, tilt=tl, seed=sd, v_across=round(float(v), 4), steady_fraction=round(frac, 3), step_rms=round(float(inc.std()), 4) if len(inc) else None,
             normal_to_bias_median=round(float(np.median(rel)), 1), psi2=round(coherence(X[b], O.LAM)[1], 3), cls=O.pattern_class(X[b])[0])
    out["results"].append(r)
    print(r, flush=True)
json.dump(out, open(paths.out(f"open_band_speed{a.tag}.json"), "w"))
print(f"done in {(time.time() - t0) / 60:.1f} min")
