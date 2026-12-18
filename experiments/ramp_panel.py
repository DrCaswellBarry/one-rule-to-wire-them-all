"""ramp_panel.py: the data for the onset panel of Figure 3C.

Serves Figure 3C and Methods, Onset of patterning: pattern amplitude (interior s.d.) against loop gain on up-ramps from 0.9 to 1.2 over
600, 2,400 and 9,600 tau (beta = 1.2, hexagonal lattices), a down-ramp from 1.2 to 0.9 over 2,400 tau started from the lattice formed at
1.2 (hysteresis), and the same up- and down-ramps for beta = 0 (bands), 10 seeds each. Disc sheet (SHEET_GEOM=disc), noise 0.02,
dt 0.1, no adaptation or bias; the update is that of open_map_gpu.run_batch. The sheet's edge profile is set by SHEET_SHAPE
(default 'cos', which is what the stored record used).
Inputs: none. Output: ramp_panel.json in OUT_DIR.
Command:
    SHEET_GEOM=disc python experiments/ramp_panel.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, json, time
import numpy as np
import torch
import opensheet as O
from open_patterns import classify
GEOM, SHAPE = os.environ.get("SHEET_GEOM", "disc"), os.environ.get("SHEET_SHAPE", "cos")
S = O.Sheet(200, 20, 0.0, 13.0, shape=SHAPE, geom=GEOM); N, DEV = S.N, O.DEV
SEEDS = list(range(1, 11)); dt, noise = 0.1, 0.02

def ramp(beta, g_from, g_to, T, U=None):
    if U is None:
        U = torch.stack([0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(s)) for s in SEEDS]).to(DEV) * S.taper
    torch.manual_seed(int(1000 * beta + T))
    gs, sd = [], []
    nst = int(round(T / dt)); every = int(round(1.0 / dt))
    for s in range(nst):
        gg = g_from + (g_to - g_from) * s / nst
        c = S.conv(U)
        U = U + dt * (-U + S.taper * torch.tanh(gg * c + beta * c * c)) + noise * dt ** 0.5 * torch.randn_like(U) * S.taper
        if s % every == 0:
            gs.append(round(gg, 5)); sd.append(U[:, S.interior, S.interior].std(dim=(1, 2)).cpu().numpy())
    sd = np.array(sd)
    return U, dict(beta=beta, g_from=g_from, g_to=g_to, T=T, gain=gs, sd_median=np.median(sd, 1).round(4).tolist(),
                   sd_p10=np.percentile(sd, 10, 1).round(4).tolist(), sd_p90=np.percentile(sd, 90, 1).round(4).tolist(),
                   onset=[float(np.array(gs)[np.argmax(sd[:, i] > 0.1)]) if (sd[:, i] > 0.1).any() else None for i in range(len(SEEDS))])

t0 = time.time(); out = []
for T in (600.0, 2400.0, 9600.0):
    U, r = ramp(1.2, 0.9, 1.2, T); out.append(dict(kind="up", **r)); print(f"beta 1.2 up {T:.0f}: onset median {np.median([o for o in r['onset'] if o]):.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if T == 2400.0:
        Uhi = U
_, r = ramp(1.2, 1.2, 0.9, 2400.0, U=Uhi); out.append(dict(kind="down", **r))
sdm = np.array(r["sd_median"]); g = np.array(r["gain"]); off = g[np.argmax(sdm < 0.1)] if (sdm < 0.1).any() else None
print(f"beta 1.2 down 2400: pattern lost (median s.d. < 0.1) at loop gain {off} ({(time.time() - t0) / 60:.1f} min)", flush=True)
U0, r = ramp(0.0, 0.9, 1.2, 2400.0); out.append(dict(kind="up", **r))
print(f"beta 0 up 2400: onset median {np.median([o for o in r['onset'] if o]):.4f}; final classes {[classify(x, O.LAM)[0] for x in U0[:, S.interior, S.interior].cpu().numpy().astype(np.float64)][:5]}", flush=True)
_, r = ramp(0.0, 1.2, 0.9, 2400.0, U=U0); out.append(dict(kind="down", **r))
sdm = np.array(r["sd_median"]); g = np.array(r["gain"]); off = g[np.argmax(sdm < 0.1)] if (sdm < 0.1).any() else None
print(f"beta 0 down 2400: pattern lost at loop gain {off} ({(time.time() - t0) / 60:.1f} min)", flush=True)
json.dump(out, open(paths.out("ramp_panel.json"), "w")); print("done")
