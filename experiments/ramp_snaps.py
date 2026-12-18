"""ramp_snaps.py: the snapshots of the onset ramps in Figure 3C (right).

Serves Figure 3C and Methods, Onset of patterning. One run (seed 1) of each ramp in ramp_panel.py, on the same sheet and with the same
update (disc, 200 + 2 x 20 units, noise 0.02, dt 0.1, no adaptation or bias): beta 1.2 up from 0.9 to 1.2 over 2,400 tau and then down
from 1.2 to 0.9 over 2,400 tau from the final state, and the same for beta 0. It saves the interior s.d. every tau and the full sheet
at every 0.0025 of loop gain.
Inputs: none. Output: ramp_snaps.npz in OUT_DIR.
Command:
    python experiments/ramp_snaps.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import os, sys, time
import numpy as np
import torch
import opensheet as O
S = O.Sheet(200, 20, 0.0, 13.0, shape="cos", geom="disc"); N, DEV = S.N, O.DEV
dt, noise, SEED = 0.1, 0.02, 1


def ramp(beta, g_from, g_to, T, U=None, dg=0.0025):
    if U is None:
        U = (0.1 * torch.randn(1, N, N, generator=torch.Generator().manual_seed(SEED))).to(DEV) * S.taper
    torch.manual_seed(int(1000 * beta + T) + 7)
    gs, sd, snaps, snap_g = [], [], [], []
    nst = int(round(T / dt)); every = int(round(1.0 / dt)); next_g = g_from
    for s in range(nst + 1):
        gg = g_from + (g_to - g_from) * s / nst
        if (g_to > g_from and gg >= next_g - 1e-9) or (g_to < g_from and gg <= next_g + 1e-9):
            snaps.append(U[0].float().cpu().numpy().astype(np.float16)); snap_g.append(round(gg, 5))
            next_g = next_g + dg if g_to > g_from else next_g - dg
        if s % every == 0:
            gs.append(round(gg, 5)); sd.append(float(U[0, S.interior, S.interior].std().cpu()))
        if s == nst:
            break
        c = S.conv(U)
        U = U + dt * (-U + S.taper * torch.tanh(gg * c + beta * c * c)) + noise * dt ** 0.5 * torch.randn_like(U) * S.taper
    return U, dict(g=np.array(gs), sd=np.array(sd), snaps=np.array(snaps), snap_g=np.array(snap_g))


t0 = time.time(); out = {}
for beta, tag in ((1.2, "lat"), (0.0, "band")):
    U, r = ramp(beta, 0.9, 1.2, 2400.0)
    print(f"{tag} up done ({(time.time() - t0) / 60:.1f} min); s.d. at 1.2 = {r['sd'][-1]:.3f}", flush=True)
    for k, v in r.items():
        out[f"{tag}_up_{k}"] = v
    _, r = ramp(beta, 1.2, 0.9, 2400.0, U=U)
    print(f"{tag} down done ({(time.time() - t0) / 60:.1f} min); s.d. at 0.9 = {r['sd'][-1]:.3f}", flush=True)
    for k, v in r.items():
        out[f"{tag}_down_{k}"] = v
out["interior"] = np.array([S.interior.start or 0, S.interior.stop or N]) if isinstance(S.interior, slice) else np.array([0, N])
out["taper"] = S.taper.float().cpu().numpy()
np.savez_compressed(paths.out("ramp_snaps.npz"), **out)
print("done", flush=True)
