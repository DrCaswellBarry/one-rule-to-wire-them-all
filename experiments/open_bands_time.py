"""open_bands_time.py: do bands straighten on the open sheet, and is it propagation that straightens them?

Serves a control on the band networks (supplementary text on bands). Bands (beta 0, loop gain 1.10) on the open sheet
(opensheet.Sheet, 200 x 200 interior), seeds 1 to 3, run together for 30,000 tau in two conditions: static (no adaptation, no
directional bias) and propagating (adaptation m 2, bias 0.05 at 13 degrees; the code's names for the conditions are "static" and
"travelling", which are kept in the records). Every 250 tau it records the two-fold orientation coherence |Psi_2| of the windowed interior
spectrum on the critical ring (1 for straight bands of one orientation) and the interior snapshot (float16), kept for a filmstrip.
The sheet edge comes from the environment: SHEET_GEOM (square or disc), SHEET_SHAPE (cos or smooth), SHEET_M (margin width, default
20) and OUT_SUFFIX, which is appended to every output name. The defaults are the square sheet with a 20-unit raised-cosine taper, not
the paper's disc; the stored record data/records/open_bands_time_disc.json was run with SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60
OUT_SUFFIX=_disc.
Inputs: none. Outputs: open_bands_time<suffix>.json in OUT_DIR (coherence time courses) and the snapshots in OPEN_CACHE.
Commands:
    python experiments/open_bands_time.py
    SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60 OUT_SUFFIX=_disc python experiments/open_bands_time.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import json, time, os
import numpy as np
import torch
import opensheet as O
from open_patterns import coherence

# Sheet edge, from the environment (defaults: the original square sheet with a 20-unit raised-cosine taper):
# SHEET_GEOM square|disc, SHEET_SHAPE cos|smooth, SHEET_M margin width; OUT_SUFFIX is appended to every output name.
GEOM, SHAPE = os.environ.get("SHEET_GEOM", "square"), os.environ.get("SHEET_SHAPE", "cos")
MARGIN, SUFFIX = int(os.environ.get("SHEET_M", "20")), os.environ.get("OUT_SUFFIX", "")
CACHE = paths.OPEN_CACHE
os.makedirs(CACHE, exist_ok=True)
SEEDS = [1, 2, 3]
T, REC, DT = 30000.0, 250.0, 0.1
out = {}
for cond, m, tilt in (("static", 0.0, 0.0), ("travelling", 2.0, 0.05)):
    t0 = time.time()
    S = O.Sheet(200, MARGIN, tilt, 13.0, shape=SHAPE, geom=GEOM)
    N = S.N
    U = torch.stack([0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(s)) for s in SEEDS]).to(O.DEV) * S.taper
    A = torch.zeros_like(U)
    Ja = m / 50.0
    g = 1.10 + Ja
    torch.manual_seed(77)
    ts, coh2, snaps = [], [], []
    for s in range(int(round(T / DT))):
        c = S.conv(U)
        U = U + DT * (-U + S.taper * torch.tanh(g * c - Ja * A)) + 0.02 * DT ** 0.5 * torch.randn_like(U) * S.taper
        if Ja:
            A = A + (DT / 50.0) * (U - A)
        if (s + 1) % int(round(REC / DT)) == 0:
            X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
            ts.append(round((s + 1) * DT, 1))
            coh2.append([round(coherence(x, O.LAM)[1], 4) for x in X])
            snaps.append(X.astype(np.float16))
    np.savez_compressed(f"{CACHE}/open_bands_time_{cond}{SUFFIX}.npz", t=np.array(ts), snaps=np.stack(snaps, 1))
    out[cond] = dict(t=ts, coherence2=coh2, seeds=SEEDS, m=m, tilt=tilt)
    c = np.array(coh2)
    print(f"{cond}: |Psi_2| per seed at 1,000, 5,000, 15,000 and 30,000 tau: "
          f"{[c[int(t / REC) - 1].tolist() for t in (1000, 5000, 15000, 30000)]} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    json.dump(out, open(paths.out(f"open_bands_time{SUFFIX}.json"), "w"))
