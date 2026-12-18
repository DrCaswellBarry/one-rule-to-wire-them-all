"""open_map_gpu.py: pattern formation on the open sheet, batched over seeds on the GPU (opensheet.Sheet; open_patterns.classify).

Serves Figure 1B (the static map), Table S2 (the map), Figure 3C (the ramp) and Methods, Pattern formation without plasticity,
which includes the hysteresis tests.
The classes are none, bands, honeycomb (the code's word for a hexagonal lattice, kept in the records) and other.

Modes
  map     static sheets (no adaptation, no directional bias), 200 x 200 interior (10 wavelengths): loop gain 1.02, 1.05, 1.1, 1.2,
          1.4, 1.6 x response asymmetry 0, 0.15, 0.3, 0.6, 1.2; seeds 1 to 10 run together; 1,000 tau, dt 0.1, noise 0.02. Every
          final interior is classified with its orientation coherence; the seed-1 snapshot of every cell is kept for the gallery.
  ramp    loop gain ramped from 0.9 to 1.2 over 600 tau (beta 1.2, seeds 1 to 10 together): interior s.d. every tau; onset is the gain
          at which the s.d. first exceeds 0.1.
  big     a 20-wavelength sheet (400 x 400 interior), beta 1.2 and 0, loop gain 1.1, static and with adaptation (m 2) and the bias (0.05
          at 13 deg), seeds 1 to 3, 3,000 tau: does one orientation cover the sheet?
  hyst    hysteresis and the first pattern on a ramp (30 seeds): nucleation from noise at loop gain 0.98 for 900 tau; persistence of
          lattices formed at 1.20 after the gain is lowered to 0.98; and the first pattern on a ramp from 0.9 to 1.3 over 1,200 tau.
The sheet edge comes from the environment: SHEET_GEOM (square or disc), SHEET_SHAPE (cos or smooth), SHEET_M (margin width, default
20) and OUT_SUFFIX, appended to every output name. THE DEFAULTS (a square sheet with a 20-unit raised-cosine taper) ARE NOT THE PAPER'S:
the paper's maps use the smooth-edged disc with a margin of 60.
Inputs: none. Output: open_map_gpu_<mode><OUT_SUFFIX>.json in OUT_DIR, and text on standard output.
Commands that produced the stored records:
    SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60 OUT_SUFFIX=_disc python experiments/open_map_gpu.py map
    SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60 OUT_SUFFIX=_disc python experiments/open_map_gpu.py ramp
    SHEET_GEOM=disc SHEET_SHAPE=smooth SHEET_M=60 OUT_SUFFIX=_disc python experiments/open_map_gpu.py hyst
    python experiments/open_map_gpu.py map | ramp | big | hyst        (the square sheet; the other modes of the Methods)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, json, time, math, os
import numpy as np
import torch
import opensheet as O
from open_patterns import classify

DEV = O.DEV
# Sheet edge, from the environment (defaults: the original square sheet with a 20-unit raised-cosine taper):
# SHEET_GEOM square|disc, SHEET_SHAPE cos|smooth, SHEET_M margin width; OUT_SUFFIX is appended to every output name.
GEOM, SHAPE = os.environ.get("SHEET_GEOM", "square"), os.environ.get("SHEET_SHAPE", "cos")
MARGIN, SUFFIX = int(os.environ.get("SHEET_M", "20")), os.environ.get("OUT_SUFFIX", "")


def run_batch(L, M, g, beta, seeds, T=1000.0, dt=0.1, noise=0.02, m=0.0, taua=50.0, tilt=0.0, angle=13.0, ramp=None, trace=False):
    S = O.Sheet(L, MARGIN if M == 20 else M, tilt, angle, shape=SHAPE, geom=GEOM)
    B, N = len(seeds), S.N
    gens = []
    U = torch.stack([0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(int(s))) for s in seeds]).to(DEV) * S.taper
    A = torch.zeros_like(U)
    Ja = m / taua
    sq = dt ** 0.5
    tr = []
    torch.manual_seed(int(seeds[0]) * 7919)
    for s in range(int(round(T / dt))):
        t = s * dt
        gg = (ramp[0] + (ramp[1] - ramp[0]) * t / T) if ramp else g + Ja
        c = S.conv(U)
        U = U + dt * (-U + S.taper * torch.tanh(gg * c + beta * c * c - Ja * A)) + noise * sq * torch.randn_like(U) * S.taper
        if Ja:
            A = A + (dt / taua) * (U - A)
        if trace and s % int(round(1.0 / dt)) == 0:
            tr.append((round(t, 2), round(float(gg), 4), U[:, S.interior, S.interior].std(dim=(1, 2)).cpu().numpy().round(4).tolist()))
    return U[:, S.interior, S.interior].cpu().numpy().astype(np.float64), tr


if __name__ == "__main__":
    mode = sys.argv[1]
    t0 = time.time()
    out = []
    if mode == "map":
        for beta in (0.0, 0.15, 0.3, 0.6, 1.2):
            for g in (1.02, 1.05, 1.1, 1.2, 1.4, 1.6):
                X, _ = run_batch(200, 20, g, beta, list(range(1, 11)))
                cells = []
                for i, x in enumerate(X):
                    cls, info = classify(x, O.LAM)
                    cells.append(dict(seed=i + 1, cls=cls, info=info))
                counts = {c: sum(1 for r in cells if r["cls"] == c) for c in ("none", "bands", "honeycomb", "other")}
                out.append(dict(g=g, beta=beta, counts=counts, seeds=cells, snap=X[0].astype(np.float16).tolist()))
                print(f"beta {beta} g {g}: {counts} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    elif mode == "ramp":
        X, tr = run_batch(200, 20, None, 1.2, list(range(1, 11)), T=600.0, ramp=(0.9, 1.2), trace=True)
        for i in range(10):
            sd = np.array([r[2][i] for r in tr]); gg = np.array([r[1] for r in tr])
            on = gg[np.argmax(sd > 0.1)] if (sd > 0.1).any() else None
            cls, info = classify(X[i], O.LAM)
            out.append(dict(seed=i + 1, onset_gain=None if on is None else round(float(on), 4), final_class=cls, trace_gain=gg.tolist(), trace_sd=sd.tolist()))
            print(f"seed {i + 1}: onset at loop gain {on}; final {cls}", flush=True)
    elif mode == "hyst":
        # onset is abrupt and hysteretic: (1) from noise at loop gain 0.98 for 900 tau, does a pattern nucleate? (2) a hexagonal lattice formed at
        # 1.20 (300 tau), then loop gain lowered to 0.98 over 100 tau and held for 900 tau: does the pattern persist? (3) a slow ramp from
        # 0.9 to 1.3 over 1,200 tau: what is the first pattern, classified when the interior s.d. first exceeds 0.1 and 50 tau later?
        seeds = list(range(1, 31))
        X, _ = run_batch(200, 20, 0.98, 1.2, seeds, T=900.0)
        cls = [classify(x, O.LAM)[0] for x in X]
        out.append(dict(exp="below threshold from noise", gain=0.98, counts={c: cls.count(c) for c in sorted(set(cls))}))
        print(f"from noise at 0.98, 900 tau: {out[-1]['counts']}", flush=True)
        S = O.Sheet(200, MARGIN, 0.0, 13.0, shape=SHAPE, geom=GEOM)
        N = S.N
        U = torch.stack([0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(int(s_))) for s_ in seeds]).to(DEV) * S.taper
        torch.manual_seed(4242)
        dt, sq = 0.1, 0.1 ** 0.5
        for s_ in range(int(round(1300 / dt))):
            t = s_ * dt
            gg = 1.20 if t < 300 else (1.20 - 0.22 * (t - 300) / 100 if t < 400 else 0.98)
            c = S.conv(U)
            U = U + dt * (-U + S.taper * torch.tanh(gg * c + 1.2 * c * c)) + 0.02 * sq * torch.randn_like(U) * S.taper
            if abs(t - 299.9) < 1e-6:
                X0 = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
        X1 = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
        c0 = [classify(x, O.LAM)[0] for x in X0]; c1 = [classify(x, O.LAM)[0] for x in X1]
        out.append(dict(exp="formed at 1.20, held at 0.98", before={c: c0.count(c) for c in sorted(set(c0))}, after={c: c1.count(c) for c in sorted(set(c1))}))
        print(f"formed at 1.20 then held at 0.98 for 900 tau: before {out[-1]['before']}, after {out[-1]['after']}", flush=True)
        U = torch.stack([0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(int(s_) + 100)) for s_ in seeds]).to(DEV) * S.taper
        first, onset, snapped = [None] * 30, [None] * 30, [None] * 30
        for s_ in range(int(round(1200 / dt))):
            t = s_ * dt
            gg = 0.9 + 0.4 * t / 1200
            c = S.conv(U)
            U = U + dt * (-U + S.taper * torch.tanh(gg * c + 1.2 * c * c)) + 0.02 * sq * torch.randn_like(U) * S.taper
            if s_ % 10 == 0:
                sd = U[:, S.interior, S.interior].std(dim=(1, 2)).cpu().numpy()
                for i in range(30):
                    if onset[i] is None and sd[i] > 0.1:
                        onset[i] = (round(t, 1), round(gg, 4))
                    if onset[i] is not None and first[i] is None and t >= onset[i][0] + 50:
                        first[i] = classify(U[i, S.interior, S.interior].cpu().numpy().astype(np.float64), O.LAM)[0]
        out.append(dict(exp="slow ramp 0.9 to 1.3 over 1,200 tau", onset=onset, first={c: first.count(c) for c in sorted(set(map(str, first)))}))
        print(f"slow ramp: first pattern (50 tau after onset) {out[-1]['first']}; onset gains {sorted(o[1] for o in onset if o)}", flush=True)
    else:
        for beta in (1.2, 0.0):
            for (m, tilt) in ((0.0, 0.0), (2.0, 0.05)):
                X, _ = run_batch(400, 20, 1.10, beta, [1, 2, 3], T=3000.0, m=m, tilt=tilt)
                for i, x in enumerate(X):
                    cls, info = classify(x, O.LAM)
                    out.append(dict(beta=beta, m=m, tilt=tilt, seed=i + 1, cls=cls, info=info, snap=x[::2, ::2].astype(np.float16).tolist()))
                    print(f"20 wavelengths, beta {beta}, m {m}, bias {tilt}, seed {i + 1}: {cls} {info}", flush=True)
    json.dump(out, open(paths.out(f"open_map_gpu_{mode}{SUFFIX}.json"), "w"))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
