"""open_map_sigmoid.py: the pattern map of Figure 1B with an ordinary sigmoid in place of tanh(g c + beta c^2).

Serves Figure S1 (the sigmoid control) and Methods, Pattern formation without plasticity. Each cell rests at an operating point theta
on a monotonic sigmoid and responds with its departure from rest,

    tau du/dt = -u + s(x) [ tanh(theta + w c) - tanh(theta) + xi ],   w = g / tanh'(theta),   c = K * u

tanh is the logistic sigmoid rescaled (tanh z = 2 F(2z) - 1), so theta places the cell on an ordinary sigmoid: the resting rate as a
fraction of the cell's range is r0 = (1 + tanh theta) / 2. The factor w keeps the loop gain at g for every operating point, so only
the curvature changes: the quadratic coefficient of the response is (g^2 / 2) sinh(-2 theta), zero at the middle of the curve (r0 = 0.5,
where the run is the beta = 0 condition of Figure 1B) and positive towards the foot. The response never turns over (it is monotonic in
c). Everything else is as in the Figure 1B map (open_map_gpu.py map on the smooth-edged disc, SHEET_M 60): disc 200 units across with a
60-unit edge, no adaptation, no bias, noise 0.02, start 0.1 x noise, 1,000 tau at dt 0.1, seeds 1 to 10 batched, loop gains 1.02, 1.05,
1.1, 1.2, 1.4 and 1.6, final 140 x 140 interiors classed by open_patterns.classify. With the environment variable RECIPE=1 the sheet
runs the full single-recipe dynamics (adaptation m 0.5 and the directional bias 0.1 at 13 deg; loop gain g + J_a), classified from the
final frame like the Figure 1B map.
Inputs: none. Output: open_map_sigmoid_<tag>.json in OUT_DIR.
Command (the Methods use r0 of 0.5, 0.4, 0.3, 0.2 and 0.1, with and without adaptation and bias; the tag of the stored recipe record
is "recipe"):
    python experiments/open_map_sigmoid.py <tag> 0.5,0.4,0.3,0.2,0.1
    RECIPE=1 python experiments/open_map_sigmoid.py recipe 0.5,0.4,0.3,0.2,0.1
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
OUT_DIR = paths.OUT_DIR; os.makedirs(OUT_DIR, exist_ok=True)
GAINS = (1.02, 1.05, 1.1, 1.2, 1.4, 1.6)


RECIPE = os.environ.get("RECIPE", "") == "1"     # with the recipe's adaptation (m 0.5, tau_a 50) and bias (0.1 at 13 deg), as in Figure 1B


def run_batch(g, r0, seeds, L=200, M=60, T=1000.0, dt=0.1, noise=0.02):
    m, taua, tilt = (0.5, 50.0, 0.1) if RECIPE else (0.0, 50.0, 0.0)
    S = O.Sheet(L, M, tilt, 13.0, shape="smooth", geom="disc")
    Ja = m / taua
    g = g + Ja                                    # loop gain measured from the adapted threshold, as in every recipe run
    N = S.N
    th = math.atanh(2.0 * r0 - 1.0)
    w = g / (1.0 - math.tanh(th) ** 2)
    t0 = math.tanh(th)
    U = torch.stack([0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(int(s))) for s in seeds]).to(DEV) * S.taper
    A = torch.zeros_like(U)
    ja = Ja / (1.0 - math.tanh(th) ** 2)          # adaptation scaled like the input, so the linearised sheet is the tanh recipe's
    sq = dt ** 0.5
    torch.manual_seed(int(seeds[0]) * 7919)
    for s in range(int(round(T / dt))):
        c = S.conv(U)
        U = U + dt * (-U + S.taper * (torch.tanh(th + w * c - ja * A) - t0)) + noise * sq * torch.randn_like(U) * S.taper
        if Ja:
            A = A + (dt / taua) * (U - A)
    X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    return X, th, w


if __name__ == "__main__":
    tag, r0s = sys.argv[1], [float(v) for v in sys.argv[2].split(",")]
    gains = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(GAINS)
    t0 = time.time()
    out = []
    for r0 in r0s:
        for g in gains:
            X, th, w = run_batch(g, r0, list(range(1, 11)))
            cells = []
            for i, x in enumerate(X):
                cls, info = classify(x, O.LAM)
                info.update(min=round(float(x.min()), 3), max=round(float(x.max()), 3))
                cells.append(dict(seed=i + 1, cls=cls, info=info))
            counts = {c: sum(1 for r in cells if r["cls"] == c) for c in ("none", "bands", "honeycomb", "other")}
            beta_eff = 0.5 * g * g * math.sinh(-2.0 * th)
            top = max(counts, key=counts.get)
            rep = next(i for i, r in enumerate(cells) if r["cls"] == top)    # first seed in the majority class, for the figure
            out.append(dict(g=g, r0=r0, theta=round(th, 4), w=round(w, 4), beta_eff=round(beta_eff, 4), counts=counts, seeds=cells,
                            snap=X[0].astype(np.float16).tolist(), rep_seed=rep + 1, rep_snap=X[rep].astype(np.float16).tolist()))
            print(f"r0 {r0} (theta {th:+.3f}, quadratic coefficient {beta_eff:.3f}) g {g}: {counts} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            json.dump(out, open(os.path.join(OUT_DIR, f"open_map_sigmoid_{tag}.json"), "w"))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
