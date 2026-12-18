"""open_basin.py: the ceiling of the sheet. Whatever the sheet starts from, does it end as bands or a hexagonal lattice?

Serves Figures S8A to S8D, the saved Figure 3A and 3B, and Methods, Pattern formation without plasticity (the 240 runs). The
unbiased smooth-edged disc without adaptation or plasticity is started, at each loop gain and response asymmetry, from noise, ideal
stripes, an ideal hexagonal lattice, ideal squares (two waves at 90 deg), an ideal twelvefold quasipattern (six waves 30 deg apart),
and random superpositions of eight waves at random angles on the critical ring (two seeds of each), and run for T tau. The final
interior is classified (bands, honeycomb, other, none; "honeycomb" is the code's word for a hexagonal lattice and is kept in the
records) and its rank is counted: the number of linearly independent wavevectors among the spectral peaks on the critical ring whose
power exceeds 10% of the strongest (1 for bands, 2 for a hexagonal lattice or squares, 4 for a twelvefold quasipattern).
Inputs: none. Outputs: open_basin<tag>.json and basin_finals<tag>.npz in OUT_DIR, and text on standard output.
Command that produced the record (the default gains and T, "1.02,1.05,1.1,1.2,1.4" and 2,000, are NOT the paper's):
    python experiments/open_basin.py --gains 1.02,1.1,1.2,1.4,1.6 --betas 0,0.3,0.6,1.2 --T 1500.0
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math, time
import numpy as np
import torch
import opensheet as O

p = argparse.ArgumentParser()
p.add_argument("--gains", default="1.02,1.05,1.1,1.2,1.4")
p.add_argument("--betas", default="0,0.3,0.6,1.2")
p.add_argument("--T", type=float, default=2000.0)
p.add_argument("--tag", default="")
a = p.parse_args()
t0 = time.time()
S = O.Sheet(200, 60, 0.0, 0.0, shape="smooth", geom="disc")
N, dev = S.N, O.DEV
yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
kc = 1.0 / O.LAM


def waves(angles_deg, phases, amp):
    return amp * sum(np.cos(2 * np.pi * kc * (xx * math.cos(math.radians(t)) + yy * math.sin(math.radians(t))) + q) for t, q in zip(angles_deg, phases))


inits = []
for sd in (1, 2):
    rng = np.random.default_rng(100 + sd)
    th0 = float(rng.uniform(0, 180))
    ph = lambda n_: rng.uniform(0, 2 * np.pi, n_)
    inits += [("noise", sd, 0.1 * rng.standard_normal((N, N))),
              ("stripes", sd, waves([th0], ph(1), 0.4)),
              ("honeycomb", sd, waves([th0, th0 + 120, th0 + 240], [0, 0, 0], 0.4 / 3)),
              ("squares", sd, waves([th0, th0 + 90], ph(2), 0.4 / 2)),
              ("quasi12", sd, waves([th0 + 30 * j for j in range(6)], ph(6), 0.4 / 6)),
              ("random8", sd, waves(list(rng.uniform(0, 180, 8)), ph(8), 0.4 / 8))]
B = len(inits)
U0 = torch.tensor(np.array([x for _, _, x in inits]), dtype=torch.float32, device=dev)


def rank_of(ui, frac=0.1, max_peaks=8):
    """Number of linearly independent wavevectors among the strong spectral peaks on the critical ring."""
    pk = O.spectrum_peaks(ui, max_peaks)
    p0 = pk[0][1]
    strong = [k for k, pw in pk if pw > frac * p0]
    if not strong:
        return 0, 0
    ks = np.array(strong)
    # rank over the rationals, approximately: count peaks not expressible as small-integer combinations of earlier ones
    basis = []
    for k in ks:
        dep = False
        for comb in _combos(len(basis)):
            if np.linalg.norm(k - sum(c * b for c, b in zip(comb, basis))) * O.LAM < 0.12:
                dep = True
                break
        if not dep:
            basis.append(k)
    return len(basis), len(strong)


def _combos(n):
    import itertools
    if n == 0:
        return []
    return [c for c in itertools.product((-2, -1, 0, 1, 2), repeat=n) if any(c)]


out = dict(args=vars(a), inits=[(k, s) for k, s, _ in inits], results=[])
finals = {}
dt = 0.1
for gain in [float(x) for x in a.gains.split(",")]:
    for beta in [float(x) for x in a.betas.split(",")]:
        torch.manual_seed(3)
        U = U0.clone() * S.taper
        for s in range(int(round(a.T / dt))):
            c = S.conv(U)
            U = U + dt * (-U + S.taper * torch.tanh(gain * c + beta * c * c)) + 0.02 * math.sqrt(dt) * torch.randn_like(U) * S.taper
        X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
        for b, (kind, sd, _) in enumerate(inits):
            cls, bal = O.pattern_class(X[b])
            rk, npk = rank_of(X[b]) if cls != "none" else (0, 0)
            out["results"].append(dict(gain=gain, beta=beta, init=kind, seed=sd, cls=cls, balance=bal, rank=rk, strong_peaks=npk, sd=round(float(X[b].std()), 3)))
        finals[f"g{gain}_b{beta}"] = X.astype(np.float16)
        summ = {}
        for r in out["results"][-B:]:
            summ.setdefault(r["init"], []).append(f"{r['cls']}/r{r['rank']}")
        print(f"gain {gain} beta {beta}: {summ} ({(time.time() - t0) / 60:.1f} min)", flush=True)
out["max_rank"] = int(max(r["rank"] for r in out["results"]))
import os
np.savez_compressed(paths.out(f"basin_finals{a.tag}.npz"), **finals)
out["classes"] = {c: sum(1 for r in out["results"] if r["cls"] == c) for c in ("bands", "honeycomb", "other", "none")}
json.dump(out, open(paths.out(f"open_basin{a.tag}.json"), "w"))
print(f"max rank {out['max_rank']} (whole interior; a polycrystal counts every grain); classes {out['classes']}; done in {(time.time() - t0) / 60:.1f} min")
