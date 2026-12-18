"""open_recipe_probe.py: does one recipe serve both attractors?

Serves Figure S6A to S6D (adaptation) and Methods, Pattern formation without plasticity (the recipe probe). For one adaptation number
m and several directional biases delta, bands (beta 0, from noise, seeds 1 and 2) and hexagonal lattices (beta 1.2, ideal lattices
started 10 and 20 deg from the bias) run together on the smooth-edged disc with no plasticity, for T tau. Every 500 tau, from the
interior: the pattern class and wave balance, the six-fold orientation (lattices), the band normal (two-fold spectral angle, bands),
and the velocity from phase correlation of snapshots 50 tau apart. Reported per element: for lattices, the lattice's rotation and the
angles of propagation and of the bias from the nearest wavevector (second half, medians); for bands, the band normal relative to the
bias and the speed across the stripes (second half, medians), and the two-fold coherence |Psi_2|. A good shared recipe keeps bands
moving across their stripes while the lattice barely turns. (The code's name for a hexagonal lattice is "honeycomb", kept in the
records; its name for the directional bias is "tilt".)
Inputs: none. Outputs: open_recipe_probe_<tag>.json in OUT_DIR, and text on standard output.
Command that produced the stored record (the defaults for --tilts, --angle, --T and --taua are those used):
    python experiments/open_recipe_probe.py --m 0.5 --tilts 0.05,0.1,0.2 --angle 13.0 --T 20000.0 --taua 50.0 --tag m0.5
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
p.add_argument("--m", type=float, required=True)
p.add_argument("--tilts", default="0.05,0.1,0.2")
p.add_argument("--angle", type=float, default=13.0)
p.add_argument("--T", type=float, default=20000.0)
p.add_argument("--taua", type=float, default=50.0)
p.add_argument("--tag", required=True)
a = p.parse_args()
t0 = time.time()
tilts = [float(x) for x in a.tilts.split(",")]
elems = []                                                   # (kind, bias, seed or start angle, beta)
for tl in tilts:
    elems += [("bands", tl, 1, 0.0), ("bands", tl, 2, 0.0), ("honeycomb", tl, 10.0, 1.2), ("honeycomb", tl, 20.0, 1.2)]
B = len(elems)
S = O.Sheet(200, 60, np.array([e[1] for e in elems]), np.full(B, a.angle), shape="smooth", geom="disc")
N, dev = S.N, O.DEV
Ja = a.m / a.taua
g = 1.10 + Ja
dt, sq = 0.1, 0.1 ** 0.5
beta = torch.tensor([e[3] for e in elems], dtype=torch.float32, device=dev)[:, None, None]
yy_, xx_ = np.mgrid[0:N, 0:N].astype(np.float64)
U0 = []
for kind, tl, x, bt in elems:
    noise = 0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(int(x) if kind == "bands" else 7)).numpy()
    if kind == "bands":
        U0.append(noise)
    else:
        th = math.radians(a.angle + x)
        U0.append(0.4 * sum(np.cos(2 * np.pi / O.LAM * (xx_ * math.cos(th + j * 2 * math.pi / 3) + yy_ * math.sin(th + j * 2 * math.pi / 3)))
                            for j in range(3)) / 3 + 0.2 * noise)
u = torch.tensor(np.array(U0), dtype=torch.float32, device=dev) * S.taper
ad = torch.zeros_like(u)
torch.manual_seed(11)
REC, GAP = 500.0, 50.0
recs = [[] for _ in elems]
prev = None


def band_normal(ui):
    """Angle (deg, mod 180) of the dominant wavevector of the windowed interior spectrum."""
    pk = O.spectrum_peaks(ui, 1)
    k = pk[0][0]
    return float(np.degrees(np.arctan2(k[0], k[1])) % 180.0)


steps = int(round(a.T / dt))
rec_steps, gap_steps = int(round(REC / dt)), int(round(GAP / dt))
for s in range(steps):
    c = S.conv(u)
    u = u + dt * (-u + S.taper * torch.tanh(g * c + beta * c * c - Ja * ad)) + 0.02 * sq * torch.randn_like(u) * S.taper
    if Ja:
        ad = ad + (dt / a.taua) * (u - ad)
    t_now = (s + 1) * dt
    if (s + 1) % rec_steps == rec_steps - gap_steps:          # snapshot GAP before each record
        prev = u[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    if (s + 1) % rec_steps == 0:
        X = u[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
        for b, (kind, tl, x, bt) in enumerate(elems):
            cls, bal = O.pattern_class(X[b])
            v = np.array(O.shift(prev[b], X[b])) / GAP if prev is not None else np.array([np.nan, np.nan])
            r = dict(t=round(t_now), cls=cls, balance=bal, vy=round(float(v[0]), 5), vx=round(float(v[1]), 5), sd=round(float(X[b].std()), 3))
            if kind == "bands":
                nrm = band_normal(X[b])
                r.update(normal=round(nrm, 2), psi2=round(coherence(X[b], O.LAM)[1], 3),
                         v_across=round(float(abs(v[1] * math.cos(math.radians(nrm)) + v[0] * math.sin(math.radians(nrm)))), 5))
            else:
                th, coh = O.orientation(X[b])
                r.update(orientation=round(th, 2), coherence=round(coh, 3), travel=round(float(np.degrees(np.arctan2(v[0], v[1]))), 2),
                         speed=round(float(np.hypot(*v)), 5))
            recs[b].append(r)
        if int(round(t_now)) % 5000 == 0:
            print(f"t {int(round(t_now))} ({(time.time() - t0) / 60:.1f} min)", flush=True)

fold30 = lambda x: (np.asarray(x) + 30.0) % 60.0 - 30.0
summary = []
for b, (kind, tl, x, bt) in enumerate(elems):
    R = recs[b]; h = R[len(R) // 2:]
    if kind == "bands":
        rel = [((r["normal"] - a.angle) % 180.0) for r in h]
        rel = [min(v, 180.0 - v) for v in rel]                   # band normal to the bias, 0 to 90 (90: stripes along the bias)
        sm = dict(kind=kind, tilt=tl, seed=x, normal_to_bias_median=round(float(np.median(rel)), 1),
                  v_across_median=round(float(np.median([r["v_across"] for r in h])), 4), psi2_last=R[-1]["psi2"], cls_last=R[-1]["cls"])
    else:
        o = np.array([r["orientation"] for r in R]); o = np.degrees(np.unwrap(np.radians(o) * 6) / 6)
        bias_k = np.abs(fold30(a.angle - np.array([r["orientation"] for r in h])))
        trav_k = np.abs(fold30(np.array([r["travel"] for r in h]) - np.array([r["orientation"] for r in h])))
        sm = dict(kind=kind, tilt=tl, start=x, turned_deg=round(float(o[-1] - o[0]), 2), bias_from_wavevector=round(float(np.median(bias_k)), 2),
                  travel_from_wavevector=round(float(np.median(trav_k)), 2), speed_median=round(float(np.median([r["speed"] for r in h])), 4),
                  weakest_wave=R[-1]["balance"][1] if R[-1]["balance"] else None, cls_last=R[-1]["cls"])
    summary.append(sm)
    print(sm, flush=True)
json.dump(dict(args=vars(a), elements=elems, records=recs, summary=summary, wall_min=round((time.time() - t0) / 60, 1)),
          open(paths.out(f"open_recipe_probe_{a.tag}.json"), "w"))
print(f"done in {(time.time() - t0) / 60:.1f} min")
