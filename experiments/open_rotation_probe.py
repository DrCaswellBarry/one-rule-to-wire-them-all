"""open_rotation_probe.py: does a propagating hexagonal lattice on an open sheet turn its lines towards its direction of propagation?

Serves Figure S6A to S6D and Methods, Adaptation and lattice orientation (and Rotation of a propagating lattice, in the theory). On a
periodic sheet the lattice cannot rotate, so a slight bias keeps propagation off the lattice's lines; on an open sheet nothing fixes
the orientation, and symmetry allows only two resting orientations relative to the bias, a wavevector or a row of bumps along it, both
of which put the propagation on a line (a ring of lattices). This probe measures the rotation directly. Lattices are started from a
three-cosine template at orientations 0, 5, 10, 15, 20 and 25 deg relative to the bias direction (plus noise), batched on the GPU on
the same sheet (default: disc, smooth edge over 60 units, full-amplitude diameter 200; beta 1.2, g0 1.10, adaptation m 2, tau_a 50,
bias 0.05 at 13 deg, noise 0.02), for T tau. Every 500 tau: the six-fold orientation and coherence of the interior and the velocity of
propagation (phase correlation of snapshots 50 tau apart over the preceding 500 tau), the angle of propagation to the lattice's nearest
line, and the pattern class. (The code calls the directional bias "tilt".)
Inputs: none. Outputs: open_rotation_probe_<tag>.json in OUT_DIR, and text on standard output.
Command that produced the main stored record (the other stored variants, --six, --aniso and --m or --tilt changed, have their
arguments in the `args` of their records; the defaults here are those used):
    python experiments/open_rotation_probe.py --T 20000.0 --geom disc --shape smooth --M 60 --tilt 0.05 --m 2.0 --angles 0,5,10,15,20,25 --tag disc
Known defect, not corrected: the initial noise (the line `U = U + 0.02 * torch.randn_like(U) * S.taper`) is drawn before
torch.manual_seed(5) is called, so the starting states depend on the generator's state at that point, not on the seed
(see KNOWN_ISSUES.md).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, math, time
import numpy as np
import torch
import opensheet as O

p = argparse.ArgumentParser()
p.add_argument("--T", type=float, default=20000.0)
p.add_argument("--geom", default="disc")
p.add_argument("--shape", default="smooth")
p.add_argument("--M", type=int, default=60)
p.add_argument("--six", type=float, default=0.0)
p.add_argument("--aniso", type=float, default=0.0)
p.add_argument("--anchor_angle", type=float, default=0.0, help="preferred wavevector angle of the anisotropy (deg from x)")
p.add_argument("--tilt", type=float, default=0.05)
p.add_argument("--m", type=float, default=2.0)
p.add_argument("--angles", default="0,5,10,15,20,25")
p.add_argument("--tag", default="disc")
a = p.parse_args()
t0 = time.time()
S = O.Sheet(200, a.M, a.tilt, 13.0, shape=a.shape, geom=a.geom, six=a.six, aniso=a.aniso, aniso_angle=a.anchor_angle)
N, dev = S.N, O.DEV
rel = [float(x) for x in a.angles.split(",")]
B = len(rel)
yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
k = 1.0 / O.LAM
U0 = []
for i, r_ in enumerate(rel):
    th = math.radians(13.0 + r_)                        # orientation of the first wavevector, relative to the bias's 13 deg
    pat = sum(np.cos(2 * np.pi * k * (xx * math.cos(th + j * 2 * math.pi / 3) + yy * math.sin(th + j * 2 * math.pi / 3))) for j in range(3)) / 3
    U0.append(0.4 * pat)
U = torch.tensor(np.array(U0), dtype=torch.float32, device=dev) * S.taper
U = U + 0.02 * torch.randn_like(U) * S.taper
A = torch.zeros_like(U)
Ja = a.m / 50.0
g = 1.10 + Ja
dt = 0.1
torch.manual_seed(5)
recs = [[] for _ in rel]
snaps = []
for s in range(int(round(a.T / dt))):
    c = S.conv(U)
    U = U + dt * (-U + S.taper * torch.tanh(g * c + 1.2 * c * c - Ja * A)) + 0.02 * dt ** 0.5 * torch.randn_like(U) * S.taper
    A = A + (dt / 50.0) * (U - A)
    t = (s + 1) * dt
    if (s + 1) % 500 == 0:
        snaps.append(U[:, S.interior, S.interior].cpu().numpy().astype(np.float64))
        if len(snaps) == 11:
            for b in range(B):
                vs = [O.shift(snaps[j - 1][b], snaps[j][b]) for j in range(1, 11)]
                v = np.mean(vs, 0) / 50.0
                th, coh = O.orientation(snaps[-1][b])
                tr = math.degrees(math.atan2(v[0], v[1]))
                d = (tr - th) % 30.0
                recs[b].append(dict(t=round(t), orientation=round(th, 2), coherence=round(coh, 3), travel=round(tr, 2),
                                    speed=round(float(np.hypot(*v)), 4), dev=round(min(d, 30 - d), 2), pattern=O.pattern_class(snaps[-1][b])[0]))
            snaps = snaps[-1:]
    if (s + 1) % 50000 == 0:
        print(f"t {t:.0f}: " + "; ".join(f"start {rel[b]:g}: orient {recs[b][-1]['orientation']} propagation {recs[b][-1]['travel']} dev {recs[b][-1]['dev']}" for b in range(B)) +
              f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
out = dict(args=vars(a), start_relative=rel, records=recs, wall_min=round((time.time() - t0) / 60, 1))
json.dump(out, open(paths.out(f"open_rotation_probe_{a.tag}.json"), "w"))
for b in range(B):
    o = list(np.degrees(np.unwrap(np.radians(np.array([r["orientation"] for r in recs[b]])) * 6) / 6))
    dv = [r["dev"] for r in recs[b]]
    print(f"start {rel[b]:g} deg from the bias: orientation {o[0]:.1f} -> {o[-1]:.1f} (total change {o[-1] - o[0]:+.1f}, unwrapped mod 60); angle of propagation to the "
          f"nearest line, first / median / last {dv[0]} / {np.median(dv):.1f} / {dv[-1]}; patterns {sorted(set(r['pattern'] for r in recs[b]))}", flush=True)
