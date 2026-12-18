"""open_standing.py: does the sheet's edge make part of the propagating pattern stand still?

Serves Figure S6 (the edge) and Methods, Sheet controls. A Hebbian rule learns position-specific, pattern-scale structure wherever the
pattern does not flow uniformly past the cells, and the first sign of that is a lattice-scale component in each cell's time-averaged
activity. For each edge (opensheet.Sheet: square or disc, raised-cosine or infinitely differentiable profile of width M around a
full-amplitude interior 200 units across), three seeds batched on the GPU propagate with adaptation and the directional bias as in
the learning runs (beta 1.2, g0 1.10, m 2, tau_a 50, bias 0.05 at 13 degrees, noise 0.02) for 2,000 tau, and then the time average
u_bar(x) is taken over 20,000 tau. Its lattice-scale part, u_bar minus u_bar smoothed with a Gaussian of one wavelength, is reported
as a percentage of the pattern's standard deviation, by distance inside the edge of the full-amplitude interior (wavelengths). The
propagation (phase correlation of interior snapshots 50 tau apart, 2,000-tau blocks) and the lattice orientation are logged per block,
with the angle of propagation to the nearest line of the lattice. (The code calls the directional bias "tilt" and the angle of
propagation "travel" in the records.)
The environment variables OUT_SUFFIX (appended to the output name) and SHEET_ANISO (an anisotropy of the coupling, default 0) can be set.
Inputs: none. Output: open_standing<OUT_SUFFIX>.json in OUT_DIR (one entry appended per configuration), and text on standard output.
Command that produced the stored record (configurations are geom:shape:M; the record holds three seeds of each of two edges):
    python experiments/open_standing.py square:cos:20 disc:smooth:60
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, json, math, os, time
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
import opensheet as O

SEEDS, T0, TA, DT = [11, 12, 13], 2000.0, 20000.0, 0.1
OUT = paths.out(f"open_standing{os.environ.get('OUT_SUFFIX', '')}.json")


def run(geom, shape, M):
    t0 = time.time()
    S = O.Sheet(200, M, 0.05, 13.0, shape=shape, geom=geom, aniso=float(os.environ.get("SHEET_ANISO", "0")))
    N, dev, taper = S.N, O.DEV, S.taper
    B = len(SEEDS)
    U = torch.stack([0.1 * torch.randn(N, N, generator=torch.Generator().manual_seed(s)) for s in SEEDS]).to(dev) * taper
    A = torch.zeros_like(U)
    Ja, g = 2.0 / 50.0, 1.10 + 2.0 / 50.0
    torch.manual_seed(SEEDS[0])
    acc = torch.zeros_like(U)
    acc2 = torch.zeros_like(U)
    n_acc = 0
    snaps, blocks = [], [[] for _ in SEEDS]
    for s in range(int(round((T0 + TA) / DT))):
        c = S.conv(U)
        U = U + DT * (-U + taper * torch.tanh(g * c + 1.2 * c * c - Ja * A)) + 0.02 * DT ** 0.5 * torch.randn_like(U) * taper
        A = A + (DT / 50.0) * (U - A)
        t = (s + 1) * DT
        if t > T0:
            acc += U
            acc2 += U * U
            n_acc += 1
        if (s + 1) % 500 == 0 and t > T0:
            snaps.append(U[:, S.interior, S.interior].cpu().numpy().astype(np.float64))
            if len(snaps) == 40:                                   # a 2,000-tau block
                for b in range(B):
                    vs = [O.shift(snaps[i - 1][b], snaps[i][b]) for i in range(1, len(snaps))]
                    v = np.mean(np.array(vs), 0) / 50.0
                    th, coh = O.orientation(snaps[-1][b])
                    d = (math.degrees(math.atan2(v[0], v[1])) - th) % 30.0
                    blocks[b].append(dict(t=round(t), orientation=round(th, 2), coherence=round(coh, 3),
                                          travel=round(math.degrees(math.atan2(v[0], v[1])), 2), speed=round(float(np.hypot(*v)), 4),
                                          dev=round(min(d, 30.0 - d), 2), pattern=O.pattern_class(snaps[-1][b])[0]))
                snaps = snaps[-1:]
    ub = (acc / n_acc).cpu().numpy().astype(np.float64)
    sd = np.sqrt(np.maximum((acc2 / n_acc).cpu().numpy() - ub ** 2, 0))
    yy, xx = np.mgrid[0:N, 0:N]
    ctr = (N - 1) / 2.0
    if geom == "disc":
        d_in = 100.0 - np.hypot(yy - ctr, xx - ctr)
    else:
        d_in = np.minimum.reduce([yy - (M - 0.5), (M + 199.5) - yy, xx - (M - 0.5), (M + 199.5) - xx])
    cache = paths.OPEN_CACHE
    os.makedirs(cache, exist_ok=True)
    np.savez_compressed(os.path.join(cache, f"open_standing_{geom}_{shape}_{M}{os.environ.get('OUT_SUFFIX', '')}.npz"), ubar=ub.astype(np.float32),
                        sd=sd.astype(np.float32), last=U.cpu().numpy().astype(np.float16), seeds=np.array(SEEDS))
    recs = []
    for b, seed in enumerate(SEEDS):
        lat = ub[b] - gaussian_filter(ub[b], O.LAM, mode="nearest")
        sdi = float(np.median(sd[b][d_in > 2 * O.LAM]))
        prof = []
        for k0 in range(-2, 5):
            sel = (d_in >= k0 * O.LAM) & (d_in < (k0 + 1) * O.LAM)
            prof.append(dict(from_lam=k0, to_lam=k0 + 1, standing_pct=round(100 * float(np.sqrt(np.mean(lat[sel] ** 2))) / sdi, 2),
                             sd_rel=round(float(np.median(sd[b][sel])) / sdi, 3)))
        sel = d_in >= 5 * O.LAM
        if sel.any():
            prof.append(dict(from_lam=5, to_lam=None, standing_pct=round(100 * float(np.sqrt(np.mean(lat[sel] ** 2))) / sdi, 2),
                             sd_rel=round(float(np.median(sd[b][sel])) / sdi, 3)))
        bl = blocks[b]
        rec = dict(geom=geom, shape=shape, M=M, aniso=S.aniso, seed=seed, profile=prof, blocks=bl,
                   dev_median=round(float(np.median([x["dev"] for x in bl])), 2),
                   frac_blocks_within_3deg=round(float(np.mean([x["dev"] < 3 for x in bl])), 3),
                   orientation_change=round(float(bl[-1]["orientation"] - bl[0]["orientation"]), 2),
                   speed_median=round(float(np.median([x["speed"] for x in bl])), 4), wall_min=round((time.time() - t0) / 60, 1))
        recs.append(rec)
        print(f"{geom:6s} {shape:6s} M {M:3d} aniso {S.aniso} seed {seed}: standing lattice-scale activity (% of the pattern's s.d.) by wavelength inside the "
              f"edge {[(p['from_lam'], p['standing_pct']) for p in prof]}; propagation {rec['dev_median']} deg from the nearest line "
              f"(median; {rec['frac_blocks_within_3deg']} of blocks within 3 deg), orientation change {rec['orientation_change']} deg (orientations {[x['orientation'] for x in bl]}), "
              f"speed {rec['speed_median']}, patterns {sorted(set(x['pattern'] for x in bl))} ({rec['wall_min']} min)", flush=True)
    return recs


if __name__ == "__main__":
    allr = json.load(open(OUT)) if os.path.exists(OUT) else []
    for spec in sys.argv[1:]:
        geom, shape, M = spec.split(":")
        allr += run(geom, shape, int(M))
        json.dump(allr, open(OUT, "w"))
