"""Direction of propagation of the lattice during learning with feedback, by unwhitened cross-correlation (Table S1; Figure S6).

Direction of propagation of the lattice during learning when part of the recurrent input comes from the learned connectivity (Table S1;
Figure S6N and S6O; Methods, Feedback during learning).

The direction is re-measured from the saved interior snapshots (`open_<tag>_snaps.npz`, 140 x 140 units every 50 tau) with the peak of
the unwhitened cross-correlation of snapshots 50 tau apart, instead of the whitened phase correlation (`opensheet.shift`) that
`experiments/open_learn.py` logs, which is unreliable on states that carry static structure (feedback runs).

At each checkpoint of `open_learn_<tag>.json` the velocity is the mean displacement over the last 20 snapshot pairs (1,000 tau), as
`open_learn.py` logs it, and the angle to the nearest line of symmetry is (direction - orientation) mod 30, folded to 0 to 15 degrees,
with the 6-fold orientation of the last snapshot (`opensheet.orientation`). The whitened reading is recomputed the same way as a check
against the logged `dev_to_line`.

Inputs: the snapshot files of the learning runs (written to OPEN_CACHE; not in this deposit) and their run records.
Output: the JSON file named on the command line (the saved result is `fb_travel_xcorr.json` in `data/records/`).
Command (from the repository root):
    python analysis/fb_travel_xcorr.py <snaps_dir> <runjson_dir> <out.json> <tag> [<tag> ...]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, json
import numpy as np
import opensheet as O


def shift_xcorr(a, b):
    """displacement (dy, dx) of b relative to a from the peak of the unwhitened, Hann-windowed cross-correlation (sub-unit parabolic)"""
    n = a.shape[0]
    w = O.hann2(n)
    A = np.fft.fft2((a - a.mean()) * w)
    B = np.fft.fft2((b - b.mean()) * w)
    r = np.real(np.fft.ifft2(B * np.conj(A)))
    iy, ix = np.unravel_index(np.argmax(r), r.shape)

    def sub(c, m, p):
        den = m - 2 * c + p
        return 0.0 if den == 0 else 0.5 * (m - p) / den
    dy = iy + sub(r[iy, ix], r[(iy - 1) % n, ix], r[(iy + 1) % n, ix])
    dx = ix + sub(r[iy, ix], r[iy, (ix - 1) % n], r[iy, (ix + 1) % n])
    if dy > n / 2:
        dy -= n
    if dx > n / 2:
        dx -= n
    return float(dy), float(dx)


def dev(direction, th):
    d = (direction - th) % 30.0
    return min(d, 30.0 - d)


snaps_dir, run_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
res = {}
for tag in sys.argv[4:]:
    z = np.load(f"{snaps_dir}/open_{tag}_snaps.npz")
    S, t = z["snaps"], np.round(z["t"]).astype(int)
    ck = json.load(open(f"{run_dir}/open_learn_{tag}.json"))["checkpoints"]
    rows = []
    for c in ck:
        T = int(c["t"])
        k = np.searchsorted(t, T)
        if k >= len(t) or t[k] != T:
            continue
        idx = range(max(1, k + 1 - 20), k + 1)
        vx = np.mean([shift_xcorr(S[i - 1].astype(np.float64), S[i].astype(np.float64)) for i in idx], 0) / 50.0
        vw = np.mean([O.shift(S[i - 1].astype(np.float64), S[i].astype(np.float64)) for i in idx], 0) / 50.0
        th, coh = O.orientation(S[k].astype(np.float64))
        dx_ = float(np.degrees(np.arctan2(vx[0], vx[1]))); dw_ = float(np.degrees(np.arctan2(vw[0], vw[1])))
        rows.append(dict(t=T, q=c["q"], orientation=round(th, 2), coherence=round(coh, 3),
                         speed_xcorr=round(float(np.hypot(*vx)), 5), direction_xcorr=round(dx_, 2), dev_xcorr=round(dev(dx_, th), 2),
                         speed_white=round(float(np.hypot(*vw)), 5), dev_white=round(dev(dw_, th), 2),
                         dev_logged=c.get("dev_to_line"), speed_logged=c.get("speed")))
    res[tag] = rows
    d = np.array([r["dev_xcorr"] for r in rows]); sp = np.array([r["speed_xcorr"] for r in rows])
    dw = np.array([r["dev_white"] for r in rows]); dl = np.array([r["dev_logged"] for r in rows], float)
    print(f"{tag}: {len(rows)} checkpoints | xcorr dev median {np.median(d):.2f} (last {d[-1]:.2f}) speed median {np.median(sp):.4f} "
          f"| white recomputed vs logged max |diff| {np.nanmax(np.abs(dw - dl)):.3f}", flush=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
