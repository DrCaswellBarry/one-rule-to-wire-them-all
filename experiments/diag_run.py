"""diag_run.py: one page of diagnostics for a learning run of the open sheet, to see why its learned connectivity is or is not
translation-invariant.

Serves the diagnostics behind Figure S5 (stability and pinning) and Methods, Sheet controls. For the run <tag> it draws six panels:
  a  q (the position-specific share of the weights over the inner units) at each checkpoint.
  b  the lattice's six-fold orientation and the angle between its direction of propagation and the nearest line of bumps, every
     500 tau, from the stored interior snapshots (phase correlation of snapshots 50 tau apart).
  c  the last interior snapshot.
  d  the lattice-scale part of each cell's time-averaged activity over the last 30,000 tau (minus a Gaussian blur of one
     wavelength), as a fraction of the pattern's s.d.
  e  the learned imprint D(x, 0) = W(x, 0) - W_bar(0) over the inner units, relative to W_bar(0), and (f) its power spectrum.
Inputs: open_learn_<tag>.json (data/records) and open_<tag>.pt and open_<tag>_snaps.npz in OPEN_CACHE (the learned weights and
snapshots written by open_learn.py; they are not in this folder).
Outputs: diag_<tag>.png and diag_<tag>.json in OUT_DIR/diagnostics/ (the saved ones are in data/records/diagnostics/).
Command:
    python experiments/diag_run.py TAG [TAG ...]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, os, json, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import opensheet as O

C = paths.OPEN_CACHE
OUT = os.path.join(paths.OUT_DIR, "diagnostics")
os.makedirs(OUT, exist_ok=True)

for tag in sys.argv[1:]:
    L = json.load(open(paths.rec(f"open_learn_{tag}.json")))
    la = L["args"]
    z = np.load(f"{C}/open_{tag}_snaps.npz")
    S, T = z["snaps"], z["t"]
    rows = []
    for i in range(10, len(T), 10):
        th, coh = O.orientation(S[i].astype(float))
        vs = [O.shift(S[j - 1].astype(float), S[j].astype(float)) for j in range(i - 9, i + 1)]
        v = np.mean(vs, 0) / 50.0
        tr = math.degrees(math.atan2(v[0], v[1]))
        d = (tr - th) % 30.0
        rows.append((float(T[i]), th, coh, tr, float(np.hypot(*v)), min(d, 30 - d)))
    rows = np.array(rows)
    sel = T > T[-1] - 30000
    Sl = S[sel].astype(np.float32)
    ub, sdv = Sl.mean(0), float(Sl.std(0).mean())
    lat = (ub - gaussian_filter(ub, O.LAM, mode="nearest")) / sdv
    blob = torch.load(f"{C}/open_{tag}.pt")
    W = blob["W"]
    Sh = O.Sheet(la["L"], la["M"], device="cpu", shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
    Wi = W[:, Sh.inner, Sh.inner].reshape(O.KW * O.KW, -1)
    Wbar = Wi.mean(1)
    k0 = (O.KW * O.KW) // 2
    D0 = ((W[k0] - Wbar[k0]) / Wbar[k0]).numpy()[Sh.inner, Sh.inner]
    # where is the imprint's power? Its spatial spectrum pooled over all 2,401 offsets d: sum_d |FFT_x[(W(x, d) - W_bar(d)) hann(x)]|^2
    # over the inner units, with shares at smooth scales (|k| lambda < 0.5: a slowly bent or stretched lattice, or the amplitude
    # envelope), the fundamental (0.8-1.2), the sqrt 3 harmonic (1.6-1.9) and the second harmonic (1.9-2.2) (pattern-scale
    # structure that pins). P0 is the same for d = 0 alone (each cell's variance), drawn in panel f.
    n_in = Wi.shape[1]
    side = int(round(math.sqrt(n_in)))
    hw = torch.tensor(O.hann2(side), dtype=torch.float32)
    Dall = (Wi - Wbar[:, None]).reshape(O.KW * O.KW, side, side) * hw
    Ptot = torch.zeros(256, 256)
    for i0 in range(0, Dall.shape[0], 200):
        Ptot += (torch.fft.fft2(Dall[i0:i0 + 200], s=(256, 256)).abs() ** 2).sum(0)
    Ptot = np.fft.fftshift(Ptot.numpy())
    f2 = np.fft.fftshift(np.fft.fftfreq(256))
    gy, gx = np.meshgrid(f2, f2, indexing="ij")
    kr2 = np.hypot(gy, gx) * O.LAM
    shares = {name: round(float(Ptot[(kr2 >= lo) & (kr2 < hi)].sum() / Ptot.sum()), 3) for name, lo, hi in
              (("smooth <0.5", 0, 0.5), ("fundamental 0.8-1.2", 0.8, 1.2), ("sqrt3 1.6-1.9", 1.6, 1.9), ("2 1.9-2.2", 1.9, 2.2))}
    del Dall
    P = np.abs(np.fft.fftshift(np.fft.fft2((D0 - D0.mean()) * O.hann2(D0.shape[0]), s=(512, 512)))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(512))
    # q by region (inner units): within 1.5 wavelengths of the inner square's border vs further in
    Wr = W[:, Sh.inner, Sh.inner]
    n = Wr.shape[-1]
    yy, xx = np.mgrid[0:n, 0:n]
    din = np.minimum.reduce([yy, xx, n - 1 - yy, n - 1 - xx])
    def q_region(mask):
        w = Wr[:, torch.tensor(mask)].reshape(O.KW * O.KW, -1)
        return float((((w - Wbar[:, None]) ** 2).sum() / (w ** 2).sum()).item())
    qr = {"inner border 1.5 wavelengths": round(q_region(din < 1.5 * O.LAM), 5), "inner core": round(q_region(din >= 1.5 * O.LAM), 5)}
    del W, Wi, Wr
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))
    ck = L["checkpoints"]
    axs[0, 0].semilogy([c["t"] for c in ck], [max(c["q"], 1e-7) for c in ck], "o-")
    axs[0, 0].axhline(0.002, color="r", ls="--", lw=0.8); axs[0, 0].set_title(f"{tag}: q (red: pinning tolerance ~0.002)")
    axs[0, 0].set_xlabel("t (tau)")
    ax = axs[0, 1]
    ax.plot(rows[:, 0], rows[:, 1], ".", ms=2, label="orientation (deg, mod 60)")
    ax.plot(rows[:, 0], rows[:, 5], ".", ms=2, label="direction of propagation: angle to nearest line (deg)")
    ax.set_ylim(-31, 31); ax.legend(fontsize=7); ax.set_title("orientation and propagation angle, every 500 tau")
    axs[0, 2].imshow(S[-1].astype(float), cmap="Greys_r"); axs[0, 2].set_title(f"last snapshot (t {T[-1]:.0f})")
    axs[1, 0].imshow(lat, cmap="RdBu_r", vmin=-0.25, vmax=0.25); axs[1, 0].set_title("time-average, lattice-scale / s.d. (last 30k tau)")
    vm = float(np.abs(D0).max())
    axs[1, 1].imshow(D0, cmap="RdBu_r", vmin=-vm, vmax=vm); axs[1, 1].set_title(f"imprint D(x,0)/W_bar(0), max {vm:.3f}")
    axs[1, 2].imshow(np.log10(P / P.max() + 1e-6), extent=[f[0], f[-1], f[-1], f[0]], vmin=-4, vmax=0)
    axs[1, 2].set_xlim(-0.12, 0.12); axs[1, 2].set_ylim(-0.12, 0.12)
    tt = np.linspace(0, 2 * np.pi, 200)
    for rr in (1, math.sqrt(3), 2):
        axs[1, 2].plot(rr * np.cos(tt) / O.LAM, rr * np.sin(tt) / O.LAM, "w:", lw=0.6)
    axs[1, 2].set_title("imprint spectrum (circles: 1, sqrt 3, 2 / lambda)")
    for a_ in (axs[0, 2], axs[1, 0], axs[1, 1]):
        a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(f"{tag}: {la.get('geom', 'square')} {la.get('shape', 'cos')} M {la['M']}, beta {la['beta']}, m {la['m']}, bias {la['tilt']}; final q {L['final_q']:.4g}; "
                 f"imprint shares {shares}; q by region {qr}", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"diag_{tag}.png"), dpi=70)
    plt.close(fig)
    rec = dict(tag=tag, final_q=L["final_q"], imprint_shares=shares, q_region=qr,
               standing_rms=round(float(np.sqrt(np.mean(lat ** 2))), 4),
               orientation_first_last=[round(float(rows[0, 1]), 2), round(float(rows[-1, 1]), 2)],
               travel_angle_median=round(float(np.median(rows[:, 5])), 2), frac_within_3deg=round(float((rows[:, 5] < 3).mean()), 3),
               travel_angle_by_quarter=[round(float(np.median(q_[:, 5])), 2) for q_ in np.array_split(rows, 4)])
    json.dump(rec, open(os.path.join(OUT, f"diag_{tag}.json"), "w"))
    print(json.dumps(rec), flush=True)
