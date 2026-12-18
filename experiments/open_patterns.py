"""open_patterns.py: pattern formation on the open sheet (no periodic boundary), on the CPU (numpy), and the pattern classifier.

Serves Figure 1C (mode `spacing`, record data/records/open_patterns_spacing.json) and Methods, Coupling and Pattern measures. The
function `classify` is the classifier used throughout (it is imported by open_map_gpu.py, open_map_recipe.py, ramp_panel.py and by
the Figure 1 and 3 notebooks). The `map` and `ramp` modes are CPU versions of the modes of open_map_gpu.py of the same names; the paper's
maps and ramps come from open_map_gpu.py.

Sheet: interior L x L units (default 200, about 10 wavelengths) inside a raised-cosine taper of width M (default 20) on every side;
difference-of-Gaussians coupling (sigma_e, sigma_i = 2 sigma_e by default 3 and 6; equal integrated weight; truncated to a square window
of +-4 sigma_i; normalised so that its continuous spectral peak is 1), applied by zero-padded linear convolution; optional adaptation
(m, tau_a 50) and directional bias (displacement of the coupling; the code calls it "tilt"). Units with the taper on output and noise.

Modes
  map       static sheets (no adaptation, no bias): loop gain 1.02, 1.05, 1.1, 1.2, 1.4, 1.6 x response asymmetry 0, 0.15, 0.3, 0.6, 1.2;
            seeds 1 to 10; 1,000 tau (dt 0.1, noise 0.02); classification of the interior, and the seed-1 snapshot of every cell.
  spacing   sigma_i 4, 6, 8 (sigma_e = sigma_i / 2) x beta 0 and 1.2, loop gain 1.1, seed 1; snapshots and wavelengths.
  ramp      loop gain ramped from 0.9 to 1.2 over 600 tau (beta 1.2, 10 seeds); pattern amplitude against loop gain.
Classification (interior, real space and spectrum): none if the s.d. is below 0.1; otherwise the components above the mean plus 0.5 s.d.
are labelled; a hexagonal lattice (class "honeycomb" in the code and the records) has compact blobs (median elongation below 2), bands
have long components (median elongation above 3 or components longer than two wavelengths); other otherwise. Orientation coherence:
|Psi_6| (hexagonal lattice) and |Psi_2| (bands) of the windowed spectrum on the critical ring, 1 for a single orientation.
Inputs: none. Output: open_patterns_<mode>.json in OUT_DIR, and text on standard output.
Command that produced the stored record of Figure 1C:
    python experiments/open_patterns.py spacing
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, json, time, math
import numpy as np
import scipy.fft as sfft
from scipy import ndimage
from concurrent.futures import ProcessPoolExecutor

L, M = 200, 20
N = L + 2 * M


def dog(se=3.0, si=6.0, nfine=512):
    h = int(math.ceil(4 * si))
    x = np.arange(-h, h + 1)
    X, Y = np.meshgrid(x, x, indexing="ij")
    r2 = X ** 2 + Y ** 2
    ge = np.exp(-r2 / (2 * se ** 2)); ge /= ge.sum()
    gi = np.exp(-r2 / (2 * si ** 2)); gi /= gi.sum()
    K = ge - gi
    big = np.zeros((nfine, nfine)); big[:K.shape[0], :K.shape[1]] = K
    F = np.abs(np.fft.fft2(big))
    kf = np.hypot(np.fft.fftfreq(nfine)[:, None], np.fft.fftfreq(nfine)[None, :])
    lam = 1.0 / kf.flat[np.argmax(F)]
    return K / F.max(), float(lam)


def taper(n=N, m=M):
    d = np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5)
    a = np.ones(n); e = d < m; a[e] = 0.5 * (1 - np.cos(np.pi * d[e] / m))
    return np.outer(a, a)


class Conv:
    def __init__(self, K, delta=(0.0, 0.0)):
        kh, kw = K.shape
        self.fs = (sfft.next_fast_len(N + kh - 1, real=True), sfft.next_fast_len(N + kw - 1, real=True))
        kp = np.zeros(self.fs); kp[:kh, :kw] = K
        Kh = sfft.rfft2(np.roll(kp, (-(kh // 2), -(kw // 2)), axis=(0, 1)))
        ky = np.fft.fftfreq(self.fs[0])[:, None]; kx = np.fft.rfftfreq(self.fs[1])[None, :]
        self.K = Kh * np.exp(-2j * np.pi * (ky * delta[0] + kx * delta[1]))

    def __call__(self, u):
        up = np.zeros(self.fs); up[:N, :N] = u
        return sfft.irfft2(sfft.rfft2(up) * self.K, s=self.fs)[:N, :N]


def hann2(n):
    w = np.hanning(n + 2)[1:-1]
    return np.outer(w, w)


def coherence(ui, lam):
    n = ui.shape[0]
    P = np.abs(np.fft.fft2((ui - ui.mean()) * hann2(n), s=(4 * n, 4 * n))) ** 2
    fy = np.fft.fftfreq(4 * n)[:, None]; fx = np.fft.fftfreq(4 * n)[None, :]
    th = np.arctan2(fy, fx); ring = np.abs(np.hypot(fy, fx) - 1 / lam) < 0.25 / lam
    w = P[ring]
    return float(abs(np.sum(w * np.exp(6j * th[ring])) / w.sum())), float(abs(np.sum(w * np.exp(2j * th[ring])) / w.sum()))


def classify(ui, lam):
    sd = float(ui.std())
    if sd < 0.1:
        return "none", dict(sd=round(sd, 3))
    lab, n = ndimage.label(ui > ui.mean() + 0.5 * sd)
    el, ln = [], []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        ys, xs = np.nonzero(lab[sl] == i)
        if len(ys) < 5:
            continue
        cov = np.cov(np.vstack([ys, xs]))
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        el.append(float(np.sqrt(ev[0] / max(ev[1], 1e-9))))
        ln.append(float(4 * np.sqrt(ev[0])))
    el, ln = np.array(el), np.array(ln)
    c6, c2 = coherence(ui, lam)
    med_el = float(np.median(el)) if len(el) else 0.0
    frac_long = float(np.mean(ln > 2 * lam)) if len(ln) else 0.0
    if med_el < 2.0 and frac_long < 0.1:
        cls = "honeycomb"
    elif med_el > 3.0 or frac_long > 0.5:
        cls = "bands"
    else:
        cls = "other"
    return cls, dict(sd=round(sd, 3), n_components=int(len(el)), median_elongation=round(med_el, 2), frac_long=round(frac_long, 3),
                     coherence6=round(c6, 3), coherence2=round(c2, 3))


def simulate(g0, beta, seed, T=1000.0, dt=0.1, noise=0.02, se=3.0, si=6.0, m=0.0, taua=50.0, tilt=0.0, angle=0.0, ramp=None, keep_every=None):
    rng = np.random.default_rng(seed)
    K, lam = dog(se, si)
    th = math.radians(angle)
    conv = Conv(K, (tilt * math.sin(th), tilt * math.cos(th)))
    mask = taper()
    Ja = m / taua
    u = 0.1 * rng.standard_normal((N, N)) * mask; a = np.zeros((N, N)); sq = math.sqrt(dt)
    rec = []
    for s in range(int(round(T / dt))):
        t = s * dt
        g = (ramp[0] + (ramp[1] - ramp[0]) * t / T) if ramp else g0 + Ja
        c = conv(u)
        u = u + dt * (-u + mask * np.tanh(g * c + beta * c * c - Ja * a)) + noise * sq * rng.standard_normal((N, N)) * mask
        if Ja:
            a = a + (dt / taua) * (u - a)
        if keep_every and s % int(round(keep_every / dt)) == 0:
            rec.append((round(t, 2), round(float(g), 4), round(float(u[M:M + L, M:M + L].std()), 4)))
    return u, lam, rec


def one_map(job):
    g, beta, seed = job
    t0 = time.time()
    u, lam, _ = simulate(g, beta, seed)
    ui = u[M:M + L, M:M + L]
    cls, info = classify(ui, lam)
    return dict(g=g, beta=beta, seed=seed, cls=cls, info=info, secs=round(time.time() - t0, 1),
                snap=ui.astype(np.float16).tolist() if seed == 1 else None)


def one_spacing(job):
    si, beta = job
    u, lam, _ = simulate(1.10, beta, 1, si=si, se=si / 2)
    ui = u[M:M + L, M:M + L]
    cls, info = classify(ui, lam)
    return dict(si=si, beta=beta, lam=round(lam, 2), cls=cls, info=info, snap=ui.astype(np.float16).tolist())


def one_ramp(seed):
    u, lam, rec = simulate(None, 1.2, seed, T=600.0, ramp=(0.9, 1.2), keep_every=1.0)
    ui = u[M:M + L, M:M + L]
    cls, info = classify(ui, lam)
    return dict(seed=seed, cls=cls, info=info, trace=rec)


if __name__ == "__main__":
    mode = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if mode == "map":
        jobs = [(g, b, s) for b in (0.0, 0.15, 0.3, 0.6, 1.2) for g in (1.02, 1.05, 1.1, 1.2, 1.4, 1.6) for s in range(1, 11)]
        fn = one_map
    elif mode == "spacing":
        jobs = [(si, b) for si in (4.0, 6.0, 8.0) for b in (0.0, 1.2)]
        fn = one_spacing
    else:
        jobs = list(range(1, 11))
        fn = one_ramp
    out = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(fn, jobs):
            out.append(r)
            print({k: v for k, v in r.items() if k not in ("snap", "trace")}, flush=True)
    json.dump(out, open(paths.out(f"open_patterns_{mode}.json"), "w"))
    print(f"done {len(out)} in {(time.time() - t0) / 60:.1f} min", flush=True)
