"""Push test as reported: speed of the pattern of a learned connectivity under a displaced input (Table S1; Figures S3, S5).

Push test as reported in the paper: speed of the pattern of one learned connectivity when the presynaptic activity is displaced
(Methods, Push test; Table S1; Figures S3 and S5). This script supersedes the older push measure in `experiments/open_test.py` and
`analysis/s20_analysis.py`, and the paper uses its speeds.

The script is normalised as `open_test.py` (loop gain 1.10, the run's beta, no adaptation or bias). It makes 16 settled starts (seed
4242; W and its translation average W_bar settled separately) and pushes each for the stated time in four directions (0, 45, 90 and 135
degrees; start i uses direction i mod 4). The speed over 100 tau to the end is read three ways: M2, the unwhitened cross-correlation of
snapshots 10 tau apart (lattices); M3, the unwrapped phase by demodulation (the measure reported); and M4, tracking of a bump or a
crest. M1 (the older whitened phase correlation of `opensheet.shift`) is not computed here and is printed as zero. The summary prints
the ratio of the median speed with W to that with W_bar for each measure.

Inputs: the learned weights `open_<tag>.pt` in OPEN_CACHE (not in this repository). Outputs, in the output folder:
`push_remeasure_<tag>_<deltas>.json` (speeds per start and measure), `kymo_<tag>_<deltas>.npz` (kymographs along the push direction)
and `settled_<tag>_<W>_seed4242.npy` (the settled starts, reused if present).
Command (from the repository root; the arguments are the push strengths, the push durations in tau, the output folder and, optionally,
which connectivities to test):
    python analysis/push_remeasure.py <open_TAG.pt> 0,0.05,0.1,0.2,0.4 300,300,300,300,300 <outdir> [Wbar,W]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, os, math, time, json
import numpy as np, torch
import opensheet as O
pt = sys.argv[1]; deltas = [float(x) for x in sys.argv[2].split(",")]; Ts = [float(x) for x in sys.argv[3].split(",")]; out = sys.argv[4]
whichs = sys.argv[5].split(",") if len(sys.argv) > 5 else ["Wbar", "W"]
os.makedirs(out, exist_ok=True)
SEED = 4242; n = 16
t0 = time.time()
blob = torch.load(pt, map_location="cpu", weights_only=True); la = blob["args"]; beta = la["beta"]; tag = la.get("tag", os.path.basename(pt))
S = O.Sheet(la["L"], la["M"], 0.0, 0.0, shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
N, dev, taper = S.N, O.DEV, S.taper
W = blob["W"].to(dev); del blob
Wi = W[:, S.inner, S.inner].reshape(O.KW * O.KW, -1)
Wbar = Wi.mean(1).reshape(O.KW, O.KW).cpu().numpy().astype(np.float64)
q = float((((Wi - Wi.mean(1, keepdim=True)) ** 2).sum() / (Wi ** 2).sum()).item()); del Wi
Wbar = 0.5 * (Wbar + Wbar[::-1, ::-1]); big = np.zeros((512, 512)); big[:O.KW, :O.KW] = Wbar
peak = float(np.abs(np.fft.fft2(big)).max()); W.mul_(1.0 / peak); Kbar = O.conv_kernel(S, Wbar / peak)
g, dt = 1.10, 0.2
print(f"{tag}: beta {beta}, q {q:.4e}, N {N}, interior {S.interior}, loaded {time.time()-t0:.0f} s, device {dev}", flush=True)
def drive(U, which):
    return O.apply_local(W, U) if which == "W" else O.conv_with(S, Kbar, U)
dirs = np.array([0.0, 45.0, 90.0, 135.0])[np.arange(n) % 4]
def shifted(U, delta):
    outU = torch.empty_like(U)
    for d_ in (0.0, 45.0, 90.0, 135.0):
        idx = np.where(dirs == d_)[0]
        outU[idx] = O.shift_bilinear(U[idx], delta * math.sin(math.radians(d_)), delta * math.cos(math.radians(d_)))
    return outU
m = S.interior.stop - S.interior.start
w2 = np.outer(np.hanning(m + 2)[1:-1], np.hanning(m + 2)[1:-1]); yy, xx = np.mgrid[0:m, 0:m]
def demod(x, k):
    return np.angle(np.sum((x - x.mean()) * w2 * np.exp(-2j * np.pi * (k[0] * yy + k[1] * xx))))
def xc_unwhitened(a, b, win=9):
    A = np.fft.fft2((a - a.mean()) * w2); B = np.fft.fft2((b - b.mean()) * w2)
    r = np.real(np.fft.ifft2(B * np.conj(A)))
    sub = np.array([[r[dy % m, dx % m] for dx in range(-win, win + 1)] for dy in range(-win, win + 1)])
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape); iy -= win; ix -= win
    def par(c, mm, p):
        den = mm - 2 * c + p
        return 0.0 if den == 0 else 0.5 * (mm - p) / den
    c = r[iy % m, ix % m]
    return np.array([iy + par(c, r[(iy - 1) % m, ix % m], r[(iy + 1) % m, ix % m]), ix + par(c, r[iy % m, (ix - 1) % m], r[iy % m, (ix + 1) % m])])
def bump_near(x, p, rad=6):
    """centroid of the activity bump (local max region) nearest to point p within rad units"""
    y0, x0 = int(round(p[0])), int(round(p[1]))
    ys = slice(max(0, y0 - rad), min(m, y0 + rad + 1)); xs = slice(max(0, x0 - rad), min(m, x0 + rad + 1))
    sub = x[ys, xs]; iy, ix = np.unravel_index(np.argmax(sub), sub.shape); cy, cx = ys.start + iy, xs.start + ix
    ys2 = slice(max(0, cy - 4), min(m, cy + 5)); xs2 = slice(max(0, cx - 4), min(m, cx + 5))
    s2 = np.clip(x[ys2, xs2] - 0.5 * x[cy, cx], 0, None); gy, gx = np.mgrid[ys2, xs2]
    return np.array([(s2 * gy).sum() / s2.sum(), (s2 * gx).sum() / s2.sum()])
def crest_along(x, kh, s_prev):
    """position (signed distance along unit vector kh from the interior centre) of the stripe crest nearest s_prev, on the line through the centre"""
    ss = np.arange(-40, 40.001, 0.25); c0 = (m - 1) / 2.0
    py, px = c0 + ss * kh[0], c0 + ss * kh[1]
    y0 = np.floor(py).astype(int); x0 = np.floor(px).astype(int); fy_, fx_ = py - y0, px - x0
    v = (1 - fy_) * (1 - fx_) * x[y0, x0] + fy_ * (1 - fx_) * x[y0 + 1, x0] + (1 - fy_) * fx_ * x[y0, x0 + 1] + fy_ * fx_ * x[y0 + 1, x0 + 1]
    j0 = int(np.argmin(np.abs(ss - s_prev))); lo, hi = max(1, j0 - 20), min(len(ss) - 1, j0 + 21)      # search within +-5 units
    j = lo + int(np.argmax(v[lo:hi]))
    den = v[j - 1] - 2 * v[j] + v[j + 1]; off = 0.0 if den == 0 else 0.5 * (v[j - 1] - v[j + 1]) / den
    return ss[j] + 0.25 * off, v
results = dict(tag=tag, q=q, beta=beta, seed=SEED, n=n, dirs=dirs.tolist(), runs=[])
kymos = {}
for which in whichs:
    cache = os.path.join(out, f"settled_{tag}_{which}_seed{SEED}.npy")
    if os.path.exists(cache):
        U0 = torch.tensor(np.load(cache), device=dev)
    else:
        torch.manual_seed(SEED + (0 if which == "W" else 1))
        U0 = 0.1 * torch.randn(n, N, N, device=dev) * taper
        for s in range(int(round(120 / dt))):
            c = drive(U0, which); U0 = U0 + dt * (-U0 + taper * torch.tanh(g * c + beta * c * c))
            if s * dt < 60: U0 = U0 + 0.01 * math.sqrt(dt / 0.1) * torch.randn(n, N, N, device=dev) * taper
        np.save(cache, U0.cpu().numpy())
    X0 = U0[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    cls = [O.pattern_class(x)[0] for x in X0]
    ks_all = [[k for k, _ in O.spectrum_peaks(x, 3)] for x in X0]
    print(f"  {which}: settled classes { {c: cls.count(c) for c in sorted(set(cls))} } ({time.time()-t0:.0f} s)", flush=True)
    for delta, T in zip(deltas, Ts):
        U = U0.clone(); frames = [X0]; ts = [0.0]
        for s in range(int(round(T / dt))):
            c = drive(shifted(U, delta), which); U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c)); t = (s + 1) * dt
            if abs(t / 5 - round(t / 5)) < 1e-6:
                frames.append(U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)); ts.append(t)
        ts = np.array(ts); Fm = np.stack(frames, 1)                         # (n, frames, m, m)
        i100 = int(np.argmin(np.abs(ts - 100.0))); dur = ts[-1] - ts[i100]
        v1 = np.zeros(n); v2 = np.zeros(n); v3 = np.zeros(n); v4 = np.zeros(n); vexp = np.zeros(n); cv = np.zeros(n); ang3 = np.zeros(n); along = np.zeros(n)
        for i in range(n):
            push = np.array([math.sin(math.radians(dirs[i])), math.cos(math.radians(dirs[i]))])
            idx20 = [j for j in range(i100, len(ts)) if abs(ts[j] / 20 - round(ts[j] / 20)) < 1e-6]
            v1[i] = 0.0   # the older whitened measure is not computed here
            ks = ks_all[i]
            if beta > 0:
                idx10 = [j for j in range(i100, len(ts)) if abs(ts[j] / 10 - round(ts[j] / 10)) < 1e-6]
                d2 = np.zeros(2)
                for a_, b_ in zip(idx10[:-1], idx10[1:]): d2 += xc_unwhitened(Fm[i, a_], Fm[i, b_])
                v2[i] = np.hypot(*d2) / (ts[idx10[-1]] - ts[idx10[0]])
                ph = np.unwrap(np.array([[demod(Fm[i, j], k) for k in ks[:2]] for j in range(i100, len(ts))]), axis=0)
                d3 = np.linalg.solve(2 * np.pi * np.array(ks[:2]), -(ph[-1] - ph[0])); v3[i] = np.hypot(*d3) / dur; vexp[i] = delta; along[i] = float(d3 @ push) / dur
                ang3[i] = np.degrees(np.arccos(np.clip(d3 @ push / (np.hypot(*d3) + 1e-12), -1, 1)))
                inst = np.hypot(*np.linalg.solve(2 * np.pi * np.array(ks[:2]), -np.diff(ph, axis=0).T)) / 5.0
                cv[i] = np.std(inst) / (np.mean(inst) + 1e-12)
                p = bump_near(Fm[i, i100], np.array([(m - 1) / 2.0, (m - 1) / 2.0]), rad=12); tot = np.zeros(2)
                for j in range(i100 + 1, len(ts)):
                    pn = bump_near(Fm[i, j], p, rad=4); tot += pn - p; p = pn
                    if np.abs(p - (m - 1) / 2.0).max() > 30:                 # re-seed on the bump nearest the centre
                        p = bump_near(Fm[i, j], np.array([(m - 1) / 2.0, (m - 1) / 2.0]), rad=12)
                v4[i] = np.hypot(*tot) / dur
            else:
                k1 = ks[0]; kh = k1 / np.linalg.norm(k1)
                ph = np.unwrap(np.array([demod(Fm[i, j], k1) for j in range(i100, len(ts))]))
                v3[i] = abs(ph[-1] - ph[0]) / (2 * np.pi * np.linalg.norm(k1)) / dur; vexp[i] = delta * abs(push @ kh); along[i] = float(-(ph[-1] - ph[0]) / (2 * np.pi * np.linalg.norm(k1)) * (kh @ push)) / dur
                inst = np.abs(np.diff(ph)) / (2 * np.pi * np.linalg.norm(k1)) / 5.0; cv[i] = np.std(inst) / (np.mean(inst) + 1e-12)
                s_, _ = crest_along(Fm[i, i100], kh, 0.0); tot = 0.0
                for j in range(i100 + 1, len(ts)):
                    sn, _ = crest_along(Fm[i, j], kh, s_); tot += sn - s_; s_ = sn
                    if abs(s_) > 25: s_, _ = crest_along(Fm[i, j], kh, 0.0)
                v4[i] = abs(tot) / dur
            if i < 4:                                                        # kymograph along the push direction through the centre, start i
                ss = np.arange(-60, 60.001, 0.5); c0 = (m - 1) / 2.0; py, px = c0 + ss * push[0], c0 + ss * push[1]
                y0 = np.floor(py).astype(int); x0 = np.floor(px).astype(int); fy_, fx_ = py - y0, px - x0
                kymos[f"{which}_d{delta:g}_s{i}"] = np.array([(1 - fy_) * (1 - fx_) * f_[y0, x0] + fy_ * (1 - fx_) * f_[y0 + 1, x0] + (1 - fy_) * fx_ * f_[y0, x0 + 1] + fy_ * fx_ * f_[y0 + 1, x0 + 1] for f_ in Fm[i]]).astype(np.float32)
        rec = dict(which=which, delta=delta, T=T, v_paper=v1.tolist(), v_xcorr=v2.tolist(), v_phase=v3.tolist(), v_track=v4.tolist(), v_expect=vexp.tolist(), v_along=along.tolist(), cv=cv.tolist(), angle=ang3.tolist())
        results["runs"].append(rec)
        f = lambda v: f"median {np.median(v):.4f} [{v.min():.4f}, {v.max():.4f}]"
        print(f"  {which} push {delta} (T {T:.0f}): free-motion expectation median {np.median(vexp):.4f}", flush=True)
        print(f"      M1 whitened phase correlation (not computed here)   {f(v1)}")
        if beta > 0: print(f"      M2 unwhitened xcorr        {f(v2)}")
        print(f"      M3 unwrapped phase         {f(v3)}   per-start ratio to expectation: median {np.median(v3/np.maximum(vexp,1e-9)):.3f}, min {np.min(v3/np.maximum(vexp,1e-9)):.3f}; starts below 10%: {int(np.sum(v3 < 0.1*vexp))}/{n}; below 50%: {int(np.sum(v3 < 0.5*vexp))}/{n}; CV of 5-tau speed median {np.median(cv):.2f}" + (f"; angle to push median {np.median(ang3):.1f} deg" if beta > 0 else ""))
        print(f"      M4 bump/crest tracking     {f(v4)}   ({time.time()-t0:.0f} s)", flush=True)
results['classes_settled']=None
json.dump(results, open(os.path.join(out, f"push_remeasure_{tag}_{'_'.join(str(d) for d in deltas)}.json"), "w"))
np.savez_compressed(os.path.join(out, f"kymo_{tag}_{'_'.join(str(d) for d in deltas)}.npz"), **kymos)
runs = {(r["which"], r["delta"]): r for r in results["runs"]}
for delta in deltas:
    if ("W", delta) in runs and ("Wbar", delta) in runs:
        a_, b_ = runs[("W", delta)], runs[("Wbar", delta)]
        print(f"  push {delta}: ratio of medians W/Wbar: whitened measure (not computed) {np.median(a_['v_paper'])/max(np.median(b_['v_paper']),1e-9):.3f}; unwhitened xcorr {np.median(a_['v_xcorr'])/max(np.median(b_['v_xcorr']),1e-9):.3f}; phase {np.median(a_['v_phase'])/max(np.median(b_['v_phase']),1e-9):.3f}; tracking {np.median(a_['v_track'])/max(np.median(b_['v_track']),1e-9):.3f}")
print(f"done in {time.time()-t0:.0f} s")
