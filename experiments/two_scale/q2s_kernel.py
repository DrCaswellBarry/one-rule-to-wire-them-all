"""q2s_kernel.py: the couplings of the two-length-scale test of the quasipattern ceiling.

Serves Figure S8F to S8L and Methods, Two length scales. The paper's coupling is the 49 x 49 truncated difference of Gaussians
(sigma_e 3, sigma_i 6; zero sum), scaled so that the peak of its continuous Fourier transform is 1 (loop gain g multiplies it). The
Fourier transform has a single broad maximum at k1 = 1/19.6.

Quasipatterns are stabilised in Swift-Hohenberg type models by two competing length scales whose critical wavenumbers are in the ratio
q = 2 cos(15 deg) = 1.9319 (Lifshitz and Petrich 1997): two unit wavevectors 30 deg apart sum to a wavevector of length q at 15 deg from
each. Here the coupling must have two equal maxima of its Fourier transform at k1 = 1/19.6 and k2 = q k1, with a dip between them. A
plain sum of two differences of Gaussians does not give a dip (a difference of Gaussians with sigma_i / sigma_e = 2 has a relative
bandwidth of about 1, so two of them a factor 1.93 apart merge into one broad plateau; shown by dog_sum_report). The coupling used is
therefore a sum of two narrow-band 'ring' kernels, each a Gaussian-in-k bump of the radial Fourier transform
        Khat(k) = h1 exp(-(k - k1)^2 / 2 w1^2) + h2 exp(-(k - k2)^2 / 2 w2^2)        (made radial, inverse-transformed to the unit grid),
truncated to a (2R + 1) x (2R + 1) window, the sum set to exactly zero (as for the paper's difference of Gaussians), and scaled so that
the larger of the two maxima of the continuous transform of the truncated kernel (zero-padded to 1024 x 1024) is 1. The ratio h2 / h1
is adjusted so that the two maxima of the truncated kernel's transform are equal (or in a set ratio, `ratio`).
Inputs: none. Outputs: none of its own when imported; run as a script it prints the report of the literal sum of two differences of
Gaussians and of the ring kernels for w of 0.010 to 0.016 (the paper used w = 0.012, ratio 1, R = 48).
Command: python experiments/two_scale/q2s_kernel.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import math
import numpy as np

LAM = 19.6
K1 = 1.0 / LAM
QRATIO = 2.0 * math.cos(math.radians(15.0))          # 1.93185
K2 = QRATIO * K1


def _centred_ft(K, nfine=1024):
    """Real Fourier transform of an odd-sized, symmetric kernel, zero-padded to nfine x nfine, kernel centre at the origin."""
    kh, kw = K.shape
    big = np.zeros((nfine, nfine))
    big[:kh, :kw] = K
    big = np.roll(big, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(big).real


def radial_profile(K, nfine=1024):
    """Radial profile of the truncated kernel's continuous Fourier transform: bin centres k (cycles per unit), mean, min and max
    over angle in each bin of width 1 / nfine."""
    F = _centred_ft(K, nfine)
    f = np.fft.fftfreq(nfine)
    kr = np.hypot(f[:, None], f[None, :])
    b = np.rint(kr * nfine).astype(int)
    nb = nfine // 2
    mean = np.zeros(nb); mn = np.zeros(nb); mx = np.zeros(nb)
    for i in range(nb):
        v = F[b == i]
        mean[i], mn[i], mx[i] = v.mean(), v.min(), v.max()
    return np.arange(nb) / nfine, mean, mn, mx


def peaks_and_dip(k, prof, kmin=0.02):
    """Positions and heights of the local maxima of a radial profile (parabolic refinement), and the minimum between the first two."""
    idx = [i for i in range(2, len(k) - 2) if k[i] >= kmin and prof[i] > prof[i - 1] and prof[i] >= prof[i + 1] and prof[i] > 0.05 * prof.max()]
    pk = []
    for i in idx:
        den = prof[i - 1] - 2 * prof[i] + prof[i + 1]
        d = 0.0 if den == 0 else 0.5 * (prof[i - 1] - prof[i + 1]) / den
        pk.append((float(k[i] + d * (k[1] - k[0])), float(prof[i] - 0.25 * (prof[i - 1] - prof[i + 1]) * d)))
    dip = None
    if len(pk) >= 2:
        sel = (k > pk[0][0]) & (k < pk[1][0])
        j = np.argmin(prof[sel])
        dip = (float(k[sel][j]), float(prof[sel][j]))
    return pk, dip


def ring_kernel(w1=0.012, w2=0.012, ratio=1.0, R=48, P=2048, k1=K1, k2=K2, zero_sum=True, verbose=False):
    """Sum of two ring (Gaussian-in-k) kernels on a (2R+1)^2 window; the continuous transform of the truncated kernel has its maxima at
    k1 and k2 (the Gaussian centres are corrected for the shift caused by the overlapping tails and by truncation) with heights 1 and
    `ratio` (ratio = 1: equal maxima); the larger maximum is scaled to 1. Returns (kernel (2R+1, 2R+1), info)."""
    f = np.fft.fftfreq(P)
    kr = np.hypot(f[:, None], f[None, :])

    def build(c1, c2, h2_):
        T = np.exp(-(kr - c1) ** 2 / (2 * w1 ** 2)) + h2_ * np.exp(-(kr - c2) ** 2 / (2 * w2 ** 2))
        Kfull = np.fft.fftshift(np.fft.ifft2(T).real)
        c = P // 2
        K = Kfull[c - R:c + R + 1, c - R:c + R + 1].copy()
        if zero_sum:
            K[R, R] -= K.sum()
        return K

    def measure(K):
        kk, mean, _, _ = radial_profile(K)
        pk, dip = peaks_and_dip(kk, mean)
        a = min(pk, key=lambda p: abs(p[0] - k1)); b = min(pk, key=lambda p: abs(p[0] - k2))
        return a, b

    c1, c2, h2_ = k1, k2, float(ratio)
    for it in range(10):
        K = build(c1, c2, h2_)
        a, b = measure(K)
        e1, e2, er = k1 - a[0], k2 - b[0], b[1] / a[1] - ratio
        if verbose:
            print(f"  iter {it}: centres {c1:.5f} {c2:.5f}  peaks at {a[0]:.5f} {b[0]:.5f}  heights {a[1]:.4f} {b[1]:.4f}")
        if abs(e1) < 2e-5 and abs(e2) < 2e-5 and abs(er) < 1e-3:
            break
        c1 += e1; c2 += e2
        h2_ *= ratio / (b[1] / a[1])
    K = build(c1, c2, h2_)
    a, b = measure(K)
    return K / max(a[1], b[1]), dict(w1=w1, w2=w2, ratio=ratio, R=R, centre1=round(c1, 5), centre2=round(c2, 5), h2=round(h2_, 5))


def describe(K, label=""):
    kk, mean, mn, mx = radial_profile(K)
    pk, dip = peaks_and_dip(kk, mean)
    out = dict(label=label, size=K.shape[0], peaks=[(round(p[0], 5), round(p[1], 4)) for p in pk],
               wavelengths=[round(1 / p[0], 2) for p in pk], dip=None if dip is None else (round(dip[0], 5), round(dip[1], 4)),
               ratio_k=None if len(pk) < 2 else round(pk[1][0] / pk[0][0], 4), dc=float(K.sum()),
               angular_spread_at_peaks=[round(float(mx[np.argmin(abs(kk - p[0]))] - mn[np.argmin(abs(kk - p[0]))]), 4) for p in pk])
    return out


def dog_unit(se, si, n=49):
    x = np.arange(n) - n // 2
    Xg, Yg = np.meshgrid(x, x, indexing="ij")
    r2 = Xg ** 2 + Yg ** 2
    ge = np.exp(-r2 / (2 * se ** 2)); ge /= ge.sum()
    gi = np.exp(-r2 / (2 * si ** 2)); gi /= gi.sum()
    return ge - gi


def dog_sum_report(verbose=True):
    """The literal 'sum of two difference-of-Gaussians kernels': DoG(3, 6) (peak at k1) plus gamma DoG(3 / q, 6 / q) (peak at q k1),
    gamma set so the two maxima are equal; report peaks, heights and the minimum between (for several sigma_i / sigma_e)."""
    rows = []
    for r in (2.0, 1.5, 1.25, 1.1):
        # sigma_e chosen so that the DoG's peak is at k1 for this ratio r = si / se: k_c^2 = ln(r^2) / (2 pi^2 se^2 (r^2 - 1))
        se1 = math.sqrt(math.log(r * r) / (2 * math.pi ** 2 * (r * r - 1))) / K1
        n = 97
        Ka = dog_unit(se1, r * se1, n); Kb = dog_unit(se1 / QRATIO, r * se1 / QRATIO, n)
        best = None
        for gam in np.linspace(0.3, 3.0, 55):
            K = Ka + gam * Kb
            kk, mean, _, _ = radial_profile(K)
            pk, dip = peaks_and_dip(kk, mean)
            if best is None or len(pk) < 2:
                # single maximum: record the heights at k1 and k2 only
                pass
            i1, i2 = int(round(K1 * 1024)), int(round(K2 * 1024))
            h1, h2 = mean[i1], mean[i2]
            if best is None or abs(h1 - h2) < best[0]:
                best = (abs(h1 - h2), gam, K, pk, dip, h1, h2)
        _, gam, K, pk, dip, h1, h2 = best
        kk, mean, _, _ = radial_profile(K)
        sel = (kk > K1) & (kk < K2)
        rows.append(dict(si_over_se=r, gamma=round(float(gam), 3), n_maxima=len(pk), maxima=[(round(p[0], 4), round(p[1] / mean.max(), 3)) for p in pk],
                         height_at_k1=round(float(h1 / mean.max()), 3), height_at_k2=round(float(h2 / mean.max()), 3),
                         min_between_over_max=round(float(mean[sel].min() / mean.max()), 3), max_between_over_max=round(float(mean[sel].max() / mean.max()), 3)))
        if verbose:
            print(rows[-1])
    return rows


if __name__ == "__main__":
    import json, sys
    out = {}
    print("literal sum of two DoGs (no dip expected):")
    out["dog_sum"] = dog_sum_report()
    for w in (0.010, 0.012, 0.014, 0.016):
        K, info = ring_kernel(w, w, 1.0, R=48, verbose=False)
        d = describe(K, f"ring w={w}")
        print(d, info)
