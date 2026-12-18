"""q2s_triad.py: phase locking between the two rings of a (quasi)pattern. For each ring-2 spectral peak K (strong, on ring 2) find the pairs of ring-1
peaks (k_a, k_b) with k_a + k_b = K (within tol); the triad phase Psi = arg B(K) - arg A(k_a) - arg A(k_b) is independent of the pattern's position when the
sum rule is exact. Psi = 0 is the phase the quadratic term (beta > 0) locks (as in the 'q12' start), Psi = pi the opposite sign.
Returns the coherence |<exp(i Psi)>| over the triads found, the mean phase (deg) and the number of triads."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import numpy as np
import q2s_analysis as A


def _peaks(P, f, k0, rel, nmax, sep_k):
    """strongest well-separated local maxima of the power P on the annulus |k - k0| < rel k0 (full plane, so +/- k both appear)."""
    ky, kx = f[:, None] * np.ones((1, len(f))), np.ones((len(f), 1)) * f[None, :]
    kr = np.hypot(ky, kx)
    m = np.abs(kr - k0) < rel * k0
    idx = np.where(m.ravel())[0]
    Pr = P.ravel()[idx]
    out = []
    for i in np.argsort(-Pr):
        kk = np.array([ky.ravel()[idx[i]], kx.ravel()[idx[i]]])
        if all(np.hypot(*(kk - q[0])) >= sep_k for q in out):
            out.append((kk, Pr[i], idx[i]))
        if len(out) >= nmax:
            break
    return out


def triad_phase(x, pad=8, frac=0.25, tol=0.012):
    n = x.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    X = np.fft.fft2((x - x.mean()) * w, s=(pad * n, pad * n))
    # put the origin of the coordinates at the window centre: multiply by the phase of a half-window translation
    f = np.fft.fftfreq(pad * n)
    ky, kx = f[:, None], f[None, :]
    c = (n - 1) / 2.0
    X = X * np.exp(2j * np.pi * (ky * c + kx * c))
    P = np.abs(X) ** 2
    p1 = _peaks(P, f, A.K1, 0.3, 24, 0.012)
    p2 = _peaks(P, f, A.K2, 0.2, 24, 0.012)
    if not p1 or not p2:
        return dict(coh=None, phase=None, n=0)
    top1, top2 = p1[0][1], p2[0][1]
    s1 = [q for q in p1 if q[1] >= frac * top1]
    s2 = [q for q in p2 if q[1] >= frac * top2]
    amp = lambda ii: X.ravel()[ii]
    psis = []
    for K, _, iK in s2:
        for i, (ka, _, ia) in enumerate(s1):
            for (kb, _, ib) in s1[i:]:
                if np.hypot(*(ka + kb - K)) < tol:
                    psis.append(np.angle(amp(iK) / (amp(ia) * amp(ib)) * np.abs(amp(ia) * amp(ib)) / np.abs(amp(iK))))
    if not psis:
        return dict(coh=None, phase=None, n=0, n1=len(s1), n2=len(s2))
    z = np.exp(1j * np.array(psis))
    return dict(coh=round(float(abs(z.mean())), 3), phase=round(float(np.degrees(np.angle(z.mean()))), 1), n=len(psis), n1=len(s1), n2=len(s2))


if __name__ == "__main__":
    import json
    for kind in ("q12", "q12c"):
        print(kind, triad_phase(A.ideal(140, kind)))
    # a pattern with the opposite sign: phase of ring 2 shifted by pi
    import math
    n = 140
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    th0 = 7.0
    ph = np.zeros(6)
    u = sum((0.4 / 6 / math.sqrt(2)) * np.cos(2 * np.pi * A.K1 * (xx * math.cos(math.radians(th0 + 30 * j)) + yy * math.sin(math.radians(th0 + 30 * j))) + ph[j]) for j in range(6))
    psi = [ph[j] + ph[j + 1] for j in range(5)] + [ph[5] - ph[0]]
    u2 = sum((0.4 / 6 / math.sqrt(2)) * np.cos(2 * np.pi * A.K2 * (xx * math.cos(math.radians(th0 + 15 + 30 * j)) + yy * math.sin(math.radians(th0 + 15 + 30 * j))) + psi[j] + math.pi) for j in range(6))
    print("q12 with ring-2 phase + pi", triad_phase(u + u2))


# ------------------------------------------------------------------------------------------------ rank of the strong spectral peaks (both rings)
def _combos(n):
    import itertools
    return [] if n == 0 else [c for c in itertools.product((-2, -1, 0, 1, 2), repeat=n) if any(c)]


def global_rank(x, frac=0.1, max_peaks=24, tol=0.12 / A.LAM, pad=4):
    """Number of linearly independent (over small integers) wavevectors among the strong peaks of the whole-interior spectrum on rings 1 and 2, as the
    paper's open_basin.rank_of but over both rings: peaks (+- k counted once) with power at least `frac` of the strongest are taken in order of power and a
    peak is 'new' if it is not a combination, with coefficients in -2..2, of the basis so far (to within `tol`). 1 for bands, 2 for a hexagonal lattice with its
    harmonics, 4 for a twelvefold quasipattern; a mosaic counts every grain, so read with the window counts."""
    n = x.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    P = np.abs(np.fft.fft2((x - x.mean()) * w, s=(pad * n, pad * n))) ** 2
    f = np.fft.fftfreq(pad * n)
    ky, kx = f[:, None] * np.ones((1, pad * n)), np.ones((pad * n, 1)) * f[None, :]
    kr = np.hypot(ky, kx)
    half = (ky > 0) | ((ky == 0) & (kx > 0))
    m = (((np.abs(kr - A.K1) < 0.3 * A.K1) | (np.abs(kr - A.K2) < 0.2 * A.K2)) & half)
    idx = np.where(m.ravel())[0]
    Pr = P.ravel()[idx]
    peaks = []
    for i in np.argsort(-Pr):
        k = np.array([ky.ravel()[idx[i]], kx.ravel()[idx[i]]])
        if all(min(np.hypot(*(k - q)), np.hypot(*(k + q))) >= 0.35 * A.K1 for q, _ in peaks):
            peaks.append((k, float(Pr[i])))
        if len(peaks) >= max_peaks:
            break
    p0 = peaks[0][1]
    strong = [k for k, pw in peaks if pw > frac * p0]
    basis = []
    for k in strong:
        if len(basis) >= 6:                         # cap: a mosaic of many grains; 6 means 6 or more
            break
        dep = False
        for comb in _combos(len(basis)):
            if np.linalg.norm(k - sum(c * b for c, b in zip(comb, basis))) < tol:
                dep = True
                break
        if not dep:
            basis.append(k)
    return len(basis), len(strong)


