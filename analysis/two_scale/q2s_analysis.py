"""Wave counts per window on two rings, for patterns with one or two length scales (Figure S8F to S8L).

Wave counts per window for patterns that may have one or two length scales (Figure S8F to S8L; Methods, Two length scales). Numpy only.

The measure of `pattern_complexity_local.py`: tile the final interior with 64 x 64 windows at a stride of 19 units; in each window
(Hann-windowed, zero-padded to 256) take the spectrum on the ring of the critical wavenumber, find peaks by non-maximum suppression (at
least 30 degrees apart over a half-plane), and count a peak as a wave if its power is at least 0.3 of the strongest. Windows with little
pattern (standard deviation below 0.05) are skipped. Here the same count is made on two rings, ring 1 (k1 = 1/19.6, +-30%: the ring of
`pattern_complexity_local.py`) and ring 2 (k2 = 1.932 k1, +-20%), and each ring's count is set to 0 when that ring's strongest peak has
less than 10% of the power of the stronger ring's strongest peak (so that an absent ring is not counted from noise). The count on the
dominant ring (the ring with the stronger peak) is n_dom. `n1_raw` is the count of `pattern_complexity_local.py`, ungated.

Per final state the share of windows with 0, 1, 2, 3 and 4 or more waves is reported for ring 1, ring 2 and the dominant ring, and the
share of windows in which both rings are present (the weaker ring's strongest peak at least 10% of the stronger's). The module is
imported by `experiments/two_scale/q2s_run.py`. Run as a command it checks itself on ideal patterns (bands, lattices and 12-fold
patterns of ring 1 and ring 2, and of both rings) and writes `ideal_selftest.json` to OUT_DIR.
Command (from the repository root):
    python analysis/two_scale/q2s_analysis.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402  (repository paths)
import math
import numpy as np

LAM = 19.6
K1 = 1.0 / LAM
QRATIO = 2.0 * math.cos(math.radians(15.0))
K2 = QRATIO * K1
WIN, STRIDE, PAD, FRAC, SEP, GATE, SD_MIN = 64, 19, 256, 0.3, 30.0, 0.1, 0.05
RELW = {1: 0.3, 2: 0.2}

_f = np.fft.fftfreq(PAD)
_KY, _KX = np.meshgrid(_f, _f, indexing="ij")
_KR = np.hypot(_KY, _KX)
_HALF = (_KY > 0) | ((_KY == 0) & (_KX > 0))
_HW = np.outer(np.hanning(WIN), np.hanning(WIN))


def _ring(k0, rel):
    m = (np.abs(_KR - k0) < rel * k0) & _HALF
    idx = np.where(m.ravel())[0]
    ang = np.degrees(np.arctan2(_KY.ravel()[idx], _KX.ravel()[idx])) % 180.0
    return idx, ang


_R1 = _ring(K1, RELW[1])
_R2 = _ring(K2, RELW[2])


def _count(P, ring):
    idx, ang = ring
    Pr = P[idx]
    peaks = []
    for i in np.argsort(-Pr):
        a = ang[i]
        if all(min(abs(a - b), 180 - abs(a - b)) >= SEP for b, _ in peaks):
            peaks.append((a, Pr[i]))
        if len(peaks) >= 6:
            break
    return sum(1 for _, q in peaks if q >= FRAC * peaks[0][1]), float(peaks[0][1]), [round(float(a), 1) for a, q in peaks if q >= FRAC * peaks[0][1]]


def window_counts(x, win=WIN, stride=STRIDE, with_angles=False):
    """List of per-window records (n1_raw, n1, n2, ndom, dom, both) for the interior x."""
    n = x.shape[0]
    rec = []
    for i in range(0, n - win + 1, stride):
        for j in range(0, n - win + 1, stride):
            p = x[i:i + win, j:j + win]
            if p.std() < SD_MIN:
                continue
            hw = _HW if win == WIN else np.outer(np.hanning(win), np.hanning(win))
            P = (np.abs(np.fft.fft2((p - p.mean()) * hw, s=(PAD, PAD))) ** 2).ravel()
            n1r, p1, a1 = _count(P, _R1)
            n2r, p2, a2 = _count(P, _R2)
            pm = max(p1, p2)
            on1, on2 = p1 >= GATE * pm, p2 >= GATE * pm
            n1, n2 = (n1r if on1 else 0), (n2r if on2 else 0)
            dom = 1 if p1 >= p2 else 2
            r = dict(n1_raw=n1r, n1=n1, n2=n2, ndom=(n1 if dom == 1 else n2), dom=dom, both=bool(on1 and on2), p21=p2 / max(p1, 1e-30))
            if with_angles:
                r["a1"], r["a2"] = a1, a2
            rec.append(r)
    return rec


def _shares(vals):
    c = [min(v, 4) for v in vals]
    return {k: round(c.count(k) / len(c), 3) for k in (0, 1, 2, 3, 4)}


def final_summary(x):
    """Window-count summary of one final interior (2-D array)."""
    rec = window_counts(np.asarray(x, dtype=np.float64))
    if not rec:
        return dict(nwin=0, sd=float(np.std(x)))
    out = dict(nwin=len(rec), sd=round(float(np.std(x)), 4),
               n1_raw=_shares([r["n1_raw"] for r in rec]), n1=_shares([r["n1"] for r in rec]), n2=_shares([r["n2"] for r in rec]),
               ndom=_shares([r["ndom"] for r in rec]), both=round(float(np.mean([r["both"] for r in rec])), 3),
               dom2=round(float(np.mean([r["dom"] == 2 for r in rec])), 3), median_p21=round(float(np.median([r["p21"] for r in rec])), 4))
    out["glob"] = global_peaks(np.asarray(x, dtype=np.float64))
    out["ndom_mean"] = round(float(np.mean([r["ndom"] for r in rec])), 3)
    out["n1_mean"] = round(float(np.mean([r["n1"] for r in rec])), 3)
    out["n2_mean"] = round(float(np.mean([r["n2"] for r in rec])), 3)
    out["ndom_ge4"] = round(out["ndom"][4], 3)
    out["n1raw_ge4"] = round(out["n1_raw"][4], 3)
    out["modal_ndom"] = max(range(5), key=lambda k: out["ndom"][k])
    out["modal_n1_raw"] = max(range(5), key=lambda k: out["n1_raw"][k])
    out["modal_n2"] = max(range(5), key=lambda k: out["n2"][k])
    return out


def label(summ, ge4=0.5):
    """A short text class from the window counts: which ring dominates and how many waves its windows show (modal), or 'quasi' if
    at least `ge4` of the windows show 4 or more waves on the dominant ring ('quasi~' if instead the whole-interior spectrum has 5 or more directions
    on ring 1 with little 6-fold coherence, i.e. a 12-fold set sheet-wide but fewer than `ge4` of windows with 4+ waves); '+' marks both rings present in most windows."""
    if summ.get("nwin", 0) == 0:
        return "none"
    dom = "R2" if summ["dom2"] > 0.5 else "R1"
    m = summ["modal_ndom"]
    kind = {0: "empty", 1: "bands", 2: "two-wave", 3: "hex"}.get(m, "multi")
    if summ["ndom"][4] >= ge4:
        kind = "quasi"
    elif summ.get("glob") and summ["glob"]["n1_glob"] >= 5 and summ["glob"]["psi6_1"] < 0.5:
        kind = "quasi~"                              # a sheet-wide 12-fold set of directions on ring 1 but fewer than 4 waves in most windows
    both = "+" if summ["both"] > 0.5 else ""
    return f"{dom}{both}:{kind}"


# ------------------------------------------------------------------------------------------------ whole-interior spectrum
def global_peaks(x, pad=4, sep=20.0, frac=0.3):
    """Whole-interior (Hann-windowed, zero-padded x pad) spectrum: on ring 1 and ring 2 the peaks by angular non-maximum suppression (at
    least `sep` deg apart over a half-plane; a peak is counted if its power is at least `frac` of its ring's strongest; ring 2 counted only if its
    strongest peak has at least GATE of ring 1's strongest, and vice versa). Returns n1, n2 (numbers of directions), their angles, the
    angular offsets of ring-2 peaks from the nearest ring-1 peak (deg; 15 for a Lifshitz-Petrich quasipattern, 0 or 30 for harmonics of a lattice), and
    the 6- and 12-fold angular coherences of ring 1. A single coherent sheet-wide pattern gives clean values; a mosaic of grains of several
    orientations blurs them (the window counts are the local test)."""
    n = x.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    P = np.abs(np.fft.fft2((x - x.mean()) * w, s=(pad * n, pad * n))) ** 2
    f = np.fft.fftfreq(pad * n)
    ky, kx = f[:, None] * np.ones((1, pad * n)), np.ones((pad * n, 1)) * f[None, :]
    kr = np.hypot(ky, kx)
    half = (ky > 0) | ((ky == 0) & (kx > 0))
    out = {}
    pk = {}
    for r, (k0, rel) in {1: (K1, 0.3), 2: (K2, 0.2)}.items():
        m = (np.abs(kr - k0) < rel * k0) & half
        idx = np.where(m.ravel())[0]
        ang = np.degrees(np.arctan2(ky.ravel()[idx], kx.ravel()[idx])) % 180.0
        Pr = P.ravel()[idx]
        peaks = []
        for i in np.argsort(-Pr):
            a_ = ang[i]
            if all(min(abs(a_ - b), 180 - abs(a_ - b)) >= sep for b, _ in peaks):
                peaks.append((float(a_), float(Pr[i])))
            if len(peaks) >= 12:
                break
        pk[r] = peaks
        # angular coherences of the ring's power
        th = np.radians(ang)
        out[f"psi6_{r}"] = float(abs(np.sum(Pr * np.exp(6j * th))) / Pr.sum())
        out[f"psi12_{r}"] = float(abs(np.sum(Pr * np.exp(12j * th))) / Pr.sum())
        out[f"pmax_{r}"] = peaks[0][1]
    pm = max(out["pmax_1"], out["pmax_2"])
    sel = {r: [(a_, q) for a_, q in pk[r] if q >= frac * pk[r][0][1]] if out[f"pmax_{r}"] >= GATE * pm else [] for r in (1, 2)}
    out["n1_glob"], out["n2_glob"] = len(sel[1]), len(sel[2])
    out["ang1"] = sorted(round(a_, 1) for a_, _ in sel[1])
    out["ang2"] = sorted(round(a_, 1) for a_, _ in sel[2])
    offs = []
    for a2, _ in sel[2]:
        if sel[1]:
            offs.append(min(min(abs(a2 - b), 180 - abs(a2 - b)) for b, _ in sel[1]))
    out["offset2_mean"] = round(float(np.mean(offs)), 1) if offs else None
    out["offset2_list"] = [round(float(o), 1) for o in offs]
    out["p21_glob"] = round(out["pmax_2"] / max(out["pmax_1"], 1e-30), 4)
    for k_ in ("psi6_1", "psi12_1", "psi6_2", "psi12_2"):
        out[k_] = round(out[k_], 3)
    del out["pmax_1"], out["pmax_2"]
    return out


# ------------------------------------------------------------------------------------------------ displacement of a pattern between frames
def _hann2(n):
    w = np.hanning(n + 2)[1:-1]
    return np.outer(w, w)


def phase_shift(a, b):
    """Displacement (dy, dx) of pattern b relative to a by phase correlation with a sub-unit parabolic peak (as opensheet.shift), and the
    height of the correlation peak (1 = a rigid translation)."""
    n = a.shape[0]
    w = _hann2(n)
    A = np.fft.fft2((a - a.mean()) * w)
    B = np.fft.fft2((b - b.mean()) * w)
    Rr = B * np.conj(A)
    Rr /= np.abs(Rr) + 1e-12
    r = np.real(np.fft.ifft2(Rr))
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
    return float(dy), float(dx), float(r[iy, ix])


def shift_xcorr(a, b, maxs=12):
    """Displacement (dy, dx) of pattern b relative to a (b(x) = a(x - d)) at the maximum of the normalised cross-correlation of the Hann-windowed
    patterns, searched within |d| <= maxs units, with a parabolic sub-unit refinement; and the correlation there (1: b is a translate of a)."""
    n = a.shape[0]
    w = _hann2(n)
    A = (a - a.mean()) * w
    B = (b - b.mean()) * w
    c = np.real(np.fft.ifft2(np.conj(np.fft.fft2(A)) * np.fft.fft2(B))) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-30)
    ys = np.arange(n); ys = np.where(ys > n // 2, ys - n, ys)
    mask = (np.abs(ys)[:, None] <= maxs) & (np.abs(ys)[None, :] <= maxs)
    cm = np.where(mask, c, -np.inf)
    iy, ix = np.unravel_index(np.argmax(cm), cm.shape)

    def sub(cc, m, p):
        den = m - 2 * cc + p
        return 0.0 if den == 0 else 0.5 * (m - p) / den
    dy = ys[iy] + sub(c[iy, ix], c[(iy - 1) % n, ix], c[(iy + 1) % n, ix])
    dx = ys[ix] + sub(c[iy, ix], c[iy, (ix - 1) % n], c[iy, (ix + 1) % n])
    return float(dy), float(dx), float(c[iy, ix])


def shifted_corr(a, b):
    """Maximum over circular shifts of the normalised cross-correlation of the Hann-windowed patterns a and b (1: b is a translate of a)."""
    n = a.shape[0]
    w = _hann2(n)
    A = (a - a.mean()) * w
    B = (b - b.mean()) * w
    c = np.real(np.fft.ifft2(np.fft.fft2(A) * np.conj(np.fft.fft2(B))))
    return float(c.max() / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-30))


# ------------------------------------------------------------------------------------------------ ideal patterns for tests
def ideal(n, kind, th0=7.0, phases=None, amp=0.4):
    """Ideal pattern on an n x n grid: 'bands1', 'hex1', 'q1' (12-fold, ring 1), 'bands2', 'hex2', 'q2' (12-fold, ring 2), 'q12' (two-ring
    12-fold with triad-locked ring-2 phases), 'q12c' (the same with all phases 0)."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)

    def w(k, ang, ph, a):
        t = math.radians(ang)
        return a * np.cos(2 * np.pi * k * (xx * math.cos(t) + yy * math.sin(t)) + ph)
    rng = np.random.default_rng(5)
    ph6 = rng.uniform(0, 2 * np.pi, 6) if phases is None else np.asarray(phases)
    if kind == "bands1":
        return w(K1, th0, 0.3, amp)
    if kind == "bands2":
        return w(K2, th0, 0.3, amp)
    if kind == "hex1":
        return sum(w(K1, th0 + 120 * j, 0, amp / 3) for j in range(3))
    if kind == "hex2":
        return sum(w(K2, th0 + 120 * j, 0, amp / 3) for j in range(3))
    if kind == "q1":
        return sum(w(K1, th0 + 30 * j, ph6[j], amp / 6) for j in range(6))
    if kind == "q2":
        return sum(w(K2, th0 + 15 + 30 * j, ph6[j], amp / 6) for j in range(6))
    if kind in ("q12", "q12c", "q12n", "q12cn"):
        ph = np.zeros(6) if kind in ("q12c", "q12cn") else ph6
        a = amp / 6 / math.sqrt(2)
        u = sum(w(K1, th0 + 30 * j, ph[j], a) for j in range(6))
        for j in range(6):
            psi = ph[j] + ph[j + 1] if j < 5 else ph[5] - ph[0]
            u = u + w(K2, th0 + 30 * j + 15, psi + (math.pi if kind in ("q12n", "q12cn") else 0.0), a)
        return u
    raise ValueError(kind)


if __name__ == "__main__":
    import json
    res = {}
    for n in (140, 200):
        for kind in ("bands1", "hex1", "q1", "bands2", "hex2", "q2", "q12", "q12c"):
            s = final_summary(ideal(n, kind))
            res[f"{n}_{kind}"] = s
            print(n, kind, label(s), "| n1_raw", s["n1_raw"], "| n2", s["n2"], "| ndom", s["ndom"], "| both", s["both"], "dom2", s["dom2"])
    json.dump(res, open(paths.out("ideal_selftest.json"), "w"), indent=1)
