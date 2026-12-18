"""Gridness, ellipticity and band score of simulated firing maps (Figure 2E).

Grid score, ellipticity and band score of simulated firing maps (Figure 2E, through `analyse_pushmapB.py`; Methods, Firing maps).

For each of the nine recorded cells of a network the script computes the spatial autocorrelogram (unbiased, normalised by overlap);
gridness (Sargolini et al., 2006: the smaller correlation of the autocorrelogram with itself rotated 60 and 120 degrees minus the
largest at 30, 90 and 150 degrees, in an annulus from 0.5 to 1.5 wavelengths); ellipticity (Stensola et al., 2015: an ellipse fitted to
the six autocorrelogram peaks nearest the centre, ratio of its major to minor axis, and the angle of the major axis); and a band score
(the share of the map's spectral power, at the wavelength of the pattern, that lies within 15 degrees of its strongest orientation:
0.31 for a synthetic hexagonal grid, 0.34 for one stretched 1.4-fold, 0.92 for bands; on the same synthetic maps gridness was 1.43,
0.43 and 0.02, and ellipticity 1.04, 1.41 and 1.62).

Input: `ratemap_<tag>.npz` files holding `maps` (nine firing maps) and `occ` (occupancy); the script that wrote them is not in this
repository, so only `analyse_pushmapB.py`, which imports the functions here, is run on the saved records. Run as a command, the
module scores such files and prints one JSON line per file on stdout.
Command (from the repository root):
    python analysis/ratemap_metrics.py ratemap_L15hex_s21.npz [...]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import sys, json
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import rotate, maximum_filter


def autocorr(m):
    m = np.nan_to_num(m - np.nanmean(m)); n = (np.ones_like(m))
    num = fftconvolve(m, m[::-1, ::-1], mode="full"); cnt = fftconvolve(n, n[::-1, ::-1], mode="full")
    return num / np.maximum(cnt, 1) / (m.var() + 1e-12)


def gridness(ac, r_in, r_out):
    c = np.array(ac.shape) // 2; yy, xx = np.indices(ac.shape); rr = np.hypot(yy - c[0], xx - c[1])
    ring = (rr >= r_in) & (rr <= r_out)
    cc = {a: np.corrcoef(ac[ring], rotate(ac, a, reshape=False, order=1)[ring])[0, 1] for a in (30, 60, 90, 120, 150)}
    return float(min(cc[60], cc[120]) - max(cc[30], cc[90], cc[150]))


def ellipse(ac, lam_bins):
    c = np.array(ac.shape) // 2; yy, xx = np.indices(ac.shape); rr = np.hypot(yy - c[0], xx - c[1])
    pk = (ac == maximum_filter(ac, size=5)) & (rr > 0.4 * lam_bins) & (rr < 2.0 * lam_bins) & (ac > 0)
    ys, xs = np.where(pk)
    if len(ys) < 5:
        return None, None, int(len(ys))
    order = np.argsort(rr[ys, xs])[:6]
    py, px = ys[order] - c[0], xs[order] - c[1]
    A = np.column_stack([px ** 2, px * py, py ** 2]); sol = np.linalg.lstsq(A, np.ones(len(px)), rcond=None)[0]
    M = np.array([[sol[0], sol[1] / 2], [sol[1] / 2, sol[2]]]); ev, evec = np.linalg.eigh(M)
    if np.any(ev <= 0):
        return None, None, int(len(order))
    axes = 1 / np.sqrt(ev)                          # semi-axes; ev ascending, so axes[0] is the major axis
    ang = float(np.degrees(np.arctan2(evec[1, 0], evec[0, 0])) % 180)
    return float(axes[0] / axes[1]), ang, int(len(order))


def band_score(m, lam_bins):
    m = np.nan_to_num(m - np.nanmean(m)); n = m.shape[0]; P = np.abs(np.fft.fft2(m * np.outer(np.hanning(n), np.hanning(n)), s=(4 * n, 4 * n))) ** 2
    f = np.fft.fftfreq(4 * n); KY, KX = np.meshgrid(f, f, indexing="ij"); KR = np.hypot(KY, KX)
    ring = (np.abs(KR - 1 / lam_bins) < 0.35 / lam_bins) & ((KY > 0) | ((KY == 0) & (KX > 0)))
    ang = np.degrees(np.arctan2(KY[ring], KX[ring])) % 180; p = P[ring]
    a0 = ang[np.argmax(p)]; d = np.minimum(np.abs(ang - a0), 180 - np.abs(ang - a0))
    return float(p[d <= 15].sum() / p.sum()), float(a0)


for path in sys.argv[1:]:
    z = np.load(path); maps = z["maps"]; lam_bins = 8.0
    rec = dict(file=path.split("/")[-1], cells=[])
    for k, mp in enumerate(maps):
        ac = autocorr(mp)
        e, ea, npk = ellipse(ac, lam_bins)
        bs, ba = band_score(mp, lam_bins)
        rec["cells"].append(dict(cell=k, gridness=round(gridness(ac, 0.5 * lam_bins, 1.5 * lam_bins), 3),
                                 ellipticity=None if e is None else round(e, 3), major_axis_deg=None if ea is None else round(ea, 1),
                                 peaks=npk, band_score=round(bs, 3), band_orientation_deg=round(ba, 1)))
    for key in ("gridness", "ellipticity", "band_score"):
        v = [c[key] for c in rec["cells"] if c[key] is not None]
        rec[key + "_median"] = round(float(np.median(v)), 3) if v else None
    occ = z["occ"]; rec["arena_coverage"] = round(float((occ > 0).mean()), 3); rec["samples_per_bin_median"] = float(np.median(occ[occ > 0]))
    print(json.dumps(rec), flush=True)
