"""
open_ringmaps.py: the anatomical map of phase across the tissue for a learned ring (bands).

Serves Figure 4A (the ring), Figure S9 and Methods, Phase map. It is open_maps.py and open_phasemap.py for one wave instead of three,
with the angular measures of angular_structure.py (learned_maps).

A ring's pattern is a band: one wavevector k, one phase. The prediction is a BANDED map: a cell's preferred phase advances linearly
along k and is constant across it, so the phase similarity of two cells at displacement d is cos(2 pi k.d): periodic along k, constant
perpendicular to it. Its direction average is J0(2 pi r / lambda), as for a torus (open_phasemap.py), and the difference is in the
angular structure: a band has harmonics m = 2, 4, 6 ... (ideal m2/m6 at the recovery shell about 0.83), a lattice only m = 6, 12.

Measurement, as open_maps.py (loop gain 1.10, the run's response asymmetry beta, taper kept, no adaptation or bias; W normalised by the
spectral peak of its translation average; or W_bar itself with --which Wbar):
  1. Wavevector and wavelength: 16 free settles of the sheet from noise (120 tau, dt 0.2), the strongest spectral peak of the summed
     windowed interior power (4 x zero padding, annulus 1/lambda_0 +- 30%, half plane), then refined by maximising the summed power over
     continuous k (the 4 x padded grid steps 1/560 cycles per unit, 3.6% of k, too coarse to compare a plane wave over 3 wavelengths; the
     grid value is kept as lam_fft). The same free settles give s.d. of the recurrent drive, sdc.
  2. The sheet is held at n = 24 phases of one plane-wave template, cos(2 pi k.(x - c) - phi_j), phi_j = 2 pi j / n, by a weak input
     eps * sdc * template inside the nonlinearity over a central disc of radius 2 wavelengths (raised-cosine fall-off over one more);
     30 tau with noise and 120 tau without. Each cell's activity over the n phases is its response f_x(phi). The phase error in the held
     disc (angle of sum u e^{i arg} against the target) checks that the input held the phase.
  3. Preferred phase psi(x) = arg of (1/n) sum_j f_x(phi_j) e^{+i phi_j} (the phase at which the response peaks; for an ideal band
     psi = 2 pi k.(x - c)). open_phasemap.py takes the angle of the numpy forward transform, which is -psi; the similarity cos(psi(x) -
     psi(y)) is the same. Modulation: amp1 = 2 |first Fourier mode| (activity units), mod_rel = amp1 relative to the median of the
     central square of side 1 wavelength, and the share of the response variance carried by the fundamental. A cell is "well modulated"
     if mod_rel >= 0.5 (counts at 0.25 and 0.75 also kept).
  4. Phase similarity and its radial profile exactly as open_phasemap.py, for one wave: cells at least 1 wavelength inside the edge of the
     full-strength region (unit phasors, no weighting), pair average by lag from the autocorrelation of the masked phasors over that of
     the mask (lags with fewer than 50 pairs dropped), 1-unit radial bins to 3 wavelengths, trough = global minimum, recovery = maximum
     beyond it, r.m.s. difference from J0(2 pi r / lambda) over the bins. Plus the same pair average along k and perpendicular to k
     (cubic-spline interpolation of numerator and denominator of the pair average at lag r k_hat and r n_hat, r = 0 to 3 lambda in steps of
     one unit), against cos(2 pi r / lambda) and 1.
  5. A plane wave fitted to the phase map (global peak of the Fourier transform of the unit phasors e^{i psi} over the same cells, then
     refined): its wavevector against the template's, its coherence R = |mean of e^{i (psi - 2 pi k_map.(x - c) - psi_0)}| (1 for a
     perfect plane wave, 0 for random phases) and the residual phase by distance from the centre.
  6. Angular harmonics of the similarity-to-centre image (cell N // 2 against every cell of the full-strength region) in the trough
     (0.45 to 0.75 lambda) and recovery (0.95 to 1.25 lambda) shells, with the definitions of angular_structure.learned_maps(): amplitude_m
     = 2 |mean((S - Sbar) exp(i m t))| over the shell's pixels, t = atan2(dy, dx), rho_m = 2 |c_m|^2 / V, odd-harmonic floor, and the
     ideal band cos(2 pi k.d) on the same pixels. The image is rounded to float16 before this, as the torus images are stored.
The script is import-safe (the validation against the torus maps imports its functions); torch and opensheet are loaded only to simulate.
Inputs: open_<tag>.pt in OPEN_CACHE (the learned weights; not in this folder), unless --analyse_only, which re-analyses the saved
response maps (_maps.npz) and needs no weights and no torch.
Outputs (in --outdir, default OUT_DIR): open_ringmaps_<tag>_<which><suffix>.json (every number), _image.npz (similarity to the
centre, phase, residual and modulation maps, float16), .png (diagnostic), .log, and _maps.npz (all response maps, float32).
Command that produced the stored record (every default is the setting used; --tori_json is the saved angular_structure.json):
    python experiments/open_ringmaps.py --tag L15bandR_s21 --which W --n 24 --eps 0.3 --hold 2.0 --g 1.1 --dt 0.2 --seed 3001 --inside 1.0
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402  (repository paths)
import argparse, json, os, sys, time, math
import numpy as np
from scipy.special import j0
from scipy import ndimage, optimize

CACHE = paths.OPEN_CACHE
LAM_NOM = 19.6                        # opensheet.LAM: the nominal wavelength, used for the hold radii, the spectral annulus, the central square
SHELL_CENTRES = (0.60, 1.10)          # as angular_structure.py: trough 0.61 lambda, recovery 1.12 lambda
SHELL_HW = 0.15
SHELL_NAMES = ("trough", "recovery")
WELL = 0.5                            # a cell is well modulated if its first-harmonic amplitude is at least this fraction of the central median
N_START = 16                          # free settles for the wavevector


def hann2(n):
    w = np.hanning(n + 2)[1:-1]
    return np.outer(w, w)


# ----------------------------------------------------------------------------------------------------------------------
# Wavevector of the band from free settles
# ----------------------------------------------------------------------------------------------------------------------
def _grid(n_i, pad=4):
    fy = np.fft.fftfreq(pad * n_i)[:, None] * np.ones((1, pad * n_i))
    fx = np.fft.fftfreq(pad * n_i)[None, :] * np.ones((pad * n_i, 1))
    ring = np.abs(np.hypot(fy, fx) - 1 / LAM_NOM) < 0.3 / LAM_NOM
    half = ring & ((fy > 0) | (fy == 0) & (fx > 0))
    return fy, fx, half


def band_wavevector(X):
    """X: (S, n, n) interior states of free settles. The summed windowed power spectrum's strongest peak in the annulus and half plane
    (as open_maps.py), then refined over continuous k. Also each start's own peak (grid), for the spread of orientations."""
    n_i = X.shape[-1]
    win = hann2(n_i)
    fy, fx, half = _grid(n_i)
    spec = [np.abs(np.fft.fft2((x - x.mean()) * win, s=(4 * n_i, 4 * n_i))) ** 2 for x in X]
    Pm = sum(spec)
    i = np.unravel_index(np.argmax(np.where(half, Pm, 0.0)), Pm.shape)
    k_fft = np.array([fy[i], fx[i]])
    yy = np.arange(n_i) - (n_i - 1) / 2.0
    Xw = [(x - x.mean()) * win for x in X]

    def refine(k0, states):
        def neg(k):
            ay, ax = np.exp(-2j * np.pi * k[0] * yy), np.exp(-2j * np.pi * k[1] * yy)
            return -sum(abs(ay @ xw @ ax) ** 2 for xw in states)
        s0 = neg(k0)
        step = 0.0006
        res = optimize.minimize(neg, k0, method="Nelder-Mead", options=dict(
            xatol=1e-8, fatol=1e-12 * abs(s0), maxiter=400,
            initial_simplex=np.array([k0, k0 + [step, 0], k0 + [0, step]])))
        return res.x
    k_ref = refine(k_fft, Xw)
    per = []
    for s_, xw in zip(spec, Xw):
        j = np.unravel_index(np.argmax(np.where(half, s_, 0.0)), s_.shape)
        kg = np.array([fy[j], fx[j]])
        kr = refine(kg, [xw])
        per.append(dict(k_grid=kg.tolist(), k=kr.tolist(), angle_deg=float(np.degrees(np.arctan2(kr[0], kr[1])) % 180.0),
                        lam=float(1 / np.hypot(*kr)), power_share=float(s_[j] / s_[half].sum())))
    return k_ref, k_fft, per


def orientation_stats(k_ref, per):
    """Spread of the starts' orientations about the summed-spectrum peak (axial data: angles modulo 180 degrees)."""
    a0 = math.degrees(math.atan2(k_ref[0], k_ref[1])) % 180.0
    dev = np.array([((p["angle_deg"] - a0 + 90.0) % 180.0) - 90.0 for p in per])
    lam_s = np.array([p["lam"] for p in per])
    return dict(angle_deg=a0, start_dev_deg=np.round(dev, 2).tolist(), start_dev_abs_median_deg=float(np.median(np.abs(dev))),
                start_dev_abs_max_deg=float(np.abs(dev).max()), frac_starts_within_5deg=float(np.mean(np.abs(dev) <= 5.0)),
                start_lam_median=float(np.median(lam_s)), start_lam_min=float(lam_s.min()), start_lam_max=float(lam_s.max()))


# ----------------------------------------------------------------------------------------------------------------------
# Simulation (torch, opensheet): the sheet held at n phases of one plane-wave template
# ----------------------------------------------------------------------------------------------------------------------
def simulate(a, log):
    import torch
    import opensheet as O
    assert abs(O.LAM - LAM_NOM) < 1e-9
    tv = torch.__version__
    t0 = time.time()
    dev = O.DEV if a.device == "auto" else torch.device(a.device)
    blob = torch.load(os.path.join(CACHE, f"open_{a.tag}.pt"))
    la = blob["args"]
    beta = la["beta"]
    S = O.Sheet(la["L"], la["M"], 0.0, 0.0, device=dev, shape=la.get("shape", "cos"), geom=la.get("geom", "square"))
    N, M, L = S.N, S.M, la["L"]
    W = blob["W"].to(dev)
    Wi = W[:, S.inner, S.inner].reshape(O.KW * O.KW, -1)
    Wbar = Wi.mean(1).reshape(O.KW, O.KW).cpu().numpy().astype(np.float64)
    del Wi
    Wbar = 0.5 * (Wbar + Wbar[::-1, ::-1])
    big = np.zeros((512, 512))
    big[:O.KW, :O.KW] = Wbar
    peak = float(np.abs(np.fft.fft2(big)).max())
    W.mul_(1.0 / peak)
    Kbar = O.conv_kernel(S, Wbar / peak)
    if a.which == "Wbar":
        del W
    del blob
    torch.manual_seed(a.seed)
    taper = S.taper
    g, dt = a.g, a.dt

    def drive(U):
        if a.which == "W":
            return O.apply_local(W, U)
        return O.conv_with(S, Kbar, U)

    def step(U, inp=0.0, noise=0.0):
        c = drive(U)
        U = U + dt * (-U + taper * torch.tanh(g * c + beta * c * c + inp))
        if noise:
            U = U + noise * torch.randn_like(U) * taper
        return U, c

    # wavevector from free settles (16 starts, 120 tau), as open_maps.py
    U = 0.1 * torch.randn(N_START, N, N, device=dev) * taper
    for s in range(int(round(120 / dt))):
        U, c = step(U, noise=0.01 * math.sqrt(dt / 0.1) if s * dt < 60 else 0.0)
    X = U[:, S.interior, S.interior].cpu().numpy().astype(np.float64)
    sdc = float(c[:, S.interior, S.interior].std().item())
    k, k_fft, per = band_wavevector(X)
    ori = orientation_stats(k, per)
    lam = float(1 / np.hypot(*k))
    lam_fft = float(1 / np.hypot(*k_fft))
    sd_tilt = float(la.get("angle", float("nan")))
    log(f"open_ringmaps {a.tag} ({a.which}): sheet {L} + edge {M} ({la.get('geom', 'square')}, {la.get('shape', 'cos')}), beta {beta}, device {dev}; "
        f"band wavevector (cycles per unit, [y, x]) {[round(float(v), 5) for v in k]} (grid {[round(float(v), 5) for v in k_fft]}), wavelength "
        f"{lam:.3f} (grid {lam_fft:.3f}), angle from the x axis {ori['angle_deg']:.2f} deg (learning bias at {sd_tilt:g} deg); s.d. of the recurrent drive {sdc:.4f}")
    log(f"  {N_START} free settles: orientation of each start from the summed peak, median |dev| {ori['start_dev_abs_median_deg']:.2f} deg, max "
        f"{ori['start_dev_abs_max_deg']:.2f} deg, {100 * ori['frac_starts_within_5deg']:.0f}% within 5 deg; wavelengths {ori['start_lam_min']:.2f} to {ori['start_lam_max']:.2f}")

    # phase grid, template and the central hold mask
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    ctr = (N - 1) / 2.0
    rr = np.hypot(yy - ctr, xx - ctr)
    R1, R2 = a.hold * O.LAM, (a.hold + 1.0) * O.LAM
    mask = np.where(rr <= R1, 1.0, np.where(rr >= R2, 0.0, 0.5 * (1 + np.cos(np.pi * (rr - R1) / (R2 - R1)))))
    arg = 2 * np.pi * (k[0] * (yy - ctr) + k[1] * (xx - ctr))
    phs = 2 * np.pi * np.arange(a.n) / a.n
    T = torch.tensor(np.stack([np.cos(arg - p) for p in phs]), dtype=torch.float32, device=dev)          # (n, N, N), peak 1
    inp = a.eps * sdc * torch.tensor(mask, dtype=torch.float32, device=dev)[None] * T
    U = 0.3 * T * taper + 0.02 * torch.randn_like(T) * taper
    for s in range(int(round(150 / dt))):
        U, c = step(U, inp=inp, noise=0.01 * math.sqrt(dt / 0.1) if s * dt < 30 else 0.0)
    log(f"  settled {len(phs)} phases ({(time.time() - t0) / 60:.1f} min); hold eps {a.eps} over a central disc of radius {a.hold} wavelengths")
    Uh = U.cpu().numpy().astype(np.float32)                                                              # (n, N, N)

    # snapshots of the learning run: the band the network was taught, for comparison
    snap = None
    sp = os.path.join(CACHE, f"open_{a.tag}_snaps.npz")
    if os.path.exists(sp):
        sn = np.load(sp)["snaps"][-100:].astype(np.float64)                                              # last 100 interior snapshots (5,000 tau)
        n_s = sn.shape[-1]
        wn = hann2(n_s)
        fy_, fx_, half_ = _grid(n_s)
        Ps = sum(np.abs(np.fft.fft2((x - x.mean()) * wn, s=(4 * n_s, 4 * n_s))) ** 2 for x in sn)
        j = np.unravel_index(np.argmax(np.where(half_, Ps, 0.0)), Ps.shape)
        ks_ = np.array([fy_[j], fx_[j]])
        yy_s = np.arange(n_s) - (n_s - 1) / 2.0

        def negs(kv):
            ay, ax = np.exp(-2j * np.pi * kv[0] * yy_s), np.exp(-2j * np.pi * kv[1] * yy_s)
            return -sum(abs(ay @ ((x - x.mean()) * wn) @ ax) ** 2 for x in sn)
        kr_ = optimize.minimize(negs, ks_, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-12 * abs(negs(ks_)), maxiter=400,
                                initial_simplex=np.array([ks_, ks_ + [0.0006, 0], ks_ + [0, 0.0006]]))).x
        snap = dict(k=kr_.tolist(), lam=float(1 / np.hypot(*kr_)), angle_deg=float(np.degrees(np.arctan2(kr_[0], kr_[1])) % 180.0),
                    n_snapshots=100, t_last=float(np.load(sp)["t"][-1]))
        dth = ((snap["angle_deg"] - ori["angle_deg"] + 90.0) % 180.0) - 90.0
        log(f"  learning-run snapshots (last 100 = 5,000 tau, t to {snap['t_last']:.0f} tau; the orientation wanders by several degrees): wavelength {snap['lam']:.3f}, angle {snap['angle_deg']:.2f} deg "
            f"({dth:+.2f} deg from the settled band)")

    # central phase error: the pattern's phase inside the held disc against the target
    cen = rr <= R1
    Z = np.exp(1j * arg)[cen]
    est = np.angle((Uh[:, cen] - Uh[:, cen].mean(1, keepdims=True)) @ Z)
    perr = np.angle(np.exp(1j * (est - phs)))
    log(f"  phase error in the held disc: median {np.degrees(np.median(np.abs(perr))):.1f} deg, 95th percentile "
        f"{np.degrees(np.percentile(np.abs(perr), 95)):.1f} deg")
    # the wavevector of the held states in the full-strength interior (does the held pattern keep the template's k?)
    Xh = Uh[:, S.interior, S.interior].astype(np.float64)
    n_i = Xh.shape[-1]
    wh = hann2(n_i)
    Ph = sum(np.abs(np.fft.fft2((x - x.mean()) * wh, s=(4 * n_i, 4 * n_i))) ** 2 for x in Xh)
    fy_h, fx_h, half_h = _grid(n_i)
    jh = np.unravel_index(np.argmax(np.where(half_h, Ph, 0.0)), Ph.shape)
    kh = np.array([fy_h[jh], fx_h[jh]])
    yh = np.arange(n_i) - (n_i - 1) / 2.0

    def negh(kv):
        ay, ax = np.exp(-2j * np.pi * kv[0] * yh), np.exp(-2j * np.pi * kv[1] * yh)
        return -sum(abs(ay @ ((x - x.mean()) * wh) @ ax) ** 2 for x in Xh)
    khr = optimize.minimize(negh, kh, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-12 * abs(negh(kh)), maxiter=400,
                            initial_simplex=np.array([kh, kh + [0.0006, 0], kh + [0, 0.0006]]))).x
    held = dict(k=khr.tolist(), lam=float(1 / np.hypot(*khr)), angle_deg=float(np.degrees(np.arctan2(khr[0], khr[1])) % 180.0))
    log(f"  held states (interior, all phases): wavelength {held['lam']:.3f}, angle {held['angle_deg']:.2f} deg (template {ori['angle_deg']:.2f} deg, {lam:.3f})")
    meta = dict(tag=a.tag, which=a.which, args={k: (os.path.basename(v) if k in ("outdir", "tori_json") and isinstance(v, str) else v) for k, v in vars(a).items()}, learn_args={kk: vv for kk, vv in la.items() if not isinstance(vv, (list, dict)) or kk in ("seeds",)},
                N=int(N), L=int(L), M=int(M), geom=la.get("geom", "square"), shape=la.get("shape", "cos"), beta=float(beta), device=str(dev),
                torch=tv, k=[float(v) for v in k], k_grid=[float(v) for v in k_fft], lam=lam, lam_fft=lam_fft, sdc=sdc, orientation=ori, per_start=per,
                snapshot_band=snap, held_band=held, phases=phs.tolist(), phase_error_deg=np.degrees(perr).tolist(),
                sim_wall_min=round((time.time() - t0) / 60, 2))
    return Uh, meta


# ----------------------------------------------------------------------------------------------------------------------
# Analysis (numpy/scipy only)
# ----------------------------------------------------------------------------------------------------------------------
def preferred_phase(Fm):
    """Fm (n, ...) responses over the n phases. Returns psi (peak phase), amp1 (2 |first mode|), rms over phases, share of variance in the
    fundamental."""
    n = Fm.shape[0]
    F1 = np.fft.fft(Fm.astype(np.float64), axis=0)[1] / n
    psi = np.angle(np.conj(F1))
    amp1 = 2 * np.abs(F1)
    rms = Fm.astype(np.float64).std(axis=0)
    share = (amp1 ** 2 / 2) / np.maximum(rms ** 2, 1e-30)
    return psi, amp1, rms, share


def edge_distance(N, L, M, geom):
    """Distance of every unit from the edge of the full-strength region (as open_maps.py), and the centre."""
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    ctr = (N - 1) / 2.0
    rr = np.hypot(yy - ctr, xx - ctr)
    if geom == "disc":
        d_edge = L / 2.0 - rr
    else:
        d_edge = np.minimum.reduce([yy - (M - 0.5), (M + L - 0.5) - yy, xx - (M - 0.5), (M + L - 0.5) - xx])
    return d_edge, rr, yy, xx, ctr


def pair_average(psis, mask):
    """Numerator and denominator of the pair average of cos(psi(x) - psi(y)) by lag (zero padded to 2N), as open_phasemap.py; psis is a
    list of phase maps (one for a ring, three for a torus; the similarity is the mean over them). Returns sim, den in FFT lag order."""
    N = mask.shape[0]
    P = 2 * N

    def acorr(zc):
        Z = np.fft.fft2(zc, s=(P, P))
        return np.fft.ifft2(Z * np.conj(Z))
    den = np.real(acorr(mask.astype(np.float64)))
    sim = np.zeros((P, P))
    for ps in psis:
        ph = np.where(mask > 0, np.exp(1j * ps), 0)
        sim += np.real(acorr(ph))
    sim /= len(psis)
    return sim, den


def radial_profile(sim, den, lam):
    """The direction-averaged profile of open_phasemap.py: 1-unit bins to 3 wavelengths, trough, recovery, r.m.s. difference from J0."""
    ok = den > 50
    S = np.where(ok, sim / np.maximum(den, 1e-9), np.nan)
    P = sim.shape[0]
    dy = np.fft.fftfreq(P) * P
    DY, DX = np.meshgrid(dy, dy, indexing="ij")
    R = np.hypot(DY, DX)
    edges = np.arange(0, 3.0 * lam, 1.0)
    prof = []
    for r0, r1 in zip(edges[:-1], edges[1:]):
        sel = ok & (R >= r0) & (R < r1)
        if sel.sum():
            prof.append((0.5 * (r0 + r1), float(np.nanmean(S[sel]))))
    prof = np.array(prof)
    rr = prof[:, 0] / lam
    i_tr = int(np.argmin(prof[:, 1]))
    after = np.where(rr > rr[i_tr])[0]
    i_rec = int(after[np.argmax(prof[after, 1])]) if len(after) else i_tr
    pred = j0(2 * np.pi * rr)
    return dict(r_over_lambda=np.round(rr, 4).tolist(), similarity=np.round(prof[:, 1], 4).tolist(), J0=np.round(pred, 4).tolist(),
                trough=dict(r_over_lambda=round(float(rr[i_tr]), 3), value=round(float(prof[i_tr, 1]), 3)),
                recovery=dict(r_over_lambda=round(float(rr[i_rec]), 3), value=round(float(prof[i_rec, 1]), 3)),
                rms_difference_from_J0=round(float(np.sqrt(np.mean((prof[:, 1] - pred) ** 2))), 4))


def axial_profiles(sim, den, k, lam):
    """The pair average along k and perpendicular to k (exact lines through zero lag, cubic-spline interpolation of numerator and denominator),
    r = 0 to 3 wavelengths in 1-unit steps, against cos(2 pi r / lambda) and 1."""
    P = sim.shape[0]
    sc, dc = np.fft.fftshift(sim), np.fft.fftshift(den)
    r = np.arange(0.0, 3.0 * lam, 1.0)
    kh = np.asarray(k) / np.hypot(*k)
    nh = np.array([-kh[1], kh[0]])

    def line(u):
        co = np.array([P // 2 + r * u[0], P // 2 + r * u[1]])
        s = ndimage.map_coordinates(sc, co, order=3)
        d = ndimage.map_coordinates(dc, co, order=3)
        return np.where(d > 50, s / np.maximum(d, 1e-9), np.nan)
    al, pe = line(kh), line(nh)
    cos_ = np.cos(2 * np.pi * r / lam)
    ok_a, ok_p = np.isfinite(al), np.isfinite(pe)
    out = dict(r_over_lambda=np.round(r / lam, 4).tolist(), along_k=np.round(al, 4).tolist(), cos_prediction=np.round(cos_, 4).tolist(),
               perpendicular=np.round(pe, 4).tolist(),
               rms_along_vs_cos=round(float(np.sqrt(np.mean((al[ok_a] - cos_[ok_a]) ** 2))), 4),
               rms_perp_vs_one=round(float(np.sqrt(np.mean((pe[ok_p] - 1.0) ** 2))), 4),
               perp_min=round(float(np.min(pe[ok_p])), 4), perp_mean=round(float(np.mean(pe[ok_p])), 4),
               corr_along_with_cos=round(float(np.corrcoef(al[ok_a], cos_[ok_a])[0, 1]), 4),
               direction_k_yx=[float(v) for v in kh], direction_perp_yx=[float(v) for v in nh])
    for rl in (1.0, 2.0, 3.0):
        i = int(np.argmin(np.abs(r / lam - rl)))
        if i < len(pe):
            out[f"perp_at_{int(rl)}_lambda"] = round(float(pe[i]), 4)
            out[f"along_at_{int(rl)}_lambda"] = round(float(al[i]), 4)
            out[f"cos_at_{int(rl)}_lambda"] = round(float(cos_[i]), 4)
    return out


def fit_plane_wave(psi, mask, ctr, k0, lam_nom=LAM_NOM):
    """Plane wave fitted to the phase map over the masked cells: global peak of the Fourier transform of the unit phasors e^{i psi}
    (annulus 0.5 to 2 / lambda_0, 4 x zero padding), refined by Nelder-Mead from there. Returns k_map, offset psi_0, coherence R, and the
    coherence at the template's k0 with its own best offset."""
    N = psi.shape[0]
    ys, xs = np.nonzero(mask)
    y, x = ys - ctr, xs - ctr
    z = np.exp(1j * psi[ys, xs])
    ph = np.where(mask, np.exp(1j * psi), 0)
    Fz = np.fft.fft2(ph, s=(4 * N, 4 * N))
    fy = np.fft.fftfreq(4 * N)[:, None] * np.ones((1, 4 * N))
    fx = np.fft.fftfreq(4 * N)[None, :] * np.ones((4 * N, 1))
    rad = np.hypot(fy, fx)
    ok = (rad > 0.5 / lam_nom) & (rad < 2.0 / lam_nom)
    i = np.unravel_index(np.argmax(np.where(ok, np.abs(Fz), 0.0)), Fz.shape)
    kg = np.array([fy[i], fx[i]])

    def coh(k):
        return abs(np.sum(z * np.exp(-2j * np.pi * (k[0] * y + k[1] * x))))
    res = optimize.minimize(lambda k: -coh(k), kg, method="Nelder-Mead", options=dict(
        xatol=1e-9, fatol=1e-12, maxiter=600, initial_simplex=np.array([kg, kg + [0.0004, 0], kg + [0, 0.0004]])))
    km = res.x
    s = np.sum(z * np.exp(-2j * np.pi * (km[0] * y + km[1] * x)))
    return km, float(np.angle(s)), float(abs(s) / len(z)), float(coh(np.asarray(k0)) / len(z))


def shell_harmonics(img, lam, c, kv):
    """Angular harmonics of a similarity-to-centre image in the trough and recovery shells: angular_structure.learned_maps() for the
    first wavevector kv (the ideal band cos(2 pi kv.d) on the same pixels). img: float, NaN outside; c: reference cell (row, col)."""
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    dy, dx = yy - c[0], xx - c[1]
    rr = np.hypot(dy, dx) / lam
    th = np.arctan2(dy, dx)
    ideal_band = np.cos(2 * np.pi * (kv[0] * dy + kv[1] * dx))
    out = {}
    for sn, ctr in zip(SHELL_NAMES, SHELL_CENTRES):
        sel = np.isfinite(img) & (rr >= ctr - SHELL_HW) & (rr < ctr + SHELL_HW)
        s = img[sel]; t = th[sel]
        s0 = s - s.mean()
        V = np.mean(s0 ** 2)
        amp = {str(m): float(2 * abs(np.mean(s0 * np.exp(1j * m * t)))) for m in range(1, 13)}
        ib0 = ideal_band[sel] - ideal_band[sel].mean()
        amp_b = {str(m): float(2 * abs(np.mean(ib0 * np.exp(1j * m * t)))) for m in range(1, 13)}
        floor = float(np.mean([amp[str(m)] for m in (1, 3, 5, 7, 9, 11)]))
        out[sn] = dict(n_pixels=int(sel.sum()), amplitude=amp, ideal_band_amplitude=amp_b, odd_harmonic_floor=floor,
                       rho2=float(2 * abs(np.mean(s0 * np.exp(2j * t))) ** 2 / V), rho4=float(2 * abs(np.mean(s0 * np.exp(4j * t))) ** 2 / V),
                       rho6=float(2 * abs(np.mean(s0 * np.exp(6j * t))) ** 2 / V),
                       ratio_amp2_over_amp6=float(amp["2"] / amp["6"]), ideal_band_ratio_amp2_over_amp6=float(amp_b["2"] / amp_b["6"]),
                       correlation_with_ideal_band=float(np.corrcoef(s, ideal_band[sel])[0, 1]),
                       m2_amplitude_over_ideal=float(amp["2"] / max(amp_b["2"], 1e-9)), m6_amplitude_over_ideal=float(amp["6"] / max(amp_b["6"], 1e-9)))
    return out


def tori_reference(path):
    """Ratio of the m = 2 to the m = 6 amplitude of the learned tori in each shell (angular_structure.json, learned_maps), for comparison."""
    if not path or not os.path.exists(path):
        return None
    LM = json.load(open(path))["learned_maps"]["maps"]
    ref = dict(n_tori=len(LM), tags=list(LM.keys()), source=os.path.basename(path))
    for sn in SHELL_NAMES:
        rat = [v["shells"][sn]["ratio_amp2_over_amp6"] for v in LM.values()]
        ref[sn] = dict(ratio_min=float(min(rat)), ratio_max=float(max(rat)),
                       ideal_band_ratio_median=float(np.median([v["shells"][sn]["ideal_band_amplitude"]["2"] / v["shells"][sn]["ideal_band_amplitude"]["6"]
                                                                for v in LM.values()])),
                       amplitude={m: [float(min(v["shells"][sn]["amplitude"][m] for v in LM.values())),
                                      float(max(v["shells"][sn]["amplitude"][m] for v in LM.values()))] for m in map(str, range(1, 13))})
    return ref


def analyse(Fm, meta, a, log, tori_json=None):
    n, N, _ = Fm.shape
    L, M, geom = meta["L"], meta["M"], meta["geom"]
    k = np.array(meta["k"])
    lam = 1.0 / float(np.hypot(*k))
    d_edge, rr, yy, xx, ctr = edge_distance(N, L, M, geom)
    psi, amp1, rms, share = preferred_phase(Fm)
    cent = (np.abs(yy - ctr) < 0.5 * LAM_NOM) & (np.abs(xx - ctr) < 0.5 * LAM_NOM)
    amp_ref = float(np.median(amp1[cent]))
    mod_rel = amp1 / amp_ref
    mask = d_edge >= a.inside * lam
    full = d_edge >= 0
    nmask = int(mask.sum())

    # modulation
    mod = dict(amp1_central_median=amp_ref, rms_central_median=float(np.median(rms[cent])), n_cells=nmask,
               frac_well_modulated=float((mod_rel[mask] >= WELL).mean()), frac_mod_ge_0p25=float((mod_rel[mask] >= 0.25).mean()),
               frac_mod_ge_0p75=float((mod_rel[mask] >= 0.75).mean()), mod_rel_median=float(np.median(mod_rel[mask])),
               mod_rel_p05=float(np.percentile(mod_rel[mask], 5)), frac_fundamental_share_ge_0p5=float((share[mask] >= 0.5).mean()),
               fundamental_share_median=float(np.median(share[mask])), well_modulated_threshold=WELL,
               n_cells_full_strength_region=int(full.sum()), frac_well_modulated_full_strength=float((mod_rel[full] >= WELL).mean()))

    # plane-wave fit of the phase map
    km, psi0, Rfit, R_tmpl = fit_plane_wave(psi, mask, ctr, k, LAM_NOM)
    lam_map = float(1 / np.hypot(*km))
    ang_t = math.degrees(math.atan2(k[0], k[1])) % 180.0
    ang_m = math.degrees(math.atan2(km[0], km[1])) % 180.0
    dang = ((ang_m - ang_t + 90.0) % 180.0) - 90.0
    plane = 2 * np.pi * (km[0] * (yy - ctr) + km[1] * (xx - ctr)) + psi0
    resid = np.angle(np.exp(1j * (psi - plane)))
    fit = dict(k_map=[float(v) for v in km], lam_map=lam_map, angle_map_deg=ang_m, angle_template_deg=ang_t, angle_diff_deg=dang,
               lam_ratio_map_over_template=lam_map / lam, coherence_R=Rfit, coherence_R_at_template_k=R_tmpl,
               resid_sd_deg=float(np.degrees(np.sqrt(max(-2 * np.log(min(max(Rfit, 1e-12), 1.0)), 0.0)))),
               frac_within_30deg=float((np.abs(resid[mask]) < np.radians(30)).mean()),
               frac_within_60deg=float((np.abs(resid[mask]) < np.radians(60)).mean()))
    by_rad = []
    for r0, r1 in zip(np.arange(0, 5.0, 1.0), np.arange(1.0, 5.01, 1.0)):
        sel = full & (rr / lam >= r0) & (rr / lam < r1)
        if sel.sum() == 0:
            continue
        Rl = float(abs(np.mean(np.exp(1j * resid[sel]))))
        by_rad.append(dict(r_from=float(r0), r_to=float(r1), n=int(sel.sum()), mod_rel_median=float(np.median(mod_rel[sel])),
                           frac_well_modulated=float((mod_rel[sel] >= WELL).mean()), coherence_R=Rl,
                           resid_sd_deg=float(np.degrees(np.sqrt(max(-2 * np.log(min(max(Rl, 1e-12), 1.0)), 0.0)))),
                           frac_resid_within_30deg=float((np.abs(resid[sel]) < np.radians(30)).mean())))

    # similarity: radial, axial
    sim, den = pair_average([psi], mask)
    rad = radial_profile(sim, den, lam)
    rad.update(tag=meta["tag"], which=meta["which"], lam=lam, inside_wavelengths=a.inside, n_cells=nmask)
    # a perfect plane wave psi = 2 pi k.(x - c) on the same cells and bins: the floor of the comparison with J0 (finite disc, unit lattice, 1-unit bins)
    sim_i, den_i = pair_average([2 * np.pi * (k[0] * (yy - ctr) + k[1] * (xx - ctr))], mask)
    rad_i = radial_profile(sim_i, den_i, lam)
    rad["perfect_plane_wave"] = dict(trough=rad_i["trough"], recovery=rad_i["recovery"], rms_difference_from_J0=rad_i["rms_difference_from_J0"], similarity=rad_i["similarity"])
    ax = axial_profiles(sim, den, k, lam)
    ax_m = axial_profiles(sim, den, km, lam_map)
    ax["with_fitted_k"] = {kk: ax_m[kk] for kk in ("rms_along_vs_cos", "rms_perp_vs_one", "perp_min", "perp_mean", "corr_along_with_cos")}

    # similarity to the centre cell and its angular harmonics
    c0 = N // 2
    img = np.cos(psi - psi[c0, c0])
    img = np.where(d_edge >= 0, img, np.nan).astype(np.float16)
    ang = shell_harmonics(img.astype(float), lam, (c0, c0), k)
    tori = tori_reference(tori_json)

    rec = dict(tag=meta["tag"], which=meta["which"], suffix=a.suffix, args=meta["args"], device=meta.get("device"), torch=meta.get("torch"), learn_args=meta["learn_args"], lam=lam, lam_fft=meta["lam_fft"],
               wavevector_yx=meta["k"], wavevector_grid_yx=meta["k_grid"], band_angle_deg=ang_t, learning_tilt_deg=meta["learn_args"].get("angle"),
               orientation=meta["orientation"], snapshot_band=meta["snapshot_band"], held_band=meta["held_band"], sdc=meta["sdc"],
               phase_error_median_deg=float(np.median(np.abs(meta["phase_error_deg"]))),
               phase_error_p95_deg=float(np.percentile(np.abs(meta["phase_error_deg"]), 95)),
               modulation=mod, plane_wave_fit=fit, by_radius=by_rad, radial=rad, axial=ax, angular=ang, tori_reference=tori,
               per_start=meta["per_start"], sim_wall_min=meta["sim_wall_min"])
    arrays = dict(similarity_to_centre=img, lam=lam, centre=np.array([c0, c0]), k_template=k, k_map=km,
                  psi=np.where(full, psi, np.nan).astype(np.float16), psi_resid=np.where(full, resid, np.nan).astype(np.float16),
                  mod_rel=np.where(full, mod_rel, np.nan).astype(np.float16), d_edge=d_edge.astype(np.float16))
    return rec, arrays, dict(psi=psi, resid=resid, mod_rel=mod_rel, d_edge=d_edge, full=full, mask=mask, rr=rr, ctr=ctr, c0=c0, k=k, km=km)


def report(rec, log):
    r, ax, ang, mod, fit = rec["radial"], rec["axial"], rec["angular"], rec["modulation"], rec["plane_wave_fit"]
    log(f"{rec['tag']} ({rec['which']}): wavelength {rec['lam']:.3f} units (grid {rec['lam_fft']:.3f}), band at {rec['band_angle_deg']:.2f} deg to the x axis "
        f"([y, x] array coordinates); held-disc phase error median {rec['phase_error_median_deg']:.1f} deg (95th percentile {rec['phase_error_p95_deg']:.1f})")
    log(f"  modulation: {100 * mod['frac_well_modulated']:.1f}% of the {mod['n_cells']} analysed cells have first-harmonic amplitude >= {WELL:g} of the central median "
        f"(>= 0.25: {100 * mod['frac_mod_ge_0p25']:.1f}%, >= 0.75: {100 * mod['frac_mod_ge_0p75']:.1f}%); median relative amplitude {mod['mod_rel_median']:.3f}; "
        f"fundamental carries >= 50% of the response variance in {100 * mod['frac_fundamental_share_ge_0p5']:.1f}% (median share {mod['fundamental_share_median']:.3f})")
    log(f"  plane wave fitted to the phase map: wavelength {fit['lam_map']:.3f} ({fit['lam_ratio_map_over_template']:.4f} x template), angle {fit['angle_map_deg']:.2f} deg "
        f"({fit['angle_diff_deg']:+.2f} deg from the template), coherence R {fit['coherence_R']:.3f} (at the template's k {fit['coherence_R_at_template_k']:.3f}), "
        f"residual s.d. {fit['resid_sd_deg']:.1f} deg, {100 * fit['frac_within_30deg']:.1f}% of cells within 30 deg of the plane")
    for b in rec["by_radius"]:
        log(f"    {b['r_from']:.0f} to {b['r_to']:.0f} lambda from the centre (n {b['n']:6d}): modulation {b['mod_rel_median']:.3f}, well modulated {100 * b['frac_well_modulated']:.1f}%, "
            f"coherence {b['coherence_R']:.3f} (residual s.d. {b['resid_sd_deg']:.1f} deg)")
    log(f"  radial profile: trough {r['trough']['value']} at {r['trough']['r_over_lambda']} lambda (J0: -0.403 at 0.610); recovery {r['recovery']['value']} at "
        f"{r['recovery']['r_over_lambda']} lambda (J0: +0.300 at 1.117); r.m.s. difference from J0 over 0 to 3 lambda {r['rms_difference_from_J0']} ({r['n_cells']} cells); "
        f"a perfect plane wave on the same cells and bins: trough {r['perfect_plane_wave']['trough']['value']} at {r['perfect_plane_wave']['trough']['r_over_lambda']}, recovery "
        f"{r['perfect_plane_wave']['recovery']['value']} at {r['perfect_plane_wave']['recovery']['r_over_lambda']}, r.m.s. {r['perfect_plane_wave']['rms_difference_from_J0']}")
    log(f"  along k: r.m.s. difference from cos(2 pi r / lambda) {ax['rms_along_vs_cos']} (correlation {ax['corr_along_with_cos']}; at 1, 2, 3 lambda "
        f"{ax.get('along_at_1_lambda')}, {ax.get('along_at_2_lambda')}, {ax.get('along_at_3_lambda')} against {ax.get('cos_at_1_lambda')}, {ax.get('cos_at_2_lambda')}, {ax.get('cos_at_3_lambda')}); "
        f"perpendicular: r.m.s. difference from 1 {ax['rms_perp_vs_one']}, minimum {ax['perp_min']}, mean {ax['perp_mean']} (at 1, 2, 3 lambda "
        f"{ax.get('perp_at_1_lambda')}, {ax.get('perp_at_2_lambda')}, {ax.get('perp_at_3_lambda')}); with the fitted k: along {ax['with_fitted_k']['rms_along_vs_cos']}, perp {ax['with_fitted_k']['rms_perp_vs_one']}")
    for sn in SHELL_NAMES:
        s = ang[sn]
        am, ai = s["amplitude"], s["ideal_band_amplitude"]
        tr = (rec["tori_reference"] or {}).get(sn)
        log(f"  {sn:8s} shell ({s['n_pixels']} pixels): m2 {am['2']:.4f} m4 {am['4']:.4f} m6 {am['6']:.4f}, m2/m6 {s['ratio_amp2_over_amp6']:.4f} (ideal band on the same pixels: "
            f"m2 {ai['2']:.4f} m4 {ai['4']:.4f} m6 {ai['6']:.4f}, ratio {s['ideal_band_ratio_amp2_over_amp6']:.3f}"
            + (f"; learned tori {tr['ratio_min']:.4f} to {tr['ratio_max']:.4f}" if tr else "") +
            f"); rho2 {s['rho2']:.3f} rho4 {s['rho4']:.3f} rho6 {s['rho6']:.3f}; odd-harmonic floor {s['odd_harmonic_floor']:.4f}; correlation with the ideal band {s['correlation_with_ideal_band']:.3f}")


# ----------------------------------------------------------------------------------------------------------------------
# Diagnostic figure
# ----------------------------------------------------------------------------------------------------------------------
def make_png(rec, arrays, aux, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.gridspec import GridSpec
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.titlesize": 9.5, "axes.titleweight": "normal", "axes.titlelocation": "left", "figure.facecolor": "white", "axes.facecolor": "white"})
    lam, k, km = rec["lam"], aux["k"], aux["km"]
    c0, N = aux["c0"], aux["psi"].shape[0]
    ext = 105.0 / lam
    lo, hi = int(c0 - 105), int(c0 + 105)
    sl = (slice(lo, hi), slice(lo, hi))
    extent = [(lo - 0.5 - c0) / lam, (hi - 0.5 - c0) / lam, (hi - 0.5 - c0) / lam, (lo - 0.5 - c0) / lam]
    fig = plt.figure(figsize=(17.0, 9.4))
    gs = GridSpec(2, 4, figure=fig, left=0.055, right=0.965, top=0.845, bottom=0.135, wspace=0.36, hspace=0.52)
    full = aux["full"]
    th = np.linspace(0, 2 * np.pi, 400)
    f, m = rec["plane_wave_fit"], rec["modulation"]

    def imshow(ax, A, cmap, vmin, vmax, title, note, cbar_ticks, cbar_label, ylabel=False):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("white")
        im = ax.imshow(np.where(full, A, np.nan)[sl], cmap=cm, vmin=vmin, vmax=vmax, extent=extent, origin="upper", interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("x / lambda\n" + note)
        if ylabel:
            ax.set_ylabel("y / lambda (rows run downward)")
        ax.grid(False)
        ax.set_xlim(-ext, ext); ax.set_ylim(ext, -ext)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_ticks(cbar_ticks[0]); cb.set_ticklabels(cbar_ticks[1])
        cb.set_label(cbar_label, color=INK2)
        cb.outline.set_edgecolor(INK2)
        return im

    # (a) preferred phase
    ax = fig.add_subplot(gs[0, 0])
    psi = np.where(aux["mod_rel"] >= 0.25, aux["psi"], np.nan)
    imshow(ax, psi, "twilight", -np.pi, np.pi, "a  preferred phase psi(x)", "arrow: template wavevector k", ([-np.pi, 0, np.pi], ["-pi", "0", "pi"]), "radians", ylabel=True)
    u = k / np.hypot(*k)
    ax.annotate("", xy=(3.2 * u[1], 3.2 * u[0]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=INK, lw=1.4,
                path_effects=[pe.withStroke(linewidth=3.0, foreground="white")]))
    # (b) similarity to the centre
    ax = fig.add_subplot(gs[0, 1])
    imshow(ax, arrays["similarity_to_centre"].astype(float), "RdBu_r", -1, 1, "b  phase similarity to the centre cell", "dashed rings: trough and recovery shells",
           ([-1, 0, 1], ["-1", "0", "1"]), "cos(psi - psi at centre)")
    for ctr_ in SHELL_CENTRES:
        for rho in (ctr_ - SHELL_HW, ctr_ + SHELL_HW):
            ax.plot(rho * np.cos(th), rho * np.sin(th), color=INK, lw=0.9, ls="--", path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])
    # (c) residual from the plane wave
    ax = fig.add_subplot(gs[0, 2])
    imshow(ax, np.degrees(aux["resid"]), "RdBu_r", -60, 60, "c  phase minus best-fitting plane wave",
           f"coherence R = {f['coherence_R']:.3f}; residual s.d. {f['resid_sd_deg']:.1f} deg", ([-60, 0, 60], ["-60", "0", "60"]), "degrees")
    # (d) modulation
    ax = fig.add_subplot(gs[0, 3])
    imshow(ax, aux["mod_rel"], "Blues", 0, 1.2, "d  modulation relative to the centre",
           f"well modulated (>= {WELL:g}): {100 * m['frac_well_modulated']:.1f}% of analysed cells", ([0, 0.5, 1.0], ["0", "0.5", "1"]), "first-harmonic amplitude")

    # (e) radial profile
    ax = fig.add_subplot(gs[1, 0])
    r = rec["radial"]
    x = np.array(r["r_over_lambda"])
    ax.plot(x, r["J0"], color=ORANGE, lw=1.5, ls="--", label="J0(2 pi r / lambda)")
    ax.plot(x, r["similarity"], color=BLUE, lw=1.6, label="measured, direction average")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlim(0, 3); ax.set_ylim(-0.6, 1.05)
    ax.set_xlabel("distance / lambda\n" + f"trough {r['trough']['value']:+.3f} at {r['trough']['r_over_lambda']:.3f} (J0 -0.403 at 0.610)\n"
                  f"recovery {r['recovery']['value']:+.3f} at {r['recovery']['r_over_lambda']:.3f} (J0 +0.300 at 1.117)\nr.m.s. difference from J0 {r['rms_difference_from_J0']:.4f} "
                  f"(perfect plane wave, same cells: {r['perfect_plane_wave']['rms_difference_from_J0']:.4f})")
    ax.set_ylabel("phase similarity")
    ax.set_title("e  radial profile")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    # (f) axial profiles
    ax = fig.add_subplot(gs[1, 1])
    a_ = rec["axial"]
    xa = np.array(a_["r_over_lambda"])
    ax.plot(x, r["similarity"], color=GREY, lw=0.9, alpha=0.9, label="direction average")
    ax.plot(xa, a_["cos_prediction"], color=ORANGE, lw=1.5, ls="--", label="cos(2 pi r / lambda)")
    ax.plot(xa, a_["along_k"], color=BLUE, lw=1.6, label="along k")
    ax.plot(xa, np.ones_like(xa), color=INK2, lw=1.2, ls="--", label="1")
    ax.plot(xa, a_["perpendicular"], color=AQUA, lw=1.6, label="perpendicular to k")
    ax.set_xlim(0, 3); ax.set_ylim(-1.15, 1.75)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("distance / lambda\n" + f"along k: r.m.s. difference from cos {a_['rms_along_vs_cos']:.3f}\n"
                  f"perpendicular: r.m.s. difference from 1 {a_['rms_perp_vs_one']:.3f}, minimum {a_['perp_min']:.3f}")
    ax.set_ylabel("phase similarity")
    ax.set_title("f  along and across the bands")
    ax.legend(frameon=False, fontsize=7.2, loc="upper center", ncol=3, columnspacing=1.0, handlelength=1.8)
    # (g, h) harmonics
    tori = rec["tori_reference"]
    for j, sn in enumerate(SHELL_NAMES):
        ax = fig.add_subplot(gs[1, 2 + j])
        s = rec["angular"][sn]
        ms = np.arange(1, 13)
        am = [s["amplitude"][str(mm)] for mm in ms]
        ai = [s["ideal_band_amplitude"][str(mm)] for mm in ms]
        if tori:
            for mm in (2, 4, 6):
                lo_, hi_ = tori[sn]["amplitude"][str(mm)]
                ax.fill_between([mm - 0.32, mm + 0.32], [lo_, lo_], [max(hi_, lo_ + 0.004)] * 2, color=GREY, alpha=0.55, lw=0, label="learned tori, range" if mm == 2 else None)
        ax.plot(ms, ai, color=ORANGE, lw=1.0, ls="--", marker="s", ms=5, mfc="none", mec=ORANGE, label="ideal band, same pixels")
        ax.plot(ms, am, color=BLUE, lw=1.4, marker="o", ms=5, label="measured")
        ax.set_xticks(ms)
        ax.set_ylabel("amplitude of S(r, t)")
        lo_s, hi_s = SHELL_CENTRES[j] - SHELL_HW, SHELL_CENTRES[j] + SHELL_HW
        ax.set_title(f"{'gh'[j]}  {sn} shell, {lo_s:.2f} to {hi_s:.2f} lambda")
        txt = f"m2/m6 = {s['ratio_amp2_over_amp6']:.3f} (ideal band {s['ideal_band_ratio_amp2_over_amp6']:.2f}"
        txt += f"; learned tori {tori[sn]['ratio_min']:.3f} to {tori[sn]['ratio_max']:.3f})" if tori else ")"
        ax.set_xlabel("angular harmonic m\n" + txt)
        ax.set_ylim(0, 1.45 * max(max(am), max(ai)))
        ax.legend(frameon=False, fontsize=7.2, loc="upper right")
    o = rec["orientation"]
    fig.suptitle(f"{rec['tag']}, {rec['which']}: anatomical phase map of a learned ring\n"
                 f"wavelength {rec['lam']:.2f} units; template wavevector k at {rec['band_angle_deg']:.1f} deg (from +x toward +y, rows downward); plane wave fitted to the phase map: "
                 f"{f['angle_map_deg']:.1f} deg, wavelength {f['lam_map']:.2f}\n"
                 f"held-disc phase error {rec['phase_error_median_deg']:.1f} deg (median); {rec['radial']['n_cells']} cells analysed, {100 * m['frac_well_modulated']:.1f}% well modulated",
                 x=0.05, ha="left", y=0.99, fontsize=10.5, color=INK, linespacing=1.5)
    fig.savefig(path, dpi=125)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {str(kk): _clean(vv) for kk, vv in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--which", default="W", choices=["W", "Wbar"])
    p.add_argument("--n", type=int, default=24, help="phases of the template around the ring")
    p.add_argument("--eps", type=float, default=0.3)
    p.add_argument("--hold", type=float, default=2.0, help="radius of the held central disc, in wavelengths")
    p.add_argument("--g", type=float, default=1.10)
    p.add_argument("--dt", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--inside", type=float, default=1.0, help="exclude cells within this many wavelengths of the full-strength edge")
    p.add_argument("--outdir", default=paths.OUT_DIR)
    p.add_argument("--suffix", default="", help="appended to the output names (sensitivity runs)")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--analyse_only", action="store_true", help="re-analyse the saved response maps (no torch)")
    p.add_argument("--tori_json", default=paths.rec("angular_structure.json"))
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    stem = os.path.join(a.outdir, f"open_ringmaps_{a.tag}_{a.which}{a.suffix}")
    lines = []

    def log(x):
        print(x, flush=True)
        lines.append(x)
    t0 = time.time()
    if a.analyse_only:
        z = np.load(stem + "_maps.npz", allow_pickle=False)
        Fm, meta = z["maps"], json.loads(str(z["meta"]))
        a.suffix = meta["args"].get("suffix", a.suffix)
    else:
        Fm, meta = simulate(a, log)
        np.savez_compressed(stem + "_maps.npz", maps=Fm, meta=json.dumps(_clean(meta)))
    rec, arrays, aux = analyse(Fm, meta, a, log, a.tori_json)
    rec["wall_min"] = round((time.time() - t0) / 60, 2)
    report(rec, log)
    json.dump(_clean(rec), open(stem + ".json", "w"))
    np.savez_compressed(stem + "_image.npz", **arrays)
    make_png(rec, arrays, aux, stem + ".png")
    log(f"  done in {rec['wall_min']} min; wrote {os.path.basename(stem)}.json, _image.npz, .png" + ("" if a.analyse_only else ", _maps.npz"))
    open(stem + ".log", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
