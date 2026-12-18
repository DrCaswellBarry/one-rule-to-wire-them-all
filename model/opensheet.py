"""opensheet.py: the developing sheet of cells with open edges, run on the GPU (PyTorch, Apple Metal) or the CPU.

Methods: Model, Sheets and regions, Coupling, Propagation and Learning. The module holds the sheet itself (`Sheet`, the taper,
the coupling kernels), the local learned connectivity (`apply_local`, `local_update`) and the readings of a pattern on the sheet
(`spectrum_peaks`, `phases`, `orientation`, `shift`, `pattern_class`).

Sheet: an interior of L x L units inside a taper of width M on every side (N = L + 2M units per side). The taper multiplies the
output nonlinearity and the noise, so activity falls smoothly to zero at the edge; nothing wraps. With L = 200 and M = 20 the
interior is about 10 pattern wavelengths across (wavelength 19.6 units), and one unit stands for about one cell spacing
(10 to 15 um if the wavelength in tissue is 200 to 300 um). The paper's runs use a disc with the 'smooth' profile and M = 60.

Coupling: the truncated 49 x 49 difference of Gaussians (sigma_e 3, sigma_i 6, equal integrated weight, so it sums to zero),
normalised so that its continuous spectral peak is 1 (sheet_kernel.dog_kernel_fine), applied by zero-padded linear convolution.
The directional bias displaces the coupling by delta = (bias sin angle, bias cos angle), as a phase factor on the padded transform
(the code calls the bias "tilt"). Adaptation: tau_a da/dt = -a + u, entering the drive as -J_a a, with the loop gain measured from
the adapted threshold, g = g0 + J_a.

    tau du/dt = -u + taper * tanh(g c + beta c^2 - J_a a) + noise * taper * xi,   c = K(. - delta) * u

Learned connectivity is local: W(x, d) for every unit x and every offset d in the 49 x 49 square window (radius 24 units,
1.2 wavelengths), stored as a (2401, N, N) float32 tensor; the covariance rule of the paper's equation (2) is applied every
`every` tau with epsilon = every / tau_w.

Used by every simulation in experiments/ and by many scripts in analysis/ and figures/. Inputs: none of its own. Outputs: none.
It is imported, not run. The defaults of its functions are not all the paper's settings; RECIPES.md gives the arguments used.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
import scipy.fft as sfft
from sheet_kernel import dog_kernel_fine

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LAM = 19.6
R = 24                       # learned-connectivity radius (square window 2R + 1 = 49)
KW = 2 * R + 1


def sync():
    if DEV.type == "mps":
        torch.mps.synchronize()


def _profile(d, M, shape):
    """Edge profile at distance d inside the rim, rising from 0 at d = 0 to 1 at d = M: 'cos', a raised cosine; 'smooth', the
    infinitely differentiable step f(t) / (f(t) + f(1 - t)) with f(t) = exp(-1 / t), t = d / M."""
    t = np.clip(np.asarray(d, dtype=np.float64) / M, 0.0, 1.0)
    if shape == "cos":
        return 0.5 * (1 - np.cos(np.pi * t))
    f = lambda z: np.where(z > 0, np.exp(-1.0 / np.maximum(z, 1e-12)), 0.0)
    return f(t) / (f(t) + f(1.0 - t))


def taper(N, M, shape="cos", geom="square"):
    """Square sheet: the product of edge profiles along y and x. Disc: the edge profile of the distance inside a rim of
    radius N / 2 about the centre, zero outside it."""
    if geom == "disc":
        c = (N - 1) / 2.0
        yy, xx = np.mgrid[0:N, 0:N]
        return _profile(N / 2.0 - np.hypot(yy - c, xx - c), M, shape)
    d = np.minimum(np.arange(N) + 0.5, N - np.arange(N) - 0.5)
    a = _profile(d, M, shape)
    return np.outer(a, a)


def dog_kernel_aniso(a, angle_deg=0.0, se=3.0, si=6.0, mode="inhib"):
    """A weakly anisotropic coupling. Mode 'inhib' (default): only the inhibitory Gaussian is stretched by (1 + a) along the axis at
    angle_deg to x and narrowed by (1 - a) across it, so the loop gain at the critical wavevector is largest for wavevectors along
    that axis and the anisotropy selects an orientation. Mode 'both': both Gaussians are stretched, which changes the critical
    wavelength with direction but not the peak gain. Each Gaussian is
    normalised to unit sum over the 49 x 49 window, so the kernel sums to zero, and the whole is divided by the peak of its
    continuous Fourier transform, so g is the loop gain along the preferred axis. a = 0 gives dog_kernel_fine."""
    x = np.arange(KW) - R
    Yg, Xg = np.meshgrid(x, x, indexing="ij")
    th = math.radians(angle_deg)
    u_ = Xg * math.cos(th) + Yg * math.sin(th)
    v_ = -Xg * math.sin(th) + Yg * math.cos(th)
    ae = a if mode == "both" else 0.0
    ge = np.exp(-(u_ ** 2 / (2 * (se * (1 + ae)) ** 2) + v_ ** 2 / (2 * (se * (1 - ae)) ** 2)))
    gi = np.exp(-(u_ ** 2 / (2 * (si * (1 + a)) ** 2) + v_ ** 2 / (2 * (si * (1 - a)) ** 2)))
    K = ge / ge.sum() - gi / gi.sum()
    big = np.zeros((512, 512))
    big[:KW, :KW] = K
    return K / float(np.abs(np.fft.fft2(big)).max())


def six_fold(K, eps, angle_deg=0.0, r0=0.0):
    """K(r, theta) [1 + eps cos 6(theta - angle)], renormalised to unit continuous spectral peak: still translation-invariant and
    summing to zero, but the loop gain at the critical wavenumber gains a cos 6 theta term that prefers hexagonal lattices with a wavevector
    at angle_deg (mod 60): about 0.8% per wavevector at eps 0.1 and 1.5% at eps 0.2 for the sheet's difference of Gaussians."""
    x = np.arange(K.shape[0]) - K.shape[0] // 2
    Yg, Xg = np.meshgrid(x, x, indexing="ij")
    th = np.arctan2(Yg, Xg)
    wr = 1.0 - np.exp(-(Xg ** 2 + Yg ** 2) / (2 * r0 ** 2)) if r0 > 0 else 1.0      # r0 > 0: no modulation of short-range connections
    K6 = K * (1 + eps * wr * np.cos(6 * (th - math.radians(angle_deg))))
    K6[K.shape[0] // 2, K.shape[1] // 2] = K[K.shape[0] // 2, K.shape[1] // 2]
    big = np.zeros((512, 512))
    big[:K.shape[0], :K.shape[1]] = K6
    return K6 / float(np.abs(np.fft.fft2(big)).max())


class Sheet:
    def __init__(self, L=200, M=20, tilt=0.0, angle=0.0, device=DEV, shape="cos", geom="square", aniso=0.0, aniso_angle=0.0, six=0.0, six_r0=0.0):
        self.L, self.M, self.N = L, M, L + 2 * M
        self.shape, self.geom, self.aniso, self.six = shape, geom, aniso, six
        self.dev = device
        K = dog_kernel_aniso(aniso, aniso_angle) if aniso else dog_kernel_fine()[0]      # 'inhib' mode: selects an orientation
        if six:                                       # six-fold angular modulation (translation-invariant; selects a lattice orientation)
            K = six_fold(K, six, aniso_angle, six_r0)
        kh, kw = K.shape
        self.FS = sfft.next_fast_len(self.N + kh - 1, real=True)
        kp = np.zeros((self.FS, self.FS))
        kp[:kh, :kw] = K
        kp = np.roll(kp, (-(kh // 2), -(kw // 2)), axis=(0, 1))
        Kh = np.fft.rfft2(kp)
        ky = np.fft.fftfreq(self.FS)[:, None]
        kx = np.fft.rfftfreq(self.FS)[None, :]
        self._Kh0, self._ky, self._kx = Kh, ky, kx        # the coupling without directional bias, kept for set_tilt
        if np.ndim(tilt) or np.ndim(angle):              # one bias per batch element: Kh gets a leading batch axis
            tl, al = np.broadcast_arrays(np.atleast_1d(tilt), np.atleast_1d(angle))
            Kh = np.stack([Kh * np.exp(-2j * np.pi * (ky * t_ * math.sin(math.radians(a_)) + kx * t_ * math.cos(math.radians(a_))))
                           for t_, a_ in zip(tl, al)])
        else:
            th = math.radians(angle)
            Kh = Kh * np.exp(-2j * np.pi * (ky * tilt * math.sin(th) + kx * tilt * math.cos(th)))
        self.Kh = torch.tensor(Kh, dtype=torch.complex64, device=device)
        self.taper = torch.tensor(taper(self.N, M, shape, geom), dtype=torch.float32, device=device)
        if geom == "disc":                            # analysis squares inscribed in the full-amplitude disc of diameter L
            c, h = self.N // 2, int(L / (2 * math.sqrt(2)))
            hi = int((L / 2 - R * math.sqrt(2)) / math.sqrt(2))
            self.interior, self.inner = slice(c - h, c + h), slice(c - hi, c + hi)
        else:
            self.inner = slice(M + R, M + L - R)      # units whose whole window lies inside the untapered interior
            self.interior = slice(M, M + L)

    def set_tilt(self, tilt, angle):
        """Reset the directional bias of the coupling during a run (e.g. a direction redrawn every few hundred tau); arrays give one bias per batch element."""
        if np.ndim(tilt) or np.ndim(angle):
            tl, al = np.broadcast_arrays(np.atleast_1d(tilt), np.atleast_1d(angle))
            Kh = np.stack([self._Kh0 * np.exp(-2j * np.pi * (self._ky * t_ * math.sin(math.radians(a_)) + self._kx * t_ * math.cos(math.radians(a_))))
                           for t_, a_ in zip(tl, al)])
        else:
            th = math.radians(angle)
            Kh = self._Kh0 * np.exp(-2j * np.pi * (self._ky * tilt * math.sin(th) + self._kx * tilt * math.cos(th)))
        self.Kh = torch.tensor(Kh, dtype=torch.complex64, device=self.dev)

    def conv(self, u):
        """Linear convolution of u (..., N, N) with the coupling (including its directional bias), by zero-padded FFT."""
        N, FS = self.N, self.FS
        up = F.pad(u, (0, FS - N, 0, FS - N))
        return torch.fft.irfft2(torch.fft.rfft2(up) * self.Kh, s=(FS, FS))[..., :N, :N]


def conv_kernel(sheet, kern):
    """Precompute the padded transform of a 49 x 49 kernel (numpy) for linear convolution on this sheet."""
    kh, kw = kern.shape
    kp = np.zeros((sheet.FS, sheet.FS))
    kp[:kh, :kw] = kern
    kp = np.roll(kp, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return torch.tensor(np.fft.rfft2(kp), dtype=torch.complex64, device=sheet.dev)


def conv_with(sheet, Kh, u):
    N, FS = sheet.N, sheet.FS
    up = F.pad(u, (0, FS - N, 0, FS - N))
    return torch.fft.irfft2(torch.fft.rfft2(up) * Kh, s=(FS, FS))[..., :N, :N]


def jittered_coupling(N, sigma, seed, tilt=0.0, angle=0.0, se=3.0, si=6.0, device=DEV, six=0.0, six_angle=0.0, six_r0=0.0, hscale=False):
    """The anatomical coupling for cells that do not sit on a square grid: cell x lies at its grid position plus a displacement
    xi(x) ~ N(0, sigma^2 I) (seeded), and its weight from the cell at grid offset d is the continuous difference of Gaussians at
    their true separation, displaced by the directional bias delta: W(x, d) = K(d + xi(x + d) - xi(x) + delta) (the grid case of Sheet.conv
    is W(x, d) = K(d + delta)). The two Gaussians carry the grid kernel's normalisations (sums over the 49 x 49 window) and the
    whole is divided by the grid kernel's continuous spectral peak, so sigma = 0 reproduces the grid coupling. With hscale (homeostatic
    scaling), each cell's excitatory and inhibitory weights are separately rescaled to sum to one, as on the grid, so that a cell in a
    crowded or sparse neighbourhood receives the same total excitation and inhibition. Returns W (2401, N, N) on the device, for
    apply_local, and xi (2, N, N)."""
    rng = np.random.default_rng(seed)
    xi = rng.normal(0.0, sigma, (2, N, N))
    x = np.arange(KW) - R
    Xg, Yg = np.meshgrid(x, x, indexing="ij")
    r2 = Xg ** 2 + Yg ** 2
    Se, Si = np.exp(-r2 / (2 * se ** 2)).sum(), np.exp(-r2 / (2 * si ** 2)).sum()
    K0 = np.exp(-r2 / (2 * se ** 2)) / Se - np.exp(-r2 / (2 * si ** 2)) / Si
    if six:                                       # the six-fold anchor, at the true separation's direction, with the grid kernel's normalisation
        th0 = np.arctan2(Yg, Xg)
        wr0 = 1.0 - np.exp(-r2 / (2 * six_r0 ** 2)) if six_r0 > 0 else 1.0
        K0 = K0 * (1 + six * wr0 * np.cos(6 * (th0 - math.radians(six_angle))))
        K0[R, R] = (np.exp(-0.0) / Se - np.exp(-0.0) / Si)
    big = np.zeros((512, 512))
    big[:KW, :KW] = K0
    fine = float(np.abs(np.fft.fft2(big)).max())
    th = math.radians(angle)
    d0y, d0x = tilt * math.sin(th), tilt * math.cos(th)
    xt = torch.tensor(xi, dtype=torch.float32, device=device)
    xp = F.pad(xt[None], (R, R, R, R))[0]
    assert not (hscale and six), "homeostatic scaling is implemented for the anchor-free coupling only"
    W = torch.empty(KW * KW, N, N, device=device)
    if hscale:
        Ek, Ik = W, torch.empty(KW * KW, N, N, device=device)
    k = 0
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            ry = dy + xp[0, R + dy:R + dy + N, R + dx:R + dx + N] - xt[0] + d0y
            rx = dx + xp[1, R + dy:R + dy + N, R + dx:R + dx + N] - xt[1] + d0x
            q2 = ry * ry + rx * rx
            if hscale:
                Ek[k] = torch.exp(-q2 / (2 * se ** 2))
                Ik[k] = torch.exp(-q2 / (2 * si ** 2))
                k += 1
                continue
            Wk_ = torch.exp(-q2 / (2 * se ** 2)) / Se - torch.exp(-q2 / (2 * si ** 2)) / Si
            if six and (dy or dx):
                wr_ = (1.0 - torch.exp(-q2 / (2 * six_r0 ** 2))) if six_r0 > 0 else 1.0
                Wk_ = Wk_ * (1 + six * wr_ * torch.cos(6 * (torch.atan2(ry, rx) - math.radians(six_angle))))
            W[k] = Wk_ / fine
            k += 1
    if hscale:                                       # each cell's excitation and inhibition rescaled to unit sums (in place, in W)
        Ek.div_(Ek.sum(0, keepdim=True)); Ik.div_(Ik.sum(0, keepdim=True))
        Ek.sub_(Ik).div_(fine)
        del Ik
    return W, xi


def shift_bilinear(U, dy, dx):
    """U(x - delta) for a sub-unit displacement delta = (dy, dx), |dy|, |dx| < 1, by bilinear interpolation with zeros beyond
    the sheet: the presynaptic shift that a velocity input produces in a continuous attractor (the directional bias of Sheet, applied to a
    local or learned coupling: sum_d W(x, d) u(x + d - delta))."""
    N = U.shape[-1]
    Up = F.pad(U, (1, 1, 1, 1))
    def sl(oy, ox):                                    # U(x - (oy, ox)) for integer oy, ox in {-1, 0, 1}
        return Up[..., 1 - oy:1 - oy + N, 1 - ox:1 - ox + N]
    sy, sx = (1 if dy >= 0 else -1), (1 if dx >= 0 else -1)
    fy, fx = abs(dy), abs(dx)
    return ((1 - fy) * (1 - fx)) * U + (fy * (1 - fx)) * sl(sy, 0) + ((1 - fy) * fx) * sl(0, sx) + (fy * fx) * sl(sy, sx)


def offsets():
    return [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1)]


def apply_local_loop(W, U):
    """c(x) = sum_d W(x, d) u(x + d) for a batch U (S, N, N); W (2401, N, N); zero outside the sheet. Reference version, one
    whole-sheet multiply per offset; apply_local gives the same result (relative difference below 1e-6) about 40 times faster."""
    S, N, _ = U.shape
    Up = F.pad(U, (R, R, R, R))
    c = torch.zeros_like(U)
    k = 0
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            c.addcmul_(Up[:, R + dy:R + dy + N, R + dx:R + dx + N], W[k])
            k += 1
    return c


_LOCAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;
kernel void local_apply(device const float* W [[buffer(0)]], device const float* Up [[buffer(1)]], device float* c [[buffer(2)]],
                        uint3 gid [[thread_position_in_grid]]) {
    const uint x = gid.x, y = gid.y, s0 = gid.z * SB;
    if (x >= NN || y >= NN) return;
    float acc[SB];
    for (uint j = 0; j < SB; ++j) acc[j] = 0.0f;
    const uint plane = NP * NP;
    device const float* up0 = Up + s0 * plane + y * NP + x;
    device const float* w0 = W + y * NN + x;
    for (uint dy = 0; dy < KW; ++dy) {
        for (uint dx = 0; dx < KW; ++dx) {
            const float w = w0[(dy * KW + dx) * NN * NN];
            device const float* u = up0 + dy * NP + dx;
            for (uint j = 0; j < SB; ++j) acc[j] = fma(w, u[j * plane], acc[j]);
        }
    }
    for (uint j = 0; j < SB; ++j) c[(s0 + j) * NN * NN + y * NN + x] = acc[j];
}
"""
_local_libs = {}


def apply_local(W, U, SB=16):
    """c(x) = sum_d W(x, d) u(x + d) for a batch U (S, N, N); W (2401, N, N); zero outside the sheet. On the Apple GPU a
    compiled Metal kernel (one thread per unit and block of SB starts, accumulating over the 2,401 offsets in registers);
    elsewhere the reference loop."""
    if U.device.type != "mps":
        return apply_local_loop(W, U)
    S, N, _ = U.shape
    if (N, SB) not in _local_libs:
        _local_libs[(N, SB)] = torch.mps.compile_shader(f"#define NN {N}\n#define NP {N + 2 * R}\n#define KW {KW}\n#define SB {SB}\n" + _LOCAL_SRC)
    Sp = -(-S // SB) * SB
    Up = F.pad(U, (R, R, R, R))
    if Sp != S:
        Up = torch.cat([Up, torch.zeros(Sp - S, N + 2 * R, N + 2 * R, device=U.device, dtype=U.dtype)])
    c = torch.empty(Sp, N, N, device=U.device, dtype=U.dtype)
    _local_libs[(N, SB)].local_apply(W.contiguous(), Up.contiguous(), c, threads=(N, N, Sp // SB), group_size=(32, 8, 1))
    return c[:S]


def local_update(W, xc, eps):
    """W(x, d) <- (1 - eps) W(x, d) + eps xc(x) xc(x + d), all units and offsets, by unfold."""
    N = xc.shape[-1]
    P = F.unfold(F.pad(xc[None, None], (R, R, R, R)), kernel_size=KW)[0]        # (2401, N*N): P[d, x] = xc(x + d)
    W.view(KW * KW, -1).mul_(1 - eps).addcmul_(P, xc.reshape(1, -1), value=eps)


def q_inner(W, sheet):
    """Position-specific share of W over the inner units: 1 - N_I sum_d Wbar(d)^2 / sum W^2 (0 for translation invariance)."""
    Wi = W[:, sheet.inner, sheet.inner].reshape(KW * KW, -1)
    Wbar = Wi.mean(1, keepdim=True)
    res = ((Wi - Wbar) ** 2).sum()                # residual computed directly, so no cancellation in float32
    tot = (Wi ** 2).sum()
    return float((res / tot).item()), Wbar.reshape(KW, KW).cpu().numpy()


# ----------------------------------------------------------------------------- pattern analysis (CPU, numpy)
def hann2(n):
    w = np.hanning(n + 2)[1:-1]
    return np.outer(w, w)


def spectrum_peaks(ui, n_peaks=3, pad=4):
    """Wavevectors (cycles per unit, (ky, kx)) of the strongest distinct peaks of the windowed interior spectrum."""
    n = ui.shape[0]
    x = (ui - ui.mean()) * hann2(n)
    P = np.abs(np.fft.fft2(x, s=(pad * n, pad * n))) ** 2
    fy = np.fft.fftfreq(pad * n)[:, None] * np.ones((1, pad * n))
    fx = np.fft.fftfreq(pad * n)[None, :] * np.ones((pad * n, 1))
    ring = np.abs(np.hypot(fy, fx) - 1 / LAM) < 0.3 / LAM
    P = np.where(ring & (fy > 0) | ring & (fy == 0) & (fx > 0), P, 0.0)
    peaks = []
    for _ in range(n_peaks):
        i = np.unravel_index(np.argmax(P), P.shape)
        k = np.array([fy[i], fx[i]])
        peaks.append((k, float(P[i])))
        P = np.where(np.hypot(fy - k[0], fx - k[1]) < 0.35 / LAM, 0.0, P)
        P = np.where(np.hypot(fy + k[0], fx + k[1]) < 0.35 / LAM, 0.0, P)
    return peaks


def phases(states, ks):
    """Phase of each interior state (S, n, n) at each wavevector (cycles per unit, (ky, kx)), Hann-windowed."""
    n = states.shape[-1]
    yy, xx = np.mgrid[0:n, 0:n]
    w = hann2(n)
    out = []
    for k in ks:
        e = w * np.exp(-2j * np.pi * (k[0] * yy + k[1] * xx))
        out.append(np.angle(np.tensordot(states - states.mean(axis=(1, 2), keepdims=True), e, axes=([1, 2], [0, 1]))))
    return np.stack(out, 1)


def orientation(ui):
    """6-fold orientation (degrees, the angle of a wavevector from the x axis, mod 60) and its coherence."""
    n = ui.shape[0]
    x = (ui - ui.mean()) * hann2(n)
    P = np.abs(np.fft.fft2(x, s=(4 * n, 4 * n))) ** 2
    fy = np.fft.fftfreq(4 * n)[:, None]
    fx = np.fft.fftfreq(4 * n)[None, :]
    th = np.arctan2(fy, fx)
    ring = np.abs(np.hypot(fy, fx) - 1 / LAM) < 0.25 / LAM
    z = np.sum(P[ring] * np.exp(6j * th[ring])) / np.sum(P[ring])
    return float(np.degrees(np.angle(z)) / 6), float(abs(z))


def shift(a, b):
    """Displacement (dy, dx) of pattern b relative to a by phase correlation, sub-unit parabolic peak."""
    n = a.shape[0]
    w = hann2(n)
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
    return float(dy), float(dx)


def pattern_class(ui):
    """bands, honeycomb (a hexagonal lattice), other or none from the windowed interior spectrum (balance of the second and third peaks)."""
    if ui.std() < 0.1:
        return "none", [0.0, 0.0]
    pk = spectrum_peaks(ui, 3)
    p0 = pk[0][1]
    b2, b3 = pk[1][1] / p0, pk[2][1] / p0
    if b2 < 0.3:
        return "bands", [round(b2, 3), round(b3, 3)]
    ks = [p[0] for p in pk]
    clos = min(np.linalg.norm(ks[0] + s2 * ks[1] + s3 * ks[2]) for s2 in (1, -1) for s3 in (1, -1)) * LAM
    if b3 >= 0.3 and clos < 0.25:
        return "honeycomb", [round(b2, 3), round(b3, 3)]
    return "other", [round(b2, 3), round(b3, 3)]
