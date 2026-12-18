"""sheet_kernel.py: the coupling kernel K of the sheet, a difference of Gaussians (a 'Mexican hat').

Methods: Coupling. K(d) = [G_e(d) - G_i(d)] / A, with G_e and G_i Gaussians of standard deviation sigma_e = 3 and sigma_i = 6
units, each normalised to unit sum over a 49 x 49 window, so that K sums to zero. A is the peak modulus of the Fourier
transform of G_e - G_i zero-padded to 512 x 512, so that the loop gain g is the gain at the critical wavevector.

    dog_kernel_fine()   returns (K, ratio), where ratio is the peak of the transform on the 49 x 49 grid over the peak of the
                        finely sampled transform (the factor by which a normalisation on the coarse grid would overstate g).

Used by opensheet.py (every simulation) and by experiments/two_scale/q2s_run.py and figures/figS08c_two_scale.py.
Inputs: none. Outputs: none. It is imported, not run.
"""
import numpy as np
from numpy.fft import fft2

KSIZE = 49                     # truncated kernel size (about 2.4 wavelengths)
SE, SI = 3.0, 6.0              # standard deviations of the excitatory and inhibitory Gaussians, in units


def dog_kernel_fine(n=KSIZE, se=SE, si=SI, nfine=512):
    """Truncated difference of Gaussians, normalised so that the peak of its continuous Fourier transform (zero-padded to
    nfine x nfine) is one. Returns (kernel, ratio)."""
    x = np.arange(n) - n // 2
    Xg, Yg = np.meshgrid(x, x, indexing="ij")
    r2 = Xg ** 2 + Yg ** 2
    ge = np.exp(-r2 / (2 * se ** 2)); ge /= ge.sum()
    gi = np.exp(-r2 / (2 * si ** 2)); gi /= gi.sum()
    K = ge - gi
    big = np.zeros((nfine, nfine)); big[:n, :n] = K
    fine_peak = np.abs(fft2(big)).max()
    coarse_peak = np.abs(fft2(K)).max()
    return K / fine_peak, float(fine_peak / coarse_peak)
