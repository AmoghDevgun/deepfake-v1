"""PRNU (Photo Response Non-Uniformity) noise extraction.

Implements the sensor-noise fingerprinting technique from Lukáš et al.
("Digital camera identification from sensor pattern noise", 2006).

Pipeline:
  1. Convert to greyscale float
  2. Wavelet-based denoising (BayesShrink)
  3. Noise residual = original − denoised
  4. Zero-mean normalisation
"""

from __future__ import annotations

import numpy as np
import pywt
from scipy.signal import wiener


def _bayes_shrink_threshold(detail_coeffs: np.ndarray, sigma_noise: float) -> float:
    """Compute the BayesShrink soft-threshold for a wavelet sub-band."""
    sigma_detail_sq = max(np.mean(detail_coeffs ** 2) - sigma_noise ** 2, 0.0)
    if sigma_detail_sq < 1e-10:
        return float(np.max(np.abs(detail_coeffs)))
    return sigma_noise ** 2 / np.sqrt(sigma_detail_sq)


def _soft_threshold(data: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(data) * np.maximum(np.abs(data) - threshold, 0.0)


def denoise_wavelet(
    image_gray: np.ndarray,
    wavelet: str = "db4",
    levels: int = 4,
) -> np.ndarray:
    """Wavelet-based denoising with BayesShrink thresholding.

    Parameters
    ----------
    image_gray : 2-D float array (values in [0, 255])
    wavelet    : wavelet family name
    levels     : number of decomposition levels

    Returns
    -------
    denoised : same shape as input
    """
    coeffs = pywt.wavedec2(image_gray, wavelet, level=levels)

    # Estimate noise sigma from the finest-scale diagonal detail band
    finest_diag = coeffs[-1][2]  # HH at finest level
    sigma_noise = np.median(np.abs(finest_diag)) / 0.6745

    # Shrink all detail sub-bands
    new_coeffs = [coeffs[0]]
    for level_detail in coeffs[1:]:
        shrunk = []
        for subband in level_detail:
            thr = _bayes_shrink_threshold(subband, sigma_noise)
            shrunk.append(_soft_threshold(subband, thr))
        new_coeffs.append(tuple(shrunk))

    return pywt.waverec2(new_coeffs, wavelet)[: image_gray.shape[0], : image_gray.shape[1]]


def extract_noise_residual(
    image_gray: np.ndarray,
    wavelet: str = "db4",
    levels: int = 4,
) -> np.ndarray:
    """Extract the PRNU noise residual from a greyscale image.

    Returns a zero-mean noise pattern of the same shape.
    """
    denoised = denoise_wavelet(image_gray, wavelet, levels)
    noise = image_gray - denoised
    noise -= noise.mean()
    return noise


def extract_prnu(
    image_gray: np.ndarray,
    wavelet: str = "db4",
    levels: int = 4,
    wiener_size: int = 3,
) -> np.ndarray:
    """Extract a PRNU fingerprint estimate.

    Applies Wiener filtering to the noise residual for a cleaner
    sensor-pattern estimate.
    """
    noise = extract_noise_residual(image_gray, wavelet, levels)
    prnu = wiener(noise, mysize=wiener_size)
    return prnu
