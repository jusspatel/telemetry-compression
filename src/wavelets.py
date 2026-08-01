# src/wavelets.py

import numpy as np
import pywt

from src.config import (
    WAVELET,
    DWT_LEVEL,
    THRESHOLD_METHOD,
    THRESHOLD_VALUE
)


# ============================================================
# DWT Decomposition
# ============================================================

def decompose_window(window: np.ndarray):
    """
    Perform DWT on each telemetry channel independently.

    Parameters
    ----------
    window : ndarray
        Shape: (WINDOW_SIZE, NUM_CHANNELS)

    Returns
    -------
    list
        Nested list of wavelet coefficients.
        coeffs[channel][level]
    """

    coeffs = []

    for ch in range(window.shape[1]):

        channel_coeffs = pywt.wavedec(
            data=window[:, ch],
            wavelet=WAVELET,
            level=DWT_LEVEL
        )

        coeffs.append(channel_coeffs)

    return coeffs


# ============================================================
# Thresholding
# ============================================================

def threshold_coefficients(coeffs):
    """
    Apply thresholding to detail coefficients only.

    Approximation coefficients are preserved.
    """

    compressed = []

    for channel_coeffs in coeffs:

        output = [channel_coeffs[0]]

        for detail in channel_coeffs[1:]:

            output.append(
                pywt.threshold(
                    detail,
                    value=THRESHOLD_VALUE,
                    mode=THRESHOLD_METHOD
                )
            )

        compressed.append(output)

    return compressed


# ============================================================
# Flatten Coefficients
# ============================================================

def flatten_coefficients(coeffs):
    """
    Convert nested coefficient lists into one flat vector.

    Returns
    -------
    flat_vector : ndarray
    shapes : list
        Original coefficient shapes for reconstruction.
    """

    flat = []
    shapes = []

    for channel in coeffs:

        channel_shapes = []

        for arr in channel:

            channel_shapes.append(arr.shape)
            flat.extend(arr)

        shapes.append(channel_shapes)

    return np.asarray(flat, dtype=np.float32), shapes


# ============================================================
# Unflatten Coefficients
# ============================================================

def unflatten_coefficients(flat_vector, shapes):
    """
    Restore nested coefficient structure.

    Parameters
    ----------
    flat_vector : ndarray
    shapes : list

    Returns
    -------
    coeffs : list
    """

    coeffs = []

    idx = 0

    for channel_shapes in shapes:

        channel = []

        for shape in channel_shapes:

            size = np.prod(shape)

            arr = flat_vector[idx:idx + size].reshape(shape)

            channel.append(arr)

            idx += size

        coeffs.append(channel)

    return coeffs


# ============================================================
# Inverse DWT
# ============================================================

def reconstruct_window(coeffs, window_size):
    """
    Reconstruct telemetry window from wavelet coefficients.

    Parameters
    ----------
    coeffs : list
    window_size : int

    Returns
    -------
    ndarray
        Shape: (window_size, num_channels)
    """

    reconstructed = []

    for channel_coeffs in coeffs:

        signal = pywt.waverec(
            channel_coeffs,
            wavelet=WAVELET
        )

        reconstructed.append(signal[:window_size])

    return np.stack(reconstructed, axis=1)


# ============================================================
# Compression Statistics
# ============================================================

def count_nonzero_coefficients(coeffs):
    """
    Count total and non-zero coefficients.
    """

    total = 0
    nonzero = 0

    for channel in coeffs:

        for level in channel:

            total += level.size
            nonzero += np.count_nonzero(level)

    return total, nonzero


def compression_ratio(coeffs):
    """
    Compute compression ratio after thresholding.
    """

    total, nonzero = count_nonzero_coefficients(coeffs)

    if nonzero == 0:
        return np.inf

    return total / nonzero


def sparsity(coeffs):
    """
    Percentage of coefficients removed.
    """

    total, nonzero = count_nonzero_coefficients(coeffs)

    return 1.0 - (nonzero / total)