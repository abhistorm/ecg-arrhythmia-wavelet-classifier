"""Discrete wavelet transform implemented from scratch with NumPy.

Two orthonormal filter banks are provided:

* Haar -- the simplest wavelet; its scaling / wavelet filters are
  ``[1, 1] / sqrt(2)`` and ``[1, -1] / sqrt(2)``.
* Daubechies D4 (db2) -- the 4-tap Daubechies filter with two
  vanishing moments, smoother than Haar.

Both use periodised (circular) convolution, which makes the
transform exactly orthonormal for signals whose length is divisible
by ``2 ** levels``: energy is preserved (Parseval) and the inverse
transform reconstructs the signal to floating-point precision.
Signals of other lengths are zero-padded to the next suitable
length by :func:`wavedec` and trimmed back by :func:`waverec` when
the original length is supplied.

No external wavelet library (PyWavelets etc.) is used.
"""

from __future__ import annotations

import numpy as np

_SQRT2 = float(np.sqrt(2.0))
_SQRT3 = float(np.sqrt(3.0))

# Orthonormal low-pass (scaling) filters.  The high-pass (wavelet)
# filter is the quadrature mirror: g[k] = (-1)^k * h[L - 1 - k].
_FILTERS: dict[str, np.ndarray] = {
    "haar": np.array([1.0, 1.0]) / _SQRT2,
    # Daubechies D4 / db2.
    "db2": np.array(
        [
            (1.0 + _SQRT3) / (4.0 * _SQRT2),
            (3.0 + _SQRT3) / (4.0 * _SQRT2),
            (3.0 - _SQRT3) / (4.0 * _SQRT2),
            (1.0 - _SQRT3) / (4.0 * _SQRT2),
        ]
    ),
}

SUPPORTED_WAVELETS = tuple(_FILTERS.keys())


def _filter_pair(wavelet: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (low-pass, high-pass) orthonormal filters."""
    try:
        h = _FILTERS[wavelet]
    except KeyError:
        raise ValueError(
            f"unsupported wavelet {wavelet!r}; choose from {SUPPORTED_WAVELETS}"
        ) from None
    signs = np.array([(-1.0) ** k for k in range(len(h))])
    g = signs * h[::-1]
    return h, g


def _downsample_convolve(signal: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Periodised convolution with ``filt`` followed by downsampling by 2.

    ``out[i] = sum_k filt[k] * signal[(2*i + k) mod n]``.
    """
    n = signal.shape[0]
    if n % 2 != 0:
        raise ValueError("signal length must be even for one DWT level")
    out = np.zeros(n // 2, dtype=np.float64)
    for k, coeff in enumerate(filt):
        out += coeff * np.roll(signal, -k)[::2]
    return out


def _upsample_convolve(coeffs: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Adjoint of :func:`_downsample_convolve` (inverse for orthonormal)."""
    n = coeffs.shape[0] * 2
    out = np.zeros(n, dtype=np.float64)
    for k, coeff in enumerate(filt):
        # Place coeff * coeffs[i] at position (2*i + k) mod n.
        idx = (2 * np.arange(coeffs.shape[0]) + k) % n
        np.add.at(out, idx, coeff * coeffs)
    return out


def dwt(signal: np.ndarray, wavelet: str = "haar") -> tuple[np.ndarray, np.ndarray]:
    """One level of the DWT: returns (approximation, detail)."""
    x = np.asarray(signal, dtype=np.float64).ravel()
    h, g = _filter_pair(wavelet)
    return _downsample_convolve(x, h), _downsample_convolve(x, g)


def idwt(approx: np.ndarray, detail: np.ndarray, wavelet: str = "haar") -> np.ndarray:
    """Inverse of one DWT level."""
    h, g = _filter_pair(wavelet)
    a = np.asarray(approx, dtype=np.float64).ravel()
    d = np.asarray(detail, dtype=np.float64).ravel()
    if a.shape != d.shape:
        raise ValueError("approximation and detail must have equal length")
    return _upsample_convolve(a, h) + _upsample_convolve(d, g)


def _padded_length(n: int, levels: int) -> int:
    """Smallest length >= n divisible by 2**levels."""
    step = 2 ** levels
    return int(np.ceil(n / step) * step)


def wavedec(
    signal: np.ndarray, levels: int = 5, wavelet: str = "haar"
) -> list[np.ndarray]:
    """Multi-level wavelet decomposition.

    Returns ``[approx_L, detail_L, detail_{L-1}, ..., detail_1]``
    (coarsest first), mirroring the PyWavelets convention.  The
    signal is zero-padded to a length divisible by ``2 ** levels``
    when needed; use :func:`waverec` with ``original_length`` to
    invert exactly.
    """
    if levels < 1:
        raise ValueError("levels must be >= 1")
    x = np.asarray(signal, dtype=np.float64).ravel()
    padded = _padded_length(len(x), levels)
    if padded != len(x):
        x = np.pad(x, (0, padded - len(x)))
    details: list[np.ndarray] = []
    approx = x
    for _ in range(levels):
        approx, detail = dwt(approx, wavelet)
        details.append(detail)
    return [approx] + details[::-1]


def waverec(
    coeffs: list[np.ndarray],
    wavelet: str = "haar",
    original_length: int | None = None,
) -> np.ndarray:
    """Invert :func:`wavedec` back to a time-domain signal."""
    if len(coeffs) < 2:
        raise ValueError("coeffs must contain an approximation and >=1 detail")
    approx = np.asarray(coeffs[0], dtype=np.float64)
    for detail in coeffs[1:]:
        approx = idwt(approx, np.asarray(detail, dtype=np.float64), wavelet)
    if original_length is not None:
        approx = approx[:original_length]
    return approx


def subband_energies(coeffs: list[np.ndarray]) -> np.ndarray:
    """Energy (sum of squares) of each subband in a decomposition."""
    return np.array([float(np.sum(np.asarray(c) ** 2)) for c in coeffs])


def relative_subband_energies(coeffs: list[np.ndarray]) -> np.ndarray:
    """Subband energies normalised to sum to 1 (zeros if no energy)."""
    energies = subband_energies(coeffs)
    total = energies.sum()
    if total <= 0:
        return np.zeros_like(energies)
    return energies / total
