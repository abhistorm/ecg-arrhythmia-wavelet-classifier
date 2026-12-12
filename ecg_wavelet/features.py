"""Feature extraction: wavelet subband statistics + morphology + RR.

Each 256-sample beat is summarised by a fixed-length vector:

* Haar DWT (5 levels) and db2 DWT (4 levels): for every subband,
  relative energy, log energy, mean absolute coefficient, standard
  deviation and max absolute coefficient.  Wavelet energies localise
  the QRS complex in scale: a narrow QRS puts energy into fine
  detail bands, a wide QRS (PVC / bundle branch block) shifts it to
  coarser bands, and the T wave dominates the approximation.
* Morphology: R amplitude, S depth, QRS width estimate, areas and
  extrema in P / QRS / T windows, max up/down slopes, zero crossings.
* Rhythm: preceding and following RR intervals and their ratio --
  the key cue for premature beats (PVC / PAC).

Features are standardised with training-set statistics only
(:class:`StandardScaler`), never with validation/test statistics.
"""

from __future__ import annotations

import numpy as np

from .data import BEAT_LENGTH, R_PEAK_INDEX, SAMPLE_RATE_HZ
from .wavelet import wavedec

HAAR_LEVELS = 5
DB2_LEVELS = 4


def _subband_stats(coeffs: list[np.ndarray]) -> list[float]:
    """Relative/log energy and coefficient stats for each subband."""
    energies = np.array([float(np.sum(c ** 2)) for c in coeffs])
    total = energies.sum() + 1e-12
    feats: list[float] = []
    for coeff, energy in zip(coeffs, energies):
        feats.append(float(energy / total))            # relative energy
        feats.append(float(np.log10(energy + 1e-9)))   # log energy
        feats.append(float(np.mean(np.abs(coeff))))    # mean |coeff|
        feats.append(float(np.std(coeff)))             # coeff std
        feats.append(float(np.max(np.abs(coeff))))     # max |coeff|
    return feats


def _window(beat: np.ndarray, start_ms: float, end_ms: float) -> np.ndarray:
    """Samples whose time relative to the R peak is in [start, end) ms."""
    ms_per_sample = 1000.0 / SAMPLE_RATE_HZ
    start = int(round(R_PEAK_INDEX + start_ms / ms_per_sample))
    end = int(round(R_PEAK_INDEX + end_ms / ms_per_sample))
    start = max(0, min(start, BEAT_LENGTH))
    end = max(start + 1, min(end, BEAT_LENGTH))
    return beat[start:end]


def _qrs_width_ms(beat: np.ndarray) -> float:
    """Estimate QRS width: span where |signal| exceeds 25% of peak.

    Searched within +/-160 ms of the R peak.  Wide-QRS classes
    (PVC, LBBB, RBBB) give materially larger widths than narrow-QRS
    classes (Normal, PAC).
    """
    qrs = _window(beat, -160, 200)
    peak = np.max(np.abs(qrs))
    if peak <= 0:
        return 0.0
    above = np.flatnonzero(np.abs(qrs) > 0.25 * peak)
    if len(above) == 0:
        return 0.0
    ms_per_sample = 1000.0 / SAMPLE_RATE_HZ
    return float((above[-1] - above[0] + 1) * ms_per_sample)


def morphology_features(beat: np.ndarray) -> list[float]:
    """Hand-crafted morphology features for one beat."""
    beat = np.asarray(beat, dtype=np.float64)
    p_win = _window(beat, -260, -80)
    qrs_win = _window(beat, -90, 130)
    t_win = _window(beat, 160, 470)
    slopes = np.diff(beat)
    r_amp = float(np.max(_window(beat, -60, 90)))
    s_depth = float(np.min(_window(beat, -60, 130)))
    return [
        r_amp,
        s_depth,
        r_amp - s_depth,                       # peak-to-peak QRS
        _qrs_width_ms(beat),
        float(np.max(p_win)),                  # P amplitude
        float(np.mean(p_win)),
        float(np.min(p_win)),
        float(np.max(t_win)),                  # T amplitude (upright)
        float(np.min(t_win)),                  # T inversion depth
        float(np.mean(t_win)),
        float(np.sum(np.abs(qrs_win))),        # QRS area (abs)
        float(np.sum(qrs_win)),                # QRS signed area
        float(np.sum(np.abs(t_win))),
        float(np.std(beat)),
        float(np.mean(beat)),
        float(np.max(slopes)),                 # max up-slope
        float(np.min(slopes)),                 # max down-slope
        float(np.sum(np.diff(np.signbit(beat - np.mean(beat))))),  # crossings
        float(np.argmax(beat) - R_PEAK_INDEX),  # peak offset from centre
        float(np.argmin(beat) - R_PEAK_INDEX),
    ]


MORPHOLOGY_FEATURE_NAMES = [
    "r_amplitude", "s_depth", "qrs_peak_to_peak", "qrs_width_ms",
    "p_max", "p_mean", "p_min", "t_max", "t_min", "t_mean",
    "qrs_abs_area", "qrs_signed_area", "t_abs_area", "beat_std",
    "beat_mean", "max_upslope", "max_downslope", "zero_crossings",
    "peak_offset", "trough_offset",
]


def extract_features(
    beats: np.ndarray, rr_pre_s: np.ndarray, rr_post_s: np.ndarray
) -> np.ndarray:
    """Extract the full feature matrix for a batch of beats.

    Args:
        beats: Array of shape (n, BEAT_LENGTH).
        rr_pre_s: Preceding RR interval per beat, shape (n,).
        rr_post_s: Following RR interval per beat, shape (n,).

    Returns:
        Float64 array of shape (n, n_features); see
        :func:`feature_names` for the column meanings.
    """
    beats = np.asarray(beats, dtype=np.float64)
    if beats.ndim != 2 or beats.shape[1] != BEAT_LENGTH:
        raise ValueError(f"beats must have shape (n, {BEAT_LENGTH})")
    rr_pre_s = np.asarray(rr_pre_s, dtype=np.float64).ravel()
    rr_post_s = np.asarray(rr_post_s, dtype=np.float64).ravel()
    if not (len(rr_pre_s) == len(rr_post_s) == beats.shape[0]):
        raise ValueError("rr arrays must match the number of beats")

    rows: list[list[float]] = []
    for i in range(beats.shape[0]):
        beat = beats[i]
        # Remove per-beat DC so wavelet energies reflect morphology.
        centred = beat - np.median(beat)
        feats: list[float] = []
        feats.extend(_subband_stats(wavedec(centred, HAAR_LEVELS, "haar")))
        feats.extend(_subband_stats(wavedec(centred, DB2_LEVELS, "db2")))
        feats.extend(morphology_features(beat))
        pre, post = float(rr_pre_s[i]), float(rr_post_s[i])
        feats.extend([pre, post, pre / max(post, 1e-6), post - pre])
        rows.append(feats)
    return np.array(rows, dtype=np.float64)


def feature_names() -> list[str]:
    """Human-readable names for every feature column, in order."""
    names: list[str] = []
    for wavelet, levels in (("haar", HAAR_LEVELS), ("db2", DB2_LEVELS)):
        bands = [f"approx{levels}"] + [f"detail{lv}" for lv in range(levels, 0, -1)]
        for band in bands:
            for stat in ("rel_energy", "log_energy", "mean_abs", "std", "max_abs"):
                names.append(f"{wavelet}_{band}_{stat}")
    names.extend(MORPHOLOGY_FEATURE_NAMES)
    names.extend(["rr_pre_s", "rr_post_s", "rr_ratio", "rr_post_minus_pre"])
    return names


class StandardScaler:
    """Column-wise standardisation fitted on training data only."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "StandardScaler":
        x = np.asarray(x, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        scale = x.std(axis=0)
        # Guard against constant columns.
        self.scale_ = np.where(scale < 1e-8, 1.0, scale)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform")
        return (np.asarray(x, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)
