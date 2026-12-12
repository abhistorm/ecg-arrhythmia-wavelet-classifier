"""Synthetic ECG beat generation.

ALL DATA IN THIS PROJECT IS SYNTHETIC.  Beats are simulated from
Gaussian wave-component templates (P / Q / R / S / T) with per-beat
jitter, baseline wander and noise.  No real patient data is used
anywhere, and nothing produced here is a diagnostic device or a
medical claim.  This is a research / education simulation only.

Beat classes
------------
0 Normal : narrow QRS, upright P and T, regular RR intervals.
1 PVC    : premature ventricular contraction -- no preceding P wave,
           wide bizarre QRS, discordant (inverted) T wave, short
           preceding RR and a compensatory pause afterwards.
2 PAC    : premature atrial contraction -- early, abnormal P wave,
           narrow (near-normal) QRS, short preceding RR.
3 LBBB   : left bundle branch block -- broad monophasic R wave,
           absent septal Q, discordant T wave, regular RR.
4 RBBB   : right bundle branch block -- rsR' ("rabbit ear") QRS,
           wide terminal R', regular RR.

The templates are intentionally made to overlap through jitter in
amplitude, width, timing, RR intervals, baseline wander and noise,
so the classification problem is not trivially separable.  Even so,
synthetic templates are far cleaner and better separated than real
ECG, so any accuracy measured here is optimistic and must not be
read as clinical performance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLASS_NAMES: list[str] = ["Normal", "PVC", "PAC", "LBBB", "RBBB"]
N_CLASSES = len(CLASS_NAMES)
SAMPLE_RATE_HZ = 250
BEAT_LENGTH = 256  # samples, ~1.024 s at 250 Hz, R peak near centre
R_PEAK_INDEX = 128


@dataclass(frozen=True)
class WaveComponent:
    """One Gaussian wave component of a beat template.

    Attributes:
        centre_ms: Centre relative to the R peak, in milliseconds.
        amplitude: Peak amplitude in millivolt-like arbitrary units.
        width_ms: Gaussian sigma in milliseconds.
    """

    centre_ms: float
    amplitude: float
    width_ms: float


@dataclass(frozen=True)
class ClassTemplate:
    """Morphology template and RR-interval model for one beat class."""

    name: str
    components: tuple[WaveComponent, ...]
    rr_pre_mean_s: float
    rr_pre_std_s: float
    rr_post_mean_s: float
    rr_post_std_s: float


# Morphology templates.  Amplitudes are in arbitrary mV-like units.
TEMPLATES: tuple[ClassTemplate, ...] = (
    ClassTemplate(
        name="Normal",
        components=(
            WaveComponent(-170, 0.16, 22),   # P
            WaveComponent(-22, -0.13, 8),    # Q
            WaveComponent(0, 1.00, 11),      # R
            WaveComponent(24, -0.27, 9),     # S
            WaveComponent(285, 0.32, 38),    # T
        ),
        rr_pre_mean_s=0.86, rr_pre_std_s=0.11,
        rr_post_mean_s=0.86, rr_post_std_s=0.11,
    ),
    ClassTemplate(
        name="PVC",
        components=(
            # No P wave: ventricular origin.
            WaveComponent(-30, -0.18, 20),   # slurred onset
            WaveComponent(0, 1.22, 42),      # wide bizarre R
            WaveComponent(70, -0.38, 28),    # deep terminal S
            WaveComponent(330, -0.46, 58),   # discordant T
        ),
        rr_pre_mean_s=0.58, rr_pre_std_s=0.11,
        rr_post_mean_s=1.16, rr_post_std_s=0.13,
    ),
    ClassTemplate(
        name="PAC",
        components=(
            WaveComponent(-118, 0.09, 17),   # early abnormal P'
            WaveComponent(-21, -0.11, 8),    # Q
            WaveComponent(0, 0.96, 12),      # narrow R
            WaveComponent(23, -0.24, 9),     # S
            WaveComponent(278, 0.29, 36),    # T
        ),
        rr_pre_mean_s=0.64, rr_pre_std_s=0.11,
        rr_post_mean_s=0.92, rr_post_std_s=0.12,
    ),
    ClassTemplate(
        name="LBBB",
        components=(
            WaveComponent(-175, 0.15, 22),   # P
            WaveComponent(-28, 0.55, 30),    # broad upstroke, no Q
            WaveComponent(18, 1.05, 36),     # broad monophasic R
            WaveComponent(88, -0.16, 26),    # shallow terminal dip
            WaveComponent(320, -0.24, 52),   # discordant T
        ),
        rr_pre_mean_s=0.88, rr_pre_std_s=0.11,
        rr_post_mean_s=0.88, rr_post_std_s=0.11,
    ),
    ClassTemplate(
        name="RBBB",
        components=(
            WaveComponent(-172, 0.15, 22),   # P
            WaveComponent(-34, 0.58, 13),    # r
            WaveComponent(-4, -0.32, 12),    # S
            WaveComponent(42, 0.98, 20),     # R' (rabbit ear)
            WaveComponent(300, -0.14, 44),   # mildly discordant T
        ),
        rr_pre_mean_s=0.87, rr_pre_std_s=0.11,
        rr_post_mean_s=0.87, rr_post_std_s=0.11,
    ),
)

# Mild class imbalance, as in ambulatory recordings where normal
# beats dominate.  Proportions need not sum to 1; they are normalised.
DEFAULT_CLASS_PROPORTIONS = np.array([0.40, 0.15, 0.15, 0.15, 0.15])


@dataclass
class SyntheticDataset:
    """Container for generated beats and their metadata."""

    beats: np.ndarray       # (n, BEAT_LENGTH) float64
    labels: np.ndarray      # (n,) int64 in [0, N_CLASSES)
    rr_pre_s: np.ndarray    # (n,) seconds since previous R peak
    rr_post_s: np.ndarray   # (n,) seconds until next R peak
    sample_rate_hz: int = SAMPLE_RATE_HZ

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def class_counts(self) -> dict[str, int]:
        """Return {class name: count} for every class."""
        counts = np.bincount(self.labels, minlength=N_CLASSES)
        return {CLASS_NAMES[i]: int(counts[i]) for i in range(N_CLASSES)}


def _render_beat(
    template: ClassTemplate,
    rng: np.random.Generator,
    noise_std: float,
) -> np.ndarray:
    """Render one jittered, noisy beat from a class template."""
    t_ms = (np.arange(BEAT_LENGTH) - R_PEAK_INDEX) * (1000.0 / SAMPLE_RATE_HZ)
    beat = np.zeros(BEAT_LENGTH, dtype=np.float64)

    # Whole-beat ("subject / lead placement") variation.
    global_amp = float(np.exp(rng.normal(0.0, 0.16)))
    global_width = float(np.exp(rng.normal(0.0, 0.14)))
    global_shift_ms = float(rng.normal(0.0, 6.0))

    for comp in template.components:
        # Per-component jitter.  T and P waves vary more than the QRS,
        # which creates realistic overlap between classes (e.g. a
        # discordant T that happens to be small or upright).
        is_qrs = abs(comp.centre_ms) < 100
        amp_sigma = 0.16 if is_qrs else 0.38
        amp = comp.amplitude * float(np.exp(rng.normal(0.0, amp_sigma)))
        if not is_qrs and rng.random() < 0.04:
            # Occasionally a P/T wave is nearly absent or flips sign,
            # as happens with axis / lead variation in real traces.
            amp *= float(rng.normal(0.0, 0.4))
        width = comp.width_ms * global_width * float(np.exp(rng.normal(0.0, 0.20)))
        width = max(width, 3.0)
        centre = comp.centre_ms + global_shift_ms + float(
            rng.normal(0.0, 7.0 if is_qrs else 16.0)
        )
        beat += amp * np.exp(-0.5 * ((t_ms - centre) / width) ** 2)

    beat *= global_amp

    # Baseline wander: slow sinusoid with random phase / frequency.
    wander_amp = float(rng.uniform(0.02, 0.11))
    wander_hz = float(rng.uniform(0.15, 0.55))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    t_s = np.arange(BEAT_LENGTH) / SAMPLE_RATE_HZ
    beat += wander_amp * np.sin(2.0 * np.pi * wander_hz * t_s + phase)
    beat += float(rng.normal(0.0, 0.03))  # DC offset

    # Muscle noise: smoothed (coloured) noise plus white sensor noise.
    white = rng.normal(0.0, 1.0, BEAT_LENGTH)
    kernel = np.array([0.25, 0.5, 0.25])
    muscle = np.convolve(np.pad(white, 1, mode="edge"), kernel, mode="valid")
    muscle /= np.std(muscle) + 1e-12
    beat += muscle * noise_std * 0.7
    beat += rng.normal(0.0, noise_std * 0.7, BEAT_LENGTH)
    return beat


def generate_dataset(
    n_beats: int = 6000,
    seed: int = 42,
    noise_std: float = 0.045,
    class_proportions: np.ndarray | None = None,
) -> SyntheticDataset:
    """Generate a synthetic beat dataset with a fixed seed.

    Args:
        n_beats: Total number of beats to generate.
        seed: Seed for the NumPy random generator (deterministic).
        noise_std: Scale of the added muscle / sensor noise.
        class_proportions: Optional per-class proportions; defaults
            to a mild imbalance with Normal beats most frequent.

    Returns:
        A :class:`SyntheticDataset` with shuffled beat order.
    """
    if n_beats <= 0:
        raise ValueError("n_beats must be positive")
    rng = np.random.default_rng(seed)
    props = (
        DEFAULT_CLASS_PROPORTIONS.copy()
        if class_proportions is None
        else np.asarray(class_proportions, dtype=np.float64)
    )
    if props.shape != (N_CLASSES,) or np.any(props < 0) or props.sum() <= 0:
        raise ValueError("class_proportions must be 5 non-negative weights")
    props = props / props.sum()

    # Deterministic class counts (largest remainder), then shuffle.
    raw = props * n_beats
    counts = np.floor(raw).astype(int)
    remainder = n_beats - int(counts.sum())
    order = np.argsort(-(raw - counts))
    for i in range(remainder):
        counts[order[i % N_CLASSES]] += 1
    labels = np.repeat(np.arange(N_CLASSES), counts)

    beats = np.empty((n_beats, BEAT_LENGTH), dtype=np.float64)
    rr_pre = np.empty(n_beats, dtype=np.float64)
    rr_post = np.empty(n_beats, dtype=np.float64)
    for idx, label in enumerate(labels):
        template = TEMPLATES[int(label)]
        beats[idx] = _render_beat(template, rng, noise_std)
        rr_pre[idx] = max(
            0.30, rng.normal(template.rr_pre_mean_s, template.rr_pre_std_s)
        )
        rr_post[idx] = max(
            0.30, rng.normal(template.rr_post_mean_s, template.rr_post_std_s)
        )

    perm = rng.permutation(n_beats)
    return SyntheticDataset(
        beats=beats[perm],
        labels=labels[perm],
        rr_pre_s=rr_pre[perm],
        rr_post_s=rr_post[perm],
    )


def stratified_split(
    dataset: SyntheticDataset,
    fractions: tuple[float, float, float] = (0.60, 0.20, 0.20),
    seed: int = 123,
) -> tuple[SyntheticDataset, SyntheticDataset, SyntheticDataset]:
    """Split into stratified train / validation / test subsets.

    Stratification is per class, so every split preserves the class
    proportions of the full dataset.  The split is deterministic for
    a given seed and the three subsets are disjoint.
    """
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must be three values summing to 1")
    rng = np.random.default_rng(seed)
    parts: list[list[int]] = [[], [], []]
    for label in range(N_CLASSES):
        idx = np.flatnonzero(dataset.labels == label)
        idx = idx[rng.permutation(len(idx))]
        n_train = int(round(fractions[0] * len(idx)))
        n_val = int(round(fractions[1] * len(idx)))
        parts[0].extend(idx[:n_train].tolist())
        parts[1].extend(idx[n_train:n_train + n_val].tolist())
        parts[2].extend(idx[n_train + n_val:].tolist())

    def _subset(indices: list[int]) -> SyntheticDataset:
        arr = np.array(sorted(indices), dtype=int)
        # Shuffle within the split so mini-batches see mixed classes.
        arr = arr[rng.permutation(len(arr))]
        return SyntheticDataset(
            beats=dataset.beats[arr],
            labels=dataset.labels[arr],
            rr_pre_s=dataset.rr_pre_s[arr],
            rr_post_s=dataset.rr_post_s[arr],
            sample_rate_hz=dataset.sample_rate_hz,
        )

    return _subset(parts[0]), _subset(parts[1]), _subset(parts[2])
