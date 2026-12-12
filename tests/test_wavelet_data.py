"""Tests for the wavelet transform, synthetic data and features."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ecg_wavelet.data import (  # noqa: E402
    BEAT_LENGTH,
    CLASS_NAMES,
    generate_dataset,
    stratified_split,
)
from ecg_wavelet.features import (  # noqa: E402
    StandardScaler,
    extract_features,
    feature_names,
)
from ecg_wavelet.wavelet import (  # noqa: E402
    dwt,
    idwt,
    relative_subband_energies,
    subband_energies,
    wavedec,
    waverec,
)


class TestWavelet(unittest.TestCase):
    def test_haar_reconstruction_exact(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=256)
        coeffs = wavedec(x, levels=5, wavelet="haar")
        np.testing.assert_allclose(waverec(coeffs, "haar"), x, atol=1e-10)

    def test_db2_reconstruction_exact(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=256)
        coeffs = wavedec(x, levels=4, wavelet="db2")
        np.testing.assert_allclose(waverec(coeffs, "db2"), x, atol=1e-10)

    def test_energy_preserved_parseval(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=256)
        for wavelet in ("haar", "db2"):
            coeffs = wavedec(x, levels=5, wavelet=wavelet)
            self.assertAlmostEqual(
                float(np.sum(subband_energies(coeffs))),
                float(np.sum(x ** 2)),
                places=8,
            )

    def test_single_level_roundtrip_and_shapes(self):
        x = np.arange(16, dtype=float)
        approx, detail = dwt(x, "haar")
        self.assertEqual(approx.shape, (8,))
        self.assertEqual(detail.shape, (8,))
        np.testing.assert_allclose(idwt(approx, detail, "haar"), x, atol=1e-12)

    def test_constant_signal_has_zero_detail(self):
        coeffs = wavedec(np.ones(64), levels=3, wavelet="haar")
        for detail in coeffs[1:]:
            np.testing.assert_allclose(detail, 0.0, atol=1e-12)

    def test_relative_energies_sum_to_one(self):
        rng = np.random.default_rng(3)
        coeffs = wavedec(rng.normal(size=128), levels=4, wavelet="haar")
        self.assertAlmostEqual(
            float(np.sum(relative_subband_energies(coeffs))), 1.0, places=10
        )

    def test_non_power_of_two_length_roundtrip(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=200)
        coeffs = wavedec(x, levels=3, wavelet="haar")
        rec = waverec(coeffs, "haar", original_length=200)
        np.testing.assert_allclose(rec, x, atol=1e-10)

    def test_unknown_wavelet_rejected(self):
        with self.assertRaises(ValueError):
            wavedec(np.zeros(16), levels=2, wavelet="not-a-wavelet")


class TestSyntheticData(unittest.TestCase):
    def test_dataset_shapes_and_labels(self):
        ds = generate_dataset(n_beats=500, seed=11)
        self.assertEqual(ds.beats.shape, (500, BEAT_LENGTH))
        self.assertEqual(ds.labels.shape, (500,))
        self.assertTrue(set(np.unique(ds.labels)) <= set(range(len(CLASS_NAMES))))
        self.assertTrue(np.all(np.isfinite(ds.beats)))
        self.assertTrue(np.all(ds.rr_pre_s >= 0.30))
        self.assertTrue(np.all(ds.rr_post_s >= 0.30))

    def test_class_balance_mild_imbalance(self):
        ds = generate_dataset(n_beats=6000, seed=42)
        counts = ds.class_counts()
        self.assertEqual(counts["Normal"], 2400)
        for name in ("PVC", "PAC", "LBBB", "RBBB"):
            self.assertEqual(counts[name], 900)

    def test_determinism_with_seed(self):
        a = generate_dataset(n_beats=200, seed=99)
        b = generate_dataset(n_beats=200, seed=99)
        np.testing.assert_array_equal(a.beats, b.beats)
        np.testing.assert_array_equal(a.labels, b.labels)
        c = generate_dataset(n_beats=200, seed=100)
        self.assertFalse(np.allclose(a.beats, c.beats))

    def test_stratified_split_sizes_and_disjointness(self):
        ds = generate_dataset(n_beats=1000, seed=5)
        train, val, test = stratified_split(ds, (0.6, 0.2, 0.2), seed=3)
        self.assertEqual((len(train), len(val), len(test)), (600, 200, 200))
        # Stratification: Normal is 40% everywhere (within rounding).
        for part in (train, val, test):
            frac = part.class_counts()["Normal"] / len(part)
            self.assertAlmostEqual(frac, 0.40, delta=0.02)
        # No beat object is shared: total counts add back up.
        total = sum(
            part.class_counts()[name]
            for part in (train, val, test)
            for name in [CLASS_NAMES[0]]
        )
        self.assertEqual(total, ds.class_counts()["Normal"])


class TestFeatures(unittest.TestCase):
    def test_feature_matrix_shape_and_names(self):
        ds = generate_dataset(n_beats=60, seed=8)
        x = extract_features(ds.beats, ds.rr_pre_s, ds.rr_post_s)
        self.assertEqual(x.shape[0], 60)
        self.assertEqual(x.shape[1], len(feature_names()))
        self.assertTrue(np.all(np.isfinite(x)))

    def test_feature_extraction_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            extract_features(np.zeros((4, 10)), np.ones(4), np.ones(4))

    def test_scaler_uses_training_statistics(self):
        rng = np.random.default_rng(6)
        x_train = rng.normal(loc=5.0, scale=2.0, size=(200, 4))
        scaler = StandardScaler()
        z = scaler.fit_transform(x_train)
        np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(z.std(axis=0), 1.0, atol=1e-10)
        # Transforming new data must reuse the training mean/scale.
        np.testing.assert_allclose(
            scaler.transform(x_train[:1]),
            (x_train[:1] - scaler.mean_) / scaler.scale_,
        )

    def test_scaler_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            StandardScaler().transform(np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()
