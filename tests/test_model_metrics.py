"""Tests for the MLP, baselines and metrics (hand-computed cases)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ecg_wavelet.baseline import (  # noqa: E402
    NearestCentroidClassifier,
    TemplateCorrelationClassifier,
)
from ecg_wavelet.metrics import (  # noqa: E402
    accuracy,
    binary_auc,
    confusion_matrix,
    macro_f1,
    one_vs_rest_auc,
    per_class_precision_recall_f1,
)
from ecg_wavelet.model import MLPClassifier, softmax  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_accuracy_hand_computed(self):
        self.assertAlmostEqual(
            accuracy(np.array([0, 1, 2, 2]), np.array([0, 1, 1, 2])), 0.75
        )

    def test_confusion_matrix_hand_computed(self):
        y_true = np.array([0, 0, 1, 1, 2])
        y_pred = np.array([0, 1, 1, 1, 0])
        expected = np.array([[1, 1, 0], [0, 2, 0], [1, 0, 0]])
        np.testing.assert_array_equal(
            confusion_matrix(y_true, y_pred, 3), expected
        )

    def test_precision_recall_f1_hand_computed(self):
        # Class 0: TP=1, predicted 2, support 2 -> P=R=F1=0.5
        # Class 1: TP=2, predicted 3, support 2 -> P=2/3, R=1, F1=0.8
        # Class 2: TP=0 -> all zero.
        y_true = np.array([0, 0, 1, 1, 2])
        y_pred = np.array([0, 1, 1, 1, 0])
        precision, recall, f1, support = per_class_precision_recall_f1(
            y_true, y_pred, 3
        )
        np.testing.assert_allclose(precision, [0.5, 2 / 3, 0.0])
        np.testing.assert_allclose(recall, [0.5, 1.0, 0.0])
        np.testing.assert_allclose(f1, [0.5, 0.8, 0.0])
        np.testing.assert_array_equal(support, [2, 2, 1])
        self.assertAlmostEqual(macro_f1(y_true, y_pred, 3), (0.5 + 0.8) / 3)

    def test_perfect_predictions(self):
        y = np.array([0, 1, 2, 3, 4, 4])
        self.assertEqual(accuracy(y, y), 1.0)
        self.assertEqual(macro_f1(y, y, 5), 1.0)

    def test_binary_auc_hand_computed(self):
        # Perfect separation, reversed separation, and all ties.
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(binary_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(binary_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
        self.assertAlmostEqual(binary_auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)
        # One tie pair out of four comparisons: AUC = 3.5 / 4.
        self.assertAlmostEqual(
            binary_auc(y, np.array([0.1, 0.8, 0.8, 0.9])), 0.875
        )

    def test_one_vs_rest_auc_perfect(self):
        y = np.array([0, 1, 2])
        probs = np.eye(3)
        aucs, macro = one_vs_rest_auc(y, probs, 3)
        np.testing.assert_allclose(aucs, [1.0, 1.0, 1.0])
        self.assertAlmostEqual(macro, 1.0)


class TestMLP(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        probs = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 999.0, 0.0]]))
        np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0], atol=1e-12)
        self.assertTrue(np.all(np.isfinite(probs)))

    def test_forward_shapes(self):
        model = MLPClassifier(input_dim=10, hidden_dims=(16, 8), n_classes=5)
        x = np.random.default_rng(0).normal(size=(7, 10))
        probs = model.predict_proba(x)
        self.assertEqual(probs.shape, (7, 5))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(7), atol=1e-10)
        self.assertEqual(model.predict(x).shape, (7,))

    def test_gradient_matches_numerical(self):
        # Central finite differences on a few parameters of a tiny net.
        rng = np.random.default_rng(1)
        model = MLPClassifier(input_dim=4, hidden_dims=(5,), n_classes=3,
                              weight_decay=0.01, seed=3)
        x = rng.normal(size=(6, 4))
        y = rng.integers(0, 3, size=6)
        grad_w, grad_b = model._gradients(x, y)
        eps = 1e-6
        for layer, idx in [(0, (0, 0)), (0, (3, 4)), (1, (2, 1))]:
            original = model.weights[layer][idx]
            model.weights[layer][idx] = original + eps
            loss_plus = model.loss(x, y)
            model.weights[layer][idx] = original - eps
            loss_minus = model.loss(x, y)
            model.weights[layer][idx] = original
            numeric = (loss_plus - loss_minus) / (2 * eps)
            self.assertAlmostEqual(grad_w[layer][idx], numeric, delta=1e-5)
        original = model.biases[0][2]
        model.biases[0][2] = original + eps
        loss_plus = model.loss(x, y)
        model.biases[0][2] = original - eps
        loss_minus = model.loss(x, y)
        model.biases[0][2] = original
        self.assertAlmostEqual(
            grad_b[0][2], (loss_plus - loss_minus) / (2 * eps), delta=1e-5
        )

    def test_training_reduces_loss_and_learns(self):
        # Well-separated synthetic blobs: the MLP should fit them.
        rng = np.random.default_rng(2)
        centres = rng.normal(scale=3.0, size=(5, 8))
        y = np.repeat(np.arange(5), 120)
        x = centres[y] + rng.normal(scale=0.6, size=(600, 8))
        model = MLPClassifier(input_dim=8, hidden_dims=(32, 16), n_classes=5,
                              learning_rate=5e-3, seed=4)
        history = model.fit(x, y, x, y, epochs=60, batch_size=32, patience=60)
        self.assertLess(history.train_loss[-1], history.train_loss[0])
        self.assertGreater(accuracy(y, model.predict(x)), 0.95)

    def test_training_deterministic_with_seed(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(100, 6))
        y = rng.integers(0, 5, size=100)
        preds = []
        for _ in range(2):
            model = MLPClassifier(input_dim=6, hidden_dims=(16,), n_classes=5,
                                  seed=9)
            model.fit(x, y, epochs=5, batch_size=25)
            preds.append(model.predict_proba(x))
        np.testing.assert_allclose(preds[0], preds[1], atol=1e-12)


class TestBaselines(unittest.TestCase):
    def test_nearest_centroid_separable_data(self):
        rng = np.random.default_rng(0)
        centres = np.eye(5, 6) * 6.0
        y = np.repeat(np.arange(5), 40)
        x = centres[y] + rng.normal(scale=0.3, size=(200, 6))
        clf = NearestCentroidClassifier(n_classes=5).fit(x, y)
        self.assertEqual(accuracy(y, clf.predict(x)), 1.0)
        np.testing.assert_allclose(
            clf.predict_proba(x).sum(axis=1), np.ones(200), atol=1e-10
        )

    def test_nearest_centroid_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            NearestCentroidClassifier().predict(np.zeros((2, 3)))

    def test_template_correlation_recovers_templates(self):
        rng = np.random.default_rng(1)
        t = np.linspace(0, 4 * np.pi, 64)
        templates = np.array([np.sin(t + phase) for phase in np.linspace(0, 3, 5)])
        y = np.repeat(np.arange(5), 20)
        beats = templates[y] + rng.normal(scale=0.05, size=(100, 64))
        clf = TemplateCorrelationClassifier(n_classes=5).fit(beats, y)
        self.assertEqual(accuracy(y, clf.predict(beats)), 1.0)


if __name__ == "__main__":
    unittest.main()
