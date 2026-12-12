"""Nearest-centroid baseline classifier.

The baseline operates in exactly the same standardised feature
space as the MLP, so the comparison isolates the value of the
learned non-linear decision boundary.  Each class is represented by
the mean of its training feature vectors; a test beat is assigned
to the nearest centroid in Euclidean distance.  Soft scores are
derived from negative distances for AUC computation.
"""

from __future__ import annotations

import numpy as np


class NearestCentroidClassifier:
    """Nearest class centroid in standardised feature space."""

    def __init__(self, n_classes: int = 5) -> None:
        self.n_classes = n_classes
        self.centroids_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NearestCentroidClassifier":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=int).ravel()
        if x.shape[0] != len(y):
            raise ValueError("x and y must contain the same number of rows")
        centroids = np.zeros((self.n_classes, x.shape[1]), dtype=np.float64)
        for c in range(self.n_classes):
            members = x[y == c]
            if len(members) == 0:
                raise ValueError(f"class {c} has no training examples")
            centroids[c] = members.mean(axis=0)
        self.centroids_ = centroids
        return self

    def _distances(self, x: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("classifier must be fitted before predicting")
        x = np.asarray(x, dtype=np.float64)
        # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2
        sq = (
            np.sum(x ** 2, axis=1, keepdims=True)
            - 2.0 * x @ self.centroids_.T
            + np.sum(self.centroids_ ** 2, axis=1)
        )
        return np.sqrt(np.maximum(sq, 0.0))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predicted class = nearest centroid."""
        return np.argmin(self._distances(x), axis=1)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Softmax over negative distances (temperature = median scale)."""
        distances = self._distances(x)
        scale = float(np.median(distances)) + 1e-9
        logits = -distances / scale
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / np.sum(exp, axis=1, keepdims=True)


class TemplateCorrelationClassifier:
    """Alternative baseline: correlate each beat with class templates.

    Templates are the mean raw beat per class; prediction is the
    class whose template has the highest Pearson correlation with
    the beat.  This uses morphology only (no RR features) and is
    provided as a second, deliberately simple reference point.
    """

    def __init__(self, n_classes: int = 5) -> None:
        self.n_classes = n_classes
        self.templates_: np.ndarray | None = None

    def fit(self, beats: np.ndarray, y: np.ndarray) -> "TemplateCorrelationClassifier":
        beats = np.asarray(beats, dtype=np.float64)
        y = np.asarray(y, dtype=int).ravel()
        templates = np.zeros((self.n_classes, beats.shape[1]), dtype=np.float64)
        for c in range(self.n_classes):
            members = beats[y == c]
            if len(members) == 0:
                raise ValueError(f"class {c} has no training examples")
            templates[c] = members.mean(axis=0)
        self.templates_ = templates
        return self

    def _correlations(self, beats: np.ndarray) -> np.ndarray:
        if self.templates_ is None:
            raise RuntimeError("classifier must be fitted before predicting")
        beats = np.asarray(beats, dtype=np.float64)
        centred = beats - beats.mean(axis=1, keepdims=True)
        templates = self.templates_ - self.templates_.mean(axis=1, keepdims=True)
        numerator = centred @ templates.T
        denom = (
            np.linalg.norm(centred, axis=1, keepdims=True)
            * np.linalg.norm(templates, axis=1)
        )
        return numerator / np.maximum(denom, 1e-12)

    def predict(self, beats: np.ndarray) -> np.ndarray:
        """Predicted class = highest template correlation."""
        return np.argmax(self._correlations(beats), axis=1)

    def predict_proba(self, beats: np.ndarray) -> np.ndarray:
        """Softmax over correlations, scaled for reasonable sharpness."""
        logits = 8.0 * self._correlations(beats)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / np.sum(exp, axis=1, keepdims=True)
