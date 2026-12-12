"""Multilayer perceptron classifier implemented from scratch.

Pure NumPy: He initialisation, ReLU hidden layers, softmax output,
cross-entropy loss with L2 weight decay, mini-batch training with
the Adam optimiser, and early stopping on validation macro-F1 with
best-weight restoration.  No autograd framework is used -- forward
and backward passes are written out explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


@dataclass
class TrainingHistory:
    """Per-epoch training / validation curves."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_accuracy: list[float] = field(default_factory=list)
    val_macro_f1: list[float] = field(default_factory=list)
    best_epoch: int = -1


class MLPClassifier:
    """Feed-forward neural network classifier (NumPy only).

    Args:
        input_dim: Number of input features.
        hidden_dims: Hidden layer widths, e.g. ``(128, 64)``.
        n_classes: Number of output classes.
        learning_rate: Adam step size.
        weight_decay: L2 penalty strength (not applied to biases).
        seed: Random seed for initialisation and shuffling.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        n_classes: int = 5,
        learning_rate: float = 5e-4,
        weight_decay: float = 1e-4,
        seed: int = 7,
    ) -> None:
        if input_dim <= 0 or n_classes < 2:
            raise ValueError("input_dim must be > 0 and n_classes >= 2")
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed

        rng = np.random.default_rng(seed)
        dims = [input_dim, *self.hidden_dims, n_classes]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            # He initialisation suits ReLU hidden layers.
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, (fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out, dtype=np.float64))

        # Adam state.
        self._m_w = [np.zeros_like(w) for w in self.weights]
        self._v_w = [np.zeros_like(w) for w in self.weights]
        self._m_b = [np.zeros_like(b) for b in self.biases]
        self._v_b = [np.zeros_like(b) for b in self.biases]
        self._adam_t = 0
        self.history = TrainingHistory()

    # -- forward / backward -------------------------------------------------
    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return (activations per layer incl. input, pre-activations)."""
        activations = [x]
        pre_activations: list[np.ndarray] = []
        a = x
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            pre_activations.append(z)
            a = np.maximum(0.0, z) if i < len(self.weights) - 1 else z
            activations.append(a)
        return activations, pre_activations

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Class probabilities, shape (n, n_classes); rows sum to 1."""
        x = np.asarray(x, dtype=np.float64)
        _, pre = self._forward(x)
        return softmax(pre[-1])

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predicted class indices, shape (n,)."""
        return np.argmax(self.predict_proba(x), axis=1)

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        """Mean cross-entropy plus L2 penalty."""
        probs = self.predict_proba(x)
        n = len(y)
        eps = 1e-12
        ce = -float(np.mean(np.log(np.maximum(probs[np.arange(n), y], eps))))
        l2 = 0.5 * self.weight_decay * sum(float(np.sum(w ** 2)) for w in self.weights)
        return ce + l2

    def _gradients(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Analytic gradients of the loss w.r.t. weights and biases."""
        n = len(y)
        activations, pre = self._forward(x)
        probs = softmax(pre[-1])
        delta = probs.copy()
        delta[np.arange(n), y] -= 1.0
        delta /= n

        grad_w: list[np.ndarray] = [np.zeros_like(w) for w in self.weights]
        grad_b: list[np.ndarray] = [np.zeros_like(b) for b in self.biases]
        for layer in range(len(self.weights) - 1, -1, -1):
            grad_w[layer] = activations[layer].T @ delta
            grad_w[layer] += self.weight_decay * self.weights[layer]
            grad_b[layer] = np.sum(delta, axis=0)
            if layer > 0:
                delta = (delta @ self.weights[layer].T) * (pre[layer - 1] > 0)
        return grad_w, grad_b

    def _adam_step(
        self, grad_w: list[np.ndarray], grad_b: list[np.ndarray]
    ) -> None:
        """One Adam update (beta1=0.9, beta2=0.999, eps=1e-8)."""
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self._adam_t += 1
        t = self._adam_t
        for i in range(len(self.weights)):
            self._m_w[i] = beta1 * self._m_w[i] + (1 - beta1) * grad_w[i]
            self._v_w[i] = beta2 * self._v_w[i] + (1 - beta2) * grad_w[i] ** 2
            self._m_b[i] = beta1 * self._m_b[i] + (1 - beta1) * grad_b[i]
            self._v_b[i] = beta2 * self._v_b[i] + (1 - beta2) * grad_b[i] ** 2
            m_hat = self._m_w[i] / (1 - beta1 ** t)
            v_hat = self._v_w[i] / (1 - beta2 ** t)
            self.weights[i] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
            m_hat_b = self._m_b[i] / (1 - beta1 ** t)
            v_hat_b = self._v_b[i] / (1 - beta2 ** t)
            self.biases[i] -= self.learning_rate * m_hat_b / (np.sqrt(v_hat_b) + eps)

    # -- training -------------------------------------------------------------
    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 120,
        batch_size: int = 64,
        patience: int = 18,
    ) -> TrainingHistory:
        """Train with mini-batches and early stopping on val macro-F1.

        When a validation set is supplied, the weights from the best
        validation epoch are restored at the end of training.
        """
        # Imported here to avoid a circular import at module level.
        from .metrics import accuracy, macro_f1

        x_train = np.asarray(x_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=int)
        rng = np.random.default_rng(self.seed + 1000)
        n = len(y_train)
        best_f1 = -1.0
        best_weights: list[np.ndarray] | None = None
        best_biases: list[np.ndarray] | None = None
        epochs_without_improvement = 0
        self.history = TrainingHistory()

        for epoch in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                grad_w, grad_b = self._gradients(x_train[idx], y_train[idx])
                self._adam_step(grad_w, grad_b)

            self.history.train_loss.append(self.loss(x_train, y_train))
            if x_val is not None and y_val is not None:
                val_pred = self.predict(x_val)
                val_f1 = macro_f1(y_val, val_pred, self.n_classes)
                self.history.val_loss.append(self.loss(x_val, y_val))
                self.history.val_accuracy.append(accuracy(y_val, val_pred))
                self.history.val_macro_f1.append(val_f1)
                if val_f1 > best_f1 + 1e-5:
                    best_f1 = val_f1
                    self.history.best_epoch = epoch
                    best_weights = [w.copy() for w in self.weights]
                    best_biases = [b.copy() for b in self.biases]
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= patience:
                        break

        if best_weights is not None and best_biases is not None:
            self.weights = best_weights
            self.biases = best_biases
        return self.history

    def n_parameters(self) -> int:
        """Total number of trainable parameters."""
        return int(
            sum(w.size for w in self.weights) + sum(b.size for b in self.biases)
        )
