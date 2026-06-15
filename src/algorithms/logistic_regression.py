"""Softmax 逻辑回归（从零实现）。"""
from __future__ import annotations

import numpy as np

from src.algorithms.base import BaseClassifier


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes), dtype=float)
    out[np.arange(len(y)), y] = 1.0
    return out


class LogisticRegressionClassifier(BaseClassifier):
    name = "LogisticRegression"

    def __init__(
        self,
        learning_rate: float = 0.1,
        epochs: int = 300,
        l2: float = 1e-4,
    ) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None
        self.loss_history_: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticRegressionClassifier":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=int)
        n_samples, n_features = x.shape
        n_classes = int(y.max()) + 1

        self.weights = np.zeros((n_features, n_classes), dtype=float)
        self.bias = np.zeros(n_classes, dtype=float)
        y_one_hot = _one_hot(y, n_classes)
        self.loss_history_ = []

        for _ in range(self.epochs):
            logits = x @ self.weights + self.bias
            probas = _softmax(logits)
            error = probas - y_one_hot
            grad_w = (x.T @ error) / n_samples + self.l2 * self.weights
            grad_b = error.mean(axis=0)
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b

            loss = -np.mean(np.sum(y_one_hot * np.log(probas + 1e-12), axis=1))
            loss += 0.5 * self.l2 * np.sum(self.weights ** 2)
            self.loss_history_.append(float(loss))

        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None or self.bias is None:
            raise RuntimeError("模型尚未训练。")
        x = np.asarray(x, dtype=float)
        return _softmax(x @ self.weights + self.bias)

    def predict(self, x: np.ndarray) -> np.ndarray:
        probas = self.predict_proba(x)
        return np.argmax(probas, axis=1).astype(int)
