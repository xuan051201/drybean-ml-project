"""K 近邻分类器（从零实现）。"""
from __future__ import annotations

import numpy as np

from src.algorithms.base import BaseClassifier


class KNNClassifier(BaseClassifier):
    name = "KNN"

    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.x_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        self.x_train = np.asarray(x, dtype=float)
        self.y_train = np.asarray(y, dtype=int)
        return self

    def _distances(self, x: np.ndarray) -> np.ndarray:
        # (n_test, n_train)
        diff = x[:, None, :] - self.x_train[None, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=2))

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.x_train is None or self.y_train is None:
            raise RuntimeError("模型尚未训练。")

        x = np.asarray(x, dtype=float)
        dists = self._distances(x)
        k_idx = np.argpartition(dists, self.k - 1, axis=1)[:, : self.k]

        preds = np.empty(len(x), dtype=int)
        for i in range(len(x)):
            labels = self.y_train[k_idx[i]]
            counts = np.bincount(labels)
            preds[i] = int(np.argmax(counts))
        return preds

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.x_train is None or self.y_train is None:
            raise RuntimeError("模型尚未训练。")

        x = np.asarray(x, dtype=float)
        dists = self._distances(x)
        k_idx = np.argpartition(dists, self.k - 1, axis=1)[:, : self.k]
        n_classes = int(self.y_train.max()) + 1
        probas = np.zeros((len(x), n_classes), dtype=float)

        for i in range(len(x)):
            labels = self.y_train[k_idx[i]]
            counts = np.bincount(labels, minlength=n_classes)
            probas[i] = counts / counts.sum()
        return probas
