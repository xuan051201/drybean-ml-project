"""决策树分类器（CART，从零实现）。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.algorithms.base import BaseClassifier


def _gini(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / counts.sum()
    return float(1.0 - np.sum(probs ** 2))


@dataclass
class TreeNode:
    feature_index: int | None = None
    threshold: float | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None
    value: int | None = None

    @property
    def is_leaf(self) -> bool:
        return self.value is not None


class DecisionTreeClassifier(BaseClassifier):
    name = "DecisionTree"

    def __init__(self, max_depth: int = 12, min_samples_split: int = 5) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root: TreeNode | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=int)
        self.root = self._build_tree(x, y, depth=0)
        return self

    def _best_split(self, x: np.ndarray, y: np.ndarray) -> tuple[int, float, float]:
        n_samples, n_features = x.shape
        if n_samples < self.min_samples_split:
            return -1, 0.0, 0.0

        parent_gini = _gini(y)
        best_gain = 0.0
        best_feature = -1
        best_threshold = 0.0

        for feat in range(n_features):
            values = x[:, feat]
            thresholds = np.unique(values)
            if len(thresholds) > 32:
                thresholds = np.quantile(values, np.linspace(0.05, 0.95, 20))

            for thr in thresholds:
                left_mask = values <= thr
                right_mask = ~left_mask
                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                left_gini = _gini(y[left_mask])
                right_gini = _gini(y[right_mask])
                weighted = (left_mask.sum() * left_gini + right_mask.sum() * right_gini) / n_samples
                gain = parent_gini - weighted
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feat
                    best_threshold = float(thr)

        return best_feature, best_threshold, best_gain

    def _build_tree(self, x: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        node = TreeNode()
        if depth >= self.max_depth or len(np.unique(y)) == 1 or len(y) < self.min_samples_split:
            values, counts = np.unique(y, return_counts=True)
            node.value = int(values[np.argmax(counts)])
            return node

        feature, threshold, gain = self._best_split(x, y)
        if feature < 0 or gain <= 0:
            values, counts = np.unique(y, return_counts=True)
            node.value = int(values[np.argmax(counts)])
            return node

        left_mask = x[:, feature] <= threshold
        node.feature_index = feature
        node.threshold = threshold
        node.left = self._build_tree(x[left_mask], y[left_mask], depth + 1)
        node.right = self._build_tree(x[~left_mask], y[~left_mask], depth + 1)
        return node

    def _predict_one(self, sample: np.ndarray, node: TreeNode) -> int:
        while not node.is_leaf:
            assert node.feature_index is not None and node.threshold is not None
            if sample[node.feature_index] <= node.threshold:
                node = node.left  # type: ignore[assignment]
            else:
                node = node.right  # type: ignore[assignment]
        assert node.value is not None
        return node.value

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("模型尚未训练。")
        x = np.asarray(x, dtype=float)
        return np.array([self._predict_one(row, self.root) for row in x], dtype=int)
