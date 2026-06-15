"""sklearn 随机森林（默认参数，不调参）。"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.algorithms.base import BaseClassifier


class SklearnRandomForest(BaseClassifier):
    name = "RandomForest(sklearn)"

    def __init__(self) -> None:
        self.model = RandomForestClassifier(random_state=42)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SklearnRandomForest":
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)
