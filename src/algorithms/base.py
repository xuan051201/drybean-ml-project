"""算法基类。"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseClassifier(ABC):
    """统一分类器接口。"""

    name: str = "base"

    @abstractmethod
    def fit(self, x: np.ndarray, y: np.ndarray) -> "BaseClassifier":
        raise NotImplementedError

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        preds = self.predict(x)
        return float(np.mean(preds == y))

    def predict_proba(self, x: np.ndarray) -> np.ndarray | None:
        return None
