"""数据加载模块。"""
from __future__ import annotations

import pandas as pd

from src.config import FEATURE_COLUMNS, TARGET_COLUMN, TEST_FILE, TRAIN_FILE, VAL_FILE


def load_raw_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """加载教师预划分的训练/验证/测试集。"""
    train_df = pd.read_csv(TRAIN_FILE)
    val_df = pd.read_csv(VAL_FILE)
    test_df = pd.read_csv(TEST_FILE)
    return train_df, val_df, test_df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """将 DataFrame 拆分为特征矩阵与标签序列。"""
    x = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return x, y
