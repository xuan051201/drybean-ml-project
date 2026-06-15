"""数据清洗与特征工程模块。"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, FEATURE_COLUMNS, TARGET_COLUMN


LABEL_ALIAS_MAP = {
    "BARBUNYA": "BARBUNYA",
    "BOMBAY": "BOMBAY",
    "CALI": "CALI",
    "DERMASON": "DERMASON",
    "HOROZ": "HOROZ",
    "SEKER": "SEKER",
    "SIRA": "SIRA",
    "B0MBAY": "BOMBAY",
    "D3RMAS0N": "DERMASON",
    "H0R0Z": "HOROZ",
    "S3K3R": "SEKER",
}


def normalize_label(raw_label: object) -> str | None:
    """将脏标签映射到标准 7 类。"""
    if raw_label is None or (isinstance(raw_label, float) and np.isnan(raw_label)):
        return None

    text = str(raw_label).strip().upper()
    text = re.sub(r"\s+", "", text)
    text = text.replace("0", "O")  # 处理 B0MBAY / H0R0Z 等 OCR 错误
    text = text.replace("3", "E")  # 处理 S3K3R / D3RMAS0N

    if text in LABEL_ALIAS_MAP:
        return LABEL_ALIAS_MAP[text]

    # 二次兜底：去除数字后匹配
    cleaned = re.sub(r"[^A-Z]", "", text)
    for canonical in CLASS_NAMES:
        if cleaned == canonical:
            return canonical
    return None


def clean_labels(df: pd.DataFrame) -> pd.DataFrame:
    """标准化类别标签并删除无法识别的样本。"""
    cleaned = df.copy()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map(normalize_label)
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    return cleaned


def coerce_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """将特征列强制转为数值，非法值记为 NaN。"""
    cleaned = df.copy()
    for col in FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    return cleaned


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """使用中位数填补数值缺失，并删除仍含缺失的行。"""
    cleaned = coerce_numeric_features(df)
    for col in FEATURE_COLUMNS:
        if cleaned[col].isnull().any():
            median_value = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(median_value)
    cleaned = cleaned.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return cleaned


def remove_outliers_iqr(df: pd.DataFrame, factor: float = 3.0) -> pd.DataFrame:
    """基于 IQR 的温和异常值过滤，仅作用于训练阶段。"""
    cleaned = df.copy()
    mask = np.ones(len(cleaned), dtype=bool)
    for col in FEATURE_COLUMNS:
        q1 = cleaned[col].quantile(0.25)
        q3 = cleaned[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        mask &= cleaned[col].between(lower, upper)
    return cleaned.loc[mask].reset_index(drop=True)


class FeatureScaler:
    """Z-Score 标准化器，仅用训练集统计量拟合。"""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "FeatureScaler":
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler 尚未 fit。")
        return (x - self.mean_) / self.std_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def encode_labels(y: pd.Series) -> tuple[np.ndarray, dict[str, int]]:
    """将字符串标签编码为整数。"""
    label_to_id = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    encoded = y.map(label_to_id).to_numpy(dtype=int)
    return encoded, label_to_id


def preprocess_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    remove_outliers: bool = True,
) -> dict:
    """完整预处理流程：清洗 -> 异常值处理 -> 标准化 -> 标签编码。"""
    train_clean = clean_labels(train_df)
    val_clean = clean_labels(val_df)
    test_clean = clean_labels(test_df)

    train_clean = impute_missing_values(train_clean)
    val_clean = impute_missing_values(val_clean)
    test_clean = impute_missing_values(test_clean)

    if remove_outliers:
        train_clean = remove_outliers_iqr(train_clean)

    x_train, y_train = train_clean[FEATURE_COLUMNS], train_clean[TARGET_COLUMN]
    x_val, y_val = val_clean[FEATURE_COLUMNS], val_clean[TARGET_COLUMN]
    x_test, y_test = test_clean[FEATURE_COLUMNS], test_clean[TARGET_COLUMN]

    scaler = FeatureScaler()
    x_train_scaled = scaler.fit_transform(x_train.to_numpy(dtype=float))
    x_val_scaled = scaler.transform(x_val.to_numpy(dtype=float))
    x_test_scaled = scaler.transform(x_test.to_numpy(dtype=float))

    y_train_enc, label_map = encode_labels(y_train)
    y_val_enc, _ = encode_labels(y_val)
    y_test_enc, _ = encode_labels(y_test)

    cleaning_report = {
        "train_raw": len(train_df),
        "train_clean": len(train_clean),
        "val_raw": len(val_df),
        "val_clean": len(val_clean),
        "test_raw": len(test_df),
        "test_clean": len(test_clean),
        "removed_invalid_labels_train": len(train_df) - len(clean_labels(train_df)),
        "missing_perimeter_train": int(train_df["Perimeter"].isnull().sum()),
        "missing_solidity_train": int(train_df["Solidity"].isnull().sum()),
    }

    return {
        "x_train": x_train_scaled,
        "y_train": y_train_enc,
        "x_val": x_val_scaled,
        "y_val": y_val_enc,
        "x_test": x_test_scaled,
        "y_test": y_test_enc,
        "label_map": label_map,
        "scaler": scaler,
        "cleaning_report": cleaning_report,
        "train_df_clean": train_clean,
        "val_df_clean": val_clean,
        "test_df_clean": test_clean,
    }
