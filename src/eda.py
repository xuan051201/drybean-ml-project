"""探索性数据分析模块。"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CLASS_NAMES, FEATURE_COLUMNS, FIGURE_DIR, TARGET_COLUMN

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _ensure_figure_dir() -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURE_DIR


def summarize_dirty_data(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """统计原始脏数据中的缺失与标签污染情况。"""
    summary = {}
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        summary[name] = {
            "rows": len(df),
            "missing_perimeter": int(df["Perimeter"].isnull().sum()),
            "missing_solidity": int(df["Solidity"].isnull().sum()),
            "unique_labels": int(df[TARGET_COLUMN].nunique(dropna=True)),
            "label_examples": sorted(df[TARGET_COLUMN].dropna().unique().tolist())[:10],
        }
    return summary


def plot_class_distribution(train_df: pd.DataFrame, clean_df: pd.DataFrame) -> Path:
    """对比清洗前后的类别分布。"""
    out_dir = _ensure_figure_dir()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    raw_counts = train_df[TARGET_COLUMN].value_counts().head(15)
    axes[0].barh(raw_counts.index.astype(str), raw_counts.values, color="#E57373")
    axes[0].set_title("清洗前训练集标签分布（含脏标签）")
    axes[0].set_xlabel("样本数")

    clean_counts = clean_df[TARGET_COLUMN].value_counts().reindex(CLASS_NAMES)
    axes[1].bar(clean_counts.index, clean_counts.values, color="#64B5F6")
    axes[1].set_title("清洗后训练集标签分布")
    axes[1].set_xlabel("类别")
    axes[1].set_ylabel("样本数")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    path = out_dir / "01_class_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_missing_values(train_df: pd.DataFrame) -> Path:
    """可视化缺失值模式。"""
    out_dir = _ensure_figure_dir()
    missing = train_df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum()
    missing = missing[missing > 0]

    fig, ax = plt.subplots(figsize=(8, 4))
    missing.plot(kind="bar", ax=ax, color="#FFB74D")
    ax.set_title("训练集缺失值统计")
    ax.set_ylabel("缺失数量")
    plt.tight_layout()
    path = out_dir / "02_missing_values.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_feature_correlation(clean_df: pd.DataFrame) -> Path:
    """特征相关性热力图。"""
    out_dir = _ensure_figure_dir()
    corr = clean_df[FEATURE_COLUMNS].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, square=True)
    ax.set_title("特征相关性热力图（清洗后训练集）")
    plt.tight_layout()
    path = out_dir / "03_feature_correlation.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_feature_boxplot(clean_df: pd.DataFrame) -> Path:
    """按类别展示关键特征箱线图。"""
    out_dir = _ensure_figure_dir()
    key_features = ["Area", "Perimeter", "MajorAxisLength", "Eccentricity", "roundness"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for idx, feat in enumerate(key_features):
        sns.boxplot(data=clean_df, x=TARGET_COLUMN, y=feat, ax=axes[idx], palette="Set2")
        axes[idx].set_title(feat)
        axes[idx].tick_params(axis="x", rotation=45)
    axes[-1].axis("off")

    plt.suptitle("不同类别下的特征分布（箱线图）", y=1.02)
    plt.tight_layout()
    path = out_dir / "04_feature_boxplot.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pairwise_scatter(clean_df: pd.DataFrame) -> Path:
    """二维散点图观察类别可分性。"""
    out_dir = _ensure_figure_dir()
    sample = clean_df.sample(min(800, len(clean_df)), random_state=42)

    fig, ax = plt.subplots(figsize=(8, 6))
    for cls in CLASS_NAMES:
        subset = sample[sample[TARGET_COLUMN] == cls]
        ax.scatter(
            subset["MajorAxisLength"],
            subset["MinorAxisLength"],
            label=cls,
            alpha=0.5,
            s=18,
        )
    ax.set_xlabel("MajorAxisLength")
    ax.set_ylabel("MinorAxisLength")
    ax.set_title("Major vs Minor 轴长散点图（类别着色）")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    path = out_dir / "05_pairwise_scatter.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_eda(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, clean_train_df: pd.DataFrame) -> dict:
    """执行完整 EDA 并返回摘要与图表路径。"""
    summary = summarize_dirty_data(train_df, val_df, test_df)
    figures = {
        "class_distribution": plot_class_distribution(train_df, clean_train_df),
        "missing_values": plot_missing_values(train_df),
        "correlation": plot_feature_correlation(clean_train_df),
        "boxplot": plot_feature_boxplot(clean_train_df),
        "scatter": plot_pairwise_scatter(clean_train_df),
    }
    return {"summary": summary, "figures": figures}
