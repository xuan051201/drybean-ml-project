"""供展示平台调用的完整流水线。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.algorithms.base import BaseClassifier
from src.config import FIGURE_DIR, OUTPUT_DIR, RESULT_DIR
from src.data_loader import load_raw_splits
from src.eda import run_eda
from src.evaluation import (
    plot_accuracy_bar,
    plot_fairness_comparison,
    plot_loss_curves,
    plot_speed_comparison,
    run_hyperparameter_sensitivity,
    run_robustness_experiment,
    train_and_evaluate_all,
)
from src.preprocessing import preprocess_pipeline


@dataclass
class ProjectState:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    processed: dict
    eda_result: dict
    results_df: pd.DataFrame
    trained_models: dict[str, BaseClassifier]
    robustness_df: pd.DataFrame
    hyperparam_df: pd.DataFrame


def results_exist() -> bool:
    """检查是否已有离线实验结果。"""
    required = [
        RESULT_DIR / "accuracy_comparison.csv",
        FIGURE_DIR / "06_accuracy_comparison.png",
    ]
    return all(p.exists() for p in required)


def load_cached_results() -> dict | None:
    """从 outputs 目录加载已有结果（不重新训练）。"""
    if not results_exist():
        return None

    train_df, val_df, test_df = load_raw_splits()
    processed = preprocess_pipeline(train_df, val_df, test_df)

    results_df = pd.read_csv(RESULT_DIR / "accuracy_comparison.csv")
    for col in ["train_accuracy", "val_accuracy", "test_accuracy", "train_time_sec", "fairness_gap"]:
        results_df[col] = pd.to_numeric(results_df[col], errors="coerce")
    robustness_df = pd.read_csv(RESULT_DIR / "robustness_comparison.csv")
    hyperparam_df = pd.read_csv(RESULT_DIR / "hyperparameter_sensitivity.csv")

    eda_summary_path = RESULT_DIR / "eda_summary.json"
    if eda_summary_path.exists():
        with open(eda_summary_path, encoding="utf-8") as f:
            eda_summary = json.load(f)
    else:
        eda_summary = {}

    cleaning_path = RESULT_DIR / "cleaning_report.json"
    if cleaning_path.exists():
        with open(cleaning_path, encoding="utf-8") as f:
            cleaning_report = json.load(f)
    else:
        cleaning_report = processed["cleaning_report"]

    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "processed": processed,
        "eda_result": {"summary": eda_summary, "figures": _figure_paths()},
        "results_df": results_df,
        "trained_models": None,
        "robustness_df": robustness_df,
        "hyperparam_df": hyperparam_df,
        "cleaning_report": cleaning_report,
        "from_cache": True,
    }


def _figure_paths() -> dict[str, Path]:
    names = {
        "class_distribution": "01_class_distribution.png",
        "missing_values": "02_missing_values.png",
        "correlation": "03_feature_correlation.png",
        "boxplot": "04_feature_boxplot.png",
        "scatter": "05_pairwise_scatter.png",
        "accuracy": "06_accuracy_comparison.png",
        "loss_curve": "07_loss_curve_lr.png",
        "speed": "08_speed_comparison.png",
        "fairness": "09_fairness_comparison.png",
        "robustness_gaussian": "10_robustness_gaussian.png",
        "robustness_label": "11_robustness_label.png",
        "hyperparameter": "12_hyperparameter_sensitivity.png",
    }
    return {k: FIGURE_DIR / v for k, v in names.items()}


def run_full_pipeline() -> dict:
    """运行完整实验流水线并返回全部状态。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = load_raw_splits()
    processed = preprocess_pipeline(train_df, val_df, test_df)

    with open(RESULT_DIR / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(processed["cleaning_report"], f, ensure_ascii=False, indent=2)

    eda_result = run_eda(train_df, val_df, test_df, processed["train_df_clean"])
    with open(RESULT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_result["summary"], f, ensure_ascii=False, indent=2)

    results_df, trained_models = train_and_evaluate_all(processed, return_models=True)
    plot_accuracy_bar(results_df)
    plot_loss_curves(processed)
    plot_speed_comparison(results_df)
    plot_fairness_comparison(results_df)
    robustness_df = run_robustness_experiment(processed)
    hyperparam_df = run_hyperparameter_sensitivity(processed)

    figures = _figure_paths()
    figures.update({f"cm_{name}": FIGURE_DIR / f"cm_{name}.png" for name in trained_models})

    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "processed": processed,
        "eda_result": {"summary": eda_result["summary"], "figures": figures},
        "results_df": results_df,
        "trained_models": trained_models,
        "robustness_df": robustness_df,
        "hyperparam_df": hyperparam_df,
        "cleaning_report": processed["cleaning_report"],
        "from_cache": False,
    }


def train_models_for_prediction(processed: dict) -> dict[str, BaseClassifier]:
    """仅训练模型，供在线预测使用。"""
    _, trained_models = train_and_evaluate_all(processed, return_models=True)
    return trained_models
