"""模型评估与实验对比模块。"""
from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.algorithms.base import BaseClassifier
from src.algorithms.decision_tree import DecisionTreeClassifier
from src.algorithms.knn import KNNClassifier
from src.algorithms.logistic_regression import LogisticRegressionClassifier
from src.algorithms.sklearn_rf import SklearnRandomForest
from src.config import CLASS_NAMES, FIGURE_DIR, HYPERPARAMS, RANDOM_SEED, RESULT_DIR

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _ensure_dirs() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


def build_models() -> dict[str, BaseClassifier]:
    """按统一超参数构建全部模型。"""
    return {
        "KNN": KNNClassifier(**HYPERPARAMS["knn"]),
        "DecisionTree": DecisionTreeClassifier(**HYPERPARAMS["decision_tree"]),
        "LogisticRegression": LogisticRegressionClassifier(**HYPERPARAMS["logistic_regression"]),
        "RandomForest": SklearnRandomForest(),
    }


def evaluate_model(model: BaseClassifier, x: np.ndarray, y: np.ndarray) -> dict:
    preds = model.predict(x)
    acc = float(np.mean(preds == y))
    report = classification_report(y, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    return {"accuracy": acc, "report": report, "predictions": preds}


def train_and_evaluate_all(data: dict, return_models: bool = False) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, BaseClassifier]]:
    """训练全部算法并在 train/val/test 上评估。"""
    _ensure_dirs()
    rows = []
    trained_models: dict[str, BaseClassifier] = {}

    for name, model in build_models().items():
        model_copy = deepcopy(model)
        start = time.perf_counter()
        model_copy.fit(data["x_train"], data["y_train"])
        train_time = time.perf_counter() - start

        train_res = evaluate_model(model_copy, data["x_train"], data["y_train"])
        val_res = evaluate_model(model_copy, data["x_val"], data["y_val"])
        test_res = evaluate_model(model_copy, data["x_test"], data["y_test"])

        rows.append(
            {
                "algorithm": name,
                "train_accuracy": train_res["accuracy"],
                "val_accuracy": val_res["accuracy"],
                "test_accuracy": test_res["accuracy"],
                "train_time_sec": train_time,
                "fairness_gap": train_res["accuracy"] - test_res["accuracy"],
            }
        )
        trained_models[name] = model_copy

        # 保存测试集分类报告
        report_path = RESULT_DIR / f"{name}_test_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(test_res["report"], f, ensure_ascii=False, indent=2)

        # 混淆矩阵
        cm = confusion_matrix(data["y_test"], test_res["predictions"])
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
        ax.set_title(f"{name} 测试集混淆矩阵")
        plt.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        fig.savefig(FIGURE_DIR / f"cm_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    results_df = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False)
    results_df.to_csv(RESULT_DIR / "accuracy_comparison.csv", index=False, encoding="utf-8-sig")
    if return_models:
        return results_df, trained_models
    return results_df


def plot_accuracy_bar(results_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    width = 0.25
    ax.bar(x - width, results_df["train_accuracy"], width, label="Train")
    ax.bar(x, results_df["val_accuracy"], width, label="Val")
    ax.bar(x + width, results_df["test_accuracy"], width, label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["algorithm"], rotation=15)
    ax.set_ylabel("Accuracy")
    ax.set_title("各算法在不同数据集上的准确率对比")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    path = FIGURE_DIR / "06_accuracy_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_loss_curves(data: dict) -> Path:
    """绘制逻辑回归训练 loss 曲线。"""
    lr = LogisticRegressionClassifier(**HYPERPARAMS["logistic_regression"])
    lr.fit(data["x_train"], data["y_train"])

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(lr.loss_history_, color="#5C6BC0", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Logistic Regression 训练 Loss 曲线")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = FIGURE_DIR / "07_loss_curve_lr.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_speed_comparison(results_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(results_df["algorithm"], results_df["train_time_sec"], color="#81C784")
    ax.set_ylabel("训练时间 (秒)")
    ax.set_title("算法训练速度对比")
    plt.tight_layout()
    path = FIGURE_DIR / "08_speed_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_fairness_comparison(results_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(results_df["algorithm"], results_df["fairness_gap"], color="#FF8A65")
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel("Train - Test Accuracy")
    ax.set_title("算法公平性对比（训练/测试精度差）")
    plt.tight_layout()
    path = FIGURE_DIR / "09_fairness_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def add_gaussian_noise(x: np.ndarray, std: float, seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = x + rng.normal(0, std, size=x.shape)
    return noisy


def add_label_noise(y: np.ndarray, ratio: float, seed: int = RANDOM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = y.copy()
    n_flip = int(len(y) * ratio)
    if n_flip == 0:
        return noisy
    idx = rng.choice(len(y), size=n_flip, replace=False)
    for i in idx:
        candidates = [c for c in np.unique(y) if c != y[i]]
        noisy[i] = rng.choice(candidates)
    return noisy


def run_robustness_experiment(data: dict) -> pd.DataFrame:
    """在不同噪声强度下测试算法鲁棒性。"""
    noise_levels = [0.0, 0.1, 0.2, 0.5]
    label_noise_levels = [0.0, 0.05, 0.1]
    rows = []

    for name, model in build_models().items():
        for std in noise_levels:
            x_noisy = add_gaussian_noise(data["x_train"], std)
            m = deepcopy(model)
            m.fit(x_noisy, data["y_train"])
            acc = m.score(data["x_test"], data["y_test"])
            rows.append(
                {
                    "algorithm": name,
                    "noise_type": "gaussian_feature",
                    "noise_level": std,
                    "test_accuracy": acc,
                }
            )

        for ratio in label_noise_levels:
            y_noisy = add_label_noise(data["y_train"], ratio)
            m = deepcopy(model)
            m.fit(data["x_train"], y_noisy)
            acc = m.score(data["x_test"], data["y_test"])
            rows.append(
                {
                    "algorithm": name,
                    "noise_type": "label_flip",
                    "noise_level": ratio,
                    "test_accuracy": acc,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "robustness_comparison.csv", index=False, encoding="utf-8-sig")

    # 可视化：特征高斯噪声
    fig, ax = plt.subplots(figsize=(9, 5))
    feature_df = df[df["noise_type"] == "gaussian_feature"]
    for algo in feature_df["algorithm"].unique():
        sub = feature_df[feature_df["algorithm"] == algo]
        ax.plot(sub["noise_level"], sub["test_accuracy"], marker="o", label=algo)
    ax.set_xlabel("高斯噪声标准差")
    ax.set_ylabel("测试集准确率")
    ax.set_title("特征噪声鲁棒性对比")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "10_robustness_gaussian.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 可视化：标签噪声
    fig, ax = plt.subplots(figsize=(9, 5))
    label_df = df[df["noise_type"] == "label_flip"]
    for algo in label_df["algorithm"].unique():
        sub = label_df[label_df["algorithm"] == algo]
        ax.plot(sub["noise_level"], sub["test_accuracy"], marker="s", label=algo)
    ax.set_xlabel("标签翻转比例")
    ax.set_ylabel("测试集准确率")
    ax.set_title("标签噪声鲁棒性对比")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "11_robustness_label.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return df


def run_hyperparameter_sensitivity(data: dict) -> pd.DataFrame:
    """超参数敏感性对比（固定其他条件）。"""
    rows = []

    for k in [1, 3, 5, 7, 11]:
        model = KNNClassifier(k=k)
        model.fit(data["x_train"], data["y_train"])
        rows.append({"algorithm": "KNN", "param": "k", "value": k, "test_accuracy": model.score(data["x_test"], data["y_test"])})

    for depth in [4, 8, 12, 16, 20]:
        model = DecisionTreeClassifier(max_depth=depth, min_samples_split=5)
        model.fit(data["x_train"], data["y_train"])
        rows.append(
            {
                "algorithm": "DecisionTree",
                "param": "max_depth",
                "value": depth,
                "test_accuracy": model.score(data["x_test"], data["y_test"]),
            }
        )

    for lr in [0.01, 0.05, 0.1, 0.2]:
        model = LogisticRegressionClassifier(learning_rate=lr, epochs=300, l2=1e-4)
        model.fit(data["x_train"], data["y_train"])
        rows.append(
            {
                "algorithm": "LogisticRegression",
                "param": "learning_rate",
                "value": lr,
                "test_accuracy": model.score(data["x_test"], data["y_test"]),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "hyperparameter_sensitivity.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (algo, param) in zip(axes, [("KNN", "k"), ("DecisionTree", "max_depth"), ("LogisticRegression", "learning_rate")]):
        sub = df[(df["algorithm"] == algo) & (df["param"] == param)]
        ax.plot(sub["value"], sub["test_accuracy"], marker="o")
        ax.set_title(f"{algo}: {param}")
        ax.set_xlabel(param)
        ax.set_ylabel("Test Accuracy")
        ax.grid(alpha=0.3)
    plt.suptitle("超参数敏感性分析", y=1.05)
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / "12_hyperparameter_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df
