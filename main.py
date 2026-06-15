"""
Dry Bean 分类期末项目 — 统一入口。

运行方式:
    python main.py
"""
from __future__ import annotations

import json
from pathlib import Path

from src.config import OUTPUT_DIR, RESULT_DIR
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


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Dry Bean 分类项目 — 全流程开始")
    print("=" * 60)

    # 1. 数据加载
    print("\n[1/5] 加载数据...")
    train_df, val_df, test_df = load_raw_splits()
    print(f"  训练集: {train_df.shape}, 验证集: {val_df.shape}, 测试集: {test_df.shape}")

    # 2. 数据预处理
    print("\n[2/5] 数据清洗与特征工程...")
    processed = preprocess_pipeline(train_df, val_df, test_df)
    report = processed["cleaning_report"]
    print(f"  训练集: {report['train_raw']} -> {report['train_clean']} 条")
    print(f"  缺失 Perimeter: {report['missing_perimeter_train']} 条")
    print(f"  缺失 Solidity: {report['missing_solidity_train']} 条")
    print(f"  无效标签剔除: {report['removed_invalid_labels_train']} 条")

    with open(RESULT_DIR / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 3. 探索性数据分析
    print("\n[3/5] 探索性数据分析 (EDA)...")
    eda_result = run_eda(train_df, val_df, test_df, processed["train_df_clean"])
    with open(RESULT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_result["summary"], f, ensure_ascii=False, indent=2)
    for name, path in eda_result["figures"].items():
        print(f"  图表: {name} -> {path}")

    # 4. 算法训练与评估
    print("\n[4/5] 算法训练与对比实验...")
    results_df = train_and_evaluate_all(processed)
    print("\n  === 测试集准确率对比 ===")
    print(results_df[["algorithm", "train_accuracy", "val_accuracy", "test_accuracy"]].to_string(index=False))

    plot_accuracy_bar(results_df)
    plot_loss_curves(processed)
    plot_speed_comparison(results_df)
    plot_fairness_comparison(results_df)
    run_robustness_experiment(processed)
    run_hyperparameter_sensitivity(processed)

    # 5. 汇总
    print("\n[5/5] 实验完成!")
    print(f"  结果目录: {RESULT_DIR.resolve()}")
    print(f"  图表目录: {(OUTPUT_DIR / 'figures').resolve()}")
    print("\n请查看 README.md 与 期末作业报告.md 获取完整说明。")
    print("=" * 60)


if __name__ == "__main__":
    main()
