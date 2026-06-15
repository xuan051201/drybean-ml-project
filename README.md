# Dry Bean 分类期末项目

> 课程：机器学习与项目实践 (AIT209) | 数据集：Dry Bean Dataset（含人为污染）

## 项目简介

本项目基于 **Dry Bean（干豆）** 数据集，完成从数据探索、清洗、特征工程到多算法训练评估的全流程机器学习项目。数据包含 16 维形态学特征，目标为 7 类豆子品种分类。

## 项目结构

```
期末作业/
├── Dry Bean Dataset/          # 原始数据（train/val/test，含脏数据）
├── src/
│   ├── config.py              # 全局配置与统一超参数
│   ├── data_loader.py         # 数据加载
│   ├── preprocessing.py       # 数据清洗与特征工程
│   ├── eda.py                 # 探索性数据分析
│   ├── evaluation.py          # 模型评估与对比实验
│   └── algorithms/
│       ├── knn.py             # KNN（从零实现）
│       ├── decision_tree.py   # 决策树 CART（从零实现）
│       ├── logistic_regression.py  # Softmax 逻辑回归（从零实现）
│       └── sklearn_rf.py      # RandomForest（sklearn 默认参数）
├── main.py                    # 统一入口
├── outputs/
│   ├── figures/               # 可视化图表
│   └── results/               # 实验结果 CSV/JSON
├── 期末作业报告.md             # 完整报告（含课程总结）
└── requirements.txt
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行完整流程
python main.py
```

运行后将自动完成：EDA → 数据清洗 → 4 种算法训练 → 多维度对比实验 → 结果与图表输出。

## 数据说明

| 文件 | 说明 |
|------|------|
| `Dry_Bean_Dataset_Dirty_train.csv` | 训练集（含缺失值、标签污染） |
| `Dry_Bean_Dataset_Dirty_val.csv` | 验证集 |
| `Dry_Bean_Dataset_Dirty_test.csv` | 测试集 |

**特征（16维）**：Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRation, Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, roundness, Compactness, ShapeFactor1-4

**类别（7类）**：BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA

**数据污染类型**：
- 缺失值：`Perimeter`、`Solidity` 列存在空值
- 标签错误：大小写不一致（如 `dermason`）、OCR 混淆（如 `D3RMAS0N`、`S3K3R`、`H0R0Z`）、尾部空格

## 数据预处理流程

1. **标签标准化**：统一大小写、修正 OCR 错误字符、映射到 7 个标准类
2. **缺失值填补**：各数值特征用中位数填补
3. **异常值过滤**：训练集 IQR 法（factor=3）温和去除极端值
4. **特征标准化**：Z-Score（仅用训练集统计量）
5. **标签编码**：字符串 → 整数 0-6

## 算法实现

| 算法 | 实现方式 | 关键超参数 |
|------|----------|-----------|
| KNN | 从零实现 | k=5 |
| Decision Tree (CART) | 从零实现 | max_depth=12, min_samples_split=5 |
| Logistic Regression (Softmax) | 从零实现 | lr=0.1, epochs=300, l2=1e-4 |
| Random Forest | sklearn 默认 | 无调参 |

> 所有对比实验使用**相同**预处理数据与固定超参数，保证公平性。

## 对比实验维度

| 维度 | 说明 | 输出文件 |
|------|------|---------|
| 准确率对比 | train/val/test 三集准确率 | `accuracy_comparison.csv` |
| Loss 曲线 | 逻辑回归训练过程 | `07_loss_curve_lr.png` |
| 超参数敏感性 | K、max_depth、learning_rate | `hyperparameter_sensitivity.csv` |
| 训练速度 | 各算法训练耗时 | `08_speed_comparison.png` |
| 鲁棒性 | 特征高斯噪声 + 标签翻转 | `robustness_comparison.csv` |
| 公平性 | 训练/测试精度差 | `09_fairness_comparison.png` |
| 混淆矩阵 | 各算法测试集分类详情 | `cm_*.png` |

## 主要结果

运行 `python main.py` 后，测试集准确率对比表保存在 `outputs/results/accuracy_comparison.csv`。

## 报告

完整分析报告（含数据观察、处理说明、实验结论、课程总结）见 **[期末作业报告.md](./期末作业报告.md)**。

## 依赖

- Python 3.9+
- numpy, pandas, matplotlib, seaborn, scikit-learn

## 作者

机器学习与项目实践 2026 期末作业
