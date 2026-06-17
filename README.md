<div align="center">

# 🫘 Dry Bean 干豆分类 · 期末作业

**机器学习与项目实践 (AIT209)** · Dry Bean Dataset · 7 分类任务

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://drybean-ml-project-e5kvakike9atjvm9ab45ni.streamlit.app)
[![GitHub](https://img.shields.io/badge/GitHub-仓库-blue?logo=github)](https://github.com/xuan051201/machine-learning-final-project)

👉 **[点击体验在线展示平台（免安装）](https://drybean-ml-project-e5kvakike9atjvm9ab45ni.streamlit.app)**

</div>

---

## 📌 给老师：一页速览

| 项目 | 内容 |
|:--|:--|
| **任务** | 基于 16 维形态学特征，将干豆分为 7 个品种 |
| **数据** | 训练 9,527 · 验证 1,347 · 测试 2,737（含人为污染） |
| **算法** | KNN / 决策树 / 逻辑回归（**从零实现**）+ Random Forest（sklearn 默认） |
| **最佳结果** | **KNN 测试集准确率 91.60%**，泛化差距最小（2.1%） |
| **运行实验** | `python main.py` |
| **可视化平台** | [在线链接](https://drybean-ml-project-e5kvakike9atjvm9ab45ni.streamlit.app) 或 `streamlit run app.py` |

> 本 README 已包含**数据分析、数据处理、算法对比、全部实验图表与课程总结**，无需跳转其他文件即可审阅。

---

## 📑 目录

- [一、数据分析（5%）](#一数据分析5)
- [二、数据处理（30%）](#二数据处理30)
- [三、算法实现与对比（30%）](#三算法实现与对比30)
- [四、系统展示（30%）](#四系统展示30)
- [五、课程总结（5%）](#五课程总结5)
- [快速运行](#-快速运行)
- [项目结构](#-项目结构)

---

## 一、数据分析（5%）

### 1.1 数据概述

| 子集 | 样本数 | 说明 |
|:--|--:|:--|
| 训练集 | 9,527 | 含缺失值、标签污染 |
| 验证集 | 1,347 | 教师预划分 |
| 测试集 | 2,737 | 教师预划分 |

**7 个类别：** BARBUNYA · BOMBAY · CALI · DERMASON · HOROZ · SEKER · SIRA

**16 维特征：** Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRation, Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, roundness, Compactness, ShapeFactor1~4

### 1.2 数据污染观察

| 污染类型 | 具体表现 | 示例 |
|:--|:--|:--|
| 缺失值 | Perimeter ~5%，Solidity ~3% | 训练集 469 / 272 条缺失 |
| 标签错误 | 25 种写法 → 应仅 7 类 | `dermason`, `D3RMAS0N`, `S3K3R` |
| OCR 混淆 | 数字混入字母 | `H0R0Z`, `B0MBAY` |
| 类型异常 | 数值以字符串存储 | Solidity 字段 |

### 1.3 EDA 可视化

**类别分布（清洗前 vs 清洗后）**

![类别分布](./outputs/figures/01_class_distribution.png)

**缺失值统计**

![缺失值](./outputs/figures/02_missing_values.png)

**特征相关性 & 类别可分性**

| 相关性热力图 | 轴长散点图 |
|:--:|:--:|
| ![相关性](./outputs/figures/03_feature_correlation.png) | ![散点图](./outputs/figures/05_pairwise_scatter.png) |

**各类别特征箱线图**

![箱线图](./outputs/figures/04_feature_boxplot.png)

**EDA 结论：**
- 清洗前标签混乱，清洗后 7 类分布较均衡
- Area / Perimeter / MajorAxisLength 高度相关，需标准化
- 不同类别在形态特征上有明显差异，具备可分性
- BOMBAY 样本最少，是分类难点

---

## 二、数据处理（30%）

### 2.1 清洗流水线

```
原始数据 → 标签标准化 → 数值类型转换 → 中位数填补缺失
         → IQR 异常过滤(仅训练集) → Z-Score 标准化 → 标签编码
```

### 2.2 各步骤说明

| 步骤 | 方法 | 说明 |
|:--|:--|:--|
| 标签标准化 | 别名映射 + OCR 修正 | `0→O`, `3→E`，统一大写，映射到 7 类 |
| 数值转换 | `pd.to_numeric` | 非法值标记为 NaN |
| 缺失填补 | 中位数 | 对异常值更稳健 |
| 异常过滤 | IQR (factor=3) | **仅训练集**，9527 → **8909** 条 |
| 标准化 | Z-Score | 统计量**仅从训练集**计算，避免泄露 |
| 标签编码 | 字符串 → 0~6 | 7 类整数编码 |

### 2.3 清洗结果

| 指标 | 数值 |
|:--|--:|
| 训练集原始 | 9,527 |
| 训练集清洗后 | 8,909（移除 618 条异常值） |
| 验证集 | 1,347（不变） |
| 测试集 | 2,737（不变） |
| Perimeter 缺失（已填补） | 469 |
| Solidity 缺失（已填补） | 272 |

---

## 三、算法实现与对比（30%）

### 3.1 算法一览

| 算法 | 实现方式 | 超参数 |
|:--|:--|:--|
| **KNN** | 从零实现 `src/algorithms/knn.py` | k=5 |
| **Decision Tree** | 从零实现 CART + Gini | max_depth=12 |
| **Logistic Regression** | 从零实现 Softmax + 梯度下降 | lr=0.1, epochs=300 |
| **Random Forest** | sklearn 默认参数 | **不调参** |

> 所有算法使用**相同预处理数据**与**固定超参数**，保证对比公平。

### 3.2 测试集准确率排名 🏆

| 排名 | 算法 | 训练准确率 | 验证准确率 | **测试准确率** | 训练时间 | 公平性差距 |
|:--:|:--|--:|--:|--:|--:|--:|
| 🥇 | **KNN** | 93.71% | 90.72% | **91.60%** | ~0.00001s | **2.1%** |
| 🥈 | Random Forest | 100.00% | 90.13% | 90.61% | 3.06s | 9.4% |
| 🥉 | Decision Tree | 97.54% | 86.41% | 88.02% | 15.89s | 9.5% |
| 4 | Logistic Regression | 91.44% | 87.45% | 87.10% | 0.57s | 4.3% |

**准确率对比图**

![准确率对比](./outputs/figures/06_accuracy_comparison.png)

### 3.3 Loss 曲线（逻辑回归）

![Loss曲线](./outputs/figures/07_loss_curve_lr.png)

前 50 轮 Loss 快速下降，之后平稳收敛，学习率设置合理。

### 3.4 混淆矩阵

| KNN | Random Forest |
|:--:|:--:|
| ![KNN混淆矩阵](./outputs/figures/cm_KNN.png) | ![RF混淆矩阵](./outputs/figures/cm_RandomForest.png) |

| Decision Tree | Logistic Regression |
|:--:|:--:|
| ![DT混淆矩阵](./outputs/figures/cm_DecisionTree.png) | ![LR混淆矩阵](./outputs/figures/cm_LogisticRegression.png) |

### 3.5 超参数敏感性

![超参数敏感性](./outputs/figures/12_hyperparameter_sensitivity.png)

| 算法 | 参数 | 观察 |
|:--|:--|:--|
| KNN | k = 1~11 | 准确率 91.4%~91.8%，较稳健 |
| 决策树 | max_depth | depth=8 最优，过深则过拟合 |
| 逻辑回归 | learning_rate | lr=0.01 仅 75%，0.1~0.2 稳定 |

### 3.6 训练速度对比

![速度对比](./outputs/figures/08_speed_comparison.png)

KNN 惰性学习几乎无需训练；决策树因逐节点搜索分裂点最慢。

### 3.7 鲁棒性实验

向训练集加入不同强度的**高斯特征噪声**和**标签翻转噪声**：

| 特征噪声 | 标签噪声 |
|:--:|:--:|
| ![高斯噪声](./outputs/figures/10_robustness_gaussian.png) | ![标签噪声](./outputs/figures/11_robustness_label.png) |

| 算法 | 特征噪声 std=0.5 | 标签噪声 10% |
|:--|--:|--:|
| KNN | 90.32% | 91.09% |
| Random Forest | 91.30% | 90.35% |
| Decision Tree | 86.12% | **82.86%** |
| Logistic Regression | 87.10% | 87.10% |

> 决策树对标签噪声最敏感；KNN 和 Random Forest 最鲁棒。

### 3.8 公平性对比（训练/测试精度差）

![公平性](./outputs/figures/09_fairness_comparison.png)

- **KNN** 差距 2.1% → 泛化最好
- Random Forest / 决策树 差距 ~9% → 训练集近 100%，过拟合明显

---

## 四、系统展示（30%）

### 4.1 项目架构

```
├── main.py                 # 命令行统一入口
├── app.py                  # Streamlit 可视化展示平台
├── src/
│   ├── data_loader.py      # 数据加载
│   ├── preprocessing.py    # 数据清洗与特征工程
│   ├── eda.py              # 探索性数据分析
│   ├── evaluation.py       # 训练与对比实验
│   ├── pipeline.py         # 展示平台数据管道
│   └── algorithms/         # 4 种算法实现
├── outputs/
│   ├── figures/            # 全部实验图表（本 README 已引用）
│   └── results/            # CSV / JSON 实验结果
└── Dry Bean Dataset/       # 原始数据
```

### 4.2 可视化展示平台

平台包含 **6 个页面**，覆盖作业全部环节：

| 页面 | 功能 |
|:--|:--|
| 项目概览 | 核心指标、算法排行榜 |
| 数据探索 | 脏数据分析、EDA 图表 |
| 数据处理 | 清洗流程与规则 |
| 算法对比 | 各算法详情、混淆矩阵 |
| 鲁棒性分析 | 噪声实验、公平性 |
| 在线预测 | 输入特征实时分类 |

🔗 **[在线体验（推荐）](https://drybean-ml-project-e5kvakike9atjvm9ab45ni.streamlit.app)**

---

## 五、课程总结（5%）

### 学到了什么

1. **真实数据是脏的** — 缺失值、标签错误、类型异常是常态，清洗质量决定模型上限
2. **从零实现算法** — 手写 KNN、决策树、逻辑回归，比调包更能理解内部机制
3. **多维度评价** — 不能只看训练准确率，还需关注速度、鲁棒性、公平性
4. **工程化思维** — 模块化设计、统一入口、结果持久化，实验可复现

### 改进方向

- 对 BOMBAY 少数类使用 SMOTE 过采样
- 特征选择去除高度相关的冗余特征
- 集成 KNN + Random Forest 提升性能

---

## 🚀 快速运行

```bash
# 克隆仓库
git clone https://github.com/xuan051201/machine-learning-final-project.git
cd machine-learning-final-project

# 安装依赖
pip install -r requirements.txt

# 运行完整实验（生成全部图表和结果）
python main.py

# 启动本地展示平台
streamlit run app.py
```

**依赖：** Python 3.9+ · numpy · pandas · matplotlib · seaborn · scikit-learn · streamlit

---

<div align="center">

**机器学习与项目实践 2026 期末作业**

[GitHub 仓库](https://github.com/xuan051201/machine-learning-final-project) · [在线展示平台](https://drybean-ml-project-e5kvakike9atjvm9ab45ni.streamlit.app)

</div>
