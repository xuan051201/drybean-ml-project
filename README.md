# Dry Bean 分类期末项目

> 课程：机器学习与项目实践 (AIT209) | 数据集：Dry Bean Dataset（含人为污染）
## 🖥️ 在线展示平台（免安装体验）
点击链接直接体验：[https://drybean-ml-project-e5kvakike9atjvm9ab45ni.streamlit.app](https://drybean-ml-project-e5kvakike9atjvm9ab45ni.streamlit.app)
**GitHub 仓库**：https://github.com/xuan051201/machine-learning-final-project

## 给老师 / 评审者

| 内容 | 位置 |
|------|------|
| 完整报告 | [期末作业报告.md](./期末作业报告.md) |
| 命令行跑实验 | `python main.py` |
| **可视化展示平台** | `streamlit run app.py`（见下方） |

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
├── main.py                    # 统一入口（命令行）
├── app.py                     # 可视化展示平台（Streamlit）
├── 启动展示平台.bat            # 一键启动展示界面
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

# 2. 运行完整流程（命令行）
python main.py

# 3. 启动可视化展示平台（浏览器界面）
streamlit run app.py
# 或双击 启动展示平台.bat
```

运行后将自动完成：EDA → 数据清洗 → 4 种算法训练 → 多维度对比实验 → 结果与图表输出。

## 可视化展示平台

项目提供 **Streamlit 网页界面**，适合课堂展示与答辩演示：

```bash
streamlit run app.py
```

或双击 **`启动展示平台.bat`**，浏览器会自动打开 `http://localhost:8501`。

| 页面 | 功能 |
|------|------|
| 项目概览 | 核心指标、算法排行榜、准确率总览 |
| 数据探索 | 脏数据分析、EDA 图表 |
| 数据处理 | 清洗流程与规则说明 |
| 算法对比 | 各算法详情、混淆矩阵、超参数 |
| 鲁棒性分析 | 噪声实验、公平性对比 |
| 在线预测 | 输入特征实时预测豆子类别 |

> 若已运行过 `python main.py`，平台会直接加载已有结果，秒开；在线预测页首次需训练模型。

### 在线部署（可选，老师免安装直接访问）

可将展示平台部署到 [Streamlit Community Cloud](https://share.streamlit.io/)（免费）：

1. 登录 https://share.streamlit.io ，用 GitHub 账号授权  
2. 选择仓库 `xuan051201/machine-learning-final-project`  
3. **Main file path** 填：`app.py`  
4. 点击 Deploy，等待 1~2 分钟  
5. 获得类似 `https://xxx.streamlit.app` 的链接，写入报告/PPT 即可  

部署后老师**点开链接即可在浏览器查看**，无需本地安装 Python。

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
- numpy, pandas, matplotlib, seaborn, scikit-learn, streamlit

## 作者

机器学习与项目实践 2026 期末作业 · [GitHub](https://github.com/xuan051201/machine-learning-final-project)
