"""项目全局配置。"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Dry Bean Dataset"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
RESULT_DIR = OUTPUT_DIR / "results"

TRAIN_FILE = DATA_DIR / "Dry_Bean_Dataset_Dirty_train.csv"
VAL_FILE = DATA_DIR / "Dry_Bean_Dataset_Dirty_val.csv"
TEST_FILE = DATA_DIR / "Dry_Bean_Dataset_Dirty_test.csv"

FEATURE_COLUMNS = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]

TARGET_COLUMN = "Class"

# 7 个标准类别
CLASS_NAMES = [
    "BARBUNYA",
    "BOMBAY",
    "CALI",
    "DERMASON",
    "HOROZ",
    "SEKER",
    "SIRA",
]

# 统一实验超参数（保证对比公平）
HYPERPARAMS = {
    "knn": {"k": 5},
    "decision_tree": {"max_depth": 12, "min_samples_split": 5},
    "logistic_regression": {"learning_rate": 0.1, "epochs": 300, "l2": 1e-4},
    "random_forest": {},  # sklearn 默认参数，不做调参
}

RANDOM_SEED = 42
