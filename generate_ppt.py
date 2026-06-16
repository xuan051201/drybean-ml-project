"""生成答辩 PPT。"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUT_PPT = PROJECT_ROOT / "答辩PPT.pptx"

# 主题色
GREEN_DARK = RGBColor(0x1B, 0x5E, 0x20)
GREEN_MAIN = RGBColor(0x43, 0xA0, 0x47)
GRAY = RGBColor(0x55, 0x55, 0x55)


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    set_slide_bg(slide, RGBColor(0xF1, 0xF8, 0xE9))

    box = slide.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(8.4), Inches(1.2))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = "Dry Bean 干豆分类项目"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = GREEN_DARK
    p.alignment = PP_ALIGN.CENTER

    box2 = slide.shapes.add_textbox(Inches(0.8), Inches(3.2), Inches(8.4), Inches(1.0))
    tf2 = box2.text_frame
    p2 = tf2.paragraphs[0]
    p2.text = "机器学习与项目实践 (AIT209) · 期末作业答辩"
    p2.font.size = Pt(22)
    p2.font.color.rgb = GREEN_MAIN
    p2.alignment = PP_ALIGN.CENTER

    box3 = slide.shapes.add_textbox(Inches(0.8), Inches(4.5), Inches(8.4), Inches(0.6))
    tf3 = box3.text_frame
    p3 = tf3.paragraphs[0]
    p3.text = "汇报人：XXX    |    2026年6月"
    p3.font.size = Pt(16)
    p3.font.color.rgb = GRAY
    p3.alignment = PP_ALIGN.CENTER


def add_content_slide(
    prs: Presentation,
    title: str,
    bullets: list[str],
    image_path: Path | None = None,
    image_right: bool = True,
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # 标题
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.7))
    tp = title_box.text_frame.paragraphs[0]
    tp.text = title
    tp.font.size = Pt(28)
    tp.font.bold = True
    tp.font.color.rgb = GREEN_DARK

    # 标题下划线
    line = slide.shapes.add_shape(1, Inches(0.5), Inches(1.05), Inches(9), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = GREEN_MAIN
    line.line.fill.background()

    text_left = Inches(0.5)
    text_width = Inches(4.5)
    img_left = Inches(5.2)
    img_width = Inches(4.3)

    if image_path and not image_right:
        text_left = Inches(5.0)
        img_left = Inches(0.5)

    if image_path and image_path.exists():
        text_width = Inches(4.3)
        slide.shapes.add_picture(str(image_path), img_left, Inches(1.3), width=img_width)

    body_box = slide.shapes.add_textbox(text_left, Inches(1.3), text_width, Inches(5.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = bullet
        p.font.size = Pt(15)
        p.font.color.rgb = GRAY
        p.space_after = Pt(8)
        p.level = 0


def add_table_slide(prs: Presentation, title: str, headers: list[str], rows: list[list[str]]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.7))
    tp = title_box.text_frame.paragraphs[0]
    tp.text = title
    tp.font.size = Pt(28)
    tp.font.bold = True
    tp.font.color.rgb = GREEN_DARK

    n_rows = len(rows) + 1
    n_cols = len(headers)
    table = slide.shapes.add_table(n_rows, n_cols, Inches(0.8), Inches(1.5), Inches(8.4), Inches(0.5 * n_rows)).table

    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.size = Pt(14)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0xE8, 0xF5, 0xE9)

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.text = val
            cell.text_frame.paragraphs[0].font.size = Pt(13)


def add_image_slide(prs: Presentation, title: str, image_path: Path, caption: str = "") -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.7))
    tp = title_box.text_frame.paragraphs[0]
    tp.text = title
    tp.font.size = Pt(28)
    tp.font.bold = True
    tp.font.color.rgb = GREEN_DARK

    if image_path.exists():
        slide.shapes.add_picture(str(image_path), Inches(0.8), Inches(1.2), width=Inches(8.4))

    if caption:
        cap_box = slide.shapes.add_textbox(Inches(0.5), Inches(6.8), Inches(9), Inches(0.5))
        cp = cap_box.text_frame.paragraphs[0]
        cp.text = caption
        cp.font.size = Pt(12)
        cp.font.color.rgb = GRAY
        cp.alignment = PP_ALIGN.CENTER


def build_ppt() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    add_title_slide(prs)

    add_content_slide(
        prs,
        "一、项目概述",
        [
            "任务：基于 16 维形态学特征，对干豆进行 7 分类",
            "数据：训练 9527 | 验证 1347 | 测试 2737",
            "类别：BARBUNYA / BOMBAY / CALI / DERMASON / HOROZ / SEKER / SIRA",
            "算法：KNN、决策树、逻辑回归（从零实现）+ Random Forest（sklearn）",
            "最佳结果：KNN 测试集准确率 91.60%",
            "展示：命令行 main.py + Streamlit 可视化平台 app.py",
        ],
        FIGURE_DIR / "06_accuracy_comparison.png",
    )

    add_content_slide(
        prs,
        "二、数据分析（5%）",
        [
            "数据被人为污染，发现三类问题：",
            "  ① 缺失值：Perimeter ~5%，Solidity ~3%",
            "  ② 标签污染：25 种写法 → 应仅 7 类",
            "     例：D3RMAS0N、S3K3R、dermason",
            "  ③ 类型异常：部分数值以字符串存储",
            "EDA 结论：",
            "  · 特征间高度相关，需标准化",
            "  · 类别具有一定可分性",
            "  · BOMBAY 样本最少，是分类难点",
        ],
        FIGURE_DIR / "01_class_distribution.png",
    )

    add_image_slide(
        prs,
        "数据探索：缺失值与特征分布",
        FIGURE_DIR / "02_missing_values.png",
        "左：缺失值统计  |  右：建议答辩时在展示平台展示箱线图与散点图",
    )

    add_content_slide(
        prs,
        "三、数据处理（30%）",
        [
            "清洗流水线：",
            "  原始 → 标签标准化 → 数值转换 → 中位数填补",
            "       → IQR异常过滤 → Z-Score标准化 → 标签编码",
            "关键处理：",
            "  · OCR修正：0→O, 3→E，统一大小写",
            "  · 训练集 9527 → 8909（IQR过滤618条）",
            "  · 验证/测试集不做异常过滤（避免泄露）",
            "  · 标准化统计量仅用训练集计算",
            "全部算法共用同一套预处理数据",
        ],
    )

    add_table_slide(
        prs,
        "四、算法实现与准确率（30%）",
        ["算法", "实现方式", "测试准确率", "Train-Test差距"],
        [
            ["KNN", "从零实现 k=5", "91.60%", "2.1% ✓"],
            ["Random Forest", "sklearn默认", "90.61%", "9.4%"],
            ["Decision Tree", "从零实现", "88.02%", "9.5%"],
            ["Logistic Regression", "从零实现", "87.10%", "4.3%"],
        ],
    )

    add_image_slide(
        prs,
        "混淆矩阵 & Loss 曲线",
        FIGURE_DIR / "cm_KNN.png",
        "KNN 测试集混淆矩阵 | 答辩时可切换展示其他算法",
    )

    add_image_slide(
        prs,
        "Loss 曲线 & 超参数敏感性",
        FIGURE_DIR / "07_loss_curve_lr.png",
        "逻辑回归训练 Loss 收敛 | 超参数敏感性见 12_hyperparameter_sensitivity.png",
    )

    add_content_slide(
        prs,
        "五、多维度对比实验",
        [
            "① Loss 曲线：逻辑回归 300 轮收敛",
            "② 超参数敏感性：k / max_depth / lr",
            "③ 训练速度：KNN 最快，决策树最慢",
            "④ 鲁棒性：",
            "   · 特征噪声：KNN、RF 最稳健",
            "   · 标签噪声：决策树下降最多(88%→83%)",
            "⑤ 公平性：KNN 泛化差距最小(2.1%)",
            "   RF/决策树训练集近100%，过拟合明显",
        ],
        FIGURE_DIR / "10_robustness_gaussian.png",
    )

    add_image_slide(
        prs,
        "公平性与速度对比",
        FIGURE_DIR / "09_fairness_comparison.png",
        "训练-测试精度差越小，泛化越公平",
    )

    add_content_slide(
        prs,
        "六、系统展示（30%）",
        [
            "模块化项目结构：",
            "  main.py        → 命令行统一入口",
            "  app.py         → Streamlit 展示平台",
            "  src/           → 加载/清洗/EDA/评估/算法",
            "  outputs/       → 图表 + 实验结果",
            "展示平台 6 个页面：",
            "  概览 | 数据探索 | 数据处理 | 算法对比",
            "  鲁棒性分析 | 在线预测",
            "运行：python main.py  /  streamlit run app.py",
        ],
    )

    add_content_slide(
        prs,
        "七、课程总结（5%）",
        [
            "收获：",
            "  1. 真实数据需要系统清洗，质量决定模型上限",
            "  2. 从零实现算法，理解比调包更深刻",
            "  3. 多维度评价（准确率/速度/鲁棒性/公平性）",
            "  4. 模块化工程化，实验可复现",
            "改进方向：",
            "  · SMOTE 过采样解决 BOMBAY 样本少",
            "  · 特征选择去除冗余",
            "  · 集成 KNN + Random Forest",
            "感谢老师指导，请批评指正！",
        ],
    )

    prs.save(str(OUTPUT_PPT))
    return OUTPUT_PPT


if __name__ == "__main__":
    path = build_ppt()
    print(f"PPT 已生成: {path}")
