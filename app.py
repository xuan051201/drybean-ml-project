"""
Dry Bean 分类项目 — 可视化展示平台

运行方式:
    streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.config import CLASS_NAMES, FEATURE_COLUMNS, FIGURE_DIR, HYPERPARAMS, PROJECT_ROOT
from src.pipeline import load_cached_results, run_full_pipeline, train_models_for_prediction

st.set_page_config(
    page_title="Dry Bean 分类展示平台",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #43A047;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #81C784;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def init_session_state() -> None:
    if "project_data" not in st.session_state:
        st.session_state.project_data = None
    if "prediction_models" not in st.session_state:
        st.session_state.prediction_models = None


def load_project_data(force_rerun: bool = False) -> dict:
    if not force_rerun and st.session_state.project_data is not None:
        return st.session_state.project_data

    if not force_rerun:
        cached = load_cached_results()
        if cached is not None:
            st.session_state.project_data = cached
            return cached

    data = run_full_pipeline()
    st.session_state.project_data = data
    st.session_state.prediction_models = data.get("trained_models")
    return data


def show_image(path: Path | str, caption: str = "") -> None:
    path = Path(path)
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"图表尚未生成: {path.name}")


def page_overview(data: dict) -> None:
    st.markdown('<p class="main-header">🫘 Dry Bean 干豆分类展示平台</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">机器学习与项目实践 (AIT209) · 期末作业 · 端到端数据分析与算法对比</p>',
        unsafe_allow_html=True,
    )

    results_df = data["results_df"]
    best = results_df.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("训练样本", f"{data['cleaning_report']['train_clean']:,}")
    c2.metric("测试样本", f"{data['cleaning_report']['test_clean']:,}")
    c3.metric("最佳算法", best["algorithm"])
    c4.metric("最高测试准确率", f"{best['test_accuracy'] * 100:.2f}%")

    st.markdown("---")
    left, right = st.columns([1, 1])

    with left:
        st.subheader("📋 项目流程")
        st.markdown(
            """
            1. **数据探索** — 分析脏数据中的缺失值与标签污染  
            2. **数据清洗** — 标签标准化、缺失填补、异常过滤、Z-Score 标准化  
            3. **算法训练** — KNN / 决策树 / 逻辑回归（从零实现）+ Random Forest（sklearn）  
            4. **多维对比** — 准确率、Loss、速度、鲁棒性、公平性  
            5. **在线预测** — 输入特征实时分类  
            """
        )

    with right:
        st.subheader("🏆 算法排行榜（测试集）")
        display_df = results_df.copy()
        display_df["train_accuracy"] = (display_df["train_accuracy"] * 100).map(lambda x: f"{x:.2f}%")
        display_df["val_accuracy"] = (display_df["val_accuracy"] * 100).map(lambda x: f"{x:.2f}%")
        display_df["test_accuracy"] = (display_df["test_accuracy"] * 100).map(lambda x: f"{x:.2f}%")
        display_df["train_time_sec"] = display_df["train_time_sec"].map(lambda x: f"{x:.4f}s")
        display_df.columns = ["算法", "训练准确率", "验证准确率", "测试准确率", "训练时间", "公平性差距"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.subheader("📊 准确率总览")
    figures = data["eda_result"]["figures"]
    show_image(figures.get("accuracy", FIGURE_DIR / "06_accuracy_comparison.png"))


def page_eda(data: dict) -> None:
    st.header("📈 数据探索分析 (EDA)")

    summary = data["eda_result"]["summary"]
    if summary:
        tabs = st.tabs(["训练集", "验证集", "测试集"])
        for tab, split in zip(tabs, ["train", "val", "test"]):
            with tab:
                info = summary[split]
                c1, c2, c3 = st.columns(3)
                c1.metric("样本数", info["rows"])
                c2.metric("Perimeter 缺失", info["missing_perimeter"])
                c3.metric("Solidity 缺失", info["missing_solidity"])
                st.caption(f"脏标签种类数: {info['unique_labels']}（标准应为 7 类）")
                st.write("标签污染示例:", ", ".join(info["label_examples"][:8]))

    st.markdown("---")
    figures = data["eda_result"]["figures"]

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        show_image(figures.get("class_distribution"), "类别分布（清洗前 vs 清洗后）")
    with r1c2:
        show_image(figures.get("missing_values"), "缺失值统计")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        show_image(figures.get("correlation"), "特征相关性热力图")
    with r2c2:
        show_image(figures.get("scatter"), "Major vs Minor 轴长散点图")

    show_image(figures.get("boxplot"), "各类别特征箱线图")

    with st.expander("查看原始训练数据样本"):
        st.dataframe(data["train_df"].head(20), use_container_width=True)


def page_preprocessing(data: dict) -> None:
    st.header("🧹 数据处理")

    report = data["cleaning_report"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("原始训练集", report["train_raw"])
    c2.metric("清洗后训练集", report["train_clean"])
    c3.metric("Perimeter 缺失", report["missing_perimeter_train"])
    c4.metric("Solidity 缺失", report["missing_solidity_train"])

    st.subheader("处理流程")
    st.markdown(
        """
        ```
        原始数据 → 标签标准化 → 数值类型转换 → 中位数填补缺失值
                  → IQR 异常值过滤(仅训练集) → Z-Score 标准化 → 标签编码
        ```
        """
    )

    st.subheader("标签清洗规则")
    st.table(
        pd.DataFrame(
            {
                "污染类型": ["大小写不一致", "OCR 字符混淆", "尾部空格", "数值缺失"],
                "示例": ["dermason → DERMASON", "D3RMAS0N → DERMASON", "SIRA  → SIRA", "Perimeter 空值"],
                "处理方式": ["统一大写", "0→O, 3→E 修正", "strip 去空格", "中位数填补"],
            }
        )
    )

    removed = report["train_raw"] - report["train_clean"]
    st.info(f"训练集共移除 **{removed}** 条样本（异常值过滤），验证集/测试集保持不变。")

    with st.expander("查看清洗后数据"):
        st.dataframe(data["processed"]["train_df_clean"].head(15), use_container_width=True)


def page_models(data: dict) -> None:
    st.header("🤖 算法对比实验")

    results_df = data["results_df"]
    algo = st.selectbox("选择算法查看详情", results_df["algorithm"].tolist())

    row = results_df[results_df["algorithm"] == algo].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("训练准确率", f"{row['train_accuracy'] * 100:.2f}%")
    c2.metric("验证准确率", f"{row['val_accuracy'] * 100:.2f}%")
    c3.metric("测试准确率", f"{row['test_accuracy'] * 100:.2f}%")
    c4.metric("训练时间", f"{row['train_time_sec']:.4f}s")

    st.subheader("超参数配置")
    param_map = {
        "KNN": HYPERPARAMS["knn"],
        "DecisionTree": HYPERPARAMS["decision_tree"],
        "LogisticRegression": HYPERPARAMS["logistic_regression"],
        "RandomForest": "sklearn 默认参数（不调参）",
    }
    st.json(param_map.get(algo, {}))

    col1, col2 = st.columns(2)
    with col1:
        show_image(FIGURE_DIR / f"cm_{algo}.png", f"{algo} 混淆矩阵")
    with col2:
        show_image(data["eda_result"]["figures"].get("loss_curve"), "Logistic Regression Loss 曲线")

    st.subheader("综合对比图表")
    figs = data["eda_result"]["figures"]
    c1, c2 = st.columns(2)
    with c1:
        show_image(figs.get("accuracy"), "准确率对比")
        show_image(figs.get("speed"), "训练速度对比")
    with c2:
        show_image(figs.get("fairness"), "公平性对比 (Train-Test 差距)")
        show_image(figs.get("hyperparameter"), "超参数敏感性")


def page_robustness(data: dict) -> None:
    st.header("🛡️ 鲁棒性与公平性")

    robustness_df = data["robustness_df"]
    results_df = data["results_df"]

    st.subheader("公平性分析")
    st.caption("训练准确率与测试准确率差距越小，泛化越公平")
    fairness = results_df[["algorithm", "train_accuracy", "test_accuracy", "fairness_gap"]].copy()
    fairness.columns = ["算法", "训练准确率", "测试准确率", "差距"]
    st.dataframe(fairness, use_container_width=True, hide_index=True)
    show_image(data["eda_result"]["figures"].get("fairness"), "公平性柱状图")

    st.subheader("鲁棒性实验")
    noise_type = st.radio("噪声类型", ["特征高斯噪声", "标签翻转噪声"], horizontal=True)

    if noise_type == "特征高斯噪声":
        sub = robustness_df[robustness_df["noise_type"] == "gaussian_feature"]
        show_image(data["eda_result"]["figures"].get("robustness_gaussian"), "特征噪声下的准确率变化")
    else:
        sub = robustness_df[robustness_df["noise_type"] == "label_flip"]
        show_image(data["eda_result"]["figures"].get("robustness_label"), "标签噪声下的准确率变化")

    pivot = sub.pivot(index="noise_level", columns="algorithm", values="test_accuracy")
    pivot = (pivot * 100).round(2)
    pivot.index = pivot.index.map(lambda x: f"{x}")
    pivot.columns.name = "算法"
    pivot.index.name = "噪声强度"
    st.dataframe(pivot.astype(str) + "%", use_container_width=True)


def page_predict(data: dict) -> None:
    st.header("🔮 在线预测")

    processed = data["processed"]
    train_clean = processed["train_df_clean"]
    medians = train_clean[FEATURE_COLUMNS].median()

    if st.session_state.prediction_models is None:
        with st.spinner("正在加载预测模型（首次约需 1~3 分钟）..."):
            st.session_state.prediction_models = train_models_for_prediction(processed)
    models = st.session_state.prediction_models

    algo = st.selectbox("选择预测算法", list(models.keys()))
    st.caption("输入豆子形态特征，点击预测即可得到分类结果")

    with st.form("predict_form"):
        cols = st.columns(4)
        values = {}
        for i, feat in enumerate(FEATURE_COLUMNS):
            with cols[i % 4]:
                values[feat] = st.number_input(
                    feat,
                    value=float(medians[feat]),
                    format="%.4f",
                )

        submitted = st.form_submit_button("🚀 开始预测", use_container_width=True)

    if submitted:
        scaler = processed["scaler"]
        x_raw = np.array([[values[f] for f in FEATURE_COLUMNS]], dtype=float)
        x_scaled = scaler.transform(x_raw)

        model = models[algo]
        pred_id = int(model.predict(x_scaled)[0])
        pred_class = CLASS_NAMES[pred_id]

        st.success(f"预测结果：**{pred_class}**")

        if hasattr(model, "predict_proba") and model.predict_proba(x_scaled) is not None:
            probas = model.predict_proba(x_scaled)[0]
            prob_df = pd.DataFrame({"类别": CLASS_NAMES, "概率": probas})
            prob_df = prob_df.sort_values("概率", ascending=False)
            st.bar_chart(prob_df.set_index("类别"))

    with st.expander("从测试集随机抽取样本验证"):
        if st.button("随机抽取一条测试样本"):
            test_clean = processed["test_df_clean"]
            sample = test_clean.sample(1, random_state=None).iloc[0]
            true_label = sample["Class"]
            st.write(f"真实类别: **{true_label}**")
            st.dataframe(sample[FEATURE_COLUMNS].to_frame().T, use_container_width=True)


def sidebar_controls() -> tuple[str, bool]:
    st.sidebar.markdown("## 🫘 Dry Bean ML")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "导航菜单",
        [
            "项目概览",
            "数据探索",
            "数据处理",
            "算法对比",
            "鲁棒性分析",
            "在线预测",
        ],
    )

    st.sidebar.markdown("---")
    force_rerun = st.sidebar.button("🔄 重新运行全部实验", use_container_width=True)
    st.sidebar.markdown("---")
    st.sidebar.caption(f"项目路径: `{PROJECT_ROOT.name}`")
    st.sidebar.caption("运行命令: `streamlit run app.py`")

    return page, force_rerun


def main() -> None:
    init_session_state()
    page, force_rerun = sidebar_controls()

    try:
        with st.spinner("加载项目数据..."):
            data = load_project_data(force_rerun=force_rerun)
    except Exception as exc:
        st.error(f"加载失败: {exc}")
        st.info("请先运行 `python main.py` 生成实验结果，或点击侧边栏「重新运行全部实验」。")
        return

    if force_rerun:
        st.success("实验已重新运行完成！")

    pages = {
        "项目概览": page_overview,
        "数据探索": page_eda,
        "数据处理": page_preprocessing,
        "算法对比": page_models,
        "鲁棒性分析": page_robustness,
        "在线预测": page_predict,
    }
    pages[page](data)


if __name__ == "__main__":
    main()
