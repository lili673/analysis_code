"""
数据分析流水线入口。

读取 config.yaml，按 overview 四阶段顺序执行：
  Stage 0 数据概览 → Stage 1 可视化 → Stage 2 预处理 → Stage 3 统计推断
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from src.stages.stage_0_overview import (
    apply_data_entry_enhancements,
    calculate_missing_rate,
    descriptive_stats,
    load_data,
)
from src.stages.stage_1_viz import Visualizer
from src.stages.stage_2_preprocess import Preprocessor, Reducer, Transformer
from src.stages.stage_3_eda import Inference
from src.utils.logger import get_logger_from_config
from src.utils.report_utils import (
    ReportWriter,
    build_processing_log_from_pipeline,
    ensure_report_dirs,
    export_cleaned_data,
    export_processing_log,
)


def load_config(config_path: str | Path = "config/config.yaml") -> dict:
    """
    加载 YAML 配置文件。

    Parameters
    ----------
    config_path : str | Path
        配置文件路径。

    Returns
    -------
    dict
        配置字典。
    """
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_demo_dataframe() -> pd.DataFrame:
    """
    生成演示用模拟数据（无真实 CSV 时用于跑通流水线）。

    Returns
    -------
    pd.DataFrame
        含数值、分类、缺失、偏态分布的示例数据。
    """
    import numpy as np

    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "用户ID": range(1, n + 1),
        "年龄": rng.integers(18, 65, n),
        "收入": rng.lognormal(mean=10, sigma=0.8, size=n),
        "消费金额": rng.lognormal(mean=5, sigma=1.0, size=n),
        "满意度": rng.integers(1, 6, n),
        "分组": rng.choice(["A", "B"], n),
        "地区": rng.choice(["北京", "上海", "广州"], n),
        "题项1": rng.integers(1, 6, n),
        "题项2": rng.integers(1, 6, n),
        "题项3": rng.integers(1, 6, n),
        "题项4": rng.integers(1, 6, n),
        "题项5": rng.integers(1, 6, n),
    }).assign(
        收入=lambda d: d["收入"].where(rng.random(n) > 0.08),  # ~8% 缺失
        消费金额=lambda d: d["消费金额"].where(rng.random(n) > 0.03),
    )


def run_pipeline(
    config_path: str | Path = "config/config.yaml",
    data_path: str | Path | None = None,
    sheet_name: str | int = 0,
    group_col: str = "分组",
    value_col: str = "消费金额",
    scale_columns: list[str] | None = None,
    regression_columns: list[str] | None = None,
) -> None:
    """
    执行完整数据分析流水线。

    Parameters
    ----------
    config_path : str | Path
        配置文件路径。
    data_path : str | Path | None
        数据文件路径（.csv / .xlsx）。为 None 时使用内置演示数据。
    sheet_name : str | int
        Excel 工作表名或索引，仅对 .xlsx 生效。
    group_col : str
        分组变量列名（用于组间检验与小提琴图）。
    value_col : str
        数值因变量列名。
    scale_columns : list[str] | None
        量表题项列（Cronbach's α）；None 时自动推断「题项*」列。
    regression_columns : list[str] | None
        回归自变量列（VIF）；None 时自动选取数值列。
    """
    config = load_config(config_path)
    logger = get_logger_from_config(config, name="pipeline")
    reports_dir, figures_dir = ensure_report_dirs(config)
    report = ReportWriter(reports_dir)

    project_name = config.get("project", {}).get("name", "数据分析")
    logger.info("启动流水线: %s", project_name)

    # ------------------------------------------------------------------ #
    # 数据加载
    # ------------------------------------------------------------------ #
    if data_path is not None:
        df = load_data(data_path, sheet_name=sheet_name)
        logger.info("从文件加载数据: %s", data_path)
    else:
        # df = load_data("your_data.csv")   # 或 load_data("your_data.xlsx", sheet_name=0)
        df = apply_data_entry_enhancements(create_demo_dataframe())
        logger.info("使用内置演示数据")
    logger.info("数据加载完成: %d 行 × %d 列", len(df), len(df.columns))

    # ================================================================== #
    # Stage 0: 数据概览
    # ================================================================== #
    logger.info("=== Stage 0: 数据概览 ===")
    missing_table = calculate_missing_rate(df, config)
    desc_table = descriptive_stats(df, config)

    report.set_title(f"{project_name} — 完整分析报告")
    report.add_heading("Stage 0: 数据概览", level=2)
    report.add_dataframe(missing_table, caption="缺失率分析")
    report.add_dataframe(desc_table, caption="描述性统计与分布建议")

    logger.info("缺失率分析完成，共 %d 个字段", len(missing_table))
    logger.info("描述性统计完成，共 %d 个数值字段", len(desc_table))

    # ================================================================== #
    # Stage 1: 数据可视化
    # ================================================================== #
    logger.info("=== Stage 1: 数据可视化 ===")
    visualizer = Visualizer(config)
    viz_results = visualizer.run_standard_plots(
        df,
        group_col=group_col,
        value_col=value_col,
    )
    report.add_heading("Stage 1: 数据可视化", level=2)
    report.add_text("图表已保存至 reports/figures/ 目录。")
    for key, paths in viz_results.items():
        if paths:
            if isinstance(paths, (str, Path)):
                path_str = [str(paths)]
            else:
                path_str = [str(p) for p in paths]
            report.add_bullet_list([f"{key}: {path_str}"])

    # ================================================================== #
    # Stage 2: 数据预处理
    # ================================================================== #
    logger.info("=== Stage 2: 数据预处理 ===")
    preprocessor = Preprocessor(config)
    transformer = Transformer(config)
    reducer = Reducer(config)

    df_clean = preprocessor.remove_duplicates(df)
    df_clean, missing_log = preprocessor.handle_missing(df_clean)
    outlier_report = preprocessor.detect_outliers_iqr(df_clean)
    df_clean = preprocessor.normalize_strings(df_clean)

    df_transformed, transform_log = transformer.transform_dataframe(df_clean)
    df_scaled = transformer.scale(df_transformed)

    numeric_for_pca = df_scaled.select_dtypes(include="number").columns.tolist()
    pca_scores, pca_variance, _ = reducer.run_pca(df_scaled, columns=numeric_for_pca[:6])
    tsne_path = reducer.plot_tsne(df_scaled, columns=numeric_for_pca[:6], hue="分组")

    report.add_heading("Stage 2: 数据预处理", level=2)
    report.add_dataframe(missing_log, caption="缺失值处理日志")
    report.add_dataframe(outlier_report, caption="IQR 异常值检测")
    report.add_dataframe(transform_log, caption="分布变换日志")
    report.add_dataframe(pca_variance, caption="PCA 方差贡献率")
    report.add_text(f"t-SNE 图: {tsne_path}")

    logger.info("预处理完成: %d 行", len(df_scaled))

    # ================================================================== #
    # Stage 3: 探索性数据分析 + 统计推断
    # ================================================================== #
    logger.info("=== Stage 3: 统计推断 ===")
    inference = Inference(config)

    # 工作流一：入场资格体检
    eligibility = inference.workflow1_eligibility(df_clean, value_col, group_col)

    # 工作流二：组间比较
    group_test = inference.workflow2_group_comparison(df_clean, value_col, group_col)

    # 工作流三：相关分析
    corr_pearson = inference.workflow3_correlation_matrix(df_clean, method="pearson")
    corr_spearman = inference.workflow3_correlation_matrix(df_clean, method="spearman")

    # 工作流四：VIF + Cronbach's α
    if scale_columns is None:
        scale_columns = [c for c in df_clean.columns if str(c).startswith("题项")]
    if regression_columns is None:
        regression_columns = [
            c for c in df_clean.select_dtypes(include="number").columns
            if c not in scale_columns
        ]
    diagnostics = inference.workflow4_diagnostics(
        df_clean,
        scale_columns=scale_columns or None,
        regression_columns=regression_columns or None,
    )
    vif_result = diagnostics["VIF"]

    report.add_heading("Stage 3: 统计推断", level=2)
    report.add_text(f"**推荐检验路线**: {eligibility['推荐路线']}")
    report.add_dataframe(corr_pearson.head(10), caption="Pearson 相关（前10对）", highlight_p_values=True)
    report.add_dataframe(vif_result["vif_table"], caption="VIF 多重共线性诊断（急救后）")

    if vif_result.get("removed_variables"):
        report.add_text(
            f"VIF 自动剔除变量: {', '.join(vif_result['removed_variables'])}"
        )
    if vif_result.get("warning"):
        report.add_text(f"**<font color=red>{vif_result['warning']}</font>**")
    if vif_result.get("pca_variance") is not None:
        report.add_dataframe(vif_result["pca_variance"], caption="PCA 方差贡献率（VIF 急救）")

    cronbach = diagnostics["Cronbach_alpha"]
    if "错误" not in cronbach:
        report.add_text(
            f"Cronbach's α = {cronbach['Cronbach_alpha']} — {cronbach['判断']}"
        )
        if isinstance(cronbach.get("删项后α"), pd.DataFrame):
            report.add_dataframe(cronbach["删项后α"], caption="删项后 α 参考")

    test_result = group_test.get("检验结果", {})
    if "检验" in test_result:
        report.add_significant_result(
            label=f"组间检验: {test_result['检验']},",
            p_value=test_result.get("p值"),
            extra=(
                f" Cohen's d / 效应量 = {test_result.get('Cohen_d', test_result.get('秩双列相关_r', 'N/A'))}"
                if test_result.get("显著")
                else ""
            ),
        )

    # ------------------------------------------------------------------ #
    # 导出清洗数据与变量处理日志
    # ------------------------------------------------------------------ #
    processing_log = build_processing_log_from_pipeline(
        missing_log=missing_log,
        transform_log=transform_log,
        vif_result=vif_result,
        extra_global=["删除重复行", "字符串规范化", "Z-score 标准化"],
    )
    cleaned_path = export_cleaned_data(df_scaled, reports_dir)
    log_path = export_processing_log(processing_log, reports_dir)
    report.add_heading("输出文件", level=2)
    report.add_text(f"- 建模数据: `{cleaned_path.name}`")
    report.add_text(f"- 变量处理日志: `{log_path.name}`")

    # ------------------------------------------------------------------ #
    # 保存总报告
    # ------------------------------------------------------------------ #
    report_path = report.save("analysis_report.md")
    logger.info("流水线执行完毕")
    logger.info("报告: %s", report_path)
    logger.info("建模数据: %s", cleaned_path)
    logger.info("处理日志: %s", log_path)
    logger.info("图表目录: %s", figures_dir)


if __name__ == "__main__":
    run_pipeline()
    # 使用真实数据示例：
    # run_pipeline(data_path="your_data.csv")
    # run_pipeline(data_path="your_data.xlsx", sheet_name="Sheet1")
