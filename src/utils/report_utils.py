"""Markdown 报表输出工具，将分析结果写入 reports 目录。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

SIGNIFICANCE_ALPHA = 0.05
_P_VALUE_PATTERN = re.compile(
    r"(p\s*[=＝]\s*)([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)


def highlight_significant_text(text: str, alpha: float = SIGNIFICANCE_ALPHA) -> str:
    """
    将文本中 p < alpha 的显著性结论加粗并标红。

    Parameters
    ----------
    text : str
        原始 Markdown 文本。
    alpha : float
        显著性水平，默认 0.05。

    Returns
    -------
    str
        处理后的 Markdown 文本。
    """

    def _replace(match: re.Match[str]) -> str:
        prefix, p_str = match.group(1), match.group(2)
        try:
            p_val = float(p_str)
        except ValueError:
            return match.group(0)
        if p_val < alpha:
            return f"**<font color=red>{prefix}{p_str}</font>**"
        return match.group(0)

    return _P_VALUE_PATTERN.sub(_replace, text)


def highlight_significant_dataframe(
    df: pd.DataFrame,
    p_columns: list[str] | None = None,
    alpha: float = SIGNIFICANCE_ALPHA,
) -> pd.DataFrame:
    """
    将 DataFrame 中 p 值列里显著的结果加粗标红（用于 Markdown 展示）。

    Parameters
    ----------
    df : pd.DataFrame
        输入数据表。
    p_columns : list[str] | None
        p 值列名列表；None 时自动匹配含「p值」「p值」的列。
    alpha : float
        显著性水平。

    Returns
    -------
    pd.DataFrame
        格式化后的副本（不影响原始数据）。
    """
    result = df.copy()
    cols = p_columns or [c for c in result.columns if "p" in str(c).lower() and "值" in str(c)]
    if not cols:
        cols = [c for c in result.columns if str(c).lower() in ("p", "p-value", "pvalue")]

    for col in cols:
        if col not in result.columns:
            continue
        result[col] = result[col].apply(
            lambda v: (
                f"**<font color=red>{v}</font>**"
                if pd.notna(v) and isinstance(v, (int, float)) and float(v) < alpha
                else v
            )
        )
    return result


class VariableProcessingLog:
    """记录各变量在流水线中经历的处理操作。"""

    def __init__(self) -> None:
        self._operations: dict[str, list[str]] = {}

    def add(self, variable: str, operation: str) -> None:
        """
        为变量追加一条处理记录。

        Parameters
        ----------
        variable : str
            变量名。
        operation : str
            操作描述，如「填充了中位数」。
        """
        self._operations.setdefault(variable, [])
        if operation not in self._operations[variable]:
            self._operations[variable].append(operation)

    def add_from_missing_log(self, missing_log: pd.DataFrame) -> None:
        """从缺失值处理日志批量导入记录。"""
        if missing_log is None or missing_log.empty:
            return
        for _, row in missing_log.iterrows():
            col = str(row.get("字段", ""))
            action = str(row.get("处理动作", ""))
            if col and action and action not in ("无缺失", "保留"):
                self.add(col, action)

    def add_from_transform_log(self, transform_log: pd.DataFrame) -> None:
        """从分布变换日志批量导入记录。"""
        if transform_log is None or transform_log.empty:
            return
        for _, row in transform_log.iterrows():
            col = str(row.get("字段", ""))
            method = str(row.get("变换方法", ""))
            if col and method and method != "none":
                self.add(col, f"进行了 {method} 变换")

    def add_vif_removals(self, removed_variables: list[str]) -> None:
        """记录因 VIF 过高被剔除的变量。"""
        for var in removed_variables:
            self.add(var, "因 VIF>10 被自动剔除")

    def add_global(self, operation: str) -> None:
        """记录全局操作（如去重、标准化）。"""
        self.add("_global_", operation)

    def to_summary_dict(self) -> dict[str, str]:
        """
        合并为「变量：操作1，操作2」格式。

        Returns
        -------
        dict[str, str]
            变量处理摘要。
        """
        summary: dict[str, str] = {}
        for var, ops in self._operations.items():
            if var == "_global_":
                continue
            summary[var] = "，".join(ops)
        return summary

    def to_json_dict(self) -> dict[str, Any]:
        """返回可序列化的完整日志结构。"""
        return {
            "variables": self.to_summary_dict(),
            "global_operations": self._operations.get("_global_", []),
            "detail": self._operations,
        }


class ReportWriter:
    """将分析阶段的表格与文本汇总为 Markdown 报表。"""

    def __init__(self, reports_dir: str | Path = "reports") -> None:
        """
        Parameters
        ----------
        reports_dir : str | Path
            报表输出根目录，不存在时自动创建。
        """
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self._sections: list[str] = []
        self._title = "数据分析报告"
        self._created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def set_title(self, title: str) -> None:
        """设置报表标题。"""
        self._title = title

    def add_heading(self, heading: str, level: int = 2) -> None:
        """
        添加 Markdown 标题。

        Parameters
        ----------
        heading : str
            标题文本。
        level : int
            标题层级，2 对应 ##，3 对应 ###。
        """
        prefix = "#" * max(1, min(level, 6))
        self._sections.append(f"\n{prefix} {heading}\n")

    def add_text(self, text: str, highlight_significance: bool = True) -> None:
        """
        添加普通段落文本，可选自动高亮 p < 0.05 的结论。

        Parameters
        ----------
        text : str
            段落内容。
        highlight_significance : bool
            是否对显著性 p 值加粗标红。
        """
        content = highlight_significant_text(text) if highlight_significance else text
        self._sections.append(f"\n{content}\n")

    def add_significant_result(
        self,
        label: str,
        p_value: float | None,
        extra: str = "",
        alpha: float = SIGNIFICANCE_ALPHA,
    ) -> None:
        """
        添加检验结论；p < alpha 时自动加粗标红。

        Parameters
        ----------
        label : str
            结论描述前缀。
        p_value : float | None
            p 值。
        extra : str
            附加说明。
        alpha : float
            显著性水平。
        """
        if p_value is None:
            text = f"{label}{extra}"
        elif p_value < alpha:
            text = f"{label} **<font color=red>p = {p_value}</font>**（显著）{extra}"
        else:
            text = f"{label} p = {p_value}（不显著）{extra}"
        self._sections.append(f"\n{text}\n")

    def add_dataframe(
        self,
        df: pd.DataFrame,
        caption: str | None = None,
        max_rows: int | None = None,
        highlight_p_values: bool = True,
        p_columns: list[str] | None = None,
    ) -> None:
        """
        将 DataFrame 转为 Markdown 表格并追加到报表。

        Parameters
        ----------
        df : pd.DataFrame
            待输出的数据表。
        caption : str | None
            可选的表格说明文字。
        max_rows : int | None
            最多显示行数，超出部分截断。
        highlight_p_values : bool
            是否对 p < 0.05 的单元格加粗标红。
        p_columns : list[str] | None
            指定 p 值列名。
        """
        if caption:
            self._sections.append(f"\n**{caption}**\n")
        display_df = df.head(max_rows) if max_rows else df
        if highlight_p_values:
            display_df = highlight_significant_dataframe(display_df, p_columns=p_columns)
        self._sections.append("\n" + display_df.to_markdown(index=True) + "\n")

    def add_bullet_list(self, items: list[str]) -> None:
        """添加无序列表。"""
        lines = "\n".join(f"- {item}" for item in items)
        self._sections.append(f"\n{lines}\n")

    def build(self) -> str:
        """组装完整 Markdown 文档字符串。"""
        header = (
            f"# {self._title}\n\n"
            f"> 生成时间：{self._created_at}\n"
        )
        return header + "".join(self._sections)

    def save(self, filename: str = "analysis_report.md") -> Path:
        """
        将报表写入文件。

        Parameters
        ----------
        filename : str
            输出文件名，相对于 reports_dir。

        Returns
        -------
        Path
            已保存文件的绝对路径。
        """
        output_path = self.reports_dir / filename
        output_path.write_text(self.build(), encoding="utf-8")
        return output_path

    def save_stage_report(
        self,
        stage_name: str,
        content_parts: list[str],
        tables: dict[str, pd.DataFrame] | None = None,
    ) -> Path:
        """
        快速生成某一分析阶段的独立报表。

        Parameters
        ----------
        stage_name : str
            阶段名称，用于文件名与标题。
        content_parts : list[str]
            文本段落列表。
        tables : dict[str, pd.DataFrame] | None
            键为表格标题、值为 DataFrame 的字典。

        Returns
        -------
        Path
            已保存文件路径。
        """
        self.set_title(f"{stage_name} 分析报告")
        self._sections.clear()
        for part in content_parts:
            self.add_text(part)
        if tables:
            for caption, df in tables.items():
                self.add_dataframe(df, caption=caption)
        safe_name = stage_name.lower().replace(" ", "_")
        return self.save(f"{safe_name}_report.md")


def export_cleaned_data(df: pd.DataFrame, reports_dir: str | Path) -> Path:
    """
    导出清洗、变换后的最终建模数据为 CSV。

    Parameters
    ----------
    df : pd.DataFrame
        最终建模数据集。
    reports_dir : str | Path
        输出目录。

    Returns
    -------
    Path
        已保存文件路径。
    """
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "cleaned_data.csv"
    df.to_csv(output_path, index=True, encoding="utf-8-sig")
    return output_path


def export_processing_log(
    processing_log: VariableProcessingLog,
    reports_dir: str | Path,
) -> Path:
    """
    导出变量处理日志为 JSON。

    Parameters
    ----------
    processing_log : VariableProcessingLog
        变量处理记录器。
    reports_dir : str | Path
        输出目录。

    Returns
    -------
    Path
        已保存文件路径。
    """
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "variable_processing_log.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(processing_log.to_json_dict(), f, ensure_ascii=False, indent=2)
    return output_path


def build_processing_log_from_pipeline(
    missing_log: pd.DataFrame,
    transform_log: pd.DataFrame,
    vif_result: dict[str, Any] | None = None,
    extra_global: list[str] | None = None,
) -> VariableProcessingLog:
    """
    根据各阶段日志构建变量处理记录。

    Parameters
    ----------
    missing_log : pd.DataFrame
        缺失值处理日志。
    transform_log : pd.DataFrame
        分布变换日志。
    vif_result : dict | None
        VIF 急救结果（含 removed_variables）。
    extra_global : list[str] | None
        全局操作说明。

    Returns
    -------
    VariableProcessingLog
        汇总后的处理记录器。
    """
    log = VariableProcessingLog()
    log.add_from_missing_log(missing_log)
    log.add_from_transform_log(transform_log)
    if vif_result:
        log.add_vif_removals(vif_result.get("removed_variables", []))
        if vif_result.get("rescue_method") == "pca_fallback":
            log.add_global("VIF 降维失败，已切换至 PCA 主成分回归")
    if extra_global:
        for op in extra_global:
            log.add_global(op)
    return log


def dataframe_to_markdown(df: pd.DataFrame, index: bool = True) -> str:
    """
    将 DataFrame 转为 Markdown 表格字符串。

    Parameters
    ----------
    df : pd.DataFrame
        输入数据框。
    index : bool
        是否包含行索引。

    Returns
    -------
    str
        Markdown 格式表格。
    """
    return df.to_markdown(index=index)


def ensure_report_dirs(config: dict[str, Any]) -> tuple[Path, Path]:
    """
    根据配置创建 reports 与 figures 目录。

    Parameters
    ----------
    config : dict
        完整配置字典。

    Returns
    -------
    tuple[Path, Path]
        (reports_dir, figures_dir) 路径元组。
    """
    project = config.get("project", {})
    reports_dir = Path(project.get("reports_dir", "reports"))
    figures_dir = Path(project.get("figures_dir", "reports/figures"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir, figures_dir
