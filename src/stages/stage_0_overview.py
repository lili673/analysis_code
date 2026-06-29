"""第一阶段：数据概览 — 缺失率与描述性统计。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_NA_VALUES: list[float | int] = [-999, -99, -99.0]
ID_COLUMN_KEYWORDS: tuple[str, ...] = ("ID", "id", "编号")


def _detect_id_index_column(columns: pd.Index) -> str | None:
    """
    在列名中查找第一个包含 ID/id/编号 的字段，用作索引列。

    Parameters
    ----------
    columns : pd.Index
        数据框列名。

    Returns
    -------
    str | None
        匹配到的列名；无匹配时返回 None。
    """
    for col in columns:
        col_str = str(col)
        if any(keyword in col_str for keyword in ID_COLUMN_KEYWORDS):
            return col_str
    return None


def apply_data_entry_enhancements(
    df: pd.DataFrame,
    na_values: list[float | int] | None = None,
) -> pd.DataFrame:
    """
    对已加载数据应用入口规则：特殊缺失值转 NaN、ID 列设为索引。

    Parameters
    ----------
    df : pd.DataFrame
        原始数据框。
    na_values : list | None
        视为缺失的特殊取值；默认 -999、-99、-99.0。

    Returns
    -------
    pd.DataFrame
        处理后的数据框（ID 列可能成为索引，不参与后续统计）。
    """
    result = df.copy()
    sentinel_values = na_values if na_values is not None else DEFAULT_NA_VALUES

    result = result.replace(sentinel_values, np.nan)

    id_col = _detect_id_index_column(result.columns)
    if id_col is not None:
        result = result.set_index(id_col, drop=True)

    return result


def load_data(
    file_path: str | Path,
    na_values: list[float | int] | None = None,
    sheet_name: str | int = 0,
    **read_kwargs: Any,
) -> pd.DataFrame:
    """
    自动识别 CSV / Excel 并加载数据，应用缺失值与 ID 索引规则。

    Parameters
    ----------
    file_path : str | Path
        数据文件路径（.csv / .xlsx / .xls）。
    na_values : list | None
        额外视为缺失的取值，与默认 -999/-99/-99.0 合并。
    sheet_name : str | int
        Excel 工作表名或索引，仅对 xlsx/xls 生效。
    **read_kwargs
        传递给 pandas 读取函数的额外参数。

    Returns
    -------
    pd.DataFrame
        加载并增强后的数据框。

    Raises
    ------
    ValueError
        不支持的文件格式。
    FileNotFoundError
        文件不存在。
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path}")

    suffix = path.suffix.lower()
    merged_na = list(DEFAULT_NA_VALUES)
    if na_values:
        merged_na.extend(na_values)

    if suffix == ".csv":
        df = pd.read_csv(path, na_values=merged_na, keep_default_na=True, **read_kwargs)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(
            path,
            sheet_name=sheet_name,
            na_values=merged_na,
            keep_default_na=True,
            **read_kwargs,
        )
    else:
        raise ValueError(f"不支持的文件格式: {suffix}，请使用 .csv 或 .xlsx")

    return apply_data_entry_enhancements(df, na_values=merged_na)

def _classify_skewness(skew: float, cfg: dict[str, Any]) -> tuple[str, str]:
    """
    根据偏度阈值给出分布形态与集中趋势建议。

    Returns
    -------
    tuple[str, str]
        (分布形态标签, 决策建议)
    """
    sym_lo = cfg["symmetric_low"]
    sym_hi = cfg["symmetric_high"]
    mod_lo = cfg["moderate_low"]
    mod_hi = cfg["moderate_high"]

    if sym_lo <= skew <= sym_hi:
        return "近似对称", "使用平均值描述整体水平；可进行参数检验"
    if (sym_hi < skew <= mod_hi) or (mod_lo <= skew < sym_lo):
        return "中等偏斜", "优先报告中位数；后续建模建议数据变换；勿轻易删除极端点"
    return "严重偏斜", "必须使用中位数；必须数据变换或非参数检验"


def _classify_kurtosis(kurt: float, cfg: dict[str, Any]) -> str:
    """根据峰度阈值给出尾部厚度描述。"""
    if kurt > cfg["extreme_tail"]:
        return "极厚尾（业务常态可能，清洗需谨慎）"
    if kurt > cfg["thick_tail"]:
        return "厚尾"
    return "接近正态"


def _classify_cv(cv: float, cfg: dict[str, Any]) -> str:
    """根据变异系数阈值给出波动程度建议。"""
    if cv > cfg["extreme"]:
        return "波动极大，可能混入极端异常值，需回到异常值检查"
    if cv > cfg["volatile"]:
        return "波动极其剧烈"
    if cv < cfg["stable"]:
        return "稳定"
    return "中等波动"


def calculate_missing_rate(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """
    计算各列缺失率，并按 config 给出处理建议。

    决策规则（来自 overview）：
    - <5%：直接删除含缺失的行
    - 5%~20%：填充（中位数/众数）
    - >20%：未知类别
    - >40%：弃用字段

    Parameters
    ----------
    df : pd.DataFrame
        原始数据集。
    config : dict
        完整配置字典，读取 missing_rate 节。

    Returns
    -------
    pd.DataFrame
        包含缺失数、缺失率、建议操作的数据框。
    """
    cfg = config["missing_rate"]
    n = len(df)
    records: list[dict[str, Any]] = []

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        missing_rate = missing_count / n if n > 0 else 0.0

        if missing_rate > cfg["discard_threshold"]:
            action = "弃用"
            detail = f"缺失率>{cfg['discard_threshold']:.0%}，建议删除该字段"
        elif missing_rate > cfg["unknown_category_threshold"]:
            action = "未知类别"
            detail = f"缺失率>{cfg['unknown_category_threshold']:.0%}，建议设为未知类别或高级填充"
        elif missing_rate >= cfg["fill_low"]:
            action = "填充"
            detail = (
                f"{cfg['fill_low']:.0%}~{cfg['fill_high']:.0%}区间，"
                "建议中位数/众数填充"
            )
        elif missing_rate > 0:
            action = "删除"
            detail = f"缺失率<{cfg['delete_threshold']:.0%}，建议删除含缺失的行"
        else:
            action = "无需处理"
            detail = "无缺失"

        records.append({
            "字段": col,
            "缺失数": missing_count,
            "总样本数": n,
            "缺失率": round(missing_rate, 4),
            "建议操作": action,
            "说明": detail,
        })

    return pd.DataFrame(records)


def descriptive_stats(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """
    计算数值型变量的描述性统计量，并给出集中趋势与变换建议。

    输出：均值、中位数、众数、极差、方差、标准差、分位数、IQR、偏度、峰度、CV，
    并根据 config 偏度阈值自动建议「使用中位数」或「需要变换」。

    Parameters
    ----------
    df : pd.DataFrame
        输入数据集。
    config : dict
        完整配置字典。

    Returns
    -------
    pd.DataFrame
        各数值列的描述统计与决策建议表。
    """
    desc_cfg = config["descriptive_stats"]
    skew_cfg = desc_cfg["skewness"]
    kurt_cfg = desc_cfg["kurtosis"]
    cv_cfg = desc_cfg["cv"]
    iqr_mult = config["outlier"]["iqr_multiplier"]

    numeric_df = df.select_dtypes(include=[np.number])
    records: list[dict[str, Any]] = []

    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if series.empty:
            continue

        mean_val = float(series.mean())
        median_val = float(series.median())
        mode_vals = series.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan
        std_val = float(series.std(ddof=1))
        var_val = float(series.var(ddof=1))
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        skew_val = float(stats.skew(series, bias=False))
        kurt_val = float(stats.kurtosis(series, fisher=False, bias=False))
        cv_val = float(std_val / mean_val) if mean_val != 0 else np.inf

        skew_label, skew_advice = _classify_skewness(skew_val, skew_cfg)
        kurt_label = _classify_kurtosis(kurt_val, kurt_cfg)
        cv_label = _classify_cv(cv_val, cv_cfg)

        if std_val == 0 and desc_cfg.get("std_zero_discard", True):
            central_trend = "弃用（标准差为0）"
            transform_advice = "无变异，建议弃用"
        elif abs(skew_val) > skew_cfg["moderate_high"]:
            central_trend = "使用中位数"
            transform_advice = "需要变换（Log/sqrt/Box-Cox）或非参数检验"
        elif abs(skew_val) > skew_cfg["symmetric_high"]:
            central_trend = "优先使用中位数"
            transform_advice = "建议数据变换"
        else:
            central_trend = "使用平均值"
            transform_advice = "无需变换"

        lower_bound = q1 - iqr_mult * iqr
        upper_bound = q3 + iqr_mult * iqr

        records.append({
            "字段": col,
            "均值": round(mean_val, 4),
            "中位数": round(median_val, 4),
            "众数": round(mode_val, 4) if not np.isnan(mode_val) else np.nan,
            "极差": round(float(series.max() - series.min()), 4),
            "方差": round(var_val, 4),
            "标准差": round(std_val, 4),
            "Q1": round(q1, 4),
            "Q3": round(q3, 4),
            "IQR": round(iqr, 4),
            "偏度": round(skew_val, 4),
            "峰度": round(kurt_val, 4),
            "CV": round(cv_val, 4) if np.isfinite(cv_val) else np.inf,
            "偏度分级": skew_label,
            "峰度分级": kurt_label,
            "CV分级": cv_label,
            "集中趋势建议": central_trend,
            "变换建议": transform_advice,
            "IQR下界": round(lower_bound, 4),
            "IQR上界": round(upper_bound, 4),
        })

    return pd.DataFrame(records)
