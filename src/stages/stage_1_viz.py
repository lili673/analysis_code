"""第二阶段：数据可视化。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class Visualizer:
    """
    配置驱动的可视化工具类。

    实现直方图+箱线图组合、散点图矩阵、相关热力图、分组小提琴图，
    所有图表自动保存至 reports/figures/。
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """
        Parameters
        ----------
        config : dict
            完整配置字典。
        """
        self.config = config
        project = config.get("project", {})
        self.figures_dir = Path(project.get("figures_dir", "reports/figures"))
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        viz_cfg = config.get("visualization", {})
        self.dpi = viz_cfg.get("figure_dpi", 150)
        self.fig_format = viz_cfg.get("figure_format", "png")
        self.hist_bins = viz_cfg.get("hist_bins", 30)
        self.corr_high = viz_cfg.get("correlation_high", 0.8)
        self.scatter_sample = viz_cfg.get("scatter_matrix_sample_size", 5000)
        sns.set_theme(style="whitegrid")
        self._configure_chinese_font()

    def _configure_chinese_font(self) -> None:
        """配置 matplotlib 中文字体，避免图表中文乱码。"""
        import matplotlib

        for font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
            try:
                matplotlib.rcParams["font.sans-serif"] = [font]
                matplotlib.rcParams["axes.unicode_minus"] = False
                break
            except Exception:
                continue

    def _save_figure(self, fig: plt.Figure, name: str) -> Path:
        """保存图表并关闭 Figure。"""
        path = self.figures_dir / f"{name}.{self.fig_format}"
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return path

    def plot_hist_box(self, df: pd.DataFrame, columns: list[str] | None = None) -> list[Path]:
        """
        为每个数值列绘制直方图+箱线图组合图。

        用于验证偏度峰度、肉眼发现异常值。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        columns : list[str] | None
            指定列名；None 则使用全部数值列。

        Returns
        -------
        list[Path]
            已保存图表路径列表。
        """
        numeric_cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        saved: list[Path] = []

        for col in numeric_cols:
            series = df[col].dropna()
            if series.empty:
                continue

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            fig.suptitle(f"{col} — 分布与箱线图", fontsize=13)

            axes[0].hist(series, bins=self.hist_bins, color="steelblue", edgecolor="white", alpha=0.85)
            axes[0].set_xlabel(col)
            axes[0].set_ylabel("频数")
            axes[0].set_title("直方图")

            axes[1].boxplot(series, vert=True, patch_artist=True,
                            boxprops=dict(facecolor="lightsteelblue"))
            axes[1].set_title("箱线图")
            axes[1].set_ylabel(col)

            saved.append(self._save_figure(fig, f"hist_box_{col}"))

        return saved

    def plot_scatter_matrix(self, df: pd.DataFrame, columns: list[str] | None = None) -> Path | None:
        """
        绘制散点图矩阵，观察两两变量关系形态。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        columns : list[str] | None
            参与绘图的数值列，建议不超过 6 列。

        Returns
        -------
        Path | None
            保存路径；无有效数值列时返回 None。
        """
        numeric_cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            return None

        plot_df = df[numeric_cols].dropna()
        if len(plot_df) > self.scatter_sample:
            plot_df = plot_df.sample(self.scatter_sample, random_state=42)

        g = sns.pairplot(plot_df, diag_kind="hist", corner=False, plot_kws={"alpha": 0.5, "s": 15})
        g.fig.suptitle("散点图矩阵", y=1.02)
        path = self.figures_dir / f"scatter_matrix.{self.fig_format}"
        g.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(g.fig)
        return path

    def plot_correlation_heatmap(self, df: pd.DataFrame, method: str = "pearson") -> Path:
        """
        绘制相关热力图，标注高相关变量对（>|threshold|）。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        method : str
            相关系数类型：pearson 或 spearman。

        Returns
        -------
        Path
            保存路径。
        """
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr(method=method)

        fig, ax = plt.subplots(figsize=(max(8, len(corr) * 0.8), max(6, len(corr) * 0.7)))
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, square=True, ax=ax,
        )
        ax.set_title(f"相关热力图 ({method.capitalize()})")

        high_pairs = []
        for i in range(len(corr.columns)):
            for j in range(i + 1, len(corr.columns)):
                val = corr.iloc[i, j]
                if abs(val) > self.corr_high:
                    high_pairs.append(f"{corr.columns[i]} ↔ {corr.columns[j]}: {val:.3f}")

        if high_pairs:
            fig.text(0.01, -0.02, "高相关警示 (>%.1f): " % self.corr_high + "; ".join(high_pairs[:5]),
                     fontsize=8, wrap=True)

        return self._save_figure(fig, f"correlation_heatmap_{method}")

    def plot_grouped_violin(
        self,
        df: pd.DataFrame,
        value_col: str,
        group_col: str,
    ) -> Path | None:
        """
        绘制分组小提琴图，比较不同类别在某数值变量上的分布。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        value_col : str
            数值型因变量列名。
        group_col : str
            分组类别列名。

        Returns
        -------
        Path | None
            保存路径；数据不足时返回 None。
        """
        plot_df = df[[value_col, group_col]].dropna()
        if plot_df.empty or plot_df[group_col].nunique() < 2:
            return None

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.violinplot(data=plot_df, x=group_col, y=value_col, ax=ax, inner="box")
        ax.set_title(f"{value_col} 按 {group_col} 分组的小提琴图")
        return self._save_figure(fig, f"violin_{value_col}_by_{group_col}")

    def run_standard_plots(
        self,
        df: pd.DataFrame,
        group_col: str | None = None,
        value_col: str | None = None,
    ) -> dict[str, Any]:
        """
        一键执行 overview 要求的必做可视化。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        group_col : str | None
            分组列，用于小提琴图。
        value_col : str | None
            小提琴图数值列。

        Returns
        -------
        dict
            各图表保存路径汇总。
        """
        results: dict[str, Any] = {
            "hist_box": self.plot_hist_box(df),
            "scatter_matrix": self.plot_scatter_matrix(df),
            "heatmap_pearson": self.plot_correlation_heatmap(df, method="pearson"),
            "heatmap_spearman": self.plot_correlation_heatmap(df, method="spearman"),
        }
        if group_col and value_col and group_col in df.columns and value_col in df.columns:
            results["grouped_violin"] = self.plot_grouped_violin(df, value_col, group_col)
        return results
