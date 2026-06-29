"""第三阶段：数据预处理 — 清洗、变换、降维。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import boxcox
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.utils.logger import setup_logger


class Preprocessor:
    """
    数据清洗类：重复值、缺失值、异常值（IQR）、格式统一。

    所有阈值从 config 读取，不硬编码。
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.missing_cfg = config["missing_rate"]
        self.prep_cfg = config["preprocessing"]
        self.outlier_cfg = config["outlier"]
        self.desc_cfg = config["descriptive_stats"]
        self.logger = setup_logger("Preprocessor")

    def remove_duplicates(self, df: pd.DataFrame, subset: list[str] | None = None) -> pd.DataFrame:
        """
        处理完全重复行。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        subset : list[str] | None
            用于判断重复的列子集；None 表示全行比较。

        Returns
        -------
        pd.DataFrame
            去重后的数据框。
        """
        if not self.prep_cfg["duplicate"]["drop_exact_duplicates"]:
            return df.copy()

        before = len(df)
        result = df.drop_duplicates(subset=subset, keep="first")
        removed = before - len(result)
        self.logger.info("删除完全重复行: %d 行", removed)
        return result.reset_index(drop=True)

    def _fill_value_for_column(self, series: pd.Series) -> Any:
        """根据字段类型与偏度选择填充值。"""
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            if clean.empty:
                return 0
            skew_val = float(stats.skew(clean, bias=False))
            sym_lo = self.desc_cfg["skewness"]["symmetric_low"]
            sym_hi = self.desc_cfg["skewness"]["symmetric_high"]
            if sym_lo <= skew_val <= sym_hi:
                return float(clean.mean())
            return float(clean.median())
        mode_vals = series.mode()
        return mode_vals.iloc[0] if not mode_vals.empty else self.prep_cfg["missing"]["unknown_category_label"]

    def handle_missing(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        按 config 缺失率规则自动选择删除、填充或弃用字段。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            (清洗后数据, 缺失处理日志表)
        """
        result = df.copy()
        n = len(result)
        log_records: list[dict[str, Any]] = []
        cols_to_drop: list[str] = []
        suffix = self.prep_cfg["missing"]["imputation_flag_suffix"]
        unknown_label = self.prep_cfg["missing"]["unknown_category_label"]
        record_flag = self.prep_cfg["missing"]["record_imputation_flag"]

        for col in result.columns:
            missing_rate = result[col].isna().mean()
            missing_count = int(result[col].isna().sum())
            action = "保留"

            if missing_rate > self.missing_cfg["discard_threshold"]:
                cols_to_drop.append(col)
                action = "弃用字段"
            elif missing_rate == 0:
                action = "无缺失"
            elif missing_rate < self.missing_cfg["delete_threshold"]:
                before = len(result)
                result = result.dropna(subset=[col])
                action = f"删除行 ({before - len(result)} 行)"
            elif pd.api.types.is_numeric_dtype(result[col]):
                if missing_rate > self.missing_cfg["unknown_category_threshold"]:
                    fill_val = self._fill_value_for_column(result[col])
                    if record_flag:
                        flag_col = f"{col}{suffix}"
                        result[flag_col] = result[col].isna().astype(int)
                    result[col] = result[col].fillna(fill_val)
                    action = f"填充 ({fill_val})"
                else:
                    fill_val = self._fill_value_for_column(result[col])
                    if record_flag:
                        flag_col = f"{col}{suffix}"
                        result[flag_col] = result[col].isna().astype(int)
                    result[col] = result[col].fillna(fill_val)
                    action = f"填充 ({fill_val})"
            else:
                if record_flag:
                    flag_col = f"{col}{suffix}"
                    result[flag_col] = result[col].isna().astype(int)
                result[col] = result[col].fillna(unknown_label)
                action = f"未知类别 ({unknown_label})"

            log_records.append({
                "字段": col,
                "缺失数": missing_count,
                "缺失率": round(missing_rate, 4),
                "总样本数": n,
                "处理动作": action,
            })

        if cols_to_drop:
            result = result.drop(columns=cols_to_drop)
            self.logger.info("弃用高缺失字段: %s", cols_to_drop)

        return result.reset_index(drop=True), pd.DataFrame(log_records)

    def detect_outliers_iqr(self, df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        """
        IQR 法检测异常值，结合峰度给出处理建议。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        columns : list[str] | None
            待检测数值列。

        Returns
        -------
        pd.DataFrame
            各列异常值数量、边界与建议。
        """
        mult = self.outlier_cfg["iqr_multiplier"]
        extreme_kurt = self.desc_cfg["kurtosis"]["extreme_tail"]
        numeric_cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        records: list[dict[str, Any]] = []

        for col in numeric_cols:
            series = df[col].dropna()
            if series.empty:
                continue
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - mult * iqr, q3 + mult * iqr
            outliers = series[(series < lower) | (series > upper)]
            kurt_val = float(stats.kurtosis(series, fisher=False, bias=False))

            if kurt_val > extreme_kurt:
                advice = "峰度极高，可能是业务极端值，保留不删"
            else:
                advice = "峰度正常，落在外侧的大概率是脏数据，预处理时考虑清洗"

            records.append({
                "字段": col,
                "IQR下界": round(float(lower), 4),
                "IQR上界": round(float(upper), 4),
                "异常值数量": len(outliers),
                "异常值占比": round(len(outliers) / len(series), 4),
                "峰度": round(kurt_val, 4),
                "建议": advice,
            })

        return pd.DataFrame(records)

    def clip_outliers_iqr(self, df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        """
        对指定列执行 IQR 截断（仅当峰度正常时适用）。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        columns : list[str] | None
            待处理列。

        Returns
        -------
        pd.DataFrame
            截断后的数据。
        """
        mult = self.outlier_cfg["iqr_multiplier"]
        extreme_kurt = self.desc_cfg["kurtosis"]["extreme_tail"]
        result = df.copy()
        numeric_cols = columns or result.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            series = result[col].dropna()
            kurt_val = float(stats.kurtosis(series, fisher=False, bias=False))
            if kurt_val > extreme_kurt:
                self.logger.info("列 %s 峰度极高，跳过 IQR 截断", col)
                continue
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - mult * iqr, q3 + mult * iqr
            result[col] = result[col].clip(lower=lower, upper=upper)

        return result

    def normalize_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """字符串列去首尾空格并转小写。"""
        result = df.copy()
        for col in result.select_dtypes(include=["object", "string"]).columns:
            result[col] = result[col].astype(str).str.strip().str.lower()
        return result


class Transformer:
    """
    分布变换与量纲统一。

    支持 Log、sqrt、Box-Cox、平方变换，变换后自动校验偏度是否落入目标区间。
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.transform_cfg = config["preprocessing"]["transform"]
        self.skew_cfg = config["descriptive_stats"]["skewness"]
        self.logger = setup_logger("Transformer")

    def _skew_in_target(self, series: pd.Series) -> bool:
        skew_val = float(stats.skew(series.dropna(), bias=False))
        return self.transform_cfg["target_skew_low"] <= skew_val <= self.transform_cfg["target_skew_high"]

    def _apply_log(self, series: pd.Series) -> pd.Series:
        offset = self.transform_cfg["log_offset"]
        return np.log(series + offset)

    def _apply_sqrt(self, series: pd.Series) -> pd.Series:
        return np.sqrt(series.clip(lower=0))

    def _apply_square(self, series: pd.Series) -> pd.Series:
        return series ** 2

    def _apply_boxcox(self, series: pd.Series) -> pd.Series:
        positive = series.dropna()
        if (positive <= 0).any():
            shifted = series - series.min() + self.transform_cfg["log_offset"]
            transformed, _ = boxcox(shifted.dropna())
            result = series.copy().astype(float)
            result.loc[shifted.dropna().index] = transformed
            return result
        transformed, _ = boxcox(positive)
        result = series.copy().astype(float)
        result.loc[positive.index] = transformed
        return result

    def transform_column(self, series: pd.Series, method: str | None = None) -> tuple[pd.Series, str, bool]:
        """
        对单列执行变换并校验偏度。

        Parameters
        ----------
        series : pd.Series
            原始数值列。
        method : str | None
            指定方法：log/sqrt/square/boxcox；None 则按偏度自动选择。

        Returns
        -------
        tuple[pd.Series, str, bool]
            (变换后序列, 使用的方法, 是否通过偏度校验)
        """
        original_skew = float(stats.skew(series.dropna(), bias=False))
        methods: list[str]

        if method:
            methods = [method]
        elif original_skew < self.skew_cfg["moderate_low"]:
            methods = [self.transform_cfg["left_skew_method"], "boxcox"]
        else:
            methods = list(self.transform_cfg["methods_order"]) + ["boxcox"]

        current = series.astype(float).copy()
        used_method = "none"

        for m in methods:
            if m == "log":
                current = self._apply_log(current)
            elif m == "sqrt":
                current = self._apply_sqrt(current)
            elif m == "square":
                current = self._apply_square(current)
            elif m == "boxcox":
                current = self._apply_boxcox(current)
            else:
                continue
            used_method = m
            if self._skew_in_target(current):
                return current, used_method, True

        passed = self._skew_in_target(current)
        return current, used_method, passed

    def transform_dataframe(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        批量变换数值列。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        columns : list[str] | None
            待变换列；None 则仅变换偏度超阈值的列。

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            (变换后数据, 变换日志)
        """
        result = df.copy()
        numeric_cols = columns or result.select_dtypes(include=[np.number]).columns.tolist()
        logs: list[dict[str, Any]] = []

        for col in numeric_cols:
            skew_before = float(stats.skew(result[col].dropna(), bias=False))
            if columns is None and abs(skew_before) <= self.skew_cfg["symmetric_high"]:
                continue

            transformed, method, passed = self.transform_column(result[col])
            result[col] = transformed
            skew_after = float(stats.skew(transformed.dropna(), bias=False))
            logs.append({
                "字段": col,
                "变换前偏度": round(skew_before, 4),
                "变换方法": method,
                "变换后偏度": round(skew_after, 4),
                "偏度校验": "通过" if passed else "未通过，建议进一步处理",
            })

        return result, pd.DataFrame(logs)

    def scale(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        method: str | None = None,
    ) -> pd.DataFrame:
        """
        Z-score 标准化或 Min-Max 归一化。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        columns : list[str] | None
            待缩放列。
        method : str | None
            standard 或 minmax；None 则读 config。

        Returns
        -------
        pd.DataFrame
            缩放后的数据。
        """
        result = df.copy()
        numeric_cols = columns or result.select_dtypes(include=[np.number]).columns.tolist()
        scale_method = method or self.config["preprocessing"]["scaling"]["default"]

        scaler = StandardScaler() if scale_method == "standard" else MinMaxScaler()
        result[numeric_cols] = scaler.fit_transform(result[numeric_cols])
        return result


class Reducer:
    """
    降维类：PCA（累计方差贡献率）与 t-SNE 可视化。
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.reducer_cfg = config["preprocessing"]["dimensionality_reduction"]
        project = config.get("project", {})
        self.figures_dir = Path(project.get("figures_dir", "reports/figures"))
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger("Reducer")

    def run_pca(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        n_components: int | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, PCA]:
        """
        执行 PCA 并输出累计方差贡献率。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据（建议先标准化）。
        columns : list[str] | None
            参与 PCA 的数值列。
        n_components : int | None
            主成分数量；None 则自动选取达到方差阈值的数量。

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame, PCA]
            (降维后得分, 方差贡献表, 拟合的 PCA 对象)
        """
        numeric_cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        data = df[numeric_cols].dropna()
        threshold = self.reducer_cfg["pca_variance_threshold"]

        pca_full = PCA()
        pca_full.fit(data)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)

        if n_components is None:
            n_components = int(np.searchsorted(cumvar, threshold) + 1)
            n_components = max(1, min(n_components, len(numeric_cols)))

        pca = PCA(n_components=n_components)
        scores = pca.fit_transform(data)

        variance_df = pd.DataFrame({
            "主成分": [f"PC{i+1}" for i in range(n_components)],
            "方差贡献率": pca.explained_variance_ratio_,
            "累计方差贡献率": np.cumsum(pca.explained_variance_ratio_),
        })

        score_cols = [f"PC{i+1}" for i in range(n_components)]
        scores_df = pd.DataFrame(scores, columns=score_cols, index=data.index)

        meets_threshold = variance_df["累计方差贡献率"].iloc[-1] >= threshold
        self.logger.info(
            "PCA: %d 个主成分, 累计方差=%.2f%%, 达标=%s",
            n_components,
            variance_df["累计方差贡献率"].iloc[-1] * 100,
            meets_threshold,
        )

        return scores_df, variance_df, pca

    def plot_tsne(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        hue: str | None = None,
    ) -> Path:
        """
        t-SNE 二维可视化（仅用于探索，不用于建模投影）。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        columns : list[str] | None
            特征列。
        hue : str | None
            着色分组列。

        Returns
        -------
        Path
            图表保存路径。
        """
        import seaborn as sns

        numeric_cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        data = df[numeric_cols].dropna()
        cfg = self.reducer_cfg

        tsne = TSNE(
            n_components=2,
            perplexity=min(cfg["tsne_perplexity"], len(data) - 1),
            random_state=cfg["tsne_random_state"],
            init="pca",
            learning_rate="auto",
        )
        embedding = tsne.fit_transform(data)

        plot_df = pd.DataFrame(embedding, columns=["TSNE1", "TSNE2"], index=data.index)
        if hue and hue in df.columns:
            plot_df[hue] = df.loc[data.index, hue].values

        fig, ax = plt.subplots(figsize=(8, 6))
        if hue and hue in plot_df.columns:
            sns.scatterplot(data=plot_df, x="TSNE1", y="TSNE2", hue=hue, ax=ax, alpha=0.7)
        else:
            ax.scatter(plot_df["TSNE1"], plot_df["TSNE2"], alpha=0.7)

        ax.set_title("t-SNE 二维可视化")
        path = self.figures_dir / "tsne_plot.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path
