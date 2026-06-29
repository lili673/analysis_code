"""第四阶段：探索性数据分析与统计推断。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.stages.stage_2_preprocess import Reducer
from src.utils.logger import setup_logger


class Inference:
    """
    统计推断类，实现 overview 四个工作流：

    1. 正态性 + 方差齐性 → 参数/非参数路线建议
    2. 组间比较（t 检验、Mann-Whitney、ANOVA + Tukey）
    3. 相关分析（Pearson/Spearman + 置信区间）
    4. VIF 与 Cronbach's α
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.inf_cfg = config["inference"]
        project = config.get("project", {})
        self.figures_dir = Path(project.get("figures_dir", "reports/figures"))
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger("Inference")

    # ------------------------------------------------------------------ #
    # 工作流一：入场资格体检
    # ------------------------------------------------------------------ #

    def normality_test(
        self,
        series: pd.Series,
        col_name: str = "variable",
        save_qq: bool = True,
    ) -> dict[str, Any]:
        """
        Shapiro-Wilk 正态性检验 + Q-Q 图。

        样本量 > shapiro_max_n 时以 Q-Q 图为主判读。

        Parameters
        ----------
        series : pd.Series
            待检验数值序列。
        col_name : str
            变量名，用于图表标题。
        save_qq : bool
            是否保存 Q-Q 图。

        Returns
        -------
        dict
            检验统计量、p 值、正态性结论与建议。
        """
        data = series.dropna().astype(float)
        n = len(data)
        alpha = self.inf_cfg["normality"]["alpha"]
        max_n = self.inf_cfg["normality"]["shapiro_max_n"]

        result: dict[str, Any] = {
            "变量": col_name,
            "样本量": n,
            "检验方法": "Shapiro-Wilk",
        }

        if n < 3:
            result["结论"] = "样本不足，无法检验"
            result["建议"] = "使用非参数检验"
            return result

        if n <= max_n:
            stat, p_value = stats.shapiro(data)
            result["统计量"] = round(float(stat), 4)
            result["p值"] = round(float(p_value), 6)
            shapiro_normal = p_value >= alpha
        else:
            result["检验方法"] = "Shapiro-Wilk (样本>5000，仅供参考)"
            stat, p_value = stats.shapiro(data.sample(max_n, random_state=42))
            result["统计量"] = round(float(stat), 4)
            result["p值"] = round(float(p_value), 6)
            shapiro_normal = p_value >= alpha
            result["备注"] = f"全量 n={n}，Shapiro 对大数据过于敏感，请结合 Q-Q 图"

        qq_path = None
        if save_qq:
            fig, ax = plt.subplots(figsize=(5, 5))
            stats.probplot(data, dist="norm", plot=ax)
            ax.set_title(f"Q-Q 图: {col_name}")
            qq_path = self.figures_dir / f"qq_plot_{col_name}.png"
            fig.savefig(qq_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            result["QQ图路径"] = str(qq_path)

        skew_val = float(stats.skew(data, bias=False))
        if not shapiro_normal or abs(skew_val) > 0.5:
            result["结论"] = "非正态或偏斜明显"
            result["建议"] = "禁用 t 检验/ANOVA，改用非参数检验"
        else:
            result["结论"] = "近似正态"
            result["建议"] = "可使用参数检验"

        return result

    def homogeneity_test(
        self,
        df: pd.DataFrame,
        value_col: str,
        group_col: str,
    ) -> dict[str, Any]:
        """
        Levene 方差齐性检验。

        p < levene_alpha 时建议使用 Welch 校正 t 检验或 Welch ANOVA。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        value_col : str
            数值列。
        group_col : str
            分组列。

        Returns
        -------
        dict
            Levene 检验结果与建议。
        """
        groups = [
            g[value_col].dropna().values
            for _, g in df.groupby(group_col)
            if len(g[value_col].dropna()) > 0
        ]
        alpha = self.inf_cfg["homogeneity"]["levene_alpha"]

        if len(groups) < 2:
            return {"结论": "分组不足", "建议": "无法执行 Levene 检验"}

        stat, p_value = stats.levene(*groups)
        homogeneous = p_value >= alpha

        return {
            "检验": "Levene",
            "统计量": round(float(stat), 4),
            "p值": round(float(p_value), 6),
            "方差齐性": "是" if homogeneous else "否",
            "建议": (
                "可使用标准 t 检验/ANOVA"
                if homogeneous
                else "方差不齐：t 检验用 Welch (equal_var=False)，ANOVA 用 Welch ANOVA"
            ),
        }

    def workflow1_eligibility(
        self,
        df: pd.DataFrame,
        value_col: str,
        group_col: str,
    ) -> dict[str, Any]:
        """
        工作流一：综合正态性与方差齐性，给出检验路线建议。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        value_col : str
            因变量。
        group_col : str
            分组变量。

        Returns
        -------
        dict
            各组正态性、Levene 结果与最终路线（参数/非参数）。
        """
        group_normality = []
        for name, grp in df.groupby(group_col):
            group_normality.append(
                self.normality_test(grp[value_col], col_name=f"{value_col}_{name}", save_qq=True)
            )

        levene = self.homogeneity_test(df, value_col, group_col)
        all_normal = all(r.get("结论") == "近似正态" for r in group_normality)
        homogeneous = levene.get("方差齐性") == "是"
        min_n = min(df.groupby(group_col)[value_col].count())
        clt_min = self.inf_cfg["sample_size"]["clt_minimum"]

        if min_n < clt_min and not all_normal:
            route = "非参数检验（样本量<30 且非正态）"
        elif all_normal and homogeneous:
            route = "参数检验（独立样本 t 检验 / 单因素 ANOVA）"
        elif all_normal and not homogeneous:
            route = "Welch 校正参数检验"
        else:
            route = "非参数检验（Mann-Whitney U / Kruskal-Wallis）"

        return {
            "各组正态性": group_normality,
            "方差齐性": levene,
            "最小组样本量": int(min_n),
            "推荐路线": route,
        }

    # ------------------------------------------------------------------ #
    # 工作流二：组间比较
    # ------------------------------------------------------------------ #

    def _cohens_d(self, a: np.ndarray, b: np.ndarray) -> float:
        """计算 Cohen's d 效应量。"""
        n1, n2 = len(a), len(b)
        if n1 < 2 or n2 < 2:
            return np.nan
        var1, var2 = np.var(a, ddof=1), np.var(b, ddof=1)
        pooled = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0

    def _interpret_cohens_d(self, d: float) -> str:
        cfg = self.inf_cfg["effect_size"]["cohens_d"]
        ad = abs(d)
        if ad >= cfg["large"]:
            return "大效应"
        if ad >= cfg["medium"]:
            return "中效应"
        if ad >= cfg["small"]:
            return "小效应"
        return "可忽略（可能仅样本量大造成假显著）"

    def independent_ttest(
        self,
        df: pd.DataFrame,
        value_col: str,
        group_col: str,
        equal_var: bool | None = None,
    ) -> dict[str, Any]:
        """
        独立样本 t 检验（含 Cohen's d）。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据，分组列应恰好 2 个水平。
        value_col : str
            数值因变量。
        group_col : str
            二分类分组列。
        equal_var : bool | None
            是否假定方差齐性；None 时由 Levene 自动决定。

        Returns
        -------
        dict
            t 统计量、p 值、Cohen's d 及效应量解读。
        """
        groups = df.groupby(group_col)[value_col]
        group_names = list(groups.groups.keys())
        if len(group_names) != 2:
            return {"错误": f"需要恰好 2 组，当前 {len(group_names)} 组"}

        a = groups.get_group(group_names[0]).dropna().values
        b = groups.get_group(group_names[1]).dropna().values

        if equal_var is None:
            lev = self.homogeneity_test(df, value_col, group_col)
            equal_var = lev.get("方差齐性") == "是"

        stat, p_value = stats.ttest_ind(a, b, equal_var=equal_var)
        d = self._cohens_d(a, b)

        return {
            "检验": "Welch t 检验" if not equal_var else "独立样本 t 检验",
            "组1": group_names[0],
            "组2": group_names[1],
            "t统计量": round(float(stat), 4),
            "p值": round(float(p_value), 6),
            "Cohen_d": round(d, 4),
            "效应量解读": self._interpret_cohens_d(d),
            "显著": p_value < self.inf_cfg["normality"]["alpha"],
        }

    def mann_whitney_u(
        self,
        df: pd.DataFrame,
        value_col: str,
        group_col: str,
    ) -> dict[str, Any]:
        """
        Mann-Whitney U 检验（非参数两样本）。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        value_col : str
            数值因变量。
        group_col : str
            二分类分组列。

        Returns
        -------
        dict
            U 统计量、p 值及秩双列相关效应量。
        """
        groups = df.groupby(group_col)[value_col]
        group_names = list(groups.groups.keys())
        if len(group_names) != 2:
            return {"错误": f"需要恰好 2 组，当前 {len(group_names)} 组"}

        a = groups.get_group(group_names[0]).dropna().values
        b = groups.get_group(group_names[1]).dropna().values
        stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")

        n = len(a) + len(b)
        z = stats.norm.ppf(1 - p_value / 2) if p_value > 0 else 0
        r = abs(z) / np.sqrt(n)
        rb_cfg = self.inf_cfg["effect_size"]["rank_biserial"]

        if r >= rb_cfg["large"]:
            effect = "大效应"
        elif r >= rb_cfg["medium"]:
            effect = "中效应"
        elif r >= rb_cfg["small"]:
            effect = "小效应"
        else:
            effect = "可忽略"

        return {
            "检验": "Mann-Whitney U",
            "U统计量": round(float(stat), 4),
            "p值": round(float(p_value), 6),
            "秩双列相关_r": round(float(r), 4),
            "效应量解读": effect,
            "显著": p_value < self.inf_cfg["normality"]["alpha"],
        }

    def one_way_anova(
        self,
        df: pd.DataFrame,
        value_col: str,
        group_col: str,
    ) -> dict[str, Any]:
        """
        单因素 ANOVA + Tukey HSD 事后比较 + Eta 方。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        value_col : str
            因变量。
        group_col : str
            分组因子（≥2 水平）。

        Returns
        -------
        dict
            ANOVA 表、Tukey 结果、Eta² 效应量。
        """
        clean = df[[value_col, group_col]].dropna()
        groups = [g[value_col].values for _, g in clean.groupby(group_col)]

        if len(groups) < 2:
            return {"错误": "至少需要 2 组"}

        f_stat, p_value = stats.f_oneway(*groups)

        model_df = clean.copy()
        model_df[group_col] = model_df[group_col].astype("category")
        ols_model = sm.formula.ols(f"{value_col} ~ C({group_col})", data=model_df).fit()
        anova_table = anova_lm(ols_model, typ=2)

        ss_between = float(anova_table.loc[f"C({group_col})", "sum_sq"])
        ss_total = float(anova_table["sum_sq"].sum())
        eta_sq = ss_between / ss_total if ss_total > 0 else 0.0

        eta_cfg = self.inf_cfg["effect_size"]["eta_squared"]
        if eta_sq >= eta_cfg["large"]:
            eta_label = "大效应"
        elif eta_sq >= eta_cfg["medium"]:
            eta_label = "中效应"
        elif eta_sq >= eta_cfg["small"]:
            eta_label = "小效应"
        else:
            eta_label = "可忽略"

        tukey = pairwise_tukeyhsd(
            endog=clean[value_col].values,
            groups=clean[group_col].astype(str).values,
            alpha=self.inf_cfg["normality"]["alpha"],
        )
        tukey_df = pd.DataFrame(
            data=tukey.summary().data[1:],
            columns=tukey.summary().data[0],
        )

        return {
            "检验": "单因素 ANOVA",
            "F统计量": round(float(f_stat), 4),
            "p值": round(float(p_value), 6),
            "Eta方": round(eta_sq, 4),
            "Eta方解读": eta_label,
            "显著": p_value < self.inf_cfg["normality"]["alpha"],
            "Tukey_HSD": tukey_df,
            "ANOVA表": anova_table,
        }

    def workflow2_group_comparison(
        self,
        df: pd.DataFrame,
        value_col: str,
        group_col: str,
    ) -> dict[str, Any]:
        """
        工作流二：根据工作流一路线自动选择并执行组间检验。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        value_col : str
            因变量。
        group_col : str
            分组变量。

        Returns
        -------
        dict
            入场体检结果与具体检验输出。
        """
        eligibility = self.workflow1_eligibility(df, value_col, group_col)
        n_groups = df[group_col].nunique()
        route = eligibility["推荐路线"]

        if n_groups == 2:
            if "非参数" in route:
                test_result = self.mann_whitney_u(df, value_col, group_col)
            else:
                equal_var = "Welch" not in route
                test_result = self.independent_ttest(df, value_col, group_col, equal_var=equal_var)
        else:
            if "非参数" in route:
                groups = [g[value_col].dropna().values for _, g in df.groupby(group_col)]
                stat, p = stats.kruskalwallis(*groups)
                test_result = {
                    "检验": "Kruskal-Wallis",
                    "H统计量": round(float(stat), 4),
                    "p值": round(float(p), 6),
                    "建议": "显著后需 Dunn 检验 + Bonferroni 校正",
                }
            else:
                test_result = self.one_way_anova(df, value_col, group_col)

        return {"入场体检": eligibility, "检验结果": test_result}

    # ------------------------------------------------------------------ #
    # 工作流三：相关分析
    # ------------------------------------------------------------------ #

    def correlation_with_ci(
        self,
        x: pd.Series,
        y: pd.Series,
        method: str = "pearson",
    ) -> dict[str, Any]:
        """
        Pearson 或 Spearman 相关，含 95% 置信区间与 R²。

        Parameters
        ----------
        x, y : pd.Series
            两个数值序列。
        method : str
            pearson 或 spearman。

        Returns
        -------
        dict
            相关系数、CI、p 值、R² 及显著性判断。
        """
        clean = pd.DataFrame({"x": x, "y": y}).dropna()
        n = len(clean)
        if n < 3:
            return {"错误": "有效样本不足"}

        ci_level = self.inf_cfg["correlation"]["confidence_level"]

        if method == "spearman":
            r, p = stats.spearmanr(clean["x"], clean["y"])
            # Fisher z 近似 CI for Spearman
            z = np.arctanh(r)
            se = 1.06 / np.sqrt(n - 3) if n > 3 else np.nan
        else:
            r, p = stats.pearsonr(clean["x"], clean["y"])
            z = np.arctanh(r)
            se = 1 / np.sqrt(n - 3) if n > 3 else np.nan

        if not np.isnan(se):
            z_crit = stats.norm.ppf(1 - (1 - ci_level) / 2)
            ci_low = np.tanh(z - z_crit * se)
            ci_high = np.tanh(z + z_crit * se)
        else:
            ci_low, ci_high = np.nan, np.nan

        ci_contains_zero = (ci_low <= 0 <= ci_high) if not np.isnan(ci_low) else True

        return {
            "方法": method.capitalize(),
            "样本量": n,
            "相关系数": round(float(r), 4),
            f"{int(ci_level*100)}%_CI下限": round(float(ci_low), 4) if not np.isnan(ci_low) else np.nan,
            f"{int(ci_level*100)}%_CI上限": round(float(ci_high), 4) if not np.isnan(ci_high) else np.nan,
            "p值": round(float(p), 6),
            "R方": round(float(r ** 2), 4),
            "CI包含0": ci_contains_zero,
            "显著": (not ci_contains_zero) and p < self.inf_cfg["normality"]["alpha"],
            "建议": (
                "相关性不显著（CI 含 0）" if ci_contains_zero
                else f"{'强' if abs(r) > 0.8 else '中等' if abs(r) > 0.5 else '弱'}相关"
            ),
        }

    def workflow3_correlation_matrix(
        self,
        df: pd.DataFrame,
        method: str = "pearson",
    ) -> pd.DataFrame:
        """
        对全部数值列两两计算相关系数与显著性。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        method : str
            pearson 或 spearman。

        Returns
        -------
        pd.DataFrame
            相关分析汇总表。
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        records: list[dict[str, Any]] = []

        for i, col_x in enumerate(numeric_cols):
            for col_y in numeric_cols[i + 1:]:
                res = self.correlation_with_ci(df[col_x], df[col_y], method=method)
                if "错误" in res:
                    continue
                records.append({
                    "变量X": col_x,
                    "变量Y": col_y,
                    **res,
                })

        return pd.DataFrame(records)

    # ------------------------------------------------------------------ #
    # 工作流四：VIF 与 Cronbach's α
    # ------------------------------------------------------------------ #

    def _compute_vif_table(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算当前变量集的 VIF 表（内部辅助，不含自动剔除逻辑）。

        Parameters
        ----------
        data : pd.DataFrame
            仅含数值自变量的数据。

        Returns
        -------
        pd.DataFrame
            按 VIF 降序排列的结果表。
        """
        vif_warn = self.inf_cfg["vif"]["warning"]
        vif_crit = self.inf_cfg["vif"]["critical"]
        records = []
        for i, col in enumerate(data.columns):
            vif_val = variance_inflation_factor(data.values, i)
            if vif_val > vif_crit:
                advice = f"VIF>{vif_crit}，必须删除该变量或 Ridge/PCA"
            elif vif_val > vif_warn:
                advice = f"VIF>{vif_warn}，存在多重共线性风险"
            else:
                advice = "可接受"
            records.append({
                "变量": col,
                "VIF": round(float(vif_val), 4),
                "建议": advice,
            })
        return pd.DataFrame(records).sort_values("VIF", ascending=False)

    def calculate_vif(self, df: pd.DataFrame, columns: list[str] | None = None) -> dict[str, Any]:
        """
        计算 VIF 并自动剔除高共线性变量；必要时切换 PCA 主成分回归。

        循环机制：若存在 VIF > critical（默认 10），删除 VIF 最高变量后重算，
        直至全部低于阈值。若剩余变量少于 3 个仍存在 VIF>10，则自动调用 PCA。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据（回归自变量）。
        columns : list[str] | None
            参与计算的数值列。

        Returns
        -------
        dict
            包含 vif_table、removed_variables、rescue_method、pca_scores、pca_variance 等。
        """
        numeric_cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        remaining_cols = list(numeric_cols)
        removed_variables: list[str] = []
        vif_crit = self.inf_cfg["vif"]["critical"]

        if len(remaining_cols) < 2:
            return {
                "vif_table": pd.DataFrame({"提示": ["至少需要 2 个变量"]}),
                "removed_variables": removed_variables,
                "final_variables": remaining_cols,
                "rescue_method": "none",
                "pca_scores": None,
                "pca_variance": None,
                "warning": None,
            }

        data = df[remaining_cols].dropna()
        pca_scores: pd.DataFrame | None = None
        pca_variance: pd.DataFrame | None = None
        rescue_method = "none"
        warning: str | None = None

        while len(remaining_cols) >= 2:
            subset = data[remaining_cols]
            vif_table = self._compute_vif_table(subset)
            max_vif = float(vif_table["VIF"].max())

            if max_vif <= vif_crit:
                break

            if len(remaining_cols) < 3:
                warning = "VIF 降维失败，自动切换至 PCA 主成分回归"
                self.logger.warning(warning)
                rescue_method = "pca_fallback"
                reducer = Reducer(self.config)
                pca_scores, pca_variance, _ = reducer.run_pca(df, columns=remaining_cols)
                break

            worst_var = str(vif_table.iloc[0]["变量"])
            remaining_cols.remove(worst_var)
            removed_variables.append(worst_var)
            rescue_method = "iterative_removal"
            self.logger.info("VIF 急救：剔除变量 %s (VIF=%.2f)", worst_var, max_vif)

        final_vif_table = (
            self._compute_vif_table(data[remaining_cols])
            if len(remaining_cols) >= 2
            else pd.DataFrame({"提示": ["变量不足，无法计算 VIF"]})
        )

        return {
            "vif_table": final_vif_table,
            "removed_variables": removed_variables,
            "final_variables": remaining_cols,
            "rescue_method": rescue_method,
            "pca_scores": pca_scores,
            "pca_variance": pca_variance,
            "warning": warning,
        }

    def cronbach_alpha(self, df: pd.DataFrame, columns: list[str] | None = None) -> dict[str, Any]:
        """
        计算 Cronbach's α 内部一致性信度。

        Parameters
        ----------
        df : pd.DataFrame
            量表题项数据。
        columns : list[str] | None
            题项列名。

        Returns
        -------
        dict
            α 值、可接受性判断及删项后 α 参考。
        """
        item_cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        data = df[item_cols].dropna()

        if data.shape[1] < 2:
            return {"错误": "至少需要 2 个题项"}

        alpha = pg.cronbach_alpha(data=data)
        alpha_val = float(alpha[0])

        acceptable = self.inf_cfg["reliability"]["cronbach_acceptable"]
        poor = self.inf_cfg["reliability"]["cronbach_poor"]

        if alpha_val >= acceptable:
            judgment = f"α≥{acceptable}，内部一致性可接受"
        elif alpha_val < poor:
            judgment = f"α<{poor}，信度较差，建议检查删项后 α"
        else:
            judgment = f"{poor}≤α<{acceptable}，信度一般"

        drop_alpha_records = []
        for col in item_cols:
            remaining = [c for c in item_cols if c != col]
            if len(remaining) >= 2:
                a = float(pg.cronbach_alpha(data=data[remaining])[0])
                drop_alpha_records.append({"删除题项": col, "删项后α": round(a, 4)})

        return {
            "Cronbach_alpha": round(alpha_val, 4),
            "题项数": len(item_cols),
            "样本量": len(data),
            "判断": judgment,
            "删项后α": pd.DataFrame(drop_alpha_records).sort_values("删项后α", ascending=False),
        }

    def workflow4_diagnostics(
        self,
        df: pd.DataFrame,
        scale_columns: list[str] | None = None,
        regression_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        工作流四：VIF 回归诊断 + Cronbach's α 信度分析。

        Parameters
        ----------
        df : pd.DataFrame
            输入数据。
        scale_columns : list[str] | None
            量表题项列。
        regression_columns : list[str] | None
            回归自变量列（VIF）。

        Returns
        -------
        dict
            VIF 表与 Cronbach's α 结果。
        """
        vif_result = self.calculate_vif(df, columns=regression_columns)
        return {
            "VIF": vif_result,
            "Cronbach_alpha": self.cronbach_alpha(df, columns=scale_columns),
        }
