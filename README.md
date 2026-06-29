# 我的数据分析代码库

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

配置驱动的 Python 数据分析流水线，覆盖 **数据概览 → 可视化 → 预处理 → 统计推断** 全流程。  
所有决策阈值集中在 `config/config.yaml`，业务代码不硬编码边界。

> **文档**：中文方法论见 [overview.md](overview.md) · English methodology: [overview.en.md](overview.en.md)  
> **English README**: [README.en.md](README.en.md)

---

## 功能概览

| 阶段 | 模块 | 能力 |
|------|------|------|
| Stage 0 | `stage_0_overview` | 缺失率决策、描述统计、偏度/CV 建议 |
| Stage 1 | `stage_1_viz` | 直方图+箱线图、散点矩阵、热力图、小提琴图 |
| Stage 2 | `stage_2_preprocess` | 清洗、Log/sqrt/Box-Cox 变换、PCA、t-SNE |
| Stage 3 | `stage_3_eda` | 正态性/方差齐性、t 检验/ANOVA、相关+VIF、Cronbach's α |

**增强能力**：CSV/Excel 自动识别 · ID 列索引 · 特殊缺失值转 NaN · VIF 循环剔除 + PCA 回退 · 显著性结果标红 · 导出清洗数据与处理日志

---

## 项目结构

```
analysis_code/
├── config/config.yaml       # 全部阈值（缺失率、偏度、VIF 等）
├── data/                    # 本地原始数据（不上传 Git，见 data/README.md）
├── src/stages/              # 四阶段分析模块
├── src/utils/               # 日志、报表、导出工具
├── main.py                  # 流水线入口
├── overview.md              # 方法论（中文）
├── overview.en.md           # Methodology (English)
├── requirements.txt
└── reports/                 # 运行产物（自动生成，已 gitignore）
```

---

## 快速开始

### 1. 克隆与安装

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 演示运行（无需数据文件）

```bash
python main.py
```

### 3. 使用自己的数据

将文件放入 `data/`，然后：

```python
# main.py 底部
run_pipeline(data_path="data/your_data.csv")

# Excel
run_pipeline(data_path="data/your_data.xlsx", sheet_name=0)
```

### 4. 自定义分析参数

```python
run_pipeline(
    data_path="data/your_data.csv",
    group_col="分组",              # 组间检验 / 小提琴图分组列
    value_col="消费金额",          # 因变量
    scale_columns=["题项1", "题项2", "题项3"],   # Cronbach's α
    regression_columns=["年龄", "收入", "满意度"],  # VIF 自变量
)
```

`scale_columns` / `regression_columns` 留空时会自动推断（`题项*` 前缀列、其余数值列）。

---

## 运行输出

| 文件 | 说明 |
|------|------|
| `reports/analysis_report.md` | 各阶段 Markdown 汇总（p&lt;0.05 显著结果加粗标红） |
| `reports/figures/` | 图表（直方图、热力图、Q-Q 图、t-SNE 等） |
| `reports/cleaned_data.csv` | 清洗 + 变换 + 标准化后的建模数据 |
| `reports/variable_processing_log.json` | 各变量处理记录 |
| `reports/analysis.log` | 运行日志 |

---

## 配置说明

修改 `config/config.yaml` 即可调整决策边界，无需改业务代码：

| 配置节 | 典型阈值 |
|--------|----------|
| `missing_rate` | &lt;5% 删行 · 5–20% 填充 · &gt;20% 未知类别 · &gt;40% 弃用字段 |
| `descriptive_stats.skewness` | ±0.5 对称 · ±1.0 中等偏斜 · &gt;±1.0 严重偏斜 |
| `outlier.iqr_multiplier` | 1.5×IQR |
| `inference.vif` | warning=5 · critical=10（自动循环剔除） |
| `preprocessing.transform` | 变换后偏度目标 ±0.5 |

---

## 首次上传 GitHub（私有仓库）

```bash
cd analysis_code

git init
git add .
git status          # 确认 reports/、data/*.csv、.venv/ 未被跟踪
git commit -m "Initial commit: config-driven analysis pipeline"

# 在 GitHub 创建 Private 空仓库后：
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

准备公开（Public）前请检查：无敏感数据、无 `.env`、README 与 overview 已更新。

---

## API 速查

```python
from src.stages.stage_0_overview import load_data, calculate_missing_rate, descriptive_stats
from src.stages.stage_1_viz import Visualizer
from src.stages.stage_2_preprocess import Preprocessor, Transformer, Reducer
from src.stages.stage_3_eda import Inference

df = load_data("data/your_data.csv")
config = yaml.safe_load(open("config/config.yaml"))

missing_table = calculate_missing_rate(df, config)
viz = Visualizer(config)
viz.run_standard_plots(df, group_col="分组", value_col="消费金额")
```

---

## 依赖

pandas · numpy · matplotlib · seaborn · scipy · statsmodels · scikit-learn · pingouin · factor-analyzer · PyYAML · openpyxl · tabulate

---

## 注意事项

1. **Shapiro 检验**：n &gt; 5000 时过于敏感，请结合 Q-Q 图（`config` → `shapiro_max_n`）。
2. **t-SNE**：仅用于可视化，不用于建模或新样本投影。
3. **峰度极高字段**：IQR 异常值建议保留，符合 overview 业务规则。
4. **数据隐私**：原始数据放 `data/`，默认不提交 Git。

---

## License

MIT — 见 [LICENSE](LICENSE)
