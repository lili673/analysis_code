# 数据目录说明

本目录用于存放**本地原始数据**，不会随 Git 仓库上传（已在 `.gitignore` 中排除）。

## 如何使用

1. 将你的数据文件放入此目录，例如：
   ```
   data/raw_survey.csv
   data/customer_2024.xlsx
   ```

2. 在项目根目录运行：
   ```bash
   python main.py
   ```
   并在 `main.py` 底部改为：
   ```python
   run_pipeline(data_path="data/raw_survey.csv")
   # Excel 示例：
   # run_pipeline(data_path="data/customer_2024.xlsx", sheet_name=0)
   ```

## 支持的格式

| 格式 | 扩展名 | 说明 |
|------|--------|------|
| CSV | `.csv` | UTF-8 编码推荐 |
| Excel | `.xlsx`, `.xls` | 需已安装 `openpyxl` |

## 自动处理规则（读取时生效）

| 规则 | 行为 |
|------|------|
| 特殊缺失值 | `-999`、`-99`、`-99.0` 自动转为 `NaN` |
| ID 列识别 | 列名含 `ID`、`id`、`编号` 的第一列设为索引，不参与统计 |
| 缺失率 / 填充 | 按 `config/config.yaml` 中 `missing_rate` 规则自动处理 |

## 数据格式建议

- **一行一样本**，每一列一个变量
- 尽量使用**英文或中文列名**，避免首尾空格
- 分类变量用文本或整数编码均可
- 量表题项列建议统一命名（如 `题项1`…`题项5` 或 `Q1`…`Q5`），便于 Cronbach's α 自动识别

## 隐私与安全

- **不要**将含个人身份信息（姓名、手机号、身份证等）的文件提交到 Git
- 私有仓库阶段也建议对敏感列做脱敏后再分析
- 若需共享示例数据，请提供脱敏后的 `data/sample_public.csv` 并单独评估是否上传

## 输出位置

清洗、变换后的建模数据会写入（运行后自动生成，不在本目录）：

```
reports/cleaned_data.csv
reports/variable_processing_log.json
```
