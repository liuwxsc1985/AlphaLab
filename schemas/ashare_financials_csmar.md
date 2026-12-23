# CSMAR A 股财务清洗库（`ashare_financials`）

对应 ETL：`etl/csmar_financials/clean_pipeline.py`（清洗/建库）与 `verify_cleaned.py`（自动校验）。原始数据为商业授权 **CSMAR（国泰安）A 股财务合并表**，属于合规分层 **D（用户自备，不可再分发）**。

本地库为 Parquet + DuckDB 单文件（`ashare_financials.duckdb`），共 **4 张基表 + 2 个便利视图**。原始合并 CSV 中的多子表重复字段已通过 `COALESCE` 合并为规范列，并删除年度 86 列 / 季度 75 列纯冗余元数据列；`证券代码` 固定 6 位 `VARCHAR`（保留前导零），数值指标统一 `DOUBLE`，日期为 `DATE`。

## 1. 表清单（实测规模）

| 表 | 行 × 列 | 时间范围 | 说明 |
|---|---:|---|---|
| `annual_financials` | 95,486 × 864 | 年度 `1990–2025`（`报告期` 为 `YYYY-12-31`） | 年度清洗主表，按 `(证券代码, 年份)` 排序；主键唯一 |
| `quarterly_financials` | 328,367 × 762 | `1990-12-31` ~ `2026-03-31` | 季度清洗主表，仅含标准季末报告期 `03-31 / 06-30 / 09-30 / 12-31` |
| `quarterly_opening_restated` | 77,500 × 762 | `1994-01-01` ~ `2025-01-01` | 原季度表中的 `YYYY-01-01` 期初/上年年末重述行**无损归档**；与季度主表合计 405,867 行 |
| `field_dictionary` | 1,626 × 10 | — | 清洗后全量字段字典（非空数、非空率、CSMAR 代码、来源表、释义） |
| `v_annual_core`（视图） | 95,486 × 44 | — | 年度核心字段精选视图 |
| `v_quarterly_core`（视图） | 328,367 × 43 | — | 季度核心 43 个高频指标视图 |

> 校验断言（来自 `verify_cleaned.py`）：`annual = 95,486`、`quarterly = 328,367`、`opening = 77,500`，`quarterly + opening = 405,867`；季度主表 `MM-DD` 仅 `{03-31, 06-30, 09-30, 12-31}`，归档表仅 `01-01`；年度 `(证券代码, 年份)` 与季度 `(证券代码, 季度日期)` 零重复；DuckDB 与 Parquet 行数/逐行 `EXCEPT` 一致。

## 2. 核心字段结构

### 2.1 `annual_financials`（864 列）

- 维度/元数据：`证券代码`(VARCHAR 6), `年份`(INTEGER), `报告期`(DATE，衍生 `MAKE_DATE(年份,12,31)`), `股票简称`, `报表类型编码`, `公告来源`, `行业代码`, `行业名称`, `行业代码1`, `行业名称1`。
- 差错更正与公告：`是否发生差错更正`(TINYINT), `差错更正披露日期`(VARCHAR), `年报公布日期`(DATE；原始 CSV 列名)。
- 财务指标：按 CSMAR 子表归并，包含资产负债表（`资产总计`, `负债合计`, `归属于母公司所有者权益合计`, `货币资金` 等）、利润表（`营业总收入`, `营业收入`, `营业利润`, `利润总额`, `净利润`, `归属于母公司所有者的净利润` 等）、现金流量表（`经营活动产生的现金流量净额`, `投资活动产生的现金流量净额`, `筹资活动产生的现金流量净额` 等）、比率与每股指标（`流动比率`, `资产负债率`, `净资产收益率（ROE）A`, `每股收益1` 等），全部 `DOUBLE`。

### 2.2 `quarterly_financials` / `quarterly_opening_restated`（各 762 列）

- 维度/元数据：`证券代码`(VARCHAR 6), `季度日期`(DATE), `年份`(INTEGER), `季度`(INTEGER，1–4), `股票简称`, `报表类型编码`, `公告来源`, `行业代码`, `行业名称`, `行业代码1`, `行业名称1`。
- `季度日期` 为报告期期末日（`03-31/06-30/09-30/12-31`）；原始 `01-01` 行（上年末/期初重述行）已剥离到 `quarterly_opening_restated`，防止把期初行误当新报告期。
- 残留的空值率较高的列、跨子表同名列均按 `COALESCE` 优先级回填（资产负债表 → 现金流量表直接法/间接法 → 盈利能力 → 每股指标 → 比率结构 → 发展能力 → 经营能力 → 现金流分析 → 披露财务指标 → 相对价值指标 → 股利分配 → 风险水平 → 财务指标）；差错更正标记与披露日期保留。

### 2.3 `field_dictionary`（1,626 行 × 10 列）

| 列 | 类型 | 说明 |
|---|---|---|
| `table_name` | VARCHAR | `annual_financials` / `quarterly_financials` / `quarterly_opening_restated` / `field_dictionary` 等 |
| `col_order` | INTEGER | 列顺序 |
| `column_name` | VARCHAR | 清洗后列名 |
| `data_type` | VARCHAR | `VARCHAR` / `INTEGER` / `DATE` / `DOUBLE` / `TINYINT` |
| `non_null_count` | BIGINT | 非空行数 |
| `total_rows` | BIGINT | 表总行数 |
| `non_null_rate` | DOUBLE | 非空率（0–1） |
| `csmar_code` | VARCHAR | CSMAR 原始字段代码（无则 `DERIVED`） |
| `source_table` | VARCHAR | 来源子表/清洗说明（如 `国泰安标准字段`、`清洗衍生`） |
| `description` | VARCHAR | 字段中文释义 |

## 3. 使用注意事项

- 年度表覆盖 1990–2025 会计年度；季度表覆盖至 2026Q1（`2026-03-31`）；归档表保留至 `2025-01-01`。
- `证券代码` 一定是 6 位字符串（例如 `000001`、`600519`），**不要转成整数**导致前导零丢失。
- 该库是**报告期口径**的财务事实表，不包含公告日/可得日；用于回测/因子研究时必须按公告日（如 `年报公布日期`、`差错更正披露日期`）或与 `financial/`（Tushare 含 `ann_date/effective_ann_date`）配合做 PIT 对齐，否则会产生前视偏差。
- 原始 CSMAR 数据与清洗后的 Parquet/DuckDB 均**不入本仓库**；`field_dictionary.csv` 仅为字典，也不随仓库分发（公开文档只保留结构说明）。
- 校验脚本中的 7 家代表公司抽检仅用于本地全量库核验；公开仓库不包含原始 CSV 与大型 Parquet。
