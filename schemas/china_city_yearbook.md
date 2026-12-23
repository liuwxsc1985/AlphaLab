# 中国城市统计年鉴面板（`china_city_yearbook`）

对应 ETL：`etl/city_yearbook/clean_city_pipeline.py` 与 `verify_city_cleaned.py`。原始 Excel 为中国城市统计年鉴面板数据（2000–2024 年，地级市），属于合规分层 **D（用户自备，不可再分发）**；清洗输出为 Parquet + DuckDB（`china_city_yearbook.duckdb`），**4 张基表 + 2 个视图**。

## 1. 表清单（实测）

| 表 | 行 × 列 | 主键 | 说明 |
|---|---:|---|---|
| `city_panel_raw` | 7,425 × 211 | `(城市代码, 年份)` | 原始观测面板（297 个地级市 × 25 年 = 7,425；6 维 + 205 指标），ZSTD，按代码+年份升序 |
| `city_panel_linear` | 7,425 × 211 | `(城市代码, 年份)` | 线性插值面板，同结构同排序；**不篡改任何原始非空观测**，仅补原始 NULL（23,636 格） |
| `city_dim` | 297 × 6 | `城市代码` | 城市行政区划维表：`城市代码`(VARCHAR 6), `城市`(VARCHAR), `省份代码`(VARCHAR 6), `省份`(VARCHAR), `胡焕庸线`(VARCHAR：东南侧 267 / 西北侧 30), `是否直辖市`(VARCHAR：是 4 / 否 293) |
| `indicator_dictionary` | 205 × 17 | `col_order` / `indicator_name` | 205 个有效指标字典（覆盖率、生命周期、口径预警） |
| `v_city_core`（视图） | 7,425 × 42 | — | 6 维 + 36 个核心指标 |
| `v_city_2024_active`（视图） | 7,425 × 77 | — | 剔除 2024 年无真实观测的停更指标后可用视图（6 维 + 71 个 `active_2024` 指标） |

### `city_panel_raw` / `city_panel_linear` 列结构

- 6 个维度列：`年份`(INTEGER，2000–2024)、`省份`(VARCHAR)、`城市`(VARCHAR)、`省份代码`(VARCHAR 6 位，补前导零)、`城市代码`(VARCHAR 6 位，补前导零)、`胡焕庸线`(VARCHAR)。
- 205 个指标列：全部 `DOUBLE`，列名保留原年鉴完整名称（含括号单位，如 `地区生产总值(万元)`、`常住人口城镇化率(%)`）。
- 原始 215 列 → 211 列：已删除 4 列 — `Unnamed: 214`（末尾未命名列，仅单个城市-年份含脏标注文本，按“末尾脏标注列”通用逻辑整列剥离）、`工商税收(万元)`、`城乡居民生活用电量(万千瓦时)`、`居民人均生活用电量(千瓦小时)`（后三列 100% 全空）。`clean_city_pipeline.py` 支持环境变量 `CITY_YEARBOOK_WATERMARK`（可选）校验该脏标注文本；默认只断言该列恰有 1 个非空单元格。

### `indicator_dictionary`（17 列）

`col_order`(INTEGER), `indicator_name`(VARCHAR), `metric_base`(VARCHAR，去单位名), `unit`(VARCHAR), `first_year` / `last_year`(INTEGER，原始有值年份起止), `years_with_data`(INTEGER), `non_null_raw_all`(BIGINT), `rate_raw_all`(DOUBLE), `rate_raw_2015_2024`(DOUBLE), `count_raw_2024`(BIGINT), `rate_raw_2024`(DOUBLE), `rate_linear_all`(DOUBLE), `rate_linear_2015_2024`(DOUBLE), `count_linear_2024`(BIGINT), `status`(VARCHAR), `quality_note`(VARCHAR)。

`status` 分布（实测）：`active_2024` **71** 个、`recent_partial` **27** 个（2024 无值但 2020–2023 有零星观测）、`discontinued_pre2020` **107** 个（2020–2024 零观测，最后值 ≤ 2019）。合计 205。

## 2. 关键口径与已知坑（务必阅读）

1. **ARIMA 工作表被明确排除**：原始 Excel 只有 `原始数据` 与 `线性插值` 两个 sheet 入 Parquet/DuckDB；`ARIMA填补(慎用)` sheet **完全跳过、未入库**。因此 2020–2024 年停更指标不会被 ARIMA 外推；线性插值也不对停更指标做区间外推。
2. **线性插值表的 1 处非破坏性修复**：原 `线性插值` sheet 中有 1 格与原始观测不一致（`2008 嘉兴市 铁路货物运量(万吨)`：原始表 29.0，插值 sheet 28.0）。按“原始非空观测绝不被插值篡改”原则，`city_panel_linear` 保留 **29.0**；其余 23,636 个原始 NULL 由插值表补齐。校验脚本会检查该规则。
3. **2017 年三次产业口径跳变**：2017 年 `第一产业增加值(万元)`、`第二产业增加值(万元)`、`第三产业增加值(万元)` 及三项占 GDP 比重共 **6 个指标**仅京津沪渝 4 个直辖市有值（4/297），并非单位错误，而是 2018 年鉴仅公布市辖区口径所致。同年 `地区生产总值(万元)` 仅 251/297 城有值、`地区生产总值增长率(%)` 仅 3 城有值。跨年面板比较或计算三产结构时须剔除/慎用 2017 年截面。
4. **户籍人口 vs 常住人口年份交替（禁止混拼）**：
   - `户籍人口(万人)`：近年仅 2021–2022 年有值（2020、2023、2024 无值）；
   - `常住人口(万人)`：近年仅 2020/2023/2024 年有值（2021–2022 无值）；
   - `城镇户籍人口(万人)`：仅 2021–2022 年有值；`城镇常住人口(万人)`：仅 2020 年有值；`常住人口城镇化率(%)`：仅 2023–2024 年有值（2023 起新增口径）。
   两组人口指标年份交替，**严禁直接混拼为连续人口序列**；字典 `quality_note` 已逐列标注。
5. **恒等式与覆盖率**：GDP = 一产 + 二产 + 三产 与三产比重恒等式一致率约 99.985%；使用前应检查目标指标在年份/城市上的覆盖。`indicator_dictionary` 的 `status` 严格按是否有真实观测生成，`v_city_2024_active` 只用 2024 年有真实观测的指标。
6. **主键与一致性**：`(城市代码, 年份)` 零重复，6 位代码无前导零丢失；Parquet 与 DuckDB 全表逐行 `EXCEPT` 差异为 0；输出表不包含 `Unnamed: 214` 与 3 个全空列。
7. **合规**：城市年鉴原始 Excel 与清洗后数据为受限数据，不入公共仓库；本仓库只包含清洗脚本与结构说明。原始/清洗文件路径通过 `CITY_YEARBOOK_RAW_DIR`、`CITY_YEARBOOK_OUT_DIR`、`CITY_YEARBOOK_XLSX` 环境变量配置。
