# 中国期货日线数据库（`china_futures`）

对应 ETL：`etl/futures/clean_futures_pipeline.py`（清洗、连续合约与后复权重构）与 `verify_futures_cleaned.py`（7 项自动验收）。原始数据为商业终端/数据商导出的 97 品种日线 CSV（合规分层 **D，用户自备，不可再分发**）。

本地为 Parquet + DuckDB（`china_futures.duckdb`），**4 张基表 + 2 个视图**。原始 6 家交易所、97 个品种、2,268,580 行、14 列，经清洗后为下表结构（核查快照 2026-12-23）。

## 1. 表清单

| 表 | 行 × 列 | 主键 | 说明 |
|---|---:|---|---|
| `futures_contracts_daily` | 1,647,508 × 16 | `(exchange, symbol, trade_date)` | 全市场单合约日线事实表（2005-01-04 ~ 2026-06-18；`data_source`: `hist_gm` 1,589,650 行 / `tqsdk` 57,858 行） |
| `futures_main_continuous` | 222,683 × 24 | `(exchange, variety, trade_date)` | 主力连续 + 比例后复权 + 展期价差（覆盖 97 品种） |
| `futures_submain_and_index` | 441,816 × 16 | `(exchange, variety, series_type, trade_date)` | 次主力 `submain_9998` 与持仓加权指数 `index_8888`（含 2026-03~06 重构补齐） |
| `variety_dim` | 97 × 12 | `(exchange, variety)` | 品种中文名、板块、状态、起止日期、合约数、数据提示 |
| `v_main_backtest`（视图） | 222,683 × 27 | — | 主力回测便利视图 |
| `v_term_structure`（视图） | 222,683 × 24 | — | 主力/次主力期限结构与价差视图 |

## 2. 字段结构

### 2.1 `futures_contracts_daily`（16 列）

`exchange`(VARCHAR), `variety`(VARCHAR), `symbol`(VARCHAR，全大写), `raw_symbol`(VARCHAR，保留原始大小写), `contract_month`(VARCHAR), `contract_type`(VARCHAR：`standard` / `monthly_avg`), `trade_date`(DATE), `open`, `high`, `low`, `close`(DOUBLE), `volume`(BIGINT), `open_interest`(BIGINT), `amount`(DOUBLE), `data_source`(VARCHAR：`hist_gm` / `tqsdk`), `is_ohlc_repaired`(BOOLEAN；本地库 39 行为 True)。

### 2.2 `futures_main_continuous`（24 列）

`exchange`, `variety`, `trade_date`, `symbol`（主力合约代码）, `dominant_symbol`（当日主力）, `prev_dominant_symbol`, `is_roll_day`(BOOLEAN), `open`, `high`, `low`, `close`(DOUBLE), `volume`(BIGINT), `open_interest`(BIGINT), `amount`(DOUBLE), `adj_factor`(DOUBLE，首日 1.0，比例后复权因子), `adj_open`, `adj_high`, `adj_low`, `adj_close`(DOUBLE), `roll_return`(DOUBLE，换月日新主力真实涨跌幅), `cum_roll_spread`(DOUBLE), `data_source`, `is_open_fixed`(BOOLEAN，天勤段 9999 主力开盘价校准标记), `is_reconstructed`(BOOLEAN)。

### 2.3 `futures_submain_and_index`（16 列）

`exchange`, `variety`, `series_type`（`submain_9998` / `index_8888`）, `symbol`, `underlying_symbol`, `trade_date`, `open`, `high`, `low`, `close`(DOUBLE), `volume`(BIGINT), `open_interest`(BIGINT), `amount`(DOUBLE), `data_source`, `is_reconstructed`(BOOLEAN), `is_ohlc_repaired`(BOOLEAN)。

### 2.4 `variety_dim`（97 行 × 12 列）

`exchange`, `variety`, `variety_name_cn`, `sector`（板块：股指/国债/贵金属/有色金属/黑色系/能源化工/农产品/软商品/新能源/航运/建材林木）, `status`, `first_date`, `last_date`, `n_trading_days_main`(BIGINT), `n_contracts`(BIGINT), `total_contract_rows`(BIGINT), `has_tq_update`(BOOLEAN), `data_caveat`(VARCHAR)。

`status` 分布（实测）：`active_2026_06` 80 个、`active_missing_tq_update` 10 个、`delisted_or_renamed` 7 个。

## 3. 已知口径坑与警告

- **无结算价字段**：原数据只有 `OHLCV + open_interest (+ amount)`，**没有 `settlement` / `pre_settlement`**。不要假设存在结算价；展期/保证金类研究需自行补充。
- **`amount` 在 2026-03 之后为空**：`hist_gm` 段（≤ 2026-02-27）`amount` 完整；`tqsdk` 追更段（2026-03-02 ~ 2026-06-18）`amount` 为 NULL（`futures_contracts_daily` 57,858 行全空；`futures_main_continuous` 6,000 行全空）。使用成交额因子时须在 2026-02-27 截断或另行替换。
- **10 个停更/未追更品种**：`status = 'active_missing_tq_update'`，最后日期停在 2026-02-27 或 2025-12-19：`SHFE(AD, OP)`、`DCE(BZ, LG, LF, PPF, VF)`、`CZCE(PL)`、`GFEX(PD, PT)`。做 2026-03 之后的全市场横截面时必须在 `variety_dim` 中按 `status = 'active_2026_06'` 过滤，避免用“停更=无数据”误判。
- **7 个退市/更名老品种**：`CZCE` 的 `ER, LR, ME, RO, TC, WS, WT`（`delisted_or_renamed`），部分无 9999 连续合约，仅以单合约保留。
- **大商所月均价期货**：`DCE` 的 `L / PP / V` 含 `2602F~2606F` 特殊合约，已用 `contract_type = 'monthly_avg'` 与标准月度合约隔离；`LF/PPF/VF` 为月均价期货且无天勤追更。
- **中金所起始日期**：`CFFEX` 自 2012-02-14 起（缺 `IF` 2010-04 ~ 2012-02 初期数据）；国债期货 `T/TF/TS/TL` 与股指 `IF/IC/IH/IM` 均在中金所。
- **拼接暗雷已修复**（使用时仍应理解）：小写/大写 symbol 统一；`CZCE` 天勤段 3 位合约码还原 4 位；天勤段 9999 主力开盘价用 `dominant_symbol` 官方 `open` 校正；2026-03-02 ~ 2026-06-18 的 `8888/9998` 按单合约重构并标 `is_reconstructed = TRUE`；异常 OHLC / 0 价 K 线修复并标 `is_ohlc_repaired = TRUE`。
- **比例后复权**：`adj_*` 换月日收益率严格等于新主力真实涨跌幅（误差 < 5e-16），`roll_return` 与 `cum_roll_spread` 可用于展期收益研究；不要直接用 `close` 跨月计算收益。
- **双重来源段**：2026-03-02 之前为 `hist_gm`，之后为 `tqsdk`；复核时应按 `data_source` 分段抽检。
- 本库为商业数据衍生，不入公共仓库；合规要求见 [README.md](README.md) 分层 D。
