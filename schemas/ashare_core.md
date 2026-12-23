# A 股核心研究数据底座（`<DATA_ROOT>`）

对应 ETL：`etl/ashare/etl_qlib.py`（行情/参考表/状态）、`etl/ashare/etl_extra.py`（估值/资金流/两融）、`etl/ashare/etl_financial_and_hkhold.py`（Tushare 财务、北向、指数、宏观），以及 `pit-build` 生成 `pit_daily/`。数据源属于合规分层 **D（Tushare / 商业授权，用户自备）**，除公开指数基础信息外不可再分发。

> 统计为本地研究库快照（2026-12-23）实测；随增量更新会变化。所有 Parquet 均为 ZSTD 压缩、按年分区。

## 1. `market/YYYY.parquet` — A 股日频行情（2000–2026）

- 合计 **18,179,173 行**；时间范围 `2000-01-04` ~ `2026-12-04`（6,524 个交易日，逐年文件 53–55 MB）。
- 单一宽表，主键 `(date, symbol)`，列（17）：

| 列 | 类型 | 说明 |
|---|---|---|
| `date` | DATE | 交易日 |
| `symbol` | VARCHAR | AlphaLab 格式 `SH600519` / `SZ000001`（大写交易所前缀） |
| `open_adj`, `high_adj`, `low_adj`, `close_adj`, `vwap_adj` | FLOAT | 复权价（qlib `factor` 复权口径，`raw × factor`） |
| `factor` | FLOAT | 复权因子 |
| `open_raw`, `high_raw`, `low_raw`, `close_raw`, `vwap_raw` | FLOAT | 不复权价（四舍五入到 0.01） |
| `amount_cny` | DOUBLE | 成交额（元；`amount(千元) × 1000`） |
| `volume_shares` | BIGINT | 成交量（股；`volume × factor × 100` 取整） |
| `is_suspended` | BOOLEAN | 停牌标记（缺行/NaN 与零成交区分；本地库停牌行 576,278） |
| `is_zero_volume` | BOOLEAN | 零成交标记（本地库 0 条；不要用 `volume==0` 判断停牌） |

注意事项：
- 复权收益用于因子与收益；涨跌停/价格过滤用 `*_raw`；**不要使用前复权**（qlib 因子是后复权归一化价，`adj_x = raw_x × factor`）。
- 停牌是缺失行 / `close_adj` 为 NaN（`is_suspended=True`），不是零成交；时序窗口按交易日计、停牌日保留 NaN，持仓在停牌期锁定。
- 该表由 qlib_bin + Tushare `stk_limit` / `daily_basic` 生成；原始 qlib / Tushare 文件不随仓库分发。

## 2. `reference/market_status/YYYY.parquet` — 逐日交易状态与涨跌停（2000–2026）

- 与 `market/` 对齐：**18,179,173 行**，列（20）：

| 列 | 类型 | 说明 |
|---|---|---|
| `date`, `symbol` | DATE, VARCHAR | 主键 |
| `prev_close_raw` | FLOAT | 上一有效交易日不复权收盘价 |
| `ref_price` | FLOAT | 除权除息参考价（用于计算涨跌停） |
| `up_limit`, `down_limit` | FLOAT | 最终采用的涨停/跌停价 |
| `up_limit_vendor`, `down_limit_vendor` | FLOAT | Tushare `stk_limit` 厂商值 |
| `up_limit_derived`, `down_limit_derived` | FLOAT | 规则推导值（主板 10%、ST 5% 代理、科创/创业改革后 20% 等） |
| `limit_source` | VARCHAR | `vendor`（15,915,945）/ `derived`（2,080,652）/ `none`（182,576） |
| `limit_is_5pct` | BOOLEAN | 5% 涨跌停（ST 代理；本地库 563,303 行为 True） |
| `limit_anomaly` | BOOLEAN | 价格超出规则幅度异常标记（1,783 行为 True，需当日禁交易/复核） |
| `total_share`, `float_share` | DOUBLE | 总股本 / 流通股本 |
| `total_mv`, `circ_mv` | DOUBLE | 总市值 / 流通市值 |
| `turnover_rate`, `turnover_rate_f` | FLOAT | 换手率 / 自由流通换手率 |
| `basic_close` | FLOAT | `daily_basic` 收盘价（核对用） |

## 3. `extra/YYYY.parquet` — 估值 / 资金流 / 两融旁表（2009–2026）

- 合计 **14,756,792 行**（`2009-01-05` ~ `2026-12-04`），主键 `(date, symbol)`。
- **Schema 随年份演进**：
  - 2009 年（及更早只有 daily_basic 的年份）：12 列 — `turnover_rate`, `turnover_rate_f`, `volume_ratio`, `pe_ttm`, `pb`, `ps_ttm`, `dv_ttm`, `total_mv`, `circ_mv`, `free_share`, `date`, `symbol`。
  - 2010 年起：24 列，追加资金流 `mf_net_elg`, `mf_net_lg`, `mf_net_md`, `mf_net_sm`, `mf_net_big`, `mf_gross_amt2`, `mf_net_total` 与两融 `mg_rzye`, `mg_rqye`, `mg_rz_netbuy`, `mg_rzmre`, `mg_rzrqye`。
- 加载到研究面板时 `mg_*`（两融）必须**自动滞后 1 个交易日**（`availability.py` 的 `next_trading_day` / `auto_lag=1`），避免泄露；`$ep_ttm/$bp/$dv_ttm/$turnover` 等为收盘后同日可得。

## 4. `extra/hk_hold.parquet` — 北向持股（2016–2026）

- 合计 **4,219,521 行**，`2016-06-29` ~ `2026-09-30`，覆盖 3,965 个 `symbol`；列（7）：`date`(DATE), `symbol`(VARCHAR), `ts_code`(VARCHAR), `name`(VARCHAR), `vol`(BIGINT), `ratio`(DOUBLE, 持股占比), `exchange`(VARCHAR)。
- **重大制度断点**：港交所自 **2024-08-19** 起停止披露北向资金每日持股明细，改为季度披露；`2024-08-19` 之后本地库仅 27,810 行（自 `2024-09-30` 起季度末）。因此 `$hk_ratio` 在 `availability.py` 中标记为 `daily_discontinued`、`live_daily_eligible=False`，默认禁止进入实盘候选池（研究模式可显式放行但记录排除项）。
- 严格过滤沪深 A 股（SH/SZ A 股代码），不含港股通之外的品种。

## 5. `pit_daily/YYYY.parquet` — 严格 PIT 财务日频面板（2009–2026）

- 合计 **15,390,271 行**，`2009-01-05` ~ `2026-12-04`，主键 `(date, symbol)`，列（17）：

`date`(DATE), `symbol`(VARCHAR), `roe_dt`, `roa`, `ocf_to_debt`, `ocf_to_shortdebt`, `debt_to_assets`, `grossprofit_margin`, `dt_netprofit_yoy`, `profit_dedt`, `total_assets`, `goodwill`, `accounts_receiv`, `notes_receiv`, `total_hldr_eqy_exc_min_int`, `n_cashflow_act`, `n_income_attr_p`（其余均为 FLOAT）。

- 生成规则：由 `alphalab pit-build` 通过 DuckDB ASOF JOIN 将 `financial/` 对齐到交易日，严格满足 **`effective_ann_date < trade_date`**（公告日下一交易日生效），不随后视修订覆盖历史；目标 `pit_violations == 0`。
- 其中 `goodwill_ratio`（商誉/总资产）等由加载层计算；`fina_indicator` 的 `ann_date` / `effective_ann_date` 是 PIT 对齐依据（见下节警告）。

## 6. `financial/` — Tushare 原始财务表（PIT 对齐前）

四个 Parquet，按 `symbol` + `end_date` 存储，含公告日与版本列：

| 文件 | 行数 | 列数 | 唯一 `(symbol,end_date)` 键数 | `ann_date` 范围 | 版本列实况 |
|---|---:|---:|---:|---|---|
| `income.parquet` | 438,242 | 86 | 351,396 | 1998-01-05 ~ 2026-12-16 | `report_type` 全为 `1`；`update_flag`: `0`=261,711 / `1`=176,531；`f_ann_date` 无空值 |
| `balancesheet.parquet` | 415,031 | 153 | 289,120 | 1998-01-20 ~ 2026-12-16 | `report_type` 全 `1`；`update_flag`: `0`=259,221 / `1`=155,810 |
| `cashflow.parquet` | 405,364 | 98 | 315,871 | 2006-01-18 ~ 2026-12-16 | `report_type` 全 `1`；`update_flag`: `0`=232,193 / `1`=173,171 |
| `fina_indicator.parquet` | 205,480 | 111 | 175,759 | 1999-02-09 ~ 2026-12-03 | **`f_ann_date` 与 `update_flag` 两列 100% 为 NULL**（各 205,480 行全空） |

> **⚠ PIT 使用警告**
> 1. **多版本行**：`income` / `balancesheet` / `cashflow` 中同一 `(symbol, end_date)` 存在多条记录（行数显著多于键数；`update_flag` 区分原始/更新版本，`ann_date` / `f_ann_date` / `effective_ann_date` 给出可得时间）。对接 PIT 面板时**不得直接按 `end_date` 去重取最新**；必须按公告日与版本规则（或只使用 `effective_ann_date < trade_date` 的 ASOF 对齐结果）选择当时可知版本。
> 2. **`fina_indicator` 缺失版本元数据**：`fina_indicator.parquet` 虽有 `f_ann_date`、`update_flag` 列名，但全部为空，无法据此判断财务指标修订版本；`etl_financial_and_hkhold.py` 的 `FIN_STRING_COLS` 对 `fina_indicator` 仅保留 `ts_code/ann_date/end_date`。因此 `pit_daily` 对 `fina_indicator` 字段的严格对齐依赖 `effective_ann_date`（由 `ann_date` 推导），对需要版本追溯的字段应回到三大报表并检查 `update_flag`。
> 3. `report_type` 均为合并报表口径（`1`）；`comp_type` / `end_type` 等字符串列保留原值。

## 7. `reference/` — 参考表与隔离副本

| 文件/目录 | 规模 | 列/说明 |
|---|---|---|
| `calendar.parquet` | 6,524 行，`2000-01-04` ~ `2026-12-04` | `date`(DATE), `cal_idx`(INTEGER), `year`(SMALLINT) |
| `security.parquet` | 6,178 行 | `symbol`, `board`（`MAIN_SH` 1,846 / `MAIN_SZ` 1,643 / `CHINEXT` 1,454 / `STAR` 622 / `BJ` 607 / `INDEX` 6）, `name`, `industry`, `area`, `list_date`, `qlib_first_date`, `qlib_last_date`, `delist_date_est`, `in_stock_basic`, `n_valid_days`, `n_suspended_days` |
| `membership.parquet` | csi300 1,227 / csi500 2,471 / csi800 64,344 / csi1000 3,352 / csi1800 5,532 行 | `index_name`, `symbol`, `start_date`, `end_date`；仅作辅助，不可替代官方成分生效日 |
| `index_daily.parquet` | 31,841 行，6 个指数，`2005-01-04` ~ `2026-12-04` | 与 `market` 同结构的价格/成交字段（19 列）+ `prev_close_raw`, `ref_price`；用于基准/对冲腿 |
| `tushare_index_daily/` | 隔离的 Tushare 指数日线原始副本 | 按 `code_hash` 分文件，不绑定研究主流程 |
| `macro/` | 隔离的 Tushare 宏观副本（如 `moneyflow_hsgt_*`） | 原始副本，仅作研究参考 |

## 8. 通用注意事项

- **公告日 vs 报告期**：财务与事件必须按 `effective_ann_date < trade_date` / `next trading day` 生效；不要用 `end_date` 当作可得日。
- **股票池**：剔除 BJ、INDEX；上市满 120 日；ST 为 `limit_is_5pct` 代理时需在压力测试中说明；指数成分仅辅助。
- **前视风险**：`extra` 两融字段已自动滞后 1 日；`hk_hold` 2024-08-19 后为季度披露且默认禁入实盘；`market_status` 的 `limit_anomaly` 行当日应禁止交易或单独审计。
- **合规**：`market`/`extra`/`financial` 等衍生自 Tushare（分层 D），不得公开再分发；本仓库不包含这些文件。
