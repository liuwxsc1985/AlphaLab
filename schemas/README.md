# 数据表结构与合规分层（Schemas）

本目录记录 AlphaLab 研究数据底座的真实表结构、行列规模、主键与已知口径坑，内容按本地清理库/研究库**只读实测**核对（统计快照：2026-12-23）。**本仓库不包含任何原始或衍生数据文件**；下列文件只在本地数据目录（`<DATA_ROOT>`）生成，体积大且受上游许可约束。

## 1. 合规分层（Tier）

| 层级 | 定义 | 数据源 / 表 | 使用要求 |
|---|---|---|---|
| **A. CC0 / 开放直取** | 公开许可的元数据快照或开放 API，可直接获取 | arXiv 元数据快照（`snapshot`、`papers`）、DBLP（`dblp_topconf`） | 遵守源站许可/API 限速；保留来源与许可说明；快照体量大（`snapshot` 约 1.54 GB），不入库 |
| **B. 开放学术/官方（需署名与注意）** | 学术或官方机构公开数据，需署名并注意第三方条款 | OSAP（`osap_catalog`、`osap_returns`）、Kenneth French Data Library（`kf_factors`）、World Bank、BIS、FRED（`fred_macro`） | 引用原始出处；**FRED 托管部分第三方版权序列**（如 `SP500`、`BAMLH0A0HYM2`、`BAMLC0A0CM` 等），使用前核对原始提供方条款，不可无授权再分发 |
| **C. 免费 API / 公共网页抓取脚本** | 通过免费 API 或公开网页获取元数据/摘要，脚本需节制使用 | OpenAlex / Crossref 期刊摘要（`top_finance`、`repec_finance`）、NBER（`nber_papers`）、Semantic Scholar（`s2_citations`）、HuggingFace Daily Papers（`hf_daily_papers`）、Europe PMC（`europepmc_cross`）、东方财富数据中心事件与宏观（`cn_events`、`cn_evt_*`、`cn_macro`） | 遵守 API 配额、robots 与限速；**不得批量再分发原始摘要/全文/原始 JSON 载荷**；仅作研究元数据索引，正文与摘要引用需署名 |
| **D. 商业 / 授权（用户自备）** | 需购买或授权，用户自行提供，仓库只含清洗代码 | Tushare（`market/`、`reference/`、`extra/`、`pit_daily/`、`financial/`）、CSMAR（`annual_financials`、`quarterly_financials`、`quarterly_opening_restated`、`field_dictionary`）、中国期货日线（`futures_*`、`variety_dim`）、中国城市统计年鉴（`city_panel_*`、`city_dim`、`indicator_dictionary`） | 必须自行取得合法授权；派生数据库同样不得公开再分发；本仓库只提供清洗/建库脚本与结构文档 |

> 提示：ETL 脚本只读原始文件、不修改源数据；任何上游数据源的使用都应以原始许可协议为准。本仓库的 [NO_CLAUDE.md](../NO_CLAUDE.md) 是作者独立声明，不改变第三方数据许可。

## 2. 表结构文档索引

| 文档 | 覆盖的数据域 | 主要表 / 文件 |
|---|---|---|
| [ashare_core.md](ashare_core.md) | A 股日频行情、交易状态、估值/资金/两融、北向、PIT 财务日频与参考表 | `market/YYYY.parquet`、`reference/market_status/YYYY.parquet`、`extra/YYYY.parquet`、`extra/hk_hold.parquet`、`pit_daily/YYYY.parquet`、`financial/*.parquet`、`reference/*` |
| [ashare_financials_csmar.md](ashare_financials_csmar.md) | CSMAR 全量财务清洗库（Parquet + DuckDB） | `annual_financials`、`quarterly_financials`、`quarterly_opening_restated`、`field_dictionary` |
| [china_futures.md](china_futures.md) | 中国期货全市场单合约日线、主力连续、次主力/指数、品种维表 | `futures_contracts_daily`、`futures_main_continuous`、`futures_submain_and_index`、`variety_dim` |
| [china_city_yearbook.md](china_city_yearbook.md) | 中国城市统计年鉴地级市面板（2000–2024） | `city_panel_raw`、`city_panel_linear`、`city_dim`、`indicator_dictionary` |
| [scholar_global_and_cn.md](scholar_global_and_cn.md) | Scholar 学术文献元数据与中文宏观/事件表 | `snapshot`、`papers`、`top_finance`、`repec_finance`、`nber_papers`、`osap_catalog`、`osap_returns`、`kf_factors`、`fred_macro`、`hf_daily_papers`、`s2_citations`、`europepmc_cross`、`dblp_topconf`、`cn_macro`、`cn_events`、`cn_evt_*` |

## 3. 跨库通用约定

- **路径**：所有 ETL 输出目录通过环境变量或相对默认路径指定（见 [etl/README.md](../etl/README.md)），仓库与文档不包含本机绝对路径。
- **主键与排序**：详见各分文档；Parquet 均使用 ZSTD（清洗库按年/按表分区），DuckDB 单文件库含同名基表与少量便利视图。
- **PIT 与防泄露**：财务与事件数据必须按“公告日/可得日 < 交易日”使用；`pit_daily/` 由 `financial/` 严格对齐生成（`pit_violations = 0`）。
- **数据不入库**：`*.parquet / *.duckdb / *.db / *.sqlite / *.csv（数据）` 均在 `.gitignore` 中；`schemas/` 只写结构与注意事项，不复制数据。
- **免责声明**：以下结构仅描述本地研究库实测结果，不构成数据授权或投资建议；使用前请以原始数据源条款为准。
