# Scholar 学术元数据与中文宏观/事件表（`scholar`）

对应抓取/整理脚本：`etl/scholar/`（10 个脚本 + `tests/test_scholar.py`）。数据默认落在 `$ALPHALAB_SCHOLAR_HOME`（缺省 `~/AlphaLab/scholar`）下的 `raw/` 与 `parquet/`。各表按来源分为合规层级 **A / B / C**（见 [README.md](README.md)），**本仓库不包含任何 parquet 数据**；下表为本地研究库实测快照（2026-12-23），行数随抓取时间变化。

## 1. 总览

| 表（`parquet/*.parquet`） | 行 × 列 | 来源 / 合规层 | 时间范围 | 主要用途 |
|---|---:|---|---|---|
| `snapshot` | 3,294,281 × 12 | Kaggle arXiv 元数据快照 / A | 2007-05-23 ~ 2026-12-11（提交） | arXiv 论文元数据离线底库（约 1.54 GB，不入库） |
| `papers` | 356 × 12 | arXiv API 增量同步 / A | 2026-12-08 ~ 2026-12-21 | 关注 track 论文（quant 101 / cross_domain 129 / ml_stat 126） |
| `top_finance` | 38,673 × 16 | OpenAlex / Crossref / C | — | 顶级金融/经济期刊论文元数据 + 摘要 |
| `repec_finance` | 35,208 × 20 | RePEc / Crossref / C | — | 补充 JPE 等期刊元数据（与 `top_finance` 有重叠，见警告） |
| `nber_papers` | 36,639 × 12 | NBER 公开 API / C | 1973–2026 | NBER 工作论文元数据 |
| `osap_catalog` | 331 × 42 | Open Source Asset Pricing / B | — | 331 个异象/因子定义与统计 |
| `osap_returns` | 1,242,124 × 7 | OSAP 月度组合收益 / B | 1926-01-30 ~ 2025-12-31 | 信号组合月度收益（long/short/多空） |
| `kf_factors` | 308,949 × 7 | Kenneth French Data Library / B | 1926-07 ~ 2025-12 | 因子与行业组合月度收益 |
| `fred_macro` | 156,991 × 5 | FRED / B（注意第三方版权序列） | 1919-01-01 ~ 2026-12-22 | 30 个宏观序列长表 |
| `hf_daily_papers` | 2,053 × 15 | HuggingFace Daily Papers / C | 2026-08-11 ~ 2026-12-21 | 每日论文榜、代码仓库与 AI 摘要 |
| `s2_citations` | 556 × 15 | Semantic Scholar / C | — | 论文引用数/参考文献数富化（364 条 found） |
| `europepmc_cross` | 2,500 × 13 | Europe PMC / C | — | 5 个跨学科主题文献元数据与摘要 |
| `dblp_topconf` | 1,650 × 10 | DBLP / A | — | 顶会论文元数据 |
| `cn_macro` | 57,715 × 9 | 东方财富/商务部/财新/国家金融与发展实验室/世界银行/BIS / C | 1960-12-31 ~ 2026-12-23 | 72 个中国宏观序列长表 |
| `cn_events` | 199,277 × 12 | 东方财富数据中心 / C | 公告日 2020-01-01 ~ 2026-12-23；事件日 2009-03-28 ~ 2026-12-23 | A 股事件统一长表（4 类事件，含重复行，见警告） |
| `cn_evt_buyback` | 5,147 × 31 | 东方财富数据中心 / C | 2020-01-02 ~ 2026-12-23 | 回购事件明细（含 `raw_json`） |
| `cn_evt_earnings_forecast` | 103,517 × 27 | 东方财富数据中心 / C | 2020-01-02 ~ 2026-12-23 | 业绩预告明细（含 `raw_json`） |
| `cn_evt_holder_change` | 74,647 × 27 | 东方财富数据中心 / C | 公告日 2020-01-01 起 | 股东增减持明细（含 `raw_json`） |
| `cn_evt_lockup_release` | 15,966 × 27 | 东方财富数据中心 / C | 事件日 2020-01-02 ~ 2026-12-23 | 限售解禁明细（`notice_date` 全空，见警告） |
| `snapshot_smoke` | 14 × 12 | 测试用小型快照 / A | — | 冒烟测试样例（非研究表） |

## 2. 字段结构（核心表）

### 2.1 `snapshot` / `papers` / `snapshot_smoke`（12 列，同构）

`id`(VARCHAR), `title`(VARCHAR), `abstract`(VARCHAR), `authors`(VARCHAR), `categories`(VARCHAR), `primary_cat`(VARCHAR), `submitted`(TIMESTAMP), `updated`(TIMESTAMP), `doi`(VARCHAR), `journal_ref`(VARCHAR), `track`(VARCHAR：quant / cross_domain / ml_stat / other), `source`(VARCHAR)。`snapshot` 全部来自 `kaggle_snapshot`；`papers` 来自 `arxiv_sync`，按 `id` 幂等合并并优先保留 sync 版本。

### 2.2 `top_finance`（16 列）

`id`, `doi`, `journal`（代码：JF / JFE / RFS / JFQA / ECMA / QJE / RoF；JPE 待补）, `journal_name`, `title`, `abstract`, `has_abstract`(BOOLEAN), `authors`, `pub_year`(INTEGER), `pub_date`(DATE), `cited_by_count`(BIGINT), `type`, `is_oa`(BOOLEAN), `oa_url`, `topics`, `source`（openalex）。

- 期刊行数（实测）：JF 11,306、ECMA 7,297、QJE 6,576、JFE 4,885、JFQA 4,122、RFS 3,288、RoF 1,199；**共 7/8 刊，JPE 待补**（OpenAlex 2026 起 cursor 翻页需免费 API key，无 key 时预算/分页受限；可在首次抓取或补抓脚本中设置 `OPENALEX_API_KEY` 后继续）。
- 摘要覆盖不均（如 JFE 仅 430 行有摘要，JF 4,020/11,306）；`doi` 38,230/38,673 非空。按 `id` 去重，行数与抓取时点有关。

### 2.3 `repec_finance`（20 列）

`id`, `doi`, `journal`（JPE 15,869 / ECMA 7,334 / QJE 6,682 / JFQA 4,127 / RoF 1,196）, `journal_name`, `issn`, `title`, `abstract`, `has_abstract`, `authors`(VARCHAR[]), `pub_year`, `pub_date`, `cited_by_count`, `type`, `url`, `volume`, `issue`, `pages`, `publisher`, `source`（crossref）, `fetched_at`。

> **⚠ 两个必须处理的问题**
> 1. **778 条无标题的期刊期次包装 DOI**：`title IS NULL/空` 的 778 行全部是 `type = 'journal-issue'`（JPE 708、QJE 47、ECMA 23），DOI 形如 `10.1111/ecta.2008.76.issue-1`，不是论文记录；分析前必须过滤 `type = 'journal-issue'` 或要求 `title IS NOT NULL`。
> 2. **与 `top_finance` 有 19,093 个 DOI 重叠**（小写 DOI 匹配：ECMA 7,263、QJE 6,521、JFQA 4,119、RoF 1,190；`repec_finance` 内部 DOI 无重复）。合并两表时必须先按 `lower(doi)` 去重并标注来源优先级；**不要用 title 连接**（NULL 标题会产生大量伪匹配）。

### 2.4 `nber_papers`（12 列）

`id`, `title`, `abstract`, `authors`(VARCHAR[]), `pub_date`, `year`(INTEGER), `display_date`, `programs`(VARCHAR[]), `program_names`(VARCHAR[]), `url`, `doi`, `source`（nber）。

> **⚠ 摘要被截断到 300 字符**：`length(abstract)` 实测最小 43、最大 **300**（大量恰好 300），不能用于全文嵌入/完整摘要分析；需要完整摘要时回到 NBER 原始页面或仅使用标题/元数据。

### 2.5 `osap_catalog` / `osap_returns`

- `osap_catalog`（331 行 × 42 列）：`acronym`, `long_name`, `authors`, `year`, `journal`, `cat_signal`, `cat_form`, `cat_data`, `cat_economic`, `acronym2`, `sign`, `return`, `t_stat`, `stock_weight`, `ls_quantile`, `quantile_filter`, `portfolio_period`, `start_month`, `filter`, `sample_start_year`, `sample_end_year`, `predictability_op`, `signal_rep_quality`, `evidence_summary`, `key_table_op`, `test_in_op`, `notes`, `detailed_definition`, `gscholar_cites_202509`, `code_url`, `code_file`, `code_function`, `has_python`, `is_annual`, `is_monthly`, `n_months`, `first_date`, `last_date`, `doc_source`, `author_group`, `author_norm`, `citation` 等（Open Source Asset Pricing 元数据）。
- `osap_returns`（1,242,124 行 × 7 列）：`signalname`(VARCHAR), `port`(VARCHAR；`01`–`10`、`LS` 等), `date`(DATE，月末), `ret`(DOUBLE), `signallag`(DOUBLE), `nlong`(BIGINT), `nshort`(BIGINT)；覆盖 1926-01-30 ~ 2025-12-31。研究时注意 `signallag` 与月度再平衡滞后。

### 2.6 `kf_factors` / `fred_macro`

- `kf_factors`（308,949 × 7）：`dataset`, `freq`, `date`(DATE), `factor`, `value`(DOUBLE), `unit`（如 `percent_per_month`）, `source`。数据集行数：`F-F_Research_Data_Factors` 110,256、`F-F_Research_Data_5_Factors_2x3` 100,200、`49_Industry_Portfolios` 58,996、`F-F_Momentum_Factor` 27,457、`10_Industry_Portfolios` 12,040。归因与基准时注意月频/日频混存（`freq` 列区分）。
- `fred_macro`（156,991 × 5）：`series_id`, `category`, `date`(DATE), `value`(DOUBLE), `source`（FRED URL）。共 30 个序列（如 `DGS10`, `T10Y2Y`, `DGS2`, `DGS30`, `T10Y3M`, `BAA10Y`, `DCOILWTICO`, `VIXCLS`, `EFFR`, `VXNCLS` 等），1919-01-01 ~ 2026-12-22。**FRED 托管序列中 `SP500`、`BAMLH0A0HYM2`、`BAMLC0A0CM` 等属第三方版权数据**，使用与再分发前需核对原始提供方条款。

### 2.7 其他学术表

- `hf_daily_papers`（2,053 × 15）：`arxiv_id`, `title`, `summary`, `authors`, `published_at`(TIMESTAMP), `upvotes`, `num_comments`, `github_repo`, `github_stars`, `project_page`, `ai_summary`, `ai_keywords`, `organization`, `url`, `source`；2026-08-11 ~ 2026-12-21，摘要来自 HF 页面，不宜批量再分发。
- `s2_citations`（556 × 15）：`lookup_id`, `s2_paper_id`, `arxiv_id`, `doi`, `title`, `year`, `venue`, `citation_count`, `influential_citation_count`, `reference_count`, `fields_of_study`, `is_oa`, `oa_pdf_url`, `fetched_at`, `found`(BOOLEAN)；556 次查询中 364 条命中，适合作为论文引用富化示例而非全量引用图。
- `europepmc_cross`（2,500 × 13）：`id`, `pmid`, `doi`, `theme`（5 主题各 500 左右：survival_hazard 520、network_contagion 520、causal_inference 513、info_entropy_ts 482、phase_transition_ews 465 含叠加重叠）, `title`, `abstract`, `has_abstract`, `authors`, `journal`, `pub_year`, `cited_by_count`, `is_oa`, `source`。摘要仅作研究检索，勿批量再分发。
- `dblp_topconf`（1,650 × 10）：`dblp_key`, `title`, `authors`, `venue`（AAAI 389、ICLR 378、KDD 375、NeurIPS 266、ICML 242）, `year`, `ee_url`, `doi`, `query_topic`, `matched_arxiv_id`, `source`（dblp）。

### 2.8 `cn_macro`（9 列）

`series_id`, `category`, `name`, `freq`, `date`(DATE), `value`(DOUBLE), `unit`, `source`, `fetched_at`。72 个序列、57,715 行、1960-12-31 ~ 2026-12-23；来源包括东方财富数据中心（货币/活动/通胀/国债收益率/LPR/Shibor/70 城房价）、商务部、财新/标普 PMI、国家金融与发展实验室/国家资产负债表研究中心杠杆率、世界银行、BIS 等。抓取脚本对无法访问的 NBS 站点已降级/经由镜像覆盖；使用前核对单位与发布滞后。

### 2.9 中国事件表（`cn_events` 与 `cn_evt_*`）

- `cn_events`（199,277 × 12）：`event_type`（`earnings_forecast` 103,517 / `holder_change` 74,647 / `lockup_release` 15,966 / `buyback` 5,147）, `code6`, `symbol`, `notice_date`(DATE), `event_date`(DATE), `report_date`(DATE), `subtype`, `val1`, `val1_name`, `val2`, `val2_name`, `source`。
- `cn_evt_*` 是分事件明细表（各 27–31 列，含 `code6`, `symbol`, `name`, `notice_date`, `event_date`, 业务字段以及 `raw_json` 原始载荷）；常用研究字段优先用结构化列，`raw_json` 体积大且含供应商原始文本/备注，不宜公开再分发。

> **⚠ 必须处理的四个数据质量问题**
> 1. **`cn_events.parquet` 有 2,512 行完全重复记录**（所有列相同，按全列 `SELECT DISTINCT *` 计数 2,512 行冗余）。入库分析前必须按全列或业务主键去重（仅按 `(symbol, event_date, event_type, subtype)` 去重会误删同日多笔合法事件）。
> 2. **`cn_evt_lockup_release` 的 `notice_date` 100% 为空**（15,966/15,966 全 NULL），只有 `event_date`（2020-01-02 ~ 2026-12-23）可用。做 PIT 事件研究时必须明确“以解禁事件日作为可得日”的假设，并注意无法还原公告日带来的前视风险。
> 3. **`cn_evt_holder_change` 中 1,851 行 `event_date < 2020-01-01`**（尽管 `notice_date` 从 2020-01-01 起）；做事件窗口过滤时不要假设 `event_date` 一定 ≥ 2020，PIT 对齐应优先使用 `notice_date`（或 `eitime` 可得时间），必要时剔除或单独审计。
> 4. **公告日与事件日不同**：`cn_events` 的 `notice_date` 为公告日（2020-01-01 起），`event_date` 最早可追溯到 2009-03-28；事件研究必须按公告日可执行/可交易，避免用事件日提前知晓。
>
> 另外：`cn_events` 仅覆盖 2020 年起公告（东方财富数据中心抓取范围），2020 年前无事件记录；`raw_json` 里的字段命名/单位与结构化列不完全一致，使用前以清洗列与字典为准。

## 3. 合规提醒

- A 层（`snapshot`、`papers`、`dblp_topconf`）：保留来源与许可信息，控制抓取频率；`snapshot` 体积大，不入公共仓库。
- B 层（`osap_*`、`kf_factors`、`fred_macro`）：署名原始作者/机构；FRED 第三方版权序列（如 `SP500`、`BAMLH0A0HYM2`、`BAMLC0A0CM`）不得随意再分发。
- C 层（`top_finance`、`repec_finance`、`nber_papers`、`hf_daily_papers`、`s2_citations`、`europepmc_cross`、`cn_macro`、`cn_events`、`cn_evt_*`）：遵守 API/网站条款与限速，不批量再分发摘要或原始 JSON；本仓库只提供抓取与整理脚本。
- 本仓库不包含上述任何数据文件，也不对数据完整性或投资适用性作担保。
