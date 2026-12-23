# 常见数据源获取指南（小白一键直达）

AlphaLab 仓库与 wheel **不包含任何数据文件**，只提供获取/清洗脚本、表结构与研究代码。本页把“去哪里拿数据、哪些免费、哪些要注册 Key、哪些必须商业授权、以及每类数据能解锁什么功能/策略”集中说清楚。

- 所有命令默认在**仓库根目录**执行；使用虚拟环境时把 `python` 换成本环境的解释器（Windows `.venv\Scripts\python.exe`，macOS/Linux `.venv/bin/python`）。
- 有 pip 依赖的脚本请先 `pip install -e .`（城市年鉴 Excel 另需 `pip install -e ".[etl]"`）。
- 免费的学术/宏观抓取默认写到 `$ALPHALAB_SCHOLAR_HOME`（缺省 `~/AlphaLab/scholar`）下的 `raw/` 与 `parquet/`。设置好该环境变量后，MCP 的 `query_data` 与 `search_scholar` 就能读取这些本地 parquet。
- 所有来源都请**先读其官方条款**：只抓取许可允许的公开数据，遵守限速/robots，不批量再分发摘要或商业/授权数据。

## 1. 三分钟一键拉免费数据（免注册/免 Key，默认只拉 Qlib + AKShare 财报）

**直接运行 `python etl/fetch_free_data.py`（不带参数）默认只拉两样**：
1. **Qlib 社区 A 股日频行情**（`chenditc/investment_data`）→ 自动调用 `etl/ashare/etl_qlib.py` 生成 `<ALPHALAB_DATA_ROOT>/market/` 与 `reference/`；
2. **AKShare 近 5 年季度三大财报 + 公告日**（`etl/fetch_akshare_financials.py`）→ `<ALPHALAB_DATA_ROOT>/financial_ak/`（优先用 `stock_yjbb_em` 公告日、缺失时用法定最晚披露日兜底并标 `ann_date_source` 防穿越；需 `pip install akshare` 或 `pip install -e ".[etl]"`）。

**默认不拉 OSAP、Kenneth French、FRED、论文或宏观数据**。

### 零成本全量 A 股：`--preset free_full`（免 Tushare / CSMAR）

想要跑通微盘 / 全 A 股 + ETF 策略（含 `DIP V10-R2 S2` / `V10-R5 S5` 的近似复现）时，显式运行：

```bash
python etl/fetch_free_data.py --preset free_full --dry-run   # 先预览 5 步依赖顺序
python etl/fetch_free_data.py --preset free_full             # 首次礼貌限速约 15-40 分钟
```

预设按依赖顺序执行 5 项：`qlib` → `akshare_financials` → `baostock_daily` → `akshare_etf_pledge` → `build_free_bundle`。

1. `etl/fetch_qlib_data.py`：Qlib 日频行情 → `<ALPHALAB_DATA_ROOT>/market/`、`reference/`；
2. `etl/fetch_akshare_financials.py`：近 5 年季度三大表 + 公告日 → `<ALPHALAB_DATA_ROOT>/financial_ak/`；
3. `etl/fetch_baostock_daily.py`：逐股断点续拉 BaoStock 日线 `turn / peTTM / pbMRQ / psTTM / pcfNcfTTM / isST` 与季度股本 `totalShare` → `raw/baostock/`（支持 `--skip-shares` 更快，`--only-symbols` 调试）；
4. `etl/fetch_akshare_etf_pledge.py`：10 只核心 ETF（`fund_etf_hist_em`）→ `etf_daily/`，以及每周股权质押比例快照（动态尝试 `stock_gpzy_pledge_ratio_em` / `stock_em_gpzy_pledge_ratio`）→ `pledge_raw/`；
5. `etl/build_free_bundle.py`：纯本地离线适配（无网络），生成带 `is_st` 与 `±5% / ±10% / ±20%` 舍入涨跌停的 `reference/market_status/YYYY.parquet`、`extra/YYYY.parquet`、`pit_daily/YYYY.parquet`（严格 `effective_ann_date < trade_date`）、因果市值 `market_cap = close_raw * total_share`（缺股本保持 null）与周度→日度 `ffill` 质押，以及 `dip_compat/{val,pledge}.parquet`、`dip_compat/etf_daily/*.csv` 兼容输出。既有输出默认逐文件跳过，只有显式 `--overwrite` 才覆盖；也可用 `--out-root <dir>` 另写目录。

**诚实边界（务必知悉）**：① 单只股票的两融（融资融券）历史仍有限，免费包不提供完整 `mg_*` 两融明细；② 退市股覆盖弱于 CSMAR / Tushare（BaoStock 与 Qlib 社区快照对长期退市样本覆盖不完整）；③ 首次全量运行受礼貌限速影响约 15–40 分钟，开启季度股本抓取会更久（可加 `--skip-shares`，此时 `market_cap` 可能为空）；④ **不含中国期货 CTA**，`01_best_sharpe_4leg_rp` 的 CTA 腿仍需自备合规期货数据；⑤ 质押比例为东方财富周度快照（%），`dip_compat` 为研究兼容近似，不等同商业库逐公告 PIT。

### Windows（PowerShell）

```powershell
python etl\fetch_free_data.py --dry-run   # 预览默认 Qlib + AKShare 财报计划；去掉 --dry-run 即执行
python etl\fetch_free_data.py --list      # 查看全部可选数据源与预设
```

### macOS / Linux / WSL

```bash
python etl/fetch_free_data.py --dry-run   # 预览默认 Qlib + AKShare 财报计划；去掉 --dry-run 即执行
python etl/fetch_free_data.py --list      # 查看全部可选数据源与预设
```

单独运行某一项：

```bash
python etl/fetch_qlib_data.py --skip-etl --target-dir ~/.qlib/qlib_data/cn_data
python etl/fetch_akshare_financials.py --start-year 2021
```

如需其他免费学术/宏观数据，再显式传 `--preset starter` / `macro` / `factors` / `papers` / `cn` / `all_free`：

```bash
python etl/fetch_free_data.py --preset starter
```

常用选项：

| 选项 | 作用 |
|---|---|
| `--list` | 打印数据源总表（key、所属预设、是否免 Key、对应脚本、近似输出表、说明） |
| `--preset {default,free_full,qlib,akshare_financials,starter,macro,factors,papers,cn,all_free}` | 不传参数默认 `default`（只拉 Qlib + AKShare 财报）；`free_full` 为 5 步零成本全量 A 股；也可显式选其他预设或用 `--only key1,key2` |
| `--home <DIR>` | 指定 Scholar 根目录（默认 `$ALPHALAB_SCHOLAR_HOME` 或 `~/AlphaLab/scholar`） |
| `--dry-run` | 只打印将执行的真实命令，**不联网、不写文件** |
| `--continue-on-error` | 某个来源失败/限流时继续抓其余来源；结尾打印汇总表，只要有失败就非零退出 |

预设一览（实际执行会按依赖排序，例如 OSAP 先于 `kf_fred` 的 DuckDB 交叉校验，arXiv 先于 Semantic Scholar 富化）：

| 预设 | 包含数据源 | 适合谁 |
|---|---|---|
| `free_full` | `qlib` + `akshare_financials` + `baostock_daily` + `akshare_etf_pledge` + `build_free_bundle` | 零成本全量 A 股（ST/涨跌停、PIT 财务、因果市值/质押、核心 ETF、DIP 兼容表）；首次约 15–40 分钟，无完整两融历史/无期货 CTA |
| `starter` | `osap` + `kf_fred` + `cn_macro` + `hf_papers` | 第一次上手：因子异象、宏观、最新论文都有一点，全部免 Key |
| `macro` | `kf_fred` + `cn_macro` | 宏观/资产配置研究 |
| `factors` | `osap` + `kf_fred` | 因子/异象研究 |
| `papers` | `arxiv_recent` + `hf_papers` + `nber_repec` + `cross_bio_dblp` | 文献/论文标签挖掘 |
| `cn` | `cn_macro` + `cn_events` | 中国市场宏观与 A 股事件研究 |
| `all_free` | 全部 10 个免 Key/尽力而为来源（含 `top_finance`、`s2_citations`） | 想一次收齐；`top_finance`/`s2_citations` 建议配可选 Key 更稳，详见第 3 节 |

单独抓取示例：

```bash
python etl/fetch_free_data.py --only osap,kf_fred --home ./scholar --continue-on-error
```

> 说明：`fetch_cn_events.py` 默认会用参考表 `security.parquet`（`ALPHALAB_SCHOLAR_REFERENCE` 或 `<home>/../data/reference/security.parquet`）做 DuckDB 校验。若参考表不存在，`fetch_free_data.py` 会自动拆成 `--fetch-only` + `--build-only`，照常生成事件表并跳过该校验；之后可用 `ALPHALAB_SCHOLAR_REFERENCE` 指定参考表再重跑 `--validate-only`。

## 2. 免费数据源总表（免注册/免 Key）

以下来源均**无需注册或 API Key**（部分可选离线文件导入）。表内“MCP 用法”默认指已经设置 `ALPHALAB_SCHOLAR_HOME` 指向输出根目录：

- `query_data`：严格只读 DuckDB SQL，可查 `ALPHALAB_SCHOLAR_HOME/parquet/` 下**所有** parquet 表；
- `search_scholar`：参数化全文检索，覆盖 8 个文本表（`papers`、`snapshot`、`top_finance`、`repec_finance`、`nber_papers`、`hf_daily_papers`、`dblp_topconf`、`europepmc_cross`）。

| 数据源 | 官方入口 | 内容与合规提醒 | AlphaLab 脚本 → 输出表（近似规模） | 解锁的 MCP 用法 |
|---|---|---|---|---|
| **Kenneth French Data Library** | <https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html> | 因子/行业组合（月度+日度）；学术公开数据，发表请按官网要求署名引用 | `etl/scholar/fetch_kf_fred.py` → `parquet/kf_factors.parquet`（约 30.9 万行） | `query_data` |
| **FRED** | <https://fred.stlouisfed.org/> | 30 个美国/全球宏观序列（利率、信用利差、波动率、通胀、就业等）；**`SP500`、`BAMLH0A0HYM2`、`BAMLC0A0CM` 等属于第三方版权序列**，使用/再分发前请核对原始提供方条款 | `etl/scholar/fetch_kf_fred.py` → `parquet/fred_macro.parquet`（约 15.7 万行）；部分序列可能受限或抓取失败，以 manifest 为准 | `query_data` |
| **Open Source Asset Pricing（OSAP）** | <https://www.openassetpricing.com/>（代码/数据：<https://github.com/OpenSourceAP/CrossSection>） | 331 个异象因子目录 + 月度多空/分位组合收益；学术开放数据，注意署名；月度收益文件较大（脚本有 300MB 单文件上限）。网络不可达时可用 `--returns-file <PredictorPortsFull.csv|.parquet|.zip>` 手动导入 | `etl/scholar/fetch_osap.py` → `parquet/osap_catalog.parquet`（~331 行）、`parquet/osap_returns.parquet`（~124 万行） | `query_data` |
| **arXiv** | <https://arxiv.org/>（官方 API：<https://info.arxiv.org/help/api/index.html>；Kaggle CC0 元数据镜像：<https://www.kaggle.com/datasets/Cornell-University/arxiv>） | 最新 quant-fin / ML / 交叉学科论文元数据；遵守 arXiv API 限速与条款。Kaggle 镜像 `arxiv-metadata-oai-snapshot.json` 为 CC0 元数据快照（文件很大，不入库），下载后离线导入 | `etl/scholar/scholar.py --home <home> sync` → `parquet/papers.parquet`（默认回溯 14 天，单次最多约 410 篇）；离线快照：`python etl/scholar/scholar.py --home <home> import-snapshot --input <path/to/arxiv-metadata-oai-snapshot.json>` → `parquet/snapshot.parquet`（~329 万行） | `search_scholar`、`query_data` |
| **Hugging Face Daily Papers** | <https://huggingface.co/papers> | 每日论文榜、upvotes、关联 GitHub 仓库与 AI 摘要；Papers With Code 已并入 Hugging Face（代码/榜单信息在 HF 页面与 `github_repo` 字段体现）。摘要为页面文本，仅作检索索引，不宜批量再分发 | `etl/scholar/fetch_hf_papers.py` → `parquet/hf_daily_papers.parquet`（~2,000 行 / 默认近 60 天） | `search_scholar`、`query_data` |
| **DBLP（SPARQL）** | <https://sparql.dblp.org/> | 顶会论文元数据（AAAI、ICLR、KDD、NeurIPS、ICML 等），只有标题/作者/ venue 等，**无摘要**；DBLP 元数据以 CC0 / ODC-BY 方式开放（以官网最新声明为准），遵守 SPARQL 端点限速 | `etl/scholar/fetch_cross_bio_dblp.py` → `parquet/dblp_topconf.parquet`（~1,650 行） | `search_scholar`、`query_data` |
| **Europe PMC** | <https://europepmc.org/>（REST API：<https://europepmc.org/RestfulWebService>） | 跨学科高被引主题文献元数据 + 摘要（另含 bioRxiv 预印本）；遵守 API 条款，摘要仅作研究检索，不再分发 | `etl/scholar/fetch_cross_bio_dblp.py` → `parquet/europepmc_cross.parquet`（~2,500 行） | `search_scholar`、`query_data` |
| **NBER Working Papers** | <https://www.nber.org/papers> | NBER 工作论文元数据；免费公开，但**摘要被截断到 300 字符**，不适合全文嵌入 | `etl/scholar/fetch_nber_repec.py` → `parquet/nber_papers.parquet`（~3.7 万行） | `search_scholar`、`query_data` |
| **Crossref** | <https://www.crossref.org/>（REST API：<https://api.crossref.org/>） | RePEc/Crossref 金融经济期刊元数据；与 `top_finance` 有大量 DOI 重叠，且含 778 条无标题 `journal-issue` 期次行，合并前请先按 `lower(doi)` 去重并过滤 `type='journal-issue'` | `etl/scholar/fetch_nber_repec.py` → `parquet/repec_finance.parquet`（~3.5 万行；可用 `--crossref-only`） | `search_scholar`、`query_data` |
| **中国公开宏观** | World Bank：<https://data.worldbank.org/>；BIS：<https://www.bis.org/statistics/>；东方财富数据中心：<https://data.eastmoney.com/> | 东方财富公开接口（货币/活动/通胀/国债收益率/LPR/Shibor/70 城房价等）+ MOFCOM + 财新 PMI + NIFD/CNBS + World Bank + BIS，共 72 个序列；NBS `data.stats.gov.cn` 直连返回 403，脚本已用东财镜像覆盖。晨报/发布滞后与单位以源站为准 | `etl/scholar/fetch_cn_macro.py` → `parquet/cn_macro.parquet`（~5.8 万行 / 72 序列） | `query_data` |
| **中国公开事件（A 股）** | 东方财富数据中心：<https://data.eastmoney.com/> | 业绩预告、回购、股东增减持、限售解禁 4 类事件（公告日 2020-01-01 起）；公开网页接口，注意限速。已知质量问题：`cn_events` 有 2,512 行完全重复、`lockup_release` 的 `notice_date` 全空、`holder_change` 有 1,851 行 `event_date` 早于 2020；`raw_json` 含原始文本，不宜公开再分发。详见 [schemas/scholar_global_and_cn.md](../schemas/scholar_global_and_cn.md) | `etl/scholar/fetch_cn_events.py` → `parquet/cn_events.parquet`（~20 万行）+ `parquet/cn_evt_*.parquet`（4 张明细表） | `query_data` |

补充：`scholar.py` 还提供 `search`、`score`、`digest`、`stats` 等子命令，可基于已抓取的 `papers.parquet` 做本地检索与日报/灵感生成；完整参数见 `python etl/scholar/scholar.py --help` 或各脚本 `--help`。

## 3. 需要免费注册 / API Key 的来源（强烈建议小白先去办的）

### 3.1 OpenAlex（免费 API Key，补齐金融/经济八大顶刊）

- 官方入口：<https://openalex.org/>（注册免费账号后申请 API Key，填入环境变量 `OPENALEX_API_KEY`；脚本也支持 `--api-key`）。
- 为什么建议先办：OpenAlex 2026 年 `cursor` 翻页需要 API key；**无 Key 时共享每日预算很低（约 $0.10/天/IP），容易 HTTP 429/403，分页会被截断，JPE 等期刊补不齐**。有 Key 后脚本自动切换 cursor 翻页。
- 脚本与输出：`python etl/scholar/fetch_top_finance.py`（或 `python etl/fetch_free_data.py --only top_finance`）→ `parquet/top_finance.parquet`（~3.9 万行，覆盖 JF、JFE、RFS、JFQA、ECMA、QJE、RoF 等；JPE 待补全；部分摘要缺失由 OpenAlex 侧决定）。
- 常用参数（均为脚本真实参数）：`--home <dir>`、`--skip-fetch`（仅离线重建已缓存的 raw checkpoint）、`--refetch`、`--refresh-sources`、`--no-readme`、`--self-test`。
- 解锁的 MCP 用法：`search_scholar`（金融顶刊全文式标题/摘要检索）、`query_data`。数据表结构见 [schemas/scholar_global_and_cn.md](../schemas/scholar_global_and_cn.md)。

### 3.2 Semantic Scholar（免费 API Key，富化引用数）

- 官方入口：<https://www.semanticscholar.org/product/api>（免费申请 API Key，填入 `S2_API_KEY`，或命令行 `--api-key`）。
- 为什么建议办：无 Key 时共享池限速更严格（默认批请求间隔 1.5 秒），有 Key 后默认 0.6 秒；脚本支持断点续拉缓存与退避重试。
- 前置条件：先有 `papers.parquet`（先跑 `--preset papers` 或 `--only arxiv_recent`）。
- 脚本与输出：`python etl/scholar/fetch_s2_citations.py --from papers`（或 `python etl/fetch_free_data.py --only s2_citations`）→ `parquet/s2_citations.parquet`（按输入论文逐篇富化引用数/参考文献数，行数随输入变化）。
- 常用参数（真实参数）：`--from {papers,top-journals,ids,file}`、`--limit`、`--years`、`--refresh-misses`、`--proxy` / 环境变量 `S2_PROXY`、`--network {auto,direct,proxy}`、`--self-test`。
- 解锁的 MCP 用法：`query_data`（`search_scholar` 的 8 个文本表不含 `s2_citations`，请用只读 SQL 查询）。

### 3.3 Tushare（免费注册，A 股行情/估值/财务/北向/涨跌停）

- 官方入口：<https://tushare.pro/>（免费注册；部分接口按积分/权限开放，以站内权限表为准）。
- AlphaLab 当前用法：`etl/ashare/` 三个脚本**不直接内置 Tushare token 抓取**，而是读取你合法落盘后的本地只读目录（Qlib 导出的 `qlib_bin` 与 `tushare_cache`），路径由 `configs/research.toml` / git 忽略的 `configs/research.local.toml` 或 `ALPHALAB_DATA_ROOT` / `ALPHALAB_CONFIG` 指定。所需目录布局见 [etl/README.md](../etl/README.md)。
- 脚本与输出：
  - `python etl/ashare/etl_qlib.py` → `market/YYYY.parquet`、`reference/calendar.parquet`、`reference/security.parquet`、`reference/membership.parquet`、`reference/market_status/YYYY.parquet`
  - `python etl/ashare/etl_extra.py` → `extra/YYYY.parquet`（估值/换手/资金流/两融）
  - `python etl/ashare/etl_financial_and_hkhold.py` → `financial/{income,balancesheet,cashflow,fina_indicator}.parquet`、`extra/hk_hold.parquet`、`reference/tushare_index_daily/`、`reference/macro/`
  - `python -m alphalab pit-build` → `pit_daily/YYYY.parquet`（严格按公告日可得对齐）
- 数据表结构与口径坑见 [schemas/ashare_core.md](../schemas/ashare_core.md)。
- 解锁的 MCP 用法：设置 `ALPHALAB_DATA_ROOT` 后可用 `query_data` 查询上述表；配合这些 A 股本地数据可运行声明式策略 `plan1b` / `plan1b_r22`（[configs/strategies/plan1b.toml](../configs/strategies/plan1b.toml)、[configs/strategies/plan1b_r22.toml](../configs/strategies/plan1b_r22.toml)）以及纯股票示例 `02_best_cagr_qval`（详见下面对照表）。

### 3.4 Qlib / AKShare / BaoStock（可选开源底座与备选入口）

- **Qlib**（<https://github.com/microsoft/qlib>）：微软开源量化平台，`etl/ashare/etl_qlib.py` 直接读取标准 Qlib `qlib_bin` 日频目录（含 `calendars/`、`instruments/`、`features/`）；请自行通过官方/合规方式准备或转换，并在 `configs/research.local.toml` 中配置 `qlib_bin` 路径（详见 [etl/README.md](../etl/README.md)）。
- **AKShare / BaoStock**：AKShare（<https://akshare.akfamily.xyz/>）与 BaoStock（<http://baostock.com/>）是可选的开源/零成本 A 股数据入口；`--preset free_full` 已内置 `etl/fetch_baostock_daily.py`、`etl/fetch_akshare_etf_pledge.py` 与纯本地 `etl/build_free_bundle.py` 适配到 Qlib / Tushare Schema（详见第 1 节及 [etl/README.md](../etl/README.md)）；缺口（完整两融历史、长期退市股、期货 CTA）仍需合规商业数据或自备数据。

### 3.5 Kaggle arXiv 全量元数据快照（免费注册，CC0）

- 官方入口：<https://www.kaggle.com/datasets/Cornell-University/arxiv>（Kaggle 免费账号即可下载 `arxiv-metadata-oai-snapshot.json`，体量数 GB，不入库）。
- 导入方式：把文件放到 `<home>/raw/arxiv-metadata-oai-snapshot.json`（或 `.jsonl/.gz/.zip`），或显式传 `--input`：
  ```bash
  python etl/scholar/scholar.py --home <home> import-snapshot --input <path/to/arxiv-metadata-oai-snapshot.json>
  ```
- 输出：`parquet/snapshot.parquet`（全量 arXiv CC0 元数据快照，约 329 万行、12 列；与 `papers.parquet` 同构）；可选 `--merge-into-papers` 合并进 `papers.parquet`。`scholar.py env` 会检查本机 Kaggle 凭证（`~/.kaggle/kaggle.json` 或 `KAGGLE_USERNAME`/`KAGGLE_KEY`），但下载动作由你在 Kaggle 侧完成。
- 解锁的 MCP 用法：`search_scholar`（`source="snapshot"` 或 `all`）、`query_data`。离线检索可跑 `python etl/scholar/scholar.py --home <home> search "momentum factor"`。

## 4. 商业 / 机构授权数据（需用户自备合规源）

以下数据不属于“免费一键拉取”。AlphaLab 只提供清洗/验收脚本与表结构文档，**不提供数据、不绕过授权**；请自行购买/申请合法授权并遵守不得公开再分发的约束。

| 数据 | 官方/授权入口 | AlphaLab 脚本 | 环境变量与说明 |
|---|---|---|---|
| **CSMAR 国泰安财务数据** | <https://data.csmar.com/> | [etl/csmar_financials/clean_pipeline.py](../etl/csmar_financials/clean_pipeline.py)、[verify_cleaned.py](../etl/csmar_financials/verify_cleaned.py) | `CSMAR_RAW_DIR`（原始目录，只读）、`CSMAR_OUT_DIR`（默认 `data/ashare_financials`）；输出年度/季度/期初重述、字段字典与 DuckDB。结构见 [schemas/ashare_financials_csmar.md](../schemas/ashare_financials_csmar.md) |
| **中国期货全市场日线** | 用户自备交易所或合规终端导出的 CSV（97 品种） | [etl/futures/clean_futures_pipeline.py](../etl/futures/clean_futures_pipeline.py)、[verify_futures_cleaned.py](../etl/futures/verify_futures_cleaned.py) | `FUTURES_RAW_DIR`（默认 `data/china_futures/raw/dateData`）、`FUTURES_OUT_DIR`（默认 `data/china_futures`）；输出单合约日线、主力连续、次主力/指数与品种维表。结构见 [schemas/china_futures.md](../schemas/china_futures.md) |
| **中国城市统计年鉴** | 用户自备官方年鉴 Excel 面板（2000–2024） | [etl/city_yearbook/clean_city_pipeline.py](../etl/city_yearbook/clean_city_pipeline.py)、[verify_city_cleaned.py](../etl/city_yearbook/verify_city_cleaned.py) | `CITY_YEARBOOK_RAW_DIR`、`CITY_YEARBOOK_XLSX`（可选，直接指定 Excel）、`CITY_YEARBOOK_OUT_DIR`；需 `pip install -e ".[etl]"` 安装 `openpyxl`。结构见 [schemas/china_city_yearbook.md](../schemas/china_city_yearbook.md) |

## 5. 你有哪些数据 → 能用哪些功能/策略

| 你手上的数据 | 能直接用的功能 / MCP 工具 | 能跑的策略与示例 |
|---|---|---|
| **零数据（刚 clone / `uvx` 启动）** | `system_status`、`list_schemas`、`read_schema`、`list_strategies`、`read_strategy`、`list_etl_scripts`、`validate_expression`、`run_gacha_demo`；离线合成数据演示 `examples/gacha_demo/demo_synthetic_gacha.py` | 不能跑依赖真实行情的策略回测；可跑合成数据 Gacha V2 演示、校验因子表达式、阅读策略/表结构文档 |
| **只跑免费数据（`--preset starter` 或 `--preset papers` 等）** | 设置 `ALPHALAB_SCHOLAR_HOME` 后：`search_scholar`（文本表）、`query_data`（只读 SQL 查询 `osap_*` / `kf_factors` / `fred_macro` / `cn_macro` / `cn_events` / `s2_citations` 等）；`list_etl_scripts` 查看 ETL 指引 | 宏观/因子/文献研究与因子灵感、`GenericGachaEngine` 跨领域研究；**不能直接运行**需要 A 股日频行情 + PIT 财务的示例策略（`plan1b`、`plan1b_r22`、`01_best_sharpe_4leg_rp`、`02_best_cagr_qval`） |
| **完整 A 股数据（Tushare/Qlib 合规导出 + CSMAR 财务）** | 运行 `etl/ashare/`、`etl/csmar_financials/`、`python -m alphalab pit-build`；设置 `ALPHALAB_DATA_ROOT` 后 `query_data` 可查 `market/`、`extra/`、`financial/`、`pit_daily/`、`reference/` | 声明式策略 `plan1b`、`plan1b_r22`；纯股票示例 [02_best_cagr_qval](../examples/strategies/02_best_cagr_qval/README.md)；以及多资产示例 [01_best_sharpe_4leg_rp](../examples/strategies/01_best_sharpe_4leg_rp/README.md) 的 A 股股票腿（完整复现还需按该 README 准备 CTA/期货、FRED、工作台等数据） |
| **A 股 + 中国期货（+ 可选的 FRED / CSMAR）** | 在上一行基础上运行 `etl/futures/` 清洗主力连续与指数表，再用 `query_data` 查询期货库；`01_best_sharpe_4leg_rp` 的 CTA 腿与跨资产配置数据齐备 | 解锁多资产 Risk Parity 示例 [01_best_sharpe_4leg_rp](../examples/strategies/01_best_sharpe_4leg_rp/README.md)（仍需按其 README 准备 `cta_pro` 工作台/净值、债券/黄金/商品 ETF 与相关 macro 数据）；示例对比见 [examples/strategies/README.md](../examples/strategies/README.md) |

> 城市年鉴/CSMAR 财务等清洗库主要服务于宏观区域研究、财务质量因子与 PIT 对齐审计；独立于行情策略，不改变上表的策略依赖关系。回测结果仅供研究参考，不构成投资建议。

## 6. 合规与使用提醒

- **只抓许可范围内的数据**：遵守每个来源的服务条款、API 配额、robots 与限速；脚本默认已带超时/断点续拉/礼貌延时，请勿改造成高频抓取。
- **不再分发受限制数据**：尤其是 FRED 第三方版权序列（`SP500`、`BAMLH0A0HYM2`、`BAMLC0A0CM` 等）、Europe PMC / NBER / HF / Semantic Scholar 的摘要与原始 JSON、`cn_events` 的 `raw_json`，以及所有商业授权数据（Tushare、CSMAR、期货、年鉴等）。
- **仓库与 wheel 不含数据**：`raw/`、`parquet/`、`data/` 等输出均被 `.gitignore` 忽略；请勿把数据文件提交进仓库或随代码分发。
- **署名与引用**：使用 Kenneth French、OSAP、DBLP、World Bank、BIS 等学术/公开数据时按各自要求署名引用。完整合规分层见 [schemas/README.md](../schemas/README.md)，许可证见 [LICENSE](../LICENSE)。
- **非投资建议**：历史回测与合成数据演示仅用于研究与教学，不代表未来收益或实盘业绩。
