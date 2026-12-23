# ETL 脚本说明（不含任何数据文件）

> **新手先看**：不确定去哪找数据？运行 `python etl/fetch_free_data.py --list` 查看免 Key 数据源与预设，`python etl/fetch_free_data.py --preset starter --dry-run` 先预览命令，再去掉 `--dry-run` 一键拉取（薄封装下方 `etl/scholar/*.py`）。完整数据源入口、免费注册 Key 说明与合规提醒见 [docs/data_sources.md](../docs/data_sources.md)。

本目录只收录**清洗/入库脚本与离线测试**，不包含任何原始或衍生数据（无 `.csv/.parquet/.duckdb/.xlsx/.zip` 数据）。所有输入输出路径均通过环境变量或 `configs/research*.toml` 指定；默认值均为相对路径占位符。数据合规分层见 [schemas/README.md](../schemas/README.md)。

## 运行前提

- Python ≥ 3.11（推荐 3.12）；在仓库根目录安装：`pip install -e ".[dev,etl]"`（`etl` extras 含 `openpyxl`，用于城市年鉴 Excel 清洗）。
- `etl/ashare/` 下的脚本会 `import alphalab`，请先安装本包（或设置 `PYTHONPATH=src`）。
- 所有脚本只读原始文件、不修改上游数据；输出目录需自行创建/确认空间。输出文件默认都被根 `.gitignore` 忽略。

## 目录与模块

```text
etl/
├── ashare/                A股行情/参考表/估值资金两融/财务/北向（依赖 configs/research.toml）
│   ├── etl_qlib.py
│   ├── etl_extra.py
│   └── etl_financial_and_hkhold.py
├── csmar_financials/      CSMAR 财务宽表清洗 + 验收
│   ├── clean_pipeline.py
│   └── verify_cleaned.py
├── futures/               中国期货全市场日线清洗/主力复权 + 验收
│   ├── clean_futures_pipeline.py
│   └── verify_futures_cleaned.py
├── city_yearbook/         中国城市统计年鉴面板清洗/插值 + 验收
│   ├── clean_city_pipeline.py
│   └── verify_city_cleaned.py
└── scholar/               学术文献元数据 + 中国宏观/事件抓取与离线测试
    ├── scholar.py, fetch_*.py (共 10 个 .py)
    └── tests/test_scholar.py (+ fixtures/snapshot_sample.jsonl)
```

### 1. `etl/ashare/`（合规层 D：Tushare，用户自备）

通过 `configs/research.toml`（及 git 忽略的 `configs/research.local.toml` / 环境变量 `ALPHALAB_CONFIG`、`ALPHALAB_DATA_ROOT`、`ALPHALAB_RESULTS_DIR`）读取路径：

| 脚本 | 输入（`[sources]` / `data_root`） | 输出（`<data_root>` 下） |
|---|---|---|
| `etl_qlib.py` | `qlib_bin`、`stk_limit_dir`、`daily_basic_dir`、`stock_basic_file` | `market/YYYY.parquet`、`reference/{calendar,security,membership}.parquet`、`reference/market_status/YYYY.parquet`；报告写到 `<results_dir>/reports/etl_health_report.md` |
| `etl_extra.py` | `tushare_cache`（`daily_basic_dir`、`moneyflow/`、`margin_detail/`）、已生成的 `reference/security.parquet` | `extra/YYYY.parquet`（估值/换手/资金流/两融，2009–2026） |
| `etl_financial_and_hkhold.py` | `tushare_cache`（`income_*`、`balancesheet_*`、`cashflow_*`、`fina_indicator_*`、`hk_hold_*`、`index_daily`、`macro` 子目录） | `financial/{income,balancesheet,cashflow,fina_indicator}.parquet`、`extra/hk_hold.parquet`、`reference/tushare_index_daily/`、`reference/macro/`；报告写到 `<results_dir>/reports/financial_hkhold_health_report.md` |

运行示例（仓库根目录）：

```powershell
$env:PYTHONPATH = "src"
python etl\ashare\etl_qlib.py
python etl\ashare\etl_extra.py
python etl\ashare\etl_financial_and_hkhold.py
python -m alphalab pit-build      # 生成 <data_root>/pit_daily/（严格 effective_ann_date < trade_date）
```

注意：两融字段（`mg_*`）在研究加载层自动滞后 1 个交易日；`hk_hold` 自 2024-08-19 起为季度披露，不参与实盘候选池。详见 [schemas/ashare_core.md](../schemas/ashare_core.md)。

### 2. `etl/csmar_financials/`（合规层 D：CSMAR 商业授权）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `CSMAR_RAW_DIR` | `data/csmar_financials/raw` | 原始目录，需含 `年度最终合并.csv`、`季度合并.csv`、`字段说明.txt` 及 `原始数据/`（只读） |
| `CSMAR_OUT_DIR` | `data/ashare_financials` | 输出目录：`annual_financials.parquet`、`quarterly_financials.parquet`、`quarterly_opening_restated.parquet`、`field_dictionary.parquet/.csv`、`ashare_financials.duckdb` |

```powershell
$env:CSMAR_RAW_DIR = "<YOUR_RAW_DIR>/csmar_financials/raw"
$env:CSMAR_OUT_DIR = "data/ashare_financials"
python etl\csmar_financials\clean_pipeline.py
python etl\csmar_financials\verify_cleaned.py
```

输出结构见 [schemas/ashare_financials_csmar.md](../schemas/ashare_financials_csmar.md)。

### 3. `etl/futures/`（合规层 D：商业期货数据）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `FUTURES_RAW_DIR` | `data/china_futures/raw/dateData` | 原始 97 品种 CSV 目录（UTF-8-SIG，14 列；只读） |
| `FUTURES_OUT_DIR` | `data/china_futures` | 输出目录：`futures_contracts_daily.parquet`、`futures_main_continuous.parquet`、`futures_submain_and_index.parquet`、`variety_dim.parquet/.csv`、`china_futures.duckdb` |

```powershell
python etl\futures\clean_futures_pipeline.py
python etl\futures\verify_futures_cleaned.py   # 注意：验收脚本为顶层执行脚本，直接运行
```

注意：`amount` 在 2026-03 之后为空、无结算价、10 个近期品种停更等，详见 [schemas/china_futures.md](../schemas/china_futures.md)。

### 4. `etl/city_yearbook/`（合规层 D：城市统计年鉴数据）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `CITY_YEARBOOK_RAW_DIR` | `data/china_city_yearbook/raw` | 原始目录（含 Excel 面板） |
| `CITY_YEARBOOK_XLSX` | `<RAW_DIR>/中国城市数据面板数据（2000-2024年）.xlsx` | 可直接指定 Excel 文件路径 |
| `CITY_YEARBOOK_OUT_DIR` | `data/china_city_yearbook` | 输出目录：`city_panel_raw.parquet`、`city_panel_linear.parquet`、`city_dim.parquet`、`indicator_dictionary.parquet/.csv`、`china_city_yearbook.duckdb` |
| `CITY_YEARBOOK_WATERMARK`（可选） | 空 | 若设置，则校验末尾未命名列中的单个脏标注单元格文本（去除空格后）等于该值；默认仅断言恰有 1 个非空单元格并整列剥离 |

```powershell
python etl\city_yearbook\clean_city_pipeline.py
python etl\city_yearbook\verify_city_cleaned.py
```

脚本只读取 `原始数据`、`线性插值` 两个 sheet，**明确跳过 `ARIMA填补(慎用)`**；口径坑（2017 年三产跳变、户籍/常住人口年份交替等）见 [schemas/china_city_yearbook.md](../schemas/china_city_yearbook.md)。

### 5. `etl/scholar/`（合规层 A/B/C：学术元数据与公开宏观/事件）

所有脚本共享数据根目录：`ALPHALAB_SCHOLAR_HOME`（缺省 `~/AlphaLab/scholar`）或 `--home`；输出位于 `<home>/raw/` 与 `<home>/parquet/`。仅标准库 + `polars/pyarrow`（必需）、`duckdb`（加速查询）。抓取脚本默认带超时/限速/断点续拉，请遵守来源条款。

| 脚本 | 作用 | 关键环境变量 / 参数 | 合规层 |
|---|---|---|---|
| `scholar.py` | arXiv 增量同步、导入 Kaggle arXiv 快照、检索、打分、日报、环境自检 | `ALPHALAB_SCHOLAR_HOME`、`--home`；可选 `KAGGLE_USERNAME`/`KAGGLE_KEY`（导入快照） | A |
| `fetch_cross_bio_dblp.py` | Europe PMC + DBLP 顶会论文抓取 | `ALPHALAB_SCHOLAR_HOME` | A/C |
| `fetch_osap.py` | OSAP 元数据 + 月度收益（`osap_catalog`/`osap_returns`）；网络不可达时可用 `--returns-file <PredictorPortsFull.csv>` 手动导入 | `--home`；`--returns-file`；默认代理 `http://127.0.0.1:7890`（自动探测） | B |
| `fetch_kf_fred.py` | Kenneth French 因子 + FRED 宏观序列（`kf_factors`/`fred_macro`） | `ALPHALAB_SCHOLAR_HOME` | B |
| `fetch_top_finance.py` | OpenAlex/Crossref 顶级金融/经济期刊元数据（`top_finance`） | 可选 `OPENALEX_API_KEY`（cursor 翻页）；`--skip-fetch` 仅离线重建；`--home` | C |
| `fetch_nber_repec.py` | NBER + RePEc/Crossref 元数据（`nber_papers`/`repec_finance`） | `ALPHALAB_SCHOLAR_HOME` | C |
| `fetch_hf_papers.py` | HuggingFace Daily Papers 元数据（`hf_daily_papers`） | `ALPHALAB_SCHOLAR_HOME` | C |
| `fetch_s2_citations.py` | Semantic Scholar 引用数/参考文献富化（`s2_citations`） | 可选 `S2_API_KEY`、`S2_PROXY` | C |
| `fetch_cn_events.py` | 东方财富数据中心 A 股事件（`cn_events` + `cn_evt_*`）；使用参考 `security.parquet` | `ALPHALAB_SCHOLAR_HOME`、`--home`、`ALPHALAB_SCHOLAR_REFERENCE`（可选参考表路径） | C |
| `fetch_cn_macro.py` | 中国宏观面板（`cn_macro`，72 序列） | `ALPHALAB_SCHOLAR_HOME`；可选 `--skip-validate` | C |

离线测试：

```powershell
pytest etl/scholar/tests/test_scholar.py -v
```

注意：`fetch_osap.py` 输出命令中的硬编码路径已清理为 `python etl/scholar/fetch_osap.py`；`fetch_top_finance.py` 的 README 生成文本已脱敏为占位符 `<SCHOLAR_HOME>` / `<DATA_ROOT>`。`top_finance`（7/8 刊，JPE 待补）、`repec_finance`（778 条期次包装、19,093 DOI 重叠）、`nber_papers`（摘要 300 字符截断）、`cn_events`（2,512 重复行）、`lockup_release`（`notice_date` 全空）、`holder_change`（1,851 行 event_date 早于 2020）等质量问题详见 [schemas/scholar_global_and_cn.md](../schemas/scholar_global_and_cn.md)。

## 明确不包含的内容

- 不包含任何原始/衍生数据文件（`.parquet/.duckdb/.db/.csv/.xlsx/.zip/.rar` 等），也不包含任何本地绝对路径、缓存或输出报告。
- **不包含**招聘/概念验证类脚本及其相关目录，也不包含无关实验目录/个人目录。
- 不包含商业数据源原始下载目录（Tushare/CSMAR/期货/年鉴原始文件需用户自行合法取得）。
