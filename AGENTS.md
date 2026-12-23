# AGENTS.md — AlphaLab 智能体执行入口（WorkBuddy / Codex / OpenCode / Cursor）

AlphaLab 是面向 A 股日频研究的轻量量化框架：**防未来函数（anti-leakage）**表达式引擎、PIT 财务对齐、T+1 开盘撮合与真实成本模拟，以及领域无关的 **Gacha V2 因子工厂**。
**仓库不含任何行情、财务或衍生数据文件**。用户只需说一句“读这个库，一键开始挖掘回测”，你就按本文件自主完成环境检查、数据准备、因子校验/挖掘与策略回测。

## 1. 先检查环境与本地数据（优先用 alphalab-mcp）

- 接入 MCP：`uvx --from git+https://github.com/liuwxsc1985/AlphaLab alphalab-mcp`（配置与排错见 [docs/mcp_setup.md](docs/mcp_setup.md)）；本地也可用 `alphalab mcp` 或 `python -m alphalab.mcp_server`。
- 第一步调用 `system_status`：确认 `repo_version`、`asset_root`、`data_root`、`scholar_home`、`datasets`、`scholar_tables_available`。
- 零数据即可用：`list_schemas` / `read_schema`、`list_strategies` / `read_strategy`、`list_etl_scripts`、`validate_expression`、`run_gacha_demo`。
- 设置 `ALPHALAB_DATA_ROOT` / `ALPHALAB_SCHOLAR_HOME` 后可用：`query_data`（严格只读 DuckDB SQL，仅限允许根目录内的文件）、`search_scholar`（本地 Scholar parquet 检索）。
- 若 harness 暂不支持 MCP：直接读仓库文档与 `etl/README.md`，使用 `pip install -e .` 后的 `alphalab` CLI（或临时 `PYTHONPATH=src python -m alphalab.cli`）。

## 2. 自动获取数据（默认只拉 Qlib 日频 + AKShare 免费财报；其他一律按需）

- **默认动作（免 Key 免注册）**：`python etl/fetch_free_data.py`（先预览加 `--dry-run`）。它**只拉两样**：
  1. **Qlib 社区 A 股日频行情**（`etl/fetch_qlib_data.py` → `<ALPHALAB_DATA_ROOT>/market/` 与 `reference/`）；
  2. **AKShare 近 5 年季度三大财报 + 公告日**（`etl/fetch_akshare_financials.py` → `<ALPHALAB_DATA_ROOT>/financial_ak/`，优先用 `stock_yjbb_em` 公告日、缺失时用法定最晚披露日兜底并标 `ann_date_source` 防穿越；需 `pip install -e ".[etl]"`）。
- **进度播报（必须遵守）**：Qlib 压缩包较大、AKShare 按季拉取需要几分钟。若放到后台运行，**不要静默干等**——定期读取 stdout 日志，主动用简洁中文向用户汇报当前阶段与实时进度（已下载 MB / 总大小 / 百分比 / 速度 / 预计剩余时间；解压文件数；转 Parquet 阶段；AKShare 第几季/总季数）。两个脚本均已内置 `flush=True` 进度行。
- **零成本全量 A 股（可选，需用户明确要跑微盘 / 全 A 股 + ETF 或 DIP 近似）**：`python etl/fetch_free_data.py --preset free_full --dry-run` 预览，按依赖顺序执行 `qlib` → `akshare_financials` → `baostock_daily`（ST/换手/估值/季度股本）→ `akshare_etf_pledge`（核心 ETF + 周度质押）→ `build_free_bundle`（纯本地：ST ±5/10/20% 涨跌停、严格 PIT、因果市值/质押、`dip_compat/{val,pledge}.parquet`）。已有输出默认逐文件跳过，只有 `--overwrite` 才覆盖；三个新脚本均有中文 `flush=True` 进度和 `--dry-run` / `--self-test`。诚实边界：首次约 15–40 分钟礼貌限速、单只两融历史仍有限、退市股覆盖弱于 CSMAR/Tushare、不含期货 CTA。
- **默认不拉 OSAP、Kenneth French、FRED、论文或宏观数据**，除非用户明确要求再运行 `--list` / `--preset starter` / `--preset papers` / `--preset cn`（完整清单见 [docs/data_sources.md](docs/data_sources.md)）。
- **边界说明**：Qlib 日频 + AKShare 免费财报已足够小白零成本跑量价/近期财报因子校验、Gacha 挖掘与基础回测；做 10 年+ 长周期严肃回测（精确 ST/涨跌停、资金流、两融、历史更正多版本 PIT）时，再提示用户按 [etl/README.md](etl/README.md) 自备合规 Tushare / CSMAR 数据。

## 3. 读文档与口径

- 用 `list_schemas` / `read_schema` 读 `ashare_core`、`scholar_global_and_cn` 等；用 `list_strategies` / `read_strategy` 看声明式策略配置与样例。
- 常用白名单字段：`$open/$high/$low/$close/$vwap/$volume/$amount/$return`；V2 估值/PIT 字段如 `$ep_ttm/$bp/$roe_dt/$ocf_to_debt/$accruals/$mg_rz_ratio/$hk_ratio`，以 `validate_expression` 和 schema 为准。
- 只用 AST 白名单内的字段与算子（`TS_MEAN`、`TS_ZSCORE`、`TS_RANK`、`DELAY`、`DELTA`、`TS_CORR`、`RANK`、`ZSCORE`、`?:` 等），不执行任意 Python。

## 4. 因子校验与挖掘（anti-leakage）

- 每个候选表达式先调用 `validate_expression`（或等价本地校验）；拒绝 look-ahead、负滞后、未知字段与未知算子，修正后再进入评估。
- 零数据冒烟：运行 `python examples/gacha_demo/demo_synthetic_gacha.py`（或 MCP `run_gacha_demo`），验证 `GenericGachaEngine` 与纯噪声安慰剂熔断；该演示不写数据文件、不需要 Key。
- 有本地 A 股面板后启动挖掘：`alphalab gacha-run --backend seed --rounds 5`（按需加 `--v2`；也可接 `--backend openai` 兼容端点，Key 只用环境变量）；领域无关实验用 `GenericGachaEngine` + `GenericPanel`（见 `src/alphalab/gacha/generic_runner.py` 与 `examples/gacha_demo/`）。
- Gacha V2 默认只用开发区数据；必须 `alphalab gacha-freeze --name <name>` 冻结后，才能 `alphalab gacha-reveal --freeze-id <name> --dataset hist_oos_23_26`（或 `hist_regime_p`）一次性揭盲并保留审计链。

## 5. 回测与报告

- 声明式策略回测：`alphalab run configs/strategies/plan1b_r22.toml`（先确认本地 A 股数据齐备；`plan1b.toml` 同理）。也可 `alphalab paper <spec>` 做低内存纸面跟踪。
- 更多样例（`examples/strategies/01_best_sharpe_4leg_rp`、`examples/strategies/02_best_cagr_qval`）的数据需求、运行命令与已知口径见 [examples/strategies/README.md](examples/strategies/README.md) 及各子目录 README。
- 数据口径：财务严格 PIT（`effective_ann_date < trade_date`）；两融字段由加载层自动滞后 1 个交易日，勿重复 `DELAY`；`$hk_ratio` 自 2024-08-19 起为季度披露，仅研究用、不具实盘资格。
- 报告必须真实列出区间、样本、成本/滑点假设与已知局限，不夸大、不编造指标；历史回测仅供研究，不构成投资建议。

## 6. 硬性规则（不可违反）

1. **禁止未来函数**：`DELAY(x, k)` 只允许 `k >= 0`；滚动窗口/滞后必须为正整数常量；所有候选先过 `validate_expression`；不得绕过 L0/L1/L2 与字段可用性守卫。
2. **严格训练/验证/Holdout 隔离**：只在开发区/训练区调参；冻结后一次性 `reveal`，不得反复窥探 holdout；保留冻结、审计与失败记录。
3. **数据与密钥安全**：绝不提交 `data/`、`results/`、`raw/`、`parquet/`、`*.duckdb` 等数据文件；绝不提交 Key/Token/个人绝对路径；`configs/research.local.toml` 保持 git 忽略。
4. **合规**：只用合法授权或公开许可数据，遵守来源限速与条款，不再分发受限数据（如 FRED 第三方版权序列、商业 Tushare/CSMAR/期货/年鉴）。
5. **NO_CLAUDE**：遵守 [NO_CLAUDE.md](NO_CLAUDE.md)；不新增 Anthropic/Claude 接入配置、示例或自动抓取；不修改 `LICENSE`、`NO_CLAUDE.md` 与 README 顶部 No-Claude 声明。
6. **最小改动与可复现**：只提交代码/配置/文档/离线测试；不改用户原始数据；运行全量 `pytest -v` 并做一次脱敏/数据文件扫描后再提交推送。

## 7. 一句话启动流程

用户说“让 WorkBuddy / Codex 读这个库并一键开始挖掘回测”时：按 **1 检查状态 → 2 缺数据则默认只拉 Qlib + AKShare 免费财报（`python etl/fetch_free_data.py`），不拉其他东西 → 4 校验/挖掘 → 5 回测与诚实报告** 顺序执行；不越过第 6 节任何硬性规则。
