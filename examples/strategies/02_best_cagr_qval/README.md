# 02 · Best CAGR：纯股票 QVal 核心与 R28 增强

> 研究回测摘要，**非投资建议**。本目录只含脚本与参考配置，不含任何数据/报告/注册库。

## 实测指标（来源：`plan1b_r22_30rounds_live_16_22_vs_23_26.md` 与 `champion_combo_roadmap.md`）

### Hero：R28（= R30 + `hold_buf=30`）

协议：2010–2026，5 相位均值，T+1 开盘撮合，10bp 滑点 + 真实印花税/过户费；`pit_violations = 0`；两融数据严格滞后 1 个交易日。

| 分区 | CAGR | MDD | 超额 Sharpe（rf=2%） | 年化单边换手（Test） |
|---|---:|---:|---:|---:|
| Train 2016–2022 | 11.28% | -19.8% | 0.644 | — |
| **Test 2023–2026（盲测）** | **24.69%** | -15.8% | **1.279** | **191%** |
| P 2010–2015 | 14.70% | -37.8% | 0.620 | — |
| **Full 2010–2026** | **15.48%** | **-37.8%** | **0.752** | — |

- Test 逐年收益：2023 **+33.2%**、2024 **+37.0%**、2025 **+7.4%**、2026（至 2026-12-04）**+17.3%**。
- 对照 `REF_R30`（`gw10 + tr60 + hd250_0.5x`）：Full 13.75% / -39.6% / 0.680，Test 23.35% / -16.3% / 1.228，Test 换手 347%。R28 仅增加 `hold_buf=30`（缓冲区降换手），把年化单边换手从 347% 降到 **191%**，Full CAGR 提升约 +1.73pct（报告称相对 R22 Full CAGR +2.40pct）。
- 对照 `REF_R22`（`plan1b + gw10 + knife250:0.20`）：Full 13.08% / -38.2% / 0.646，Test 24.54% / -15.3% / 1.288，Test 换手 396%。

### 参考：纯股票核 `AL_PIT_QVal`（2014–2026.06，来自 `champion_combo_roadmap.md`）

| 指标 | 2014–2026.06 | OOS 2022–2026.06 |
|---|---:|---:|
| CAGR | **18.21%** | **20.73%** |
| MDD | **-36.0%** | -10.9% |
| Sharpe | **0.99** | 1.29 |
| Calmar | 0.51 | 1.89 |

### 方法与诚实局限

- 30 轮候选（R01–R30）+ 3 个基线：**Pass 1** 只加载 2015–2022（1 年预热）并在 Train 2016-01-01 ~ 2022-12-31 上评估全部候选（5 相位，T+1 开盘，10bp，真实税费）；**冻结**候选后才在 **Pass 2** 一次性揭封 Test 2023–2026、P 2010–2015、Full 2010–2026，并做 5/10/20/30bp 滑点压力测试。
- 局限：30 轮探索本身存在多轮比较/选择偏差，Train 期选优后再揭封 Test 只能降低但不能消除数据窥探；报告数值为历史回测，不代表未来或实盘业绩；MDD -37.8% 波动极大，须结合风险承受能力；**非投资建议**。

## 文件清单

| 文件 | 说明 |
|---|---|
| `plan1b_r22_30rounds.py` | 30 轮探索 + 一次性揭封 + 滑点压力测试主脚本（输出报告到 `ALPHALAB_R22_REPORT`） |
| `register_r22_r30_factors.py` | 将 R22/R30 验证有效的因子/组合登记到 `registry.sqlite`（`ALPHALAB_RESULTS_DIR` / `ALPHALAB_REGISTRY_DB`） |
| `plan1b_r22.toml` | R22 基础声明式策略规格（与仓库 `configs/strategies/plan1b_r22.toml` 同步，含股票核 + ETF 全天候腿与交易成本/回测区间参考） |

> **配置参考说明**：`plan1b_r22.toml` 是 Plan 1B-R22 的基础声明式规格（5 因子 QVal + beta120/amt_cv60/goodwill/knife250 否决项 + CVAR 叠加 + 10Y/黄金/商品 ETF 腿），可直接用于 `alphalab run` 声明式回测（需本地数据）。30 轮研究报告中的 R28（Hero）是在 R22/R30 基础上增加 `tr60`、`hd250_0.5x` 与 `hold_buf=30` 缓冲带的实验变体，其具体候选定义在 `plan1b_r22_30rounds.py` 中，不在该 TOML 内；不要把它误认为 TOML 可以直接复现 R28。

## 数据需求

- A 股本地研究库：`<DATA_ROOT>/market/*.parquet`、`<DATA_ROOT>/extra/*.parquet`、`<DATA_ROOT>/pit_daily/*.parquet`、`<DATA_ROOT>/financial/*.parquet`、`<DATA_ROOT>/reference/*.parquet`（由 `etl/ashare/` 从合法 Tushare/CSMAR 数据生成，见 [etl/README.md](../../../etl/README.md) 与 [schemas/ashare_core.md](../../../schemas/ashare_core.md)）。
- `plan1b_r22_30rounds.py` 额外读取 `<DATA_ROOT>/extra/*.parquet` 的 `high_adj/low_adj` 与部分资金流/两融列（脚本对缺失列做 schema-safe 检查）。
- 运行前安装本包（`pip install -e ".[dev,etl]"`）或设置 `PYTHONPATH=src`；脚本会在仓库根目录自动定位 `src/`。
- 输出报告与注册库默认写到 `results/`（已被 `.gitignore` 忽略），仓库不包含它们。

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `ALPHALAB_DATA_ROOT` | `data` | 研究数据根目录 |
| `ALPHALAB_RESULTS_DIR` | `results` | 结果/报告根目录 |
| `ALPHALAB_R22_REPORT` | `<RESULTS_DIR>/reports/plan1b_r22_30rounds_live_16_22_vs_23_26.md` | 30 轮报告输出路径 |
| `ALPHALAB_REGISTRY_DB` | `<RESULTS_DIR>/registry.sqlite` | 因子注册 SQLite 路径 |
| `ALPHALAB_CONFIG` | `configs/research.toml` | 研究配置（数据源子目录等，可配 `configs/research.local.toml`） |

## 运行（需本地数据）

```powershell
pip install -e ".[dev]"   # 仓库根目录
$env:ALPHALAB_DATA_ROOT = "<YOUR_DATA_ROOT>/AlphaLab/data"
$env:ALPHALAB_RESULTS_DIR = "<YOUR_DATA_ROOT>/AlphaLab/results"
python examples\strategies\02_best_cagr_qval\plan1b_r22_30rounds.py
python examples\strategies\02_best_cagr_qval\register_r22_r30_factors.py
```

> 说明：完整 30 轮研究在本地数据上耗时约 2.5 分钟、峰值内存数 GB（报告记录 161.7s / 4.54GB RSS）；请先确认 `pit_violations == 0`。数据与结果不得公开再分发；回测结果仅供研究参考，非投资建议。
