# 01 · Best Sharpe：四腿 Risk Parity（路线 6）

> 研究回测摘要，**非投资建议**。本目录只含脚本，不含任何数据/中间产物（无 `.parquet` / `.json` / `.html` / `.csv`）。

## 实测指标（来源：`champion_combo_roadmap.md`，2014-01-01 ~ 2026-06）

| 指标 | 全周期 2014–2026.06 | OOS 2022–2026.06 |
|---|---:|---:|
| CAGR | **7.62%** | **8.03%** |
| 最大回撤 MDD | **-3.8%** | **-1.9%** |
| Sharpe（超额，rf=2%） | **1.90** | **2.19** |
| Calmar | **2.02** | **4.22** |

- **逐年为正**：2014–2026 各年收益均为正（报告逐年：2014 +14.8%、2015 +9.0%、2016 +9.0%、2017 +1.1%、2018 +2.5%、2019 +8.5%、2020 +9.9%、2021 +3.0%、2022 +2.7%、2023 +6.8%、2024 +13.7%、2025 +9.6%、2026 +1.8%（至 2026-06））。
- **低相关性（2014–2026.06）**：`QVal vs CTA_Pro = -0.02`、`QVal vs B10Y = -0.07`、`QVal vs Gold = -0.02`（`CTA_Pro vs B10Y = +0.06`）。
- **Risk Parity 平均权重**：`QVal_Lite` 15.1%、`CTA_Pro` 16.8%、`B10Y` 53.4%、`AU_Gold` 14.6%。
- 构成：`QVal_Lite`（AL_PIT_QVal 股票核 + V13.4-Lite CVAR 尾部风控缩放，股票/10Y 债券切换）+ `CTA_Pro_Final`（商品/股指/国债趋势与宏观 CTA 多策略）+ `B10Y`（中金所 T 十年国债期货代理）+ `AU_Gold`（上期所黄金期货代理）。路线 6 使用 120 日滚动逆波动率 Risk Parity（每 20 个交易日再平衡）。

### 窗口与成本口径（诚实披露）

- **窗口**：主指标从 2014-01 开始（四腿数据共同可用区间，覆盖 2014–2015 牛熊、2017 债熊、2018 熊市、2022 震荡、2024–2026）；不使用 2010–2013 作为主展示窗口。OOS 为 2022–2026.06。
- **成本**：股票核 `simulate_staggered_core` 5 相位 T+1 开盘、滑点 5bp；QVal 的 V13.4-Lite 叠加层单边成本 20bp、1 日延迟；Risk Parity 四腿再平衡单边成本 10bp；CTA 腿含有商品/股指 4bp、国债 1bp 与展期 3bp 假设（见 `cta_pro` 脚本）。**该口径低于 02 示例的 10bp 纯股票口径**，不可直接横向比较。

## 文件清单

| 文件 | 说明 |
|---|---|
| `verify_champion_combo.py` | 提纯冠军组合验证：拼接 QVal_Lite / CTA_Pro / B10Y / Gold，计算相关性、各路线指标并输出报告到 `ALPHALAB_CHAMPION_REPORT` |
| `v13_4_lite_ref.py` | V13.4-Lite 独立参考实现（零前视自检） |
| `validate_v13_4_lite.py` | V13.4-Lite 独立校验与 PIT 财务/债券代理加载 |
| `validate_v13_4_lite_scorecard.py` | 全量打分核与记分卡（含量化校验） |
| `explore_multi_library_roadmap.py` | 跨库组合探索：fixed-weight / rolling inverse-vol Risk Parity |
| `cta_pro/01_build_equity_signals.py` | 构建零前视行业链与市场宽度信号（需 qlib + CSMAR DuckDB + FRED） |
| `cta_pro/02_cta_backtest_engine.py` | 机构级 CTA 回测引擎（5 相/分段、换手与展期成本） |
| `cta_pro/03_render_cta_report.py` | 渲染 HTML 报告（输出文件不入库） |
| `cta_pro/04_cta_pro_ablation.py` | CTA Pro 模块化消融（V0→V4） |
| `cta_pro/05_cta_pro_stress.py` | 压力/体制/尾部/归因测试 |
| `cta_pro/06_live_signals.py` | 最新目标权重监控（严格 T+1 因果） |

## 数据需求

需要本地 `market/`、`reference/`、`extra/`、`pit_daily/`、`financial/fina_indicator.parquet`（或由 `financial/` 生成）、`china_futures/futures_main_continuous.parquet`，以及 CTA_Pro 工作台的净值文件 `cta_pro_daily_nav.parquet`（如已运行 `cta_pro` 流程生成）、F2E 工作台净值 `f2e_daily_nav.parquet`（仅 `explore_multi_library_roadmap.py` 使用）。数据结构见 [schemas/ashare_core.md](../../../schemas/ashare_core.md)、[schemas/china_futures.md](../../../schemas/china_futures.md)。原始 qlib / CSMAR / FRED / 期货数据均需自行合法取得。

## 环境变量（路径已全部参数化）

| 变量 | 默认值 | 用途 |
|---|---|---|
| `ALPHALAB_DATA_ROOT` | `data` | 主数据根目录（含 `market/ extra/ pit_daily/ financial/ reference/`） |
| `ALPHALAB_RESULTS_DIR` | `results` | 报告输出根目录 |
| `ALPHALAB_CTA_DIR` | `<DATA_ROOT>/cta_workbench` | CTA 工作台目录（输入/输出） |
| `ALPHALAB_CTA_NAV` | `<CTA_DIR>/cta_pro_daily_nav.parquet` | CTA_Pro 日净值 |
| `ALPHALAB_FUTURES_PATH` | `<DATA_ROOT>/china_futures/futures_main_continuous.parquet` | 主力连续（债券/黄金代理） |
| `ALPHALAB_FUTURES_DB` | `data/china_futures/china_futures.duckdb` | CTA 回测引擎期货库 |
| `ALPHALAB_F2E_DIR` | `<DATA_ROOT>/f2e_workbench` | F2E 工作台（仅多库探索） |
| `ALPHALAB_F2E_NAV` | `<F2E_DIR>/f2e_daily_nav.parquet` | F2E 日净值 |
| `ALPHALAB_QLIB_DIR` | `data/qlib_bin` | 01 行业信号用 qlib 数据目录 |
| `ALPHALAB_ASHARE_DB` | `data/ashare_financials/ashare_financials.duckdb` | 01 用 CSMAR 行业分类库 |
| `ALPHALAB_FRED_DIR` | `data/macro/fred` | 04 用 FRED CSV 目录 |
| `ALPHALAB_CHAMPION_REPORT` | `<RESULTS_DIR>/reports/champion_combo_roadmap.md` | 冠军组合报告输出 |
| `ALPHALAB_V134_AUDIT` / `ALPHALAB_V134_SCORECARD` / `ALPHALAB_MULTI_LIB_REPORT` | `<RESULTS_DIR>/reports/...md` | 各辅助报告输出 |

## 运行顺序（需本地数据）

```powershell
# 0) 安装包与依赖（仓库根目录）：pip install -e ".[dev,etl]"
$env:ALPHALAB_DATA_ROOT = "<YOUR_DATA_ROOT>/AlphaLab/data"
$env:ALPHALAB_CTA_DIR = "<YOUR_DATA_ROOT>/AlphaLab/cta_workbench"
$env:ALPHALAB_RESULTS_DIR = "<YOUR_DATA_ROOT>/AlphaLab/results"
# 1) CTA 信号/回测（需要本地 qlib / CSMAR / FRED / 期货库）
python examples\strategies\01_best_sharpe_4leg_rp\cta_pro\01_build_equity_signals.py
python examples\strategies\01_best_sharpe_4leg_rp\cta_pro\02_cta_backtest_engine.py
python examples\strategies\01_best_sharpe_4leg_rp\cta_pro\04_cta_pro_ablation.py
# 2) 生成 CTA 净值后，运行冠军组合验证
python examples\strategies\01_best_sharpe_4leg_rp\verify_champion_combo.py
```

说明：`cta_pro/03`、`cta_pro/05`、`cta_pro/06` 为报告渲染/压力测试/实盘信号辅助脚本，可按需运行；`05/06` 会从同目录加载 `04_cta_pro_ablation.py`。`ORCA_CHAT_SCRATCH_DIR` 缺省时 `03` 写到 `ALPHALAB_CTA_DIR`（不会访问任何固定个人目录）。
