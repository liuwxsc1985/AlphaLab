# DIP V10-R5（S5 均衡型）与 DIP 微盘 V10-R2（S2 进攻型）源码

本目录收录了根 [README.md](../../../README.md) 六年回测表（2020–2025）中两套 DIP 策略的**完整递归依赖源码**（共 **48 个纯 `.py` 文件**，约 1.3 MB），**不含任何行情、财务、信号 CSV、回测 JSON 或实盘账户/通知配置**。

## 策略入口与回测摘要（2020–2025，1,455 交易日）

| 策略 | 入口脚本 | CAGR | 夏普比率 (rf=2%) | 最大回撤 | 核心配置 |
|---|---|---:|---:|---:|---|
| **DIP V10-R5（均衡型 · S5 现货）** | [alpha_turbo/run_turbo_v10_r5_gate_robustness.py](alpha_turbo/run_turbo_v10_r5_gate_robustness.py) | **32.70%** | **1.86** | **-11.66%** | `DD_OFF08_ON07_D0`：`dd_off=-0.08`、`dd_on=-0.07`、`switch_delay=0`；`micro_cap=15,000,000`；`s5_adv_cap=0.05`；初始资金 `500 万` |
| **DIP 微盘 V10-R2（进攻型 · S2）** | [alpha_turbo/run_turbo_v10_500w_final_audit.py](alpha_turbo/run_turbo_v10_500w_final_audit.py) | **56.42%** | **1.63** | **-27.83%** | `s2_adv_cap=0.10`（20 日均成交额参与率上限 10%）；严格因果开盘价重建与停牌估值；初始资金 `500 万` |

*(完整逐年收益表见根 [README.md](../../../README.md)。)*

## 冻结超参数摘要（源自原研究 `v10_r5_selected_config.json`）

```json
{
  "selected_tag": "DD_OFF08_ON07_D0",
  "dd_off_thresh": -0.08,
  "dd_on_thresh": -0.07,
  "switch_delay": 0,
  "micro_cap": 15000000.0,
  "s2_adv_cap": 0.10,
  "s5_adv_cap": 0.05,
  "capital": 5000000.0,
  "vol_cap_train_pct": 75.0,
  "vol_scale_floor": 0.50,
  "folds": [
    {"fold": 1, "train": "2017-01-03~2020-12-31", "test": "2021-01-04~2022-12-30"},
    {"fold": 2, "train": "2017-01-03~2022-12-30", "test": "2023-01-03~2024-12-31"},
    {"fold": 3, "train": "2017-01-03~2024-12-31", "test": "2025-01-02~2026-11-26"}
  ]
}
```

## 目录结构

```text
03_dip_v10_strategies/
├── alpha_turbo/            # V10-R5 / V10-R4 / V10-R3 / V10-R2 主策略及 V2/V5/V6/V8 底层依赖
├── factor_mining/scripts/  # 发现与多因子打分依赖模块
├── v13_research/scripts/   # 宏观/回撤控制与 v13_core 依赖模块
└── *.py                    # backtest_engine.py、run_pit_v2~v9 等底层引擎依赖
```

## 运行前数据准备与脱敏说明

1. **路径脱敏**：原脚本中仅少量占位绝对路径（如 `/home/...` 下的 Qlib 数据目录与工作目录）已替换为 `<QLIB_DATA_DIR>/cn_data`、`<DIP_WORK_DIR>`、`<CONDA_ENV_BIN>` 等占位符；**交易数学逻辑、风控规则、涨跌停/停牌判定与成本模型未做改动**。
2. **所需本地数据**：需自行合法准备标准 **Qlib `cn_data` 日频二进制目录**、**PIT 财务/估值宽表** 及 **ETF 日线**，然后把脚本里的占位符替换成你自己的本地路径（或按需改写成环境变量）后再运行。
3. **验证状态**：本公开仓库中仅执行了全量 **Python `compile()` 语法检查（48/48 通过）** 与脱敏扫描，**未在 CI 离线环境使用真实行情重跑**。

## 诚实风险提示

- **容量与冲击**：微盘策略（尤其 S2）对流动性与资金规模极度敏感；实际资金增大后滑点与冲击成本可能远超回测假设。
- **选择偏差**：研究过程遍历了多轮参数/闸门组合，历史回测存在过拟合风险，**不代表未来收益或实盘业绩，非投资建议**。
- **许可声明**：[MIT License](../../../LICENSE) + 作者独立声明 [NO_CLAUDE.md](../../../NO_CLAUDE.md)。
