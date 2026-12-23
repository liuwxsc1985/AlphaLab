# Gacha V2 合成数据演示

本演示**不需要任何真实数据、网络或 API Key**，用内存中的合成面板展示 Gacha V2 的领域无关核心能力：

- 构造 `260 天 × 40 资产` 的合成面板：`$signal` 是带噪声的潜在质量信号（植入真实关系），`$noise` 是纯噪声负对照；
- 目标截面收益由 `$signal` 的潜在质量 + 噪声生成；
- 用 `GenericGachaEngine` 展开参数模板（`TS_MEAN($signal, {W1})`、`RANK($signal) - RANK($noise)`、`TS_ZSCORE` 等），经 L0 字段/回看检查、D0 表达式去重、D1 族哈希去重、D2 信号 SimHash/余弦去重、`CrossSectionEvaluator` 打分并写入 2D MAP-Elites 池；
- 故意混入纯噪声模板和负滞后表达式 `DELAY($signal, -1)` 作为负对照（后者在 L0 被拒绝）；
- 对最佳 elite 做全样本逐日 RankIC 确认：Newey-West HAC t 值（lag=20）与移动块 Bootstrap p 值；
- 用真实 `PlaceboFactory` 生成 3 类纯噪声信号（AR(1) / 时间块平移 / 行业内打乱），记录通过率并检查 `PlaceboCircuitBreaker` 不应误触发。

## 运行

在仓库根目录，先安装依赖（见主 [README](../../README.md)）：

```powershell
# Windows PowerShell
.venv\Scripts\python.exe examples\gacha_demo\demo_synthetic_gacha.py
```

```bash
# Linux / macOS / WSL
.venv/bin/python examples/gacha_demo/demo_synthetic_gacha.py
```

无需激活虚拟环境，也不需要设置 `PYTHONPATH`（若未安装包，可临时用 `PYTHONPATH=src`）。

## 预期输出（摘要）

运行耗时通常 < 15 秒（含 Python 导入）。输出包含：

1. 合成面板规模与随机种子；
2. `GenericGachaEngine` 统计：模板数、展开候选数、通过数、elite 数、D0/D1/D2 去重计数、L0 拒绝数、岛屿覆盖与奖励、Top elites 列表；
3. 最佳 elite 的全样本逐日 RankIC 均值、Newey-West t、Bootstrap p 值（植入信号应显著为正）；
4. 3 类纯噪声安慰剂的 RankIC、NW-t 与通过率，以及 `PlaceboCircuitBreaker` 状态（`tripped=False`、`multiplier=1.0`）；
5. 总耗时与最终摘要行。

## 说明

- 合成数据仅用于演示与回归测试，指标不代表任何真实市场表现，非投资建议。
- 核心模块与设计说明见 [docs/gacha_engine.md](../../docs/gacha_engine.md)；通用面板与评估器见 `src/alphalab/panel.py`、`src/alphalab/evaluators.py`。
- 演示脚本不写任何磁盘文件；无 `*.parquet/*.npz` 产物。
