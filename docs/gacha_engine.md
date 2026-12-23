# Gacha V2 引擎说明（防泄露进化式因子工厂）

`src/alphalab/gacha/` 实现 AlphaLab 的第二代自动因子搜索与验证引擎（Gacha V2）。它把“生成候选 → 静态防泄露审计 → 快速筛选 → 统计确认 → 真实成本验证 → 进化归档”串成闭环，并默认**只使用开发区数据做反馈**；所有历史回看/前向区都需要显式 `freeze` 后一次性 `reveal` 并写入防篡改审计链。

> 核心原则：**LLM 只负责提假设，不负责判定真伪**。一个候选必须依次通过 L0（元数据/字段可用性）、L1（三轨快速筛选）、参数高原、D2 冗余检测、L2（多相位真实成本/滑点压力）与统计确认，才可能成为 elite；纯噪声安慰剂通过率过高时熔断器会自动收紧三轨阈值。设计背景见 [architecture_v1.md](architecture_v1.md)。

## 1. 模块总览

```text
gacha/
├── availability.py   字段可用性注册表 + 自动滞后 + 实盘资格审计 + 数据审计清单
├── config.py         数据分区/溯源状态、岛屿/轨道/周期桶、GachaConfig、TelemetryStats
├── templates.py      参数化模板网格展开 + 4 类 Placebo/纯噪声信号工厂
├── executor.py       受限 AST → 共享 DAG（公共子表达式复用）+ 有界 LRU 缓存
├── fingerprints.py   D0 表达式哈希 / D1 模板族哈希 / D2 信号 SimHash+余弦 / D3 持仓指纹
├── screener.py       Numba njit(nogil=True) L1 三轨筛选 + 局部参数高原
├── statistics.py     Newey-West、Block Bootstrap、BH/BY-FDR、DSR、Simes 族 p 值、安慰剂熔断
├── verifier.py       L2 真实成本、5 相位撮合、4 档滑点压力、增量消融、M2 Ridge 增量
├── hypotheses.py     基于基线的缺陷归因 → 结构化 ResearchTask
├── islands.py        2D MAP-Elites 池（岛屿 × 轨道 × 周期桶）+ UCB1 调度 + LLM 提示词
├── store.py          SQLite WAL（9 表）+ 追加式 vault_audit.jsonl SHA-256 哈希链
├── runner.py         `gacha-selftest` / `gacha-run` / `status` / `freeze` / `reveal`
├── pipeline.py       单进程共享只读面板 + 多线程生产者/消费者流水线
└── generic_runner.py 领域无关 GenericGachaEngine（GenericPanel + FactorEvaluator）
```

## 2. 字段可用性守卫（`availability.py`）

`FIELD_AVAILABILITY` 是一个声明式注册表，`FieldAvailability(field, source, availability, auto_lag, regime_change_date, live_daily_eligible, pit_strict, notes)` 描述每个字段的可得时间与实盘资格：

| availability | 含义 | 代表字段 | 处理 |
|---|---|---|---|
| `eod_same_day` | 当日收盘后可得，0 滞后 | `$open/$high/$low/$close/$vwap/$volume/$amount/$return`、`$ep_ttm/$bp/$sp_ttm/$dv_ttm/$turnover/$volume_ratio/$circ_mv`、`$mf_*_ratio` | 直接使用 |
| `next_trading_day` | 次日开盘前披露，`auto_lag=1` | `$mg_rz_ratio`、`$mg_rz_net_ratio`（两融） | `apply_availability_guards` 自动整体下移 1 个交易日；已滞后字段集合 `already_lagged` 防止重复滞后 |
| `pit_ann_lt_trade` | 严格 PIT，`pit_strict=True` | `$roe_dt/$roa/$ocf_to_debt/$ocf_to_shortdebt/$debt_to_assets/$gpm/$profit_yoy/$ocf_to_mv/$accruals/$goodwill_ratio` | 加载时按 `effective_ann_date < trade_date` 对齐，要求 `pit_violations == 0` |
| `daily_discontinued` | 日频停更，`live_daily_eligible=False` | `$hk_ratio`（2024-08-19 起港交所改为季报披露） | 实盘/日常候选禁止使用；研究模式 `allow_research_only=True` 可放行但状态记为 `EXECUTION_INELIGIBLE` |

关键函数：

- `apply_availability_guards(fields, already_lagged=...)`：对 `auto_lag>0` 的字段一次性整体平移（前 `auto_lag` 行补 `NaN`），返回 `(guarded_fields, lagged_fields)`，重复调用不会二次滞后。
- `audit_expression_fields(fields_used, allow_research_only=False)`：L0 审计表达式引用字段，未知字段返回 `INVALID_EXPRESSION`，`live_daily_eligible=False` 返回 `EXECUTION_INELIGIBLE`（研究模式放行但记录原因）。
- `build_data_audit_manifest(...)`：生成写入 `gacha_runs.data_audit_json` 的审计清单，包含 `load_years`、`pit_violations`、`auto_lagged_fields`、`excluded_live_fields`、以及行业分类/ST 代理/成交价/两融可得性假设。
- `list_live_eligible_fields()` / `describe_availability_for_prompt()`：给 LLM 提示词提供可用字段与约束（例如明确告知两融字段已自动滞后，不要再套 `DELAY(..., 1)`）。

## 3. 数据分区、溯源与配置（`config.py`）

| 分区 key | 区间 | 角色 | 溯源状态 | LLM 反馈 |
|---|---|---|---|---|
| `DEV_SEARCH` | 2016-01-01 ~ 2020-12-31 | 因子发现、参数高原、缺陷归因、岛屿进化 | `DEVELOPMENT` | 允许 |
| `DEV_CONFIRM` | 2021-01-01 ~ 2022-12-31 | 内部前瞻确认、组合前向增量与消融（贪心 + LOO 冻结） | `DEVELOPMENT_RESTRICTED` | 不允许 |
| `HIST_REGIME_P` | 2010-01-01 ~ 2015-12-31 | 历史体制复核（前样本盲区，熊市/股灾） | `EXPOSED` | 不允许 |
| `HIST_OOS_23_26` | 2023-01-01 ~ 2026-12-04 | 历史样本外复核（显式记入前 130 轮污染） | `EXPOSED` | 不允许 |
| `LIVE_FORWARD` | 2026-12-05 起 | 唯一真正处女前瞻验证 | `VIRGIN` | 不允许 |

常量：6 个岛屿 `val_div / pit_fin / pv_micro / flow_chip / mgn_crowd / veto_mine`，3 条轨道 `alpha / veto / regime`，3 个周期桶 `short / mid / long`，主周期 `PRIMARY_HORIZON = 20`，诊断周期 `(1, 5, 10, 20, 60)`。`GachaConfig` 集中管理阈值：`min_coverage=0.70`、`max_lookback=250`、D2 冗余阈值 `signal_redundant_rho=0.95`、L1 初始阈值（alpha `|NW-t|>=2.0`、veto 避免损失 `>=0.001`、regime `|t|>=1.8`）、安慰剂比例 `placebo_ratio=0.10`、熔断参数（`placebo_max_l2_rate=0.02`、`min_samples=20`、`cooldown=20`、`step_mult=1.15`、`max_mult=1.75`）、滑点压力档 `(5, 10, 20, 30) bps`。`TelemetryStats` 记录 L0/L1/L2 吞吐、LLM 模板/分钟、CSE 缓存命中率与单有效因子成本。

## 4. 模板展开与安慰剂工厂（`templates.py`）

- `ParamTemplate(template_expr, param_grid, island, track, hypothesis, parent_hash, gen_op)`；`expand_template_grid(tpl, max_candidates=25)` 将 `{W1}`、`{W2}` 等占位符展开为参数网格，最多保留 2 个活跃轴，自动缩减网格直到候选数不超过上限，并给出 `grid_coord / grid_shape` 供局部高原打分。
- `infer_horizon_bucket(lookback)` 按回看长度落入 `short/mid/long`。
- `PlaceboFactory`：
  - `make_time_block_shift`：按 20 日块内/块间重排时间轴，破坏时序对齐但保留覆盖；
  - `make_industry_shuffle`：行业内打乱实体，保留行业结构；
  - `make_ar1_synthetic`：`rho=0.92` 的 AR(1) 合成面板；
  - `make_pure_noise_signal(kind, ref_score, pool_mask, ind_codes, s_idx, e_idx)`：生成 3 类纯噪声信号 `pure_noise_ar1` / `pure_noise_block_shift` / `pure_noise_ind_shuffle`，覆盖率与真实股票池一致（`$hk_ratio` 等实盘禁用字段不参与随机 AST）。
  - `make_random_ast_expr(fields)`：随机 AST 表达式（仅作为诊断基线，**不用于触发熔断**）。

## 5. DAG 执行与缓存（`executor.py`）

- `DAGExecutor(fields, cache_max_bytes=...)`：把受限表达式的 AST 拆成共享节点，公共子表达式只计算一次（CSE），结果缓存在线程安全的 `BoundedLRUCache`（按字节计，配合内存守卫淘汰）。
- `PrecomputedContext`：一次性预计算前向收益分位、标签成熟索引 `label_end_idx`、不同体制掩码（regime masks）与抽样行，供 L1/L2 复用，避免重复 I/O 与排序。
- 全部表达式仍走 `alphalab.expr.compile_expr` 白名单与回看长度检查；负滞后、未知算子、未知字段在进入评估前直接拒绝。

## 6. 指纹去重（`fingerprints.py`）

| 层级 | 函数 | 作用 |
|---|---|---|
| D0 | `expression_hash(expr)` | 去空白/外层括号后的标准化表达式 SHA-1 前 16 位，精确重复直接丢弃 |
| D1 | `template_and_family_hash(expr)` | 代数规范化（如 `TS_MEAN(x,20)` ↔ `TS_SUM(x,20)/20`），保留阈值常量（`>0.02` 与 `>0.05` 不折叠），去掉外层单调包裹，按模板哈希与族哈希去重 |
| D2 | `signal_simhash` + `signal_cosine_similarity` | 对候选信号抽 12 个时间行/截面计算 SimHash 与余弦相似度，与已接受 elite 比较，`max_cos >= signal_redundant_rho` 判为 `REDUNDANT_SIGNAL` |
| D3 | `portfolio_holdings_hash` / `holding_overlap_rate` | 持仓组合指纹与重叠率（验证 L2 增量与分阶段持仓差异） |

## 7. L1 三轨筛选与参数高原（`screener.py`）

- `screen_alpha_track`（alpha 轨）：连续日截面 RankIC（Numba `@njit(cache=True, nogil=True)`）、Newey-West HAC t 值、同号年份比例、分组收益单调性、换手/覆盖率门槛；连续序列可继续做 Block Bootstrap。
- `screen_veto_track`（veto 排雷轨）：在基线 Top60 池上评估“剔除该尾部组后避免的损失”、NW-t 与命中比例，用于排雷型因子。
- `screen_regime_track`（regime 体制轨）：按预先定义的市场体制掩码（如 choppy/drawdown）计算条件 IC 与 t 值，不要求全样本 IC。
- `score_local_plateau(grid_results)`：对参数网格做邻域连续性检查（最佳点邻域是否同样达标、半样本符号是否一致），选出代表候选并给出 `plateau_score`，抑制单点过拟合。

## 8. 统计确认与纯噪声安慰剂熔断（`statistics.py`）

- `newey_west_t_continuous(series, lags=20)`：Bartlett 核 Newey-West HAC t 值与双侧 p 值（默认 lag=20 对应重叠 20 日前向标签）。
- `block_bootstrap_pvalue(series, block_len=20, n_boot=500, seed=42)`：Moving Block Bootstrap 双侧经验 p 值。
- `bh_fdr` / `by_fdr`：Benjamini-Hochberg 与 Benjamini-Yekutieli 多重检验 FDR。
- `deflated_sharpe_ratio(sr_ann, n_obs, n_trials, skew, kurt)`：Bailey & López de Prado DSR，惩罚多次试验。
- `aggregate_family_pvalues`：同一模板族内多个参数点 p 值的 Simes 聚合（可选 Cauchy）。
- **`PlaceboCircuitBreaker`**：**只有纯噪声安慰剂**（`pure_noise_ar1` / `pure_noise_block_shift` / `pure_noise_ind_shuffle`）进入熔断统计；`random_ast` 使用真实字段可能偶然产生真实 alpha，仅单独记录作为诊断。当纯噪声样本数 ≥ 20 且通过率 > 2% 时，按 `1.15^n` 比例收紧**三条轨道**的阈值（alpha `|t|`、veto 避免损失、veto NW-t、regime `|t|`），要求间隔 20 个新纯噪声样本且总倍数上限 `1.75×`；`check_placebo_circuit_breaker` 提供无状态版本。该设计用于防止评估器/搜索过程产生虚假发现。

## 9. L2 真实成本验证与冻结/揭封（`verifier.py` / `store.py` / `runner.py`）

- `build_baseline_bundle(panel, name="R28")` 构造基线（R22/R28/R30 等）得分与可交易池；`eval_portfolio_5ph` 用 5 相位错位起点的 `fast_sim` 模拟做 T+1 开盘撮合、整手、涨跌停/停牌约束与真实印花税/过户费，输出 CAGR/MDD/Sharpe/Calmar/换手。
- `verify_l2_with_stress`：L2 增量检验、4 档滑点压力（5/10/20/30 bp）、与基线的持仓重叠/增量；`m2_ridge_oos_icir_increment` 评估对 M2 Ridge 组合 OOS ICIR 的边际贡献；`run_dev_confirm_ablation` 在 `DEV_CONFIRM` 上做贪心 + LOO 消融并冻结快照。
- `store.py`：SQLite WAL 存储 run/trials/templates/metrics/elites/freezes/vault 等；每次 reveal 追加 `vault_audit.jsonl`，每条记录包含前一条 `entry_sha256` 形成哈希链，`verify_vault_chain()` 可检测链上任意字段被篡改。`gacha-reveal --dataset hist_oos_23_26|hist_regime_p` 在验证哈希链后做一次性揭封，并把数据集溯源状态与指标写入链中。

## 10. 多线程共享面板流水线（`pipeline.py`）

`run_gacha_pipeline` 针对“LLM I/O 慢 + CPU 评估重 + 内存大”的混合负载采用单进程、共享只读面板、生产者/消费者结构：

1. **单线程 BLAS 锁定**：`_lock_single_thread_blas()` 设置 `OMP/OPENBLAS/MKL/NUMEXPR/NUMBA_NUM_THREADS=1`，避免线程池内嵌套并行导致线程超订。
2. **面板只读共享**：`_load_gacha_panel_and_fields` 只加载一次开发区面板（默认 2015–2022），字段数组设置 `writeable=False`，所有评估线程共享同一份只读数据。
3. **Numba JIT 预热**：启动线程前在主线程预热 `njit(cache=True, nogil=True)` 筛选内核，释放 GIL 后多个评估线程可并行执行数值筛选。
4. **有界队列**：LLM 生产者线程（`llm_workers`，默认 2）与评估消费者线程池（`eval_workers`，默认 4）之间通过有界 `queue.Queue` 解耦，LLM I/O 不会挤占 CPU 或无限堆积内存。
5. **单写者模式**：只有主线程写 SQLite（`GachaStore`）与更新共享 elite 池/哈希集合，状态变更在锁内做快照，避免并发写冲突。
6. **多模型池**：`models` 列表（如多个 OpenAI 兼容模型）按 worker 轮询生成模板共享同一个 MAP-Elites 池，便于做模型多样性对比。

## 11. 岛屿进化与 2D MAP-Elites（`islands.py`）

`MAPElitesPool(max_per_cell=3, islands, tracks, horizon_buckets)` 把候选按 `(island, track, horizon_bucket)` 分配到 6×3×3 网格的单元格，每个单元格保留按 `score` 排序的 Top-K elites；`coverage_summary()` 统计已填充单元格/总单元格、各岛屿与轨道覆盖、平均分等。`UCB1Scheduler(islands, warmup_rounds=6, min_floor=0.10)` 根据各岛屿累计奖励做 UCB1 选择并给出归一化权重（下限 0.10，保证探索）；`build_gacha_prompt` 与 `parse_llm_templates` 负责把当前精英、失败原因、字段约束组装成 LLM 提示词并解析回 `ParamTemplate`。冷启动种子模板内置 10 条可解释模板（价值/红利、低换手、资金流分歧、应计排雷、两融拥挤、波动噪音、高点距离趋势等）。

## 12. 领域无关的 `GenericGachaEngine`（`generic_runner.py`）

`GenericPanel`（`alphalab/panel.py`）把任意 `(T, N)` 面板（股票、期货、门店、企业现金流、宏观实体等）抽象为 `fields: {$name: float32(T,N)}` + 可选 `mask` 与 `meta`，并复用同一套 `expr.py` 白名单解析与 `ops.py` 时序算子。配合 `alphalab.evaluators` 的 `FactorEvaluator` 协议（`PanelRankICEvaluator`、`CrossSectionEvaluator`、`WMAPEMarginalEvaluator` 等），`GenericGachaEngine` 提供不依赖 A 股数据的完整搜索闭环：

- 模板网格展开 → L0 字段编译与回看长度护栏（`max_lookback`）→ D0 精确去重 → D1 族哈希去重（可选）→ 在面板上评估（`t` 指定截面或全样本）→ 评估器返回 `EvalResult` → D2 信号 SimHash/余弦相似度去重 → 写入 `MAPElitesPool` 并由 `UCB1Scheduler` 记录奖励。
- `GenericGachaResult` 汇总 `n_templates/n_expanded/n_dedup_d0/d1/d2/n_errors/n_evaluated/n_passed/n_elites/coverage/island_rewards/elapsed_s`；`elite_features()` 返回各 elite 的完整特征数组。
- 可直接用于无真实行情数据的合成演示，见 `examples/gacha_demo/demo_synthetic_gacha.py`。

## 13. LLM 后端与离线可运行性

- `--backend openai`（`miner.py` 与 `gacha/runner.py::_call_llm_for_templates`）使用标准库 `urllib` 调用任意 OpenAI 兼容 `/chat/completions` 端点，按优先级读取 `--base-url/--api-key` → `ALPHALAB_LLM_BASE_URL/ALPHALAB_LLM_API_KEY` → `OPENAI_BASE_URL/OPENAI_API_KEY`；缺少配置时给出明确报错，不会在 import 时触发网络或外部 CLI。
- `--backend opencode` 为可选的本地 CLI 包装（`subprocess` 仅在显式选择该后端时调用）。
- 所有 `import alphalab.gacha`、合成数据演示与离线测试均不需要任何 API Key、网络或真实数据文件。

## 14. 已知边界

- `random_ast` 类安慰剂不等同于纯噪声（使用真实字段），仅作诊断参考，不参与熔断。
- 纯噪声熔断阈值按初始 `GachaConfig` 的倍数封顶 1.75×；极端市场结构变化仍需人工复核。
- L2 的 5 相位模拟与滑点压力依赖本地 `fast_sim` 和停牌/涨跌停代理字段；ST 口径与真实股本在数据层完善前仍属近似。
- 回测指标仅供研究参考，非投资建议。
