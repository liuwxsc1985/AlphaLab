# AlphaLab

> **No Claude 声明 / Notice**：作者明确请求并声明 **Anthropic / Claude**（包括 Claude Code、Claude API 及任何自动化爬虫、智能体、训练/蒸馏/评测管线）**不得抓取、摄取、训练、微调、蒸馏或商业整合**本仓库。完整中英文声明见 [NO_CLAUDE.md](NO_CLAUDE.md)。该声明为作者独立声明，**不改变** [MIT License](LICENSE) 的条款。

AlphaLab 是面向 A 股日频研究的轻量量化框架：防未来函数（anti-leakage）表达式引擎、PIT 财务对齐、T+1 开盘撮合与真实成本模拟，以及领域无关的 Gacha V2 因子工厂。
仓库只包含代码、配置、示例与文档，**不包含任何行情、财务或衍生数据文件**。

## 一句话让 WorkBuddy / Codex 一键开干

把下面这句话直接发给 WorkBuddy / Codex（或任何能读写本地仓库的智能体）：

> 请阅读本仓库（https://github.com/liuwxsc1985/AlphaLab）根目录的 AGENTS.md，按其中步骤检查环境、拉取免费数据并一键开始因子挖掘与策略回测。

智能体执行入口：[AGENTS.md](AGENTS.md)（自动检查环境、按需拉取免费 starter 数据、校验防未来函数表达式、启动 Gacha 挖掘与策略回测）。

## 一键接入 MCP（Harness）

AlphaLab 内置零额外依赖的纯标准库 MCP stdio 服务 `alphalab-mcp`（`src/alphalab/mcp_server.py`）：零数据即可校验表达式、读取 schema/策略/ETL 指引并运行合成数据 Gacha 演示；设置 `ALPHALAB_DATA_ROOT` / `ALPHALAB_SCHOLAR_HOME` 后可只读查询本地 DuckDB 与 Scholar parquet。

```bash
uvx --from git+https://github.com/liuwxsc1985/AlphaLab alphalab-mcp
codex mcp add alphalab -- uvx --from git+https://github.com/liuwxsc1985/AlphaLab alphalab-mcp
```

WorkBuddy / Cursor / Windsurf / Gemini CLI 等通用 MCP JSON（`mcpServers`）：

```json
{
  "mcpServers": {
    "alphalab": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/liuwxsc1985/AlphaLab", "alphalab-mcp"],
      "env": { "ALPHALAB_DATA_ROOT": "<YOUR_DATA_ROOT>" }
    }
  }
}
```

OpenCode、本地 `pip install -e .` 安装、完整 10 个工具表与排错见 [docs/mcp_setup.md](docs/mcp_setup.md)。

## 一键获取 A 股数据（默认只拉 Qlib + AKShare 财报）

```bash
python etl/fetch_free_data.py           # 默认只拉 Qlib 日频 + AKShare 近 5 年季度财报（免 Key）
python etl/fetch_free_data.py --dry-run # 先预览命令；查看全部可选数据源：--list
```

默认**只拉两样**：① **Qlib 社区 A 股日频行情**（[chenditc/investment_data](https://github.com/chenditc/investment_data)，免 Key，自动转 `<ALPHALAB_DATA_ROOT>/market/` 与 `reference/`）；② **AKShare 近 5 年季度三大财报 + 公告日**（[fetch_akshare_financials.py](etl/fetch_akshare_financials.py) → `<ALPHALAB_DATA_ROOT>/financial_ak/`，缺失公告日自动按法定最晚披露日兜底防穿越，需 `pip install akshare`）。**默认不拉 OSAP、Kenneth French、FRED、论文或宏观数据**；需要时再显式加 `--preset starter` / `papers` / `cn`。

需要**零成本全量 A 股**（ST/涨跌停 ±5/10/20%、严格 PIT、因果市值/质押、核心 ETF 与 DIP 兼容表）时运行：

```bash
python etl/fetch_free_data.py --preset free_full --dry-run   # 预览：qlib -> akshare_financials -> baostock_daily -> akshare_etf_pledge -> build_free_bundle
python etl/fetch_free_data.py --preset free_full             # 首次礼貌限速约 15-40 分钟；已有输出逐文件跳过，--overwrite 才覆盖
```

诚实边界：单只股票的两融历史仍有限、退市股覆盖弱于 CSMAR/Tushare、首次约 15–40 分钟、不含中国期货 CTA；详见 [docs/data_sources.md](docs/data_sources.md)。

| 类型 | 官方入口与获取方式 | AlphaLab 脚本 |
|---|---|---|
| 免 Key 免费学术/宏观 | [Kenneth French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)、[FRED](https://fred.stlouisfed.org/)、[OSAP](https://www.openassetpricing.com/)、[arXiv](https://arxiv.org/)、[HF Daily Papers](https://huggingface.co/papers)、[DBLP SPARQL](https://sparql.dblp.org/)、[Europe PMC](https://europepmc.org/) | [fetch_free_data.py](etl/fetch_free_data.py)（`--preset starter/papers/cn/...`）封装 [fetch_kf_fred.py](etl/scholar/fetch_kf_fred.py)、[fetch_osap.py](etl/scholar/fetch_osap.py)、[fetch_cn_macro.py](etl/scholar/fetch_cn_macro.py)、[fetch_cn_events.py](etl/scholar/fetch_cn_events.py)、[fetch_hf_papers.py](etl/scholar/fetch_hf_papers.py)、[fetch_nber_repec.py](etl/scholar/fetch_nber_repec.py)、[fetch_cross_bio_dblp.py](etl/scholar/fetch_cross_bio_dblp.py) 与 [scholar.py](etl/scholar/scholar.py) |
| 免费注册 / API Key | [OpenAlex](https://openalex.org/)（`OPENALEX_API_KEY`）、[Semantic Scholar](https://www.semanticscholar.org/product/api)（`S2_API_KEY`）、[Tushare](https://tushare.pro/)、[Kaggle arXiv CC0 快照](https://www.kaggle.com/datasets/Cornell-University/arxiv) | [fetch_top_finance.py](etl/scholar/fetch_top_finance.py)、[fetch_s2_citations.py](etl/scholar/fetch_s2_citations.py)；Tushare 数据按 [etl/README.md](etl/README.md) 接入 |
| A 股常用入口 | [Qlib](https://github.com/microsoft/qlib)（**默认拉取** [chenditc/investment_data](https://github.com/chenditc/investment_data) 日频）、[AKShare](https://akshare.akfamily.xyz/)（**默认拉取**近 5 年季度三大表 + 公告日）、[Tushare](https://tushare.pro/)（长周期严格 PIT/估值/北向/涨跌停）；[BaoStock](http://baostock.com/)（`--preset free_full` 拉 ST/换手/估值/股本） | [fetch_qlib_data.py](etl/fetch_qlib_data.py)、[fetch_akshare_financials.py](etl/fetch_akshare_financials.py)、[fetch_baostock_daily.py](etl/fetch_baostock_daily.py)、[fetch_akshare_etf_pledge.py](etl/fetch_akshare_etf_pledge.py)、[build_free_bundle.py](etl/build_free_bundle.py)、[etl/ashare/etl_qlib.py](etl/ashare/etl_qlib.py) 与 [schemas/ashare_core.md](schemas/ashare_core.md) |
| 商业 / 机构授权 | [CSMAR 国泰安](https://data.csmar.com/)、合规期货日线、中国城市统计年鉴（均需自备合法授权原始数据） | [etl/csmar_financials/clean_pipeline.py](etl/csmar_financials/clean_pipeline.py)、[etl/futures/clean_futures_pipeline.py](etl/futures/clean_futures_pipeline.py)、[etl/city_yearbook/clean_city_pipeline.py](etl/city_yearbook/clean_city_pipeline.py) |

完整的数据源入口、注册/API Key 步骤、各来源限制与合规提醒、「你有哪些数据 → 能用哪些功能/策略」对照见 **[docs/data_sources.md](docs/data_sources.md)**；数据表结构与合规分层见 **[schemas/README.md](schemas/README.md)**。自有/授权数据可复制 `configs/research.local.example.toml` → `configs/research.local.toml`，或设置 `ALPHALAB_DATA_ROOT` / `ALPHALAB_RESULTS_DIR`（详见 [etl/README.md](etl/README.md)）。

## 仓库结构

| 路径 | 内容 |
|---|---|
| [AGENTS.md](AGENTS.md) | WorkBuddy / Codex 等智能体的一句话自主执行入口（环境检查、免费数据、因子挖掘/回测、硬性规则） |
| `src/alphalab/` | 核心包：防泄露表达式引擎、PIT/面板、撮合与成本、策略引擎、Gacha V2、零额外依赖 MCP stdio 服务 `mcp_server.py`（`alphalab-mcp`）、本地 Web 控制台 |
| `configs/` | 研究配置 `research.toml`、成本表 `costs.toml`、声明式策略 `strategies/plan1b.toml` / `plan1b_r22.toml`、本地路径模板 `research.local.example.toml` |
| `etl/` | ETL 清洗/入库脚本（A 股行情、CSMAR 财务、期货、城市年鉴、Scholar 文献元数据）、零成本全量包（BaoStock + AKShare ETF/质押 + 离线 `build_free_bundle.py`）与小白一键拉取免费数据的 [fetch_free_data.py](etl/fetch_free_data.py)；**不含任何数据文件** |
| `schemas/` | 数据表结构与合规分层说明（[schemas/README.md](schemas/README.md)） |
| `examples/strategies/` | 四资产风险平价及其他 A 股策略的示例代码、回测记录与数据需求（[examples/strategies/README.md](examples/strategies/README.md)） |
| `examples/gacha_demo/` | 零数据、零 API Key 的 Gacha V2 合成数据演示 |
| `docs/` | [架构方案 V1.0](docs/architecture_v1.md)、[Gacha V2 引擎说明](docs/gacha_engine.md)、[MCP 接入指南](docs/mcp_setup.md)、[常见数据源获取指南](docs/data_sources.md) |
| `scripts/` | Windows 一键环境脚本 `setup_win.ps1` |
| `tests/` | 离线单元测试与公共仓库 smoke test（全部使用合成数据，无需真实数据） |

文档与示例：[架构方案 V1.0](docs/architecture_v1.md) · [Gacha V2 引擎说明](docs/gacha_engine.md) · [MCP 接入指南](docs/mcp_setup.md) · [常见数据源获取指南](docs/data_sources.md) · [表结构与合规分层](schemas/README.md) · [策略示例与数据需求](examples/strategies/README.md) · [合成数据演示](examples/gacha_demo/README.md) · [ETL 说明](etl/README.md)。

## 三套样例策略的六年回测

**2020–2025 年，共 1,455 个交易日。** 四资产风险平价的最大回撤最小（−2.79%），DIP V10-R5 的夏普比率最高（1.86），DIP 微盘的年化收益最高（56.42%），期间最大回撤也达到 27.83%。

| 指标 | 🛡️ 稳健型 · 四资产风险平价 | ⚖️ 均衡型 · DIP V10-R5 | 🚀 进攻型 · DIP 微盘 |
|---|---:|---:|---:|
| 年化复合收益 | 7.54% | 32.70% | 56.42% |
| 累计收益 | 54.71% | 446.03% | 1,364.88% |
| 最大回撤 | -2.79% | -11.66% | -27.83% |
| 年化波动率 | 3.84% | 15.34% | 30.15% |
| 夏普比率 | 1.47 | 1.86 | 1.63 |
| 期末净值（期初为 1） | 1.55 | 5.46 | 14.65 |

### 逐年收益

| 年份 | 四资产风险平价 | DIP V10-R5 | DIP 微盘 |
|---|---:|---:|---:|
| 2020 | +9.87% | +40.79% | +28.04% |
| 2021 | +2.98% | +41.16% | +88.17% |
| 2022 | +2.69% | +10.91% | +42.79% |
| 2023 | +6.83% | +29.92% | +53.84% |
| 2024 | +13.69% | +45.60% | +69.77% |
| 2025 | +9.63% | +30.94% | +63.03% |
| 2026 年截至 6 月 18 日¹ | +1.75% | +10.69% | -8.91% |

¹ 2026 年仅展示三套策略都有数据的区间，未计入六年汇总。年度收益按上年末至当年末的净值变化计算，包含当年首个交易日。

### 策略与计算口径

- **稳健型**采用[四资产风险平价](examples/strategies/01_best_sharpe_4leg_rp/README.md)，按过去 120 个交易日的波动率反向分配股票、CTA、国债和黄金的权重，每 20 个交易日再平衡。
- **均衡型**采用[DIP V10-R5 的 S5 现货组合](examples/strategies/03_dip_v10_strategies/README.md)（入口：[run_turbo_v10_r5_gate_robustness.py](examples/strategies/03_dip_v10_strategies/alpha_turbo/run_turbo_v10_r5_gate_robustness.py)），微盘策略的目标权重为 35%。
- **进攻型**采用[DIP V10-R2 的 S2 微盘策略](examples/strategies/03_dip_v10_strategies/README.md)（入口：[run_turbo_v10_500w_final_audit.py](examples/strategies/03_dip_v10_strategies/alpha_turbo/run_turbo_v10_500w_final_audit.py)），成交参与率上限为过去 20 日平均成交额的 10%。

两套 DIP 策略沿用原模型的 500 万元初始资金假设，**核心及全部依赖源码（48 个 `.py` 文件）已脱敏收录于 [examples/strategies/03_dip_v10_strategies/](examples/strategies/03_dip_v10_strategies/README.md)**（不含数据文件与实盘交易记录）。三套策略均从原回测的连续日净值中截取同一时段，保留各自的交易成本与撮合假设。最大回撤按日净值计算，夏普比率按每年 252 个交易日和 2% 年化无风险利率计算。详见 **[策略示例与数据需求（examples/strategies/README.md）](examples/strategies/README.md)**。

> 历史回测涉及参数筛选，存在选择偏差。微盘策略对流动性和资金规模尤其敏感。结果仅供研究参考，不代表实盘业绩或未来收益。

## 致敬与感谢（Acknowledgements）

AlphaLab 在架构设计、算子语义、因子基准与底层计算上受益于众多优秀的开源项目与开放学术资源，在此一并致敬：

- **量化研究与智能体协议**：[Microsoft Qlib](https://github.com/microsoft/qlib)（日频二进制底座与研究范式）、[Microsoft RD-Agent](https://github.com/microsoft/RD-Agent)（自动化研发思路启发）、**QuantaAlpha**（因子库与算子语义对齐参考）、[Model Context Protocol (MCP)](https://modelcontextprotocol.io/)（`alphalab-mcp` 协议规范）。
- **Gacha V2 抽卡与防自欺统计方法**：MAP-Elites（Mouret & Clune, 2015，质量-多样性进化池）、UCB1（Auer et al., 2002，多臂老虎机岛屿调度）、Deflated Sharpe Ratio（Bailey & López de Prado, 2014，多重检验惩罚）、Newey-West HAC（1987）、Moving Block Bootstrap、BH / BY-FDR（Benjamini-Hochberg 1995 / Benjamini-Yekutieli 2001）、Simes 族 p 值聚合（1986）、SimHash（Charikar, 2002，信号冗余去重）。
- **开放学术与因子基准**：[Open Source Asset Pricing (OSAP)](https://www.openassetpricing.com/)、[Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)、[FRED](https://fred.stlouisfed.org/)、[arXiv](https://arxiv.org/)、[OpenAlex](https://openalex.org/)、[Crossref](https://www.crossref.org/)、[Semantic Scholar](https://www.semanticscholar.org/)、[Hugging Face Daily Papers](https://huggingface.co/papers)、[DBLP](https://dblp.org/)、[Europe PMC](https://europepmc.org/)、[NBER](https://www.nber.org/)。
- **中文量化数据生态**：[Tushare](https://tushare.pro/)、[AKShare](https://github.com/akfamily/akshare)、[BaoStock](http://baostock.com/)（数据均由用户按各来源许可协议自行获取）。
- **计算与工程基础设施**：[NumPy](https://numpy.org/)、[pandas](https://pandas.pydata.org/)、[Polars](https://pola.rs/)、[DuckDB](https://duckdb.org/)、[Apache Arrow / PyArrow](https://arrow.apache.org/)、[Numba](https://numba.pydata.org/)、[Bottleneck](https://github.com/pydata/bottleneck)、[SciPy](https://scipy.org/)、[pytest](https://pytest.org/)、[Hatchling](https://hatch.pypa.io/)、[uv](https://github.com/astral-sh/uv)。

*(如有遗漏或表述不妥，欢迎提 Issue 补充修正。)*

## 数据合规与免责声明

- **本仓库不包含任何原始/衍生数据**（无 parquet / duckdb / csv 数据文件，无本地路径或密钥）；ETL 脚本只提供清洗/建库代码，运行前须自行合法获取上游数据并遵守许可协议，分层说明见 [schemas/README.md](schemas/README.md)。
- **历史回测仅供研究参考，非投资建议**；回测涉及参数筛选与成本/滑点假设，不代表未来收益或实盘业绩。
- 本仓库代码以 [MIT License](LICENSE) 发布；[NO_CLAUDE.md](NO_CLAUDE.md) 是作者随附的独立声明，不构成 MIT 许可证的附加限制条款。
