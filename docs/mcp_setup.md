# AlphaLab MCP 接入指南（Codex CLI / WorkBuddy / OpenCode / Cursor / Windsurf / Gemini CLI）

AlphaLab 内置一个**零额外依赖**的 MCP stdio 服务 `alphalab-mcp`（`src/alphalab/mcp_server.py`，纯 Python 标准库 + 现有运行时依赖，无需安装 `mcp` SDK）。它把防未来函数表达式校验、数据表结构、策略配置、ETL 指引、合成数据 Gacha 演示、只读本地 DuckDB 查询与 Scholar 文献检索统一暴露给任意支持 MCP 的 AI Harness。

- **零数据即用**：不设置任何数据环境变量也能启动；8 个零数据工具全部可用。
- **数据可选接入**：设置 `ALPHALAB_DATA_ROOT` 后可 `query_data`；设置 `ALPHALAB_SCHOLAR_HOME` 后可 `search_scholar`。
- **stdio 协议**：换行分隔的 JSON-RPC 2.0（MCP `2025-06-18` / `2025-03-26` / `2024-11-05`，其他版本回退为 `2025-03-26`）；`stdout` 只输出协议消息，所有日志只写 `stderr`。
- 仓库与 wheel **不包含任何数据文件**；本指南只展示 Codex CLI、WorkBuddy、OpenCode、Cursor、Windsurf、Gemini CLI 与通用 MCP JSON 配置。

## 方式 A：零克隆即用（推荐，`uvx`）

```bash
uvx --from git+https://github.com/liuwxsc1985/AlphaLab alphalab-mcp
```

`uvx` 会自动构建 wheel 并缓存运行；wheel 内置 `schemas/`、`docs/`、`configs/strategies/`、样例策略 README 与 `etl/README.md`（打包在 `alphalab/_assets/`），因此不克隆仓库也能读取全部文档类资源。首次运行需要网络下载依赖。

## 方式 B：本地克隆 / `pip` 可编辑安装

```bash
git clone https://github.com/liuwxsc1985/AlphaLab.git
cd AlphaLab
pip install -e .
alphalab-mcp
```

安装后有三种等价启动方式：

```bash
alphalab-mcp                    # console script（[project.scripts]）
alphalab mcp                    # alphalab CLI 子命令
python -m alphalab.mcp_server   # 直接以模块运行
```

不安装、仅在仓库内临时使用时：`PYTHONPATH=src python -m alphalab.mcp_server`（Windows PowerShell：`$env:PYTHONPATH = "src"; python -m alphalab.mcp_server`）。

## Harness 配置（复制即用）

下面的 `uvx` 配置可替换为本地安装形式：`"command": "alphalab-mcp", "args": []`，或 `"command": "python", "args": ["-m", "alphalab.mcp_server"]`。Windows 下若 `uvx` 不在 PATH，请填写 `uvx.exe` 的完整路径。

### Codex CLI

命令行一行注册：

```bash
codex mcp add alphalab -- uvx --from git+https://github.com/liuwxsc1985/AlphaLab alphalab-mcp
```

或手工写入 `~/.codex/config.toml`（`env` 可选，不需要本地数据时整行删除）：

```toml
[mcp_servers.alphalab]
command = "uvx"
args = ["--from", "git+https://github.com/liuwxsc1985/AlphaLab", "alphalab-mcp"]
env = { ALPHALAB_DATA_ROOT = "<YOUR_DATA_ROOT>", ALPHALAB_SCHOLAR_HOME = "<YOUR_SCHOLAR_HOME>" }
```

### WorkBuddy（通用 stdio MCP JSON）

```json
{
  "mcpServers": {
    "alphalab": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/liuwxsc1985/AlphaLab", "alphalab-mcp"],
      "env": {
        "ALPHALAB_DATA_ROOT": "<YOUR_DATA_ROOT>",
        "ALPHALAB_SCHOLAR_HOME": "<YOUR_SCHOLAR_HOME>"
      }
    }
  }
}
```

### OpenCode（`opencode.json`）

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "alphalab": {
      "type": "local",
      "command": ["uvx", "--from", "git+https://github.com/liuwxsc1985/AlphaLab", "alphalab-mcp"],
      "environment": {
        "ALPHALAB_DATA_ROOT": "<YOUR_DATA_ROOT>",
        "ALPHALAB_SCHOLAR_HOME": "<YOUR_SCHOLAR_HOME>"
      },
      "enabled": true
    }
  }
}
```

### Cursor（`~/.cursor/mcp.json` 或项目 `.cursor/mcp.json`）

```json
{
  "mcpServers": {
    "alphalab": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/liuwxsc1985/AlphaLab", "alphalab-mcp"],
      "env": {
        "ALPHALAB_DATA_ROOT": "<YOUR_DATA_ROOT>",
        "ALPHALAB_SCHOLAR_HOME": "<YOUR_SCHOLAR_HOME>"
      }
    }
  }
}
```

### Windsurf（`~/.codeium/windsurf/mcp_config.json`）

```json
{
  "mcpServers": {
    "alphalab": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/liuwxsc1985/AlphaLab", "alphalab-mcp"],
      "env": {
        "ALPHALAB_DATA_ROOT": "<YOUR_DATA_ROOT>",
        "ALPHALAB_SCHOLAR_HOME": "<YOUR_SCHOLAR_HOME>"
      }
    }
  }
}
```

### Gemini CLI（`~/.gemini/settings.json`）

```json
{
  "mcpServers": {
    "alphalab": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/liuwxsc1985/AlphaLab", "alphalab-mcp"],
      "env": {
        "ALPHALAB_DATA_ROOT": "<YOUR_DATA_ROOT>",
        "ALPHALAB_SCHOLAR_HOME": "<YOUR_SCHOLAR_HOME>"
      }
    }
  }
}
```

## 环境变量

| 变量 | 何时使用 | 说明 |
|---|---|---|
| `ALPHALAB_DATA_ROOT` | 可选 | 本地清洗数据根目录（`market/`、`reference/`、`extra/`、`pit_daily/`、`financial/` 等）；未设置时读取 `configs/research.toml` 的 `paths.data_root` |
| `ALPHALAB_SCHOLAR_HOME` | 可选 | Scholar 数据根目录（读取 `<home>/parquet/*.parquet`）；默认 `~/AlphaLab/scholar` |
| `ALPHALAB_REPO_ROOT` | 可选（优先） | 覆盖资产根目录，用于把内置/打包的 `schemas/`、`docs/`、`configs/strategies/` 等指向指定仓库副本 |
| `ALPHALAB_CONFIG` | 可选 | 指定 `research.toml` 路径（本地覆盖可放在同目录 `research.local.toml`） |
| `PYTHONUTF8` / `PYTHONIOENCODING` | Windows 建议 | 设为 `1` / `utf-8`，避免启动器以非 UTF-8 编码包装 stdio |

资产解析优先级：`ALPHALAB_REPO_ROOT`（若设置且存在）→ 相对 `mcp_server.py` 的仓库根（存在 `schemas/` 时）→ wheel 内置 `alphalab/_assets/`。

## 工具一览（10 个）

| 工具 | 作用 | 需要本地数据 |
|---|---|---|
| `system_status` | 运行时总览：版本、资产/数据/Scholar 根目录、8 类数据集可用性、Python 版本、可选库版本、磁盘剩余空间 | 否 |
| `list_schemas` | 列出 6 份表结构文档（`README`、`ashare_core`、`ashare_financials_csmar`、`china_futures`、`china_city_yearbook`、`scholar_global_and_cn`）及摘要、合规层级 | 否 |
| `read_schema` | 读取指定 schema 的完整 Markdown（`name` 可带或不带 `.md`；拒绝路径穿越与未知名称） | 否 |
| `list_strategies` | 列出声明式策略（`plan1b`、`plan1b_r22`）与样例策略（`01_best_sharpe_4leg_rp`、`02_best_cagr_qval`）及基准摘要 | 否 |
| `read_strategy` | 返回策略 TOML 配置和/或 README Markdown | 否 |
| `list_etl_scripts` | 列出 `etl/` 下 5 个模块（`ashare`、`csmar_financials`、`futures`、`city_yearbook`、`scholar`）的脚本、环境变量、示例命令与 `etl/README.md` 指引 | 否 |
| `validate_expression` | 用真实防泄露 AST 引擎校验因子表达式：返回 `referenced_fields`、`field_availability`（PIT/滞后/停更提示）、`lookback_days`、`errors`；拒绝 `DELAY($close, -1)` 等未来函数；**绝不执行任意 Python** | 否 |
| `run_gacha_demo` | 在纯合成数据上运行 `GenericGachaEngine`（`seed`、`n_days` 120–520、`n_assets` 20–80、`n_noise_placebos` 1–5，越界自动收敛），返回 `top_elites`、`best_confirmation`（日度 RankIC、Newey-West t、block-bootstrap p）、`placebo_results`、`breaker_status` | 否 |
| `query_data` | 严格只读 DuckDB SQL：仅允许单条 `SELECT`/`WITH`/`DESCRIBE`/`SHOW`/`SUMMARIZE`/`EXPLAIN`；拒绝写操作、外部 URL 与越界文件路径（`read_parquet`/`read_csv` 等只能解析到 `ALPHALAB_DATA_ROOT` 或 `ALPHALAB_SCHOLAR_HOME` 内）；`max_rows` 收敛到 1–200 | 可选（无数据时返回引导 JSON） |
| `search_scholar` | 参数化 DuckDB 检索本地 Scholar parquet（`papers`、`snapshot`、`top_finance`、`repec_finance`、`nber_papers`、`hf_daily_papers`、`dblp_topconf`、`europepmc_cross`）；`limit` 收敛到 1–50；`has_abstract` 过滤无摘要记录 | 需要 Scholar parquet（缺失时返回抓取指引） |

`query_data` 示例（路径取自 `system_status` 返回的 `data_root`）：

```sql
SELECT * FROM read_parquet('<YOUR_DATA_ROOT>/market/2024.parquet') LIMIT 5
```

`search_scholar` 示例参数：`{"query": "momentum factor", "source": "all", "limit": 10, "has_abstract": true}`。

## 资源与提示词

- 资源：`alphalab://schemas/<name>`（6 份 schema）、`alphalab://docs/gacha_engine`、`alphalab://docs/architecture_v1`、`alphalab://docs/mcp_setup`、`alphalab://docs/data_sources`（常见数据源获取与一键拉取指南）、`alphalab://strategies/<name>`（4 个策略）。
- 提示词：`alphalab_quickstart`（依次体验 `system_status` → `list_schemas` → `run_gacha_demo` → 选择 ETL 脚本）；`alphalab_design_factor`（可选参数 `theme`，结合 `validate_expression`、防泄露规则与 `schemas/` 进行因子构思）。

## 排错

- **`stdout` 纯净性**：MCP stdio 要求 `stdout` 的每一行都是 JSON-RPC 2.0 消息。本服务在运行期间把 `sys.stdout` 重定向到 `stderr`，日志前缀为 `[alphalab-mcp]`；请勿在启动包装脚本里向 `stdout` 打印任何内容（如需调试日志，写到 `stderr`）。
- **Windows UTF-8**：服务启动时会强制标准流使用 UTF-8；若 Harness 启动器仍出现乱码，设置 `PYTHONUTF8=1` 与 `PYTHONIOENCODING=utf-8`。JSON 中 Windows 路径的反斜杠需写作 `\\`，或直接使用正斜杠（例如 `<YOUR_DATA_ROOT>/data`）。
- **`query_data` 返回 `no_local_data`**：说明 `data_root` 与 `scholar_home` 均不存在，这是零数据安装的正常行为。先调用 `list_schemas` 与 `list_etl_scripts`，按 `etl/README.md` 用你自己合法取得的数据构建 `data_root`，并把 `ALPHALAB_DATA_ROOT` 设为绝对路径。
- **`search_scholar` 返回 `scholar_data_missing`**：设置 `ALPHALAB_SCHOLAR_HOME`，再运行 `python etl/scholar/scholar.py sync` 或 `etl/scholar/fetch_*.py` 生成 `<home>/parquet/*.parquet`。
- **`query_data` 被 guard 拒绝**：仅支持单条只读查询；不要使用 `;` 拼接多条语句、`PRAGMA`/`SET`/`INSTALL`、`http(s)://`、`s3://`，也不要读取允许根目录之外的文件；文件路径中的 `..` 一律拒绝。
- **`uvx` 首次启动慢或失败**：首次需要联网构建 wheel 并下载依赖；离线环境请改用方式 B 本地安装。
- **工具调用报 `isError=true`**：单次坏调用不会终止服务循环；其余请求仍会正常响应，可修正参数后重试。

## 合规提醒

- 仓库与 wheel 不包含任何原始或衍生数据；`query_data` / `search_scholar` 只读取你自己提供的本地文件，请遵守各数据源的许可与条款。
- 历史回测与合成数据演示仅供研究参考，不构成投资建议。
- 完整许可证与数据合规说明见仓库根目录的 [LICENSE](../LICENSE) 与 [schemas/README.md](../schemas/README.md)。
