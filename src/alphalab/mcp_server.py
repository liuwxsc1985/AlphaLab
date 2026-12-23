"""AlphaLab zero-dependency MCP (Model Context Protocol) stdio server.

A pure Python standard-library JSON-RPC 2.0 server speaking newline-delimited
MCP over ``stdin`` / ``stdout``.  It exposes AlphaLab's anti-leakage expression
validator, schema/strategy/ETL documentation, the synthetic Gacha V2 demo and
(optional) read-only local DuckDB / Scholar queries to any MCP-capable harness
such as Codex CLI, WorkBuddy, OpenCode, Cursor, Windsurf or Gemini CLI.

Design guarantees:
  * No extra third-party dependency beyond AlphaLab's existing runtime deps.
  * ``stdout`` is reserved exclusively for JSON-RPC messages; every diagnostic
    goes to ``stderr`` (``sys.stdout`` is redirected to ``stderr`` while serving).
  * All zero-data tools (``system_status``, ``list_schemas``, ``read_schema``,
    ``list_strategies``, ``read_strategy``, ``list_etl_scripts``,
    ``validate_expression``, ``run_gacha_demo``) work from a plain checkout and
    from a wheel / ``uvx`` install via bundled ``alphalab/_assets``.

Entry points::

    alphalab-mcp                 # console script (pyproject [project.scripts])
    alphalab mcp                 # CLI subcommand
    python -m alphalab.mcp_server
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

SERVER_NAME = "alphalab"
DEFAULT_SERVER_VERSION = "0.1.0"
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-06-18", "2025-03-26", "2024-11-05")
FALLBACK_PROTOCOL_VERSION = "2025-03-26"

#: Directories / files bundled into the wheel under ``alphalab/_assets``.
BUNDLED_ASSET_DIRS: tuple[str, ...] = ("schemas", "docs", "configs/strategies")
BUNDLED_ASSET_FILES: tuple[str, ...] = (
    "AGENTS.md",
    "examples/strategies/README.md",
    "examples/strategies/01_best_sharpe_4leg_rp/README.md",
    "examples/strategies/02_best_cagr_qval/README.md",
    "etl/README.md",
)

# ---------------------------------------------------------------------------
# Diagnostics (stderr only)
# ---------------------------------------------------------------------------

_SERVER_VERSION: str | None = None


def _log(message: str) -> None:
    """Write a diagnostic line to stderr only (never stdout)."""
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(f"[alphalab-mcp] {message}\n")
        stream.flush()
    except Exception:
        pass


def server_version() -> str:
    """Return ``alphalab.__version__`` if defined, else the package/default version."""
    global _SERVER_VERSION
    if _SERVER_VERSION is None:
        version: str | None = None
        try:
            import alphalab  # local import: keep module import lightweight

            candidate = getattr(alphalab, "__version__", None)
            if isinstance(candidate, str) and candidate.strip():
                version = candidate.strip()
        except Exception:
            version = None
        if version is None:
            try:
                candidate = importlib.metadata.version("alphalab")
                if candidate.strip():
                    version = candidate.strip()
            except Exception:
                version = None
        _SERVER_VERSION = version or DEFAULT_SERVER_VERSION
    return _SERVER_VERSION


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


class RpcError(Exception):
    """Protocol-level JSON-RPC error (mapped to an ``error`` response)."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = message
        self.data = data


class ToolError(Exception):
    """Tool-level error (returned as ``isError: true`` content, not JSON-RPC error)."""


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy / path / datetime / NaN values into strict JSON values."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    # numpy scalars / arrays and other objects exposing item()/tolist()
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return _json_safe(item())
        except Exception:
            pass
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        try:
            return _json_safe(tolist())
        except Exception:
            pass
    iso = getattr(obj, "isoformat", None)
    if callable(iso):
        try:
            return iso()
        except Exception:
            pass
    return str(obj)


def _dumps(obj: Any) -> str:
    """Serialize to strict JSON (no NaN / Infinity tokens)."""
    return json.dumps(_json_safe(obj), ensure_ascii=False, allow_nan=False)


def _ok_json(obj: Any) -> tuple[str, bool]:
    return _dumps(obj), False


def _ok_text(text: str) -> tuple[str, bool]:
    return text, False


def _err_text(message: str) -> tuple[str, bool]:
    return message, True


def _round_or_none(value: Any, digits: int = 4) -> float | None:
    try:
        fval = float(value)
    except Exception:
        return None
    if not math.isfinite(fval):
        return None
    return round(fval, digits)


# ---------------------------------------------------------------------------
# Argument coercion helpers
# ---------------------------------------------------------------------------


def _as_str(args: dict[str, Any], key: str) -> str:
    val = args.get(key)
    if not isinstance(val, str):
        raise ToolError(f"Argument '{key}' must be a string.")
    return val


def _as_int(args: dict[str, Any], key: str, default: int, lo: int, hi: int) -> tuple[int, bool]:
    """Coerce an optional integer argument and clamp it into [lo, hi].

    Returns ``(value, was_clamped)``.  Rejects booleans and non-numeric strings.
    """
    raw = args.get(key, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool):
        raise ToolError(f"Argument '{key}' must be an integer, got boolean.")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, float):
        if not math.isfinite(raw) or int(raw) != raw:
            raise ToolError(f"Argument '{key}' must be an integer, got {raw!r}.")
        val = int(raw)
    elif isinstance(raw, str):
        try:
            val = int(raw.strip())
        except Exception:
            raise ToolError(f"Argument '{key}' must be an integer, got {raw!r}.") from None
    else:
        raise ToolError(f"Argument '{key}' must be an integer.")
    clamped = min(hi, max(lo, val))
    return clamped, clamped != val


def _as_bool(args: dict[str, Any], key: str, default: bool = False) -> bool:
    raw = args.get(key, default)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes", "y", "on"):
            return True
        if low in ("false", "0", "no", "n", "off", ""):
            return False
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    raise ToolError(f"Argument '{key}' must be a boolean (true/false).")


# ---------------------------------------------------------------------------
# Asset / path resolution (works in repo checkout AND wheel / uvx install)
# ---------------------------------------------------------------------------


def resolve_asset_root() -> tuple[Path | None, str]:
    """Resolve the asset root.

    Precedence:
      1. ``ALPHALAB_REPO_ROOT`` env var (if set and exists)
      2. Repo root relative to this file (``parents[2]``) when ``schemas/`` exists
      3. Packaged fallback ``alphalab/_assets/`` bundled into wheels
    """
    env_root = os.environ.get("ALPHALAB_REPO_ROOT")
    if env_root:
        try:
            candidate = Path(env_root).expanduser()
            if candidate.exists():
                return candidate.resolve(), "env"
        except OSError:
            pass

    try:
        module_file = Path(__file__).resolve()
        repo_candidate = module_file.parents[2]
    except (IndexError, OSError):
        repo_candidate = None
    if repo_candidate is not None and (repo_candidate / "schemas").is_dir():
        return repo_candidate, "repo"

    try:
        packaged = Path(__file__).resolve().parent / "_assets"
    except OSError:
        packaged = None
    if packaged is not None and packaged.is_dir():
        return packaged, "packaged"
    return None, "missing"


def _resolve_asset(rel_path: str) -> Path | None:
    root, _ = resolve_asset_root()
    if root is None:
        return None
    candidate = root / Path(*rel_path.split("/"))
    try:
        if candidate.is_file():
            return candidate
    except OSError:
        return None
    return None


def _read_asset_text(rel_path: str, *, errors: str = "replace") -> str | None:
    p = _resolve_asset(rel_path)
    if p is None:
        return None
    try:
        return p.read_text(encoding="utf-8", errors=errors)
    except OSError:
        return None


def _load_research_config_safe() -> dict[str, Any]:
    """Load research.toml + local overrides + env overrides without failing in wheel installs."""
    try:
        from alphalab.config import load_research_config

        cfg = load_research_config()
        if isinstance(cfg, dict):
            return cfg
    except Exception:
        pass
    text = _read_asset_text("configs/research.toml")
    if text:
        try:
            import tomllib

            cfg = tomllib.loads(text)
            paths = cfg.setdefault("paths", {})
            if os.environ.get("ALPHALAB_DATA_ROOT"):
                paths["data_root"] = os.environ["ALPHALAB_DATA_ROOT"]
            if os.environ.get("ALPHALAB_RESULTS_DIR"):
                paths["results_dir"] = os.environ["ALPHALAB_RESULTS_DIR"]
            return cfg
        except Exception:
            pass
    return {}


def _resolve_data_root(cfg: dict[str, Any]) -> tuple[Path, str]:
    env_val = os.environ.get("ALPHALAB_DATA_ROOT")
    if env_val:
        p = Path(env_val).expanduser()
        if not p.is_absolute():
            p = Path.cwd() / p
        return p.resolve(), "env"
    raw: Any = None
    if isinstance(cfg.get("paths"), dict):
        raw = cfg["paths"].get("data_root")
    root, _ = resolve_asset_root()
    if raw:
        p = Path(str(raw)).expanduser()
        if not p.is_absolute():
            base = root if (root is not None and (root / "configs").is_dir()) else Path.cwd()
            p = base / p
        return p.resolve(), "config"
    return (Path.cwd() / "data").resolve(), "default"


def _resolve_scholar_home() -> tuple[Path, str]:
    env_val = os.environ.get("ALPHALAB_SCHOLAR_HOME")
    if env_val:
        p = Path(env_val).expanduser()
        if not p.is_absolute():
            p = Path.cwd() / p
        return p.resolve(), "env"
    return (Path.home() / "AlphaLab" / "scholar").resolve(), "default"


def _path_context() -> dict[str, Any]:
    cfg = _load_research_config_safe()
    data_root, data_source = _resolve_data_root(cfg)
    scholar_home, scholar_source = _resolve_scholar_home()
    asset_root, asset_source = resolve_asset_root()
    return {
        "config": cfg,
        "data_root": data_root,
        "data_root_source": data_source,
        "scholar_home": scholar_home,
        "scholar_home_source": scholar_source,
        "asset_root": asset_root,
        "asset_source": asset_source,
    }


# ---------------------------------------------------------------------------
# Static metadata: schemas, strategies, ETL modules, Scholar tables
# ---------------------------------------------------------------------------

SCHEMA_SUMMARIES: dict[str, dict[str, str]] = {
    "readme": {
        "title": "数据表结构与合规分层（Schemas）",
        "summary": "总览：A/B/C/D 合规分层定义、表结构文档索引与跨库通用约定。",
        "compliance_tier": "A / B / C / D（总览）",
    },
    "ashare_core": {
        "title": "A 股日频研究数据底座（DATA_ROOT）",
        "summary": "A 股行情、交易状态、估值/资金流/两融、北向、PIT 财务日频与参考表的真实表结构、主键与已知口径坑。",
        "compliance_tier": "D（Tushare / 商业授权，用户自备）",
    },
    "ashare_financials_csmar": {
        "title": "CSMAR A 股财务清洗库（ashare_financials）",
        "summary": "CSMAR 财务宽表清洗库：年度/季度/期初重述/字段字典基表与 DuckDB 视图结构。",
        "compliance_tier": "D（CSMAR 商业授权，用户自备）",
    },
    "china_futures": {
        "title": "中国期货全市场数据库（china_futures）",
        "summary": "单合约日线、主力连续、次主力与指数、品种维表的表结构、复权方式与停更/缺失等口径坑。",
        "compliance_tier": "D（商业期货数据，用户自备）",
    },
    "china_city_yearbook": {
        "title": "中国城市统计年鉴面板（china_city_yearbook）",
        "summary": "地级市原始面板与线性插值面板、城市维表、指标字典的表结构及年份口径跳变提示。",
        "compliance_tier": "D（城市统计年鉴，用户自备）",
    },
    "scholar_global_and_cn": {
        "title": "Scholar 学术元数据与中文宏观/事件表（scholar）",
        "summary": "arXiv/金融期刊/NBER/顶会/Europe PMC 等学术元数据表与 cn_macro、cn_events 事件表结构及已知数据质量问题。",
        "compliance_tier": "A / B / C（开放元数据与免费 API）",
    },
}

STRATEGY_DEFS: list[dict[str, Any]] = [
    {
        "name": "plan1b",
        "kind": "declarative_config",
        "summary": "声明式策略基线 Plan 1B：45% AL_PIT_QVal 股票核 + 35% 十年国债 ETF + 10% 黄金 ETF + 10% 商品 ETF 的等权多资产全天候配置。",
        "benchmark_highlights": [
            "配置示例：45% AL_PIT_QVal (Beta15+JT12+SW1_Cap_5+CVAR) + 35% 10Y 国债 ETF + 10% 黄金 ETF + 10% 商品 ETF",
            "基础声明式规格（R22/R28 尾部否决升级前的基线），仓库未附独立回测指标表",
        ],
        "config_candidates": ["configs/strategies/plan1b.toml"],
        "readme": None,
    },
    {
        "name": "plan1b_r22",
        "kind": "declarative_config",
        "summary": "声明式策略 Plan 1B-R22：在 QVal 股票核上加入商誉 10% 与 52 周飞刀 20% 尾部否决，是样例策略 02（R28 前身）的基础配置。",
        "benchmark_highlights": [
            "对应样例 02 家族（R22 → R28：R30 + hold_buf=30）",
            "R28 全期 2010–2026：CAGR 15.48%、Sharpe 0.752、MDD -37.8%",
            "R28 测试期 2023–2026：CAGR 24.69%、Sharpe 1.279、MDD -15.8%；10bp 滑点 + 真实税费",
        ],
        "config_candidates": ["configs/strategies/plan1b_r22.toml"],
        "readme": "examples/strategies/02_best_cagr_qval/README.md",
    },
    {
        "name": "01_best_sharpe_4leg_rp",
        "kind": "showcase_sample",
        "summary": "样例 01（Best Sharpe）：滚动 120 日 Risk Parity 四腿组合（A 股 QVal + CTA + 10Y 国债 + 黄金），以低回撤为目标。",
        "benchmark_highlights": [
            "全期 2014.01–2026.06：CAGR 7.62%、Sharpe 1.90、MDD -3.8%",
            "OOS 2022–2026.06：CAGR 8.03%、Sharpe 2.19、MDD -1.9%",
            "股票核 5bp 滑点 + 叠加层 20bp 单边 + Risk Parity 10bp 单边，每 20 日再平衡",
        ],
        "config_candidates": [],
        "readme": "examples/strategies/01_best_sharpe_4leg_rp/README.md",
    },
    {
        "name": "02_best_cagr_qval",
        "kind": "showcase_sample",
        "summary": "样例 02（Best CAGR）：A 股 QVal R28（R30 + hold_buf=30），5F 选股叠加商誉/飞刀/换手排雷，以纯股票因子增强为目标。",
        "benchmark_highlights": [
            "全期 2010–2026：CAGR 15.48%、Sharpe 0.752、MDD -37.8%",
            "测试期 2023–2026：CAGR 24.69%、Sharpe 1.279、MDD -15.8%",
            "5 相位 T+1 开盘、10bp 滑点 + 真实印花税/过户费；pit_violations=0，两融滞后 1 日",
        ],
        "config_candidates": [
            "examples/strategies/02_best_cagr_qval/plan1b_r22.toml",
            "configs/strategies/plan1b_r22.toml",
        ],
        "readme": "examples/strategies/02_best_cagr_qval/README.md",
    },
]

STRATEGY_DISCLAIMER = (
    "Historical backtest results only; they are not live performance, not investment advice, "
    "and may contain selection bias. Sample scripts need user-supplied licensed local data."
)

ETL_MODULES: list[dict[str, Any]] = [
    {
        "name": "ashare",
        "description": "A 股行情、参考表、交易状态、估值/资金流/两融、财务与北向数据清洗入库（Tushare，合规层 D）。",
        "compliance_tier": "D",
        "scripts": ["etl_qlib.py", "etl_extra.py", "etl_financial_and_hkhold.py"],
        "primary_env": ["ALPHALAB_CONFIG", "ALPHALAB_DATA_ROOT", "ALPHALAB_RESULTS_DIR"],
        "env_vars": [
            {"name": "ALPHALAB_CONFIG", "optional": True, "default": "configs/research.toml", "description": "研究配置路径（可配合 research.local.toml 覆盖本地路径）"},
            {"name": "ALPHALAB_DATA_ROOT", "optional": True, "default": "data", "description": "清洗输出根目录（market/ reference/ extra/ financial/ 等）"},
            {"name": "ALPHALAB_RESULTS_DIR", "optional": True, "default": "results", "description": "ETL 健康报告输出目录"},
        ],
        "commands": [
            "python etl/ashare/etl_qlib.py",
            "python etl/ashare/etl_extra.py",
            "python etl/ashare/etl_financial_and_hkhold.py",
            "python -m alphalab pit-build",
        ],
        "notes": "脚本 import alphalab，请先 pip install -e . 或设置 PYTHONPATH=src；两融字段在加载层自动滞后 1 个交易日，hk_hold 自 2024-08-19 起改为季度披露。",
    },
    {
        "name": "csmar_financials",
        "description": "CSMAR 财务宽表清洗 + 自动验收，输出 Parquet 与单文件 DuckDB（合规层 D）。",
        "compliance_tier": "D",
        "scripts": ["clean_pipeline.py", "verify_cleaned.py"],
        "primary_env": ["CSMAR_RAW_DIR", "CSMAR_OUT_DIR"],
        "env_vars": [
            {"name": "CSMAR_RAW_DIR", "optional": True, "default": "data/csmar_financials/raw", "description": "CSMAR 原始目录（只读；含 年度最终合并.csv、季度合并.csv、字段说明.txt 等）"},
            {"name": "CSMAR_OUT_DIR", "optional": True, "default": "data/ashare_financials", "description": "输出目录（annual_financials / quarterly_financials / field_dictionary 等）"},
        ],
        "commands": ["python etl/csmar_financials/clean_pipeline.py", "python etl/csmar_financials/verify_cleaned.py"],
        "notes": "原始文件需用户自行合法取得；仓库不含任何数据文件。",
    },
    {
        "name": "futures",
        "description": "中国期货全市场单合约日线清洗、主力复权与验收，输出 Parquet 与 DuckDB（合规层 D）。",
        "compliance_tier": "D",
        "scripts": ["clean_futures_pipeline.py", "verify_futures_cleaned.py"],
        "primary_env": ["FUTURES_RAW_DIR", "FUTURES_OUT_DIR"],
        "env_vars": [
            {"name": "FUTURES_RAW_DIR", "optional": True, "default": "data/china_futures/raw/dateData", "description": "原始 97 品种 CSV 目录（UTF-8-SIG，只读）"},
            {"name": "FUTURES_OUT_DIR", "optional": True, "default": "data/china_futures", "description": "输出目录（futures_contracts_daily / futures_main_continuous / variety_dim 等）"},
        ],
        "commands": ["python etl/futures/clean_futures_pipeline.py", "python etl/futures/verify_futures_cleaned.py"],
        "notes": "amount 在 2026-03 之后为空、无结算价等口径坑详见 schemas/china_futures.md。",
    },
    {
        "name": "city_yearbook",
        "description": "中国城市统计年鉴地级市面板清洗与线性插值 + 验收，输出 Parquet 与 DuckDB（合规层 D）。",
        "compliance_tier": "D",
        "scripts": ["clean_city_pipeline.py", "verify_city_cleaned.py"],
        "primary_env": ["CITY_YEARBOOK_RAW_DIR", "CITY_YEARBOOK_OUT_DIR"],
        "env_vars": [
            {"name": "CITY_YEARBOOK_RAW_DIR", "optional": True, "default": "data/china_city_yearbook/raw", "description": "原始目录（含 Excel 面板）"},
            {"name": "CITY_YEARBOOK_XLSX", "optional": True, "default": "<RAW_DIR>/中国城市数据面板数据（2000-2024年）.xlsx", "description": "可直接指定 Excel 文件路径"},
            {"name": "CITY_YEARBOOK_OUT_DIR", "optional": True, "default": "data/china_city_yearbook", "description": "输出目录（city_panel_raw / city_panel_linear / city_dim / indicator_dictionary 等）"},
            {"name": "CITY_YEARBOOK_WATERMARK", "optional": True, "default": "", "description": "可选：校验 Excel 末尾未命名列脏标注单元格文本"},
        ],
        "commands": ["python etl/city_yearbook/clean_city_pipeline.py", "python etl/city_yearbook/verify_city_cleaned.py"],
        "notes": "仅读取 原始数据 / 线性插值 两个 sheet，明确跳过 ARIMA填补(慎用)；需要 openpyxl（pip install -e \".[etl]\"）。",
    },
    {
        "name": "scholar",
        "description": "学术文献元数据（arXiv、金融顶刊、NBER/RePEc、HF Daily Papers、DBLP、Europe PMC）与中国宏观/事件抓取与离线测试（合规层 A/B/C）。",
        "compliance_tier": "A / B / C",
        "primary_env": ["ALPHALAB_SCHOLAR_HOME"],
        "scripts": [
            "scholar.py",
            "fetch_cross_bio_dblp.py",
            "fetch_osap.py",
            "fetch_kf_fred.py",
            "fetch_top_finance.py",
            "fetch_nber_repec.py",
            "fetch_hf_papers.py",
            "fetch_s2_citations.py",
            "fetch_cn_events.py",
            "fetch_cn_macro.py",
        ],
        "env_vars": [
            {"name": "ALPHALAB_SCHOLAR_HOME", "optional": True, "default": "~/AlphaLab/scholar", "description": "Scholar 数据根目录；表输出到 <home>/parquet/，search_scholar 读取此处"},
            {"name": "KAGGLE_USERNAME", "optional": True, "default": "", "description": "可选：导入 Kaggle arXiv 快照"},
            {"name": "KAGGLE_KEY", "optional": True, "default": "", "description": "可选：导入 Kaggle arXiv 快照"},
            {"name": "OPENALEX_API_KEY", "optional": True, "default": "", "description": "可选：OpenAlex cursor 翻页补抓 JPE 等"},
            {"name": "S2_API_KEY", "optional": True, "default": "", "description": "可选：Semantic Scholar 引用数富化"},
            {"name": "S2_PROXY", "optional": True, "default": "", "description": "可选：Semantic Scholar 代理"},
            {"name": "ALPHALAB_SCHOLAR_REFERENCE", "optional": True, "default": "", "description": "可选：cn_events 使用的 security.parquet 参考表路径"},
        ],
        "commands": [
            "python etl/scholar/scholar.py sync",
            "python etl/scholar/scholar.py search <query>",
            "python etl/scholar/fetch_top_finance.py",
            "python -m pytest etl/scholar/tests/test_scholar.py -v",
        ],
        "notes": "抓取脚本默认带超时/限速/断点续拉；输出位于 <scholar_home>/raw 与 <scholar_home>/parquet；遵守各来源条款，不批量再分发摘要。",
    },
]

SCHOLAR_TABLES: tuple[str, ...] = (
    "papers",
    "snapshot",
    "top_finance",
    "repec_finance",
    "nber_papers",
    "hf_daily_papers",
    "dblp_topconf",
    "europepmc_cross",
)

SCHOLAR_TABLE_NOTES: dict[str, str] = {
    "papers": "arXiv 增量同步论文（id, title, abstract, authors, categories, primary_cat, submitted, ...）",
    "snapshot": "Kaggle arXiv 元数据快照（与 papers 同构，体量大）",
    "top_finance": "顶级金融/经济期刊元数据 + 摘要（OpenAlex/Crossref，含 has_abstract）",
    "repec_finance": "RePEc/Crossref 期刊元数据（含 journal-issue 包装行与 top_finance DOI 重叠）",
    "nber_papers": "NBER 工作论文元数据（摘要截断到 300 字符）",
    "hf_daily_papers": "HuggingFace Daily Papers（summary 为摘要字段）",
    "dblp_topconf": "DBLP 顶会论文元数据（仅标题匹配，无摘要列）",
    "europepmc_cross": "Europe PMC 跨学科主题文献元数据与摘要",
}

DOC_RESOURCES: list[dict[str, str]] = [
    {
        "name": "gacha_engine",
        "uri": "alphalab://docs/gacha_engine",
        "title": "Gacha V2 引擎说明（防泄露与正式进化工厂）",
        "description": "Gacha V2 架构：字段可用性守卫、岛屿进化、D0–D3 指纹去重、三轨熔断、纯噪声安慰剂与 GenericGachaEngine。",
        "path": "docs/gacha_engine.md",
    },
    {
        "name": "architecture_v1",
        "uri": "alphalab://docs/architecture_v1",
        "title": "AlphaLab 总体架构方案 V1.0",
        "description": "总体架构与防自欺评估设计（已脱敏为占位符）。",
        "path": "docs/architecture_v1.md",
    },
    {
        "name": "mcp_setup",
        "uri": "alphalab://docs/mcp_setup",
        "title": "AlphaLab MCP 接入指南",
        "description": "Codex CLI / WorkBuddy / OpenCode / Cursor / Windsurf / Gemini CLI 等 Harness 的 MCP 接入、工具表与排错。",
        "path": "docs/mcp_setup.md",
    },
    {
        "name": "data_sources",
        "uri": "alphalab://docs/data_sources",
        "title": "常见数据源获取指南（小白一键直达）",
        "description": "免 Key / 免费注册 API Key / 商业授权数据源入口、官方链接、一键拉取脚本 etl/fetch_free_data.py、合规提醒与策略/MCP 能力对照。",
        "path": "docs/data_sources.md",
    },
]


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "system_status",
        "description": (
            "Inspect the AlphaLab runtime: repo version, asset root, data/scholar roots, dataset availability "
            "(market, market_status, extra, hk_hold, pit_daily, financial, reference, scholar_parquet), Python "
            "version, installed optional libraries and disk free space. Works with zero data."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_schemas",
        "description": (
            "List all bundled data schema documents (README, ashare_core, ashare_financials_csmar, china_futures, "
            "china_city_yearbook, scholar_global_and_cn) with title, summary and compliance tier. Works with zero data."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "read_schema",
        "description": (
            "Read the full Markdown content of a named schema document (with or without .md). "
            "Rejects unknown names and path traversal. Works with zero data."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Schema name, e.g. 'ashare_core' or 'ashare_core.md'."}
            },
            "required": ["name"],
        },
    },
    {
        "name": "list_strategies",
        "description": (
            "List declarative strategy configs (configs/strategies/*.toml) and showcase sample strategies "
            "(01_best_sharpe_4leg_rp, 02_best_cagr_qval) with short summaries and benchmark highlights. Works with zero data."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "read_strategy",
        "description": (
            "Read a strategy's TOML config and/or README Markdown (e.g. plan1b_r22, 01_best_sharpe_4leg_rp, "
            "02_best_cagr_qval). Rejects unknown names and path traversal. Works with zero data."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Strategy name, e.g. 'plan1b_r22'."}
            },
            "required": ["name"],
        },
    },
    {
        "name": "list_etl_scripts",
        "description": (
            "List ETL/cleaning modules under etl/ (ashare, csmar_financials, futures, city_yearbook, scholar), "
            "their scripts, environment variables, example commands and the etl/README.md reference."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "validate_expression",
        "description": (
            "Parse and validate an AlphaLab factor expression with the real anti-leakage AST engine "
            "(alphalab.expr.compile_expr + Gacha field availability audit). Returns referenced_fields, "
            "field_availability (PIT/lag caveats), lookback, warnings and errors such as rejected look-ahead "
            "(e.g. DELAY($close, -1)). Never executes arbitrary Python. Works with zero data."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Factor expression, e.g. 'TS_MEAN($close, 5)' or 'RANK(TS_ZSCORE($roe_dt, 60))'.",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "run_gacha_demo",
        "description": (
            "Run GenericGachaEngine on pure synthetic data (no real data, no API key) and return JSON: counts, "
            "top_elites (expr, score, island), best_confirmation (daily RankIC, Newey-West t, block-bootstrap p), "
            "placebo_results and breaker_status. Bounds are clamped: n_days 120-520, n_assets 20-80, "
            "n_noise_placebos 1-5."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "seed": {"type": "integer", "default": 20261223, "description": "Random seed."},
                "n_days": {"type": "integer", "default": 260, "minimum": 120, "maximum": 520, "description": "Synthetic trading days (clamped 120-520)."},
                "n_assets": {"type": "integer", "default": 40, "minimum": 20, "maximum": 80, "description": "Synthetic assets per cross-section (clamped 20-80)."},
                "n_noise_placebos": {"type": "integer", "default": 3, "minimum": 1, "maximum": 5, "description": "Pure-noise placebo trials (clamped 1-5)."},
            },
        },
    },
    {
        "name": "query_data",
        "description": (
            "Run a strictly read-only DuckDB SQL query against local AlphaLab data. Allows only SELECT / WITH / "
            "DESCRIBE / SHOW / SUMMARIZE / EXPLAIN single statements; rejects mutations, external URLs and any file "
            "path (read_parquet/read_csv/...) outside ALPHALAB_DATA_ROOT or ALPHALAB_SCHOLAR_HOME. max_rows clamped "
            "to 1-200. Returns a helpful guide when no local data exists yet."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "Read-only SQL query, e.g. \"SELECT * FROM read_parquet('<DATA_ROOT>/market/2024.parquet') LIMIT 5\"."},
                "max_rows": {"type": "integer", "default": 50, "minimum": 1, "maximum": 200, "description": "Maximum rows returned (clamped 1-200)."},
            },
            "required": ["sql"],
        },
    },
    {
        "name": "search_scholar",
        "description": (
            "Full-text search local Scholar parquet tables under ALPHALAB_SCHOLAR_HOME/parquet/ (papers, snapshot, "
            "top_finance, repec_finance, nber_papers, hf_daily_papers, dblp_topconf, europepmc_cross) using a "
            "parameterized DuckDB query. limit clamped to 1-50; has_abstract filters rows with abstracts. Returns "
            "fetch instructions when Scholar parquets are missing."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search terms (all terms must match title or abstract)."},
                "source": {
                    "type": "string",
                    "default": "all",
                    "description": "Table to search: 'all' or one of " + ", ".join(SCHOLAR_TABLES) + ".",
                },
                "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 50, "description": "Maximum results (clamped 1-50)."},
                "has_abstract": {"type": "boolean", "default": False, "description": "Only return records with a non-empty abstract."},
            },
            "required": ["query"],
        },
    },
]

TOOLS_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOL_DEFINITIONS}

PROMPT_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "alphalab_quickstart",
        "description": "Quickstart tour for an MCP harness: inspect system_status, list_schemas, run the zero-data Gacha demo and pick an ETL script.",
        "arguments": [],
    },
    {
        "name": "alphalab_design_factor",
        "description": "Guided factor ideation with validate_expression, AlphaLab anti-leakage rules and schema references.",
        "arguments": [
            {
                "name": "theme",
                "description": "Optional factor theme or hypothesis to explore (e.g. 'quality', 'momentum', 'northbound flow').",
                "required": False,
            }
        ],
    },
]
PROMPTS_BY_NAME: dict[str, dict[str, Any]] = {p["name"]: p for p in PROMPT_DEFINITIONS}


# ---------------------------------------------------------------------------
# Safe-name handling for schemas / strategies
# ---------------------------------------------------------------------------


def _normalize_doc_name(raw: Any, kind: str) -> str:
    if not isinstance(raw, str):
        raise ToolError(f"{kind} name must be a string.")
    s = raw.strip()
    if not s:
        raise ToolError(f"{kind} name must be a non-empty string.")
    low = s.lower()
    for suffix in (".md", ".toml"):
        if low.endswith(suffix):
            s = s[: -len(suffix)]
            low = s.lower()
            break
    if not re.fullmatch(r"[A-Za-z0-9_]+", s):
        raise ToolError(
            f"Invalid {kind} name {raw!r}: only letters, digits and underscores are allowed "
            "(path separators, '..' and extensions other than .md/.toml are rejected)."
        )
    return s


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def _count_files(directory: Path) -> int:
    try:
        if not directory.is_dir():
            return 0
        return sum(1 for p in directory.iterdir() if p.is_file() and not p.name.startswith("."))
    except OSError:
        return 0


def _first_heading(markdown_text: str | None) -> str | None:
    if not markdown_text:
        return None
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return None


def _discover_schema_files() -> dict[str, Path]:
    """Return {lowercase_stem: path} for every ``*.md`` under ``schemas/``."""
    root, _ = resolve_asset_root()
    if root is None:
        return {}
    schemas_dir = root / "schemas"
    out: dict[str, Path] = {}
    try:
        if not schemas_dir.is_dir():
            return {}
        for p in sorted(schemas_dir.glob("*.md"), key=lambda q: (q.stem.lower() != "readme", q.stem.lower())):
            if p.is_file() and re.fullmatch(r"[A-Za-z0-9_]+", p.stem):
                out[p.stem.lower()] = p
    except OSError:
        return {}
    return out


def _schema_entries() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for stem_low, path in _discover_schema_files().items():
        meta = SCHEMA_SUMMARIES.get(stem_low, {})
        name = path.stem
        text = None
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
        title = _first_heading(text) or meta.get("title") or name
        entries.append(
            {
                "name": name,
                "title": title,
                "summary": meta.get("summary") or f"Schema document {path.name}.",
                "compliance_tier": meta.get("compliance_tier") or "See document",
                "uri": f"alphalab://schemas/{name}",
                "file": f"schemas/{path.name}",
            }
        )
    return entries


def _tool_system_status(args: dict[str, Any]) -> tuple[str, bool]:
    ctx = _path_context()
    data_root: Path = ctx["data_root"]
    scholar_home: Path = ctx["scholar_home"]
    asset_root: Path | None = ctx["asset_root"]

    data_exists = data_root.exists()
    scholar_dir = scholar_home / "parquet"
    available_scholar = [name for name in SCHOLAR_TABLES if (scholar_dir / f"{name}.parquet").is_file()]

    def dir_info(path: Path) -> dict[str, Any]:
        count = _count_files(path)
        return {"path": str(path), "available": count > 0, "files": count}

    extra_dir = data_root / "extra"
    hk_hold_files = 0
    try:
        if extra_dir.is_dir():
            hk_hold_files = sum(
                1 for p in extra_dir.iterdir() if p.is_file() and p.name.lower().startswith("hk_hold")
            )
    except OSError:
        hk_hold_files = 0

    details: dict[str, Any] = {
        "market": dir_info(data_root / "market"),
        "market_status": dir_info(data_root / "reference" / "market_status"),
        "extra": dir_info(extra_dir),
        "hk_hold": {
            "path": str(extra_dir / "hk_hold.parquet"),
            "available": hk_hold_files > 0,
            "files": hk_hold_files,
        },
        "pit_daily": dir_info(data_root / "pit_daily"),
        "financial": dir_info(data_root / "financial"),
        "reference": dir_info(data_root / "reference"),
        "scholar_parquet": {
            "path": str(scholar_dir),
            "available": len(available_scholar) > 0,
            "files": len(available_scholar),
            "tables": available_scholar,
        },
    }
    datasets = {name: bool(info["available"]) for name, info in details.items()}

    libs: dict[str, str | None] = {}
    for lib in ("numpy", "polars", "duckdb", "numba", "pyarrow", "pandas"):
        ver: str | None = None
        try:
            ver = importlib.metadata.version(lib)
        except Exception:
            ver = None
        libs[lib] = ver

    disk_free_gb: float | None = None
    if data_exists:
        try:
            probe = data_root
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            disk_free_gb = round(shutil.disk_usage(probe).free / (1024**3), 2)
        except OSError:
            disk_free_gb = None

    schemas = _schema_entries()
    payload: dict[str, Any] = {
        "server": {"name": SERVER_NAME, "version": server_version(), "protocol_fallback": FALLBACK_PROTOCOL_VERSION},
        "repo_version": server_version(),
        "asset_root": str(asset_root) if asset_root is not None else None,
        "asset_source": ctx["asset_source"],
        "asset_root_exists": bool(asset_root is not None and asset_root.exists()),
        "data_root": str(data_root),
        "data_root_source": ctx["data_root_source"],
        "data_root_exists": data_exists,
        "scholar_home": str(scholar_home),
        "scholar_home_source": ctx["scholar_home_source"],
        "scholar_home_exists": scholar_home.exists(),
        "scholar_parquet_dir": str(scholar_dir),
        "scholar_tables_available": available_scholar,
        "datasets": datasets,
        "dataset_details": details,
        "python_version": platform.python_version(),
        "platform": platform.system().lower(),
        "optional_libs": libs,
        "disk_free_gb": disk_free_gb,
        "schemas_available": [s["name"] for s in schemas],
        "data_sources_guide": "alphalab://docs/data_sources",
        "zero_data_tools_ready": True,
        "note": (
            "All zero-data tools work without local data. Set ALPHALAB_DATA_ROOT and/or ALPHALAB_SCHOLAR_HOME "
            "to enable query_data / search_scholar on your own licensed local data. See "
            "alphalab://docs/data_sources (or run python etl/fetch_free_data.py --list) for free one-click data sources."
        ),
    }
    return _ok_json(payload)


def _tool_list_schemas(args: dict[str, Any]) -> tuple[str, bool]:
    entries = _schema_entries()
    if not entries:
        return _err_text(
            "No schema documents found. The asset root is unavailable; set ALPHALAB_REPO_ROOT to a repo checkout "
            "or install the wheel with bundled assets."
        )
    root, source = resolve_asset_root()
    return _ok_json(
        {
            "schemas": entries,
            "count": len(entries),
            "asset_root": str(root),
            "asset_source": source,
            "hint": "Call read_schema with a schema name (with or without .md); resources are also available at alphalab://schemas/<name>.",
        }
    )


def _tool_read_schema(args: dict[str, Any]) -> tuple[str, bool]:
    try:
        name = _normalize_doc_name(args.get("name"), "schema")
    except ToolError as exc:
        return _err_text(str(exc))
    files = _discover_schema_files()
    if not files:
        return _err_text(
            "No schema documents found. Set ALPHALAB_REPO_ROOT to a repo checkout or install the wheel with bundled assets."
        )
    path = files.get(name.lower())
    if path is None:
        return _err_text(f"Unknown schema {name!r}. Valid schema names: {', '.join(sorted(p.stem for p in files.values()))}.")
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return _err_text(f"Failed to read schema {name!r}: {exc}")
    return _ok_text(text)


def _discover_config_files() -> dict[str, Path]:
    """Return {lowercase_stem: path} for declarative strategy TOMLs in configs/strategies/."""
    root, _ = resolve_asset_root()
    if root is None:
        return {}
    d = root / "configs" / "strategies"
    out: dict[str, Path] = {}
    try:
        if not d.is_dir():
            return {}
        for p in sorted(d.glob("*.toml")):
            if p.is_file() and re.fullmatch(r"[A-Za-z0-9_]+", p.stem):
                out[p.stem.lower()] = p
    except OSError:
        return {}
    return out


def _first_existing_asset(rel_paths: list[str]) -> tuple[Path | None, str | None]:
    for rel in rel_paths:
        p = _resolve_asset(rel)
        if p is not None:
            return p, rel
    return None, None


def _strategy_entries() -> list[dict[str, Any]]:
    config_files = _discover_config_files()
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for definition in STRATEGY_DEFS:
        name = definition["name"]
        seen.add(name.lower())
        cfg_path, cfg_rel = _first_existing_asset(definition["config_candidates"])
        if cfg_path is None and name.lower() in config_files:
            cfg_path, cfg_rel = config_files[name.lower()], f"configs/strategies/{config_files[name.lower()].name}"
        readme_rel = definition.get("readme")
        readme_path = _resolve_asset(readme_rel) if readme_rel else None
        entries.append(
            {
                "name": name,
                "kind": definition["kind"],
                "summary": definition["summary"],
                "benchmark_highlights": list(definition["benchmark_highlights"]),
                "has_config": cfg_path is not None,
                "has_readme": readme_path is not None,
                "config_path": cfg_rel,
                "readme_path": readme_rel if readme_path is not None else None,
                "uri": f"alphalab://strategies/{name}",
                "disclaimer": STRATEGY_DISCLAIMER,
            }
        )
    # Dynamically include any extra declarative configs not covered by the static registry.
    for stem_low, path in config_files.items():
        if stem_low in seen:
            continue
        name = path.stem
        summary = f"Declarative strategy config {path.name}."
        try:
            import tomllib

            spec = tomllib.loads(path.read_text(encoding="utf-8", errors="replace"))
            desc = spec.get("description")
            if isinstance(desc, str) and desc.strip():
                summary = desc.strip()
        except Exception:
            pass
        entries.append(
            {
                "name": name,
                "kind": "declarative_config",
                "summary": summary,
                "benchmark_highlights": [],
                "has_config": True,
                "has_readme": False,
                "config_path": f"configs/strategies/{path.name}",
                "readme_path": None,
                "uri": f"alphalab://strategies/{name}",
                "disclaimer": STRATEGY_DISCLAIMER,
            }
        )
    return entries


def _tool_list_strategies(args: dict[str, Any]) -> tuple[str, bool]:
    entries = _strategy_entries()
    if not entries or not any(e["has_config"] or e["has_readme"] for e in entries):
        return _err_text(
            "No strategy assets found. Set ALPHALAB_REPO_ROOT to a repo checkout or install the wheel with bundled assets."
        )
    declarative = [e["name"] for e in entries if e["has_config"] and e["kind"] == "declarative_config"]
    showcase = [e["name"] for e in entries if e["kind"] == "showcase_sample"]
    return _ok_json(
        {
            "strategies": entries,
            "declarative_configs": declarative,
            "showcase_samples": showcase,
            "count": len(entries),
            "disclaimer": STRATEGY_DISCLAIMER,
            "hint": "Call read_strategy with a strategy name for its TOML config and/or README; resources live at alphalab://strategies/<name>.",
        }
    )


def _build_strategy_markdown(name: str) -> str:
    entry = next((e for e in _strategy_entries() if e["name"].lower() == name.lower()), None)
    if entry is None:
        valid = ", ".join(e["name"] for e in _strategy_entries())
        raise ToolError(f"Unknown strategy {name!r}. Valid strategy names: {valid}.")
    parts: list[str] = [f"# Strategy: {entry['name']}", ""]
    parts.append(f"- Kind: {entry['kind']}")
    parts.append(f"- Summary: {entry['summary']}")
    if entry.get("config_path"):
        parts.append(f"- Config: {entry['config_path']}")
    if entry.get("readme_path"):
        parts.append(f"- README: {entry['readme_path']}")
    parts.append("")
    if entry.get("benchmark_highlights"):
        parts.append("## Benchmark highlights")
        parts.append("")
        parts.extend(f"- {h}" for h in entry["benchmark_highlights"])
        parts.append("")
    config_text: str | None = None
    if entry.get("config_path"):
        config_text = _read_asset_text(entry["config_path"])
    readme_text: str | None = None
    if entry.get("readme_path"):
        readme_text = _read_asset_text(entry["readme_path"])
    if config_text:
        parts.extend(["## TOML Config", "", "```toml", config_text.strip(), "```", ""])
    if readme_text:
        parts.extend(["## README", "", readme_text.strip(), ""])
    if not config_text and not readme_text:
        raise ToolError(f"Strategy {name!r} has no readable config or README in the current asset root.")
    parts.extend(["---", f"_Disclaimer: {STRATEGY_DISCLAIMER}_", ""])
    return "\n".join(parts)


def _tool_read_strategy(args: dict[str, Any]) -> tuple[str, bool]:
    try:
        name = _normalize_doc_name(args.get("name"), "strategy")
        return _ok_text(_build_strategy_markdown(name))
    except ToolError as exc:
        return _err_text(str(exc))


def _tool_list_etl_scripts(args: dict[str, Any]) -> tuple[str, bool]:
    root, source = resolve_asset_root()
    modules: list[dict[str, Any]] = []
    for mod in ETL_MODULES:
        present: list[str] = []
        if root is not None:
            mod_dir = root / "etl" / mod["name"]
            try:
                if mod_dir.is_dir():
                    names = {p.name for p in mod_dir.iterdir() if p.is_file()}
                    present = [s for s in mod["scripts"] if s in names]
            except OSError:
                present = []
        modules.append(
            {
                "name": mod["name"],
                "description": mod["description"],
                "compliance_tier": mod["compliance_tier"],
                "scripts": list(mod["scripts"]),
                "script_count": len(mod["scripts"]),
                "required_env": list(mod["primary_env"]),
                "strictly_required_env": [],
                "env_vars": [dict(v) for v in mod["env_vars"]],
                "commands": list(mod["commands"]),
                "notes": mod["notes"],
                "files_present_in_asset_root": present,
            }
        )
    readme_rel = "etl/README.md"
    readme_text = _read_asset_text(readme_rel)
    return _ok_json(
        {
            "modules": modules,
            "module_names": [m["name"] for m in modules],
            "count": len(modules),
            "total_scripts": sum(m["script_count"] for m in modules),
            "etl_readme": readme_rel,
            "etl_readme_available": readme_text is not None,
            "etl_readme_excerpt": (readme_text[:600] if readme_text else None),
            "asset_root": str(root) if root is not None else None,
            "asset_source": source,
            "env_policy": (
                "Every env var has a default (strictly_required_env is empty). Each module's required_env lists the "
                "primary variables you normally set to point at your own licensed inputs/outputs; optional extras "
                "(API keys, watermarks, alternate paths) are marked optional=true in env_vars. You can also use "
                "configs/research.local.toml instead of env vars for the ashare module. Raw data is never bundled "
                "in the repository or wheel."
            ),
            "note": "Run ETL scripts from the repo checkout; wheel installs bundle only etl/README.md as reference.",
        }
    )


def _tool_validate_expression(args: dict[str, Any]) -> tuple[str, bool]:
    expression = _as_str(args, "expression")
    try:
        from alphalab.expr import ALLOWED_FIELDS, ExprError, compile_expr
        from alphalab.gacha.availability import FIELD_AVAILABILITY, audit_expression_fields
    except Exception as exc:  # pragma: no cover - core deps are always installed
        return _err_text(f"AlphaLab expression engine unavailable: {type(exc).__name__}: {exc}")

    field_pattern = re.compile(r"\$[A-Za-z_][A-Za-z0-9_]*")
    raw_fields = sorted(set(field_pattern.findall(expression)))

    def availability_map(fields: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields:
            meta = FIELD_AVAILABILITY.get(f)
            if meta is None:
                continue
            out[f] = {
                "source": meta.source,
                "availability": meta.availability,
                "auto_lag": meta.auto_lag,
                "regime_change_date": meta.regime_change_date,
                "live_daily_eligible": meta.live_daily_eligible,
                "pit_strict": meta.pit_strict,
                "notes": meta.notes,
            }
        return out

    cleaned = expression.strip()
    if not cleaned:
        return _ok_json(
            {
                "expression": expression,
                "valid": False,
                "referenced_fields": [],
                "field_availability": {},
                "errors": [{"status": "parse_error", "error_type": "ExprSyntaxError", "message": "Empty expression"}],
            }
        )

    try:
        compiled = compile_expr(cleaned)
    except ExprError as exc:
        status = getattr(exc, "status", "parse_error")
        referenced = [f for f in raw_fields if f in ALLOWED_FIELDS]
        errors = [{"status": status, "error_type": type(exc).__name__, "message": str(exc)}]
        suggestions: list[str] = []
        if status == "rejected_lookahead":
            if "DELAY" in cleaned.upper():
                suggestions.append("DELAY(x, k) requires a non-negative integer lag k (k >= 0); negative lags are look-ahead.")
            else:
                suggestions.append("All rolling windows / lags must be positive integers; full-sample parameters (e.g. PERCENTILE without a rolling window) are rejected as look-ahead.")
        elif status == "unsupported_field":
            suggestions.append("Use only whitelisted $fields from AlphaLab's schema (e.g. $open, $high, $low, $close, $vwap, $volume, $amount, $return, plus V2 valuation/PIT fields).")
        elif status == "unsupported_op":
            suggestions.append("Use only whitelisted operators such as TS_MEAN, TS_ZSCORE, TS_RANK, DELAY, DELTA, RANK, ZSCORE, TS_CORR; Python builtins and attribute access are not allowed.")
        elif status == "semantic_ambiguous":
            suggestions.append("Window/lag arguments must be integer constants, not expressions or fields.")
        return _ok_json(
            {
                "expression": expression,
                "valid": False,
                "referenced_fields": referenced,
                "field_availability": availability_map(referenced),
                "errors": errors,
                "suggestions": suggestions,
                "note": "Expression was parsed only by the restricted AST engine; nothing was executed.",
            }
        )
    except Exception as exc:
        return _err_text(f"Unexpected validation failure: {type(exc).__name__}: {exc}")

    fields = sorted(compiled.fields_used)
    fmap = availability_map(fields)
    audit_ok, audit_status, audit_msg = audit_expression_fields(set(compiled.fields_used))
    warnings: list[str] = []
    if compiled.price_level_warning:
        warnings.append(
            "price_level_warning: a cross-sectional operator wraps a raw price level; prefer returns/ratios or time-series normalization (e.g. TS_ZSCORE / TS_RANK / DELTA)."
        )
    for f in fields:
        meta = FIELD_AVAILABILITY.get(f)
        if meta is None:
            continue
        if meta.auto_lag > 0:
            warnings.append(
                f"{f}: loader auto-lags this field by {meta.auto_lag} trading day(s) ({meta.availability}); do not stack an extra DELAY for availability."
            )
        if not meta.live_daily_eligible:
            warnings.append(
                f"{f}: not eligible for live daily candidates (regime change {meta.regime_change_date}); {meta.notes}"
            )
    payload = {
        "expression": compiled.raw,
        "valid": True,
        "referenced_fields": fields,
        "field_availability": fmap,
        "ops": sorted(compiled.ops_used),
        "lookback_days": int(compiled.lookback),
        "price_level_warning": bool(compiled.price_level_warning),
        "live_eligible": bool(audit_ok),
        "audit_status": audit_status,
        "audit_message": audit_msg,
        "errors": [],
        "warnings": warnings,
        "note": "Validated by the restricted AST engine (parse/lookback/anti-leakage checks only); nothing was executed. Use query_data / run_gacha_demo for actual evaluation.",
    }
    return _ok_json(payload)


def _build_synthetic_panel(seed: int, n_days: int, n_assets: int) -> tuple[Any, Any]:
    """Build a (T, N) synthetic panel with one planted signal plus a pure-noise field."""
    import numpy as np

    from alphalab.panel import GenericPanel

    rng = np.random.default_rng(seed)
    T, N = int(n_days), int(n_assets)
    dates = np.datetime64("2025-01-02") + np.arange(T, dtype="timedelta64[D]")
    entities = np.array([f"SYN_{i:02d}" for i in range(N)])

    rho = 0.85
    eps = rng.standard_normal((T, N))
    latent = np.empty((T, N), dtype=np.float64)
    latent[0] = eps[0]
    for t in range(1, T):
        latent[t] = rho * latent[t - 1] + np.sqrt(1.0 - rho * rho) * eps[t]
    std = latent.std(axis=1, keepdims=True)
    latent = np.where(std > 1e-12, (latent - latent.mean(axis=1, keepdims=True)) / np.where(std > 1e-12, std, 1.0), 0.0)

    signal = (latent + 0.35 * rng.standard_normal((T, N))).astype(np.float32)
    noise = rng.standard_normal((T, N)).astype(np.float32)
    fwd_ret = (0.018 * latent + 0.012 * rng.standard_normal((T, N))).astype(np.float64)

    panel = GenericPanel(
        time_index=dates,
        entities=entities,
        fields={"signal": signal, "noise": noise},
        meta={
            "domain": "synthetic_cross_section",
            "field_descriptions": {
                "$signal": "Noisy daily observation of latent asset quality (planted signal)",
                "$noise": "Pure i.i.d. noise negative-control field",
            },
        },
    )
    return panel, fwd_ret


def _tool_run_gacha_demo(args: dict[str, Any]) -> tuple[str, bool]:
    t0 = time.perf_counter()
    seed_raw, seed_clamped = _as_int(args, "seed", 20261223, 0, 2**31 - 1)
    n_days, days_clamped = _as_int(args, "n_days", 260, 120, 520)
    n_assets, assets_clamped = _as_int(args, "n_assets", 40, 20, 80)
    n_placebos, placebos_clamped = _as_int(args, "n_noise_placebos", 3, 1, 5)

    try:
        import numpy as np

        from alphalab.evaluate import daily_ic_series
        from alphalab.evaluators import CrossSectionEvaluator
        from alphalab.gacha import GenericGachaEngine
        from alphalab.gacha.config import GachaConfig
        from alphalab.gacha.statistics import (
            PURE_NOISE_PLACEBO_KINDS,
            PlaceboCircuitBreaker,
            block_bootstrap_pvalue,
            newey_west_t_continuous,
        )
        from alphalab.gacha.templates import ParamTemplate, PlaceboFactory
    except Exception as exc:
        return _err_text(f"Gacha demo dependencies unavailable: {type(exc).__name__}: {exc}")

    try:
        panel, fwd_ret = _build_synthetic_panel(seed_raw, n_days, n_assets)
        T, N = panel.shape
        min_ic_stocks = max(8, min(30, int(N * 0.75)))

        evaluator = CrossSectionEvaluator(
            targets={"fwd_ret": fwd_ret[-1]},
            primary_target="fwd_ret",
            train_mask=np.ones(N, dtype=bool),
            min_coverage=0.90,
            min_abs_rank_ic=0.30,
            min_samples=max(10, min(24, N)),
        )
        templates = [
            ParamTemplate(
                "TS_MEAN($signal, {W1})",
                {"W1": [5, 10, 20, 60]},
                island="trend",
                track="alpha",
                hypothesis="Persistent quality observed through a noisy daily signal",
            ),
            ParamTemplate(
                "RANK($signal) - RANK($noise)",
                {},
                island="cross",
                track="alpha",
                hypothesis="Cross-sectional rank spread between planted signal and noise",
            ),
            ParamTemplate(
                "TS_ZSCORE($signal, {W1})",
                {"W1": [10, 20]},
                island="stability",
                track="alpha",
                hypothesis="Time-series normalization of the planted signal",
            ),
            ParamTemplate(
                "TS_MEAN($noise, {W1})",
                {"W1": [10, 20]},
                island="noise",
                track="alpha",
                hypothesis="Pure-noise negative control (should be rejected)",
            ),
            ParamTemplate(
                "TS_STD($noise, {W1})",
                {"W1": [10, 20]},
                island="noise",
                track="alpha",
                hypothesis="Pure-noise volatility negative control (should be rejected)",
            ),
            ParamTemplate(
                "DELAY($signal, -1)",
                {},
                island="noise",
                track="alpha",
                hypothesis="Look-ahead negative control (must be rejected at L0)",
            ),
        ]
        engine = GenericGachaEngine(
            panel=panel,
            evaluator=evaluator,
            islands=("trend", "cross", "stability", "noise"),
            tracks=("alpha",),
            horizon_buckets=("short", "mid", "long"),
            t=-1,
            dedup_mask=np.ones(N, dtype=bool),
            max_per_cell=2,
            max_d2_cosine=0.95,
        )
        res = engine.run_templates(templates, name_prefix="demo")
        elites = sorted(res.elites, key=lambda e: e.get("score", float("-inf")), reverse=True)
        top_elites = [
            {
                "expr": e.get("expr"),
                "score": _round_or_none(e.get("score"), 4),
                "island": e.get("island"),
                "horizon_bucket": e.get("horizon_bucket"),
                "lookback": e.get("lookback"),
                "primary_metric": _round_or_none(e.get("primary_metric"), 4),
                "trial_id": e.get("trial_id"),
            }
            for e in elites[:5]
        ]

        best_confirmation: dict[str, Any] | None = None
        if elites:
            best_expr = elites[0]["expr"]
            factor_full = panel.evaluate(best_expr).astype(np.float64)
            all_mask = np.ones((T, N), dtype=bool)
            _, rank_ic_true, _ = daily_ic_series(factor_full, fwd_ret, all_mask, min_stocks=min_ic_stocks)
            ric_true = rank_ic_true[np.isfinite(rank_ic_true)]
            if len(ric_true) > 0:
                mean_true = float(np.mean(ric_true))
                std_true = float(np.std(ric_true))
                nwt_true, p_nwt_true = newey_west_t_continuous(ric_true, lags=20)
                boot_p_true = block_bootstrap_pvalue(ric_true, block_len=20, n_boot=500, seed=42)
            else:
                mean_true = float("nan")
                std_true = float("nan")
                nwt_true, p_nwt_true, boot_p_true = 0.0, 1.0, 1.0
            best_confirmation = {
                "expr": best_expr,
                "daily_rank_ic_mean": _round_or_none(mean_true, 4),
                "daily_rank_ic_std": _round_or_none(std_true, 4),
                "nw_t": _round_or_none(nwt_true, 4),
                "nw_p": _round_or_none(p_nwt_true, 6),
                "bootstrap_p": _round_or_none(boot_p_true, 4),
                "nw_lags": 20,
                "bootstrap_block_len": 20,
                "bootstrap_n_boot": 500,
                "days": int(len(ric_true)),
                "method": "daily RankIC; Newey-West HAC t (lag=20); moving-block bootstrap p (block=20)",
            }

        rng = np.random.default_rng(7)
        ind_codes = np.arange(N, dtype=np.int32) % 5
        pool_mask = np.ones((T, N), dtype=bool)
        s_idx, e_idx = 20, T
        gcfg = GachaConfig()
        breaker = PlaceboCircuitBreaker(gcfg)
        n_kinds = len(PURE_NOISE_PLACEBO_KINDS)
        placebo_results: list[dict[str, Any]] = []
        for i in range(n_placebos):
            kind = PURE_NOISE_PLACEBO_KINDS[i % n_kinds]
            placebo_sig = PlaceboFactory.make_pure_noise_signal(
                kind, fwd_ret, pool_mask, ind_codes, s_idx, e_idx, rng=rng
            )
            _, rank_ic_pl, _ = daily_ic_series(placebo_sig, fwd_ret, pool_mask, min_stocks=min_ic_stocks)
            rp = rank_ic_pl[np.isfinite(rank_ic_pl)]
            mean_p = float(np.mean(rp)) if len(rp) else float("nan")
            t_p, p_p = newey_west_t_continuous(rp, lags=20) if len(rp) else (0.0, 1.0)
            passed_l2 = bool(abs(t_p) >= 2.0)
            breaker.record(kind, passed_l2)
            placebo_results.append(
                {
                    "kind": kind,
                    "daily_rank_ic_mean": _round_or_none(mean_p, 4),
                    "nw_t": _round_or_none(t_p, 4),
                    "nw_p": _round_or_none(p_p, 6),
                    "passed_l2": passed_l2,
                }
            )
        breaker_status = breaker.maybe_tighten(gcfg)

        elapsed = round(time.perf_counter() - t0, 3)
        payload: dict[str, Any] = {
            "elapsed_sec": elapsed,
            "templates": int(res.n_templates),
            "expanded": int(res.n_expanded),
            "evaluated": int(res.n_evaluated),
            "passed": int(res.n_passed),
            "elites": int(res.n_elites),
            "top_elites": top_elites,
            "best_confirmation": best_confirmation,
            "placebo_results": placebo_results,
            "breaker_status": breaker_status,
            "dedup": {"d0": int(res.n_dedup_d0), "d1": int(res.n_dedup_d1), "d2": int(res.n_dedup_d2), "errors_or_rejects": int(res.n_errors)},
            "coverage": res.coverage,
            "params": {
                "seed": seed_raw,
                "n_days": n_days,
                "n_assets": n_assets,
                "n_noise_placebos": n_placebos,
                "clamped": {
                    "seed": seed_clamped,
                    "n_days": days_clamped,
                    "n_assets": assets_clamped,
                    "n_noise_placebos": placebos_clamped,
                },
            },
            "bounds": {"n_days": [120, 520], "n_assets": [20, 80], "n_noise_placebos": [1, 5]},
            "data": "synthetic only (no real market data, no network, no API key)",
            "disclaimer": "Synthetic demo for testing and education only; not investment advice.",
        }
        if not elites:
            payload["note"] = "No elite passed the synthetic evaluator thresholds for this seed/size; try a larger seed/n_assets or report this."
        return _ok_json(payload)
    except Exception as exc:
        _log(f"run_gacha_demo failed: {exc!r}\n{traceback.format_exc()}")
        return _err_text(f"run_gacha_demo failed: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Read-only SQL guard for query_data
# ---------------------------------------------------------------------------

_READ_ONLY_START_KEYWORDS = frozenset({"SELECT", "WITH", "DESCRIBE", "SHOW", "SUMMARIZE", "EXPLAIN"})

_FORBIDDEN_SQL_KEYWORDS: tuple[str, ...] = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "COPY",
    "ATTACH",
    "DETACH",
    "EXPORT",
    "IMPORT",
    "PRAGMA",
    "INSTALL",
    "LOAD",
    "SET",
    "RESET",
    "CALL",
    "TRUNCATE",
    "MERGE",
    "VACUUM",
    "CHECKPOINT",
    "GRANT",
    "REVOKE",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
    "TRANSACTION",
    "PREPARE",
    "EXECUTE",
    "DEALLOCATE",
)

_FILE_READ_FUNCTIONS: tuple[str, ...] = (
    "read_parquet",
    "parquet_scan",
    "parquet_metadata",
    "parquet_schema",
    "parquet_file_metadata",
    "read_csv",
    "read_csv_auto",
    "read_single_csv_file",
    "csv_scan",
    "sniff_csv",
    "read_json",
    "read_json_auto",
    "read_json_objects",
    "read_json_objects_auto",
    "read_single_json_file",
    "read_ndjson",
    "read_ndjson_auto",
    "read_ndjson_objects",
    "json_scan",
    "read_text",
    "read_blob",
    "read_duckdb",
    "read_xlsx",
    "st_read",
    "glob",
)

#: Functions that can execute or rewrite SQL dynamically / mutate the database file state.
_FORBIDDEN_SQL_FUNCTIONS: tuple[str, ...] = (
    "query",
    "query_table",
    "copy_database",
    "import_database",
)

_URL_SCHEMES: tuple[str, ...] = (
    "http://",
    "https://",
    "s3://",
    "gcs://",
    "gs://",
    "az://",
    "azure://",
    "hf://",
    "file://",
    "ftp://",
    "ssh://",
    "jdbc:",
)

_PATH_EXTENSIONS_RE = re.compile(
    r"\.(parquet|csv|tsv|json|ndjson|jsonl|txt|xlsx|xls|db|duckdb|sqlite|sqlite3|gz|zst|zip|tar|dat|bin|b3|db3)$",
    re.IGNORECASE,
)


def _scan_sql(sql: str) -> tuple[str, list[tuple[int, int, str, str]]]:
    """Return (code_with_strings_and_comments_blanked, quoted_literals).

    ``code`` keeps the same length as ``sql`` so literal offsets remain valid.
    Single-quoted strings and double-quoted identifiers are replaced by spaces;
    both single- and double-quoted tokens are returned in ``literals`` as
    ``(start, end, quote, value)``.
    """
    out = list(sql)
    literals: list[tuple[int, int, str, str]] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            j = sql.find("\n", i)
            if j == -1:
                j = n
            for k in range(i, j):
                out[k] = " "
            i = j
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if sql.startswith("/*", j):
                    depth += 1
                    j += 2
                elif sql.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            for k in range(i, min(j, n)):
                out[k] = " "
            i = j
        elif ch in ("'", '"'):
            quote = ch
            j = i + 1
            buf: list[str] = []
            closed = False
            while j < n:
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:
                        buf.append(quote)
                        j += 2
                        continue
                    j += 1
                    closed = True
                    break
                buf.append(sql[j])
                j += 1
            for k in range(i, min(j, n)):
                out[k] = " "
            if closed:
                literals.append((i, j, quote, "".join(buf)))
            i = j
        else:
            i += 1
    return "".join(out), literals


def _call_spans(code: str, func_names: tuple[str, ...]) -> list[tuple[int, int, str]]:
    pattern = re.compile(r"\b(" + "|".join(re.escape(f) for f in func_names) + r")\s*\(", re.IGNORECASE)
    spans: list[tuple[int, int, str]] = []
    for match in pattern.finditer(code):
        start = match.end() - 1
        depth = 0
        j = start
        end = len(code)
        while j < len(code):
            if code[j] == "(":
                depth += 1
            elif code[j] == ")":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
            j += 1
        spans.append((match.start(), end, match.group(1).lower()))
    return spans


def _looks_like_path_literal(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    if "://" in text:
        return True
    if text.startswith(("/", "\\", "~")) or re.match(r"^[A-Za-z]:", text):
        return True
    if text.startswith("./") or text.startswith(".\\") or text.startswith("../") or text.startswith("..\\"):
        return True
    if "/" in text or "\\" in text:
        return True
    if ".." in re.split(r"[\\/]", text):
        return True
    if any(ch in text for ch in "*?[]") and _PATH_EXTENSIONS_RE.search(text):
        return True
    if _PATH_EXTENSIONS_RE.search(text):
        return True
    return False


def _validate_sql_path_literal(value: str, roots: list[Path]) -> tuple[bool, str]:
    raw = value.strip()
    if not raw:
        return False, "empty file path"
    if "\x00" in raw:
        return False, "file path contains a NUL byte"
    if "://" in raw:
        return False, "external URLs / URI schemes are not allowed"
    if raw.startswith("~"):
        return False, "home-relative ('~') paths are not allowed"
    try:
        candidate = Path(raw)
    except (OSError, ValueError) as exc:
        return False, f"invalid path ({exc})"
    if ".." in candidate.parts:
        return False, "parent-directory traversal ('..') is not allowed"
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        try:
            resolved = candidate.absolute()
        except OSError:
            return False, "path cannot be resolved"
    for root in roots:
        try:
            root_resolved = root.resolve()
        except OSError:
            root_resolved = root
        if resolved == root_resolved or resolved.is_relative_to(root_resolved):
            return True, ""
    allowed = ", ".join(str(r) for r in roots)
    return False, f"path is outside the allowed roots ({allowed})"


def validate_readonly_sql(sql: str, roots: list[Path]) -> tuple[bool, str]:
    """Strict read-only SQL guard. Returns ``(ok, error_message)``.

    Enforces: single read-only statement, no mutating/external keywords, no URL
    schemes, and every quoted file path / read_*() literal must resolve inside
    one of ``roots`` (``ALPHALAB_DATA_ROOT`` / ``ALPHALAB_SCHOLAR_HOME``).
    """
    if not isinstance(sql, str) or not sql.strip():
        return False, "SQL must be a non-empty string."
    if "$$" in sql:
        return False, "Dollar-quoted strings are not allowed; use standard single-quoted literals."
    lowered = sql.lower()
    for scheme in _URL_SCHEMES:
        if scheme in lowered:
            return False, f"External URLs / URI schemes ({scheme}) are not allowed in read-only queries."

    code, literals = _scan_sql(sql)
    stripped_code = code.strip()
    if not stripped_code:
        return False, "SQL is empty after removing comments."

    # Single statement only: allow one optional trailing semicolon, nothing after it.
    semicolon_positions = [idx for idx, ch in enumerate(code) if ch == ";"]
    if semicolon_positions:
        first = semicolon_positions[0]
        if len(semicolon_positions) > 1 or code[first + 1 :].strip() != "":
            return False, "Multiple SQL statements are not allowed (found ';')."

    first_match = re.match(r"^\s*([A-Za-z_]+)", code)
    if not first_match:
        return False, "SQL must start with SELECT, WITH, DESCRIBE, SHOW, SUMMARIZE or EXPLAIN."
    first_keyword = first_match.group(1).upper()
    if first_keyword not in _READ_ONLY_START_KEYWORDS:
        return False, (
            f"Statement type {first_keyword!r} is not allowed. Only read-only statements starting with "
            "SELECT, WITH, DESCRIBE, SHOW, SUMMARIZE or EXPLAIN are permitted."
        )

    for keyword in _FORBIDDEN_SQL_KEYWORDS:
        if re.search(rf"\b{keyword}\b", code, re.IGNORECASE):
            return False, f"Forbidden keyword {keyword!r}: query_data only allows read-only SELECT-style queries."

    for func in _FORBIDDEN_SQL_FUNCTIONS:
        if re.search(rf"\b{func}\s*\(", code, re.IGNORECASE):
            return False, f"Forbidden function {func!r}(): dynamic SQL / database mutation is not allowed in query_data."

    # Every literal inside a file-reading function call must be an allowed path.
    spans = _call_spans(code, _FILE_READ_FUNCTIONS)
    for start, end, func in spans:
        call_code = code[start:end]
        inner_code = call_code[call_code.find("(") + 1 : call_code.rfind(")")] if "(" in call_code else ""
        # Allow only plain quoted literal paths (blanked to spaces in `code`), lists and simple
        # `option=value` named arguments. Expressions / nested functions / concatenation are rejected
        # so a dynamic path (e.g. chr(47) || 'etc' ...) can never bypass the Python path check.
        if not re.fullmatch(r"[A-Za-z0-9_\s,\[\]=\.\{\}:]*", inner_code):
            return False, (
                f"{func}() arguments must be plain quoted literal paths with optional named options "
                "(expressions, functions, concatenation and parameters are not allowed)."
            )
        call_literals = [lit for lit in literals if lit[0] >= start and lit[1] <= end]
        if not call_literals:
            return False, (
                f"{func}() must be called with a literal file path inside ALPHALAB_DATA_ROOT or ALPHALAB_SCHOLAR_HOME."
            )
        for lit_start, _lit_end, _quote, value in call_literals:
            ok, msg = _validate_sql_path_literal(value, roots)
            if not ok:
                return False, f"Rejected path {value!r} in {func}(): {msg}."

    # Any literal outside those calls that looks like a path / URL / data file must also be inside the roots.
    in_call = [False] * len(literals)
    for start, end, _func in spans:
        for idx, lit in enumerate(literals):
            if lit[0] >= start and lit[1] <= end:
                in_call[idx] = True
    for idx, (_lit_start, _lit_end, _quote, value) in enumerate(literals):
        if in_call[idx]:
            continue
        if _looks_like_path_literal(value):
            ok, msg = _validate_sql_path_literal(value, roots)
            if not ok:
                return False, f"Rejected file path literal {value!r}: {msg}."

    return True, ""


def _sql_cell_to_json(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.hex()
    if isinstance(value, dict):
        return {str(k): _sql_cell_to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sql_cell_to_json(v) for v in value]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _sql_cell_to_json(item())
        except Exception:
            pass
    iso = getattr(value, "isoformat", None)
    if callable(iso):
        try:
            return iso()
        except Exception:
            pass
    return str(value)


def _prepare_duckdb(con: Any) -> None:
    """Best-effort defensive DuckDB settings (read-only intent, no auto-install)."""
    for stmt in (
        "SET autoinstall_known_extensions = false",
        "SET autoload_known_extensions = false",
        "SET allow_community_extensions = false",
    ):
        try:
            con.execute(stmt)
        except Exception:
            pass


def _tool_query_data(args: dict[str, Any]) -> tuple[str, bool]:
    sql = _as_str(args, "sql")
    max_rows, max_rows_clamped = _as_int(args, "max_rows", 50, 1, 200)

    ctx = _path_context()
    data_root: Path = ctx["data_root"]
    scholar_home: Path = ctx["scholar_home"]
    roots = [data_root, scholar_home]

    ok, guard_msg = validate_readonly_sql(sql, roots)
    if not ok:
        return _err_text(f"Query rejected by read-only guard: {guard_msg}")

    if not data_root.exists() and not scholar_home.exists():
        guide = {
            "status": "no_local_data",
            "executed": False,
            "message": (
                "No local AlphaLab data was found at ALPHALAB_DATA_ROOT or ALPHALAB_SCHOLAR_HOME, so the query "
                "was not executed. The SQL passed the read-only guard. Set ALPHALAB_DATA_ROOT (and/or "
                "ALPHALAB_SCHOLAR_HOME) to your own licensed local data, then retry."
            ),
            "data_root": str(data_root),
            "data_root_exists": False,
            "scholar_home": str(scholar_home),
            "scholar_home_exists": False,
            "max_rows": max_rows,
            "next_tools": ["list_schemas", "list_etl_scripts", "system_status", "run_gacha_demo"],
            "data_sources_guide": "alphalab://docs/data_sources",
            "hints": [
                "Call list_schemas / read_schema to learn the expected tables (e.g. market/YYYY.parquet, extra/YYYY.parquet, pit_daily/YYYY.parquet).",
                "See alphalab://docs/data_sources (docs/data_sources.md) and run python etl/fetch_free_data.py --list for free, no-key or free-registration data sources.",
                "See etl/README.md (via list_etl_scripts) for the ETL scripts that build data_root from your licensed inputs.",
                "Scholar tables are fetched with etl/scholar/scholar.py and the fetch_*.py scripts under ALPHALAB_SCHOLAR_HOME/parquet/.",
                "Zero-data tools (validate_expression, run_gacha_demo, list_strategies) work without any local data.",
            ],
            "note": "The repository and wheel ship no data files; this is expected on a fresh install.",
        }
        return _ok_json(guide)

    try:
        import duckdb
    except Exception as exc:
        return _err_text(f"DuckDB is not available: {type(exc).__name__}: {exc}")

    con = None
    try:
        con = duckdb.connect(":memory:")
        _prepare_duckdb(con)
        cur = con.execute(sql)
        description = cur.description
        if description is None:
            return _ok_json(
                {
                    "ok": True,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "truncated": False,
                    "max_rows": max_rows,
                    "max_rows_clamped": max_rows_clamped,
                    "sql": sql.strip(),
                    "note": "Statement returned no result set.",
                }
            )
        columns = [str(d[0]) for d in description]
        fetched = cur.fetchmany(max_rows + 1) if max_rows >= 0 else []
        truncated = len(fetched) > max_rows
        fetched = fetched[:max_rows]
        rows = [{col: _sql_cell_to_json(val) for col, val in zip(columns, row)} for row in fetched]
        payload = {
            "ok": True,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": bool(truncated),
            "max_rows": max_rows,
            "max_rows_clamped": max_rows_clamped,
            "sql": sql.strip(),
            "data_root": str(data_root),
            "scholar_home": str(scholar_home),
        }
        if truncated:
            payload["note"] = f"Result truncated to max_rows={max_rows}; add filters, aggregates or a LIMIT clause for more precision."
        return _ok_json(payload)
    except Exception as exc:
        return _err_text(f"Query failed: {type(exc).__name__}: {exc}")
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Scholar search
# ---------------------------------------------------------------------------


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _table_columns(con: Any, path: Path) -> list[str]:
    cur = con.execute("SELECT * FROM read_parquet(?) LIMIT 0", [str(path)])
    return [str(d[0]) for d in (cur.description or [])]


def _search_one_table(con: Any, table: str, path: Path, terms: list[str], limit: int, has_abstract: bool) -> list[dict[str, Any]]:
    columns = _table_columns(con, path)
    if not columns:
        return []
    lower_map = {c.lower(): c for c in columns}

    def pick(*names: str) -> str | None:
        for n in names:
            if n.lower() in lower_map:
                return lower_map[n.lower()]
        return None

    id_col = pick("id", "arxiv_id", "dblp_key", "pmid", "doi", "s2_paper_id")
    title_col = pick("title")
    abstract_col = pick("abstract", "summary", "ai_summary")
    authors_col = pick("authors")
    venue_col = pick("journal", "venue", "journal_name", "primary_cat")
    date_col = pick("pub_date", "submitted", "published_at", "pub_year", "year")
    url_col = pick("url", "ee_url", "oa_url")
    if title_col is None:
        return []
    if has_abstract and abstract_col is None:
        return []

    def lit(col: str | None, alias: str, cast: bool = True) -> str:
        if col is None:
            return f"NULL AS {alias}"
        expr = f"CAST({col} AS VARCHAR)" if cast else col
        return f"{expr} AS {alias}"

    title_v = f"CAST({title_col} AS VARCHAR)"
    abstract_v = f"CAST({abstract_col} AS VARCHAR)" if abstract_col else None

    select_parts = [
        lit(id_col, "id"),
        lit(title_col, "title"),
        lit(abstract_col, "abstract"),
        lit(authors_col, "authors"),
        lit(venue_col, "venue"),
        lit(date_col, "date"),
        lit(url_col, "url"),
    ]
    params: list[Any] = []
    where_params: list[Any] = []
    score_parts: list[str] = []
    where_parts: list[str] = []
    for term in terms:
        pat = f"%{_escape_like(term)}%"
        if abstract_v is not None:
            score_parts.append(
                f"(CASE WHEN {title_v} ILIKE ? ESCAPE '\\' THEN 2.0 ELSE 0.0 END "
                f"+ CASE WHEN {abstract_v} ILIKE ? ESCAPE '\\' THEN 1.0 ELSE 0.0 END)"
            )
            params.extend([pat, pat])
            where_parts.append(
                f"({title_v} ILIKE ? ESCAPE '\\' OR ({abstract_col} IS NOT NULL AND {abstract_v} ILIKE ? ESCAPE '\\'))"
            )
            where_params.extend([pat, pat])
        else:
            score_parts.append(f"(CASE WHEN {title_v} ILIKE ? ESCAPE '\\' THEN 2.0 ELSE 0.0 END)")
            params.append(pat)
            where_parts.append(f"({title_v} ILIKE ? ESCAPE '\\')")
            where_params.append(pat)
    score_sql = " + ".join(score_parts) if score_parts else "0.0"
    where_sql = " AND ".join(where_parts) if where_parts else "TRUE"
    if has_abstract and abstract_v is not None:
        where_sql = f"({where_sql}) AND ({abstract_col} IS NOT NULL AND length(trim({abstract_v})) > 0)"
    select_parts.append(f"CAST(({score_sql}) AS DOUBLE) AS score")
    order_parts = ["score DESC"]
    if date_col is not None:
        order_parts.append(f"CAST({date_col} AS VARCHAR) DESC NULLS LAST")
    sql = (
        f"SELECT {', '.join(select_parts)}, ? AS source_table "
        f"FROM read_parquet(?) WHERE {where_sql} ORDER BY {', '.join(order_parts)} LIMIT ?"
    )
    all_params = params + [table, str(path)] + where_params + [int(limit)]
    cur = con.execute(sql, all_params)
    col_names = ["id", "title", "abstract", "authors", "venue", "date", "url", "score", "source_table"]
    out: list[dict[str, Any]] = []
    for row in cur.fetchall():
        rec = dict(zip(col_names, row))
        abstract = rec.get("abstract")
        abstract_truncated = False
        if isinstance(abstract, str) and len(abstract) > 1600:
            abstract = abstract[:1600].rstrip() + " ..."
            abstract_truncated = True
        out.append(
            {
                "source_table": table,
                "id": _sql_cell_to_json(rec.get("id")),
                "title": _sql_cell_to_json(rec.get("title")),
                "abstract": _sql_cell_to_json(abstract),
                "abstract_truncated": abstract_truncated,
                "authors": _sql_cell_to_json(rec.get("authors")),
                "venue": _sql_cell_to_json(rec.get("venue")),
                "date": _sql_cell_to_json(rec.get("date")),
                "url": _sql_cell_to_json(rec.get("url")),
                "score": _round_or_none(rec.get("score"), 4),
            }
        )
    return out


def _tool_search_scholar(args: dict[str, Any]) -> tuple[str, bool]:
    query = _as_str(args, "query")
    source_raw = args.get("source", "all")
    source = "all" if source_raw is None else str(source_raw).strip().lower()
    if source.endswith(".parquet"):
        source = source[: -len(".parquet")]
    limit, limit_clamped = _as_int(args, "limit", 10, 1, 50)
    has_abstract = _as_bool(args, "has_abstract", False)

    if not query.strip():
        return _err_text("Argument 'query' must be a non-empty string.")
    terms = [t for t in query.split() if t][:8]

    if source not in ("all", *SCHOLAR_TABLES):
        return _err_text(
            f"Unknown source {source_raw!r}. Valid sources: 'all' or one of {', '.join(SCHOLAR_TABLES)}."
        )

    scholar_home, _scholar_source = _resolve_scholar_home()
    parquet_dir = scholar_home / "parquet"
    wanted = list(SCHOLAR_TABLES) if source == "all" else [source]
    available = [t for t in wanted if (parquet_dir / f"{t}.parquet").is_file()]

    if not available:
        guide = {
            "status": "scholar_data_missing",
            "query": query,
            "source": source,
            "limit": limit,
            "has_abstract": has_abstract,
            "scholar_home": str(scholar_home),
            "parquet_dir": str(parquet_dir),
            "searched": [],
            "results": [],
            "returned": 0,
            "expected_tables": {t: SCHOLAR_TABLE_NOTES[t] for t in SCHOLAR_TABLES},
            "missing_tables": wanted,
            "message": (
                "No local Scholar parquet tables were found, so nothing was searched. AlphaLab ships no data files. "
                "Set ALPHALAB_SCHOLAR_HOME to your Scholar home and fetch tables with the bundled ETL scripts."
            ),
            "how_to_fetch": [
                "Set ALPHALAB_SCHOLAR_HOME to the directory that should contain raw/ and parquet/.",
                "python etl/scholar/scholar.py sync                 # arXiv incremental papers -> parquet/papers.parquet",
                "python etl/scholar/fetch_top_finance.py           # top finance/economics journals -> parquet/top_finance.parquet",
                "python etl/scholar/fetch_nber_repec.py             # NBER + RePEc -> nber_papers.parquet / repec_finance.parquet",
                "python etl/scholar/fetch_cross_bio_dblp.py         # Europe PMC + DBLP -> europepmc_cross.parquet / dblp_topconf.parquet",
                "python etl/scholar/fetch_hf_papers.py              # HuggingFace Daily Papers -> hf_daily_papers.parquet",
                "python etl/scholar/fetch_kf_fred.py                # Kenneth French + FRED -> kf_factors.parquet / fred_macro.parquet",
                "python etl/scholar/fetch_osap.py                   # OSAP -> osap_catalog.parquet / osap_returns.parquet",
            ],
            "etl_reference": "etl/scholar/scholar.py and etl/README.md (see list_etl_scripts)",
            "next_tools": ["list_etl_scripts", "system_status", "list_schemas"],
            "note": "No data files are bundled in the repository or wheel; fetch scripts honor source rate limits and terms.",
        }
        return _ok_json(guide)

    try:
        import duckdb
    except Exception as exc:
        return _err_text(f"DuckDB is not available: {type(exc).__name__}: {exc}")

    con = None
    results: list[dict[str, Any]] = []
    warnings_: list[str] = []
    searched: list[str] = []
    try:
        con = duckdb.connect(":memory:")
        _prepare_duckdb(con)
        for table in available:
            path = parquet_dir / f"{table}.parquet"
            try:
                rows = _search_one_table(con, table, path, terms, limit, has_abstract)
                results.extend(rows)
                searched.append(table)
            except Exception as exc:
                warnings_.append(f"{table}: {type(exc).__name__}: {exc}")
        # sort by score desc, then date desc (lexicographic ISO-ish date strings)
        results.sort(key=lambda r: (float(r.get("score") or 0.0), str(r.get("date") or "")), reverse=True)
        results = results[:limit]
    except Exception as exc:
        return _err_text(f"Scholar search failed: {type(exc).__name__}: {exc}")
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass

    payload: dict[str, Any] = {
        "status": "ok",
        "query": query,
        "terms": terms,
        "source": source,
        "limit": limit,
        "limit_clamped": limit_clamped,
        "has_abstract": has_abstract,
        "scholar_home": str(scholar_home),
        "parquet_dir": str(parquet_dir),
        "tables_available": available,
        "searched": searched,
        "returned": len(results),
        "results": results,
        "note": (
            "Parameterized DuckDB search over local Scholar parquet files; all query terms must match title or "
            "abstract (AND semantics, case-insensitive). Abstracts are truncated to 1600 characters for display; "
            "respect source licenses and do not bulk-redistribute abstracts."
        ),
    }
    if warnings_:
        payload["warnings"] = warnings_
    if not results:
        payload["hint"] = "No matches. Try fewer/shorter terms, source='all', has_abstract=false, or a larger limit."
    return _ok_json(payload)


TOOL_HANDLERS = {
    "system_status": _tool_system_status,
    "list_schemas": _tool_list_schemas,
    "read_schema": _tool_read_schema,
    "list_strategies": _tool_list_strategies,
    "read_strategy": _tool_read_strategy,
    "list_etl_scripts": _tool_list_etl_scripts,
    "validate_expression": _tool_validate_expression,
    "run_gacha_demo": _tool_run_gacha_demo,
    "query_data": _tool_query_data,
    "search_scholar": _tool_search_scholar,
}


# ---------------------------------------------------------------------------
# Resources & prompts
# ---------------------------------------------------------------------------


def _resource_definitions() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in _schema_entries():
        out.append(
            {
                "uri": s["uri"],
                "name": f"schema_{s['name']}",
                "title": s["title"],
                "description": s["summary"],
                "mimeType": "text/markdown",
            }
        )
    for doc in DOC_RESOURCES:
        if _resolve_asset(doc["path"]) is None:
            continue
        out.append(
            {
                "uri": doc["uri"],
                "name": f"docs_{doc['name']}",
                "title": doc["title"],
                "description": doc["description"],
                "mimeType": "text/markdown",
            }
        )
    for s in _strategy_entries():
        if not (s["has_config"] or s["has_readme"]):
            continue
        out.append(
            {
                "uri": s["uri"],
                "name": f"strategy_{s['name']}",
                "title": f"Strategy: {s['name']}",
                "description": s["summary"],
                "mimeType": "text/markdown",
            }
        )
    return out


def _read_resource(params: Any) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise RpcError(-32602, "Invalid params: expected an object with 'uri'.")
    uri = params.get("uri")
    if not isinstance(uri, str) or not uri.strip():
        raise RpcError(-32602, "Invalid params: 'uri' must be a non-empty string.")
    uri = uri.strip()

    schema_match = re.fullmatch(r"alphalab://schemas/([A-Za-z0-9_]+)", uri)
    if schema_match:
        files = _discover_schema_files()
        path = files.get(schema_match.group(1).lower())
        if path is None:
            raise RpcError(-32602, f"Resource not found: {uri}")
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise RpcError(-32603, f"Failed to read resource {uri}: {exc}") from exc
        return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": text}]}

    doc_match = re.fullmatch(r"alphalab://docs/([A-Za-z0-9_]+)", uri)
    if doc_match:
        doc = next((d for d in DOC_RESOURCES if d["name"] == doc_match.group(1)), None)
        if doc is None:
            raise RpcError(-32602, f"Resource not found: {uri}")
        text = _read_asset_text(doc["path"])
        if text is None:
            raise RpcError(-32602, f"Resource not found: {uri}")
        return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": text}]}

    strategy_match = re.fullmatch(r"alphalab://strategies/([A-Za-z0-9_]+)", uri)
    if strategy_match:
        try:
            text = _build_strategy_markdown(strategy_match.group(1))
        except ToolError as exc:
            raise RpcError(-32602, str(exc)) from exc
        return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": text}]}

    raise RpcError(-32602, f"Resource not found: {uri}")


def _quickstart_prompt_text() -> str:
    return (
        "You are connected to the AlphaLab MCP server (alphalab). AlphaLab is an anti-leakage A-share quantitative "
        "research framework with a domain-agnostic Gacha V2 factor engine. Follow this quickstart using the tools:\n"
        "1. Call system_status to inspect repo_version, asset_root, data_root, scholar_home, dataset availability, "
        "installed libraries and disk space. Everything works even with zero local data.\n"
        "2. Call list_schemas and read_schema('README') (or another schema such as ashare_core / scholar_global_and_cn) "
        "to learn the expected tables, compliance tiers and known data pitfalls.\n"
        "3. Call run_gacha_demo with default arguments (seed=20261223, n_days=260, n_assets=40, n_noise_placebos=3) to "
        "run GenericGachaEngine on synthetic data and inspect top_elites, best_confirmation (daily RankIC, Newey-West "
        "t, block-bootstrap p), placebo_results and breaker_status. No real data or API key is required.\n"
        "4. Call list_etl_scripts to pick the ETL module that builds your data_root (ashare, csmar_financials, futures, "
        "city_yearbook or scholar), note its scripts and environment variables, and read etl/README.md for details.\n"
        "5. Optional: list_strategies / read_strategy to review configs and sample strategies, validate_expression to "
        "check factor expressions, query_data for read-only DuckDB SQL on local data, and search_scholar for local "
        "Scholar parquet tables. Remind the user that historical backtests are not investment advice and that local "
        "data must be obtained and licensed by the user."
    )


def _design_factor_prompt_text(theme: str | None) -> str:
    theme_line = f"User theme / hypothesis: {theme.strip()}" if theme and theme.strip() else "User theme / hypothesis: (not specified - propose 2-3 testable themes first)."
    return (
        "You are designing AlphaLab factor expressions with the AlphaLab MCP server. "
        + theme_line
        + "\n\nWorkflow:\n"
        "1. Read schemas with list_schemas / read_schema (start with ashare_core; for academic inspiration use "
        "search_scholar when local Scholar parquets exist).\n"
        "2. Write candidate expressions using ONLY whitelisted fields ($open, $high, $low, $close, $vwap, $volume, "
        "$amount, $return, V2 valuation/PIT fields such as $ep_ttm, $bp, $roe_dt, $ocf_to_debt, $profit_yoy, "
        "$accruals, $mf_big_ratio, $mg_rz_ratio, $hk_ratio) and whitelisted operators (e.g. TS_MEAN, TS_STD, "
        "TS_ZSCORE, TS_RANK, DELAY, DELTA, TS_CORR, RANK, ZSCORE, ternary ?:, arithmetic).\n"
        "3. Validate EVERY candidate with validate_expression before proposing it. Fix any errors:\n"
        "   - No look-ahead: DELAY(x, k) requires k >= 0 (negative lags are rejected); rolling windows must be positive "
        "integer constants; PERCENTILE/TS_QUANTILE need explicit rolling windows.\n"
        "   - PIT financial fields ($roe_dt, $roa, $ocf_to_debt, $ocf_to_shortdebt, $debt_to_assets, $gpm, $profit_yoy, "
        "$ocf_to_mv, $accruals, $goodwill_ratio) are aligned with effective_ann_date < trade_date (pit_violations=0).\n"
        "   - $mg_rz_ratio and $mg_rz_net_ratio are auto-lagged 1 trading day by the loader; do not add extra DELAY for availability.\n"
        "   - $hk_ratio is not live-eligible after 2024-08-19 (daily disclosure discontinued), so live_eligible=false; "
        "treat it as research-only.\n"
        "   - Avoid cross-sectional operators (RANK/ZSCORE/MEAN/STD/MEDIAN) directly on raw price levels; prefer returns, "
        "ratios or time-series normalization (price_level_warning must be false or justified).\n"
        "4. For each surviving candidate report: expression, lookback_days, referenced_fields, field_availability, "
        "warnings, and the economic rationale. Never claim performance without an actual backtest, and note that "
        "historical backtests are not investment advice."
    )


def _get_prompt(params: Any) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise RpcError(-32602, "Invalid params: expected an object with 'name'.")
    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise RpcError(-32602, "Invalid params: 'name' must be a non-empty string.")
    if name not in PROMPTS_BY_NAME:
        raise RpcError(-32602, f"Prompt not found: {name}")
    arguments = params.get("arguments")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise RpcError(-32602, "Invalid params: 'arguments' must be an object.")
    if name == "alphalab_quickstart":
        text = _quickstart_prompt_text()
        description = PROMPTS_BY_NAME[name]["description"]
    else:
        theme_raw = arguments.get("theme")
        if theme_raw is not None and not isinstance(theme_raw, str):
            raise RpcError(-32602, "Invalid params: 'theme' must be a string.")
        text = _design_factor_prompt_text(theme_raw)
        description = PROMPTS_BY_NAME[name]["description"]
    return {
        "description": description,
        "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
    }


# ---------------------------------------------------------------------------
# MCP server core
# ---------------------------------------------------------------------------


def _error_response(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class AlphaLabMCPServer:
    """Stateless JSON-RPC 2.0 MCP message handler (newline-delimited stdio transport)."""

    def __init__(self) -> None:
        self.initialized = False

    # -- protocol methods ---------------------------------------------------
    def _initialize(self, params: Any) -> dict[str, Any]:
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise RpcError(-32602, "Invalid params: 'params' must be an object.")
        client_version = params.get("protocolVersion")
        if client_version is not None and not isinstance(client_version, str):
            raise RpcError(-32602, "Invalid params: 'protocolVersion' must be a string.")
        if client_version in SUPPORTED_PROTOCOL_VERSIONS:
            negotiated = client_version
        else:
            negotiated = FALLBACK_PROTOCOL_VERSION
        return {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": {"name": SERVER_NAME, "version": server_version()},
            "instructions": (
                "AlphaLab MCP server: anti-leakage factor expression validation, data schemas, strategies, ETL "
                "guidance, a zero-data synthetic Gacha V2 demo, and read-only local DuckDB / Scholar queries. "
                "Start with system_status, list_schemas and run_gacha_demo; no local data is required for those."
            ),
        }

    def _call_tool(self, params: Any) -> dict[str, Any]:
        if not isinstance(params, dict):
            raise RpcError(-32602, "Invalid params: expected an object with 'name' and 'arguments'.")
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise RpcError(-32602, "Invalid params: 'name' must be a non-empty string.")
        tool_def = TOOLS_BY_NAME.get(name)
        if tool_def is None:
            raise RpcError(-32602, f"Unknown tool: {name}")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise RpcError(-32602, "Invalid params: 'arguments' must be an object.")
        for required in tool_def.get("inputSchema", {}).get("required", []):
            if required not in arguments or arguments[required] is None:
                raise RpcError(-32602, f"Invalid params: missing required argument '{required}' for tool '{name}'.")
        handler = TOOL_HANDLERS[name]
        try:
            text, is_error = handler(arguments)
        except RpcError:
            raise
        except ToolError as exc:
            text, is_error = str(exc), True
        except Exception as exc:
            _log(f"tool {name} crashed: {exc!r}\n{traceback.format_exc()}")
            text, is_error = f"Tool {name} failed: {type(exc).__name__}: {exc}", True
        return {"content": [{"type": "text", "text": text}], "isError": bool(is_error)}

    def _tools_list(self) -> dict[str, Any]:
        return {"tools": TOOL_DEFINITIONS}

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        """Handle one decoded JSON-RPC message. Returns response dict or None (notification)."""
        if isinstance(msg, list):
            return _error_response(None, -32600, "Invalid Request: JSON-RPC batches are not supported.")
        if not isinstance(msg, dict):
            return _error_response(None, -32600, "Invalid Request: expected a JSON object.")
        has_id = "id" in msg
        req_id = msg.get("id")
        if has_id and not (req_id is None or (isinstance(req_id, (str, int)) and not isinstance(req_id, bool))):
            return _error_response(None, -32600, "Invalid Request: 'id' must be a string, integer, or null.")
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            return _error_response(None, -32600, "Invalid Request: 'method' must be a non-empty string.")
        if msg.get("jsonrpc") != "2.0":
            return _error_response(None, -32600, "Invalid Request: 'jsonrpc' must be '2.0'.")
        params = msg.get("params", {})

        # Notifications never receive a response (notifications/initialized, notifications/cancelled, ...).
        if method.startswith("notifications/") or not has_id:
            if method == "notifications/initialized":
                self.initialized = True
            return None

        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                if params is not None and not isinstance(params, dict):
                    raise RpcError(-32602, "Invalid params: 'params' must be an object.")
                result = {}
            elif method == "tools/list":
                result = self._tools_list()
            elif method == "tools/call":
                result = self._call_tool(params)
            elif method == "resources/list":
                result = {"resources": _resource_definitions()}
            elif method == "resources/read":
                result = _read_resource(params)
            elif method == "prompts/list":
                result = {"prompts": PROMPT_DEFINITIONS}
            elif method == "prompts/get":
                result = _get_prompt(params)
            else:
                return _error_response(req_id, -32601, f"Method not found: {method}")
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except RpcError as exc:
            return _error_response(req_id, exc.code, exc.message, exc.data)
        except Exception as exc:
            _log(f"internal error while handling {method}: {exc!r}\n{traceback.format_exc()}")
            return _error_response(req_id, -32603, f"Internal error: {type(exc).__name__}: {exc}")

    def handle_raw_line(self, line: str | bytes) -> str | None:
        """Process one raw stdio line; returns the serialized JSON response line or None."""
        if isinstance(line, bytes):
            text = line.decode("utf-8", errors="replace")
        else:
            text = str(line)
        text = text.strip().lstrip("\ufeff").strip()
        if not text:
            return None
        try:
            msg = json.loads(text)
        except Exception as exc:
            return _dumps(_error_response(None, -32700, f"Parse error: {exc}"))
        response = self.handle_message(msg)
        if response is None:
            return None
        return _dumps(response)


def serve_stdio(server: AlphaLabMCPServer | None = None) -> int:
    """Run the newline-delimited JSON-RPC loop on stdin/stdout until EOF.

    ``stdout`` is reserved for protocol messages. While serving, ``sys.stdout``
    is redirected to ``sys.stderr`` so stray ``print`` calls cannot corrupt the
    protocol stream.
    """
    srv = server or AlphaLabMCPServer()

    orig_stdin = sys.stdin
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr

    # Force UTF-8 on all standard streams where supported.
    for stream in (orig_stdin, orig_stdout, orig_stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    out_binary = getattr(orig_stdout, "buffer", None)
    in_binary = getattr(orig_stdin, "buffer", None)

    def write_response(payload: dict[str, Any]) -> None:
        line = _dumps(payload) + "\n"
        if out_binary is not None:
            out_binary.write(line.encode("utf-8"))
            out_binary.flush()
        else:
            orig_stdout.write(line)
            orig_stdout.flush()

    try:
        if orig_stderr is not None:
            sys.stdout = orig_stderr  # keep stdout pure: stray prints go to stderr
        while True:
            try:
                if in_binary is not None:
                    raw = in_binary.readline()
                else:
                    raw = orig_stdin.readline()
            except (KeyboardInterrupt, EOFError):
                break
            if not raw:
                break
            if isinstance(raw, bytes):
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    text = raw.decode("utf-8", errors="replace")
            else:
                text = str(raw)
            text = text.strip().lstrip("\ufeff").strip()
            if not text:
                continue
            try:
                msg = json.loads(text)
            except Exception as exc:
                write_response(_error_response(None, -32700, f"Parse error: {exc}"))
                continue
            try:
                response = srv.handle_message(msg)
            except Exception as exc:  # defensive: never crash the loop on one bad message
                _log(f"unhandled error: {exc!r}\n{traceback.format_exc()}")
                req_id = msg.get("id") if isinstance(msg, dict) and "id" in msg else None
                response = _error_response(req_id, -32603, f"Internal error: {type(exc).__name__}: {exc}")
            if response is not None:
                write_response(response)
    finally:
        sys.stdout = orig_stdout
        sys.stdin = orig_stdin
        sys.stderr = orig_stderr
    return 0


def main(argv: list[str] | None = None) -> int:
    """Console-script entry point (``alphalab-mcp`` / ``alphalab mcp`` / ``python -m alphalab.mcp_server``)."""
    _ = argv
    _log(f"starting {SERVER_NAME} MCP server v{server_version()} (stdio, newline-delimited JSON-RPC 2.0)")
    try:
        rc = serve_stdio(AlphaLabMCPServer())
    except KeyboardInterrupt:
        rc = 0
    _log("stopped (EOF)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
