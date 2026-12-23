"""Chinese factor descriptions (curated dictionary + AST/name fallback translator)."""

from __future__ import annotations

import re

# Curated Chinese descriptions for AlphaLab core, strategy, and mined factors.
CURATED_ZH_DESC: dict[str, str] = {
    # Plan 1B core & veto factors
    "roe_dt": "扣非净资产收益率，衡量主营核心盈利质量",
    "ocf_to_debt": "经营现金流/总负债，衡量真实造血与偿债安全边际",
    "ep_ttm": "盈利收益率（PE_TTM倒数），捕捉低估值高盈利标的",
    "dv_ttm": "滚动股息率，偏好现金分红稳健的价值标的",
    "turnover_20d": "20日平均换手率（负向使用，过滤短期拥挤筹码）",
    "-turnover_20d": "20日低换手因子，回避高换手过热与题材拥挤股",
    "beta120": "120日市场贝塔排雷，剔除高弹性暴涨暴跌标的",
    "amt_cv60": "60日成交额变异系数排雷，剔除放量异常与脉冲炒作股",
    # Mined V1 / V2 factors
    "vwap_close_dev_5d": "5日收盘价相对成交均价偏离反转，捕捉短线尾盘拉升回吐",
    "amihud_log_20d": "20日对数阿米胡德非流动性，衡量单位成交额引发的价格冲击",
    "pv_diverge_20d": "20日量价背离反转，做多缩量上涨、回避放量滞涨标的",
    "intraday_pos_20d": "20日日内收盘相对位置反转，偏好日内低位蓄势标的",
    "ret_skew_rev_20d": "20日收益偏度反转，回避彩票型右偏暴涨股、偏好稳健走势",
    "amt_vol_crowd_5_20": "5/20日成交额拥挤度与波动复合排雷，抑制短期放量高波股",
    "ep_bp_value_combo": "盈利收益率与账面市值比等权复合，刻画综合深度价值",
    "clean_balance_roe": "高ROE叠低商誉低杠杆，筛选资产负债表干净的优质白马",
    "hk_flow_20d": "20日北向资金持股比例变化，追踪外资持续增持动向",
    "mg_rz_net_20d": "20日融资净买入占比，刻画杠杆资金情绪与拥挤反转",
    "mf_elg_minus_sm_10d": "10日超大单与小单净流入差，捕捉主力与散户资金分歧",
    "mf_big_persist_20d": "20日主力大单持续净流入均值，追踪机构持续吸筹信号",
    "v6_nonrecfake": "非经常性损益占比排雷，拦截靠补贴/卖资产粉饰利润的伪低估股",
    "v4_debtsqueeze": "高负债叠加弱现金流覆盖排雷，防范短期偿债失血风险",
    # R22 / R30 30-round verified effective factors & combos
    "goodwill_ta_veto": "商誉/总资产排雷（剔除前10%），规避并购商誉减值雷",
    "knife250_veto": "52周回撤飞刀排雷（剔除距高点跌幅最深20%~25%），防价值陷阱",
    "knife120_veto": "24周回撤飞刀排雷，半年度维度过滤跌势加速标的",
    "sm_inflow20_veto": "20日小单净流入占比排雷（剔除前10%），规避散户接盘陷阱",
    "hd250_52w_high_ratio": "52周高点距离比（close/max250），0.25x~0.50x低强度趋势确认",
    "neg_turnover_60d": "60日低换手因子，较20日窗口更平滑并降低组合换手",
    "plan1b_r26_holdout_champion": "R26盲测冠军组合（R22排雷底座+tr60+0.25x hd250）",
    "plan1b_r28_live_champion": "R28全周期实盘冠军组合（R30底座+Top30持仓缓冲带）",
}

_FIELD_ZH: list[tuple[str, str]] = [
    ("$roe_dt", "扣非ROE"),
    ("$ocf_to_debt", "经营现金流/负债"),
    ("$ep_ttm", "盈利收益率EP"),
    ("$bp", "账面市值比BP"),
    ("$dv_ttm", "股息率"),
    ("$goodwill_ratio", "商誉占比"),
    ("$debt_to_assets", "资产负债率"),
    ("$hk_ratio", "北向持股比"),
    ("$mg_rz_net", "融资净买入"),
    ("$mf_elg", "超大单资金流"),
    ("$mf_lg", "大单资金流"),
    ("$mf_sm", "小单资金流"),
    ("$vwap", "成交均价VWAP"),
    ("$amount", "成交额"),
    ("$volume", "成交量"),
    ("$return", "日收益率"),
    ("$turnover", "换手率"),
    ("$close", "收盘价"),
    ("$open", "开盘价"),
    ("$high", "最高价"),
    ("$low", "最低价"),
]

_NAME_CONCEPTS: list[tuple[str, str]] = [
    ("signed_volume_imbalance", "带符号成交量失衡（衡量买卖盘主动力量差）"),
    ("volume_imbalance", "成交量失衡（衡量多空量能倾斜）"),
    ("ofi_to_priceimpact_elasticity", "订单流与价格冲击弹性（单位资金推动涨幅效率）"),
    ("ofi", "订单流不平衡（刻画日内主动买盘强度）"),
    ("clv_rangecompression", "收盘价位与振幅压缩复合（捕捉缩幅蓄势后的方向信号）"),
    ("clv", "收盘相对高低位（衡量日内多空博弈结果）"),
    ("vwap", "收盘相对成交均价偏离"),
    ("amihud", "阿米胡德非流动性冲击"),
    ("skew", "收益分布偏度（过滤彩票型暴涨股）"),
    ("kurt", "收益峰度（衡量极端尾部波动特征）"),
    ("momentum", "价格动量趋势"),
    ("reversal", "短期超跌/超涨反转"),
    ("rev", "反转"),
    ("volatility", "波动率风险特征"),
    ("vol_ratio", "量能比率异动"),
    ("turnover", "换手率活跃度"),
    ("drawdown", "回撤压力特征"),
    ("diverge", "量价背离特征"),
    ("corr", "量价相关性特征"),
    ("spread", "高低价差与流动性成本"),
    ("gap", "隔夜跳空缺口特征"),
    ("intraday", "日内走势结构"),
    ("overnight", "隔夜收益特征"),
    ("trend", "趋势强度与延续性"),
    ("efficiency", "价格运行效率"),
    ("entropy", "收益序列信息熵"),
    ("beta", "市场贝塔敏感度"),
    ("alpha", "特质超额收益"),
    ("value", "综合估值安全边际"),
    ("quality", "基本面盈利质量"),
    ("growth", "业绩成长动能"),
    ("cashflow", "现金流质量"),
]


def _extract_window(name: str, expr: str) -> str:
    m = re.search(r"(\d+)\s*[dD]\b", name)
    if m:
        return f"{m.group(1)}日"
    m2 = re.search(r"_(\d+)(?:_(\d+))?$", name)
    if m2:
        if m2.group(2):
            return f"{m2.group(1)}/{m2.group(2)}日"
        return f"{m2.group(1)}日"
    nums = re.findall(r",\s*(\d+)\s*\)", expr or "")
    if nums:
        uniq = list(dict.fromkeys(nums))[:2]
        return f"{'/'.join(uniq)}日"
    return ""


def describe_factor_zh(
    name: str,
    expr: str = "",
    hypothesis: str = "",
    custom_note: str | None = None,
) -> str:
    """Return a concise, accurate Chinese description for any AlphaLab factor."""
    if custom_note and custom_note.strip():
        return custom_note.strip()

    key = (name or "").strip().lower()
    if key in CURATED_ZH_DESC:
        return CURATED_ZH_DESC[key]

    # If hypothesis is already written in Chinese, use it directly (trimmed).
    if hypothesis and re.search(r"[\u4e00-\u9fff]", hypothesis):
        clean = hypothesis.strip()
        return clean if len(clean) <= 56 else clean[:55] + "…"

    win = _extract_window(name or "", expr or "")
    expr_s = (expr or "").strip()
    is_neg = expr_s.startswith("-")

    # Match semantic concepts in factor name
    for token, zh_concept in _NAME_CONCEPTS:
        if token in key:
            prefix = f"{win}" if win and not zh_concept.startswith(win) else ""
            suffix = "（负向反转）" if (is_neg and "反转" not in zh_concept and "排雷" not in zh_concept) else ""
            return f"{prefix}{zh_concept}{suffix}"

    # Fallback: synthesize from expression fields & operators
    fields_hit = [zh for raw, zh in _FIELD_ZH if raw in expr_s]
    fields_str = "与".join(fields_hit[:3]) if fields_hit else "量价序列"

    op_hint = "复合统计特征"
    upper = expr_s.upper()
    if "TS_CORR" in upper:
        op_hint = "滚动相关性"
    elif "TS_SKEW" in upper:
        op_hint = "滚动偏度"
    elif "TS_STD" in upper or "TS_VAR" in upper:
        op_hint = "波动离散度"
    elif "TS_RANK" in upper or "RANK(" in upper:
        op_hint = "分位排序强度"
    elif "TS_SUM" in upper:
        op_hint = "累计均值/失衡"
    elif "TS_MEAN" in upper or "EMA" in upper:
        op_hint = "滚动均值偏离"
    elif "DELTA" in upper:
        op_hint = "动量变化率"

    dir_str = "反转" if is_neg else "信号"
    return f"{win}{fields_str}{op_hint}{dir_str}"
