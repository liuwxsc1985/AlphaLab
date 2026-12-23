#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
最新交易日（2026-11-27）纯股票冠军 V4_Fund_Filter_Base 选股快照（独立新脚本）

严格只读复用（不修改任何已有 .py）：
  * run_pit_v2_core.py      : PIT-1800 动态池 + 四道量价排雷门控（tradability / liquidity / vol）
  * run_pit_v3_factors.py   : build_scores()['base'] = (-STD60 + (ROC120-ROC20))/2 截面分位
  * run_pit_v4_fundamental.py: build_fund_panels() PIT 排雷块 + V4Sim.select() 行业帽=2
  * backtest_engine.py      : trading_calendar() / sanitize()

口径（与 V4_Fund_Filter_Base 完全一致）：
  score    = base = (rank_pct(-STD60) + rank_pct(ROC120-ROC20)) / 2，仅在当日 PIT-1800
             liquid pool（gate1 tradability / gate2 成交额后30% / gate3 波动前10%）内计算
  block    = ROEJQ<0 或 ZCFZL>85% 或 (PE_TTM<=0 且最近两期已公告 ROE 均<0)；
             fin 仅用 NOTICE_DATE <= trade_date；val 仅用 TRADE_DATE 精确对齐
  额外叠加 : 名称 ST / *ST / PT / 退 剔除（build_universe.is_delisted_name 同口径），
             并使用 stock_meta.csv 申万二级 -> 31 类申万一级(Sw1) 映射输出行业

市值单位自检：TOTAL_MARKET_CAP 以「元」计（sh600519 ≈1.84e12 元 = 18405 亿元，
sh601398 ≈3.24e12 元 = 32433 亿元），故 亿元 = cap / 1e8。
价格自检：val.parquet CLOSE_PRICE = qlib close/factor（真实 RMB，非缩放价）。

输出（只写这两个新文件）：
  reports/latest_picks_20261127.json
  reports/latest_picks_20261127.md

Python: <CONDA_ENV_BIN>/python
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_pit_v2_core as core          # noqa: E402  只读复用
import run_pit_v3_factors as v3         # noqa: E402  只读复用
import run_pit_v4_fundamental as v4     # noqa: E402  只读复用
from backtest_engine import BASE_DIR, TRADING_DAYS, sanitize  # noqa: E402

ASOF = "2026-11-27"
OVERLAP = "2026-11-26"               # 与 V4_Fund_Filter_Base 回测末日重叠校验
REPORT_DIR = os.path.join(BASE_DIR, "reports")
FUND_DIR = os.path.join(BASE_DIR, "data", "pit_fundamentals")
QLIB_DIR = core.QLIB_DIR
os.makedirs(REPORT_DIR, exist_ok=True)

CAP_LARGE = 500e8                    # 500 亿元（元）
CAP_MID = 150e8                      # 150 亿元（元）
INDUSTRY_CAP = 2                     # V4 冠军同行业最多 2 支
TOPK = 20

# 申万二级(stock_meta.csv) -> 申万一级(Sw1, 31 类)，与 run_pit_v5_ml_neutral.SW1_MAP 一致
SW1_MAP = {
    "IT服务Ⅱ": "计算机", "软件开发": "计算机", "计算机设备": "计算机",
    "通信设备": "通信", "通信服务": "通信",
    "一般零售": "商贸零售", "专业连锁Ⅱ": "商贸零售", "互联网电商": "商贸零售",
    "旅游零售Ⅱ": "商贸零售", "贸易Ⅱ": "商贸零售",
    "专业工程": "建筑装饰", "基础建设": "建筑装饰",
    "工程咨询服务Ⅱ": "建筑装饰", "房屋建设Ⅱ": "建筑装饰", "装修装饰Ⅱ": "建筑装饰",
    "专业服务": "社会服务", "体育Ⅱ": "社会服务", "教育": "社会服务",
    "旅游及景区": "社会服务", "酒店餐饮": "社会服务",
    "专用设备": "机械设备", "工程机械": "机械设备", "轨交设备Ⅱ": "机械设备",
    "通用设备": "机械设备", "自动化设备": "机械设备",
    "个护用品": "美容护理", "化妆品": "美容护理", "医疗美容": "美容护理",
    "中药Ⅱ": "医药生物", "化学制药": "医药生物", "医疗器械": "医药生物",
    "医疗服务": "医药生物", "医药商业": "医药生物", "生物制品": "医药生物",
    "乘用车": "汽车", "商用车": "汽车", "摩托车及其他": "汽车",
    "汽车服务": "汽车", "汽车零部件": "汽车",
    "休闲食品": "食品饮料", "白酒Ⅱ": "食品饮料", "调味发酵品Ⅱ": "食品饮料",
    "非白酒": "食品饮料", "食品加工": "食品饮料", "饮料乳品": "食品饮料",
    "保险Ⅱ": "非银金融", "多元金融": "非银金融", "证券Ⅱ": "非银金融",
    "元件": "电子", "光学光电子": "电子", "其他电子Ⅱ": "电子",
    "半导体": "电子", "消费电子": "电子", "电子化学品Ⅱ": "电子",
    "光伏设备": "电力设备", "其他电源设备Ⅱ": "电力设备", "电机Ⅱ": "电力设备",
    "电池": "电力设备", "电网设备": "电力设备", "风电设备": "电力设备",
    "养殖业": "农林牧渔", "农业综合Ⅱ": "农林牧渔", "农产品加工": "农林牧渔",
    "动物保健Ⅱ": "农林牧渔", "林业Ⅱ": "农林牧渔", "渔业": "农林牧渔",
    "种植业": "农林牧渔", "饲料": "农林牧渔",
    "军工电子Ⅱ": "国防军工", "地面兵装Ⅱ": "国防军工", "航天装备Ⅱ": "国防军工",
    "航海装备Ⅱ": "国防军工", "航空装备Ⅱ": "国防军工",
    "农化制品": "基础化工", "塑料": "基础化工", "橡胶": "基础化工",
    "化学制品": "基础化工", "化学原料": "基础化工", "化学纤维": "基础化工",
    "非金属材料Ⅱ": "基础化工",
    "冶钢原料": "钢铁", "普钢": "钢铁", "特钢Ⅱ": "钢铁",
    "出版": "传媒", "广告营销": "传媒", "影视院线": "传媒",
    "数字媒体": "传媒", "电视广播Ⅱ": "传媒", "游戏Ⅱ": "传媒",
    "其他家电Ⅱ": "家用电器", "厨卫电器": "家用电器", "家电零部件Ⅱ": "家用电器",
    "小家电": "家用电器", "照明设备Ⅱ": "家用电器", "白色家电": "家用电器",
    "黑色家电": "家用电器",
    "包装印刷": "轻工制造", "家居用品": "轻工制造", "文娱用品": "轻工制造",
    "造纸": "轻工制造",
    "小金属": "有色金属", "工业金属": "有色金属", "能源金属": "有色金属",
    "贵金属": "有色金属", "金属新材料": "有色金属",
    "房地产开发": "房地产", "房地产服务": "房地产",
    "航空机场": "交通运输", "航运港口": "交通运输", "物流": "交通运输",
    "铁路公路": "交通运输",
    "油服工程": "石油石化", "油气开采Ⅱ": "石油石化", "炼化及贸易": "石油石化",
    "焦炭Ⅱ": "煤炭", "煤炭开采": "煤炭",
    "燃气Ⅱ": "公用事业", "电力": "公用事业",
    "环保设备Ⅱ": "环保", "环境治理": "环保",
    "水泥": "建筑材料", "玻璃玻纤": "建筑材料", "装修建材": "建筑材料",
    "服装家纺": "纺织服饰", "纺织制造": "纺织服饰", "饰品": "纺织服饰",
    "综合Ⅱ": "综合", "银行Ⅱ": "银行",
}


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


def is_st_name(name: str) -> bool:
    """与 build_universe.is_delisted_name 完全同口径。"""
    n = str(name).upper()
    return ("ST" in n) or ("退" in n) or ("PT" in n)


def qlib_raw_close(inst: str, date: str) -> float:
    """qlib 未复权价 = close.day.bin / factor.day.bin；失败返回 nan。"""
    try:
        cal = core.trading_calendar()
        t = cal.index(date)
        fp = os.path.join(QLIB_DIR, "features", inst)
        c = np.fromfile(os.path.join(fp, "close.day.bin"), dtype="<f4")
        f = np.fromfile(os.path.join(fp, "factor.day.bin"), dtype="<f4")
        cb, fb = c[1:], f[1:]
        pos_c, pos_f = t - int(c[0]), t - int(f[0])
        if not (0 <= pos_c < cb.size and 0 <= pos_f < fb.size):
            return float("nan")
        if not (np.isfinite(cb[pos_c]) and np.isfinite(fb[pos_f]) and fb[pos_f] > 0):
            return float("nan")
        return float(cb[pos_c] / fb[pos_f])
    except Exception:
        return float("nan")


def rank_indexes(score, mask):
    """返回按 score 降序（稳定排序）的股票下标与 1-based 全截面名次。"""
    idxs = np.flatnonzero(mask)
    order = idxs[np.argsort(-score[idxs], kind="stable")]
    ranks = {int(j): r for r, j in enumerate(order, 1)}
    return order, ranks


def cap_top(order, ind, k, cap=INDUSTRY_CAP):
    """复刻 V4Sim.select 的行业帽（ind 为 stock_meta 原始申万二级名）。"""
    out, counts = [], Counter()
    for j in order:
        if len(out) >= k:
            break
        g = str(ind[j])
        if counts[g] >= cap:
            continue
        out.append(int(j))
        counts[g] += 1
    return out


def fmt(x, d=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


def main():
    t_all = time.time()

    # ---------------- 0. 日期可得性自检（诚实记录 1 日 lag） ----------------
    log("[0/6] 日期可得性自检 ...")
    cal = core.trading_calendar()
    val_cols = ["instrument", "TRADE_DATE", "PE_TTM", "PB_MRQ",
                "TOTAL_MARKET_CAP", "CLOSE_PRICE"]
    val = pd.read_parquet(os.path.join(FUND_DIR, "val.parquet"), columns=val_cols)
    fin_dates = pd.read_parquet(os.path.join(FUND_DIR, "fin.parquet"),
                                columns=["NOTICE_DATE", "REPORT_DATE"])
    nd = pd.to_datetime(fin_dates["NOTICE_DATE"], errors="coerce")
    rd = pd.to_datetime(fin_dates["REPORT_DATE"], errors="coerce")
    vdates = sorted(v for v in val["TRADE_DATE"].dropna().unique() if isinstance(v, str))
    assert cal[-1] == ASOF, "qlib day.txt 最后交易日不是 %s" % ASOF
    assert ASOF in vdates, "val.parquet 缺 %s" % ASOF
    assert nd.max() <= pd.Timestamp(ASOF), "fin NOTICE_DATE 越界（未来函数）"
    date_checks = {
        "qlib_day_txt_last": cal[-1],
        "val_parquet_trade_date_last": vdates[-1],
        "fin_parquet_notice_date_last": str(nd.max().date()),
        "fin_parquet_report_date_last": str(rd.max().date()),
        "notice_date_lag_days": (pd.Timestamp(ASOF) - nd.max()).days,
        "val_date_lag_days": 0,
        "note": ("val.parquet 已含 2026-11-27 估值/收盘价；fin.parquet 最新已公告 NOTICE_DATE "
                 "为 2026-11-26（1 个交易日 lag），2026-11-27 沿用最新已公告财报，"
                 "未使用任何 NOTICE_DATE>2026-11-27 或 REPORT_DATE 未来数据。"),
    }
    log("      qlib=%s val=%s fin_notice=%s (lag %d 日) fin_report=%s"
        % (cal[-1], vdates[-1], date_checks["fin_parquet_notice_date_last"],
           date_checks["notice_date_lag_days"], date_checks["fin_parquet_report_date_last"]))

    # ---------------- 1. 市值单位自检（必须先于分桶） ----------------
    log("[1/6] TOTAL_MARKET_CAP 单位自检（sh600519 / sh601398）...")
    vd = val[val["TRADE_DATE"] == ASOF].copy()
    vd["inst"] = vd["instrument"].str.lower()
    vmap = vd.set_index("inst")
    unit_rows = {}
    for inst, label in (("sh600519", "贵州茅台"), ("sh601398", "工商银行")):
        r = vmap.loc[inst] if inst in vmap.index else None
        unit_rows[inst] = {
            "name": label,
            "TOTAL_MARKET_CAP_raw": fmt(float(r["TOTAL_MARKET_CAP"]), 2) if r is not None else None,
            "cap_yi_if_yuan": fmt(float(r["TOTAL_MARKET_CAP"]) / 1e8, 2) if r is not None else None,
            "cap_yi_if_10k_yuan": fmt(float(r["TOTAL_MARKET_CAP"]) / 1e4, 2) if r is not None else None,
            "cap_yi_if_100m_yuan": fmt(float(r["TOTAL_MARKET_CAP"]), 2) if r is not None else None,
            "CLOSE_PRICE_val": fmt(float(r["CLOSE_PRICE"]), 4) if r is not None else None,
            "CLOSE_qlib_raw": fmt(qlib_raw_close(inst, ASOF), 4),
        }
    m_cap = unit_rows["sh600519"]["cap_yi_if_yuan"]
    i_cap = unit_rows["sh601398"]["cap_yi_if_yuan"]
    assert m_cap is not None and 15000 <= m_cap <= 22000, "茅台市值单位异常: %s" % m_cap
    assert i_cap is not None and 25000 <= i_cap <= 40000, "工行市值单位异常: %s" % i_cap
    assert abs(unit_rows["sh600519"]["CLOSE_PRICE_val"]
               - unit_rows["sh600519"]["CLOSE_qlib_raw"]) < 0.02
    assert abs(unit_rows["sh601398"]["CLOSE_PRICE_val"]
               - unit_rows["sh601398"]["CLOSE_qlib_raw"]) < 0.02
    unit_check = {
        "conclusion": "TOTAL_MARKET_CAP 单位为元(yuan)；亿元 = cap / 1e8",
        "evidence": unit_rows,
        "price_conclusion": "val.CLOSE_PRICE == qlib close/factor，为真实 RMB 未复权价",
    }
    log("      茅台 %.1f 亿元 / 工行 %.1f 亿元 -> 单位=元；收盘价 val 与 qlib 复权因子一致" % (m_cap, i_cap))

    # ---------------- 2. 构建扩展至 2026-11-27 的 Context（只读复用） ----------------
    log("[2/6] 构建 PIT-1800 Context（扩展至 %s，只读复用 core/v3/v4）..." % ASOF)
    old_end = core.PIT_END
    core.PIT_END = ASOF
    try:
        cx = core.Context()
        panels, block, audit = v4.build_fund_panels(cx)
        pv, _pv_diag = v3.build_scores(cx)
    finally:
        core.PIT_END = old_end
    base = pv["base"]
    t = cx.dates.index(ASOF)
    t26 = cx.dates.index(OVERLAP)
    N = cx.N

    # ---------------- 3. 与 V4_Fund_Filter_Base 在 2026-11-26 的精确一致性 ----------------
    log("[3/6] 与 V4_Fund_Filter_Base 在 %s 的精确一致性校验 ..." % OVERLAP)
    mask26 = cx.pool[t26] & np.isfinite(base[t26]) & (~block[t26])   # V4 原始 mask（无 ST 叠加）
    order26, _ = rank_indexes(base[t26], mask26)
    my26 = cap_top(order26, cx.ind, TOPK)
    v4_sim = v4.V4Sim(cx, "consistency_check", base, block=block)
    sell26, v4_buy26 = v4_sim.select(t26, {})
    assert sell26 == [], "V4 一致性校验：空持仓不应产生卖单"
    assert v4_buy26 == my26, "V4 一致性校验失败：%s vs %s" % (v4_buy26, my26)
    consistency = {
        "overlap_date": OVERLAP,
        "v4_select_top20": [cx.insts[j] for j in v4_buy26],
        "my_select_top20": [cx.insts[j] for j in my26],
        "exact_match": True,
        "method": "对本脚本 base/block 直接调用 v4.V4Sim.select(2026-11-26, holdings={})，"
                  "与脚本自身 Top20+行业帽=2 选股逐一下标比对",
        "note": "一致性比较使用 V4 原始 mask（未叠加 ST）；ST 过滤是本快照附加的显式风控层。",
    }
    log("      %s Top20 与 V4Sim.select 完全一致（%d 支）" % (OVERLAP, len(v4_buy26)))

    # ---------------- 4. 元数据 / 行业 / ST ----------------
    log("[4/6] 组装名称、行业、ST 标记与个股指标 ...")
    meta = pd.read_csv(os.path.join(BASE_DIR, "data", "stock_meta.csv"),
                       dtype=str, encoding="utf-8-sig").set_index("code")
    names, sw2, sw1, st = [], [], [], []
    for inst in cx.insts:
        code = inst[2:]
        nm = str(meta["name"].get(code, ""))
        ind2 = str(meta["industry"].get(code, ""))
        if nm in ("", "nan", "None"):
            nm = code
        if ind2 in ("", "nan", "None"):
            ind2 = "未知"
        names.append(nm)
        sw2.append(ind2)
        sw1.append(SW1_MAP.get(ind2, "未知"))
        st.append(is_st_name(nm))
    st = np.array(st, dtype=bool)
    st_in_pool = int((st & cx.pool[t] & np.isfinite(base[t]) & (~block[t])).sum())

    # ---------- 全截面名次（纯 V4 mask + ST 叠加） ----------
    eligible = cx.pool[t] & np.isfinite(base[t]) & (~block[t]) & (~st)
    order, ranks = rank_indexes(base[t], eligible)

    # ---------- 收益率 / 波动（与策略同口径：qlib 复权收盘价） ----------
    idx, cols = pd.Index(cx.dates), pd.Index(cx.insts)
    cdf = pd.DataFrame(cx.close, index=idx, columns=cols)
    ret = cdf.pct_change(fill_method=None)
    std60 = ret.rolling(60, min_periods=core.MIN_VALID_DAYS_60).std()
    roc20 = cdf / cdf.shift(20) - 1.0
    roc120 = cdf / cdf.shift(120) - 1.0

    cap_raw = panels["TOTAL_MARKET_CAP"][t]
    vclose = vmap["CLOSE_PRICE"]
    qclose = np.array([qlib_raw_close(inst, ASOF) for inst in cx.insts], dtype=float)

    def make_record(j):
        inst = cx.insts[j]
        cv = vclose.get(inst, np.nan) if inst in vclose.index else np.nan
        qv = qclose[j]
        close = float(cv) if np.isfinite(cv) else float(qv)
        src = "val.CLOSE_PRICE" if np.isfinite(cv) else "qlib close/factor"
        cr = panels["ROEJQ"][t, j]
        zc = panels["ZCFZL"][t, j]
        pe = panels["PE_TTM"][t, j]
        pb = panels["PB_MRQ"][t, j]
        cp = cap_raw[j]
        rec = {
            "code": inst,
            "name": names[j],
            "sw1_industry": sw1[j],
            "sw2_industry": sw2[j],
            "market_cap_yi": fmt(cp / 1e8, 2) if np.isfinite(cp) else None,
            "market_cap_raw_yuan": fmt(cp, 2) if np.isfinite(cp) else None,
            "close_rmb_20261127": fmt(close, 4),
            "close_source": src,
            "qlib_raw_close_check": fmt(qv, 4),
            "ret20": fmt(roc20.iloc[t, j], 6),
            "ret120": fmt(roc120.iloc[t, j], 6),
            "vol60_ann": fmt(std60.iloc[t, j] * np.sqrt(TRADING_DAYS), 6),
            "roe_jq_pct": fmt(cr, 4),
            "zcfzl_pct": fmt(zc, 4),
            "pe_ttm": fmt(pe, 4),
            "pb_mrq": fmt(pb, 4),
            "v4_score": fmt(base[t, j], 8),
            "overall_rank": int(ranks[int(j)]),
        }
        return rec

    # ---------------- 5. 四组榜单 ----------------
    log("[5/6] 生成四组榜单 ...")
    overall_j = cap_top(order, cx.ind, TOPK, INDUSTRY_CAP)
    large_mask = eligible & np.isfinite(cap_raw) & (cap_raw >= CAP_LARGE)
    mid_mask = eligible & np.isfinite(cap_raw) & (cap_raw >= CAP_MID) & (cap_raw < CAP_LARGE)
    small_mask = eligible & np.isfinite(cap_raw) & (cap_raw > 0) & (cap_raw < CAP_MID)
    large_j = cap_top(rank_indexes(base[t], large_mask)[0], cx.ind, 10, INDUSTRY_CAP)
    mid_j = cap_top(rank_indexes(base[t], mid_mask)[0], cx.ind, 10, INDUSTRY_CAP)
    small_j = cap_top(rank_indexes(base[t], small_mask)[0], cx.ind, 10, INDUSTRY_CAP)

    def bucket(desc, js, extra):
        return {
            "description": desc,
            "n_eligible_universe": int(eligible.sum()),
            **extra,
            "stocks": [make_record(j) for j in js],
        }

    buckets = {
        "overall_champion_top20": bucket(
            "纯 V4_Fund_Filter_Base 名次（含行业帽=2，行业帽口径=stock_meta 申万二级，与 V4 一致）",
            overall_j, {"industry_cap": INDUSTRY_CAP,
                        "industry_cap_basis": "stock_meta.csv 申万二级（cx.ind），非 Sw1",
                        "st_overlay": True}),
        "large_cap_top10": bucket(
            "TOTAL_MARKET_CAP >= 500 亿元（元 / 1e8）", large_j,
            {"threshold_yi": [500, None], "industry_cap": INDUSTRY_CAP}),
        "mid_cap_top10": bucket(
            "150 亿元 <= TOTAL_MARKET_CAP < 500 亿元", mid_j,
            {"threshold_yi": [150, 500], "industry_cap": INDUSTRY_CAP}),
        "small_cap_top10": bucket(
            "TOTAL_MARKET_CAP < 150 亿元，仍限于 PIT-1800 liquid universe", small_j,
            {"threshold_yi": [0, 150], "industry_cap": INDUSTRY_CAP}),
    }

    # ---------------- 6. 验证 + 写报告 ----------------
    log("[6/6] 验证零 NaN / 价格市值合理性 + 写报告 ...")
    all_recs = [r for b in buckets.values() for r in b["stocks"]]
    numeric_keys = ["market_cap_yi", "close_rmb_20261127", "ret20", "ret120",
                    "vol60_ann", "roe_jq_pct", "zcfzl_pct", "pe_ttm", "pb_mrq",
                    "v4_score", "overall_rank"]
    n_nan = sum(1 for r in all_recs for k in numeric_keys if r.get(k) is None)
    assert n_nan == 0, "推荐股存在 NaN/缺失字段: %d" % n_nan
    for r in all_recs:
        assert 1 <= r["overall_rank"] <= int(eligible.sum())
        assert 0 < r["market_cap_yi"] < 100000
        assert 0 < r["close_rmb_20261127"] < 10000
        if np.isfinite(r["qlib_raw_close_check"]):
            assert abs(r["close_rmb_20261127"] - r["qlib_raw_close_check"]) < 0.02
    # 四个榜单是重叠筛选，同一股票可同时进入多个榜单；仅要求每个榜单内部无重复
    for bk, b in buckets.items():
        codes = [s["code"] for s in b["stocks"]]
        assert len(set(codes)) == len(codes), "榜单 %s 内部出现重复股票" % bk

    results = {
        "meta": {
            "task": "最新交易日纯股票冠军 V4_Fund_Filter_Base 选股快照",
            "python": sys.executable,
            "as_of": ASOF,
            "universe": "csi300+csi500+csi1000 完整历史记录（严格 PIT-1800）+ 四道量价门控",
            "score": "base = (rank_pct(-STD60) + rank_pct(ROC120-ROC20))/2（与 V4 冠军逐行一致）",
            "fund_filter": audit["fund_filter"]["rule"],
            "st_filter": "名称含 ST / *ST / PT / 退 剔除（build_universe.is_delisted_name 同口径）",
            "industry": "Sw1 = stock_meta 申万二级经 run_pit_v5_ml_neutral.SW1_MAP 映射 31 类；"
                        "行业帽=2 使用 V4 原始申万二级",
            "execution": "仅为选股快照，不涉及成交/成本；名次为 T 日收盘截面",
            "pit_audit": audit,
            "runtime_seconds": round(time.time() - t_all, 1),
        },
        "date_checks": date_checks,
        "unit_and_price_check": unit_check,
        "consistency_with_v4_20261126": consistency,
        "coverage": {
            "n_historical_stocks": cx.N,
            "n_in_pool_on_asof": int(cx.pool[t].sum()),
            "n_eligible_after_all_filters_on_asof": int(eligible.sum()),
            "n_st_names_excluded_from_v4_eligible_on_asof": st_in_pool,
            "n_financial_blocked_on_asof": int((block[t] & cx.pool[t]).sum()),
        },
        "verification": {
            "zero_nan_in_recommendations": n_nan == 0,
            "n_recommendation_records": len(all_recs),
            "moutai_cap_yi": m_cap,
            "icbc_cap_yi": i_cap,
            "unit_is_yuan": True,
            "close_is_real_rmb": True,
            "v4_overlap_exact_match": True,
            "no_duplicate_codes_within_each_bucket": True,
        },
        "buckets": buckets,
    }
    clean = sanitize(results)
    jpath = os.path.join(REPORT_DIR, "latest_picks_20261127.json")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)
    write_markdown(clean, os.path.join(REPORT_DIR, "latest_picks_20261127.md"))
    log("saved %s / %s" % (jpath, os.path.join(REPORT_DIR, "latest_picks_20261127.md")))

    print("\n===== 2026-11-27 快照摘要 =====")
    for k, b in buckets.items():
        print("%-26s %d 支 | 首位 %s %s (score %.6f, rank %d)" % (
            k, len(b["stocks"]), b["stocks"][0]["code"], b["stocks"][0]["name"],
            b["stocks"][0]["v4_score"], b["stocks"][0]["overall_rank"]))
    print("验证: %s" % clean["verification"])
    log("ALL DONE in %.1fs" % (time.time() - t_all))


def write_markdown(r, path):
    L = []
    L.append("# 最新交易日选股快照 — V4_Fund_Filter_Base（2026-11-27）\n")
    dc = r["date_checks"]
    L.append("> 口径：score = `(-STD60 + (ROC120-ROC20))/2` 截面分位，PIT-1800 liquid universe，"
             "PIT 基本面排雷（NOTICE_DATE ≤ T）+ ST 剔除。名次为 2026-11-27 收盘截面，非成交建议。\n")
    L.append("## 数据日期与口径\n")
    L.append("| 项目 | 值 |\n|---|---|\n")
    L.append("| qlib day.txt 最后交易日 | %s |\n" % dc["qlib_day_txt_last"])
    L.append("| val.parquet 最后 TRADE_DATE | %s |\n" % dc["val_parquet_trade_date_last"])
    L.append("| fin.parquet 最后 NOTICE_DATE | %s |\n" % dc["fin_parquet_notice_date_last"])
    L.append("| fin.parquet 最后 REPORT_DATE | %s |\n" % dc["fin_parquet_report_date_last"])
    L.append("| 基本面 lag | %d 个交易日（2026-11-27 沿用 2026-11-26 最新已公告财报） |\n"
             % dc["notice_date_lag_days"])
    L.append("| 单位 / 价格 | TOTAL_MARKET_CAP 单位为**元**（亿元=cap/1e8）；"
             "收盘价取 val.CLOSE_PRICE，= qlib close/factor，真实 RMB |\n\n")
    uc = r["unit_and_price_check"]["evidence"]
    L.append("市值/价格锚点：贵州茅台(sh600519) %.1f 亿元 / %.2f 元；"
             "工商银行(sh601398) %.1f 亿元 / %.2f 元。\n" % (
                 uc["sh600519"]["cap_yi_if_yuan"], uc["sh600519"]["CLOSE_PRICE_val"],
                 uc["sh601398"]["cap_yi_if_yuan"], uc["sh601398"]["CLOSE_PRICE_val"]))
    cc = r["consistency_with_v4_20261126"]
    L.append("与 V4_Fund_Filter_Base 在 2026-11-26 重叠日选股 **精确一致**（Top20 逐支比对，"
             "exact_match=%s）。\n" % cc["exact_match"])
    cov = r["coverage"]
    L.append("当日 PIT-1800 在池 %d 支，全过滤后合格 %d 支，"
             "ST 额外剔除 %d 支，基本面排雷 %d 支。\n" % (
                 cov["n_in_pool_on_asof"], cov["n_eligible_after_all_filters_on_asof"],
                 cov["n_st_names_excluded_from_v4_eligible_on_asof"],
                 cov["n_financial_blocked_on_asof"]))

    hdr = ("| 榜单序 | 代码 | 名称 | Sw1行业 | 市值(亿元) | 收盘价(元) | 20d收益 | 120d收益 | "
           "60d年化波动 | ROEJQ(%) | ZCFZL(%) | PE_TTM | PB_MRQ | V4_score | 总排名 |\n"
           "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    titles = {
        "overall_champion_top20": "1)  Overall Champion Top 20（行业帽=2，按申万二级）",
        "large_cap_top10": "2)  Large-Cap Top 10（≥500 亿元）",
        "mid_cap_top10": "3)  Mid-Cap Top 10（150~500 亿元）",
        "small_cap_top10": "4)  Small-Cap Top 10（<150 亿元，限 PIT-1800）",
    }
    for key, title in titles.items():
        b = r["buckets"][key]
        L.append("## %s\n" % title)
        L.append(b["description"] + "\n")
        L.append(hdr)
        for i, s in enumerate(b["stocks"], 1):
            L.append("| %d | %s | %s | %s | %.2f | %.2f | %.2f%% | %.2f%% | %.2f%% | "
                     "%.2f | %.2f | %.2f | %.2f | %.6f | %d |\n" % (
                         i, s["code"], s["name"], s["sw1_industry"], s["market_cap_yi"],
                         s["close_rmb_20261127"], 100 * s["ret20"], 100 * s["ret120"],
                         100 * s["vol60_ann"], s["roe_jq_pct"], s["zcfzl_pct"],
                         s["pe_ttm"], s["pb_mrq"], s["v4_score"], s["overall_rank"]))
        L.append("\n")
    v = r["verification"]
    L.append("## 验证\n")
    L.append("- 推荐记录零 NaN/缺失字段：**%s**（共 %d 条）\n" % (
        v["zero_nan_in_recommendations"], v["n_recommendation_records"]))
    L.append("- 真实 RMB 价格与市值（茅台 %.1f 亿元 / 工行 %.1f 亿元）：**%s**\n" % (
        v["moutai_cap_yi"], v["icbc_cap_yi"], v["unit_is_yuan"] and v["close_is_real_rmb"]))
    L.append("- 与 V4 在 2026-11-26 精确一致：**%s**；每个榜单内部无重复代码：**%s**\n" % (
        v["v4_overlap_exact_match"], v["no_duplicate_codes_within_each_bucket"]))
    L.append("- 风险：fin 基本面滞后 1 个交易日；ST 名单基于本地 stock_meta.csv，"
             "可能与交易所实时状态有差异；行业帽口径为申万二级（与 V4 一致），"
             "表中 Sw1 仅用于展示。\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(L)


if __name__ == "__main__":
    main()
