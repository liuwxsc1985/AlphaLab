"""
Step 3: Render Interactive HTML Research Report for Orca Inline Visual + Standalone Browser
Reads: <CTA_DIR>/backtest_results.json
Writes:
  - <ORCA_CHAT_SCRATCH_DIR>\\equity-cta-ablation-2026.html
  - <CTA_DIR>/equity-cta-ablation-2026.html
"""

import json
import os
from pathlib import Path

WORK_DIR = Path(os.environ.get("ALPHALAB_CTA_DIR", "data/cta_workbench"))
RES_JSON = WORK_DIR / "backtest_results.json"
SCRATCH_DIR = Path(os.environ.get("ORCA_CHAT_SCRATCH_DIR", str(WORK_DIR)))
OUT_NAME = "equity-cta-ablation-2026.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>股期联动 CTA 实验台 — 严格样本外消融回测报表</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--background, #ffffff);
    color: var(--foreground, #171717);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif);
    font-size: 13px;
    line-height: 1.5;
  }
  .hdr {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
    padding-bottom: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--border, #e5e7eb);
  }
  .hdr h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  .hdr .sub {
    margin: 4px 0 0;
    color: var(--muted-foreground, #64748b);
    font-size: 12px;
  }
  .pill-group {
    display: inline-flex;
    gap: 4px;
    background: var(--muted, #f1f5f9);
    padding: 3px;
    border-radius: var(--radius, 8px);
    border: 1px solid var(--border, #e2e8f0);
  }
  .pill {
    border: none;
    background: transparent;
    color: var(--muted-foreground, #475569);
    padding: 5px 10px;
    border-radius: calc(var(--radius, 8px) - 2px);
    cursor: pointer;
    font-size: 12px;
    font-weight: 500;
    transition: all 0.15s ease;
  }
  .pill:hover {
    background: var(--accent, #e2e8f0);
    color: var(--accent-foreground, #0f172a);
  }
  .pill.active {
    background: var(--primary, #2563eb);
    color: var(--primary-foreground, #ffffff);
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }
  .kpi-card {
    background: var(--card, #f8fafc);
    color: var(--card-foreground, #171717);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 8px);
    padding: 12px 14px;
  }
  .kpi-card .k-title {
    font-size: 11px;
    color: var(--muted-foreground, #64748b);
    margin-bottom: 4px;
    display: flex;
    justify-content: space-between;
  }
  .kpi-card .k-val {
    font-size: 20px;
    font-weight: 700;
    font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);
  }
  .kpi-card .k-sub {
    font-size: 11px;
    color: var(--muted-foreground, #64748b);
    margin-top: 3px;
    font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace);
  }
  .panel {
    background: var(--card, #f8fafc);
    color: var(--card-foreground, #171717);
    border: 1px solid var(--border, #e2e8f0);
    border-radius: var(--radius, 8px);
    padding: 16px;
    margin-bottom: 14px;
  }
  .panel-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }
  .panel-hdr h2 {
    margin: 0;
    font-size: 14px;
    font-weight: 600;
  }
  .chart-wrap {
    position: relative;
    height: 290px;
    width: 100%;
  }
  .chart-wrap.sm {
    height: 185px;
  }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 14px;
  }
  .tbl-wrap {
    overflow-x: auto;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    padding: 7px 8px;
    border-bottom: 1px solid var(--border, #e2e8f0);
    text-align: right;
    white-space: nowrap;
  }
  th:first-child, td:first-child {
    text-align: left;
    position: sticky;
    left: 0;
    background: var(--card, #f8fafc);
  }
  th {
    font-weight: 600;
    color: var(--muted-foreground, #64748b);
    font-size: 11px;
  }
  tr.hl td {
    font-weight: 600;
    background: color-mix(in srgb, var(--primary, #2563eb) 8%, transparent);
  }
  .pos { color: #16a34a; }
  .neg { color: #dc2626; }
  .badge {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 600;
    background: var(--secondary, #e2e8f0);
    color: var(--secondary-foreground, #0f172a);
  }
  .hm-cell {
    border-radius: 3px;
    padding: 4px 5px;
    text-align: center;
    font-family: var(--font-mono, ui-monospace, monospace);
    font-size: 11px;
  }
  .note {
    font-size: 11px;
    color: var(--muted-foreground, #64748b);
    margin-top: 8px;
  }
</style>
</head>
<body>

<div class="hdr">
  <div>
    <h1>股期联动 CTA 实验台 · 严格样本外消融回测</h1>
    <p class="sub" id="meta-line"></p>
  </div>
  <div class="pill-group" id="period-tabs">
    <button class="pill active" data-period="full">全样本 2010–2026.06</button>
    <button class="pill" data-period="is">样本内 2010–2021</button>
    <button class="pill" data-period="oos">样本外 2022–2026.06</button>
  </div>
</div>

<div class="kpi-grid" id="kpi-grid"></div>

<div class="panel">
  <div class="panel-hdr">
    <h2>净值曲线对比（虚线分界：2022-01 样本外起点）</h2>
    <div class="pill-group" id="scale-tabs">
      <button class="pill active" data-scale="linear">线性坐标</button>
      <button class="pill" data-scale="logarithmic">对数坐标</button>
    </div>
  </div>
  <div class="chart-wrap"><canvas id="navChart"></canvas></div>
  <div class="chart-wrap sm" style="margin-top:12px;"><canvas id="ddChart"></canvas></div>
</div>

<div class="panel">
  <div class="panel-hdr">
    <h2>消融实验核心指标对比</h2>
    <span class="badge" id="period-badge">Full: 2010–2026.06</span>
  </div>
  <div class="tbl-wrap"><table id="metrics-table"></table></div>
  <div class="note">注：全部策略均采用严格 T+1 开盘成交（adj_open 隔日开盘收益）、单边 4 bps 手续费+滑点（双边 8 bps）+ 3 bps 换月成本、10% 目标波动率（60 日因果滚动缩放）。Crisis 月均收益 = 沪深300单月跌幅超 -3% 时的策略月均收益。</div>
</div>

<div class="panel">
  <div class="panel-hdr">
    <h2>分年度收益率热力表（%）</h2>
    <span class="badge">右侧 2022–2026 为严格样本外</span>
  </div>
  <div class="tbl-wrap"><table id="yearly-table"></table></div>
</div>

<div class="grid-2">
  <div class="panel">
    <div class="panel-hdr">
      <h2>跨市场因子 Rank IC / ICIR（商品池周频）</h2>
      <span class="badge">T+1 开盘后 5日 / 20日收益</span>
    </div>
    <div class="tbl-wrap"><table id="ic-table"></table></div>
  </div>
  <div class="panel">
    <div class="panel-hdr">
      <h2>手续费与滑点敏感性检验（单边 bps）</h2>
      <span class="badge">0 / 4 / 8 / 12 bps</span>
    </div>
    <div class="tbl-wrap"><table id="cost-table"></table></div>
  </div>
</div>

<div class="panel">
  <div class="panel-hdr">
    <h2>板块累计收益归因对比（S3 纯商品基线 vs S6a 纯期货全资产 vs S6b 股期债宏观联动）</h2>
  </div>
  <div class="chart-wrap sm" style="height:230px;"><canvas id="sectorChart"></canvas></div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;

const cssVar = (name, fb) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fb;
const PALETTE = {
  S6b_AllAsset_EqMacro: cssVar('--chart-1', '#2563eb'),
  S6a_AllAsset_Pure: '#0ea5e9',
  S3_Comm_Pure_Blend: cssVar('--chart-2', '#16a34a'),
  S5_Comm_EquityEnhanced: cssVar('--chart-3', '#d97706'),
  S2_Comm_Carry_XSMOM: '#0891b2',
  S1_Comm_TSMOM: '#64748b',
  S4_Comm_EquityChain: cssVar('--chart-4', '#9333ea'),
  CSI300: cssVar('--chart-5', '#ef4444'),
};
const STRAT_ORDER = [
  'S6b_AllAsset_EqMacro',
  'S6a_AllAsset_Pure',
  'S3_Comm_Pure_Blend',
  'S5_Comm_EquityEnhanced',
  'S2_Comm_Carry_XSMOM',
  'S1_Comm_TSMOM',
  'S4_Comm_EquityChain',
  'CSI300',
];

const m = DATA.meta;
document.getElementById('meta-line').textContent =
  `区间 ${m.start_date} ~ ${m.end_date} | IS ≤${m.is_end} · OOS ≥${m.oos_start} | 动态流动性池 ${m.eligible_min}~${m.eligible_max} 品种 (中位 ${m.eligible_median}) | 目标波动 ${m.target_vol_pct}% | 商品/股指 ${m.tc_bps_oneway}bps · 国债 ${m.bond_tc_bps}bps · 换月 ${m.roll_bps}bps · 调仓缓冲 ${m.deadband_pct}%`;

let currentPeriod = 'full';
let currentScale = 'linear';
let navChartObj = null;
let ddChartObj = null;

function fmtPct(v, plus=true) {
  if (v === undefined || v === null) return '-';
  return (plus && v > 0 ? '+' : '') + v.toFixed(2) + '%';
}

function renderKPIs(period) {
  const s3 = DATA.strategies.S3_Comm_Pure_Blend[period];
  const s6a = DATA.strategies.S6a_AllAsset_Pure[period];
  const s6b = DATA.strategies.S6b_AllAsset_EqMacro[period];
  const csi = DATA.strategies.CSI300[period];
  const diffMacro = (s6b.sharpe - s6a.sharpe);
  const cards = [
    {
      t: 'S6b 股期债宏观联动 CTA', tag: '最优组合',
      v: s6b.sharpe.toFixed(2),
      sub: `年化 ${fmtPct(s6b.cagr)} · 回撤 ${fmtPct(s6b.max_dd, false)} · Calmar ${s6b.calmar.toFixed(2)}`,
      cls: s6b.sharpe >= 0.8 ? 'pos' : ''
    },
    {
      t: '相对 S6a 纯期货全资产', tag: 'A股宏观增量',
      v: `${diffMacro >= 0 ? '+' : ''}${diffMacro.toFixed(2)}`,
      sub: `S6a 夏普 ${s6a.sharpe.toFixed(2)} · 年化 ${fmtPct(s6a.cagr)} · 回撤 ${fmtPct(s6a.max_dd, false)}`,
      cls: diffMacro >= 0 ? 'pos' : 'neg'
    },
    {
      t: 'S3 纯商品综合基线', tag: '纯商品标杆',
      v: s3.sharpe.toFixed(2),
      sub: `年化 ${fmtPct(s3.cagr)} · 回撤 ${fmtPct(s3.max_dd, false)} · 波动 ${s3.ann_vol.toFixed(1)}%`,
      cls: ''
    },
    {
      t: '危机 Alpha (沪深300跌>3%月)', tag: '股市对冲',
      v: fmtPct(s6b.crisis_month_avg),
      sub: `S6b与沪深300相关 ${s6b.corr_csi300.toFixed(2)} · 沪深300夏普 ${csi.sharpe.toFixed(2)}`,
      cls: s6b.crisis_month_avg > 0 ? 'pos' : 'neg'
    },
  ];
  document.getElementById('kpi-grid').innerHTML = cards.map(c => `
    <div class="kpi-card">
      <div class="k-title"><span>${c.t}</span><span class="badge">${c.tag}</span></div>
      <div class="k-val ${c.cls}">${c.v}</div>
      <div class="k-sub">${c.sub}</div>
    </div>
  `).join('');
}

function renderMetricsTable(period) {
  const labels = { full: '全样本 2010–2026.06', is: '样本内 2010–2021', oos: '样本外 2022–2026.06' };
  document.getElementById('period-badge').textContent = labels[period];
  let html = `<thead><tr>
    <th>策略</th><th>年化收益</th><th>年化波动</th><th>夏普</th><th>Sortino</th>
    <th>最大回撤</th><th>Calmar</th><th>月胜率</th><th>年化换手</th><th>年化费耗</th><th>沪深300相关</th><th>危机月均</th>
  </tr></thead><tbody>`;
  for (const sid of STRAT_ORDER) {
    const info = DATA.strategies[sid];
    const x = info[period];
    const hl = (sid === 'S6b_AllAsset_EqMacro' || sid === 'S3_Comm_Pure_Blend') ? 'hl' : '';
    html += `<tr class="${hl}">
      <td><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${PALETTE[sid]};margin-right:6px;"></span>${info.label}</td>
      <td class="${x.cagr >= 0 ? 'pos' : 'neg'}">${fmtPct(x.cagr)}</td>
      <td>${x.ann_vol.toFixed(2)}%</td>
      <td><b>${x.sharpe.toFixed(2)}</b></td>
      <td>${x.sortino.toFixed(2)}</td>
      <td class="neg">${fmtPct(x.max_dd, false)}</td>
      <td>${x.calmar.toFixed(2)}</td>
      <td>${x.win_month.toFixed(1)}%</td>
      <td>${x.ann_turnover.toFixed(1)}x</td>
      <td>${x.ann_cost_pct.toFixed(2)}%</td>
      <td>${x.corr_csi300.toFixed(3)}</td>
      <td class="${x.crisis_month_avg >= 0 ? 'pos' : 'neg'}">${fmtPct(x.crisis_month_avg)}</td>
    </tr>`;
  }
  html += '</tbody>';
  document.getElementById('metrics-table').innerHTML = html;
}

function renderYearlyTable() {
  const years = Object.keys(DATA.strategies.S3_Comm_Pure_Blend.yearly).sort();
  let html = `<thead><tr><th>策略</th>${years.map(y => `<th>${y}${Number(y)>=2022?'*':''}</th>`).join('')}</tr></thead><tbody>`;
  for (const sid of STRAT_ORDER) {
    const info = DATA.strategies[sid];
    html += `<tr><td>${info.label}</td>`;
    for (const y of years) {
      const v = info.yearly[y];
      if (v === undefined) { html += '<td>-</td>'; continue; }
      const intensity = Math.min(Math.abs(v) / 28, 0.42);
      const bg = v >= 0 ? `rgba(22,163,74,${intensity.toFixed(2)})` : `rgba(220,38,38,${intensity.toFixed(2)})`;
      html += `<td><div class="hm-cell" style="background:${bg}">${v > 0 ? '+' : ''}${v.toFixed(1)}</div></td>`;
    }
    html += '</tr>';
  }
  html += '</tbody>';
  document.getElementById('yearly-table').innerHTML = html;
}

function renderICAndCost() {
  let icHtml = `<thead><tr><th>因子</th><th>区间</th><th>5日 IC</th><th>5日 ICIR</th><th>20日 IC</th><th>20日 ICIR</th></tr></thead><tbody>`;
  for (const r of DATA.factor_ic) {
    if (r.period === 'Full (2010-2026)') continue;
    icHtml += `<tr>
      <td>${r.factor}</td>
      <td><span class="badge">${r.period.startsWith('IS') ? 'IS' : 'OOS'}</span></td>
      <td class="${r.ic_5d >= 0 ? 'pos' : 'neg'}">${r.ic_5d.toFixed(4)}</td>
      <td>${r.icir_5d.toFixed(2)}</td>
      <td class="${r.ic_20d >= 0 ? 'pos' : 'neg'}">${r.ic_20d.toFixed(4)}</td>
      <td>${r.icir_20d.toFixed(2)}</td>
    </tr>`;
  }
  icHtml += '</tbody>';
  document.getElementById('ic-table').innerHTML = icHtml;

  let cHtml = `<thead><tr><th>策略</th><th>单边bps</th><th>全样本年化</th><th>全样本夏普</th><th>OOS年化</th><th>OOS夏普</th><th>年费耗</th></tr></thead><tbody>`;
  for (const r of DATA.cost_sensitivity) {
    const shortName = DATA.strategies[r.strategy].label.split(' ')[0];
    cHtml += `<tr class="${r.tc_bps === 4 ? 'hl' : ''}">
      <td>${shortName}</td>
      <td>${r.tc_bps}</td>
      <td class="${r.full_cagr >= 0 ? 'pos' : 'neg'}">${fmtPct(r.full_cagr)}</td>
      <td><b>${r.full_sharpe.toFixed(2)}</b></td>
      <td class="${r.oos_cagr >= 0 ? 'pos' : 'neg'}">${fmtPct(r.oos_cagr)}</td>
      <td><b>${r.oos_sharpe.toFixed(2)}</b></td>
      <td>${r.ann_cost_pct.toFixed(2)}%</td>
    </tr>`;
  }
  cHtml += '</tbody>';
  document.getElementById('cost-table').innerHTML = cHtml;
}

function renderCharts() {
  const dates = DATA.weekly_dates;
  const oosIdx = dates.findIndex(d => d >= '2022-01-01');
  const gridCol = cssVar('--border', '#e2e8f0');
  const txtCol = cssVar('--muted-foreground', '#64748b');

  const oosLinePlugin = {
    id: 'oosDivider',
    afterDatasetsDraw(chart) {
      if (oosIdx < 0) return;
      const { ctx, chartArea: { top, bottom }, scales: { x } } = chart;
      const xPos = x.getPixelForValue(oosIdx);
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = txtCol;
      ctx.lineWidth = 1.2;
      ctx.moveTo(xPos, top);
      ctx.lineTo(xPos, bottom);
      ctx.stroke();
      ctx.fillStyle = txtCol;
      ctx.font = '11px sans-serif';
      ctx.fillText('OOS →', xPos + 5, top + 13);
      ctx.restore();
    }
  };

  const navDatasets = [
    'S6b_AllAsset_EqMacro',
    'S6a_AllAsset_Pure',
    'S3_Comm_Pure_Blend',
    'S5_Comm_EquityEnhanced',
    'S4_Comm_EquityChain',
    'CSI300',
  ].map(sid => ({
    label: DATA.strategies[sid].label,
    data: DATA.weekly_nav[sid],
    borderColor: PALETTE[sid],
    borderWidth: (sid === 'S6b_AllAsset_EqMacro' || sid === 'S3_Comm_Pure_Blend') ? 2.4 : 1.5,
    borderDash: sid === 'CSI300' ? [4, 3] : (sid === 'S6a_AllAsset_Pure' ? [3, 2] : []),
    pointRadius: 0,
    tension: 0.1,
  }));

  if (navChartObj) navChartObj.destroy();
  navChartObj = new Chart(document.getElementById('navChart'), {
    type: 'line',
    data: { labels: dates, datasets: navDatasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { position: 'top', labels: { color: txtCol, boxWidth: 14, font: { size: 11 } } } },
      scales: {
        x: { ticks: { maxTicksLimit: 10, color: txtCol }, grid: { display: false } },
        y: { type: currentScale, ticks: { color: txtCol }, grid: { color: gridCol } },
      }
    },
    plugins: [oosLinePlugin],
  });

  const ddDatasets = ['S6b_AllAsset_EqMacro', 'S6a_AllAsset_Pure', 'S3_Comm_Pure_Blend', 'CSI300'].map(sid => ({
    label: DATA.strategies[sid].label,
    data: DATA.weekly_dd[sid],
    borderColor: PALETTE[sid],
    backgroundColor: PALETTE[sid] + '18',
    borderWidth: 1.5,
    fill: sid === 'S6b_AllAsset_EqMacro',
    pointRadius: 0,
  }));

  if (ddChartObj) ddChartObj.destroy();
  ddChartObj = new Chart(document.getElementById('ddChart'), {
    type: 'line',
    data: { labels: dates, datasets: ddDatasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { maxTicksLimit: 10, color: txtCol }, grid: { display: false } },
        y: { ticks: { color: txtCol, callback: v => v + '%' }, grid: { color: gridCol } },
      }
    },
    plugins: [oosLinePlugin],
  });

  // Sector attribution bar chart
  const sectors = Object.keys(DATA.strategies.S6b_AllAsset_EqMacro.sector_attr);
  new Chart(document.getElementById('sectorChart'), {
    type: 'bar',
    data: {
      labels: sectors,
      datasets: [
        {
          label: 'S3 纯商品基线 (累计%)',
          data: sectors.map(s => +(DATA.strategies.S3_Comm_Pure_Blend.sector_attr[s].full_cum * 100).toFixed(1)),
          backgroundColor: PALETTE.S3_Comm_Pure_Blend + 'bb',
        },
        {
          label: 'S6a 纯期货全资产 (累计%)',
          data: sectors.map(s => +(DATA.strategies.S6a_AllAsset_Pure.sector_attr[s].full_cum * 100).toFixed(1)),
          backgroundColor: PALETTE.S6a_AllAsset_Pure + 'cc',
        },
        {
          label: 'S6b 股期债宏观联动 (累计%)',
          data: sectors.map(s => +(DATA.strategies.S6b_AllAsset_EqMacro.sector_attr[s].full_cum * 100).toFixed(1)),
          backgroundColor: PALETTE.S6b_AllAsset_EqMacro + 'cc',
        },
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'top', labels: { color: txtCol, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: txtCol }, grid: { display: false } },
        y: { ticks: { color: txtCol, callback: v => v + '%' }, grid: { color: gridCol } },
      }
    }
  });
}

document.querySelectorAll('#period-tabs .pill').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#period-tabs .pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentPeriod = btn.dataset.period;
    renderKPIs(currentPeriod);
    renderMetricsTable(currentPeriod);
  });
});

document.querySelectorAll('#scale-tabs .pill').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#scale-tabs .pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentScale = btn.dataset.scale;
    renderCharts();
  });
});

renderKPIs(currentPeriod);
renderMetricsTable(currentPeriod);
renderYearlyTable();
renderICAndCost();
renderCharts();
</script>
</body>
</html>
"""


def main():
    payload = json.loads(RES_JSON.read_text(encoding="utf-8"))
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_scratch = SCRATCH_DIR / OUT_NAME
    out_work = WORK_DIR / OUT_NAME
    out_scratch.write_text(html, encoding="utf-8")
    out_work.write_text(html, encoding="utf-8")
    print(f"Rendered HTML visual: {out_scratch} ({out_scratch.stat().st_size/1024:.1f} KB)")
    print(f"Standalone copy     : {out_work}")


if __name__ == "__main__":
    main()
