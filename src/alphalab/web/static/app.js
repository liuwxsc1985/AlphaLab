/* AlphaLab Light Theme Web Console Frontend */
(() => {
  const state = {
    view: "paper",
    factorRegistry: "mined",
    factorStatus: "all",
    factorQuery: "",
    factorsCache: [],
    activeStrategyFile: null,
    activeJobId: null,
    sseSource: null,
    selectedReport: null,
    modalFactorId: null,
    reportsList: [],
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits) + suffix;
  }

  function fmtSigned(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const n = Number(v);
    return (n > 0 ? "+" : "") + n.toFixed(digits) + suffix;
  }

  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), 3200);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `请求失败 (${res.status})`);
    return data;
  }

  // --- Navigation ---
  const VIEW_TITLES = {
    paper: "Plan 1B 全天候模拟盘",
    factors: "因子库与自动挖掘工坊",
    strategies: "声明式策略中心 (TOML)",
    ops: "数据管道与任务队列",
    reports: "研究报告归档中心",
  };

  function switchView(view) {
    state.view = view;
    $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    $$(".view-section").forEach((s) => s.classList.toggle("active", s.id === `view-${view}`));
    $("#view-title").textContent = VIEW_TITLES[view] || "AlphaLab";

    if (view === "paper") loadPaper();
    if (view === "factors") { loadMining(); loadFactors(); }
    if (view === "strategies") loadStrategies();
    if (view === "ops") { loadHealth(); loadJobs(); }
    if (view === "reports") loadReports();
  }

  // --- Health & Active Job Polling ---
  async function loadHealth() {
    try {
      const h = await api("/api/health");
      $("#health-rss").textContent = `${fmtNum(h.web_rss_mb, 1)} MB`;
      const dFree = h.disk?.d_free_gb ?? h.disk?.data_free_gb;
      $("#health-disk").textContent = dFree !== undefined ? `${fmtNum(dFree, 1)} GB` : "--";
      $("#health-dot").className = `dot ${h.disk_ok ? "dot-ok" : "dot-warn"}`;
      $("#topbar-meta").textContent = `行情截至 ${h.data_load_end || "--"} · PIT ${h.pit_daily?.year_range || "--"}`;

      // Ops cards
      $("#ops-pit-range").textContent = h.pit_daily?.year_range || "未构建";
      $("#ops-pit-meta").textContent = `${h.pit_daily?.file_count || 0} 个年度分区 · ${fmtNum(h.pit_daily?.size_mb, 1)} MB · 0 违规`;
      $("#ops-mkt-cnt").textContent = `${h.market_parquet_count || 0} 年`;
      $("#ops-load-end").textContent = `数据加载截止 ${h.data_load_end || "--"}`;
      $("#ops-mem-guard").textContent = `${h.mem_soft_gb}G / ${h.mem_hard_gb}G`;
      $("#ops-web-rss").textContent = `当前 Web 进程常驻 ${fmtNum(h.web_rss_mb, 1)} MB`;

      const aj = h.active_heavy_job;
      const engEl = $("#health-engine");
      const bar = $("#active-job-bar");
      if (aj) {
        engEl.textContent = "运行中";
        engEl.className = "pill pill-blue";
        bar.classList.remove("hidden");
        $("#active-job-title").textContent = aj.title;
        $("#active-job-meta").textContent = `PID ${aj.pid || "-"} · 峰值 RSS ${fmtNum(aj.peak_rss_mb, 1)} MB`;
        if (state.activeJobId !== aj.job_id) {
          state.activeJobId = aj.job_id;
          attachSSE(aj.job_id);
        }
      } else {
        engEl.textContent = "空闲";
        engEl.className = "pill pill-green";
        bar.classList.add("hidden");
      }
    } catch (err) {
      console.error(err);
    }
  }

  // --- Paper Trading View ---
  async function loadPaper() {
    try {
      const data = await api("/api/paper?subdir=plan1b_paper");
      const s = data.summary || {};

      $("#kpi-plan-nav").textContent = fmtNum(s.plan_nav, 4);
      $("#kpi-plan-ret").innerHTML = `累计收益 <strong class="${s.plan_return_pct >= 0 ? "pos" : "neg"}">${fmtSigned(s.plan_return_pct, 2, "%")}</strong> (${s.days || 0} 交易日)`;

      $("#kpi-ex-hs300").innerHTML = `<span class="${s.ex_hs300_pct >= 0 ? "pos" : "neg"}">${fmtSigned(s.ex_hs300_pct, 2, "%")}</span>`;
      $("#kpi-eq-mdd").textContent = `股票核 ${fmtSigned(s.eq_return_pct, 2, "%")} · 最大回撤 ${fmtNum(s.eq_mdd_pct, 2, "%")}`;

      $("#kpi-cvar").textContent = fmtNum(s.cvar_scale_exec, 3);
      $("#kpi-weq").textContent = `权益仓位 ${fmtNum((s.w_equity || 0) * 100, 1, "%")} · ${s.etf_status || "ETF正常"}`;

      $("#kpi-holdings").textContent = `${s.holding_count || 0} 只`;
      const capOk = (s.max_industry_count || 0) <= 5;
      $("#kpi-sw1").innerHTML = `单行业最多 <strong>${s.max_industry_count || 0}</strong> 只 · <span class="${capOk ? "pos" : "neg"}">${capOk ? "符合 SW1_Cap ≤ 5" : "超限"}</span>`;

      $("#nav-chart-range").textContent = `${s.start_date || "--"} 至 ${s.latest_date || "--"}（共 ${s.days || 0} 个交易日）`;
      const eqPct = Math.min(100, Math.max(0, (s.w_equity || 0) * 100));
      $("#exposure-fill").style.width = `${eqPct}%`;
      $("#exposure-val").textContent = `${fmtNum(eqPct, 1)}%`;

      renderNavChart(data.daily_nav || []);
      renderIndustryBars(data.industries || []);
      renderHoldings(data.holdings || [], s.latest_date);
      renderRebalances(data.rebalances || []);
    } catch (err) {
      toast(`加载模拟盘失败: ${err.message}`);
    }
  }

  function renderNavChart(series) {
    const box = $("#nav-chart-box");
    if (!series.length) {
      box.innerHTML = `<div class="muted" style="padding:40px;text-align:center;">暂无净值数据，请先点击「更新模拟盘」</div>`;
      return;
    }
    const W = 760, H = 250, padL = 52, padR = 20, padT = 18, padB = 30;
    const allVals = series.flatMap((d) => [d.eq_core_nav, d.plan_nav, d.hs300_nav]).filter((x) => Number.isFinite(x));
    let minV = Math.min(...allVals);
    let maxV = Math.max(...allVals);
    const span = Math.max(maxV - minV, 0.01);
    minV -= span * 0.12;
    maxV += span * 0.12;

    const xOf = (i) => padL + (series.length === 1 ? 0.5 : i / (series.length - 1)) * (W - padL - padR);
    const yOf = (v) => padT + ((maxV - v) / (maxV - minV)) * (H - padT - padB);
    const pathOf = (key) => series.map((d, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(d[key]).toFixed(1)}`).join(" ");

    // Grid lines
    let gridSvg = "";
    for (let k = 0; k <= 4; k++) {
      const val = minV + ((maxV - minV) * k) / 4;
      const y = yOf(val);
      gridSvg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
      gridSvg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b" font-family="monospace">${val.toFixed(3)}</text>`;
    }

    // X ticks
    const step = Math.max(1, Math.floor(series.length / 5));
    let xSvg = "";
    series.forEach((d, i) => {
      if (i % step === 0 || i === series.length - 1) {
        xSvg += `<text x="${xOf(i)}" y="${H - 8}" text-anchor="middle" font-size="11" fill="#64748b" font-family="monospace">${d.date.slice(5)}</text>`;
      }
    });

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="100%" style="display:block">
        ${gridSvg}
        ${xSvg}
        <path d="${pathOf("hs300_nav")}" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="5,4" />
        <path d="${pathOf("plan_nav")}" fill="none" stroke="#0284c7" stroke-width="2.4" />
        <path d="${pathOf("eq_core_nav")}" fill="none" stroke="#059669" stroke-width="2.4" />
        <line id="nav-hover-line" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="#cbd5e1" stroke-width="1" visibility="hidden" />
        <rect id="nav-hit-rect" x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="transparent" style="cursor:crosshair" />
      </svg>
      <div class="chart-tooltip hidden" id="nav-tooltip"></div>
    `;

    const hit = box.querySelector("#nav-hit-rect");
    const vline = box.querySelector("#nav-hover-line");
    const tip = box.querySelector("#nav-tooltip");

    hit.addEventListener("mousemove", (ev) => {
      const rect = box.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / rect.width) * W;
      const ratio = Math.min(1, Math.max(0, (relX - padL) / (W - padL - padR)));
      const idx = Math.round(ratio * (series.length - 1));
      const d = series[idx];
      if (!d) return;
      const cx = xOf(idx);
      vline.setAttribute("x1", cx);
      vline.setAttribute("x2", cx);
      vline.setAttribute("visibility", "visible");

      tip.innerHTML = `
        <div class="mono" style="font-weight:700;margin-bottom:4px">${esc(d.date)}</div>
        <div style="color:#059669">股票核: <strong class="mono">${fmtNum(d.eq_core_nav, 4)}</strong></div>
        <div style="color:#0284c7">Plan 1B: <strong class="mono">${fmtNum(d.plan_nav, 4)}</strong></div>
        <div style="color:#64748b">沪深300: <strong class="mono">${fmtNum(d.hs300_nav, 4)}</strong></div>
        <div class="muted" style="margin-top:3px">CVAR ${fmtNum(d.cvar_scale_exec, 2)} · 权益 ${fmtNum(d.w_equity * 100, 0)}%</div>
      `;
      tip.classList.remove("hidden");
      const leftPx = Math.min(rect.width - 180, Math.max(8, ev.clientX - rect.left + 12));
      tip.style.left = `${leftPx}px`;
      tip.style.top = "12px";
    });

    hit.addEventListener("mouseleave", () => {
      vline.setAttribute("visibility", "hidden");
      tip.classList.add("hidden");
    });
  }

  function renderIndustryBars(industries) {
    const el = $("#industry-bars");
    if (!industries.length) {
      el.innerHTML = `<div class="muted">暂无股票行业分布</div>`;
      return;
    }
    const maxCnt = Math.max(5, ...industries.map((i) => i.count));
    el.innerHTML = industries.slice(0, 8).map((i) => {
      const pct = Math.min(100, (i.count / maxCnt) * 100);
      const over = i.count > 5 ? "over" : "";
      return `
        <div class="ind-row">
          <span class="ind-name" title="${esc(i.industry)}">${esc(i.industry)}</span>
          <div class="ind-track"><div class="ind-fill ${over}" style="width:${pct}%"></div></div>
          <span class="ind-val mono">${i.count}只 · ${fmtNum(i.weight_pct, 1)}%</span>
        </div>
      `;
    }).join("");
  }

  function renderHoldings(holdings, latestDate) {
    $("#holdings-sub").textContent = `最新信号日 ${latestDate || "--"} · 共 ${holdings.length} 只标的`;
    const tbody = $("#holdings-table tbody");
    tbody.innerHTML = holdings.map((h) => `
      <tr>
        <td><span class="sym-tag ${h.asset_type === "ETF" ? "etf" : ""}">${esc(h.symbol)}</span></td>
        <td><strong>${esc(h.name)}</strong></td>
        <td><span class="pill ${h.asset_type === "ETF" ? "pill-blue" : "pill-gray"}">${esc(h.asset_type)}</span></td>
        <td>${esc(h.industry)}</td>
        <td class="num">${fmtNum(h.target_weight_pct, 2, "%")}</td>
        <td class="num">¥${Number(h.target_cny || 0).toLocaleString("zh-CN", { minimumFractionDigits: 0 })}</td>
        <td class="num">${h.ref_close_raw !== null ? fmtNum(h.ref_close_raw, 2) : "—"}</td>
        <td class="num">${h.est_shares_100lot !== null ? Number(h.est_shares_100lot).toLocaleString("zh-CN") : "—"}</td>
      </tr>
    `).join("");
  }

  function renderRebalances(rows) {
    const tbody = $("#rebalance-table tbody");
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted" style="text-align:center">暂无调仓记录</td></tr>`;
      return;
    }
    tbody.innerHTML = rows.map((r) => `
      <tr>
        <td class="mono">${esc(r.exec_date)}</td>
        <td class="mono muted">${esc(r.signal_date)}</td>
        <td><span class="pill pill-gray">T${r.tranche}</span></td>
        <td class="num">
          <span class="neg">-${r.n_sold}</span> / <span class="pos">+${r.n_bought}</span>
          ${r.n_blocked > 0 ? `/ <span class="pill pill-red">拦${r.n_blocked}</span>` : ""}
        </td>
        <td style="font-size:12px;color:#64748b">${esc(r.sold || "—")}</td>
        <td style="font-size:12px;color:#0f172a">${esc(r.bought || "—")}</td>
      </tr>
    `).join("");
  }

  // --- Factors & Mining View ---
  async function loadMining() {
    try {
      const data = await api("/api/mining");
      const s = data.summary || {};
      const tot = s.total || 0;
      const pct = (n) => (tot > 0 ? `${((n / tot) * 100).toFixed(0)}%` : "0%");

      $("#mining-funnel").innerHTML = `
        <div class="funnel-step">
          <span class="funnel-title">L0 静态语法校验</span>
          <span class="funnel-num mono">${s.l0_pass || 0} / ${tot}</span>
          <span class="funnel-sub">AST 白名单与无前视 (${pct(s.l0_pass || 0)})</span>
        </div>
        <div class="funnel-step">
          <span class="funnel-title">L1 统计绩效闸门</span>
          <span class="funnel-num mono">${s.l1_pass || 0} / ${s.l0_pass || 0}</span>
          <span class="funnel-sub">覆盖率 / NW-t / 单调性 (${pct(s.l1_pass || 0)})</span>
        </div>
        <div class="funnel-step">
          <span class="funnel-title">L2 相关性去重入库</span>
          <span class="funnel-num mono" style="color:#059669">${s.l2_pass || 0}</span>
          <span class="funnel-sub">max |ρ| &lt; 0.70 入选候选池</span>
        </div>
      `;

      const reasons = Object.entries(s.reasons || {});
      $("#mining-reasons").innerHTML = reasons.length
        ? reasons.map(([k, v]) => `<span class="pill pill-red">${esc(k)}: ${v}</span>`).join("")
        : `<span class="pill pill-gray">暂无淘汰记录</span>`;
    } catch (err) {
      console.error(err);
    }
  }

  async function loadFactors() {
    try {
      const q = encodeURIComponent(state.factorQuery);
      const data = await api(`/api/factors?registry=${state.factorRegistry}&status=${state.factorStatus}&q=${q}`);
      state.factorsCache = data.factors || [];
      $("#cnt-mined").textContent = data.counts?.mined_total ?? 0;
      $("#cnt-audit").textContent = data.counts?.audit_total ?? 0;

      const tbody = $("#factors-table tbody");
      if (!state.factorsCache.length) {
        tbody.innerHTML = `<tr><td colspan="9" class="muted" style="text-align:center;padding:24px">无匹配因子</td></tr>`;
        return;
      }

      tbody.innerHTML = state.factorsCache.slice(0, 120).map((f) => {
        const isPass = ["mined_candidate", "selected", "ok_frozen", "ok"].includes(f.status);
        const badge = isPass
          ? `<span class="pill pill-green">${esc(f.status === "mined_candidate" ? "通过" : f.status)}</span>`
          : `<span class="pill pill-red" title="${esc(f.reason)}">淘汰</span>`;
        const sameYr = f.same_yr !== null ? `${(f.same_yr * 100).toFixed(0)}%` : "—";
        return `
          <tr>
            <td class="factor-name-cell">${esc(f.name)}</td>
            <td class="factor-zh-cell">${esc(f.zh_desc)}</td>
            <td class="num">${fmtNum(f.rank_ic, 4)}</td>
            <td class="num ${Math.abs(f.nw_t || 0) >= 2.5 ? "pos" : ""}">${fmtNum(f.nw_t, 2)}</td>
            <td class="num">${sameYr}</td>
            <td class="num">${fmtNum(f.mono, 2)}</td>
            <td class="num">${fmtNum(f.max_corr, 2)}</td>
            <td>${badge}</td>
            <td><button class="btn btn-xs btn-secondary btn-inspect-factor" data-fid="${esc(f.factor_id)}">详情/编辑</button></td>
          </tr>
        `;
      }).join("");
    } catch (err) {
      toast(`加载因子失败: ${err.message}`);
    }
  }

  function openFactorModal(fid) {
    const f = state.factorsCache.find((x) => x.factor_id === fid);
    if (!f) return;
    state.modalFactorId = fid;
    $("#modal-factor-name").textContent = f.name;
    $("#modal-factor-id").textContent = `${f.factor_id} · 来源: ${f.source} · H=${f.primary_h}`;
    $("#modal-zh-desc").value = f.zh_desc || "";
    $("#modal-expr").textContent = f.expr || "(无表达式)";
    $("#modal-hyp").textContent = f.hypothesis || "（无原始假设记录）";
    $("#modal-reason").textContent = f.reason || "passed";
    $("#factor-modal").classList.remove("hidden");
  }

  // --- Strategies View ---
  async function loadStrategies() {
    try {
      const data = await api("/api/strategies");
      const list = data.strategies || [];
      const el = $("#strategy-list");
      el.innerHTML = list.map((s) => `
        <button class="list-item ${state.activeStrategyFile === s.filename ? "active" : ""}" data-sfile="${esc(s.filename)}">
          <div class="list-item-title">${esc(s.filename)}</div>
          <div class="list-item-meta">${esc(s.name)} · Top${s.top_k || "-"} · SW1≤${s.sw1_cap || "-"} · 权益 ${s.equity_weight ? (s.equity_weight * 100).toFixed(0) + "%" : "-"}</div>
        </button>
      `).join("");

      if (!state.activeStrategyFile && list.length) {
        selectStrategy(list[0].filename);
      }
    } catch (err) {
      toast(`加载策略失败: ${err.message}`);
    }
  }

  async function selectStrategy(filename) {
    try {
      const data = await api(`/api/strategies/${encodeURIComponent(filename)}`);
      state.activeStrategyFile = data.filename;
      $("#strategy-editor-title").textContent = data.filename;
      $("#strategy-editor-path").textContent = data.rel_path;
      $("#strategy-toml-editor").value = data.content;
      $$("#strategy-list .list-item").forEach((b) => b.classList.toggle("active", b.dataset.sfile === data.filename));
    } catch (err) {
      toast(err.message);
    }
  }

  // --- Jobs & SSE ---
  async function loadJobs() {
    try {
      const data = await api("/api/jobs?limit=30");
      const jobs = data.jobs || [];
      const tbody = $("#jobs-table tbody");
      if (!jobs.length) {
        tbody.innerHTML = `<tr><td colspan="6" class="muted" style="text-align:center;padding:24px">暂无任务记录</td></tr>`;
        return;
      }
      tbody.innerHTML = jobs.map((j) => {
        const pillCls =
          j.status === "succeeded" ? "pill-green" :
          j.status === "running" ? "pill-blue" :
          j.status === "cancelled" ? "pill-amber" : "pill-red";
        return `
          <tr>
            <td><strong>${esc(j.title)}</strong><div class="mono muted" style="font-size:11px">${esc(j.job_id)}</div></td>
            <td><span class="pill ${pillCls}">${esc(j.status)}</span></td>
            <td class="mono" style="font-size:12px">${esc((j.started_at || "").replace("T", " "))}</td>
            <td class="num">${j.duration_s != null ? fmtNum(j.duration_s, 1, "s") : "运行中"}</td>
            <td class="num">${j.peak_rss_mb ? fmtNum(j.peak_rss_mb, 0, " MB") : "—"}</td>
            <td>
              <button class="btn btn-xs btn-secondary btn-view-job-log" data-jid="${esc(j.job_id)}">日志</button>
              ${j.status === "running" ? `<button class="btn btn-xs btn-danger btn-kill-job" data-jid="${esc(j.job_id)}">终止</button>` : ""}
            </td>
          </tr>
        `;
      }).join("");
    } catch (err) {
      console.error(err);
    }
  }

  async function triggerJob(payload) {
    try {
      const job = await api("/api/jobs/run", { method: "POST", body: JSON.stringify(payload) });
      toast(`已启动任务: ${job.title}`);
      state.activeJobId = job.job_id;
      attachSSE(job.job_id);
      loadHealth();
      if (state.view === "ops") loadJobs();
    } catch (err) {
      toast(err.message);
    }
  }

  function attachSSE(jobId) {
    if (state.sseSource) {
      state.sseSource.close();
      state.sseSource = null;
    }
    const mineTerm = $("#mine-log-terminal");
    const opsTerm = $("#ops-log-terminal");
    mineTerm.textContent = "";
    opsTerm.textContent = "";
    $("#mine-log-sub").textContent = `任务 ${jobId}`;
    $("#ops-log-title").textContent = `实时流 · ${jobId}`;
    $("#sse-status").textContent = "LIVE";
    $("#sse-status").className = "pill pill-blue";

    const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/stream`);
    state.sseSource = es;

    es.onmessage = (ev) => {
      try {
        const d = JSON.parse(ev.data);
        if (d.line !== undefined) {
          const line = d.line + "\n";
          mineTerm.textContent += line;
          opsTerm.textContent += line;
          mineTerm.scrollTop = mineTerm.scrollHeight;
          opsTerm.scrollTop = opsTerm.scrollHeight;
        }
      } catch (_) {}
    };

    es.addEventListener("done", (ev) => {
      es.close();
      state.sseSource = null;
      $("#sse-status").textContent = "已完成";
      $("#sse-status").className = "pill pill-green";
      loadHealth();
      if (state.view === "paper") loadPaper();
      if (state.view === "factors") { loadMining(); loadFactors(); }
      if (state.view === "ops") loadJobs();
      toast("后台任务已结束，数据已刷新");
    });

    es.onerror = () => {
      es.close();
      state.sseSource = null;
      $("#sse-status").textContent = "已断开";
      $("#sse-status").className = "pill pill-gray";
    };
  }

  // --- Reports View & Simple Markdown Renderer ---
  async function loadReports() {
    try {
      const data = await api("/api/reports");
      state.reportsList = data.reports || [];
      renderReportList("");
      if (!state.selectedReport && state.reportsList.length) {
        selectReport(state.reportsList[0].filename);
      }
    } catch (err) {
      toast(err.message);
    }
  }

  function renderReportList(q) {
    const low = q.trim().toLowerCase();
    const filtered = state.reportsList.filter((r) => !low || r.filename.toLowerCase().includes(low));
    $("#report-list").innerHTML = filtered.map((r) => `
      <button class="list-item ${state.selectedReport === r.filename ? "active" : ""}" data-rfile="${esc(r.filename)}">
        <div class="list-item-title">${esc(r.filename)}</div>
        <div class="list-item-meta">${r.size_kb} KB · ${esc(r.updated_at.replace("T", " "))}</div>
      </button>
    `).join("");
  }

  async function selectReport(filename) {
    try {
      const data = await api(`/api/reports/${encodeURIComponent(filename)}`);
      state.selectedReport = data.filename;
      $("#report-title").textContent = data.filename;
      $("#report-meta").textContent = `更新于 ${data.updated_at.replace("T", " ")}`;
      $("#report-body").innerHTML = renderMarkdown(data.content);
      $$("#report-list .list-item").forEach((b) => b.classList.toggle("active", b.dataset.rfile === data.filename));
    } catch (err) {
      toast(err.message);
    }
  }

  function renderMarkdown(md) {
    const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
    let html = "";
    let inCode = false;
    let inTable = false;
    let inList = false;

    const inline = (s) =>
      esc(s)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

    const closeAll = () => {
      if (inTable) { html += "</tbody></table>"; inTable = false; }
      if (inList) { html += "</ul>"; inList = false; }
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (line.trim().startsWith("```")) {
        closeAll();
        if (!inCode) { html += "<pre><code>"; inCode = true; }
        else { html += "</code></pre>"; inCode = false; }
        continue;
      }
      if (inCode) { html += esc(line) + "\n"; continue; }

      if (/^\|.+\|$/.test(line.trim())) {
        if (inList) { html += "</ul>"; inList = false; }
        const cells = line.trim().slice(1, -1).split("|").map((c) => c.trim());
        if (!inTable) {
          const next = (lines[i + 1] || "").trim();
          if (/^\|[\s:|-]+\|$/.test(next)) {
            html += "<table><thead><tr>" + cells.map((c) => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>";
            inTable = true;
            i++;
            continue;
          }
        } else {
          html += "<tr>" + cells.map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>";
          continue;
        }
      } else if (inTable) {
        html += "</tbody></table>";
        inTable = false;
      }

      if (/^###\s+/.test(line)) { closeAll(); html += `<h3>${inline(line.replace(/^###\s+/, ""))}</h3>`; }
      else if (/^##\s+/.test(line)) { closeAll(); html += `<h2>${inline(line.replace(/^##\s+/, ""))}</h2>`; }
      else if (/^#\s+/.test(line)) { closeAll(); html += `<h1>${inline(line.replace(/^#\s+/, ""))}</h1>`; }
      else if (/^[-*]\s+/.test(line.trim())) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${inline(line.trim().replace(/^[-*]\s+/, ""))}</li>`;
      } else if (!line.trim()) {
        closeAll();
      } else {
        closeAll();
        html += `<p>${inline(line)}</p>`;
      }
    }
    closeAll();
    if (inCode) html += "</code></pre>";
    return html;
  }

  // --- Event Bindings ---
  function bindEvents() {
    $("#nav-menu").addEventListener("click", (e) => {
      const btn = e.target.closest(".nav-item");
      if (btn) switchView(btn.dataset.view);
    });

    $("#btn-refresh").addEventListener("click", () => {
      loadHealth();
      switchView(state.view);
      toast("已刷新最新数据");
    });

    $("#btn-run-paper").addEventListener("click", () => {
      triggerJob({ kind: "paper", spec: "configs/strategies/plan1b.toml" });
    });

    $("#btn-export-csv").addEventListener("click", () => {
      window.location.href = "/api/paper/export?subdir=plan1b_paper";
    });

    $("#btn-view-active-log").addEventListener("click", () => {
      switchView("ops");
    });

    $("#btn-cancel-active-job").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      try {
        await api(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
        toast("已发送终止信号");
        loadHealth();
      } catch (err) { toast(err.message); }
    });

    // Factors & Mining
    $("#factor-reg-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".tab-pill");
      if (!btn) return;
      state.factorRegistry = btn.dataset.reg;
      $$("#factor-reg-tabs .tab-pill").forEach((b) => b.classList.toggle("active", b === btn));
      loadFactors();
    });

    $("#factor-status").addEventListener("change", (e) => {
      state.factorStatus = e.target.value;
      loadFactors();
    });

    let searchT = null;
    $("#factor-search").addEventListener("input", (e) => {
      clearTimeout(searchT);
      searchT = setTimeout(() => {
        state.factorQuery = e.target.value;
        loadFactors();
      }, 180);
    });

    $("#factors-table").addEventListener("click", (e) => {
      const btn = e.target.closest(".btn-inspect-factor");
      if (btn) openFactorModal(btn.dataset.fid);
    });

    $("#mine-form").addEventListener("submit", (e) => {
      e.preventDefault();
      triggerJob({
        kind: "mine",
        backend: "opencode",
        model: $("#mine-model").value.trim() || "opencode-go/ds41f-1214",
        rounds: Number($("#mine-rounds").value) || 3,
        batch: Number($("#mine-batch").value) || 6,
        horizon: Number($("#mine-horizon").value) || 5,
        workers: Number($("#mine-workers").value) || 4,
        focus: $("#mine-focus").value.trim(),
        v2: $("#mine-v2").checked,
      });
    });

    // Factor Modal
    const closeModal = () => $("#factor-modal").classList.add("hidden");
    $("#modal-close").addEventListener("click", closeModal);
    $("#modal-cancel").addEventListener("click", closeModal);
    $("#modal-save-note").addEventListener("click", async () => {
      if (!state.modalFactorId) return;
      try {
        await api(`/api/factors/${encodeURIComponent(state.modalFactorId)}/note`, {
          method: "POST",
          body: JSON.stringify({ zh_desc: $("#modal-zh-desc").value }),
        });
        toast("已保存中文因子介绍");
        closeModal();
        loadFactors();
      } catch (err) { toast(err.message); }
    });

    // Strategies
    $("#strategy-list").addEventListener("click", (e) => {
      const btn = e.target.closest(".list-item");
      if (btn) selectStrategy(btn.dataset.sfile);
    });

    $("#btn-new-strategy").addEventListener("click", () => {
      const name = prompt("输入新策略文件名（例如 plan1b_v2.toml）：");
      if (!name) return;
      state.activeStrategyFile = name.endsWith(".toml") ? name : `${name}.toml`;
      $("#strategy-editor-title").textContent = state.activeStrategyFile;
      $("#strategy-editor-path").textContent = `configs/strategies/${state.activeStrategyFile}`;
      toast("已切换到新策略草稿，点击「保存 TOML」生效");
    });

    $("#btn-save-strategy").addEventListener("click", async () => {
      if (!state.activeStrategyFile) return;
      try {
        await api(`/api/strategies/${encodeURIComponent(state.activeStrategyFile)}`, {
          method: "POST",
          body: JSON.stringify({ content: $("#strategy-toml-editor").value }),
        });
        toast(`已校验并保存 ${state.activeStrategyFile}`);
        loadStrategies();
      } catch (err) { toast(`保存失败: ${err.message}`); }
    });

    $("#btn-run-strategy").addEventListener("click", () => {
      if (!state.activeStrategyFile) return;
      triggerJob({ kind: "run", spec: `configs/strategies/${state.activeStrategyFile}` });
    });

    // Ops
    $("#btn-run-pit").addEventListener("click", () => triggerJob({ kind: "pit-build" }));
    $("#btn-run-disk").addEventListener("click", () => triggerJob({ kind: "disk" }));
    $("#jobs-table").addEventListener("click", async (e) => {
      const logBtn = e.target.closest(".btn-view-job-log");
      if (logBtn) {
        const jid = logBtn.dataset.jid;
        const d = await api(`/api/jobs/${encodeURIComponent(jid)}/logs`);
        $("#ops-log-title").textContent = jid;
        $("#ops-log-terminal").textContent = d.logs || "(暂无日志输出)";
        return;
      }
      const killBtn = e.target.closest(".btn-kill-job");
      if (killBtn) {
        try {
          await api(`/api/jobs/${encodeURIComponent(killBtn.dataset.jid)}/cancel`, { method: "POST" });
          toast("已发送终止信号");
          loadJobs();
          loadHealth();
        } catch (err) { toast(err.message); }
      }
    });

    // Reports
    $("#report-search").addEventListener("input", (e) => renderReportList(e.target.value));
    $("#report-list").addEventListener("click", (e) => {
      const btn = e.target.closest(".list-item");
      if (btn) selectReport(btn.dataset.rfile);
    });
  }

  // Init
  bindEvents();
  loadHealth();
  loadPaper();
  setInterval(loadHealth, 6000);
})();
