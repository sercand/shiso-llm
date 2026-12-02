import { state, RANGES, ADMIN_KEY_ID } from "../state.js";
import { $, $$, esc, api, sinceParam, fmtCost, fmtUsd, fmtInt, fmtCompact, fmtDur, pct, sumBy } from "../api.js";
import { setTopbar } from "../ui.js";

const CHART_COLORS = [
  "var(--shiso-chart-1)",
  "var(--shiso-chart-2)",
  "var(--shiso-chart-3)",
  "var(--shiso-chart-4)",
  "var(--shiso-chart-5)",
];

let cachedData = null;

function rangeDayBuckets(rows) {
  const byDay = Object.fromEntries(rows.map(r => [r.bucket, r]));
  const out = [];
  for (let i = state.rangeDays - 1; i >= 0; i--) {
    const iso = new Date(Date.now() - i * 86400e3).toISOString().slice(0, 10);
    const r = byDay[iso];
    const prompt = r ? (r.prompt_tokens || 0) : 0;
    const cached = r ? Math.min(prompt, r.cached_tokens || 0) : 0;
    const input = Math.max(0, prompt - cached);
    const output = r ? (r.completion_tokens || 0) : 0;
    out.push({
      date: iso.slice(5),
      fullDate: iso,
      cached,
      input,
      output,
      cost: r ? (r.cost || 0) : 0,
      requests: r ? (r.requests || 0) : 0,
      errors: r ? (r.errors || 0) : 0,
    });
  }
  return out;
}

function niceCeiling(rawMax) {
  if (rawMax <= 0) return 1;
  const exp = Math.pow(10, Math.floor(Math.log10(rawMax)));
  const frac = rawMax / exp;
  const nice = frac <= 1 ? 1 : frac <= 1.2 ? 1.2 : frac <= 1.5 ? 1.5 : frac <= 2 ? 2 : frac <= 2.5 ? 2.5 : frac <= 3 ? 3 : frac <= 4 ? 4 : frac <= 5 ? 5 : frac <= 6 ? 6 : frac <= 8 ? 8 : 10;
  return nice * exp;
}

function renderInteractiveChart(days, { metric, showCached }) {
  const W = 1000, H = 200, padT = 6, padB = 2;
  const plotH = H - padT - padB;
  const vals = days.map(d =>
    metric === "tokens"
      ? ((showCached ? d.cached : 0) + d.input + d.output)
      : metric === "cost" ? d.cost : d.requests
  );
  const rawMax = Math.max(0, ...vals);
  if (rawMax <= 0) {
    return `<div class="s-muted" style="height:200px; display:grid; place-items:center">No usage recorded in this range.</div>`;
  }
  const maxV = niceCeiling(rawMax);
  const fmtY = v => {
    if (v === 0) return "0";
    if (metric === "cost") return "$" + (v >= 10 ? Math.round(v) : v.toFixed(2).replace(/\.00$/, ""));
    if (v >= 1e9) return (v / 1e9).toFixed(v % 1e9 === 0 ? 0 : 1) + "B";
    if (v >= 1e6) return (v / 1e6).toFixed(v % 1e6 === 0 ? 0 : 1) + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(v % 1e3 === 0 ? 0 : 1) + "k";
    return String(Math.round(v));
  };

  const ticks = [1, 0.75, 0.5, 0.25, 0];
  const gridLines = ticks.map(f => {
    const y = padT + plotH * (1 - f);
    return `<line x1="0" y1="${y}" x2="${W}" y2="${y}" stroke="var(--shiso-line)" stroke-dasharray="${f === 0 ? "" : "3 4"}" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
  }).join("");

  const step = W / days.length;
  const barW = Math.min(step * 0.56, 72);
  const labelEvery = days.length > 45 ? 10 : days.length > 14 ? 5 : 1;

  const bars = days.map((d, i) => {
    const x = i * step + (step - barW) / 2;
    let rects = "";
    if (metric === "tokens") {
      const hC = showCached ? (d.cached / maxV) * plotH : 0;
      const hI = (d.input / maxV) * plotH;
      const hO = (d.output / maxV) * plotH;
      const yC = padT + plotH - hC;
      const yI = yC - hI;
      const yO = yI - hO;
      rects = `
        ${showCached && hC > 0 ? `<rect x="${x}" y="${yC}" width="${barW}" height="${Math.max(1.5, hC)}" fill="var(--shiso-chart-3)"/>` : ""}
        ${hI > 0 ? `<rect x="${x}" y="${yI}" width="${barW}" height="${Math.max(1.5, hI)}" fill="var(--shiso-chart-1)"/>` : ""}
        ${hO > 0 ? `<rect x="${x}" y="${yO}" width="${barW}" height="${Math.max(1.5, hO)}" fill="var(--shiso-chart-2)"/>` : ""}`;
    } else if (metric === "cost") {
      const h = (d.cost / maxV) * plotH;
      if (h > 0) rects = `<rect x="${x}" y="${padT + plotH - h}" width="${barW}" height="${Math.max(1.5, h)}" fill="var(--shiso-chart-1)"/>`;
    } else {
      const ok = Math.max(0, d.requests - d.errors);
      const hOk = (ok / maxV) * plotH;
      const hErr = (d.errors / maxV) * plotH;
      rects = `
        ${hOk > 0 ? `<rect x="${x}" y="${padT + plotH - hOk}" width="${barW}" height="${Math.max(1.5, hOk)}" fill="var(--shiso-chart-1)"/>` : ""}
        ${hErr > 0 ? `<rect x="${x}" y="${padT + plotH - hOk - hErr}" width="${barW}" height="${Math.max(1.5, hErr)}" fill="var(--shiso-bad)"/>` : ""}`;
    }
    return `<g class="chart-col" data-cidx="${i}" style="cursor:pointer">
      <rect x="${i * step}" y="0" width="${step}" height="${H}" fill="transparent"/>
      ${rects}
    </g>`;
  }).join("");

  const xLabels = days.map((d, i) => {
    const show = i % labelEvery === 0 || i === days.length - 1;
    return `<span>${show ? esc(d.date) : ""}</span>`;
  }).join("");

  return `<div class="chart-wrap">
    <div class="chart-grid">
      <div class="chart-yaxis">${ticks.map(f => `<span>${fmtY(maxV * f)}</span>`).join("")}</div>
      <div class="chart-plot">
        <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${gridLines}${bars}</svg>
      </div>
      <div class="chart-xaxis" style="grid-template-columns:repeat(${days.length}, minmax(0, 1fr))">${xLabels}</div>
    </div>
    <div id="chart-tip" class="chart-tip"></div>
  </div>`;
}

function wireChartTooltips(days) {
  const tip = $("#chart-tip");
  if (!tip) return;
  $$(".chart-col").forEach(g => {
    g.addEventListener("mouseenter", () => {
      const d = days[Number(g.dataset.cidx)];
      tip.innerHTML = `
        <strong>${esc(d.fullDate)}</strong>
        <div class="s-kv s-num">
          <div><span class="s-muted">Spend</span><span>${fmtCost(d.cost)}</span></div>
          <div><span class="s-muted">Requests</span><span>${fmtInt(d.requests)}${d.errors ? ` (${fmtInt(d.errors)} err)` : ""}</span></div>
          <div><span class="s-muted">Cached</span><span>${fmtCompact(d.cached)}</span></div>
          <div><span class="s-muted">Input / Out</span><span>${fmtCompact(d.input)} / ${fmtCompact(d.output)}</span></div>
        </div>`;
      tip.classList.add("show");
    });
    g.addEventListener("mousemove", e => {
      const rect = g.closest(".chart-wrap").getBoundingClientRect();
      const left = Math.min(rect.width - 210, Math.max(8, e.clientX - rect.left + 12));
      tip.style.left = left + "px";
      tip.style.top = "8px";
    });
    g.addEventListener("mouseleave", () => tip.classList.remove("show"));
  });
}

function chartCardHtml(days) {
  const a = state.analyticsState;
  const totCached = sumBy(days, d => d.cached);
  const totInput = sumBy(days, d => d.input);
  const totOutput = sumBy(days, d => d.output);
  const totCost = sumBy(days, d => d.cost);
  const totReq = sumBy(days, d => d.requests);
  const totErr = sumBy(days, d => d.errors);

  const legend = a.metric === "tokens"
    ? `<span class="s-row s-small s-muted" style="gap:10px">
        <button type="button" id="toggle-cached-series" class="s-chip" aria-pressed="${a.showCached}" title="Show or hide cached tokens and rescale Y-axis">
          <i class="legend-dot" style="background:var(--shiso-chart-3); opacity:${a.showCached ? 1 : 0.35}"></i>
          <span style="${a.showCached ? "" : "text-decoration:line-through; opacity:0.6"}">Cached ${fmtCompact(totCached)}</span>
        </button>
        <span class="s-row" style="gap:5px"><i class="legend-dot" style="background:var(--shiso-chart-1)"></i>Input ${fmtCompact(totInput)}</span>
        <span class="s-row" style="gap:5px"><i class="legend-dot" style="background:var(--shiso-chart-2)"></i>Output ${fmtCompact(totOutput)}</span>
      </span>`
    : a.metric === "requests"
    ? `<span class="s-row s-small s-muted" style="gap:12px">
        <span class="s-row" style="gap:5px"><i class="legend-dot" style="background:var(--shiso-chart-1)"></i>Succeeded ${fmtInt(totReq - totErr)}</span>
        <span class="s-row" style="gap:5px"><i class="legend-dot" style="background:var(--shiso-bad)"></i>Failed ${fmtInt(totErr)}</span>
      </span>`
    : `<span class="s-small s-muted s-num">Avg ${fmtCost(totCost / Math.max(1, days.length))} / day</span>`;

  return `<section class="s-card">
    <div class="s-row">
      <div class="s-seg" role="group" aria-label="Chart metric">
        <button type="button" data-ametric="tokens" aria-pressed="${a.metric === "tokens"}">Tokens</button>
        <button type="button" data-ametric="cost" aria-pressed="${a.metric === "cost"}">Spend</button>
        <button type="button" data-ametric="requests" aria-pressed="${a.metric === "requests"}">Requests</button>
      </div>
      <span class="s-spacer"></span>
      ${legend}
    </div>
    ${renderInteractiveChart(days, a)}
  </section>`;
}

export async function renderAnalytics({ reload = true } = {}) {
  if (reload || !cachedData || cachedData.rangeDays !== state.rangeDays) {
    const since = "&since=" + encodeURIComponent(sinceParam());
    const [daily, models, providers, keys] = await Promise.all([
      api("/admin/usage?group_by=day" + since),
      api("/admin/usage?group_by=model" + since),
      api("/admin/usage?group_by=backend" + since),
      api("/admin/usage?group_by=token" + since),
    ]);
    cachedData = { rangeDays: state.rangeDays, daily, models, providers, keys };
  }

  const { daily, models, providers, keys } = cachedData;
  const days = rangeDayBuckets(daily);
  const a = state.analyticsState;

  const totCost = sumBy(daily, r => r.cost);
  const totPrompt = sumBy(daily, r => r.prompt_tokens);
  const totComp = sumBy(daily, r => r.completion_tokens);
  const totCached = Math.min(totPrompt, sumBy(daily, r => r.cached_tokens));
  const totUncached = Math.max(0, totPrompt - totCached);
  const totTokens = totPrompt + totComp;
  const totReq = sumBy(daily, r => r.requests);
  const totErr = sumBy(daily, r => r.errors);
  const cacheRate = pct(totCached, totPrompt);
  const errRate = pct(totErr, totReq);

  setTopbar(
    "Analytics",
    `Traffic, spend, and latency over the last ${state.rangeDays} days`,
    `<div class="s-seg" role="group" aria-label="Time range">
      ${RANGES.map(r => `<button type="button" data-arange="${r}" aria-pressed="${state.rangeDays === r}">${r}d</button>`).join("")}
    </div>`
  );
  $$("[data-arange]").forEach(btn => btn.addEventListener("click", () => {
    state.rangeDays = Number(btn.dataset.arange);
    localStorage.setItem("llmr_range_days", String(state.rangeDays));
    renderAnalytics({ reload: true });
  }));

  // Spend share by provider (top 4 + Other)
  const provSorted = [...providers].sort((x, y) => (y.cost || 0) - (x.cost || 0));
  const provCostSum = Math.max(0.0001, sumBy(provSorted, p => p.cost));
  const topProvs = provSorted.slice(0, 4).map(p => ({ name: p.bucket || "not routed", cost: p.cost || 0 }));
  const otherCost = sumBy(provSorted.slice(4), p => p.cost);
  if (otherCost > 0) topProvs.push({ name: "Other", cost: otherCost });

  // Breakdown table
  const rawList = a.tab === "models" ? models : a.tab === "providers" ? providers : keys;
  const dir = a.sortDir === "asc" ? 1 : -1;
  const nameOf = r => a.tab === "keys"
    ? (r.label || "deleted key")
    : (r.bucket || (a.tab === "providers" ? "not routed" : "unknown model"));
  const list = [...rawList].sort((x, y) => {
    if (a.sortBy === "name") return nameOf(x).localeCompare(nameOf(y)) * dir;
    if (a.sortBy === "tokens") return ((x.total_tokens || 0) - (y.total_tokens || 0)) * dir;
    if (a.sortBy === "requests") return ((x.requests || 0) - (y.requests || 0)) * dir;
    if (a.sortBy === "errors") return ((x.errors || 0) - (y.errors || 0)) * dir;
    if (a.sortBy === "ttfb") return ((x.avg_ttfb_ms || 0) - (y.avg_ttfb_ms || 0)) * dir;
    return ((x.cost || 0) - (y.cost || 0)) * dir;
  });
  const maxCost = Math.max(0.0001, ...list.map(x => x.cost || 0));

  $("#main").innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-card">
        <span class="s-small s-muted">Spend</span>
        <div class="kpi-val">${fmtUsd(totCost)}</div>
        <div class="s-small s-muted s-num">${fmtCost(totCost / state.rangeDays)} / day avg</div>
      </div>
      <div class="kpi-card">
        <span class="s-small s-muted">Tokens</span>
        <div class="kpi-val">${fmtCompact(totTokens)}</div>
        ${totTokens > 0 ? `<div class="seg-bar">
          <span style="width:${pct(totCached, totTokens).toFixed(1)}%; background:var(--shiso-chart-3)"></span>
          <span style="width:${pct(totUncached, totTokens).toFixed(1)}%; background:var(--shiso-chart-1)"></span>
          <span style="width:${pct(totComp, totTokens).toFixed(1)}%; background:var(--shiso-chart-2)"></span>
        </div>` : ""}
        <div class="s-small s-muted s-num">${fmtCompact(totPrompt)} in · ${fmtCompact(totComp)} out</div>
      </div>
      <div class="kpi-card">
        <span class="s-small s-muted">Requests</span>
        <div class="kpi-val">${fmtInt(totReq)}</div>
        <div class="s-small s-num" style="color:${errRate > 5 ? "var(--shiso-bad)" : "var(--shiso-text-2)"}">
          ${totErr ? `${fmtInt(totErr)} failed (${errRate.toFixed(1)}%)` : "all succeeded"}
        </div>
      </div>
      <div class="kpi-card">
        <span class="s-small s-muted">Cache hit rate</span>
        <div class="kpi-val">${cacheRate.toFixed(1)}%</div>
        <div class="s-small s-muted s-num">${fmtCompact(totCached)} cached input</div>
      </div>
    </div>

    ${chartCardHtml(days)}

    <div class="split-2">
      <section class="s-card">
        <div class="s-row">
          <h2 class="s-h3" style="color:var(--shiso-primary); font-size:14px">Spend by provider</h2>
          <span class="s-spacer"></span>
          <span class="s-small s-muted s-num">${fmtUsd(totCost)} total</span>
        </div>
        <div class="s-stack" style="gap:10px">
          ${topProvs.length ? topProvs.map((p, idx) => {
            const pPct = pct(p.cost, provCostSum);
            return `<div class="rank-row">
              <div class="rank-top">
                <span>${esc(p.name)}</span>
                <span class="s-num"><strong>${fmtCost(p.cost)}</strong> <span class="s-muted">(${pPct.toFixed(0)}%)</span></span>
              </div>
              <div class="bar-track"><span style="width:${pPct.toFixed(1)}%; background:${CHART_COLORS[idx % CHART_COLORS.length]}"></span></div>
            </div>`;
          }).join("") : `<span class="s-muted s-small">No spend in this range.</span>`}
        </div>
      </section>

      <section class="s-card">
        <div class="s-row">
          <h2 class="s-h3" style="color:var(--shiso-primary); font-size:14px">Provider latency &amp; error rate</h2>
          <span class="s-spacer"></span>
          <span class="s-small s-muted">Avg TTFB</span>
        </div>
        <div class="s-table-wrap">
          <table class="s-table">
            <thead><tr><th>Provider</th><th class="s-right">TTFB</th><th class="s-right">Total</th><th class="s-right">Errors</th></tr></thead>
            <tbody>
              ${provSorted.slice(0, 5).map(p => {
                const er = pct(p.errors, p.requests);
                return `<tr>
                  <td>${esc(p.bucket || "not routed")}</td>
                  <td class="s-right s-num">${fmtDur(p.avg_ttfb_ms)}</td>
                  <td class="s-right s-num s-muted">${fmtDur(p.avg_duration_ms)}</td>
                  <td class="s-right s-num" style="color:${er > 5 ? "var(--shiso-bad)" : "var(--shiso-text-2)"}">${er.toFixed(1)}%</td>
                </tr>`;
              }).join("") || `<tr><td colspan="4" class="s-muted" style="text-align:center">No traffic.</td></tr>`}
            </tbody>
          </table>
        </div>
      </section>
    </div>

    <section class="s-card">
      <div class="s-row">
        <div class="s-seg" role="tablist">
          <button type="button" role="tab" data-atab="models" aria-selected="${a.tab === "models"}">Models (${models.length})</button>
          <button type="button" role="tab" data-atab="providers" aria-selected="${a.tab === "providers"}">Providers (${providers.length})</button>
          <button type="button" role="tab" data-atab="keys" aria-selected="${a.tab === "keys"}">API Keys (${keys.length})</button>
        </div>
        <span class="s-spacer"></span>
        <select id="a-sort" class="s-select" style="width:auto" aria-label="Sort breakdown">
          <option value="cost" ${a.sortBy === "cost" ? "selected" : ""}>Sort: Spend</option>
          <option value="requests" ${a.sortBy === "requests" ? "selected" : ""}>Sort: Requests</option>
          <option value="tokens" ${a.sortBy === "tokens" ? "selected" : ""}>Sort: Tokens</option>
          <option value="errors" ${a.sortBy === "errors" ? "selected" : ""}>Sort: Errors</option>
          <option value="ttfb" ${a.sortBy === "ttfb" ? "selected" : ""}>Sort: Avg TTFB</option>
        </select>
      </div>
      <div class="s-table-wrap">
        <table class="s-table">
          <thead>
            <tr>
              <th>Name</th>
              <th class="s-right">Requests</th>
              <th class="s-right">Tokens</th>
              <th class="s-right">Cache</th>
              <th class="s-right">Avg TTFB</th>
              <th class="s-right">Spend</th>
            </tr>
          </thead>
          <tbody>
            ${list.map(r => {
              const nm = nameOf(r);
              const er = pct(r.errors, r.requests);
              const cPct = pct(r.cached_tokens, r.prompt_tokens);
              const href = a.tab === "models" && r.bucket ? `#/analytics/models/${encodeURIComponent(r.bucket)}`
                : a.tab === "providers" && r.bucket ? `#/analytics/providers/${encodeURIComponent(r.bucket)}`
                : a.tab === "keys" && r.label && r.bucket !== ADMIN_KEY_ID ? `#/keys/${encodeURIComponent(r.bucket)}`
                : "";
              return `<tr class="clickable-row" data-ahref="${esc(href)}">
                <td class="s-wrap"><strong>${esc(nm)}</strong></td>
                <td class="s-right s-num">
                  <div>${fmtInt(r.requests)}</div>
                  ${r.errors ? `<div class="s-small" style="color:var(--shiso-bad)">${fmtInt(r.errors)} err (${er.toFixed(1)}%)</div>` : `<div class="s-small s-muted">0 err</div>`}
                </td>
                <td class="s-right s-num">
                  <div>${fmtCompact(r.total_tokens)}</div>
                  <div class="s-small s-muted">${fmtCompact(r.prompt_tokens)} in · ${fmtCompact(r.completion_tokens)} out</div>
                </td>
                <td class="s-right s-num s-muted">${r.cached_tokens ? cPct.toFixed(1) + "%" : "—"}</td>
                <td class="s-right s-num">
                  <div>${fmtDur(r.avg_ttfb_ms)}</div>
                  <div class="s-small s-muted">${fmtDur(r.avg_duration_ms)} total</div>
                </td>
                <td class="s-right s-num">
                  <div><strong>${fmtCost(r.cost)}</strong></div>
                  <div class="usage-bar" style="margin-left:auto"><span style="width:${pct(r.cost, maxCost).toFixed(1)}%"></span></div>
                </td>
              </tr>`;
            }).join("") || `<tr><td colspan="6" class="s-muted" style="text-align:center; padding:24px 0">Nothing in this range.</td></tr>`}
          </tbody>
        </table>
      </div>
    </section>
  `;

  $$("[data-ametric]").forEach(btn => btn.addEventListener("click", () => {
    a.metric = btn.dataset.ametric;
    renderAnalytics({ reload: false });
  }));
  $("#toggle-cached-series")?.addEventListener("click", () => {
    a.showCached = !a.showCached;
    renderAnalytics({ reload: false });
  });
  $$("[data-atab]").forEach(btn => btn.addEventListener("click", () => {
    a.tab = btn.dataset.atab;
    renderAnalytics({ reload: false });
  }));
  $("#a-sort")?.addEventListener("change", e => {
    a.sortBy = e.target.value;
    a.sortDir = e.target.value === "name" ? "asc" : "desc";
    renderAnalytics({ reload: false });
  });
  $$("tr[data-ahref]").forEach(tr => tr.addEventListener("click", () => {
    if (tr.dataset.ahref) location.hash = tr.dataset.ahref;
  }));

  wireChartTooltips(days);
}

export async function renderDimensionDetail(kind, name) {
  const isModel = kind === "model";
  const base = isModel
    ? "/admin/models/" + encodeURIComponent(name) + "/usage"
    : "/admin/backends/" + encodeURIComponent(name) + "/usage";
  const d = await api(base + "?since=" + encodeURIComponent(sinceParam()));
  const days = rangeDayBuckets(d.daily || []);
  const crossTitle = isModel ? "Providers" : "Models";
  const crossRows = isModel ? (d.by_backend || []) : (d.by_model || []);

  setTopbar(
    name,
    `<a href="#/analytics">← Analytics</a> · ${isModel ? "Model" : "Provider"} usage · last ${state.rangeDays} days`,
    `<div class="s-row">
      <button type="button" id="dim-view-logs" class="s-btn s-btn--outline">View logs</button>
      <div class="s-seg" role="group" aria-label="Time range">
        ${RANGES.map(r => `<button type="button" data-drange="${r}" aria-pressed="${state.rangeDays === r}">${r}d</button>`).join("")}
      </div>
    </div>`
  );
  $$("[data-drange]").forEach(btn => btn.addEventListener("click", () => {
    state.rangeDays = Number(btn.dataset.drange);
    localStorage.setItem("llmr_range_days", String(state.rangeDays));
    renderDimensionDetail(kind, name);
  }));
  $("#dim-view-logs")?.addEventListener("click", () => {
    Object.assign(state.logFilter, { token_id: "", model: isModel ? name : "", backend: isModel ? "" : name, status: "", statusChip: "all" });
    location.hash = "#/logs";
  });

  const tile = (label, s) => `<div class="kpi-card">
    <span class="s-small s-muted">${label}</span>
    <div class="kpi-val">${fmtCost(s?.cost || 0)}</div>
    <div class="s-small s-muted s-num">${fmtInt(s?.requests || 0)} reqs${s?.errors ? ` · <span style="color:var(--shiso-bad)">${fmtInt(s.errors)} err</span>` : ""}</div>
  </div>`;

  const miniTable = (title, rows, isKey) => `<section class="s-card">
    <h2 class="s-h3" style="color:var(--shiso-primary); font-size:14px">${title}</h2>
    <div class="s-table-wrap">
      <table class="s-table">
        <thead><tr><th>Name</th><th class="s-right">Requests</th><th class="s-right">Tokens</th><th class="s-right">Spend</th></tr></thead>
        <tbody>
          ${rows.map(r => `<tr>
            <td>${esc(isKey ? (r.label || "deleted key") : (r.bucket || "unknown"))}</td>
            <td class="s-right s-num">${fmtInt(r.requests)}</td>
            <td class="s-right s-num">${fmtCompact(r.total_tokens)}</td>
            <td class="s-right s-num"><strong>${fmtCost(r.cost)}</strong></td>
          </tr>`).join("") || `<tr><td colspan="4" class="s-muted" style="text-align:center">Nothing in this range.</td></tr>`}
        </tbody>
      </table>
    </div>
  </section>`;

  $("#main").innerHTML = `
    <div class="kpi-grid">
      ${tile("Today", d.usage?.today)}
      ${tile("This week", d.usage?.this_week)}
      ${tile("This month", d.usage?.this_month)}
      ${tile("All time", d.usage?.all_time)}
    </div>
    ${chartCardHtml(days)}
    <div class="split-2">
      ${miniTable(crossTitle, crossRows, false)}
      ${miniTable("API keys", d.by_token || [], true)}
    </div>
  `;

  $$("[data-ametric]").forEach(btn => btn.addEventListener("click", () => {
    state.analyticsState.metric = btn.dataset.ametric;
    renderDimensionDetail(kind, name);
  }));
  $("#toggle-cached-series")?.addEventListener("click", () => {
    state.analyticsState.showCached = !state.analyticsState.showCached;
    renderDimensionDetail(kind, name);
  });
  wireChartTooltips(days);
}
