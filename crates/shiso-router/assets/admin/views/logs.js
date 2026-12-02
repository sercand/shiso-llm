import { state, clearPoll } from "../state.js";
import { $, $$, esc, api, loadKeys, fmtCost, fmtDate, fmtTime, fmtInt, fmtDur, cacheRatio } from "../api.js";
import { setTopbar, openLogDrawer, toast } from "../ui.js";

const ACTIVE_POLL_MS = 2000;
const HISTORY_SETTLE_MS = 500;

let logCursor = null;
let loadedItems = [];
let activeIds = new Set();

const fmtElapsed = ms => ms < 60000
  ? (ms / 1000).toFixed(1) + "s"
  : Math.floor(ms / 60000) + "m " + String(Math.floor((ms % 60000) / 1000)).padStart(2, "0") + "s";

function activeMatches(r) {
  const f = state.logFilter;
  return (!f.token_id || r.token_id === f.token_id)
    && (!f.model || r.model === f.model)
    && (!f.backend || r.backend === f.backend);
}

function logQuery() {
  const f = state.logFilter;
  const p = new URLSearchParams();
  if (f.token_id) p.set("token_id", f.token_id);
  if (f.model) p.set("model", f.model);
  if (f.backend) p.set("backend", f.backend);
  if (f.status) p.set("status", f.status);
  if (logCursor) p.set("cursor", logCursor);
  p.set("limit", "50");
  return "/admin/logs?" + p.toString();
}

function clientMatches(r) {
  const f = state.logFilter;
  if (f.statusChip === "ok" && (r.status == null || r.status < 200 || r.status >= 300)) return false;
  if (f.statusChip === "err" && (r.status == null || r.status < 400) && !r.error) return false;
  if (f.statusChip === "cached" && !r.cached_tokens) return false;
  if (f.statusChip === "flex" && r.service_tier !== "flex") return false;
  const q = f.query.trim().toLowerCase();
  if (q) {
    const hay = [r.id, r.token_name || "", r.model || "", r.backend || "", r.path || "", String(r.status || "")].join(" ").toLowerCase();
    if (!hay.includes(q)) return false;
  }
  return true;
}

function renderActivePanel(items) {
  const host = $("#active-host");
  if (!host) return;
  if (!items.length) {
    host.innerHTML = "";
    return;
  }
  host.innerHTML = `<div class="s-card" style="padding:10px 14px; gap:8px">
    <div class="s-row">
      <span class="s-pill s-pill--live">${items.length} in flight</span>
      <span class="s-small s-muted">Live active requests</span>
    </div>
    <div class="s-row" style="gap:8px">
      ${items.map(r => `<div class="s-inset s-row" style="padding:6px 10px; gap:8px">
        <strong>${esc(r.model)}</strong>
        <span class="s-small s-muted">${esc(r.backend ?? "queued")} · ${esc(r.token_name)}</span>
        <span class="s-pill">${esc(r.phase)}${r.streamed ? " · SSE" : ""}</span>
        ${r.service_tier ? `<span class="s-pill s-pill--warn">${esc(r.service_tier)}</span>` : ""}
        <span class="s-mono s-small s-num">${fmtElapsed(r.elapsed_ms)}</span>
      </div>`).join("")}
    </div>
  </div>`;
}

async function pollActive() {
  try {
    const page = await api("/admin/active");
    const ids = new Set(page.items.map(r => r.id));
    const finished = [...activeIds].some(id => !ids.has(id));
    activeIds = ids;
    renderActivePanel(page.items.filter(activeMatches));
    if (finished) setTimeout(refreshHistory, HISTORY_SETTLE_MS);
  } catch (e) {
    clearPoll();
    if (e.message !== "unauthorized") toast(e.message, { error: true });
  }
}

function paintLogRows() {
  const tbody = $("#log-rows");
  if (!tbody) return;
  const visible = loadedItems.filter(clientMatches);
  tbody.innerHTML = visible.map(r => {
    const ok = r.status != null && r.status >= 200 && r.status < 300;
    const warn = r.status != null && r.status >= 300 && r.status < 500;
    const pillCls = r.status == null ? "" : ok ? "s-pill--ok" : warn ? "s-pill--warn" : "s-pill--bad";
    return `<tr class="clickable-row" data-log-id="${esc(r.id)}">
      <td class="s-mono s-small s-muted" title="${esc(fmtDate(r.created_at))}">${esc(fmtTime(r.created_at))}</td>
      <td>${r.token_name ? esc(r.token_name) : '<span class="s-muted">deleted key</span>'}</td>
      <td class="s-wrap">
        <div class="cell-title">
          <span>${esc(r.model)}</span>
          ${r.service_tier ? `<span class="s-pill s-pill--warn">${esc(r.service_tier)}</span>` : ""}
        </div>
        <div class="cell-sub"><span>${esc(r.backend ?? "–")}</span><span>·</span><span class="s-mono">${esc(r.path)}</span></div>
      </td>
      <td><span class="s-pill ${pillCls} s-pill--dot">${r.status ?? "–"}</span></td>
      <td class="s-num">
        <div>${fmtInt(r.prompt_tokens)} → ${fmtInt(r.completion_tokens)}</div>
        <div class="s-row" style="gap:4px">
          ${r.cached_tokens ? `<span class="s-small" style="color:var(--shiso-ok)">cached ${cacheRatio(r)}</span>` : ""}
          ${r.image_count ? `<span class="s-small s-muted">${fmtInt(r.image_count)} img</span>` : ""}
        </div>
      </td>
      <td class="s-right s-num">
        <div><strong>${fmtDur(r.duration_ms)}</strong> <span class="s-small s-muted">· ${fmtCost(r.cost)}</span></div>
        <div class="s-small s-muted">${r.ttfb_ms != null ? `TTFB ${fmtDur(r.ttfb_ms)}` : ""}${r.finish_reason ? ` · ${esc(r.finish_reason)}` : ""}</div>
      </td>
    </tr>`;
  }).join("") || `<tr><td colspan="6" class="s-muted" style="text-align:center; padding:28px 0">No requests match these filters.</td></tr>`;

  $$("tr[data-log-id]").forEach(tr => tr.addEventListener("click", () => {
    openLogDrawer(tr.dataset.logId);
  }));
}

async function loadLogPage() {
  const page = await api(logQuery());
  loadedItems.push(...page.items);
  logCursor = page.next_cursor;
  paintLogRows();
  const more = $("#log-more");
  if (more) more.hidden = !logCursor;
}

async function refreshHistory() {
  if (!$("#log-rows")) return;
  loadedItems = [];
  logCursor = null;
  await loadLogPage();
}

export function filterLogsClientSide() {
  paintLogRows();
}

export async function renderLogs() {
  clearPoll();
  logCursor = null;
  loadedItems = [];
  activeIds = new Set();

  if (!state.keys.length) await loadKeys();
  const f = state.logFilter;
  const hasFilters = !!(f.token_id || f.model || f.backend || f.status || f.statusChip !== "all" || f.query);

  setTopbar("Request Logs", "Live in-flight requests and recent proxy history");

  $("#main").innerHTML = `
    <div id="active-host"></div>

    <div class="toolbar">
      <button type="button" class="s-chip" data-lchip="all" aria-pressed="${f.statusChip === "all"}">All</button>
      <button type="button" class="s-chip" data-lchip="ok" aria-pressed="${f.statusChip === "ok"}">2xx OK</button>
      <button type="button" class="s-chip" data-lchip="err" aria-pressed="${f.statusChip === "err"}">Errors</button>
      <button type="button" class="s-chip" data-lchip="cached" aria-pressed="${f.statusChip === "cached"}">Cached</button>
      <button type="button" class="s-chip" data-lchip="flex" aria-pressed="${f.statusChip === "flex"}">Flex</button>
      <span class="s-spacer"></span>
      <select id="lf-key" class="s-select" style="width:auto" aria-label="Filter by key">
        <option value="">All keys</option>
        ${state.keys.map(k => `<option value="${esc(k.id)}" ${f.token_id === k.id ? "selected" : ""}>${esc(k.name)}</option>`).join("")}
      </select>
      <select id="lf-model" class="s-select" style="width:auto" aria-label="Filter by model">
        <option value="">All models</option>
        ${state.catalog.map(m => `<option value="${esc(m.name)}" ${f.model === m.name ? "selected" : ""}>${esc(m.name)}</option>`).join("")}
      </select>
      <select id="lf-backend" class="s-select" style="width:auto" aria-label="Filter by provider">
        <option value="">All providers</option>
        ${state.backends.map(b => `<option value="${esc(b.name)}" ${f.backend === b.name ? "selected" : ""}>${esc(b.name)}</option>`).join("")}
      </select>
      ${hasFilters ? `<button type="button" id="lf-clear" class="s-btn s-btn--ghost s-btn--sm">Clear</button>` : ""}
    </div>

    <section class="s-card">
      <div class="s-table-wrap">
        <table class="s-table">
          <thead>
            <tr>
              <th>Time</th>
              <th>Key</th>
              <th>Model &amp; provider</th>
              <th>Status</th>
              <th>Tokens</th>
              <th class="s-right">Latency &amp; cost</th>
            </tr>
          </thead>
          <tbody id="log-rows"></tbody>
        </table>
      </div>
      <div style="text-align:center">
        <button type="button" id="log-more" class="s-btn" hidden>Load more</button>
      </div>
    </section>
  `;

  $$("[data-lchip]").forEach(btn => btn.addEventListener("click", () => {
    const v = btn.dataset.lchip;
    f.statusChip = f.statusChip === v ? "all" : v;
    $$("[data-lchip]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.lchip === f.statusChip)));
    paintLogRows();
  }));
  $("#lf-key")?.addEventListener("change", e => { f.token_id = e.target.value; refreshHistory(); pollActive(); });
  $("#lf-model")?.addEventListener("change", e => { f.model = e.target.value; refreshHistory(); pollActive(); });
  $("#lf-backend")?.addEventListener("change", e => { f.backend = e.target.value; refreshHistory(); pollActive(); });
  $("#lf-clear")?.addEventListener("click", () => {
    Object.assign(f, { query: "", statusChip: "all", token_id: "", model: "", backend: "", status: "" });
    const gs = $("#global-search");
    if (gs) gs.value = "";
    renderLogs();
  });
  $("#log-more")?.addEventListener("click", loadLogPage);

  await loadLogPage();
  await pollActive();
  state.pollTimer = setInterval(pollActive, ACTIVE_POLL_MS);
}
