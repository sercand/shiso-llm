import { state } from "../state.js";
import { $, $$, esc, api, loadKeys, fmtCost, fmtUsd, fmtInt, fmtCompact, fmtDate } from "../api.js";
import { setTopbar, updateNavCounts, openDrawer, closeDrawer, showSecret, formatKeyName, toast } from "../ui.js";

let selectedKeyId = null;
let drawerState = null;
// Ids with a regeneration running. Kept here and not on the button, which
// every repaint of the drawer replaces.
const regenerating = new Set();

function childrenOf(id) {
  return state.keys.filter(k => k.parent_id === id);
}

function keyTotals(k) {
  const kids = childrenOf(k.id);
  const cu = k.children_usage || null;
  const childCost = cu ? (cu.window_cost || 0) : kids.reduce((a, c) => a + (c.usage?.window_cost || 0), 0);
  const childTok = cu ? (cu.window_tokens || 0) : kids.reduce((a, c) => a + (c.usage?.window_tokens || 0), 0);
  const directCost = k.usage?.window_cost || 0;
  const directTok = k.usage?.window_tokens || 0;
  return {
    kids,
    directCost,
    childCost,
    totalCost: directCost + childCost,
    directTok,
    childTok,
    totalTok: directTok + childTok,
  };
}

function keySpendCell(k, totals) {
  const spend = totals ? totals.totalCost : (k.usage?.window_cost || 0);
  const reset = k.credit_limit_reset && k.credit_limit_reset !== "never" ? ` · ${k.credit_limit_reset}` : "";
  if (k.credit_limit != null) {
    const pct = k.credit_limit > 0 ? Math.min(100, (spend / k.credit_limit) * 100) : 100;
    const cls = pct >= 95 ? "s-meter--bad" : pct >= 75 ? "s-meter--warn" : "";
    return `<div class="budget-box">
      <div class="budget-top s-num"><strong>${fmtCost(spend)}</strong><span class="s-muted">/ ${fmtCost(k.credit_limit)}${reset}</span></div>
      <div class="s-meter ${cls}"><span style="width:${pct.toFixed(1)}%"></span></div>
    </div>`;
  }
  return `<div class="s-num">
    <div><strong>${fmtCost(spend)}</strong> <span class="s-small s-muted">· no limit</span></div>
    ${totals && (totals.kids.length || totals.childCost > 0)
      ? `<div class="s-small s-muted">direct ${fmtCost(totals.directCost)} · children ${fmtCost(totals.childCost)}</div>`
      : ""}
  </div>`;
}

function keyAccessPill(k) {
  const allow = k.allowed_models;
  const flex = k.flex_models;
  const parts = [];
  if (allow && allow.length) {
    parts.push(`<span class="s-pill" title="${esc(allow.join(", "))}">${allow.length} ${allow.length === 1 ? "model" : "models"}</span>`);
  } else {
    parts.push(`<span class="s-small s-muted">All public</span>`);
  }
  if (flex && flex.length) {
    parts.push(`<span class="s-pill s-pill--warn" title="Force flex: ${esc(flex.join(", "))}">${flex.length} flex</span>`);
  }
  return `<div class="s-row" style="justify-content:flex-end; gap:4px">${parts.join("")}</div>`;
}

export async function renderKeys({ reload = true, openId = null } = {}) {
  if (reload) await loadKeys();
  updateNavCounts();

  const f = state.keyFilter;
  const roots = state.keys.filter(k => !k.parent_id);
  const childTotal = state.keys.filter(k => k.parent_id).length;
  const parentCount = roots.filter(k => k.can_create_children).length;
  const disabledCount = state.keys.filter(k => k.disabled).length;
  const q = f.query.trim().toLowerCase();

  const matches = k => {
    if (f.quick === "parents" && !k.can_create_children) return false;
    if (f.quick === "disabled" && !k.disabled) return false;
    if (q) {
      const hay = [k.name, k.id, ...(k.allowed_models || [])].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  };

  const dir = f.sortDir === "asc" ? 1 : -1;
  const sortedRoots = [...roots].sort((a, b) => {
    const ta = keyTotals(a), tb = keyTotals(b);
    if (f.sortBy === "name") return a.name.localeCompare(b.name) * dir;
    if (f.sortBy === "tokens") return (ta.totalTok - tb.totalTok) * dir;
    return (ta.totalCost - tb.totalCost) * dir;
  });

  const rows = [];
  for (const r of sortedRoots) {
    const totals = keyTotals(r);
    const matchingKids = totals.kids.filter(matches)
      .sort((a, b) => ((b.usage?.window_cost || 0) - (a.usage?.window_cost || 0)) || a.name.localeCompare(b.name));
    const rootMatches = matches(r);
    if (!rootMatches && matchingKids.length === 0) continue;

    const isExpanded = state.expandedParents.has(r.id)
      || (q.length > 0 && matchingKids.length > 0)
      || (f.quick === "disabled" && matchingKids.length > 0);
    const disKids = totals.kids.filter(c => c.disabled).length;

    rows.push(`<tr class="clickable-row" data-key-id="${esc(r.id)}" aria-selected="${selectedKeyId === r.id}">
      <td class="s-wrap">
        <div class="s-row" style="flex-wrap:nowrap; align-items:flex-start; gap:6px">
          ${totals.kids.length ? `<button type="button" class="tree-toggle" data-toggle-parent="${esc(r.id)}" aria-expanded="${isExpanded}" aria-label="Toggle child keys">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m9 18 6-6-6-6"/></svg>
          </button>` : `<span style="width:22px; flex:none"></span>`}
          <div style="min-width:0">
            <div class="cell-title">
              <span>${esc(r.name)}</span>
              ${r.can_create_children ? `<span class="s-pill">parent</span>` : ""}
              ${totals.kids.length ? `<span class="s-small s-muted">${totals.kids.length} ${totals.kids.length === 1 ? "child" : "children"}${disKids ? ` · ${disKids} disabled` : ""}</span>` : ""}
            </div>
            <div class="cell-sub">
              <span class="s-mono">${esc(r.id)}</span>
              <span>·</span>
              <span>${esc(fmtDate(r.created_at))}</span>
            </div>
          </div>
        </div>
      </td>
      <td>${r.disabled ? `<span class="s-pill s-pill--bad s-pill--dot">Disabled</span>` : `<span class="s-pill s-pill--ok s-pill--dot">Enabled</span>`}</td>
      <td>${keySpendCell(r, totals)}</td>
      <td class="s-right s-num">
        <div><strong>${fmtCompact(totals.totalTok)}</strong> <span class="s-small s-muted">tok</span></div>
        <div style="margin-top:3px">${keyAccessPill(r)}</div>
      </td>
    </tr>`);

    if (isExpanded && totals.kids.length) {
      const visibleKids = (q || f.quick === "disabled")
        ? matchingKids
        : [...totals.kids].sort((a, b) => ((b.usage?.window_cost || 0) - (a.usage?.window_cost || 0)) || a.name.localeCompare(b.name));
      for (const c of visibleKids) {
        rows.push(`<tr class="clickable-row child-row" data-key-id="${esc(c.id)}" aria-selected="${selectedKeyId === c.id}">
          <td class="s-wrap">
            <div class="child-indent">
              <div style="min-width:0">
                <div>${formatKeyName(c.name)}</div>
                <div class="cell-sub"><span class="s-mono">${esc(c.id)}</span><span>·</span><span>${esc(fmtDate(c.created_at))}</span></div>
              </div>
            </div>
          </td>
          <td>${c.disabled ? `<span class="s-pill s-pill--bad s-pill--dot">Disabled</span>` : `<span class="s-pill s-pill--ok s-pill--dot">Enabled</span>`}</td>
          <td>${keySpendCell(c, null)}</td>
          <td class="s-right s-num">
            <div>${c.usage?.window_tokens ? `<strong>${fmtCompact(c.usage.window_tokens)}</strong> <span class="s-small s-muted">tok</span>` : `<span class="s-muted">0 tok</span>`}</div>
            <div style="margin-top:3px">${keyAccessPill(c)}</div>
          </td>
        </tr>`);
      }
    }
  }

  const totalSpend = state.keys.reduce((a, k) => a + (k.usage?.window_cost || 0), 0);
  setTopbar(
    "API Keys",
    `${roots.length} keys${childTotal ? ` · ${childTotal} child keys` : ""} · <strong>${fmtUsd(totalSpend)}</strong> window spend`,
    `<button type="button" id="add-key-btn" class="s-btn s-btn--primary">Create key</button>`
  );
  $("#add-key-btn")?.addEventListener("click", () => openKeyDrawer(null));

  $("#main").innerHTML = `
    <div class="toolbar">
      <button type="button" class="s-chip" data-kquick="all" aria-pressed="${f.quick === "all"}">All <span>${roots.length}</span></button>
      ${parentCount ? `<button type="button" class="s-chip" data-kquick="parents" aria-pressed="${f.quick === "parents"}">Parent keys <span>${parentCount}</span></button>` : ""}
      ${disabledCount ? `<button type="button" class="s-chip" data-kquick="disabled" aria-pressed="${f.quick === "disabled"}">Disabled <span>${disabledCount}</span></button>` : ""}
      <span class="s-spacer"></span>
      <select id="k-sort" class="s-select" style="width:auto" aria-label="Sort keys">
        <option value="spend" ${f.sortBy === "spend" ? "selected" : ""}>Sort: Spend</option>
        <option value="tokens" ${f.sortBy === "tokens" ? "selected" : ""}>Sort: Tokens</option>
        <option value="name" ${f.sortBy === "name" ? "selected" : ""}>Sort: Name</option>
      </select>
    </div>

    <section class="s-card">
      <div class="s-table-wrap">
        <table class="s-table">
          <thead>
            <tr>
              <th>Key</th>
              <th>Status</th>
              <th>Window spend</th>
              <th class="s-right">Tokens &amp; access</th>
            </tr>
          </thead>
          <tbody>
            ${rows.join("") || `<tr><td colspan="4" class="s-muted" style="text-align:center; padding:28px 0">${state.keys.length ? "No keys match these filters." : "No keys yet."}</td></tr>`}
          </tbody>
        </table>
      </div>
    </section>
  `;

  $$("[data-kquick]").forEach(btn => btn.addEventListener("click", () => {
    const v = btn.dataset.kquick;
    f.quick = f.quick === v ? "all" : v;
    renderKeys({ reload: false });
  }));
  $("#k-sort")?.addEventListener("change", e => {
    f.sortBy = e.target.value;
    f.sortDir = e.target.value === "name" ? "asc" : "desc";
    renderKeys({ reload: false });
  });
  $$("[data-toggle-parent]").forEach(btn => btn.addEventListener("click", e => {
    e.stopPropagation();
    const id = btn.dataset.toggleParent;
    if (state.expandedParents.has(id)) state.expandedParents.delete(id);
    else state.expandedParents.add(id);
    renderKeys({ reload: false });
  }));
  $$("tr[data-key-id]").forEach(tr => tr.addEventListener("click", () => {
    openKeyDrawer(tr.dataset.keyId);
  }));

  if (openId) openKeyDrawer(openId);
}

export async function openKeyDrawer(id, tab = "overview") {
  if (!id) {
    selectedKeyId = null;
    drawerState = {
      isNew: true,
      detail: null,
      tab: "settings",
      modelSearch: "",
      childSearch: "",
      draft: {
        name: "",
        parent_id: null,
        can_create_children: false,
        disabled: false,
        credit_limit: "",
        credit_limit_reset: "never",
        token_limit: "",
        token_limit_reset: "never",
        allowed_models: [],
        flex_models: [],
      },
    };
    paintKeyDrawer();
    return;
  }

  selectedKeyId = id;
  renderKeys({ reload: false });
  try {
    const k = await api("/admin/tokens/" + encodeURIComponent(id));
    drawerState = {
      isNew: false,
      detail: k,
      tab,
      modelSearch: "",
      childSearch: "",
      draft: {
        name: k.name || "",
        parent_id: k.parent_id || null,
        can_create_children: !!k.can_create_children,
        disabled: !!k.disabled,
        credit_limit: k.credit_limit ?? "",
        credit_limit_reset: k.credit_limit_reset || "never",
        token_limit: k.token_limit ?? "",
        token_limit_reset: k.token_limit_reset || "never",
        allowed_models: k.allowed_models ? [...k.allowed_models] : [],
        flex_models: k.flex_models ? [...k.flex_models] : [],
      },
    };
    paintKeyDrawer();
  } catch (err) {
    if (err.message !== "unauthorized") toast(err.message, { error: true });
  }
}

function combinedTile(label, direct, children) {
  const d = direct || { cost: 0, requests: 0, errors: 0 };
  const c = children || { cost: 0, requests: 0, errors: 0 };
  const cost = (d.cost || 0) + (c.cost || 0);
  const reqs = (d.requests || 0) + (c.requests || 0);
  const hasKids = (c.cost || 0) > 0 || (c.requests || 0) > 0;
  return `<div class="stat-tile">
    <span class="s-small s-muted">${label}</span>
    <span class="stat-val">${fmtCost(cost)}</span>
    <span class="s-small s-muted s-num">${fmtInt(reqs)} reqs${hasKids ? ` · children ${fmtCost(c.cost)}` : ""}</span>
  </div>`;
}

function paintKeyDrawer() {
  if (!drawerState) return;
  const { isNew, detail, tab, draft } = drawerState;
  const parent = draft.parent_id ? state.keys.find(k => k.id === draft.parent_id) : null;
  const children = (detail && detail.children) || [];
  let body = "";

  if (tab === "overview" && detail) {
    const cu = detail.children_usage || null;
    body = `
      ${parent ? `<button type="button" class="model-link-row" id="kd-open-parent">
        <div><div class="s-small s-muted">Parent key</div><div class="s-label">← ${esc(parent.name)}</div></div>
        <span class="s-muted">Open parent</span>
      </button>` : ""}

      <div class="stat-grid">
        ${combinedTile("Today", detail.usage?.today, cu?.today)}
        ${combinedTile("This week", detail.usage?.this_week, cu?.this_week)}
        ${combinedTile("This month", detail.usage?.this_month, cu?.this_month)}
        ${combinedTile("All time", detail.usage?.all_time, cu?.all_time)}
      </div>

      <div class="s-inset s-stack">
        <label class="s-switch">
          <span><strong>Key enabled</strong><div class="s-hint">Disabled keys immediately reject requests.</div></span>
          <input id="kd-enabled" type="checkbox" ${!detail.disabled ? "checked" : ""}>
        </label>
      </div>

      <div class="s-inset s-stack">
        <dl class="s-facts">
          <div><dt>Created</dt><dd>${esc(fmtDate(detail.created_at))}</dd></div>
          <div><dt>Last regenerated</dt><dd id="kd-regenerated-at">${detail.secret_regenerated_at ? esc(fmtDate(detail.secret_regenerated_at)) : "Never"}</dd></div>
        </dl>
        <div class="s-row">
          <span class="s-hint" style="flex:1">Replaces the secret. The current one stops working immediately.</span>
          <button type="button" id="kd-regenerate" class="s-btn s-btn--outline" ${regenerating.has(detail.id) ? "disabled" : ""}>${regenerating.has(detail.id) ? "Regenerating…" : "Regenerate key"}</button>
        </div>
      </div>

      <div class="s-row">
        <button type="button" id="kd-view-logs" class="s-btn s-btn--outline">View request logs</button>
      </div>
    `;
  } else if (tab === "children" && detail) {
    const q = (drawerState.childSearch || "").toLowerCase();
    const visible = children.filter(c => !q || c.name.toLowerCase().includes(q) || c.id.toLowerCase().includes(q));
    body = `
      <input id="kd-child-search" class="s-input" type="search" placeholder="Filter ${children.length} child keys…" value="${esc(drawerState.childSearch)}">
      <div class="s-stack" style="gap:8px">
        ${visible.map(c => `<button type="button" class="model-link-row" data-open-child="${esc(c.id)}">
          <div style="min-width:0; flex:1">
            <div>${formatKeyName(c.name)}</div>
            <div class="cell-sub s-num">
              <span>${fmtCost(c.usage?.window_cost || 0)}${c.credit_limit != null ? ` / ${fmtCost(c.credit_limit)}` : ""}</span>
              <span>·</span>
              <span>${fmtCompact(c.usage?.window_tokens || 0)} tok</span>
              <span>·</span>
              <span>${c.disabled ? "Disabled" : "Enabled"}</span>
            </div>
          </div>
          <span class="s-muted">→</span>
        </button>`).join("") || `<div class="s-hint">No child keys match.</div>`}
      </div>
    `;
  } else if (tab === "settings") {
    const mq = (drawerState.modelSearch || "").toLowerCase();
    const isCustom = draft.allowed_models.length > 0;
    const parentAllowedSet = parent
      ? new Set((parent.allowed_models && parent.allowed_models.length)
        ? parent.allowed_models
        : state.catalog.filter(m => !m.private).map(m => m.name))
      : null;
    const eligibleModels = parentAllowedSet
      ? state.catalog.filter(m => parentAllowedSet.has(m.name) || draft.allowed_models.includes(m.name))
      : state.catalog;
    const filteredModels = eligibleModels.filter(m => !mq || m.name.toLowerCase().includes(mq));

    body = `
      <div class="s-field">
        <label class="s-label">Name</label>
        <input id="kf-name" class="s-input" required value="${esc(draft.name)}" placeholder="e.g. shiso-staging">
      </div>

      ${!draft.parent_id ? `<label class="s-switch">
        <span>Can create child keys <span class="s-hint">(tenant parent)</span></span>
        <input id="kf-can-children" type="checkbox" ${draft.can_create_children ? "checked" : ""}>
      </label>` : ""}

      <div class="form-2">
        <div class="s-field">
          <label class="s-label">Credit limit (USD)</label>
          <input id="kf-credit" class="s-input s-num" type="number" step="any" min="0" value="${esc(draft.credit_limit)}" placeholder="unlimited">
        </div>
        <div class="s-field">
          <label class="s-label">Credit reset</label>
          <select id="kf-credit-reset" class="s-select">
            ${["never", "daily", "weekly", "monthly"].map(v => `<option value="${v}" ${draft.credit_limit_reset === v ? "selected" : ""}>${v}</option>`).join("")}
          </select>
        </div>
      </div>

      <div class="form-2">
        <div class="s-field">
          <label class="s-label">Token limit</label>
          <input id="kf-tokens" class="s-input s-num" type="number" step="1" min="0" value="${esc(draft.token_limit)}" placeholder="unlimited">
        </div>
        <div class="s-field">
          <label class="s-label">Token reset</label>
          <select id="kf-tokens-reset" class="s-select">
            ${["never", "daily", "weekly", "monthly"].map(v => `<option value="${v}" ${draft.token_limit_reset === v ? "selected" : ""}>${v}</option>`).join("")}
          </select>
        </div>
      </div>

      <div class="s-field">
        <div class="s-row">
          <span class="s-label">Model access &amp; flex</span>
          <span class="s-spacer"></span>
          <span class="s-small s-muted">${isCustom ? `${draft.allowed_models.length} of ${eligibleModels.length} allowed` : (parent ? `All ${eligibleModels.length} parent models` : "All public")}${draft.flex_models.length ? ` · ${draft.flex_models.length} flex` : ""}</span>
        </div>
        <div class="s-row" style="gap:6px">
          <input id="kf-model-search" class="s-input" style="flex:1" type="search" placeholder="Filter ${eligibleModels.length} models…" value="${esc(drawerState.modelSearch)}">
          ${parent ? `<button type="button" id="kf-match-parent" class="s-btn s-btn--sm">Select all (${parentAllowedSet.size})</button>` : ""}
          ${isCustom ? `<button type="button" id="kf-clear-models" class="s-btn s-btn--ghost s-btn--sm">${parent ? "Clear" : "All public"}</button>` : ""}
        </div>
        <div class="allowlist-box">
          ${filteredModels.map(m => {
            const checked = draft.allowed_models.includes(m.name);
            const isFlex = draft.flex_models.includes(m.name);
            return `<div class="allowlist-item">
              <label>
                <input type="checkbox" data-allow-model="${esc(m.name)}" ${checked ? "checked" : ""}>
                <span style="flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap">${esc(m.name)}</span>
                ${m.private ? `<span class="s-pill s-pill--warn">private</span>` : ""}
              </label>
              <button type="button" class="flex-btn" data-flex-model="${esc(m.name)}" aria-pressed="${isFlex}" title="Force flex service tier on ${esc(m.name)}">flex</button>
            </div>`;
          }).join("") || `<div class="s-hint" style="padding:8px">No models match.</div>`}
        </div>
        <span class="s-hint">${parent
          ? `Scoped to models permitted by <strong>${esc(parent.name)}</strong>. Toggle <strong>flex</strong> to force the flex service tier.`
          : `None checked = all public models (private models always require explicit selection). Toggle <strong>flex</strong> to force the flex service tier.`}</span>
      </div>
    `;
  }

  openDrawer(`
    <div class="drawer-head">
      <div class="s-row">
        <div style="min-width:0">
          <div class="s-row">
            <h2 class="s-h2" style="overflow-wrap:anywhere">${isNew ? "Create API key" : esc(detail.name)}</h2>
            ${!isNew ? (detail.disabled ? `<span class="s-pill s-pill--bad s-pill--dot">Disabled</span>` : `<span class="s-pill s-pill--ok s-pill--dot">Enabled</span>`) : ""}
          </div>
          ${!isNew ? `<div class="s-small s-muted s-mono" style="margin-top:2px">${esc(detail.id)} · ${parent ? `child of ${esc(parent.name)}` : `created ${esc(fmtDate(detail.created_at))}`}</div>` : ""}
        </div>
        <span class="s-spacer"></span>
        <button type="button" class="s-btn s-btn--ghost s-btn--icon" id="drawer-close-btn" aria-label="Close">✕</button>
      </div>
      ${!isNew ? `<div class="s-seg" role="tablist">
        <button type="button" role="tab" data-ktab="overview" aria-selected="${tab === "overview"}">Overview</button>
        ${!detail.parent_id && (detail.can_create_children || children.length) ? `<button type="button" role="tab" data-ktab="children" aria-selected="${tab === "children"}">Children (${children.length})</button>` : ""}
        <button type="button" role="tab" data-ktab="settings" aria-selected="${tab === "settings"}">Limits &amp; Access</button>
      </div>` : ""}
    </div>
    <div class="drawer-body">${body}</div>
    <div class="drawer-foot">
      ${!isNew ? `<button type="button" id="kf-delete" class="s-btn s-btn--danger">Delete${children.length ? ` (+${children.length})` : ""}</button>` : ""}
      <span class="s-spacer"></span>
      <button type="button" id="kf-cancel" class="s-btn s-btn--outline">Cancel</button>
      ${isNew || tab === "settings" ? `<button type="button" id="kf-save" class="s-btn s-btn--primary">${isNew ? "Create key" : "Save changes"}</button>` : ""}
    </div>
  `, {
    onClose: () => {
      selectedKeyId = null;
      drawerState = null;
      if (state.currentTab === "keys") renderKeys({ reload: false });
    },
  });

  $("#drawer-close-btn")?.addEventListener("click", closeDrawer);
  $("#kf-cancel")?.addEventListener("click", closeDrawer);
  $$("[data-ktab]").forEach(b => b.addEventListener("click", () => {
    drawerState.tab = b.dataset.ktab;
    paintKeyDrawer();
  }));

  $("#kd-open-parent")?.addEventListener("click", () => openKeyDrawer(parent.id, "children"));
  $("#kd-enabled")?.addEventListener("change", async e => {
    try {
      await api("/admin/tokens/" + encodeURIComponent(detail.id), {
        method: "PATCH",
        body: JSON.stringify({ disabled: !e.target.checked }),
      });
      detail.disabled = !e.target.checked;
      await loadKeys();
      renderKeys({ reload: false });
      paintKeyDrawer();
      toast(detail.disabled ? "Key disabled" : "Key enabled");
    } catch (err) {
      if (err.message !== "unauthorized") toast(err.message, { error: true });
    }
  });
  $("#kd-regenerate")?.addEventListener("click", () => regenerateKey(detail));
  $("#kd-view-logs")?.addEventListener("click", () => {
    Object.assign(state.logFilter, { token_id: detail.id, model: "", backend: "", status: "", statusChip: "all" });
    closeDrawer();
    location.hash = "#/logs";
  });

  $("#kd-child-search")?.addEventListener("input", e => {
    drawerState.childSearch = e.target.value;
    paintKeyDrawer();
    const inp = $("#kd-child-search");
    inp?.focus();
    inp?.setSelectionRange(inp.value.length, inp.value.length);
  });
  $$("[data-open-child]").forEach(btn => btn.addEventListener("click", () => {
    openKeyDrawer(btn.dataset.openChild, "overview");
  }));

  $("#kf-name")?.addEventListener("input", e => { draft.name = e.target.value; });
  $("#kf-can-children")?.addEventListener("change", e => { draft.can_create_children = e.target.checked; });
  $("#kf-credit")?.addEventListener("input", e => { draft.credit_limit = e.target.value; });
  $("#kf-credit-reset")?.addEventListener("change", e => { draft.credit_limit_reset = e.target.value; });
  $("#kf-tokens")?.addEventListener("input", e => { draft.token_limit = e.target.value; });
  $("#kf-tokens-reset")?.addEventListener("change", e => { draft.token_limit_reset = e.target.value; });
  $("#kf-model-search")?.addEventListener("input", e => {
    drawerState.modelSearch = e.target.value;
    paintKeyDrawer();
    const inp = $("#kf-model-search");
    inp?.focus();
    inp?.setSelectionRange(inp.value.length, inp.value.length);
  });
  $("#kf-match-parent")?.addEventListener("click", () => {
    if (!parent) return;
    draft.allowed_models = (parent.allowed_models && parent.allowed_models.length)
      ? [...parent.allowed_models]
      : state.catalog.filter(m => !m.private).map(m => m.name);
    draft.flex_models = parent.flex_models ? [...parent.flex_models] : [];
    paintKeyDrawer();
    toast(`Selected ${draft.allowed_models.length} models from ${parent.name}`);
  });
  $("#kf-clear-models")?.addEventListener("click", () => {
    draft.allowed_models = [];
    paintKeyDrawer();
  });
  $$("[data-allow-model]").forEach(cb => cb.addEventListener("change", () => {
    const s = new Set(draft.allowed_models);
    if (cb.checked) s.add(cb.dataset.allowModel); else s.delete(cb.dataset.allowModel);
    draft.allowed_models = [...s];
    paintKeyDrawer();
  }));
  $$("[data-flex-model]").forEach(btn => btn.addEventListener("click", () => {
    const s = new Set(draft.flex_models);
    if (s.has(btn.dataset.flexModel)) s.delete(btn.dataset.flexModel); else s.add(btn.dataset.flexModel);
    draft.flex_models = [...s];
    paintKeyDrawer();
  }));

  $("#kf-save")?.addEventListener("click", saveKey);
  $("#kf-delete")?.addEventListener("click", deleteKey);
}

async function saveKey() {
  const { isNew, detail, draft } = drawerState;
  try {
    if (!draft.name.trim()) throw new Error("Key name is required");
    const optNum = v => String(v ?? "").trim() === "" ? null : Number(v);
    const body = {
      name: draft.name.trim(),
      credit_limit: optNum(draft.credit_limit),
      credit_limit_reset: draft.credit_limit_reset,
      token_limit: optNum(draft.token_limit),
      token_limit_reset: draft.token_limit_reset,
      allowed_models: draft.allowed_models.length ? draft.allowed_models : null,
      flex_models: draft.flex_models.length ? draft.flex_models : null,
    };
    if (!draft.parent_id) body.can_create_children = !!draft.can_create_children;

    if (isNew) {
      const created = await api("/admin/tokens", { method: "POST", body: JSON.stringify(body) });
      closeDrawer();
      await showSecret({ title: "Key created", name: created.name, secret: created.token });
      if (state.currentTab === "keys") await renderKeys({ reload: true });
    } else {
      await api("/admin/tokens/" + encodeURIComponent(detail.id), { method: "PATCH", body: JSON.stringify(body) });
      closeDrawer();
      toast("API key saved");
      await renderKeys({ reload: true });
    }
  } catch (err) {
    if (err.message !== "unauthorized") toast(err.message, { error: true });
  }
}

async function regenerateKey(detail) {
  if (regenerating.has(detail.id)) return;
  const childCount = (detail.children || []).length;
  const msg = [
    `Regenerate key "${detail.name}"?`,
    "The current key stops working immediately. Every service using it will fail until you give it the new key. Limits and usage history stay.",
  ];
  if (childCount > 0) {
    msg.push(`Its ${childCount} child ${childCount === 1 ? "key keeps" : "keys keep"} working. After a leak, review them too.`);
  }
  if (!confirm(msg.join("\n\n"))) return;

  const path = "/admin/tokens/" + encodeURIComponent(detail.id);
  const before = detail.secret_regenerated_at;
  let done = null;
  let failure = null;
  regenerating.add(detail.id);
  repaintOverview(detail.id);
  try {
    done = await api(path + "/regenerate", { method: "POST" });
    setRegeneratedAt(detail, done.secret_regenerated_at);
  } catch (err) {
    failure = err;
    // A lost answer is not a refusal: the old key may be dead already, and
    // only the date can tell.
    if (err.message !== "unauthorized") {
      const now = await api(path).catch(() => null);
      if (now) setRegeneratedAt(detail, now.secret_regenerated_at);
      failure = new Error(regenerationFailure(detail.name, err, before, now));
    }
  } finally {
    regenerating.delete(detail.id);
    repaintOverview(detail.id);
  }
  if (failure) {
    if (failure.message !== "unauthorized") alert(failure.message);
    return;
  }

  // Counted by the router with the change, so it includes a child created
  // after this drawer was opened.
  const kids = (done.warnings || []).find(w => w.code === "child_keys_unchanged");
  await showSecret({
    title: "Key regenerated",
    name: done.name,
    secret: done.token,
    note: kids ? `${kids.message} After a leak, review them too.` : "",
  });
  $("#kd-regenerate")?.focus();
}

function regenerationFailure(name, err, before, now) {
  const head = `Regenerating "${name}" failed: ${err.message}`;
  if (!now) return `${head}\n\nThe router could not be asked whether the key changed. The current key may have stopped working: check "Last regenerated" before you rely on it.`;
  if (now.secret_regenerated_at !== before) return `${head}\n\nThe key was replaced, but its new secret did not arrive and cannot be shown again. The old key no longer works. Regenerate it again to get a key you can use.`;
  return `${head}\n\n"Last regenerated" has not changed, so the current key should still work.`;
}

// The drawer may have been closed and opened again meanwhile, with a fresh copy
// of the key read before the change.
function setRegeneratedAt(detail, at) {
  detail.secret_regenerated_at = at;
  if (drawerState?.detail?.id === detail.id) drawerState.detail.secret_regenerated_at = at;
}

// Only the overview shows regeneration; repainting another tab would take the
// focus out of a field being edited.
function repaintOverview(id) {
  if (drawerState?.detail?.id === id && drawerState.tab === "overview") paintKeyDrawer();
}

async function deleteKey() {
  const detail = drawerState.detail;
  const childCount = (detail.children || []).length;
  const msg = childCount > 0
    ? `Delete key "${detail.name}" and its ${childCount} child ${childCount === 1 ? "key" : "keys"}? This cannot be undone.`
    : `Delete key "${detail.name}"? This cannot be undone.`;
  if (!confirm(msg)) return;
  try {
    await api("/admin/tokens/" + encodeURIComponent(detail.id), { method: "DELETE" });
    closeDrawer();
    toast(`Deleted ${detail.name}`);
    await renderKeys({ reload: true });
  } catch (err) {
    if (err.message !== "unauthorized") toast(err.message, { error: true });
  }
}
