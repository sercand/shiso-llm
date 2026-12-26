import {
  state,
  clearLoginPoll,
  providerDescriptor,
  providerDisplayName,
  modelsUsingBackend,
  backendNeedsAttention,
} from "../state.js";
import { $, $$, esc, api, loadCatalog, fmtDate } from "../api.js";
import { setTopbar, updateNavCounts, openDrawer, closeDrawer, toast } from "../ui.js";

const KINDS = ["openai", "anthropic"];
const SCHEDULING_CLASSES = [
  ["unrestricted", "Unrestricted", "Not on a contended device. Only its own concurrency limit applies."],
  ["exempt", "Exempt", "On a device with a group, but never waits for the lease — for work cheap enough to interleave, like a small embedder."],
  ["grouped", "Grouped", "Takes turns holding the device's lease with the group's other grouped members. Requires a token cap."],
];

let selectedBackend = null;
let drawerState = null;

// A subscription reports only how much of its allowance is used, no dollars.
function usagePctHtml(snap) {
  const pct = Math.max(0, Math.min(100, Number(snap.usage_pct)));
  const cls = pct >= 95 ? "s-meter--bad" : pct >= 75 ? "s-meter--warn" : "";
  return `<div class="budget-top s-num"><span>${Math.round(pct)}% used</span></div>
    <div class="s-meter ${cls}"><span style="width:${pct.toFixed(1)}%"></span></div>
    ${snap.reset_at ? `<div class="s-small s-muted s-num">resets ${esc(fmtDate(snap.reset_at))}</div>` : ""}`;
}

function backendStatusHtml(b) {
  const rt = b.runtime || {};
  const desc = providerDescriptor(b.provider_type);
  const supportsBudget = !!(desc && desc.supports_budget_poll);
  const snap = rt.budget;
  const isVibe = b.provider_type === "mistral" && b.provider_config && b.provider_config.auth_mode === "vibe_login";
  const parts = [];

  const cooldownMs = rt.cooldown_until ? new Date(rt.cooldown_until).getTime() : NaN;
  const cooldownSecs = Number.isFinite(cooldownMs) && cooldownMs > Date.now()
    ? Math.max(1, Math.ceil((cooldownMs - Date.now()) / 1000))
    : 0;

  if (rt.auth_status === "expired") {
    parts.push(`<div class="s-row" style="gap:6px">
      <span class="s-pill s-pill--bad s-pill--dot">Auth expired</span>
      <button type="button" class="s-btn s-btn--sm s-btn--outline" data-relogin="${esc(b.name)}" data-vibe="${isVibe ? "1" : ""}">Re-login</button>
    </div>`);
  } else if (rt.auth_status === "missing_key") {
    parts.push(`<span class="s-pill s-pill--warn s-pill--dot">Missing key</span>`);
  } else if (cooldownSecs > 0) {
    parts.push(`<span class="s-pill s-pill--warn s-pill--dot" title="Rate-limited until ${esc(fmtDate(rt.cooldown_until))}">Cooldown ${cooldownSecs}s</span>`);
  } else if (snap && snap.status === "exhausted") {
    parts.push(`<span class="s-pill s-pill--bad s-pill--dot" title="${esc(snap.error || "")}">Budget exhausted</span>`);
  } else if (snap && snap.status === "error") {
    parts.push(`<span class="s-pill s-pill--warn s-pill--dot" title="${esc(snap.error || "budget poll failed")}">Poll error</span>`);
  } else {
    parts.push(`<span class="s-pill s-pill--ok s-pill--dot">Ready</span>`);
  }

  if (snap && snap.remaining_usd != null && snap.limit_usd != null) {
    const rem = Number(snap.remaining_usd);
    const lim = Number(snap.limit_usd);
    const usedPct = snap.usage_pct != null
      ? Number(snap.usage_pct)
      : (lim > 0 ? Math.max(0, Math.min(100, (1 - rem / lim) * 100)) : 0);
    const clamped = Math.max(0, Math.min(100, usedPct));
    const cls = clamped >= 95 ? "s-meter--bad" : clamped >= 75 ? "s-meter--warn" : "";
    const deplParts = [];
    if (snap.estimated_depletion_at) {
      deplParts.push(`~depletes ${String(snap.estimated_depletion_at).slice(0, 10)}`);
    }
    if (snap.burn_rate_usd_per_day != null && Number.isFinite(Number(snap.burn_rate_usd_per_day))) {
      deplParts.push(`$${Number(snap.burn_rate_usd_per_day).toFixed(2)}/d`);
    }
    const deplTitle = snap.reset_at ? `Resets ${fmtDate(snap.reset_at)}` : "";
    parts.push(`<div class="budget-box">
      <div class="budget-top s-num">
        <span>$${rem.toFixed(2)} left</span>
        <span class="s-muted">of $${lim.toFixed(2)}</span>
      </div>
      <div class="s-meter ${cls}"><span style="width:${clamped.toFixed(1)}%"></span></div>
      ${deplParts.length ? `<div class="s-small s-muted s-num" title="${esc(deplTitle)}">${esc(deplParts.join(" · "))}</div>` : ""}
    </div>`);
  } else if (snap && snap.remaining_usd == null && snap.usage_pct != null) {
    parts.push(`<div class="budget-box">${usagePctHtml(snap)}</div>`);
  } else if (supportsBudget && snap && snap.remaining_usd != null) {
    parts.push(`<span class="s-small s-num">$${Number(snap.remaining_usd).toFixed(2)} left</span>`);
  } else {
    const cred = b.api_key_env
      ? `env: ${b.api_key_env}`
      : b.has_api_key
        ? (isVibe ? "vibe token" : "stored key")
        : (isVibe ? "not signed in" : "no auth");
    parts.push(`<span class="s-small s-muted s-mono">${esc(cred)}</span>`);
  }

  return `<div class="s-stack" style="gap:4px">${parts.join("")}</div>`;
}

function backendSchedulingHtml(b) {
  const conc = b.max_concurrency != null ? `≤${b.max_concurrency}` : "";
  if (b.scheduling_class === "grouped") {
    return `<div class="s-stack" style="gap:3px">
      <div><span class="s-pill s-pill--warn">leased · ${esc(b.exclusive_group_id || "?")}</span></div>
      <div class="s-small s-muted s-num">cap ${b.max_tokens_cap ?? "—"} tok${conc ? " · " + conc : ""}</div>
    </div>`;
  }
  if (b.scheduling_class === "exempt") {
    return `<div class="s-stack" style="gap:3px">
      <div><span class="s-pill">exempt · ${esc(b.exclusive_group_id || "?")}</span></div>
      ${conc ? `<div class="s-small s-muted s-num">${conc} in flight</div>` : ""}
    </div>`;
  }
  return conc ? `<span class="s-small s-muted s-num">${conc} in flight</span>` : `<span class="s-muted">—</span>`;
}

export async function renderBackends({ reload = true } = {}) {
  if (reload) await loadCatalog();
  updateNavCounts();

  const f = state.backendFilter;
  const attnCount = state.backends.filter(backendNeedsAttention).length;
  const groupedCount = state.backends.filter(b => b.scheduling_class !== "unrestricted").length;
  const unusedCount = state.backends.filter(b => modelsUsingBackend(b.name).length === 0).length;
  const q = f.query.trim().toLowerCase();

  const filtered = state.backends.filter(b => {
    if (f.quick === "attention" && !backendNeedsAttention(b)) return false;
    if (f.quick === "grouped" && b.scheduling_class === "unrestricted") return false;
    if (f.quick === "unused" && modelsUsingBackend(b.name).length > 0) return false;
    if (f.provider && (b.provider_type || "generic") !== f.provider) return false;
    if (q) {
      const hay = [
        b.name, b.provider_type || "generic", b.base_url, b.anthropic_base_url || "",
        ...b.kinds, ...modelsUsingBackend(b.name).map(m => m.name),
      ].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  setTopbar(
    "Backends",
    `${state.backends.length} configured${attnCount ? ` · <span style="color:var(--shiso-warn)">${attnCount} need attention</span>` : ""} · click a row to inspect or edit`,
    `<button type="button" id="add-backend-btn" class="s-btn s-btn--primary">Add backend</button>`
  );
  $("#add-backend-btn")?.addEventListener("click", () => openBackendDrawer(null));

  const providerList = state.providers.length
    ? state.providers
    : [{ id: "generic", display_name: "Generic" }];

  const rows = filtered.map(b => {
    const used = modelsUsingBackend(b.name);
    const pt = b.provider_type || "generic";
    return `<tr class="clickable-row" data-backend="${esc(b.name)}" aria-selected="${selectedBackend === b.name}">
      <td class="s-wrap">
        <div class="cell-title">
          <span>${esc(b.name)}</span>
          ${pt !== "generic" ? `<span class="s-pill s-pill--soft">${esc(providerDisplayName(pt))}</span>` : ""}
        </div>
        <div class="cell-sub">
          ${b.kinds.map(k => `<span class="s-mono">${esc(k)}</span>`).join("<span>·</span>")}
          <span>·</span>
          <span class="s-mono">${esc(b.base_url.replace(/^https?:\/\//, ""))}</span>
        </div>
      </td>
      <td>${backendStatusHtml(b)}</td>
      <td>${backendSchedulingHtml(b)}</td>
      <td class="s-right">
        ${used.length
          ? `<span class="s-pill">${used.length} ${used.length === 1 ? "model" : "models"}</span>`
          : `<span class="s-small s-muted">unused</span>`}
      </td>
    </tr>`;
  }).join("");

  $("#main").innerHTML = `
    <div class="toolbar">
      <button type="button" class="s-chip" data-bquick="all" aria-pressed="${f.quick === "all"}">All <span>${state.backends.length}</span></button>
      ${attnCount ? `<button type="button" class="s-chip" data-bquick="attention" aria-pressed="${f.quick === "attention"}">Needs attention <span>${attnCount}</span></button>` : ""}
      <button type="button" class="s-chip" data-bquick="grouped" aria-pressed="${f.quick === "grouped"}">On device group <span>${groupedCount}</span></button>
      <button type="button" class="s-chip" data-bquick="unused" aria-pressed="${f.quick === "unused"}">Unused <span>${unusedCount}</span></button>
      <span class="s-spacer"></span>
      <select id="b-provider-filter" class="s-select" style="width:auto" aria-label="Provider filter">
        <option value="">All providers</option>
        ${providerList.map(p => `<option value="${esc(p.id)}" ${f.provider === p.id ? "selected" : ""}>${esc(p.display_name)}</option>`).join("")}
      </select>
    </div>

    <section class="s-card">
      <div class="s-table-wrap">
        <table class="s-table">
          <thead>
            <tr>
              <th>Backend</th>
              <th>Status &amp; budget</th>
              <th>Scheduling</th>
              <th class="s-right">Models</th>
            </tr>
          </thead>
          <tbody>
            ${rows || `<tr><td colspan="4" class="s-muted" style="text-align:center; padding:28px 0">${state.backends.length ? "No backends match these filters." : "No backends yet."}</td></tr>`}
          </tbody>
        </table>
      </div>
    </section>
  `;

  $$("[data-bquick]").forEach(btn => btn.addEventListener("click", () => {
    const v = btn.dataset.bquick;
    f.quick = f.quick === v ? "all" : v;
    renderBackends({ reload: false });
  }));
  $("#b-provider-filter")?.addEventListener("change", e => {
    f.provider = e.target.value;
    renderBackends({ reload: false });
  });
  $$("[data-relogin]").forEach(btn => btn.addEventListener("click", e => {
    e.stopPropagation();
    openBackendDrawer(btn.dataset.relogin, { tab: "auth", startLogin: btn.dataset.vibe === "1" });
  }));
  $$("tr[data-backend]").forEach(tr => tr.addEventListener("click", () => {
    openBackendDrawer(tr.dataset.backend);
  }));
}

export function openBackendDrawer(name, { tab = "connection", startLogin = false } = {}) {
  clearLoginPoll();
  const existing = name ? state.backends.find(b => b.name === name) : null;
  selectedBackend = existing ? existing.name : null;

  const cfg = (existing && existing.provider_config) || {};
  const draft = existing ? {
    name: existing.name,
    provider_type: existing.provider_type || "generic",
    kinds: [...existing.kinds],
    base_url: existing.base_url || "",
    anthropic_base_url: existing.anthropic_base_url || "",
    anthropic_version: existing.anthropic_version || "",
    inject_usage: existing.inject_usage !== false,
    api_key: "",
    api_key_env: existing.api_key_env || "",
    has_api_key: !!existing.has_api_key,
    clear_credential: false,
    scheduling_class: existing.scheduling_class || "unrestricted",
    exclusive_group_id: existing.exclusive_group_id || "",
    max_concurrency: existing.max_concurrency ?? "",
    max_tokens_cap: existing.max_tokens_cap ?? "",
    tok_s_estimate: existing.tok_s_estimate ?? "",
    auth_mode: cfg.auth_mode || "api_key",
    call_source: cfg.call_source || "",
    user_agent: cfg.user_agent || "",
    extra_metadata: cfg.extra_metadata && Object.keys(cfg.extra_metadata).length ? JSON.stringify(cfg.extra_metadata, null, 2) : "",
    use_balance: !!cfg.use_balance,
    budget_poll_interval_secs: cfg.budget_poll_interval_secs ?? "",
    budget_limit_usd: existing.budget_limit_usd ?? "",
    budget_reset_interval: existing.budget_reset_interval || "monthly",
    runtime: existing.runtime || {},
  } : {
    name: "",
    provider_type: "generic",
    kinds: ["openai"],
    base_url: "",
    anthropic_base_url: "",
    anthropic_version: "",
    inject_usage: true,
    api_key: "",
    api_key_env: "",
    has_api_key: false,
    clear_credential: false,
    scheduling_class: "unrestricted",
    exclusive_group_id: "",
    max_concurrency: "",
    max_tokens_cap: "",
    tok_s_estimate: "",
    auth_mode: "api_key",
    call_source: "",
    user_agent: "",
    extra_metadata: "",
    use_balance: false,
    budget_poll_interval_secs: "",
    budget_limit_usd: "",
    budget_reset_interval: "monthly",
    runtime: {},
  };

  drawerState = { isNew: !existing, existing, tab, draft, loginView: null };
  renderBackends({ reload: false });
  paintBackendDrawer();

  const savedVibe = !!(existing && draft.provider_type === "mistral" && draft.auth_mode === "vibe_login");
  if (savedVibe) {
    if (startLogin) startMistralLogin(existing.name);
    else pollMistralLogin(existing.name, true);
  }
}

function renderMistralLoginBox() {
  const view = drawerState && drawerState.loginView;
  if (!view || view.status === "idle") return "";
  if (view.status === "pending") {
    const safeUrl = view.sign_in_url && /^https?:\/\//i.test(view.sign_in_url) ? view.sign_in_url : null;
    return `<div class="s-alert" style="flex-direction:column; align-items:flex-start">
      <div class="s-row" style="width:100%; justify-content:space-between">
        <span class="s-pill s-pill--live">Waiting for sign-in…</span>
        <button type="button" id="mistral-login-cancel" class="s-btn s-btn--sm s-btn--ghost">Cancel</button>
      </div>
      ${safeUrl ? `<a href="${esc(safeUrl)}" target="_blank" rel="noopener noreferrer" class="s-mono s-small" style="word-break:break-all">${esc(safeUrl)}</a>` : ""}
      ${view.expires_at ? `<div class="s-small s-muted">Expires ${esc(fmtDate(view.expires_at))}</div>` : ""}
    </div>`;
  }
  if (view.status === "completed") {
    return `<div class="s-alert s-alert--ok">Signed in with Mistral. Credentials saved.</div>`;
  }
  return `<div class="s-alert s-alert--bad">Login ${esc(view.status)}${view.error ? `: ${esc(view.error)}` : ""}</div>`;
}

async function pollMistralLogin(name, startTimerIfPending = false) {
  if (!drawerState || drawerState.draft.name !== name) { clearLoginPoll(); return; }
  try {
    const view = await api("/admin/backends/" + encodeURIComponent(name) + "/login/status");
    drawerState.loginView = view;
    paintBackendDrawer();
    if (view.status === "pending" && startTimerIfPending && state.loginPollTimer == null) {
      state.loginPollTimer = setInterval(() => pollMistralLogin(name), 2000);
    } else if (view.status !== "pending") {
      clearLoginPoll();
      if (view.status === "completed") {
        await loadCatalog();
        renderBackends({ reload: false });
      }
    }
  } catch (e) {
    clearLoginPoll();
    if (e.message !== "unauthorized") toast(e.message, { error: true });
  }
}

async function startMistralLogin(name) {
  clearLoginPoll();
  try {
    const view = await api("/admin/backends/" + encodeURIComponent(name) + "/login/start", { method: "POST" });
    drawerState.loginView = view;
    paintBackendDrawer();
    if (view.status === "pending") {
      state.loginPollTimer = setInterval(() => pollMistralLogin(name), 2000);
    }
  } catch (e) {
    if (e.message !== "unauthorized") toast(e.message, { error: true });
  }
}

async function cancelMistralLogin(name) {
  clearLoginPoll();
  try {
    const view = await api("/admin/backends/" + encodeURIComponent(name) + "/login/cancel", { method: "POST" });
    drawerState.loginView = view;
    paintBackendDrawer();
  } catch (e) {
    if (e.message !== "unauthorized") toast(e.message, { error: true });
  }
}

function paintBackendDrawer() {
  if (!drawerState) return;
  const { isNew, existing, tab, draft } = drawerState;
  const pt = draft.provider_type || "generic";
  const desc = providerDescriptor(pt);
  const providerList = state.providers.length ? state.providers : [{ id: "generic", display_name: "Generic" }];
  const canChangeProvider = isNew || (existing && (existing.provider_type || "generic") === "generic");
  const isMistral = pt === "mistral";
  const isVibe = isMistral && draft.auth_mode === "vibe_login";
  const isOpencodeGo = pt === "opencode-go";
  const savedVibe = !!(existing && existing.provider_type === "mistral" && isVibe && existing.provider_config?.auth_mode === "vibe_login");
  const supportsBudget = !!(desc && desc.supports_budget_poll);
  const used = isNew ? [] : modelsUsingBackend(draft.name);

  let body = "";
  if (tab === "connection") {
    const showAdv = !!(draft.anthropic_base_url || draft.anthropic_version || !draft.inject_usage);
    body = `
      <div class="form-2">
        <div class="s-field">
          <label class="s-label">Name</label>
          <input id="bf-name" class="s-input" value="${esc(draft.name)}" ${isNew ? "" : "readonly"} placeholder="openai">
          ${isNew ? "" : `<span class="s-hint">Cannot be changed.</span>`}
        </div>
        <div class="s-field">
          <label class="s-label">Provider type</label>
          <select id="bf-pt" class="s-select" ${canChangeProvider ? "" : "disabled"}>
            ${providerList.map(p => `<option value="${esc(p.id)}" ${p.id === pt ? "selected" : ""}>${esc(p.display_name)}</option>`).join("")}
          </select>
          ${isNew ? "" : canChangeProvider
            ? `<span class="s-hint">Migrate one-way from Generic to a typed provider.</span>`
            : `<span class="s-hint">Immutable once set to a typed provider.</span>`}
        </div>
      </div>

      <div class="s-field">
        <label class="s-label">Base URL</label>
        <input id="bf-url" class="s-input s-mono" value="${esc(draft.base_url)}" placeholder="https://api.openai.com">
      </div>

      <div class="s-field">
        <span class="s-label">API protocols</span>
        <div class="s-row" style="gap:16px">
          ${KINDS.map(k => `<label class="s-check">
            <input type="checkbox" data-bf-kind="${k}" ${draft.kinds.includes(k) ? "checked" : ""}> ${k}
          </label>`).join("")}
        </div>
        <span class="s-hint">openai serves chat, responses, embeddings, audio, images &amp; scoring; anthropic serves /v1/messages.</span>
      </div>

      <details class="s-disclosure" ${showAdv ? "open" : ""}>
        <summary>Advanced endpoint options <span>▾</span></summary>
        <div class="s-stack">
          <div class="s-field">
            <label class="s-label">Anthropic base URL (optional)</label>
            <input id="bf-anth-url" class="s-input s-mono" value="${esc(draft.anthropic_base_url)}" placeholder="same as base URL">
            <span class="s-hint">Used only for <code>/v1/messages</code> when the provider exposes Anthropic on a different endpoint.</span>
          </div>
          <div class="s-field">
            <label class="s-label">anthropic-version header</label>
            <input id="bf-anth-ver" class="s-input s-mono" value="${esc(draft.anthropic_version)}" placeholder="2023-06-01">
          </div>
          <label class="s-switch">
            <span>Inject <code>stream_options.include_usage</code></span>
            <input id="bf-inject" type="checkbox" ${draft.inject_usage ? "checked" : ""}>
          </label>
        </div>
      </details>
    `;
  } else if (tab === "auth") {
    const snap = draft.runtime?.budget;
    body = `
      ${isMistral ? `<div class="s-field">
        <span class="s-label">Mistral auth mode</span>
        <div class="s-seg" role="group">
          <button type="button" data-auth-mode="api_key" aria-pressed="${!isVibe}">API key</button>
          <button type="button" data-auth-mode="vibe_login" aria-pressed="${isVibe}">Vibe login (OAuth)</button>
        </div>
      </div>` : ""}

      ${isVibe ? `
        <div class="s-inset s-stack">
          ${savedVibe ? `<div class="s-row">
            <div>
              <div class="s-label">Mistral Vibe OAuth</div>
              <div class="s-hint">Sign in to refresh your OAuth token.</div>
            </div>
            <span class="s-spacer"></span>
            <button type="button" id="mistral-login-start" class="s-btn s-btn--primary s-btn--sm">Login with Mistral</button>
          </div>${renderMistralLoginBox()}` : `<p class="s-hint" style="margin:0">Save this backend first to start interactive Mistral Vibe login, or paste a token below.</p>`}
        </div>
        <details class="s-disclosure">
          <summary>Vibe headers, metadata &amp; manual token <span>▾</span></summary>
          <div class="s-stack">
            <div class="form-2">
              <div class="s-field">
                <label class="s-label">Call source (optional)</label>
                <input id="bf-call-src" class="s-input" value="${esc(draft.call_source)}" placeholder="vibe_code">
              </div>
              <div class="s-field">
                <label class="s-label">User-Agent (optional)</label>
                <input id="bf-ua" class="s-input" value="${esc(draft.user_agent)}" placeholder="mistral-client-python/...">
              </div>
            </div>
            <div class="s-field">
              <label class="s-label">Extra metadata (optional JSON)</label>
              <textarea id="bf-meta" class="s-textarea s-mono" rows="2" placeholder='{"key": "value"}'>${esc(draft.extra_metadata)}</textarea>
            </div>
            <div class="s-field">
              <label class="s-label">Paste API key manually</label>
              <input id="bf-key" class="s-input" type="password" autocomplete="new-password" value="${esc(draft.api_key)}" placeholder="${draft.has_api_key ? "unchanged" : "paste token"}">
            </div>
          </div>
        </details>
      ` : `
        <div class="form-2">
          <div class="s-field">
            <label class="s-label">Stored API key</label>
            <input id="bf-key" class="s-input" type="password" autocomplete="new-password" value="${esc(draft.api_key)}" placeholder="${draft.has_api_key ? "unchanged" : "none"}">
          </div>
          <div class="s-field">
            <label class="s-label">…or key from env var</label>
            <input id="bf-env" class="s-input s-mono" value="${esc(draft.api_key_env)}" placeholder="OPENAI_API_KEY">
          </div>
        </div>
      `}

      ${existing && (existing.has_api_key || existing.api_key_env) ? `
        <label class="s-check s-small">
          <input id="bf-clear-cred" type="checkbox" ${draft.clear_credential ? "checked" : ""}>
          <span>Remove stored credential (send no auth header)</span>
        </label>
      ` : ""}

      <div class="s-inset s-stack">
        <div class="s-row">
          <span class="s-label">Budget &amp; credit limit</span>
          <span class="s-spacer"></span>
          ${supportsBudget && existing && existing.provider_type === pt ? `<button type="button" id="bf-refresh-budget" class="s-btn s-btn--sm">↻ Refresh now</button>` : ""}
        </div>
        ${snap && snap.remaining_usd != null && snap.limit_usd != null ? `
          <div class="s-field">
            <div class="budget-top s-num">
              <span>$${Number(snap.remaining_usd).toFixed(2)} remaining</span>
              <span class="s-muted">of $${Number(snap.limit_usd).toFixed(2)}</span>
            </div>
            <div class="s-meter"><span style="width:${Math.max(0, Math.min(100, (1 - snap.remaining_usd / snap.limit_usd) * 100)).toFixed(1)}%"></span></div>
            ${(snap.estimated_depletion_at || snap.burn_rate_usd_per_day != null || snap.reset_at) ? `
              <div class="s-small s-muted s-num">
                ${[
                  snap.estimated_depletion_at ? `~depletes ${String(snap.estimated_depletion_at).slice(0, 10)}` : "",
                  snap.burn_rate_usd_per_day != null ? `$${Number(snap.burn_rate_usd_per_day).toFixed(2)}/day` : "",
                  snap.reset_at ? `resets ${String(snap.reset_at).slice(0, 10)}` : "",
                ].filter(Boolean).map(esc).join(" · ")}
              </div>
            ` : ""}
          </div>
        ` : snap && snap.usage_pct != null ? `
          <div class="s-field">${usagePctHtml(snap)}</div>
        ` : `<span class="s-hint">${snap?.error ? esc(snap.error) : supportsBudget ? "No budget snapshot yet." : "Set a local credit limit below to track spend and predict depletion."}</span>`}
        <div class="form-2">
          <div class="s-field">
            <label class="s-label">Local credit limit (USD)</label>
            <input id="bf-budget-limit" class="s-input s-num" type="number" min="0" step="any" value="${esc(draft.budget_limit_usd)}" placeholder="unlimited">
          </div>
          <div class="s-field">
            <label class="s-label">Reset interval</label>
            <select id="bf-budget-interval" class="s-select">
              ${[["monthly", "Monthly (UTC)"], ["weekly", "Weekly (Mon UTC)"], ["daily", "Daily (UTC)"], ["never", "Never (total)"]].map(([v, label]) =>
                `<option value="${v}" ${(draft.budget_reset_interval || "monthly") === v ? "selected" : ""}>${label}</option>`
              ).join("")}
            </select>
          </div>
        </div>
        <span class="s-hint">When spend reaches this limit, routing hard-skips this backend and fails over to the next priority.</span>
        ${isOpencodeGo ? `
          <label class="s-switch">
            <span>Keep using at the limit (spends OpenCode balance)</span>
            <input id="bf-use-balance" type="checkbox" ${draft.use_balance ? "checked" : ""}>
          </label>
          <span class="s-hint">Off: requests fail over to the next priority at a usage limit. On: they continue, if "Use balance" is enabled in your OpenCode account.</span>
        ` : ""}
        ${supportsBudget ? `
          <div class="s-field">
            <label class="s-label">Remote poll interval (seconds, optional)</label>
            <input id="bf-poll" class="s-input s-num" type="number" min="10" step="1" value="${esc(draft.budget_poll_interval_secs)}" placeholder="default (${desc?.default_budget_poll_interval_secs ?? 60}s)">
            <span class="s-hint">Minimum 10 seconds. Leave blank for provider default.</span>
          </div>
        ` : ""}
      </div>
    `;
  } else if (tab === "scheduling") {
    const cls = draft.scheduling_class || "unrestricted";
    const help = SCHEDULING_CLASSES.find(([v]) => v === cls)?.[2] || "";
    body = `
      <div class="s-field">
        <span class="s-label">Scheduling class</span>
        <div class="s-seg" role="group">
          ${SCHEDULING_CLASSES.map(([v, label]) => `<button type="button" data-sched-cls="${v}" aria-pressed="${cls === v}">${label}</button>`).join("")}
        </div>
        <span class="s-hint">${esc(help)}</span>
      </div>

      ${cls !== "unrestricted" ? `
        <div class="s-field">
          <label class="s-label">Exclusive group</label>
          <select id="bf-group" class="s-select">
            <option value="">none</option>
            ${state.groups.map(g => `<option value="${esc(g.id)}" ${draft.exclusive_group_id === g.id ? "selected" : ""}>${esc(g.id)}</option>`).join("")}
          </select>
          ${state.groups.length ? "" : `<span class="s-hint" style="color:var(--shiso-warn)">No groups defined yet — add one on the Groups tab.</span>`}
        </div>
      ` : ""}

      <div class="form-3">
        <div class="s-field">
          <label class="s-label">Max concurrency</label>
          <input id="bf-conc" class="s-input s-num" type="number" min="1" step="1" value="${esc(draft.max_concurrency)}" placeholder="unlimited">
        </div>
        <div class="s-field">
          <label class="s-label">Max tokens cap</label>
          <input id="bf-cap" class="s-input s-num" type="number" min="1" step="1" value="${esc(draft.max_tokens_cap)}" placeholder="${cls === "grouped" ? "required" : "uncapped"}">
        </div>
        <div class="s-field">
          <label class="s-label">Throughput (tok/s)</label>
          <input id="bf-toks" class="s-input s-num" type="number" min="0" step="any" value="${esc(draft.tok_s_estimate)}" placeholder="—">
        </div>
      </div>
      <span class="s-hint">A grouped backend must be token-capped: the cap bounds how long the device takes to drain, and with it every other member's queue wait.</span>
    `;
  } else if (tab === "models") {
    body = used.length
      ? `<div class="s-stack" style="gap:8px">
          ${used.map(m => `<button type="button" class="model-link-row" data-jump-model="${esc(m.name)}">
            <div>
              <div class="s-label">${esc(m.name)}</div>
              <div class="s-hint">${m.targets.length} ${m.targets.length === 1 ? "target" : "targets"}</div>
            </div>
            <span class="s-muted">→</span>
          </button>`).join("")}
          <a href="#/analytics/providers/${encodeURIComponent(draft.name)}" class="s-btn s-btn--outline" style="justify-self:start; margin-top:4px" id="bf-analytics-link">View provider analytics</a>
        </div>`
      : `<div class="s-alert">No models route to this backend yet.</div>`;
  }

  openDrawer(`
    <div class="drawer-head">
      <div class="s-row">
        <div style="min-width:0">
          <div class="s-row">
            <h2 class="s-h2">${isNew ? "Add backend" : esc(draft.name)}</h2>
            ${pt !== "generic" ? `<span class="s-pill s-pill--soft">${esc(providerDisplayName(pt))}</span>` : ""}
          </div>
          ${!isNew ? `<div class="s-small s-muted" style="margin-top:2px">${used.length ? `Used by ${used.length} ${used.length === 1 ? "model" : "models"}` : "Unused"}</div>` : ""}
        </div>
        <span class="s-spacer"></span>
        <button type="button" class="s-btn s-btn--ghost s-btn--icon" id="drawer-close-btn" aria-label="Close">✕</button>
      </div>
      <div class="s-seg" role="tablist">
        <button type="button" role="tab" data-btab="connection" aria-selected="${tab === "connection"}">Connection</button>
        <button type="button" role="tab" data-btab="auth" aria-selected="${tab === "auth"}">Auth &amp; Budget</button>
        <button type="button" role="tab" data-btab="scheduling" aria-selected="${tab === "scheduling"}">Scheduling</button>
        ${!isNew ? `<button type="button" role="tab" data-btab="models" aria-selected="${tab === "models"}">Models (${used.length})</button>` : ""}
      </div>
    </div>
    <div class="drawer-body">${body}</div>
    <div class="drawer-foot">
      ${!isNew ? `<button type="button" id="bf-delete" class="s-btn s-btn--danger">Delete</button>` : ""}
      <span class="s-spacer"></span>
      <button type="button" id="bf-cancel" class="s-btn s-btn--outline">Cancel</button>
      <button type="button" id="bf-save" class="s-btn s-btn--primary">Save changes</button>
    </div>
  `, {
    onClose: () => {
      selectedBackend = null;
      drawerState = null;
      if (state.currentTab === "backends") renderBackends({ reload: false });
    },
  });

  // Wire drawer controls
  $("#drawer-close-btn")?.addEventListener("click", closeDrawer);
  $("#bf-cancel")?.addEventListener("click", closeDrawer);
  $$("[data-btab]").forEach(b => b.addEventListener("click", () => {
    drawerState.tab = b.dataset.btab;
    paintBackendDrawer();
  }));

  $("#bf-name")?.addEventListener("input", e => { draft.name = e.target.value; });
  $("#bf-pt")?.addEventListener("change", e => {
    draft.provider_type = e.target.value;
    const d = providerDescriptor(draft.provider_type);
    if (d?.default_base_url && (isNew || !draft.base_url.trim())) {
      draft.base_url = d.default_base_url;
    }
    // Only beside the provider's own base URL: on another host the default
    // would send this backend's key to the wrong place.
    if (isNew) {
      draft.anthropic_base_url = d?.default_anthropic_base_url || "";
    } else if (d?.default_anthropic_base_url && !draft.anthropic_base_url.trim()
        && draft.base_url === d.default_base_url) {
      draft.anthropic_base_url = d.default_anthropic_base_url;
    }
    if (Array.isArray(d?.supported_kinds) && d.supported_kinds.length) {
      if (isNew) {
        draft.kinds = [...d.supported_kinds];
      } else {
        const allowed = draft.kinds.filter(k => d.supported_kinds.includes(k));
        draft.kinds = allowed.length ? allowed : [...d.supported_kinds];
      }
    }
    paintBackendDrawer();
  });
  $("#bf-url")?.addEventListener("input", e => { draft.base_url = e.target.value; });
  $$("[data-bf-kind]").forEach(cb => cb.addEventListener("change", () => {
    const s = new Set(draft.kinds);
    if (cb.checked) s.add(cb.dataset.bfKind); else s.delete(cb.dataset.bfKind);
    draft.kinds = [...s];
  }));
  $("#bf-anth-url")?.addEventListener("input", e => { draft.anthropic_base_url = e.target.value; });
  $("#bf-anth-ver")?.addEventListener("input", e => { draft.anthropic_version = e.target.value; });
  $("#bf-inject")?.addEventListener("change", e => { draft.inject_usage = e.target.checked; });

  $$("[data-auth-mode]").forEach(btn => btn.addEventListener("click", () => {
    draft.auth_mode = btn.dataset.authMode;
    paintBackendDrawer();
  }));
  $("#bf-key")?.addEventListener("input", e => { draft.api_key = e.target.value; });
  $("#bf-env")?.addEventListener("input", e => { draft.api_key_env = e.target.value; });
  $("#bf-clear-cred")?.addEventListener("change", e => { draft.clear_credential = e.target.checked; });
  $("#bf-call-src")?.addEventListener("input", e => { draft.call_source = e.target.value; });
  $("#bf-ua")?.addEventListener("input", e => { draft.user_agent = e.target.value; });
  $("#bf-meta")?.addEventListener("input", e => { draft.extra_metadata = e.target.value; });
  $("#bf-use-balance")?.addEventListener("change", e => { draft.use_balance = e.target.checked; });
  $("#bf-poll")?.addEventListener("input", e => { draft.budget_poll_interval_secs = e.target.value; });
  $("#bf-budget-limit")?.addEventListener("input", e => { draft.budget_limit_usd = e.target.value; });
  $("#bf-budget-interval")?.addEventListener("change", e => { draft.budget_reset_interval = e.target.value; });
  $("#mistral-login-start")?.addEventListener("click", () => startMistralLogin(existing.name));
  $("#mistral-login-cancel")?.addEventListener("click", () => cancelMistralLogin(existing.name));
  $("#bf-refresh-budget")?.addEventListener("click", async e => {
    e.target.disabled = true;
    try {
      await api("/admin/backends/" + encodeURIComponent(existing.name) + "/refresh-budget", { method: "POST" });
      await loadCatalog();
      const updated = state.backends.find(b => b.name === existing.name);
      if (updated) draft.runtime = updated.runtime || {};
      renderBackends({ reload: false });
      paintBackendDrawer();
      toast("Budget refreshed");
    } catch (err) {
      e.target.disabled = false;
      if (err.message !== "unauthorized") toast(err.message, { error: true });
    }
  });

  $$("[data-sched-cls]").forEach(btn => btn.addEventListener("click", () => {
    draft.scheduling_class = btn.dataset.schedCls;
    if (draft.scheduling_class === "unrestricted") draft.exclusive_group_id = "";
    paintBackendDrawer();
  }));
  $("#bf-group")?.addEventListener("change", e => { draft.exclusive_group_id = e.target.value; });
  $("#bf-conc")?.addEventListener("input", e => { draft.max_concurrency = e.target.value; });
  $("#bf-cap")?.addEventListener("input", e => { draft.max_tokens_cap = e.target.value; });
  $("#bf-toks")?.addEventListener("input", e => { draft.tok_s_estimate = e.target.value; });

  $$("[data-jump-model]").forEach(btn => btn.addEventListener("click", () => {
    const modelName = btn.dataset.jumpModel;
    closeDrawer();
    location.hash = "#/models";
    setTimeout(() => window.dispatchEvent(new CustomEvent("shiso:open-model", { detail: modelName })), 50);
  }));
  $("#bf-analytics-link")?.addEventListener("click", () => closeDrawer());

  $("#bf-save")?.addEventListener("click", saveBackend);
  $("#bf-delete")?.addEventListener("click", deleteBackend);
}

async function saveBackend() {
  const { isNew, existing, draft } = drawerState;
  try {
    if (!draft.name.trim()) throw new Error("Backend name is required");
    if (!draft.base_url.trim()) throw new Error("Base URL is required");
    if (!draft.kinds.length) throw new Error("Pick at least one API protocol");

    const pt = draft.provider_type || "generic";
    const isMistral = pt === "mistral";
    const isVibe = isMistral && draft.auth_mode === "vibe_login";
    const apiKey = draft.api_key.trim();
    const envVar = isVibe ? "" : draft.api_key_env.trim();
    if (apiKey && envVar) throw new Error("Set an API key or an env var, not both");

    const cls = draft.scheduling_class;
    const group = draft.exclusive_group_id || null;
    if (cls === "grouped" && !group) throw new Error("A grouped backend needs an exclusive group");
    if (cls === "unrestricted" && group) throw new Error('A backend on a group must be "grouped" or "exempt"');

    const optNum = v => String(v ?? "").trim() === "" ? null : Number(v);
    const budgetLimit = optNum(draft.budget_limit_usd);
    if (budgetLimit != null && (!Number.isFinite(budgetLimit) || budgetLimit <= 0)) {
      throw new Error("Local credit limit must be a positive number");
    }
    const providerConfig = {};
    if (isMistral) {
      providerConfig.auth_mode = draft.auth_mode;
      if (isVibe) {
        if (draft.call_source.trim()) providerConfig.call_source = draft.call_source.trim();
        if (draft.user_agent.trim()) providerConfig.user_agent = draft.user_agent.trim();
        if (draft.extra_metadata.trim()) {
          let parsed;
          try { parsed = JSON.parse(draft.extra_metadata.trim()); }
          catch { throw new Error("extra_metadata must be valid JSON"); }
          if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
            throw new Error("extra_metadata must be a JSON object");
          }
          if (Object.keys(parsed).length) providerConfig.extra_metadata = parsed;
        }
      }
      const pollSecs = optNum(draft.budget_poll_interval_secs);
      if (pollSecs != null) providerConfig.budget_poll_interval_secs = pollSecs;
    } else if (pt === "openrouter" || pt === "opencode-go") {
      if (pt === "opencode-go") providerConfig.use_balance = draft.use_balance;
      const pollSecs = optNum(draft.budget_poll_interval_secs);
      if (pollSecs != null) providerConfig.budget_poll_interval_secs = pollSecs;
    }

    // Prefilled with the provider, so it can outlive unticking the protocol.
    if (pt === "opencode-go" && !draft.kinds.includes("anthropic")) draft.anthropic_base_url = "";

    const body = {
      kinds: draft.kinds,
      base_url: draft.base_url.trim(),
      anthropic_base_url: draft.anthropic_base_url.trim() || null,
      anthropic_version: draft.anthropic_version.trim() || null,
      inject_usage: draft.inject_usage,
      scheduling_class: cls,
      exclusive_group_id: group,
      max_concurrency: optNum(draft.max_concurrency),
      max_tokens_cap: optNum(draft.max_tokens_cap),
      tok_s_estimate: optNum(draft.tok_s_estimate),
      provider_config: providerConfig,
      budget_limit_usd: budgetLimit,
      budget_reset_interval: draft.budget_reset_interval || "monthly",
    };

    if (!isNew) {
      if (pt !== (existing.provider_type || "generic")) {
        body.provider_type = pt;
      }
      if (draft.clear_credential) {
        body.api_key = null;
        body.api_key_env = null;
      } else {
        if (apiKey) body.api_key = apiKey;
        if (isVibe) {
          if (existing.api_key_env) body.api_key_env = null;
        } else if (envVar !== (existing.api_key_env || "")) {
          body.api_key_env = envVar || null;
        }
      }
      await api("/admin/backends/" + encodeURIComponent(existing.name), {
        method: "PATCH",
        body: JSON.stringify(body),
      });
    } else {
      body.name = draft.name.trim();
      body.provider_type = pt;
      body.api_key = apiKey || null;
      body.api_key_env = isVibe ? null : (envVar || null);
      await api("/admin/backends", { method: "POST", body: JSON.stringify(body) });
    }

    closeDrawer();
    toast("Backend saved");
    await renderBackends({ reload: true });
  } catch (err) {
    if (err.message !== "unauthorized") toast(err.message, { error: true });
  }
}

async function deleteBackend() {
  const name = drawerState.existing.name;
  if (!confirm(`Delete backend "${name}"?`)) return;
  try {
    await api("/admin/backends/" + encodeURIComponent(name), { method: "DELETE" });
    closeDrawer();
    toast(`Deleted ${name}`);
    await renderBackends({ reload: true });
  } catch (err) {
    if (err.message !== "unauthorized") toast(err.message, { error: true });
  }
}
