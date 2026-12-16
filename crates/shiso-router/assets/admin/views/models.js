import { state, backendNamed } from "../state.js";
import { $, $$, esc, api, loadCatalog, loadWeeklyModelUsage, fmtCost, fmtUsd, fmtCompact } from "../api.js";
import { setTopbar, updateNavCounts, openDrawer, closeDrawer, toast } from "../ui.js";

export const MODEL_TYPES = [
  ["llm", "LLM"],
  ["embedding", "Embedding"],
  ["image-generation", "Image"],
  ["3d-generation", "3D"],
  ["asr", "ASR"],
  ["tts", "TTS"],
  ["video-generation", "Video"],
  ["rerank", "Rerank"],
  ["other", "Other"],
];
const MODEL_TYPE_LABEL = Object.fromEntries(MODEL_TYPES);
const isImageModelType = type => type === "image-generation";

const PRICE_FIELDS = [
  ["input_per_mtok", "Input ($/1M)", false],
  ["output_per_mtok", "Output ($/1M)", false],
  ["cached_input_per_mtok", "Cached ($/1M)", false],
  ["cache_write_per_mtok", "Cache write ($/1M)", false],
  ["per_image", "Per image ($)", true],
  ["image_input_per_mtok", "Img input ($/1M)", true],
  ["image_output_per_mtok", "Img output ($/1M)", true],
];

let selectedModel = null;
let drawerState = null;

function priceSummary(p, modelType) {
  if (!p) return "unpriced";
  const tokens = p.input_per_mtok || p.output_per_mtok
    ? `${fmtCost(p.input_per_mtok)} / ${fmtCost(p.output_per_mtok)} per 1M`
    : "";
  const image = isImageModelType(modelType) && p.per_image != null
    ? `${fmtCost(p.per_image)} / img`
    : "";
  return [tokens, image].filter(Boolean).join(" · ") || fmtCost(0);
}

function modelRouteSummary(m) {
  const primaries = m.targets.filter(t => !t.fallback_only && (t.priority || 0) === 0);
  const failovers = m.targets.filter(t => !t.fallback_only && (t.priority || 0) > 0);
  const fallbacks = m.targets.filter(t => t.fallback_only);

  const primaryText = primaries.map(t => t.backend).join(" · ");
  const extras = [];
  if (primaries.length > 1) extras.push(`weighted ${primaries.map(t => "×" + t.weight).join("/")}`);
  if (failovers.length) extras.push(`${failovers.length} failover`);
  if (fallbacks.length) extras.push(`fallback → ${fallbacks.map(t => t.backend).join(", ")}`);
  if (m.qos_max_wait_ms != null) extras.push(`deadline ${m.qos_max_wait_ms}ms`);
  if (m.upstream_timeout_ms != null) extras.push(`timeout ${m.upstream_timeout_ms}ms`);
  const imgTarget = m.targets.find(t => {
    const b = backendNamed(t.backend);
    return nativeImageApi(b) || (t.image_api && t.image_api !== "none");
  });
  if (imgTarget) {
    const b = backendNamed(imgTarget.backend);
    extras.push(`${nativeImageApi(b) || imgTarget.image_api}-img`);
  }

  return `<div class="cell-title">${esc(primaryText || "No primary target")}</div>
    ${extras.length ? `<div class="cell-sub">${extras.map(esc).join("<span>·</span>")}</div>` : ""}`;
}

function usageFor(name) {
  return state.modelUsage7d.get(name) || { requests: 0, total_tokens: 0, cost: 0 };
}

function sortModels(list) {
  const f = state.modelFilter;
  const dir = f.sortDir === "asc" ? 1 : -1;
  return [...list].sort((a, b) => {
    const ua = usageFor(a.name), ub = usageFor(b.name);
    if (f.sortBy === "name") return a.name.localeCompare(b.name) * dir;
    if (f.sortBy === "tokens") return ((ua.total_tokens || 0) - (ub.total_tokens || 0)) * dir || ((ua.requests || 0) - (ub.requests || 0)) * dir;
    if (f.sortBy === "cost") return ((ua.cost || 0) - (ub.cost || 0)) * dir || ((ua.requests || 0) - (ub.requests || 0)) * dir;
    return ((ua.requests || 0) - (ub.requests || 0)) * dir || a.name.localeCompare(b.name);
  });
}

function sortArrow(col) {
  const f = state.modelFilter;
  if (f.sortBy !== col) return `<span class="s-muted" style="opacity:0.4">↕</span>`;
  return `<span>${f.sortDir === "desc" ? "↓" : "↑"}</span>`;
}

export async function renderModels({ reload = true } = {}) {
  if (reload) await Promise.all([loadCatalog(), loadWeeklyModelUsage()]);
  updateNavCounts();

  const f = state.modelFilter;
  const allTags = new Set(state.catalog.flatMap(m => m.tags || []));
  for (const t of [...f.tags]) {
    if (!allTags.has(t)) f.tags.delete(t);
  }

  const typeCounts = new Map();
  let untyped = 0;
  const tagCounts = new Map();
  for (const m of state.catalog) {
    if (m.model_type) typeCounts.set(m.model_type, (typeCounts.get(m.model_type) || 0) + 1);
    else untyped++;
    for (const tag of m.tags || []) tagCounts.set(tag, (tagCounts.get(tag) || 0) + 1);
  }

  const q = f.query.trim().toLowerCase();
  const filtered = sortModels(state.catalog.filter(m => {
    if (f.type === "__untyped__") { if (m.model_type) return false; }
    else if (f.type && m.model_type !== f.type) return false;
    if (f.backend && !m.targets.some(t => t.backend === f.backend)) return false;
    if (f.privateOnly && !m.private) return false;
    for (const tag of f.tags) {
      if (!(m.tags || []).includes(tag)) return false;
    }
    if (q) {
      const hay = [
        m.name, m.model_type || "", MODEL_TYPE_LABEL[m.model_type] || "",
        ...(m.aliases || []), ...(m.tags || []),
        ...m.targets.flatMap(t => [t.backend, t.model || "", t.url || ""]),
      ].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  }));

  const totalReq = filtered.reduce((a, m) => a + (usageFor(m.name).requests || 0), 0);
  const totalTok = filtered.reduce((a, m) => a + (usageFor(m.name).total_tokens || 0), 0);
  const totalCost = filtered.reduce((a, m) => a + (usageFor(m.name).cost || 0), 0);
  const maxReq = Math.max(1, ...filtered.map(m => usageFor(m.name).requests || 0));

  setTopbar(
    "Models",
    `Last 7 days: <strong>${totalReq.toLocaleString("en-US")}</strong> requests · <strong>${fmtCompact(totalTok)}</strong> tokens · <strong>${fmtUsd(totalCost)}</strong> spend`,
    `<button type="button" id="add-model-btn" class="s-btn s-btn--primary" ${state.backends.length ? "" : "disabled"}>Add model</button>`
  );
  $("#add-model-btn")?.addEventListener("click", () => openModelDrawer(null));

  const rowHtml = m => {
    const u = usageFor(m.name);
    const barPct = Math.min(100, ((u.requests || 0) / maxReq) * 100);
    const typeLbl = MODEL_TYPE_LABEL[m.model_type] || m.model_type || "Untyped";
    return `<tr class="clickable-row" data-model="${esc(m.name)}" aria-selected="${selectedModel === m.name}">
      <td class="s-wrap">
        <div class="cell-title">
          <span>${esc(m.name)}</span>
          ${f.groupBy !== "type" && m.model_type ? `<span class="s-pill">${esc(typeLbl)}</span>` : ""}
          ${m.private ? `<span class="s-pill s-pill--warn">private</span>` : ""}
        </div>
        <div class="cell-sub">
          ${(m.tags || []).map(t => `<span>#${esc(t)}</span>`).join("")}
          ${m.aliases?.length ? `<span>· ${m.aliases.length} ${m.aliases.length === 1 ? "alias" : "aliases"}</span>` : ""}
        </div>
      </td>
      <td>${modelRouteSummary(m)}</td>
      <td class="s-num">
        ${u.requests > 0 ? `
          <div><strong>${u.requests.toLocaleString("en-US")}</strong> <span class="s-muted s-small">req</span>${u.total_tokens ? ` <span class="s-muted s-small">· ${fmtCompact(u.total_tokens)} tok</span>` : ""}</div>
          <div class="usage-bar"><span style="width:${barPct.toFixed(1)}%"></span></div>
        ` : `<span class="s-muted s-small">no traffic</span>`}
      </td>
      <td class="s-right s-num">
        <div>${u.cost > 0 ? `<strong>${fmtUsd(u.cost)}</strong>` : `<span class="s-muted">$0.00</span>`}</div>
        <div class="s-small s-muted">${priceSummary(m.pricing, m.model_type)}</div>
      </td>
    </tr>`;
  };

  let tbody = "";
  if (!filtered.length) {
    tbody = `<tr><td colspan="4" class="s-muted" style="text-align:center; padding:28px 0">${state.catalog.length ? "No models match these filters." : "No models yet."}</td></tr>`;
  } else if (f.groupBy === "flat") {
    tbody = filtered.map(rowHtml).join("");
  } else {
    const groups = new Map();
    for (const m of filtered) {
      const key = f.groupBy === "type"
        ? (MODEL_TYPE_LABEL[m.model_type] || m.model_type || "Untyped")
        : (m.targets[0]?.backend || "Unassigned");
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(m);
    }
    const sortedGroups = [...groups.entries()].sort((a, b) => {
      const sum = (items, field) => items.reduce((acc, x) => acc + (usageFor(x.name)[field] || 0), 0);
      if (f.sortBy === "name") return a[0].localeCompare(b[0]) * (f.sortDir === "asc" ? 1 : -1);
      const field = f.sortBy === "cost" ? "cost" : f.sortBy === "tokens" ? "total_tokens" : "requests";
      return (sum(b[1], field) - sum(a[1], field)) * (f.sortDir === "desc" ? 1 : -1);
    });
    for (const [label, items] of sortedGroups) {
      const gKey = `${f.groupBy}:${label}`;
      const isCollapsed = state.collapsedModelGroups.has(gKey);
      const gReq = items.reduce((a, x) => a + (usageFor(x.name).requests || 0), 0);
      const gTok = items.reduce((a, x) => a + (usageFor(x.name).total_tokens || 0), 0);
      const gCost = items.reduce((a, x) => a + (usageFor(x.name).cost || 0), 0);
      tbody += `<tr class="group-row" data-mgroup="${esc(gKey)}" aria-expanded="${!isCollapsed}">
        <td colspan="2"><span class="group-chev">▾</span> ${esc(label)} <span class="s-muted" style="font-weight:400">· ${items.length} ${items.length === 1 ? "model" : "models"}</span></td>
        <td class="s-num">${gReq.toLocaleString("en-US")} <span class="s-muted" style="font-weight:400">req${gTok ? " · " + fmtCompact(gTok) + " tok" : ""}</span></td>
        <td class="s-right s-num">${fmtUsd(gCost)}</td>
      </tr>`;
      if (!isCollapsed) tbody += items.map(rowHtml).join("");
    }
  }

  const sortedTags = [...tagCounts.entries()].sort((a, b) => b[1] - a[1]);
  const hasFilters = !!(f.query || f.type || f.tags.size || f.backend || f.privateOnly);

  $("#main").innerHTML = `
    ${state.backends.length ? "" : `<div class="s-alert s-alert--warn">Add a backend first — a model needs at least one target.</div>`}
    <div class="s-stack" style="gap:8px">
      <div class="toolbar">
        <button type="button" class="s-chip" data-mtype="" aria-pressed="${!f.type}">All <span>${state.catalog.length}</span></button>
        ${MODEL_TYPES.map(([val, label]) => typeCounts.get(val)
          ? `<button type="button" class="s-chip" data-mtype="${esc(val)}" aria-pressed="${f.type === val}">${esc(label)} <span>${typeCounts.get(val)}</span></button>`
          : "").join("")}
        ${untyped ? `<button type="button" class="s-chip" data-mtype="__untyped__" aria-pressed="${f.type === "__untyped__"}">Untyped <span>${untyped}</span></button>` : ""}
        <span class="s-spacer"></span>
        <select id="m-backend-filter" class="s-select" style="width:auto" aria-label="Backend filter">
          <option value="">All backends</option>
          ${state.backends.map(b => `<option value="${esc(b.name)}" ${f.backend === b.name ? "selected" : ""}>${esc(b.name)}</option>`).join("")}
        </select>
        <div class="s-seg" role="group" aria-label="Group by">
          <button type="button" data-mgroupby="type" aria-pressed="${f.groupBy === "type"}">By type</button>
          <button type="button" data-mgroupby="backend" aria-pressed="${f.groupBy === "backend"}">By backend</button>
          <button type="button" data-mgroupby="flat" aria-pressed="${f.groupBy === "flat"}">Flat</button>
        </div>
      </div>

      <div class="toolbar">
        ${sortedTags.length ? `<span class="s-small s-muted">Tags:</span>
          ${sortedTags.map(([tag, n]) => `<button type="button" class="s-chip" data-mtag="${esc(tag)}" aria-pressed="${f.tags.has(tag)}">#${esc(tag)} <span>${n}</span></button>`).join("")}` : ""}
        <label class="s-check s-small" style="${sortedTags.length ? "margin-left:8px" : ""}">
          <input id="m-private-only" type="checkbox" ${f.privateOnly ? "checked" : ""}> Private only
        </label>
        <span class="s-spacer"></span>
        <select id="m-sort" class="s-select" style="width:auto" aria-label="Sort by">
          <option value="requests" ${f.sortBy === "requests" ? "selected" : ""}>Sort: 7d requests</option>
          <option value="tokens" ${f.sortBy === "tokens" ? "selected" : ""}>Sort: 7d tokens</option>
          <option value="cost" ${f.sortBy === "cost" ? "selected" : ""}>Sort: 7d spend</option>
          <option value="name" ${f.sortBy === "name" ? "selected" : ""}>Sort: Name</option>
        </select>
        ${hasFilters ? `<button type="button" id="m-clear-filters" class="s-btn s-btn--ghost s-btn--sm">Clear</button>` : ""}
      </div>
    </div>

    <section class="s-card">
      <div class="s-table-wrap">
        <table class="s-table">
          <thead>
            <tr>
              <th><button type="button" class="th-sort" data-msort="name" ${f.sortBy === "name" ? `aria-sort="${f.sortDir}"` : ""}>Model ${sortArrow("name")}</button></th>
              <th>Route</th>
              <th><button type="button" class="th-sort" data-msort="requests" ${f.sortBy === "requests" ? `aria-sort="${f.sortDir}"` : ""}>7d usage ${sortArrow("requests")}</button></th>
              <th class="s-right"><button type="button" class="th-sort" data-msort="cost" ${f.sortBy === "cost" ? `aria-sort="${f.sortDir}"` : ""}>7d spend / rate ${sortArrow("cost")}</button></th>
            </tr>
          </thead>
          <tbody>${tbody}</tbody>
        </table>
      </div>
    </section>
  `;

  $$("[data-mtype]").forEach(btn => btn.addEventListener("click", () => {
    const v = btn.dataset.mtype;
    f.type = f.type === v ? "" : v;
    renderModels({ reload: false });
  }));
  $$("[data-mtag]").forEach(btn => btn.addEventListener("click", () => {
    const t = btn.dataset.mtag;
    if (f.tags.has(t)) f.tags.delete(t); else f.tags.add(t);
    renderModels({ reload: false });
  }));
  $("#m-backend-filter")?.addEventListener("change", e => {
    f.backend = e.target.value;
    renderModels({ reload: false });
  });
  $$("[data-mgroupby]").forEach(btn => btn.addEventListener("click", () => {
    f.groupBy = btn.dataset.mgroupby;
    renderModels({ reload: false });
  }));
  $("#m-private-only")?.addEventListener("change", e => {
    f.privateOnly = e.target.checked;
    renderModels({ reload: false });
  });
  $("#m-sort")?.addEventListener("change", e => {
    f.sortBy = e.target.value;
    f.sortDir = e.target.value === "name" ? "asc" : "desc";
    renderModels({ reload: false });
  });
  $$("[data-msort]").forEach(btn => btn.addEventListener("click", () => {
    const col = btn.dataset.msort;
    if (f.sortBy === col) f.sortDir = f.sortDir === "desc" ? "asc" : "desc";
    else { f.sortBy = col; f.sortDir = col === "name" ? "asc" : "desc"; }
    renderModels({ reload: false });
  }));
  $("#m-clear-filters")?.addEventListener("click", () => {
    f.query = ""; f.type = ""; f.tags.clear(); f.backend = ""; f.privateOnly = false;
    const gs = $("#global-search");
    if (gs) gs.value = "";
    renderModels({ reload: false });
  });
  $$("[data-mgroup]").forEach(tr => tr.addEventListener("click", () => {
    const k = tr.dataset.mgroup;
    if (state.collapsedModelGroups.has(k)) state.collapsedModelGroups.delete(k);
    else state.collapsedModelGroups.add(k);
    renderModels({ reload: false });
  }));
  $$("tr[data-model]").forEach(tr => tr.addEventListener("click", () => {
    openModelDrawer(tr.dataset.model);
  }));
}

export function openModelDrawer(name, tab = "routing") {
  const existing = name ? state.catalog.find(m => m.name === name) : null;
  selectedModel = existing ? existing.name : null;

  const blankTarget = () => ({
    backend: state.backends[0]?.name || "",
    model: "",
    priority: 0,
    weight: 1,
    fallback_only: false,
    url: "",
    image_api: "none",
    edit_url: "",
    pricing: {},
  });

  const draft = existing ? {
    name: existing.name,
    model_type: existing.model_type || "",
    aliases: (existing.aliases || []).join(", "),
    tags: (existing.tags || []).join(", "),
    private: !!existing.private,
    pricing: existing.pricing ? { ...existing.pricing } : {},
    qos_max_wait_ms: existing.qos_max_wait_ms ?? "",
    qos_background_max_wait_ms: existing.qos_background_max_wait_ms ?? "",
    on_shed_without_fallback: existing.on_shed_without_fallback || "wait",
    upstream_timeout_ms: existing.upstream_timeout_ms ?? "",
    targets: existing.targets.map(t => ({
      backend: t.backend,
      model: t.model || "",
      priority: t.priority ?? 0,
      weight: t.weight ?? 1,
      fallback_only: !!t.fallback_only,
      url: t.url || "",
      image_api: t.image_api || "none",
      edit_url: t.edit_url || "",
      pricing: t.pricing ? { ...t.pricing } : {},
    })),
  } : {
    name: "",
    model_type: "llm",
    aliases: "",
    tags: "",
    private: false,
    pricing: {},
    qos_max_wait_ms: "",
    qos_background_max_wait_ms: "",
    on_shed_without_fallback: "wait",
    upstream_timeout_ms: "",
    targets: [blankTarget()],
  };

  drawerState = { isNew: !existing, existing, tab: existing ? tab : "details", draft, blankTarget };
  renderModels({ reload: false });
  paintModelDrawer();
}

function priceGridHtml(pricingObj, showImage, dataPrefix) {
  const fields = PRICE_FIELDS.filter(([, , isImg]) => !isImg || showImage);
  return `<div class="form-2">
    ${fields.map(([key, label]) => `<div class="s-field">
      <label class="s-label">${esc(label)}</label>
      <input class="s-input s-num" type="number" step="any" min="0" placeholder="—"
        data-${dataPrefix}="${key}" value="${esc(pricingObj && pricingObj[key] != null ? pricingObj[key] : "")}">
    </div>`).join("")}
  </div>`;
}

// The image API a provider backend always speaks, whatever the target says
// (mirrors catalog::effective_image_api); null for any other backend.
function nativeImageApi(b) {
  const pt = b && b.provider_type;
  return pt === "fal" || pt === "runware" ? pt : null;
}

function targetCardHtml(t, idx, showImage) {
  const b = backendNamed(t.backend);
  const isFal = !!(b && b.provider_type === "fal");
  const isRunware = !!(b && b.provider_type === "runware");
  const showAdv = isFal || !!t.url || (t.image_api && t.image_api !== "none") || Object.values(t.pricing || {}).some(v => v != null && v !== "");
  const role = t.fallback_only ? "fallback" : ((t.priority || 0) > 0 ? "failover" : "primary");

  return `<div class="s-inset target-card" data-tidx="${idx}">
    <div class="form-2">
      <div class="s-field">
        <label class="s-label">Backend</label>
        <select class="s-select" data-tf="backend">
          ${state.backends.map(bk => `<option value="${esc(bk.name)}" ${bk.name === t.backend ? "selected" : ""}>${esc(bk.name)}</option>`).join("")}
        </select>
      </div>
      <div class="s-field">
        <label class="s-label">Upstream model</label>
        <input class="s-input s-mono" data-tf="model" value="${esc(t.model)}" placeholder="same as inbound">
      </div>
    </div>
    <div class="form-3">
      <div class="s-field">
        <label class="s-label">Role</label>
        <select class="s-select" data-tf="role">
          <option value="primary" ${role === "primary" ? "selected" : ""}>Primary (p0)</option>
          <option value="failover" ${role === "failover" ? "selected" : ""}>Failover (p${Math.max(1, Number(t.priority) || 1)})</option>
          <option value="fallback" ${role === "fallback" ? "selected" : ""}>Deadline fallback</option>
        </select>
      </div>
      <div class="s-field">
        <label class="s-label">${role === "failover" ? "Priority / Weight" : "Weight"}</label>
        <div class="s-row" style="flex-wrap:nowrap; gap:6px">
          ${role === "failover" ? `<input class="s-input s-num" type="number" min="1" step="1" data-tf="priority" value="${esc(Math.max(1, Number(t.priority) || 1))}" title="Priority tier">` : ""}
          <input class="s-input s-num" type="number" min="1" step="1" data-tf="weight" value="${esc(t.weight ?? 1)}" title="Weight">
        </div>
      </div>
      <div class="s-field" style="align-content:end">
        <button type="button" class="s-btn s-btn--ghost s-btn--sm" style="justify-self:end" data-tremove="${idx}">Remove</button>
      </div>
    </div>

    <details class="s-disclosure s-disclosure--inline" ${showAdv ? "open" : ""}>
      <summary>${isFal ? "fal endpoints &amp; pricing override" : (showImage ? "URL override, image API &amp; pricing" : "URL &amp; pricing override")} <span>▾</span></summary>
      <div class="s-stack">
        ${(isRunware || t.image_api === "runware") ? `<span class="s-hint">Runware: put the Runware model id (e.g. <code>google:gemini-nano-banana@3</code>) in Upstream model; requests go to the backend base URL.</span>` : ""}
        <div class="s-field">
          <label class="s-label">${isFal ? "Generate URL (fal, required)" : "URL override (optional)"}</label>
          <input class="s-input s-mono" type="url" data-tf="url" value="${esc(t.url)}" placeholder="${isRunware ? "https://api.runware.ai/v1" : "https://fal.run/..."}">
        </div>
        ${!isFal && !isRunware && (showImage || (t.image_api && t.image_api !== "none")) ? `<div class="s-field">
          <label class="s-label">Image API</label>
          <select class="s-select" data-tf="image_api">
            <option value="none" ${(!t.image_api || t.image_api === "none") ? "selected" : ""}>As sent — no conversion</option>
            <option value="openai" ${t.image_api === "openai" ? "selected" : ""}>OpenAI — /v1/images → /generations or /edits</option>
            <option value="fal" ${t.image_api === "fal" ? "selected" : ""}>fal — URL override is generate endpoint</option>
            <option value="runware" ${t.image_api === "runware" ? "selected" : ""}>Runware — one imageInference task; upstream model is the Runware id</option>
          </select>
        </div>` : ""}
        ${(isFal || t.image_api === "fal") ? `<div class="s-field">
          <label class="s-label">Edit URL (fal, optional)</label>
          <input class="s-input s-mono" type="url" data-tf="edit_url" value="${esc(t.edit_url)}" placeholder="https://fal.run/.../edit">
        </div>` : ""}
        <div class="s-field">
          <span class="s-label">Target pricing override (optional)</span>
          ${priceGridHtml(t.pricing, showImage, `tp-${idx}`)}
        </div>
      </div>
    </details>
  </div>`;
}

function paintModelDrawer() {
  if (!drawerState) return;
  const { isNew, tab, draft } = drawerState;
  const showImage = isImageModelType(draft.model_type);
  let body = "";

  if (tab === "routing") {
    const groups = [
      { label: "Primary (Priority 0)", items: draft.targets.map((t, i) => [t, i]).filter(([t]) => !t.fallback_only && (Number(t.priority) || 0) === 0) },
      { label: "Failover tiers (Priority 1+)", items: draft.targets.map((t, i) => [t, i]).filter(([t]) => !t.fallback_only && (Number(t.priority) || 0) > 0) },
      { label: "Deadline fallback (QoS shed)", items: draft.targets.map((t, i) => [t, i]).filter(([t]) => t.fallback_only) },
    ];
    body = `
      <div class="s-row">
        <span class="s-hint">Traffic splits by weight within the highest-priority healthy tier.</span>
        <span class="s-spacer"></span>
        <button type="button" id="mf-add-target" class="s-btn s-btn--sm">+ Add target</button>
      </div>
      ${groups.filter(g => g.items.length).map(g => `
        <div class="s-stack" style="gap:8px">
          <div class="tier-head"><span>${g.label}</span><span>${g.items.length}</span></div>
          ${g.items.map(([t, i]) => targetCardHtml(t, i, showImage)).join("")}
        </div>
      `).join("")}
    `;
  } else if (tab === "pricing") {
    body = `
      ${priceGridHtml(draft.pricing, showImage, "mp")}
      <span class="s-hint">Token rates are USD per 1M tokens. Leave everything blank for no pricing. Blank cache rates fall back to input.</span>
    `;
  } else if (tab === "details") {
    body = `
      <div class="form-2">
        <div class="s-field">
          <label class="s-label">Model name</label>
          <input id="mf-name" class="s-input s-mono" value="${esc(draft.name)}" ${isNew ? "" : "readonly"} placeholder="gpt-4o">
          ${isNew ? "" : `<span class="s-hint">Referenced by keys and logs; cannot be changed.</span>`}
        </div>
        <div class="s-field">
          <label class="s-label">Model type</label>
          <select id="mf-type" class="s-select">
            <option value="">— none —</option>
            ${MODEL_TYPES.map(([val, label]) => `<option value="${esc(val)}" ${draft.model_type === val ? "selected" : ""}>${esc(label)} (${esc(val)})</option>`).join("")}
          </select>
        </div>
      </div>

      <div class="form-2">
        <div class="s-field">
          <label class="s-label">Aliases (optional)</label>
          <input id="mf-aliases" class="s-input" value="${esc(draft.aliases)}" placeholder="gpt-4o-latest, gpt4o">
        </div>
        <div class="s-field">
          <label class="s-label">Tags (optional)</label>
          <input id="mf-tags" class="s-input" value="${esc(draft.tags)}" placeholder="fast, fal, prod">
        </div>
      </div>

      <label class="s-switch">
        <span>Private model <span class="s-hint">(only allowlisted keys can use it)</span></span>
        <input id="mf-private" type="checkbox" ${draft.private ? "checked" : ""}>
      </label>

      <div class="s-inset s-stack">
        <div class="s-label">Deadlines &amp; timeouts (QoS)</div>
        <div class="form-3">
          <div class="s-field">
            <label class="s-label">Max wait (ms)</label>
            <input id="mf-qos-wait" class="s-input s-num" type="number" min="1" step="1" value="${esc(draft.qos_max_wait_ms)}" placeholder="∞">
          </div>
          <div class="s-field">
            <label class="s-label">Bg wait (ms)</label>
            <input id="mf-qos-bg" class="s-input s-num" type="number" min="1" step="1" value="${esc(draft.qos_background_max_wait_ms)}" placeholder="∞">
          </div>
          <div class="s-field">
            <label class="s-label">No fallback</label>
            <select id="mf-shed" class="s-select">
              <option value="wait" ${draft.on_shed_without_fallback === "wait" ? "selected" : ""}>wait</option>
              <option value="error" ${draft.on_shed_without_fallback === "error" ? "selected" : ""}>error</option>
            </select>
          </div>
        </div>
        <div class="s-field">
          <label class="s-label">Upstream response timeout (ms)</label>
          <input id="mf-timeout" class="s-input s-num" type="number" min="1" step="1" value="${esc(draft.upstream_timeout_ms)}" placeholder="client default (10 min)">
          <span class="s-hint">Applies to streaming requests waiting for first response bytes.</span>
        </div>
      </div>

      ${!isNew ? `<a href="#/analytics/models/${encodeURIComponent(draft.name)}" class="s-btn s-btn--outline" style="justify-self:start" id="mf-analytics-link">View model analytics</a>` : ""}
    `;
  }

  openDrawer(`
    <div class="drawer-head">
      <div class="s-row">
        <div style="min-width:0">
          <div class="s-row">
            <h2 class="s-h2">${isNew ? "Add model" : esc(draft.name)}</h2>
            ${draft.model_type ? `<span class="s-pill">${esc(MODEL_TYPE_LABEL[draft.model_type] || draft.model_type)}</span>` : ""}
            ${draft.private ? `<span class="s-pill s-pill--warn">private</span>` : ""}
          </div>
        </div>
        <span class="s-spacer"></span>
        <button type="button" class="s-btn s-btn--ghost s-btn--icon" id="drawer-close-btn" aria-label="Close">✕</button>
      </div>
      <div class="s-seg" role="tablist">
        <button type="button" role="tab" data-mtab="routing" aria-selected="${tab === "routing"}">Routing (${draft.targets.length})</button>
        <button type="button" role="tab" data-mtab="pricing" aria-selected="${tab === "pricing"}">Pricing</button>
        <button type="button" role="tab" data-mtab="details" aria-selected="${tab === "details"}">Details &amp; QoS</button>
      </div>
    </div>
    <div class="drawer-body">${body}</div>
    <div class="drawer-foot">
      ${!isNew ? `<button type="button" id="mf-delete" class="s-btn s-btn--danger">Delete</button>` : ""}
      <span class="s-spacer"></span>
      <button type="button" id="mf-cancel" class="s-btn s-btn--outline">Cancel</button>
      <button type="button" id="mf-save" class="s-btn s-btn--primary">Save changes</button>
    </div>
  `, {
    onClose: () => {
      selectedModel = null;
      drawerState = null;
      if (state.currentTab === "models") renderModels({ reload: false });
    },
  });

  $("#drawer-close-btn")?.addEventListener("click", closeDrawer);
  $("#mf-cancel")?.addEventListener("click", closeDrawer);
  $$("[data-mtab]").forEach(b => b.addEventListener("click", () => {
    drawerState.tab = b.dataset.mtab;
    paintModelDrawer();
  }));

  $("#mf-add-target")?.addEventListener("click", () => {
    draft.targets.push(drawerState.blankTarget());
    paintModelDrawer();
  });

  $$("[data-tidx]").forEach(card => {
    const idx = Number(card.dataset.tidx);
    const t = draft.targets[idx];
    card.querySelectorAll("[data-tf]").forEach(el => {
      const f = el.dataset.tf;
      el.addEventListener(el.tagName === "SELECT" ? "change" : "input", () => {
        if (f === "role") {
          if (el.value === "primary") { t.fallback_only = false; t.priority = 0; }
          else if (el.value === "failover") { t.fallback_only = false; t.priority = Math.max(1, Number(t.priority) || 1); }
          else { t.fallback_only = true; t.priority = 0; }
          paintModelDrawer();
        } else if (f === "backend" || f === "image_api") {
          t[f] = el.value;
          paintModelDrawer();
        } else if (f === "weight" || f === "priority") {
          t[f] = el.value;
        } else {
          t[f] = el.value;
        }
      });
    });
    card.querySelectorAll(`[data-tp-${idx}]`).forEach(el => {
      el.addEventListener("input", () => {
        const key = el.getAttribute(`data-tp-${idx}`);
        t.pricing[key] = el.value.trim() === "" ? null : Number(el.value);
      });
    });
  });

  $$("[data-tremove]").forEach(btn => btn.addEventListener("click", () => {
    if (draft.targets.length <= 1) return toast("A model needs at least one target", { error: true });
    draft.targets.splice(Number(btn.dataset.tremove), 1);
    paintModelDrawer();
  }));

  $$("[data-mp]").forEach(el => el.addEventListener("input", () => {
    draft.pricing[el.dataset.mp] = el.value.trim() === "" ? null : Number(el.value);
  }));

  $("#mf-name")?.addEventListener("input", e => { draft.name = e.target.value; });
  $("#mf-type")?.addEventListener("change", e => { draft.model_type = e.target.value; paintModelDrawer(); });
  $("#mf-aliases")?.addEventListener("input", e => { draft.aliases = e.target.value; });
  $("#mf-tags")?.addEventListener("input", e => { draft.tags = e.target.value; });
  $("#mf-private")?.addEventListener("change", e => { draft.private = e.target.checked; });
  $("#mf-qos-wait")?.addEventListener("input", e => { draft.qos_max_wait_ms = e.target.value; });
  $("#mf-qos-bg")?.addEventListener("input", e => { draft.qos_background_max_wait_ms = e.target.value; });
  $("#mf-shed")?.addEventListener("change", e => { draft.on_shed_without_fallback = e.target.value; });
  $("#mf-timeout")?.addEventListener("input", e => { draft.upstream_timeout_ms = e.target.value; });
  $("#mf-analytics-link")?.addEventListener("click", () => closeDrawer());

  $("#mf-save")?.addEventListener("click", saveModel);
  $("#mf-delete")?.addEventListener("click", deleteModel);
}

function validatePricing(p, what, includeImage) {
  const clean = {};
  for (const [f, , isImg] of PRICE_FIELDS) {
    if (isImg && !includeImage) continue;
    const v = p && p[f];
    if (v != null && String(v).trim() !== "") clean[f] = Number(v);
  }
  if (!Object.keys(clean).length) return null;
  const inp = clean.input_per_mtok ?? null;
  const out = clean.output_per_mtok ?? null;
  if ((inp == null) !== (out == null)) {
    throw new Error(`${what}: input and output prices must both be set`);
  }
  if (inp == null && clean.per_image == null) {
    throw new Error(includeImage
      ? `${what}: set input and output prices, or a per-image price`
      : `${what}: set both input and output prices`);
  }
  return clean;
}

async function saveModel() {
  const { isNew, existing, draft } = drawerState;
  try {
    if (!draft.name.trim()) throw new Error("Model name is required");
    if (!draft.targets.length) throw new Error("A model needs at least one target");
    const model_type = draft.model_type || null;
    const includeImage = isImageModelType(model_type);

    const targets = draft.targets.map((t, i) => {
      const b = backendNamed(t.backend);
      const isFal = !!(b && b.provider_type === "fal");
      const image_api = nativeImageApi(b) || t.image_api || "none";
      const url = (t.url || "").trim() || null;
      if (isFal && !url) throw new Error(`Target ${i + 1} (${t.backend}): Generate URL is required for fal backends`);
      const priority = Number(t.priority || 0);
      if (!Number.isInteger(priority) || priority < 0) throw new Error(`Target ${i + 1}: priority must be a non-negative integer`);
      return {
        backend: t.backend,
        model: (t.model || "").trim() || null,
        url,
        weight: Number(t.weight || 1),
        priority,
        pricing: validatePricing(t.pricing, `Target ${i + 1}`, includeImage),
        fallback_only: !!t.fallback_only,
        image_api,
        edit_url: image_api === "fal" ? ((t.edit_url || "").trim() || null) : null,
      };
    });

    if (targets.every(t => t.fallback_only)) {
      throw new Error("At least one target must not be fallback-only");
    }

    const optNum = v => String(v ?? "").trim() === "" ? null : Number(v);
    const payload = {
      aliases: draft.aliases.split(",").map(a => a.trim()).filter(Boolean),
      tags: draft.tags.split(",").map(t => t.trim()).filter(Boolean),
      private: !!draft.private,
      model_type,
      pricing: validatePricing(draft.pricing, "Model pricing", includeImage),
      targets,
      qos_max_wait_ms: optNum(draft.qos_max_wait_ms),
      qos_background_max_wait_ms: optNum(draft.qos_background_max_wait_ms),
      on_shed_without_fallback: draft.on_shed_without_fallback,
      upstream_timeout_ms: optNum(draft.upstream_timeout_ms),
    };

    if (!isNew) {
      await api("/admin/models/" + encodeURIComponent(existing.name), {
        method: "PUT",
        body: JSON.stringify(payload),
      });
    } else {
      await api("/admin/models", {
        method: "POST",
        body: JSON.stringify({ name: draft.name.trim(), ...payload }),
      });
    }

    closeDrawer();
    toast("Model saved");
    await renderModels({ reload: true });
  } catch (err) {
    if (err.message !== "unauthorized") toast(err.message, { error: true });
  }
}

async function deleteModel() {
  const name = drawerState.existing.name;
  if (!confirm(`Delete model "${name}"? Requests for it will stop routing.`)) return;
  try {
    await api("/admin/models/" + encodeURIComponent(name), { method: "DELETE" });
    closeDrawer();
    toast(`Deleted ${name}`);
    await renderModels({ reload: true });
  } catch (err) {
    if (err.message !== "unauthorized") toast(err.message, { error: true });
  }
}
