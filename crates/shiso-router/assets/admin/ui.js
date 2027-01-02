import { state, clearLoginPoll, backendNeedsAttention } from "./state.js";
import { $, esc, api, fmtDate, fmtInt, fmtCost, fmtDur, cacheRatio } from "./api.js";

let toastTimer = null;
export function toast(msg, { error = false } = {}) {
  const el = $("#toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.toggle("toast--bad", error);
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), error ? 4000 : 2400);
}

export function setTopbar(title, subHtml = "", actionHtml = "") {
  const t = $("#top-title");
  const s = $("#top-sub");
  const a = $("#top-action");
  if (t) t.textContent = title;
  if (s) s.innerHTML = subHtml;
  if (a) a.innerHTML = actionHtml;
}

export function updateNavCounts() {
  const attn = state.backends.filter(backendNeedsAttention).length;
  const bEl = $("#nav-count-backends");
  if (bEl) {
    bEl.textContent = state.backends.length;
    bEl.classList.toggle("s-count--dot", attn > 0);
    bEl.title = attn ? `${attn} backend(s) need attention` : `${state.backends.length} backends`;
  }
  const mEl = $("#nav-count-models");
  if (mEl) mEl.textContent = state.catalog.length;
  const gEl = $("#nav-count-groups");
  if (gEl) gEl.textContent = state.groups.length;
  const kEl = $("#nav-count-keys");
  if (kEl && state.keys.length) {
    kEl.textContent = state.keys.filter(k => !k.parent_id).length;
  }
}

let onDrawerClose = null;
export function openDrawer(html, { onClose = null } = {}) {
  onDrawerClose = onClose;
  const drawer = $("#drawer");
  const bd = $("#drawer-backdrop");
  if (!drawer || !bd) return;
  drawer.innerHTML = html;
  bd.hidden = false;
  requestAnimationFrame(() => bd.classList.add("open"));
}

export function closeDrawer() {
  clearLoginPoll();
  const bd = $("#drawer-backdrop");
  if (!bd || bd.hidden) return;
  bd.classList.remove("open");
  const cb = onDrawerClose;
  onDrawerClose = null;
  setTimeout(() => {
    bd.hidden = true;
    const drawer = $("#drawer");
    if (drawer) drawer.innerHTML = "";
    if (cb) cb();
  }, 160);
}

let modalLocked = false;
export const isModalLocked = () => modalLocked;

const warnBeforeUnload = e => e.preventDefault();

// A locked modal also keeps the keyboard off the page behind it, so that Tab
// and Enter cannot reach the drawer that opened it.
function setModalLocked(locked) {
  modalLocked = locked;
  for (const el of document.body.children) {
    if (el.id !== "modal-root" && el.id !== "toast") el.inert = locked;
  }
  if (locked) window.addEventListener("beforeunload", warnBeforeUnload);
  else window.removeEventListener("beforeunload", warnBeforeUnload);
}

export function openModal(html, { dismissible = true } = {}) {
  const root = $("#modal-root");
  if (!root) return;
  root.innerHTML = `<div class="modal-backdrop" id="modal-bd">
    <div class="s-card modal-card" role="dialog" aria-modal="true" aria-labelledby="modal-title">${html}</div>
  </div>`;
  setModalLocked(!dismissible);
  if (!dismissible) return;
  $("#modal-bd").addEventListener("click", e => {
    if (e.target.id === "modal-bd") closeModal();
  });
}

export function closeModal() {
  const root = $("#modal-root");
  if (root) root.innerHTML = "";
  setModalLocked(false);
}

let lastSecret = Promise.resolve();

// Shows a secret the router will never show again; resolves once the person
// clicks Done, the only way out. Two secrets that arrive together are shown
// one after the other: replacing the first window would lose its secret.
export function showSecret(desc) {
  lastSecret = lastSecret.then(() => new Promise(done => presentSecret(desc, done)));
  return lastSecret;
}

function presentSecret({ title, name, secret, note = "" }, done) {
  openModal(`
    <h3 class="s-h3" id="modal-title">${esc(title)}</h3>
    <div class="s-small s-muted" style="overflow-wrap:anywhere">${esc(name)}</div>
    <div class="s-alert s-alert--warn">Copy this key now. It is shown exactly once.</div>
    <div class="s-row" style="flex-wrap:nowrap">
      <code id="secret-value" class="s-code" style="flex:1; min-width:0; word-break:break-all; user-select:all; -webkit-user-select:all">${esc(secret)}</code>
      <button type="button" id="secret-copy" class="s-btn s-btn--sm">Copy</button>
    </div>
    <div id="secret-manual" role="alert"></div>
    ${note ? `<div class="s-hint">${esc(note)}</div>` : ""}
    <div class="s-row" style="justify-content:flex-end">
      <button type="button" id="secret-done" class="s-btn s-btn--primary">Done</button>
    </div>
  `, { dismissible: false });

  const copy = $("#secret-copy");
  const manual = $("#secret-manual");
  copy.addEventListener("click", async () => {
    try {
      // Browsers offer no clipboard to a page on plain HTTP, except localhost.
      if (!navigator.clipboard) throw new Error("no clipboard");
      await navigator.clipboard.writeText(secret);
      copy.textContent = "Copied!";
      manual.innerHTML = "";
    } catch {
      copy.textContent = "Copy";
      manual.innerHTML = `<div class="s-alert s-alert--bad">Not copied: the browser does not allow it here. Select the key above and copy it manually (Ctrl+C or ⌘C) before you click Done.</div>`;
      getSelection()?.selectAllChildren($("#secret-value"));
    }
  });
  $("#secret-done").addEventListener("click", () => { closeModal(); done(); });
  // Not Done: an Enter still held from the step before would close the window.
  copy.focus();
}

export function formatKeyName(name) {
  if (!name || !name.includes("|")) return `<span class="s-label">${esc(name || "deleted key")}</span>`;
  const parts = name.split("|");
  const prefix = parts[0];
  const pairs = parts.slice(1).map(p => {
    const idx = p.indexOf("=");
    if (idx === -1) return `<span class="kv-tag">${esc(p)}</span>`;
    return `<span class="kv-tag">${esc(p.slice(0, idx))}=<b>${esc(p.slice(idx + 1))}</b></span>`;
  }).join(" ");
  return `<span class="s-row" style="gap:5px"><span class="s-mono s-small s-muted">${esc(prefix)}</span> ${pairs}</span>`;
}

export async function openLogDrawer(id) {
  try {
    const r = await api("/admin/logs/" + encodeURIComponent(id));
    const ok = r.status != null && r.status >= 200 && r.status < 300;
    const ttfbPct = r.duration_ms > 0 && r.ttfb_ms != null
      ? Math.min(100, (r.ttfb_ms / r.duration_ms) * 100)
      : 100;

    openDrawer(`
      <div class="drawer-head">
        <div class="s-row">
          <div style="min-width:0">
            <div class="s-row">
              <h2 class="s-h2">${esc(r.model)}</h2>
              <span class="s-pill ${ok ? "s-pill--ok" : "s-pill--bad"} s-pill--dot">${r.status ?? "–"}</span>
              ${r.service_tier ? `<span class="s-pill s-pill--warn">${esc(r.service_tier)}</span>` : ""}
              ${r.streamed ? `<span class="s-pill">streamed</span>` : ""}
            </div>
            <div class="s-small s-muted" style="margin-top:2px">${esc(r.backend ?? "not routed")} · ${esc(fmtDate(r.created_at))}</div>
          </div>
          <span class="s-spacer"></span>
          <button type="button" class="s-btn s-btn--ghost s-btn--icon" aria-label="Close" id="drawer-close-btn">✕</button>
        </div>
      </div>
      <div class="drawer-body">
        ${r.duration_ms != null ? `<div class="s-inset s-stack" style="gap:8px">
          <div class="s-row s-small">
            <strong>Latency breakdown</strong>
            <span class="s-spacer"></span>
            <span class="s-num">TTFB ${fmtDur(r.ttfb_ms)} · Total ${fmtDur(r.duration_ms)}</span>
          </div>
          <div class="seg-bar">
            <span style="width:${ttfbPct.toFixed(1)}%; background:var(--shiso-chart-2)" title="TTFB"></span>
            <span style="width:${(100 - ttfbPct).toFixed(1)}%; background:var(--shiso-chart-1)" title="Generation"></span>
          </div>
        </div>` : ""}

        <dl class="s-facts s-num">
          <div><dt>Prompt tokens</dt><dd>${fmtInt(r.prompt_tokens)}</dd></div>
          <div><dt>Completion</dt><dd>${fmtInt(r.completion_tokens)}</dd></div>
          <div><dt>Cached input</dt><dd>${r.cached_tokens ? `${fmtInt(r.cached_tokens)} (${cacheRatio(r)})` : fmtInt(r.cached_tokens)}</dd></div>
          <div><dt>Cost</dt><dd>${fmtCost(r.cost)}</dd></div>
        </dl>

        <div class="s-kv s-small" style="border-top:1px solid var(--shiso-line); padding-top:12px">
          <div><span class="s-muted">Request ID</span><span class="s-mono">${esc(r.id)}</span></div>
          <div><span class="s-muted">API Key</span><span>${r.token_name ? esc(r.token_name) : '<span class="s-muted">deleted key</span>'}</span></div>
          <div><span class="s-muted">Key ID</span><span class="s-mono">${esc(r.token_id)}</span></div>
          <div><span class="s-muted">Path</span><span class="s-mono">${esc(r.path)}</span></div>
          <div><span class="s-muted">Upstream model</span><span class="s-mono">${esc(r.upstream_model ?? "–")}</span></div>
          <div><span class="s-muted">Service tier</span><span>${esc(r.service_tier ?? "default")}</span></div>
          <div><span class="s-muted">Finish reason</span><span class="s-mono">${esc(r.finish_reason ?? "–")}</span></div>
          <div><span class="s-muted">Cache write tokens</span><span class="s-num">${fmtInt(r.cache_write_tokens)}</span></div>
          <div><span class="s-muted">Total tokens</span><span class="s-num">${fmtInt(r.total_tokens)}</span></div>
          ${r.image_count != null ? `<div><span class="s-muted">Images</span><span class="s-num">${fmtInt(r.image_count)}</span></div>` : ""}
        </div>

        ${r.error ? `<div class="s-alert s-alert--bad">${esc(r.error)}</div>` : ""}
      </div>
      <div class="drawer-foot">
        <button type="button" class="s-btn s-btn--outline" id="log-copy-id">Copy ID</button>
        <span class="s-spacer"></span>
        <button type="button" class="s-btn" id="drawer-close-foot">Close</button>
      </div>
    `);
    $("#drawer-close-btn")?.addEventListener("click", closeDrawer);
    $("#drawer-close-foot")?.addEventListener("click", closeDrawer);
    $("#log-copy-id")?.addEventListener("click", () => {
      navigator.clipboard?.writeText(r.id).then(() => toast("Request ID copied"));
    });
  } catch (e) {
    if (e.message !== "unauthorized") toast(e.message, { error: true });
  }
}
