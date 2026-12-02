import { state } from "./state.js";

export const $ = (sel, el = document) => el.querySelector(sel);
export const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];

export const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[c]));

export const fmtInt = n => n == null ? "–" : Number(n).toLocaleString("en-US");
export const fmtCost = c => c == null ? "–" : "$" + Number(c).toFixed(c >= 0.1 ? 3 : 5);
export const fmtUsd = c => c == null ? "$0.00" : "$" + Number(c).toFixed(2);
export const fmtDate = iso => iso ? new Date(iso).toLocaleString() : "–";
export const fmtTime = iso => iso ? new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "–";
export const fmtMs = ms => ms == null ? "–" : Math.round(ms).toLocaleString("en-US") + " ms";
export const fmtDur = ms => ms == null ? "–" : (ms >= 1000 ? (ms / 1000).toFixed(2) + "s" : Math.round(ms) + " ms");
export const fmtBytes = n => n < 1024 * 1024 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`;
export const fmtCompact = n => {
  if (!n) return "0";
  const v = Number(n);
  if (v >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (v >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1) + "k";
  return String(Math.round(v));
};
export const pct = (part, whole) => whole > 0 ? (part / whole) * 100 : 0;
export const sumBy = (rows, f) => rows.reduce((a, r) => a + (f(r) || 0), 0);
export const cacheRatio = r => pct(r.cached_tokens, r.prompt_tokens).toFixed(0) + "%";

export function shortUrlLabel(raw) {
  try {
    const u = new URL(raw);
    const p = u.pathname.replace(/\/+$/, "");
    const tail = p.length > 28 ? "…" + p.slice(-27) : p;
    return u.host + tail;
  } catch {
    return raw.length > 32 ? raw.slice(0, 31) + "…" : raw;
  }
}

export const sinceParam = (days = state.rangeDays) =>
  new Date(Date.now() - days * 86400e3).toISOString();

let onUnauthorized = () => {};
export function setUnauthorizedHandler(fn) {
  onUnauthorized = fn;
}

export async function api(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: {
      "Authorization": "Bearer " + state.token,
      ...(opts.body ? { "Content-Type": "application/json" } : {}),
      ...(opts.headers || {}),
    },
  });
  if (res.status === 401) {
    onUnauthorized();
    throw new Error("unauthorized");
  }
  if (!res.ok) {
    let msg = "HTTP " + res.status;
    try { msg = (await res.json()).error.message; } catch {}
    throw new Error(msg);
  }
  return res.status === 204 ? null : res.json();
}

export async function loadCatalog() {
  const [models, backends, groups, providers] = await Promise.all([
    api("/admin/models"),
    api("/admin/backends"),
    api("/admin/groups"),
    state.providers.length ? Promise.resolve(state.providers) : api("/admin/providers"),
  ]);
  state.catalog = models;
  state.backends = backends;
  state.groups = groups;
  if (providers !== state.providers) {
    state.providers = providers;
    state.providersById = Object.fromEntries(providers.map(p => [p.id, p]));
  }
}

export async function loadKeys() {
  state.keys = await api("/admin/tokens");
  return state.keys;
}

export async function loadWeeklyModelUsage() {
  try {
    const rows = await api("/admin/usage?group_by=model&since=" + encodeURIComponent(sinceParam(7)));
    state.modelUsage7d = new Map(rows.filter(r => r.bucket).map(r => [r.bucket, r]));
  } catch (e) {
    if (e.message === "unauthorized") throw e;
  }
}
