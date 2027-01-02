import { state, clearPoll, clearLoginPoll } from "./state.js";
import { $, $$, loadCatalog, loadKeys, setUnauthorizedHandler } from "./api.js";
import { closeDrawer, isModalLocked, updateNavCounts, toast } from "./ui.js";
import { renderBackends } from "./views/backends.js";
import { renderModels, openModelDrawer } from "./views/models.js";
import { renderGroups } from "./views/groups.js";
import { renderKeys } from "./views/keys.js";
import { renderAnalytics, renderDimensionDetail } from "./views/analytics.js";
import { renderLogs, filterLogsClientSide } from "./views/logs.js";
import { renderChat } from "./views/chat.js";

const TABS = ["backends", "models", "groups", "analytics", "logs", "chat", "keys"];

function showLogin() {
  clearPoll();
  clearLoginPoll();
  closeDrawer();
  $("#app").hidden = true;
  $("#login").hidden = false;
  $("#login-token")?.focus();
}

function logout() {
  localStorage.removeItem("llmr_admin_token");
  state.token = "";
  state.providers = [];
  state.providersById = {};
  state.keys = [];
  showLogin();
}

setUnauthorizedHandler(showLogin);

function syncSearchInput(tab) {
  const wrap = $("#top-search-wrap");
  const gs = $("#global-search");
  if (!wrap || !gs) return;
  const searchable = tab === "backends" || tab === "models" || tab === "keys" || tab === "logs";
  wrap.hidden = !searchable;
  if (!searchable) return;
  if (tab === "backends") { gs.value = state.backendFilter.query; gs.placeholder = "Search backends…"; }
  else if (tab === "models") { gs.value = state.modelFilter.query; gs.placeholder = "Search models…"; }
  else if (tab === "keys") { gs.value = state.keyFilter.query; gs.placeholder = "Search keys, agents…"; }
  else if (tab === "logs") { gs.value = state.logFilter.query; gs.placeholder = "Search logs, IDs…"; }
}

async function route({ reload = true } = {}) {
  clearPoll();
  clearLoginPoll();
  closeDrawer();

  const hash = location.hash || "#/analytics";
  const tab = TABS.find(t => hash.startsWith("#/" + t)) || "analytics";
  state.currentTab = tab;

  $$("[data-nav]").forEach(a => {
    if (a.dataset.nav === tab) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  syncSearchInput(tab);

  try {
    const keyMatch = hash.match(/^#\/keys\/(.+)$/);
    const modelDimMatch = hash.match(/^#\/analytics\/models\/(.+)$/);
    const provDimMatch = hash.match(/^#\/analytics\/providers\/(.+)$/);

    if (keyMatch) {
      await renderKeys({ reload, openId: decodeURIComponent(keyMatch[1]) });
    } else if (modelDimMatch) {
      await renderDimensionDetail("model", decodeURIComponent(modelDimMatch[1]));
    } else if (provDimMatch) {
      await renderDimensionDetail("provider", decodeURIComponent(provDimMatch[1]));
    } else if (tab === "backends") {
      await renderBackends({ reload });
    } else if (tab === "models") {
      await renderModels({ reload });
    } else if (tab === "groups") {
      await renderGroups({ reload });
    } else if (tab === "keys") {
      await renderKeys({ reload });
    } else if (tab === "logs") {
      await renderLogs();
    } else if (tab === "chat") {
      await renderChat({ reload });
    } else {
      await renderAnalytics({ reload });
    }
  } catch (e) {
    if (e.message !== "unauthorized") toast(e.message, { error: true });
  }
}

async function boot() {
  $("#login").hidden = true;
  $("#app").hidden = false;
  try {
    await Promise.all([loadCatalog(), loadKeys()]);
    updateNavCounts();
  } catch {
    return;
  }
  await route({ reload: false });
}

// Theme persistence
const savedTheme = localStorage.getItem("shiso_theme");
if (savedTheme === "light" || savedTheme === "dark") {
  document.documentElement.dataset.theme = savedTheme;
}
$("#theme-toggle")?.addEventListener("click", () => {
  const cur = document.documentElement.dataset.theme;
  const isDark = cur === "dark" || (!cur && matchMedia("(prefers-color-scheme: dark)").matches);
  const next = isDark ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("shiso_theme", next);
});

// Login & logout
$("#login-form")?.addEventListener("submit", async e => {
  e.preventDefault();
  state.token = $("#login-token").value.trim();
  try {
    await loadCatalog();
    localStorage.setItem("llmr_admin_token", state.token);
    $("#login-err").hidden = true;
    $("#login-token").value = "";
    await boot();
  } catch {
    $("#login-err").hidden = false;
  }
});
$("#logout-btn")?.addEventListener("click", logout);

// Refresh button
$("#refresh-btn")?.addEventListener("click", () => {
  route({ reload: true });
  toast("Refreshed");
});

// Global search (⌘K)
const globalSearch = $("#global-search");
globalSearch?.addEventListener("input", e => {
  const v = e.target.value;
  if (state.currentTab === "backends") { state.backendFilter.query = v; renderBackends({ reload: false }); }
  else if (state.currentTab === "models") { state.modelFilter.query = v; renderModels({ reload: false }); }
  else if (state.currentTab === "keys") { state.keyFilter.query = v; renderKeys({ reload: false }); }
  else if (state.currentTab === "logs") { state.logFilter.query = v; filterLogsClientSide(); }
});

window.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
    if (globalSearch && !$("#top-search-wrap").hidden) {
      e.preventDefault();
      globalSearch.focus();
      globalSearch.select();
    }
  } else if (e.key === "Escape" && !isModalLocked()) {
    closeDrawer();
  }
});

// Drawer backdrop click
$("#drawer-backdrop")?.addEventListener("click", e => {
  if (e.target.id === "drawer-backdrop") closeDrawer();
});

// Cross-view jump from Backends drawer -> Model drawer
window.addEventListener("shiso:open-model", e => {
  if (e.detail) openModelDrawer(e.detail);
});

window.addEventListener("hashchange", () => route({ reload: true }));

if (state.token) boot();
else showLogin();
