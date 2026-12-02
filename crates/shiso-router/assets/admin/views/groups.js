import { state } from "../state.js";
import { $, $$, esc, api, loadCatalog } from "../api.js";
import { setTopbar, updateNavCounts, openDrawer, closeDrawer, toast } from "../ui.js";

export async function renderGroups({ reload = true } = {}) {
  if (reload) await loadCatalog();
  updateNavCounts();

  setTopbar(
    "Exclusive groups",
    "Backends sharing one accelerator · at most one leased member generates at a time",
    `<button type="button" id="add-group-btn" class="s-btn s-btn--primary">Add group</button>`
  );
  $("#add-group-btn")?.addEventListener("click", () => openGroupDrawer(null));

  if (!state.groups.length) {
    $("#main").innerHTML = `<section class="s-card">
      <div class="s-muted" style="text-align:center; padding:24px 0">No groups yet — every backend is scheduled independently.</div>
    </section>`;
    return;
  }

  $("#main").innerHTML = `<div class="s-grid">
    ${state.groups.map(g => {
      const members = state.backends.filter(b => b.exclusive_group_id === g.id);
      return `<article class="s-card">
        <div class="s-row">
          <h2 class="s-h3">${esc(g.id)}</h2>
          <span class="s-spacer"></span>
          <span class="s-pill">${members.length} ${members.length === 1 ? "backend" : "backends"}</span>
          <button type="button" class="s-btn s-btn--ghost s-btn--sm" data-edit-group="${esc(g.id)}">Edit</button>
        </div>
        <div class="s-row">
          ${members.length
            ? members.map(b => `<span class="s-pill ${b.scheduling_class === "grouped" ? "s-pill--warn" : ""}">
                ${esc(b.name)} · ${b.scheduling_class === "grouped" ? "leased" : "exempt"}
              </span>`).join("")
            : `<span class="s-small s-muted">No members assigned</span>`}
        </div>
        <dl class="s-facts s-num">
          <div><dt>Min hold</dt><dd>${g.min_hold_ms} ms</dd></div>
          <div><dt>Max hold</dt><dd>${g.max_hold_ms} ms</dd></div>
          <div><dt>Drain timeout</dt><dd>${g.drain_timeout_ms} ms</dd></div>
        </dl>
      </article>`;
    }).join("")}
  </div>`;

  $$("[data-edit-group]").forEach(btn => btn.addEventListener("click", () => {
    openGroupDrawer(btn.dataset.editGroup);
  }));
}

function openGroupDrawer(id) {
  const g = id ? state.groups.find(x => x.id === id) : null;
  openDrawer(`
    <div class="drawer-head">
      <div class="s-row">
        <h2 class="s-h2">${g ? esc(g.id) : "Add group"}</h2>
        <span class="s-spacer"></span>
        <button type="button" class="s-btn s-btn--ghost s-btn--icon" id="drawer-close-btn" aria-label="Close">✕</button>
      </div>
    </div>
    <form id="group-form" class="drawer-body">
      <div class="s-field">
        <label class="s-label">Group ID</label>
        <input name="id" class="s-input s-mono" required ${g ? "readonly" : ""} value="${esc(g ? g.id : "")}" placeholder="dgx">
        ${g ? `<span class="s-hint">Referenced by backends and cannot be changed.</span>` : ""}
      </div>
      <div class="s-field">
        <label class="s-label">Min hold (ms)</label>
        <input name="min_hold_ms" class="s-input s-num" type="number" min="1" step="1" required value="${esc(g ? g.min_hold_ms : 5000)}">
        <span class="s-hint">Anti-thrash floor: how long a member keeps the device before a waiting peer can take it.</span>
      </div>
      <div class="s-field">
        <label class="s-label">Max hold (ms)</label>
        <input name="max_hold_ms" class="s-input s-num" type="number" min="1" step="1" required value="${esc(g ? g.max_hold_ms : 30000)}">
        <span class="s-hint">Anti-starvation ceiling: held this long with someone waiting, the lease moves regardless.</span>
      </div>
      <div class="s-field">
        <label class="s-label">Drain timeout (ms)</label>
        <input name="drain_timeout_ms" class="s-input s-num" type="number" min="1" step="1" required value="${esc(g ? g.drain_timeout_ms : 45000)}">
        <span class="s-hint">Watchdog: a drain stuck longer than this force-flips the lease. Must satisfy min hold ≤ max hold ≤ drain timeout.</span>
      </div>
    </form>
    <div class="drawer-foot">
      ${g ? `<button type="button" id="gf-delete" class="s-btn s-btn--danger">Delete</button>` : ""}
      <span class="s-spacer"></span>
      <button type="button" id="gf-cancel" class="s-btn s-btn--outline">Cancel</button>
      <button type="submit" form="group-form" class="s-btn s-btn--primary">Save changes</button>
    </div>
  `);

  $("#drawer-close-btn")?.addEventListener("click", closeDrawer);
  $("#gf-cancel")?.addEventListener("click", closeDrawer);
  $("#gf-delete")?.addEventListener("click", async () => {
    if (!confirm(`Delete group "${g.id}"? Its members must be moved off it first.`)) return;
    try {
      await api("/admin/groups/" + encodeURIComponent(g.id), { method: "DELETE" });
      closeDrawer();
      toast(`Deleted ${g.id}`);
      await renderGroups({ reload: true });
    } catch (err) {
      if (err.message !== "unauthorized") toast(err.message, { error: true });
    }
  });

  $("#group-form")?.addEventListener("submit", async e => {
    e.preventDefault();
    const form = e.target;
    try {
      const body = {
        min_hold_ms: Number(form.min_hold_ms.value),
        max_hold_ms: Number(form.max_hold_ms.value),
        drain_timeout_ms: Number(form.drain_timeout_ms.value),
      };
      if (g) {
        await api("/admin/groups/" + encodeURIComponent(g.id), { method: "PUT", body: JSON.stringify(body) });
      } else {
        body.id = form.id.value.trim();
        await api("/admin/groups", { method: "POST", body: JSON.stringify(body) });
      }
      closeDrawer();
      toast("Group saved");
      await renderGroups({ reload: true });
    } catch (err) {
      if (err.message !== "unauthorized") toast(err.message, { error: true });
    }
  });
}
