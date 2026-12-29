import { state, backendNamed } from "../state.js";
import { $, $$, esc, api, loadCatalog, fmtInt, fmtCost, fmtBytes } from "../api.js";
import { setTopbar, openLogDrawer, toast } from "../ui.js";

const CHAT_ENDPOINTS = [
  { path: "/v1/chat/completions", label: "Chat Completions", kind: "openai" },
  { path: "/v1/responses", label: "Responses", kind: "openai" },
  { path: "/v1/messages", label: "Messages (Anthropic)", kind: "anthropic" },
  { path: "/v1/embeddings", label: "Embeddings", kind: "openai" },
  { path: "/v1/audio/transcriptions", label: "Transcription (audio)", kind: "openai" },
  { path: "/v1/images", label: "Images (generate / edit)", kind: "openai" },
  { path: "/v1/decisions", label: "Decisions (scoring)", kind: "openai" },
  { path: "/v1/systemone", label: "System One (scoring)", kind: "openai" },
];
const TRANSCRIPTIONS = "/v1/audio/transcriptions";
const IMAGES = "/v1/images";
const DECISIONS = "/v1/decisions";
const SYSTEMONE = "/v1/systemone";
const isScoring = p => p === DECISIONS || p === SYSTEMONE;

const TRANSCRIPTION_FORMATS = [
  ["", "json (default)"], ["text", "text"], ["verbose_json", "verbose_json"],
  ["diarized_json", "diarized_json (speakers)"], ["srt", "srt"], ["vtt", "vtt"],
];
const IMAGE_FORMATS = [["", "provider default"], ["b64_json", "b64_json"], ["url", "url"]];
const IMAGE_QUALITIES = [
  ["", "provider default"], ["auto", "auto"], ["low", "low"],
  ["medium", "medium"], ["high", "high"], ["standard", "standard"], ["hd", "hd"],
];
const IMAGE_BACKGROUNDS = [
  ["", "default"], ["opaque", "opaque"], ["transparent", "transparent"],
];
const IMAGE_SIZES = ["1024x1024", "1536x1024", "1024x1536", "1792x1024", "1024x1792", "512x512", "auto"];
const Q_TYPES = [["yes_no", "Yes / No"], ["choice", "Choice"], ["score", "Score"]];

const modelsOn = name => state.catalog.filter(m => m.targets.some(t => t.backend === name));
const endpointsOn = name => {
  const b = backendNamed(name);
  return b ? CHAT_ENDPOINTS.filter(e => b.kinds.includes(e.kind)) : [];
};
const targetFor = (model, backend) =>
  (state.catalog.find(m => m.name === model) || { targets: [] }).targets.find(t => t.backend === backend) || null;
const num = v => (String(v ?? "").trim() === "" ? null : Number(v));

function ensureSelection() {
  const c = state.chat;
  if (!backendNamed(c.backend)) c.backend = state.backends.length ? state.backends[0].name : "";
  const models = modelsOn(c.backend);
  if (!models.some(m => m.name === c.model)) c.model = models.length ? models[0].name : "";
  const paths = endpointsOn(c.backend);
  if (!paths.some(e => e.path === c.path)) c.path = paths.length ? paths[0].path : "";
}

function endsWithApiVersion(rawBase) {
  try {
    const seg = new URL(rawBase).pathname.replace(/\/+$/, "").split("/").pop() || "";
    return /^v\d+$/.test(seg);
  } catch {
    return /\/v\d+$/.test(rawBase.replace(/\/+$/, ""));
  }
}

function joinUrl(rawBase, path) {
  const base = rawBase.replace(/\/+$/, "");
  let rel = path.replace(/^\/+/, "");
  if (endsWithApiVersion(rawBase)) {
    rel = rel.replace(/^v1\//, "");
  }
  return `${base}/${rel}`;
}

function previewLine() {
  const c = state.chat;
  const b = backendNamed(c.backend);
  if (!b || !c.model || !c.path) return `<span style="color:var(--shiso-warn)">Pick a provider, model, and API type.</span>`;
  const t = targetFor(c.model, c.backend);
  const upstream = (t && t.model) || c.model;
  const ep = CHAT_ENDPOINTS.find(e => e.path === c.path);
  const rawBase = (ep && ep.kind === "anthropic" && b.anthropic_base_url) ? b.anthropic_base_url : b.base_url;
  let endpoint = (t && t.url) ? t.url : joinUrl(rawBase, c.path);
  if (c.path === IMAGES && t && (t.image_api === "fal" || b.provider_type === "fal")) {
    endpoint = c.images.length ? (t.edit_url || "no fal edit_url") : (t.url || "no fal url");
  } else if (c.path === IMAGES && t && (t.image_api === "runware" || b.provider_type === "runware")) {
    endpoint = t.url || rawBase;
  } else if (c.path === IMAGES && t && t.image_api === "openai") {
    endpoint = t.url || joinUrl(rawBase, c.images.length ? "/v1/images/edits" : "/v1/images/generations");
  }
  return `POST ${esc(endpoint)} · model ${esc(upstream)}${upstream !== c.model ? ` (from ${esc(c.model)})` : ""}`;
}

function fileBase64(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",", 2)[1] || "");
    r.onerror = () => reject(r.error || new Error("could not read file"));
    r.readAsDataURL(file);
  });
}

function formatRawBody(body) {
  return JSON.stringify(body, (k, v) =>
    k === "b64_json" && typeof v === "string" && v.length > 120
      ? `<base64, ${fmtInt(v.length)} chars>`
      : v, 2);
}

function statusPill(status) {
  if (status == null) return '<span class="s-pill s-pill--bad s-pill--dot">failed</span>';
  const cls = status < 300 ? "s-pill--ok" : status < 500 ? "s-pill--warn" : "s-pill--bad";
  return `<span class="s-pill ${cls} s-pill--dot">${status}</span>`;
}

function replyMeta(m) {
  const l = m.log;
  const bits = [statusPill(m.status)];
  if (m.duration_ms != null) bits.push(`${fmtInt(m.duration_ms)} ms`);
  if (l) {
    bits.push(`${esc(l.backend ?? "–")} · ${esc(l.upstream_model ?? "–")}`);
    if (l.prompt_tokens != null || l.completion_tokens != null) {
      bits.push(`${fmtInt(l.prompt_tokens)} → ${fmtInt(l.completion_tokens)} tok`);
    }
    if (l.image_count != null) bits.push(`${fmtInt(l.image_count)} img`);
    if (l.cost != null) bits.push(fmtCost(l.cost));
    if (l.finish_reason) bits.push(esc(l.finish_reason));
    bits.push(`<button type="button" class="s-btn s-btn--ghost s-btn--sm" data-open-log="${esc(l.id)}">log</button>`);
  }
  return `<div class="msg-meta">${bits.join("<span>·</span>")}</div>`;
}

function paintTranscript() {
  const box = $("#chat-msgs");
  if (!box) return;
  const c = state.chat;
  if (!c.messages.length && !c.busy) {
    box.innerHTML = `<div class="s-muted" style="margin:auto; text-align:center">Send a message to test <strong>${esc(c.model || "a model")}</strong>.</div>`;
    return;
  }
  box.innerHTML = c.messages.map(m => {
    if (m.role === "user") {
      return `<div class="msg msg--user"><div class="msg-bubble">${esc(m.content)}</div></div>`;
    }
    const thought = m.reasoning && m.reasoning.text
      ? `<details class="s-disclosure" style="margin-bottom:8px; background:var(--shiso-card)">
          <summary>Reasoning <span>▾</span></summary>
          <div class="s-small s-muted" style="white-space:pre-wrap; max-height:220px; overflow:auto">${esc(m.reasoning.text)}</div>
        </details>`
      : "";
    const gallery = m.images && m.images.length
      ? `<div class="img-gallery">${m.images.map((img, i) => `<figure>
          <a href="${esc(img.url)}" target="_blank" rel="noopener noreferrer"><img src="${esc(img.url)}" alt="Generated ${i + 1}"></a>
          <div class="s-row s-small s-muted">
            <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1">${esc(img.revised_prompt || `Image ${i + 1}`)}</span>
            <a href="${esc(img.url)}" download="generated-${i + 1}.png">download</a>
          </div>
        </figure>`).join("")}</div>`
      : "";
    const raw = m.body !== undefined
      ? `<details style="margin-top:8px"><summary class="s-small s-muted" style="cursor:pointer">Raw response</summary>
          <pre class="s-code" style="margin-top:6px; max-height:220px">${esc(formatRawBody(m.body))}</pre></details>`
      : "";
    return `<div class="msg msg--assistant ${m.ok ? "" : "msg--error"}">
      <div class="msg-bubble">
        ${thought}
        ${m.content ? esc(m.content) : (!gallery ? `<span class="s-muted">No text in response — see raw body.</span>` : "")}
        ${gallery}
        ${raw}
      </div>
      ${replyMeta(m)}
    </div>`;
  }).join("") + (c.busy ? `<div class="msg msg--assistant"><div class="msg-bubble s-muted">Waiting for response…</div></div>` : "");

  box.querySelectorAll("[data-open-log]").forEach(btn => btn.addEventListener("click", () => {
    openLogDrawer(btn.dataset.openLog);
  }));
  const sendBtn = $("#chat-send");
  if (sendBtn) sendBtn.disabled = c.busy;
  box.lastElementChild?.scrollIntoView?.({ block: "nearest" });
}

function conversation() {
  const out = [];
  for (const m of state.chat.messages) {
    if (m.audio || m.image_gen) continue;
    if (m.role !== "assistant") out.push({ role: "user", content: m.content });
    else if (m.ok) out.push({ role: "assistant", content: m.content, reasoning: m.reasoning || null });
    else out.pop();
  }
  return out;
}

async function fetchLogRow(id, tries = 8) {
  for (let i = 0; i < tries; i++) {
    try { return await api("/admin/logs/" + encodeURIComponent(id)); }
    catch (e) { if (e.message === "unauthorized") return null; }
    await new Promise(r => setTimeout(r, 200));
  }
  return null;
}

async function runPlayground(extra, tag = {}) {
  const c = state.chat;
  let reply;
  try {
    const res = await api("/admin/playground", {
      method: "POST",
      body: JSON.stringify({
        backend: c.backend,
        model: c.model,
        path: c.path,
        system: c.system.trim() || null,
        temperature: num(c.temperature),
        ...(isScoring(c.path) ? {
          questions: JSON.stringify(c.questions.map(q => {
            const out = { type: q.type, question: q.question };
            if (q.id.trim()) out.id = q.id.trim();
            if (q.type === "choice") out.options = q.options.map(s => s.trim()).filter(Boolean);
            if (q.type === "score") out.levels = q.levels.map(s => s.trim()).filter(Boolean);
            return out;
          })),
        } : {}),
        ...extra,
      }),
    });
    reply = {
      ...tag,
      role: "assistant",
      ok: res.status >= 200 && res.status < 300,
      content: res.text || "",
      reasoning: res.reasoning || null,
      images: res.images || [],
      status: res.status,
      duration_ms: res.duration_ms,
      request_id: res.request_id,
      body: res.body,
    };
  } catch (e) {
    reply = { ...tag, role: "assistant", ok: false, content: e.message, status: null };
  }
  c.messages.push(reply);
  c.busy = false;
  paintTranscript();

  if (reply.request_id) {
    const row = await fetchLogRow(reply.request_id);
    if (row) { reply.log = row; paintTranscript(); }
  }
}

async function sendChat() {
  const c = state.chat;
  const box = $("#chat-input");
  const text = box ? box.value.trim() : "";
  if (!text || c.busy) return;
  if (!c.backend || !c.model || !c.path) return toast("Pick a provider, model, and API type first.", { error: true });
  if (isScoring(c.path) && !c.questions.length) return toast("Add at least one question first.", { error: true });

  let images = null;
  if (isScoring(c.path) && c.images.length) {
    try {
      images = await Promise.all(c.images.map(async f => ({
        filename: f.name, content_type: f.type || null, data: await fileBase64(f),
      })));
    } catch (e) { return toast(`Could not read image: ${e.message}`, { error: true }); }
  }

  c.messages.push({ role: "user", content: text });
  if (box) box.value = "";
  c.busy = true;
  paintTranscript();

  await runPlayground({
    messages: conversation(),
    max_tokens: num(c.max_tokens),
    ...(images ? { images } : {}),
  });
}

async function sendTranscription() {
  const c = state.chat;
  if (c.busy) return;
  if (!c.audio) return toast("Choose an audio file first.", { error: true });
  const keywords = c.keywords.split(",").map(k => k.trim()).filter(Boolean);
  c.messages.push({
    role: "user", audio: true,
    content: `🎙 ${c.audio.name} · ${fmtBytes(c.audio.size)} · ${c.language || "auto"} · ${c.response_format || "json"}`,
  });
  c.busy = true;
  paintTranscript();
  let data;
  try { data = await fileBase64(c.audio); }
  catch (e) {
    c.messages.push({ role: "assistant", audio: true, ok: false, content: e.message, status: null });
    c.busy = false;
    return paintTranscript();
  }
  await runPlayground({
    messages: [],
    audio: { filename: c.audio.name, content_type: c.audio.type || null, data },
    language: c.language.trim() || null,
    response_format: c.response_format || null,
    keywords: keywords.length ? keywords : null,
  }, { audio: true });
}

async function sendImages() {
  const c = state.chat;
  const box = $("#chat-input");
  const text = box ? box.value.trim() : "";
  if (!text || c.busy) return;
  let images = null;
  let overlay = null;
  if (c.images.length) {
    try {
      images = await Promise.all(c.images.map(async f => ({
        filename: f.name, content_type: f.type || null, data: await fileBase64(f),
      })));
      // A mask or markup applies to the first reference image, so it is
      // only sent with one.
      if (c.img_overlay) {
        const f = c.img_overlay.file;
        overlay = {
          kind: c.img_overlay.kind,
          image: { filename: f.name, content_type: f.type || null, data: await fileBase64(f) },
        };
      }
    } catch (e) { return toast(`Could not read image: ${e.message}`, { error: true }); }
  }
  c.messages.push({ role: "user", image_gen: true, content: text });
  if (box) box.value = "";
  c.busy = true;
  paintTranscript();
  await runPlayground({
    messages: [{ role: "user", content: text }],
    size: c.img_size.trim() || null,
    quality: c.img_quality || null,
    background: c.img_background || null,
    response_format: c.img_format || null,
    ...(images ? { images } : {}),
    ...(overlay ? { [overlay.kind]: overlay.image } : {}),
  }, { image_gen: true });
}

function paintComposer() {
  const host = $("#chat-composer");
  if (!host) return;
  const c = state.chat;

  if (c.path === TRANSCRIPTIONS) {
    host.innerHTML = `
      <div class="form-3">
        <div class="s-field">
          <label class="s-label">Audio file</label>
          <input id="chat-audio" type="file" accept="audio/*,video/mp4,video/webm" class="s-small">
          <span id="chat-audio-name" class="s-hint">${c.audio ? `${esc(c.audio.name)} · ${fmtBytes(c.audio.size)}` : "mp3, wav, m4a, webm"}</span>
        </div>
        <div class="s-field">
          <label class="s-label">Language</label>
          <input id="chat-lang" class="s-input" value="${esc(c.language)}" placeholder="auto-detect">
        </div>
        <div class="s-field">
          <label class="s-label">Format</label>
          <select id="chat-fmt" class="s-select">
            ${TRANSCRIPTION_FORMATS.map(([v, l]) => `<option value="${esc(v)}" ${c.response_format === v ? "selected" : ""}>${esc(l)}</option>`).join("")}
          </select>
        </div>
      </div>
      <div class="s-row">
        <input id="chat-kw" class="s-input" style="flex:1" value="${esc(c.keywords)}" placeholder="Keywords bias (comma-separated, optional)">
        <button type="button" id="chat-send" class="s-btn s-btn--primary">Transcribe</button>
      </div>
    `;
    $("#chat-audio")?.addEventListener("change", e => { c.audio = e.target.files[0] || null; paintComposer(); });
    $("#chat-lang")?.addEventListener("input", e => { c.language = e.target.value; });
    $("#chat-fmt")?.addEventListener("change", e => { c.response_format = e.target.value; });
    $("#chat-kw")?.addEventListener("input", e => { c.keywords = e.target.value; });
    $("#chat-send")?.addEventListener("click", sendTranscription);
  } else if (c.path === IMAGES) {
    host.innerHTML = `
      <div class="form-4">
        <div class="s-field">
          <label class="s-label" for="ci-size">Size</label>
          <input id="ci-size" class="s-input" list="ci-sizes" value="${esc(c.img_size)}" placeholder="default">
          <datalist id="ci-sizes">${IMAGE_SIZES.map(s => `<option value="${s}">`).join("")}</datalist>
        </div>
        <div class="s-field">
          <label class="s-label" for="ci-qual">Quality</label>
          <select id="ci-qual" class="s-select">${IMAGE_QUALITIES.map(([v, l]) => `<option value="${esc(v)}" ${c.img_quality === v ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>
        </div>
        <div class="s-field">
          <label class="s-label" for="ci-bg">Background</label>
          <select id="ci-bg" class="s-select">${IMAGE_BACKGROUNDS.map(([v, l]) => `<option value="${esc(v)}" ${c.img_background === v ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>
        </div>
        <div class="s-field">
          <label class="s-label" for="ci-fmt">Format</label>
          <select id="ci-fmt" class="s-select">${IMAGE_FORMATS.map(([v, l]) => `<option value="${esc(v)}" ${c.img_format === v ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>
        </div>
      </div>
      <div class="s-row">
        <input id="chat-images" type="file" accept="image/*" multiple class="s-small">
        ${c.images.map((f, i) => `<span class="s-pill">${esc(f.name)} <button type="button" class="s-btn s-btn--ghost s-btn--sm" style="height:18px;padding:0 4px" data-rm-img="${i}">×</button></span>`).join("")}
      </div>
      ${c.images.length ? `<div class="s-row">
        <select id="ci-overlay-kind" class="s-select" style="width:auto" title="A mask (white = repaint) or a markup overlay (transparent PNG) over the first image">
          <option value="mask" ${(c.img_overlay_kind || "mask") === "mask" ? "selected" : ""}>Mask</option>
          <option value="markup" ${c.img_overlay_kind === "markup" ? "selected" : ""}>Markup</option>
        </select>
        <input id="ci-overlay" type="file" accept="image/png" class="s-small">
        ${c.img_overlay ? `<span class="s-pill">${esc(c.img_overlay.kind)}: ${esc(c.img_overlay.file.name)} <button type="button" class="s-btn s-btn--ghost s-btn--sm" style="height:18px;padding:0 4px" id="ci-overlay-rm">×</button></span>` : `<span class="s-hint">optional, PNG, same size as the first image</span>`}
      </div>` : ""}
      <textarea id="chat-input" class="s-textarea" rows="2" placeholder="Image prompt… (Enter to ${c.images.length ? "edit" : "generate"})"></textarea>
      <div class="s-row">
        <span class="s-small s-muted s-mono" style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1">${previewLine()}</span>
        <button type="button" id="chat-send" class="s-btn s-btn--primary">${c.images.length ? "Edit" : "Generate"}</button>
      </div>
    `;
    $("#ci-size")?.addEventListener("input", e => { c.img_size = e.target.value; });
    $("#ci-qual")?.addEventListener("change", e => { c.img_quality = e.target.value; });
    $("#ci-bg")?.addEventListener("change", e => { c.img_background = e.target.value; });
    $("#ci-fmt")?.addEventListener("change", e => { c.img_format = e.target.value; });
    $("#chat-images")?.addEventListener("change", e => { c.images.push(...e.target.files); e.target.value = ""; paintComposer(); });
    $$("[data-rm-img]").forEach(b => b.addEventListener("click", () => {
      c.images.splice(Number(b.dataset.rmImg), 1);
      if (!c.images.length) c.img_overlay = null;
      paintComposer();
    }));
    $("#ci-overlay-kind")?.addEventListener("change", e => {
      c.img_overlay_kind = e.target.value;
      if (c.img_overlay) c.img_overlay.kind = e.target.value;
      paintComposer();
    });
    $("#ci-overlay")?.addEventListener("change", e => {
      const file = e.target.files[0];
      c.img_overlay = file ? { kind: c.img_overlay_kind || "mask", file } : null;
      e.target.value = "";
      paintComposer();
    });
    $("#ci-overlay-rm")?.addEventListener("click", () => { c.img_overlay = null; paintComposer(); });
    $("#chat-send")?.addEventListener("click", sendImages);
    $("#chat-input")?.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendImages(); } });
  } else {
    const scoring = isScoring(c.path);
    if (scoring && !c.questions.length) {
      c.questions.push({ id: "q1", type: "yes_no", question: "", options: ["", ""], levels: ["0", "1", "2"] });
    }
    host.innerHTML = `
      ${scoring ? `<div class="s-stack" style="gap:8px">
        ${c.questions.map((q, i) => `<div class="s-inset s-row" style="gap:8px">
          <input class="s-input s-mono" style="width:76px" data-q="${i}" data-qf="id" value="${esc(q.id)}" placeholder="q${i + 1}">
          <select class="s-select" style="width:120px" data-q="${i}" data-qf="type">
            ${Q_TYPES.map(([v, l]) => `<option value="${v}" ${q.type === v ? "selected" : ""}>${l}</option>`).join("")}
          </select>
          <input class="s-input" style="flex:1" data-q="${i}" data-qf="question" value="${esc(q.question)}" placeholder="Question text…">
          <button type="button" class="s-btn s-btn--ghost s-btn--sm" data-qdel="${i}">✕</button>
        </div>`).join("")}
        <div class="s-row">
          <button type="button" id="chat-qadd" class="s-btn s-btn--outline s-btn--sm">+ Add question</button>
          <input id="chat-images" type="file" accept="image/*" multiple class="s-small">
          ${c.images.map((f, i) => `<span class="s-pill">${esc(f.name)} <button type="button" class="s-btn s-btn--ghost s-btn--sm" style="height:18px;padding:0 4px" data-rm-img="${i}">×</button></span>`).join("")}
        </div>
      </div>` : ""}
      <textarea id="chat-input" class="s-textarea" rows="2" placeholder="${scoring ? "Text to score… (Enter to send)" : `Message ${esc(c.model || "")}… (Enter to send, Shift+Enter for newline)`}"></textarea>
      <div class="s-row">
        <span class="s-small s-muted s-mono" style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap; flex:1">${previewLine()}</span>
        <button type="button" id="chat-send" class="s-btn s-btn--primary">${scoring ? "Score" : "Send"}</button>
      </div>
    `;
    $$("[data-q]").forEach(el => {
      const q = c.questions[Number(el.dataset.q)];
      el.addEventListener(el.tagName === "SELECT" ? "change" : "input", () => {
        q[el.dataset.qf] = el.value;
        if (el.dataset.qf === "type") paintComposer();
      });
    });
    $$("[data-qdel]").forEach(b => b.addEventListener("click", () => { c.questions.splice(Number(b.dataset.qdel), 1); paintComposer(); }));
    $("#chat-qadd")?.addEventListener("click", () => {
      c.questions.push({ id: "q" + (c.questions.length + 1), type: "yes_no", question: "", options: ["", ""], levels: ["0", "1", "2"] });
      paintComposer();
    });
    $("#chat-images")?.addEventListener("change", e => { c.images.push(...e.target.files); e.target.value = ""; paintComposer(); });
    $$("[data-rm-img]").forEach(b => b.addEventListener("click", () => { c.images.splice(Number(b.dataset.rmImg), 1); paintComposer(); }));
    $("#chat-send")?.addEventListener("click", sendChat);
    $("#chat-input")?.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); } });
  }
  const sendBtn = $("#chat-send");
  if (sendBtn) sendBtn.disabled = c.busy;
}

export async function renderChat({ reload = true } = {}) {
  if (reload) await loadCatalog();
  ensureSelection();
  const c = state.chat;

  setTopbar(
    "Chat",
    "Test any provider and model directly · billed to admin console",
    `<button type="button" id="chat-clear" class="s-btn s-btn--outline">Clear</button>`
  );
  $("#chat-clear")?.addEventListener("click", () => { c.messages = []; paintTranscript(); });

  const models = modelsOn(c.backend);
  const paths = endpointsOn(c.backend);

  $("#main").innerHTML = `
    ${state.backends.length ? "" : `<div class="s-alert s-alert--warn">Add a backend and a model first.</div>`}
    <div class="chat-shell ${c.showOpts ? "" : "no-opts"}">
      <section class="s-card chat-pane">
        <div class="toolbar" style="padding-bottom:10px; border-bottom:1px solid var(--shiso-line)">
          <select id="chat-backend" class="s-select" style="width:auto" aria-label="Provider">
            ${state.backends.map(b => `<option value="${esc(b.name)}" ${c.backend === b.name ? "selected" : ""}>${esc(b.name)}</option>`).join("")}
          </select>
          <select id="chat-model" class="s-select" style="width:auto" aria-label="Model">
            ${models.map(m => `<option value="${esc(m.name)}" ${c.model === m.name ? "selected" : ""}>${esc(m.name)}</option>`).join("")}
          </select>
          <select id="chat-path" class="s-select" style="width:auto" aria-label="API type">
            ${paths.map(e => `<option value="${esc(e.path)}" ${c.path === e.path ? "selected" : ""}>${esc(e.label)}</option>`).join("")}
          </select>
          <span class="s-spacer"></span>
          <button type="button" id="chat-opts-toggle" class="s-btn s-btn--ghost s-btn--sm">
            ${c.showOpts ? "Hide options" : "Options"}
          </button>
        </div>

        <div class="chat-messages" id="chat-msgs"></div>
        <div class="chat-composer" id="chat-composer"></div>
      </section>

      ${c.showOpts ? `<aside class="s-card">
        <h2 class="s-h3">Request options</h2>
        <div class="s-field">
          <label class="s-label">System prompt</label>
          <textarea id="co-sys" class="s-textarea" rows="3" placeholder="Optional system instructions…">${esc(c.system)}</textarea>
        </div>
        <div class="form-2">
          <div class="s-field">
            <label class="s-label">Max tokens</label>
            <input id="co-max" class="s-input s-num" type="number" min="1" step="1" value="${esc(c.max_tokens)}" placeholder="default">
          </div>
          <div class="s-field">
            <label class="s-label">Temperature</label>
            <input id="co-temp" class="s-input s-num" type="number" min="0" step="any" value="${esc(c.temperature)}" placeholder="default">
          </div>
        </div>
        <span class="s-hint">Anthropic requires a token cap; without one the console sends 1024.</span>
      </aside>` : ""}
    </div>
  `;

  $("#chat-backend")?.addEventListener("change", e => {
    c.backend = e.target.value;
    ensureSelection();
    renderChat({ reload: false });
  });
  $("#chat-model")?.addEventListener("change", e => { c.model = e.target.value; paintComposer(); });
  $("#chat-path")?.addEventListener("change", e => { c.path = e.target.value; paintComposer(); });
  $("#chat-opts-toggle")?.addEventListener("click", () => { c.showOpts = !c.showOpts; renderChat({ reload: false }); });
  $("#co-sys")?.addEventListener("input", e => { c.system = e.target.value; });
  $("#co-max")?.addEventListener("input", e => { c.max_tokens = e.target.value; });
  $("#co-temp")?.addEventListener("input", e => { c.temperature = e.target.value; });

  paintTranscript();
  paintComposer();
}
