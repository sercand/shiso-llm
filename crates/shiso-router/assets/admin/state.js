// Shared in-memory state and polling handles.

export const ADMIN_KEY_ID = "admin";
export const RANGES = [7, 30, 90];

export const state = {
  token: localStorage.getItem("llmr_admin_token") || "",
  rangeDays: (() => {
    const v = Number(localStorage.getItem("llmr_range_days")) || 30;
    return RANGES.includes(v) ? v : 30;
  })(),

  catalog: [],
  backends: [],
  groups: [],
  providers: [],
  providersById: {},
  keys: [],
  modelUsage7d: new Map(), // model name -> { requests, prompt_tokens, completion_tokens, total_tokens, cost, errors }

  currentTab: "analytics",
  pollTimer: null,
  loginPollTimer: null,

  // View filters & selections
  backendFilter: { query: "", quick: "all", provider: "" },
  modelFilter: {
    query: "",
    type: "",
    tags: new Set(),
    backend: "",
    privateOnly: false,
    groupBy: "type",
    sortBy: "requests",
    sortDir: "desc",
  },
  collapsedModelGroups: new Set(),
  keyFilter: { query: "", quick: "all", sortBy: "spend", sortDir: "desc" },
  expandedParents: new Set(),
  analyticsState: { metric: "tokens", showCached: true, tab: "models", sortBy: "cost", sortDir: "desc" },
  logFilter: { query: "", statusChip: "all", token_id: "", model: "", backend: "", status: "" },

  chat: {
    backend: "",
    model: "",
    path: "",
    system: "",
    max_tokens: "",
    temperature: "",
    showOpts: false,
    messages: [],
    busy: false,
    audio: null,
    language: "",
    response_format: "",
    keywords: "",
    img_size: "",
    img_quality: "",
    img_background: "",
    img_format: "",
    // An optional mask or markup over the first reference image:
    // { kind: "mask" | "markup", file }.
    img_overlay: null,
    img_overlay_kind: "mask",
    questions: [],
    images: [],
  },
};

export function clearPoll() {
  if (state.pollTimer != null) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

export function clearLoginPoll() {
  if (state.loginPollTimer != null) {
    clearInterval(state.loginPollTimer);
    state.loginPollTimer = null;
  }
}

export const backendNamed = name => state.backends.find(b => b.name === name) || null;
export const providerDescriptor = id => state.providersById[id] || null;
export const providerDisplayName = id => (state.providersById[id] && state.providersById[id].display_name) || id || "Generic";
export const modelsUsingBackend = name => state.catalog.filter(m => m.targets.some(t => t.backend === name));

export function backendNeedsAttention(b) {
  const rt = b.runtime || {};
  const cooldownActive = rt.cooldown_until && Number.isFinite(new Date(rt.cooldown_until).getTime()) && new Date(rt.cooldown_until).getTime() > Date.now();
  return rt.auth_status === "expired"
    || rt.auth_status === "missing_key"
    || rt.budget?.status === "exhausted"
    || rt.budget?.status === "error"
    || !!cooldownActive;
}
