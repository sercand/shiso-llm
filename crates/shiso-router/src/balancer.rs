use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Serialize;
use url::Url;

use crate::catalog::{ImageApi, OnShedWithoutFallback, SchedulingClass};
use crate::config::{BackendKind, PricingCfg};
use crate::limits::ResetInterval;
use crate::providers::runtime::Eligibility;
use crate::providers::{ProviderConfig, ProviderType};

/// A backend with all secrets resolved at startup.
#[derive(Debug)]
pub struct Backend {
    pub name: String,
    /// API kinds this base_url serves; a gateway may speak both.
    pub kinds: Vec<BackendKind>,
    pub base_url: Url,
    /// Anthropic-only endpoint; `None` means `base_url` serves every kind.
    pub anthropic_base_url: Option<Url>,
    /// `None` for backends that need no key (e.g. a local vllm instance).
    pub api_key: Option<String>,
    pub anthropic_version: String,
    pub inject_usage: bool,
    pub class: SchedulingClass,
    /// The exclusive group this backend belongs to, for `grouped` and
    /// `exempt` classes.
    pub group: Option<String>,
    pub max_concurrency: Option<u32>,
    /// Validation guarantees this is set whenever `class` is `Grouped`.
    pub max_tokens_cap: Option<i64>,
    pub tok_s_estimate: Option<f64>,
    /// Upstream provider type driving auth, body decoration, and error classification.
    pub provider_type: ProviderType,
    /// Typed provider-specific configuration.
    pub provider_config: ProviderConfig,
    /// Optional local USD spend limit per reset window.
    pub budget_limit_usd: Option<f64>,
    /// Reset interval for the local USD spend limit.
    pub budget_reset_interval: ResetInterval,
}

impl Backend {
    pub fn supports(&self, kind: BackendKind) -> bool {
        self.kinds.contains(&kind)
    }

    /// The endpoint to join this request's path onto. A backend that
    /// exposes Anthropic on its own URL uses it for `/v1/messages` only;
    /// every other kind keeps the primary `base_url`.
    pub fn base_url_for(&self, kind: BackendKind) -> &Url {
        match kind {
            BackendKind::Anthropic => self.anthropic_base_url.as_ref().unwrap_or(&self.base_url),
            BackendKind::Openai => &self.base_url,
        }
    }

    /// True when this backend contends for an exclusive group's lease.
    /// `Exempt` members are on the device but not subject to it.
    pub fn is_grouped(&self) -> bool {
        self.class == SchedulingClass::Grouped
    }

    /// The group whose lease this backend needs, if any.
    pub fn lease_group(&self) -> Option<&str> {
        self.is_grouped().then_some(self.group.as_deref()).flatten()
    }
}

/// Effective per-target pricing with every fallback already applied: token
/// rates in USD per 1M tokens, `per_image` in USD per image.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Pricing {
    pub input_per_mtok: f64,
    pub output_per_mtok: f64,
    pub cached_input_per_mtok: f64,
    pub cache_write_per_mtok: f64,
    pub per_image: f64,
    pub image_input_per_mtok: f64,
    pub image_output_per_mtok: f64,
}

/// What one response used, as the cost arithmetic reads it.
///
/// `prompt` is every input token, cached and image ones included;
/// `completion` every output token, image ones included. The other counts
/// are subsets priced at their own rates. A response that reports no detail
/// leaves those at zero and is billed exactly as before image classes existed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BilledUsage {
    pub prompt: i64,
    pub completion: i64,
    pub cached: i64,
    pub cache_write: i64,
    pub image_input: i64,
    pub image_output: i64,
    pub images: i64,
}

impl Pricing {
    pub fn from_cfg(cfg: &PricingCfg) -> Self {
        Pricing {
            input_per_mtok: cfg.input_per_mtok,
            output_per_mtok: cfg.output_per_mtok,
            cached_input_per_mtok: cfg.cached_input_per_mtok.unwrap_or(cfg.input_per_mtok),
            cache_write_per_mtok: cfg.cache_write_per_mtok.unwrap_or(cfg.input_per_mtok),
            per_image: cfg.per_image.unwrap_or(0.0),
            image_input_per_mtok: cfg.image_input_per_mtok.unwrap_or(cfg.input_per_mtok),
            image_output_per_mtok: cfg.image_output_per_mtok.unwrap_or(cfg.output_per_mtok),
        }
    }

    /// Image input tokens come off the prompt first; cache reads and writes
    /// come off the text that is left, and the remainder is fresh text. Image
    /// output tokens come off the completion and the rest is text output.
    pub fn cost_usd(&self, u: &BilledUsage) -> f64 {
        let text_in = (u.prompt - u.image_input).max(0);
        let fresh = (text_in - u.cached - u.cache_write).max(0);
        let text_out = (u.completion - u.image_output).max(0);
        let per_m = |n: i64, rate: f64| n as f64 / 1e6 * rate;
        per_m(fresh, self.input_per_mtok)
            + per_m(u.cached, self.cached_input_per_mtok)
            + per_m(u.cache_write, self.cache_write_per_mtok)
            + per_m(u.image_input.max(0), self.image_input_per_mtok)
            + per_m(text_out, self.output_per_mtok)
            + per_m(u.image_output.max(0), self.image_output_per_mtok)
            + u.images.max(0) as f64 * self.per_image
    }
}

/// One weighted forwarding target of a model route.
#[derive(Debug)]
pub struct Target {
    pub backend: Arc<Backend>,
    /// Model name to substitute into the request body when forwarding.
    pub rename: Option<String>,
    /// Full upstream URL override; when set, POSTs go directly here verbatim
    /// instead of joining `backend.base_url` with the inbound path.
    pub url: Option<Url>,
    pub weight: u32,
    /// Effective pricing (target override or model default); `None` means
    /// cost is unknown and logged as null.
    pub pricing: Option<Pricing>,
    /// Kept out of normal weighted selection; reached only when a request
    /// is shed for missing its QoS deadline.
    pub fallback_only: bool,
    /// The image API this target speaks; see [`ImageApi`].
    pub image_api: ImageApi,
    /// fal only: the edit endpoint (`url` is the generate one).
    pub edit_url: Option<Url>,
    /// Failover priority tier (lower values are preferred; default `0`).
    pub priority: u32,
}

/// The route's deadline policy, compiled from its `ModelDef`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RouteQos {
    /// Deadline for ordinary traffic; `None` = wait indefinitely.
    pub max_wait_ms: Option<i64>,
    /// Deadline for `x-router-qos: background` traffic.
    pub background_max_wait_ms: Option<i64>,
    pub on_shed_without_fallback: OnShedWithoutFallback,
    /// Bound on waiting for a target's response head, streaming requests
    /// only; `None` = the HTTP client's read timeout is the only bound.
    pub upstream_timeout_ms: Option<i64>,
}

/// Ordered target selection for one request, plus any hard-excluded backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidatePlan {
    /// Target indices to attempt, ordered by priority tier and smooth WRR
    /// (with an eligible session-pinned backend promoted to index `0`).
    pub attempts: Vec<usize>,
    /// Hard-excluded targets recorded as `(backend_name, reason)` pairs.
    pub skipped: Vec<(String, &'static str)>,
}

/// All targets for one model route, with smooth weighted round-robin state
/// (nginx-style: well-interleaved pick sequence). Reached under its
/// canonical `name` and any of the model's aliases — every alias shares
/// this one instance, so aliased traffic balances as a single stream.
#[derive(Debug)]
pub struct ModelRoute {
    /// Canonical model name: what gets logged, billed, allowlisted, and
    /// (absent a target rename) sent upstream.
    pub name: String,
    /// Reachable only by keys that name it explicitly; see `KeyRecord`.
    pub private: bool,
    pub targets: Vec<Target>,
    pub qos: RouteQos,
    current: Mutex<Vec<i64>>,
}

impl ModelRoute {
    pub fn new(name: String, private: bool, targets: Vec<Target>, qos: RouteQos) -> Self {
        let n = targets.len();
        assert!(n > 0, "a route needs at least one target");
        ModelRoute {
            name,
            private,
            targets,
            qos,
            current: Mutex::new(vec![0; n]),
        }
    }

    /// Returns the target indices eligible for one request of the given
    /// kind: the smooth-WRR pick first, the rest ordered by descending
    /// current weight as the failover order. Empty when no target's
    /// backend supports the kind. The WRR step touches only the eligible
    /// slots (its increments and the decrement always balance within
    /// them), so each kind's subset behaves as an independent smooth WRR
    /// over the shared state.
    pub fn candidates(&self, kind: BackendKind) -> Vec<usize> {
        self.pick(
            (0..self.targets.len())
                .filter(|&i| {
                    !self.targets[i].fallback_only && self.targets[i].backend.supports(kind)
                })
                .collect(),
        )
    }

    /// The `fallback_only` targets, in the same WRR order — so a route with
    /// several remote fallbacks spreads shed traffic over them instead of
    /// hammering the first one.
    ///
    /// Fallbacks are a separate list rather than zero-weight entries in the
    /// main one on purpose: a zero weight in smooth WRR is either a
    /// divide-by-zero or a target that is silently never selected, and
    /// either way it hides the operator's intent. (`validate_model` rejects
    /// zero weights outright.) The WRR step here touches only these
    /// indices, which are disjoint from `candidates`', so each subset
    /// behaves as its own independent smooth WRR over the shared state.
    pub fn fallback_candidates(&self, kind: BackendKind) -> Vec<usize> {
        self.pick(
            (0..self.targets.len())
                .filter(|&i| {
                    self.targets[i].fallback_only && self.targets[i].backend.supports(kind)
                })
                .collect(),
        )
    }

    /// Selects non-fallback targets supporting `kind`, grouped by ascending
    /// `priority` tier and ordered by smooth WRR within each tier.
    ///
    /// If `pinned_backend` matches an eligible target, that target is promoted
    /// to index `0`. Hard-excluded targets are recorded in `skipped` and never
    /// attempted. If no target is immediately eligible, cooling-down targets
    /// are returned in ascending cooldown-expiry order as a last resort.
    pub fn candidates_prioritized(
        &self,
        kind: BackendKind,
        pinned_backend: Option<&str>,
        eligibility: impl Fn(&Backend) -> Eligibility,
    ) -> CandidatePlan {
        self.select_prioritized(kind, false, pinned_backend, eligibility)
    }

    /// Selects `fallback_only` targets supporting `kind`, grouped by ascending
    /// `priority` tier and ordered by smooth WRR within each tier.
    ///
    /// Hard-excluded targets are recorded in `skipped` and never attempted. If
    /// no fallback target is immediately eligible, cooling-down fallbacks are
    /// returned in ascending cooldown-expiry order as a last resort.
    pub fn fallback_candidates_prioritized(
        &self,
        kind: BackendKind,
        eligibility: impl Fn(&Backend) -> Eligibility,
    ) -> CandidatePlan {
        self.select_prioritized(kind, true, None, eligibility)
    }

    fn select_prioritized(
        &self,
        kind: BackendKind,
        fallback_only: bool,
        pinned_backend: Option<&str>,
        eligibility: impl Fn(&Backend) -> Eligibility,
    ) -> CandidatePlan {
        let mut eligible_by_priority: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut cooldown: Vec<(Instant, usize)> = Vec::new();
        let mut skipped: Vec<(String, &'static str)> = Vec::new();

        for (i, target) in self.targets.iter().enumerate() {
            if target.fallback_only != fallback_only || !target.backend.supports(kind) {
                continue;
            }
            match eligibility(&target.backend) {
                Eligibility::Eligible => {
                    eligible_by_priority
                        .entry(target.priority)
                        .or_default()
                        .push(i);
                }
                Eligibility::Cooldown(until) => {
                    cooldown.push((until, i));
                }
                Eligibility::Excluded(reason) => {
                    skipped.push((target.backend.name.clone(), reason));
                }
            }
        }

        let mut attempts = Vec::new();
        if !eligible_by_priority.is_empty() {
            for tier_indices in eligible_by_priority.into_values() {
                attempts.extend(self.pick(tier_indices));
            }
            if let Some(pinned) = pinned_backend
                && let Some(pos) = attempts
                    .iter()
                    .position(|&idx| self.targets[idx].backend.name == pinned)
            {
                let idx = attempts.remove(pos);
                attempts.insert(0, idx);
            }
        } else if !cooldown.is_empty() {
            cooldown.sort_by_key(|&(until, idx)| (until, idx));
            attempts = cooldown.into_iter().map(|(_, idx)| idx).collect();
        }

        CandidatePlan { attempts, skipped }
    }

    /// One smooth-WRR step over `eligible`: the pick first, the rest in
    /// failover order.
    fn pick(&self, mut eligible: Vec<usize>) -> Vec<usize> {
        if eligible.len() <= 1 {
            return eligible;
        }
        let mut cur = self.current.lock().unwrap();
        let mut total: i64 = 0;
        for &i in &eligible {
            cur[i] += self.targets[i].weight as i64;
            total += self.targets[i].weight as i64;
        }
        let primary = *eligible.iter().max_by_key(|&&i| cur[i]).unwrap();
        cur[primary] -= total;
        eligible.sort_by_key(|&i| (i != primary, std::cmp::Reverse(cur[i]), i));
        eligible
    }

    /// The eligible targets restricted to one backend, in configured order.
    /// Deliberately does not touch the WRR state: a pinned admin-console
    /// test must not shift the balance of live traffic.
    pub fn targets_on(&self, backend: &str, kind: BackendKind) -> Vec<usize> {
        (0..self.targets.len())
            .filter(|&i| {
                self.targets[i].backend.name == backend && self.targets[i].backend.supports(kind)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backend_of(name: &str, kinds: Vec<BackendKind>) -> Arc<Backend> {
        Arc::new(Backend {
            name: name.to_string(),
            kinds,
            base_url: Url::parse("http://example.com").unwrap(),
            anthropic_base_url: None,
            api_key: Some("k".into()),
            anthropic_version: "2023-06-01".into(),
            inject_usage: true,
            class: SchedulingClass::Unrestricted,
            group: None,
            max_concurrency: None,
            max_tokens_cap: None,
            tok_s_estimate: None,
            provider_type: ProviderType::Generic,
            provider_config: ProviderConfig::Generic,
            budget_limit_usd: None,
            budget_reset_interval: ResetInterval::Monthly,
        })
    }

    fn route_of(targets: &[(u32, Vec<BackendKind>)]) -> ModelRoute {
        ModelRoute::new(
            "m".to_string(),
            false,
            targets
                .iter()
                .enumerate()
                .map(|(i, (w, kinds))| Target {
                    backend: backend_of(&format!("b{i}"), kinds.clone()),
                    rename: None,
                    url: None,
                    weight: *w,
                    pricing: None,
                    fallback_only: false,
                    image_api: ImageApi::None,
                    edit_url: None,
                    priority: 0,
                })
                .collect(),
            RouteQos::default(),
        )
    }

    fn route(weights: &[u32]) -> ModelRoute {
        route_of(
            &weights
                .iter()
                .map(|&w| (w, vec![BackendKind::Openai]))
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn pricing_cost_splits_cache_tiers() {
        let p = Pricing {
            input_per_mtok: 2.0,
            output_per_mtok: 10.0,
            cached_input_per_mtok: 0.5,
            cache_write_per_mtok: 2.5,
            per_image: 0.0,
            image_input_per_mtok: 2.0,
            image_output_per_mtok: 10.0,
        };
        // 1M fresh input + 1M cached + 1M cache-write + 1M output.
        let tokens = |prompt, completion, cached, cache_write| BilledUsage {
            prompt,
            completion,
            cached,
            cache_write,
            ..BilledUsage::default()
        };
        let cost = p.cost_usd(&tokens(3_000_000, 1_000_000, 1_000_000, 1_000_000));
        assert!((cost - (2.0 + 0.5 + 2.5 + 10.0)).abs() < 1e-9);
        // No cache activity: everything at the fresh input rate.
        let cost = p.cost_usd(&tokens(1_000_000, 0, 0, 0));
        assert!((cost - 2.0).abs() < 1e-9);
        // Defensive: cached counts exceeding prompt never go negative.
        let cost = p.cost_usd(&tokens(100, 0, 200, 0));
        assert!(cost >= 0.0);
    }

    #[test]
    fn pricing_cache_rates_fall_back_to_input_rate() {
        let p = Pricing::from_cfg(&PricingCfg {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cached_input_per_mtok: None,
            cache_write_per_mtok: None,
            ..PricingCfg::default()
        });
        assert_eq!(p.cached_input_per_mtok, 3.0);
        assert_eq!(p.cache_write_per_mtok, 3.0);
        let p = Pricing::from_cfg(&PricingCfg {
            input_per_mtok: 3.0,
            output_per_mtok: 15.0,
            cached_input_per_mtok: Some(0.3),
            cache_write_per_mtok: Some(3.75),
            ..PricingCfg::default()
        });
        assert_eq!(p.cached_input_per_mtok, 0.3);
        assert_eq!(p.cache_write_per_mtok, 3.75);
    }

    #[test]
    fn anthropic_base_url_overrides_only_the_anthropic_kind() {
        let mut b = Backend {
            name: "dual".into(),
            kinds: vec![BackendKind::Openai, BackendKind::Anthropic],
            base_url: Url::parse("https://api.example.com/openai").unwrap(),
            anthropic_base_url: Some(Url::parse("https://api.example.com/anthropic").unwrap()),
            api_key: None,
            anthropic_version: "2023-06-01".into(),
            inject_usage: true,
            class: SchedulingClass::Unrestricted,
            group: None,
            max_concurrency: None,
            max_tokens_cap: None,
            tok_s_estimate: None,
            provider_type: ProviderType::Generic,
            provider_config: ProviderConfig::Generic,
            budget_limit_usd: None,
            budget_reset_interval: ResetInterval::Monthly,
        };
        assert_eq!(
            b.base_url_for(BackendKind::Openai).as_str(),
            "https://api.example.com/openai"
        );
        assert_eq!(
            b.base_url_for(BackendKind::Anthropic).as_str(),
            "https://api.example.com/anthropic"
        );

        // Falling back is not the same as requiring the override: a dual-kind
        // backend without one serves both APIs from base_url.
        b.anthropic_base_url = None;
        assert_eq!(
            b.base_url_for(BackendKind::Anthropic).as_str(),
            "https://api.example.com/openai"
        );
    }

    #[test]
    fn single_target_short_circuits() {
        let r = route(&[5]);
        assert_eq!(r.candidates(BackendKind::Openai), vec![0]);
        assert_eq!(r.candidates(BackendKind::Openai), vec![0]);
    }

    #[test]
    fn weighted_distribution_is_exact() {
        let r = route(&[3, 1]);
        let mut counts = [0u32; 2];
        for _ in 0..4000 {
            counts[r.candidates(BackendKind::Openai)[0]] += 1;
        }
        assert_eq!(counts, [3000, 1000]);
    }

    #[test]
    fn smooth_interleaving() {
        // Smooth WRR with weights (3,1) yields A A B A repeating — never
        // more than 3 consecutive picks of the heavy target.
        let r = route(&[3, 1]);
        let picks: Vec<usize> = (0..40)
            .map(|_| r.candidates(BackendKind::Openai)[0])
            .collect();
        let mut run = 0;
        for &p in &picks {
            if p == 0 {
                run += 1;
                assert!(run <= 3, "run of heavy target too long: {picks:?}");
            } else {
                run = 0;
            }
        }
        assert_eq!(picks.iter().filter(|&&p| p == 1).count(), 10);
    }

    #[test]
    fn candidates_cover_all_indices_once() {
        let r = route(&[2, 5, 1]);
        for _ in 0..50 {
            let mut c = r.candidates(BackendKind::Openai);
            assert_eq!(c.len(), 3);
            c.sort_unstable();
            assert_eq!(c, vec![0, 1, 2]);
        }
    }

    #[test]
    fn candidates_filter_by_backend_kind() {
        let r = route_of(&[
            (1, vec![BackendKind::Openai]),
            (1, vec![BackendKind::Anthropic]),
        ]);
        for _ in 0..10 {
            assert_eq!(r.candidates(BackendKind::Openai), vec![0]);
            assert_eq!(r.candidates(BackendKind::Anthropic), vec![1]);
        }
    }

    #[test]
    fn no_supporting_target_yields_empty() {
        let r = route(&[1, 2]);
        assert!(r.candidates(BackendKind::Anthropic).is_empty());
    }

    #[test]
    fn dual_kind_backend_serves_both_kinds() {
        let r = route_of(&[
            (1, vec![BackendKind::Openai, BackendKind::Anthropic]),
            (1, vec![BackendKind::Openai]),
        ]);
        // Anthropic requests only ever see the dual-kind target; openai
        // requests alternate over both.
        assert_eq!(r.candidates(BackendKind::Anthropic), vec![0]);
        let mut counts = [0u32; 2];
        for _ in 0..100 {
            counts[r.candidates(BackendKind::Openai)[0]] += 1;
        }
        assert_eq!(counts, [50, 50]);
    }

    #[test]
    fn kind_subsets_balance_independently() {
        // Interleaved anthropic traffic must not skew the 3:1 balance of
        // the openai-only pair (the WRR step is confined to the eligible
        // subset).
        let r = route_of(&[
            (3, vec![BackendKind::Openai]),
            (1, vec![BackendKind::Openai]),
            (5, vec![BackendKind::Anthropic]),
            (1, vec![BackendKind::Anthropic]),
        ]);
        let mut openai = [0u32; 4];
        let mut anthropic = [0u32; 4];
        for _ in 0..600 {
            openai[r.candidates(BackendKind::Openai)[0]] += 1;
            anthropic[r.candidates(BackendKind::Anthropic)[0]] += 1;
        }
        assert_eq!(openai, [450, 150, 0, 0]);
        assert_eq!(anthropic, [0, 0, 500, 100]);
    }

    /// Targets as (weight, kinds, fallback_only).
    fn route_with_fallbacks(targets: &[(u32, Vec<BackendKind>, bool)]) -> ModelRoute {
        ModelRoute::new(
            "m".to_string(),
            false,
            targets
                .iter()
                .enumerate()
                .map(|(i, (w, kinds, fb))| Target {
                    backend: backend_of(&format!("b{i}"), kinds.clone()),
                    rename: None,
                    url: None,
                    weight: *w,
                    pricing: None,
                    fallback_only: *fb,
                    image_api: ImageApi::None,
                    edit_url: None,
                    priority: 0,
                })
                .collect(),
            RouteQos::default(),
        )
    }

    #[test]
    fn fallback_targets_are_invisible_to_normal_selection() {
        let r = route_with_fallbacks(&[
            (1, vec![BackendKind::Openai], false),
            (1, vec![BackendKind::Openai], true),
        ]);
        for _ in 0..20 {
            assert_eq!(
                r.candidates(BackendKind::Openai),
                vec![0],
                "a fallback must never be picked, nor sit in the failover order"
            );
        }
        assert_eq!(r.fallback_candidates(BackendKind::Openai), vec![1]);
    }

    #[test]
    fn several_fallbacks_balance_among_themselves() {
        let r = route_with_fallbacks(&[
            (1, vec![BackendKind::Openai], false),
            (3, vec![BackendKind::Openai], true),
            (1, vec![BackendKind::Openai], true),
        ]);
        let mut counts = [0u32; 3];
        for _ in 0..4000 {
            counts[r.fallback_candidates(BackendKind::Openai)[0]] += 1;
        }
        assert_eq!(counts, [0, 3000, 1000]);
        // …and shedding load onto them has not disturbed the normal path.
        assert_eq!(r.candidates(BackendKind::Openai), vec![0]);
    }

    #[test]
    fn fallbacks_are_filtered_by_endpoint_kind_too() {
        let r = route_with_fallbacks(&[
            (1, vec![BackendKind::Openai], false),
            (1, vec![BackendKind::Anthropic], true),
        ]);
        assert!(r.fallback_candidates(BackendKind::Openai).is_empty());
        assert_eq!(r.fallback_candidates(BackendKind::Anthropic), vec![1]);
        // The anthropic endpoint has only a fallback, so the caller decides
        // whether to use it rather than 404 — see `proxy_request`.
        assert!(r.candidates(BackendKind::Anthropic).is_empty());
    }

    #[test]
    fn equal_weights_rotate() {
        let r = route(&[1, 1]);
        let picks: Vec<usize> = (0..6)
            .map(|_| r.candidates(BackendKind::Openai)[0])
            .collect();
        assert_eq!(picks.iter().filter(|&&p| p == 0).count(), 3);
        assert_eq!(picks.iter().filter(|&&p| p == 1).count(), 3);
        // strict alternation
        for w in picks.windows(2) {
            assert_ne!(w[0], w[1]);
        }
    }

    #[test]
    fn cost_by_class() {
        let p = Pricing::from_cfg(&PricingCfg {
            input_per_mtok: 5.0,
            output_per_mtok: 10.0,
            cached_input_per_mtok: Some(2.0),
            cache_write_per_mtok: None,
            per_image: None,
            image_input_per_mtok: Some(8.0),
            image_output_per_mtok: Some(30.0),
        });
        let cost = p.cost_usd(&BilledUsage {
            prompt: 1_000_000,
            completion: 1_000_000,
            cached: 100_000,
            cache_write: 0,
            image_input: 400_000,
            image_output: 1_000_000,
            images: 1,
        });
        // 0.5M fresh text at 5, 0.1M cached at 2, 0.4M image in at 8, 1M
        // image out at 30, no text out.
        assert!(
            (cost - (0.5 * 5.0 + 0.1 * 2.0 + 0.4 * 8.0 + 30.0)).abs() < 1e-9,
            "{cost}"
        );
    }

    #[test]
    fn image_rates_fall_back_to_input_and_output() {
        let p = Pricing::from_cfg(&PricingCfg {
            input_per_mtok: 5.0,
            output_per_mtok: 30.0,
            cached_input_per_mtok: None,
            cache_write_per_mtok: None,
            per_image: None,
            image_input_per_mtok: None,
            image_output_per_mtok: None,
        });
        assert_eq!(p.image_input_per_mtok, 5.0);
        assert_eq!(p.image_output_per_mtok, 30.0);
    }

    #[test]
    fn per_image_only() {
        let cfg: PricingCfg = serde_json::from_str(r#"{"per_image":0.0184}"#).expect("parses");
        crate::catalog::validate_pricing(&cfg, "m").expect("a per-image price alone is a price");
        let p = Pricing::from_cfg(&cfg);
        let cost = p.cost_usd(&BilledUsage {
            prompt: 65,
            completion: 4175,
            images: 2,
            ..BilledUsage::default()
        });
        assert!((cost - 0.0368).abs() < 1e-12, "{cost}");
        // Nothing priced, or half a token price, is refused as written.
        assert!(serde_json::from_str::<PricingCfg>("{}").is_err());
        assert!(serde_json::from_str::<PricingCfg>(r#"{"input_per_mtok":1}"#).is_err());
    }

    /// Targets as (name, weight, priority, fallback_only).
    fn route_with_priorities(targets: &[(&str, u32, u32, bool)]) -> ModelRoute {
        ModelRoute::new(
            "m".to_string(),
            false,
            targets
                .iter()
                .map(|(name, w, prio, fb)| Target {
                    backend: backend_of(name, vec![BackendKind::Openai]),
                    rename: None,
                    url: None,
                    weight: *w,
                    pricing: None,
                    fallback_only: *fb,
                    image_api: ImageApi::None,
                    edit_url: None,
                    priority: *prio,
                })
                .collect(),
            RouteQos::default(),
        )
    }

    #[test]
    fn priority_tiers_ordered_before_wrr() {
        let r = route_with_priorities(&[
            ("a0", 2, 0, false),
            ("a1", 1, 0, false),
            ("b", 10, 1, false),
        ]);
        let mut first_counts = [0u32; 3];
        for _ in 0..30 {
            let plan =
                r.candidates_prioritized(BackendKind::Openai, None, |_| Eligibility::Eligible);
            assert_eq!(plan.attempts.len(), 3);
            assert!(plan.skipped.is_empty());
            // Priority-0 targets always precede priority-1.
            assert!(plan.attempts[0] == 0 || plan.attempts[0] == 1);
            assert!(plan.attempts[1] == 0 || plan.attempts[1] == 1);
            assert_ne!(plan.attempts[0], plan.attempts[1]);
            assert_eq!(plan.attempts[2], 2);
            first_counts[plan.attempts[0]] += 1;
        }
        // Within priority 0, weights (2, 1) yield exact 2:1 distribution.
        assert_eq!(first_counts, [20, 10, 0]);
    }

    #[test]
    fn session_pin_promotes_lower_priority_eligible_target() {
        let r =
            route_with_priorities(&[("A0", 2, 0, false), ("A1", 1, 0, false), ("B", 1, 1, false)]);
        let plan =
            r.candidates_prioritized(BackendKind::Openai, Some("B"), |_| Eligibility::Eligible);
        assert_eq!(plan.attempts, vec![2, 0, 1]);
        assert!(plan.skipped.is_empty());
    }

    #[test]
    fn session_pin_ignored_when_excluded_or_cooling_down() {
        use std::time::Duration;

        let r_excl =
            route_with_priorities(&[("A0", 2, 0, false), ("A1", 1, 0, false), ("B", 1, 1, false)]);
        let plan_excl = r_excl.candidates_prioritized(BackendKind::Openai, Some("B"), |b| {
            if b.name == "B" {
                Eligibility::Excluded("budget exhausted")
            } else {
                Eligibility::Eligible
            }
        });
        assert_eq!(plan_excl.attempts, vec![0, 1]);
        assert_eq!(
            plan_excl.skipped,
            vec![("B".to_string(), "budget exhausted")]
        );

        let r_cool =
            route_with_priorities(&[("A0", 2, 0, false), ("A1", 1, 0, false), ("B", 1, 1, false)]);
        let until = Instant::now() + Duration::from_secs(30);
        let plan_cool = r_cool.candidates_prioritized(BackendKind::Openai, Some("B"), |b| {
            if b.name == "B" {
                Eligibility::Cooldown(until)
            } else {
                Eligibility::Eligible
            }
        });
        assert_eq!(plan_cool.attempts, vec![0, 1]);
        assert!(plan_cool.skipped.is_empty());
    }

    #[test]
    fn all_cooling_down_falls_back_to_earliest_expiry() {
        use std::time::Duration;

        let now = Instant::now();
        let t1 = now + Duration::from_secs(10);
        let t2 = now + Duration::from_secs(30);
        // Place later expiry first to verify sorting by expiry ascending.
        let r = route_with_priorities(&[
            ("later", 1, 0, false),
            ("earlier", 1, 1, false),
            ("dead", 1, 0, false),
        ]);
        let plan = r.candidates_prioritized(BackendKind::Openai, None, |b| match b.name.as_str() {
            "earlier" => Eligibility::Cooldown(t1),
            "later" => Eligibility::Cooldown(t2),
            _ => Eligibility::Excluded("auth expired"),
        });
        assert_eq!(plan.attempts, vec![1, 0]);
        assert_eq!(plan.skipped, vec![("dead".to_string(), "auth expired")]);
    }

    #[test]
    fn excluded_targets_recorded_in_skipped() {
        let r = route_with_priorities(&[
            ("ok", 1, 0, false),
            ("no_key", 1, 0, false),
            ("expired", 1, 1, false),
            ("fb_ok", 1, 0, true),
            ("fb_budget", 1, 1, true),
        ]);
        let elig = |b: &Backend| match b.name.as_str() {
            "no_key" => Eligibility::Excluded("missing key"),
            "expired" => Eligibility::Excluded("auth expired"),
            "fb_budget" => Eligibility::Excluded("budget exhausted"),
            _ => Eligibility::Eligible,
        };

        let plan = r.candidates_prioritized(BackendKind::Openai, None, elig);
        assert_eq!(plan.attempts, vec![0]);
        assert_eq!(
            plan.skipped,
            vec![
                ("no_key".to_string(), "missing key"),
                ("expired".to_string(), "auth expired"),
            ]
        );

        let fb_plan = r.fallback_candidates_prioritized(BackendKind::Openai, elig);
        assert_eq!(fb_plan.attempts, vec![3]);
        assert_eq!(
            fb_plan.skipped,
            vec![("fb_budget".to_string(), "budget exhausted")]
        );
    }
}
